"""
PVLib-based simulator implementation.

Defines a PVSimulator subclass that uses PVLib's ModelChain and weather data
to simulate PV system performance.
"""

import datetime as dt
import typing
from typing import Annotated, Literal, Union

import pandas as pd
import pvlib
from aiohttp import ClientSession
from pvlib.modelchain import ModelChain
from pydantic import Field, field_validator, model_validator

from openenergyid.models import TimeDataFrame
from openenergyid.pvsim.abstract import PVSimulationInputAbstract, PVSimulator

from .models import ModelChainModel, to_pv
from .quickscan import (
    QuickScanModelChainModel,  # pyright: ignore[reportAttributeAccessIssue]
)
from .weather import get_weather, monthly_scaling_factors, prepare_supplied_weather

ModelChainUnion = Annotated[
    Union[ModelChainModel, QuickScanModelChainModel], Field(discriminator="type")
]


class PVLibSimulationInput(PVSimulationInputAbstract):
    """
    Input parameters for the PVLibSimulator.
    """

    type: Literal["pvlibsimulation"] = Field("pvlibsimulation", frozen=True)  # tag
    timeout: int = Field(60, gt=0, description="PVGIS request timeout in seconds per attempt")
    retry_count: int = Field(
        2, ge=0, description="Number of PVGIS retries after the initial transient failure"
    )
    retry_backoff_seconds: float = Field(
        1.0, ge=0, description="Base delay in seconds for exponential retry backoff"
    )
    modelchain: ModelChainUnion
    weather: TimeDataFrame | None = Field(
        None,
        description=(
            "Hourly weather to simulate with, instead of downloading a typical year from "
            "PVGIS. Each value is the mean of the hour that ends at its timestamp. Columns: "
            "`ghi`, `dni` and `dhi` in W/m² (required), `temp_air` in °C and `wind_speed` "
            "in m/s (optional; when left out or entirely empty, pvlib uses 20 °C and "
            "0 m/s). It must cover `start` to `end` in the location's timezone; gaps of up "
            "to 3 hours are interpolated."
        ),
    )
    monthly_normal_ghi: dict[int, float] | None = Field(
        None,
        description=(
            "Normal global horizontal irradiation per calendar month (1 to 12), as the "
            "total of that month in kWh/m², for example a long-term average at the location. "
            "Requires `weather`. The production of each month is multiplied by the normal divided by the "
            "irradiation of `weather` in that month, so the result keeps the hourly "
            "pattern of the supplied weather at the yield of a normal year. Every month "
            "between `start` and `end` needs a value."
        ),
        examples=[
            {
                1: 20.0,
                2: 35.0,
                3: 75.0,
                4: 120.0,
                5: 150.0,
                6: 160.0,
                7: 160.0,
                8: 135.0,
                9: 95.0,
                10: 55.0,
                11: 25.0,
                12: 15.0,
            }
        ],
    )

    @field_validator("monthly_normal_ghi")
    @classmethod
    def _check_monthly_normal_ghi(cls, value: dict[int, float] | None) -> dict[int, float] | None:
        if value is None:
            return value
        bad_months = sorted(month for month in value if not 1 <= month <= 12)
        if bad_months:
            raise ValueError(f"Months must be 1 to 12, got {bad_months}.")
        bad_values = sorted(month for month, normal in value.items() if not normal > 0)
        if bad_values:
            raise ValueError(f"Normals must be positive; months {bad_values} are not.")
        return value

    @model_validator(mode="after")
    def _check_weather(self) -> "PVLibSimulationInput":
        if self.monthly_normal_ghi is not None and self.weather is None:
            raise ValueError("monthly_normal_ghi requires weather.")
        if self.weather is not None:
            tz = self.location_tz
            frame = self.weather.to_pandas(timezone=tz)
            prepare_supplied_weather(frame, self.start, self.end, tz)
            if self.monthly_normal_ghi is not None:
                monthly_scaling_factors(frame, self.monthly_normal_ghi, self.start, self.end, tz)
        return self

    @property
    def location_tz(self) -> str:
        """The timezone of the simulated location."""
        location = getattr(self.modelchain, "location", None)
        return str(getattr(location, "tz", None) or "UTC")


class PVLibSimulator(PVSimulator):
    """
    Simulator for PV systems using PVLib's ModelChain and weather data.
    """

    def __init__(
        self,
        start: dt.date,
        end: dt.date,
        modelchain: pvlib.modelchain.ModelChain,
        weather: pd.DataFrame | None = None,
        timeout: int = 60,
        retry_count: int = 2,
        retry_backoff_seconds: float = 1.0,
        scaling: dict[pd.Period, float] | None = None,
        **kwargs,
    ):
        """
        Initialize the simulator with a ModelChain and weather DataFrame.

        Args:
            modelchain: An instance of pvlib.modelchain.ModelChain.
            weather: Weather data as a pandas DataFrame on a 15-minute index. When given,
                nothing is downloaded. Use ``prepare_supplied_weather`` to turn hourly
                weather into quarter hours.
            scaling: Factor per month (keyed by monthly period, local time) that the
                simulated production is multiplied with.

        Raises:
            ValueError: If the timestamps of ``weather`` are not 15 minutes apart.
        """
        super().__init__(**kwargs)

        if weather is not None:
            steps = weather.index.to_series().diff().iloc[1:]
            if (steps != pd.Timedelta(minutes=15)).any():
                raise ValueError(
                    "Weather must be on a 15-minute index; use prepare_supplied_weather to "
                    "turn hourly weather into quarter hours."
                )

        self.start = start
        self.end = end
        self.modelchain = modelchain
        self.weather = weather
        self.timeout = timeout
        self.retry_count = retry_count
        self.retry_backoff_seconds = retry_backoff_seconds
        self.scaling = scaling

    def simulate(self, **kwargs) -> pd.Series:
        """
        Run the simulation and return the resulting AC energy series.

        Returns:
            pd.Series: Simulated AC energy in kWh for each timestep.

        Raises:
            ValueError: If the AC power result is None.
        """
        # Run model
        self.modelchain.run_model(self.weather)

        results = self.modelchain.results
        ac = results.ac

        if ac is None:
            raise ValueError("AC power is None")

        # Convert W to kWh
        energy = ac * 0.25 / 1000

        scaling = self.scaling
        if scaling:
            index = typing.cast(pd.DatetimeIndex, energy.index)
            months = index.tz_localize(None).to_period("M")
            factors = [scaling.get(month, 1.0) for month in months]
            energy = energy * factors

        energy.name = None

        return energy

    @classmethod
    def from_pydantic(cls, input_: PVLibSimulationInput) -> "PVLibSimulator":
        """
        Create a PVLibSimulator instance from a PVLibSimulationInput model.

        Args:
            input_: A PVLibSimulationInput instance.

        Returns:
            PVLibSimulator: An initialized simulator.
        """
        mc: ModelChain = to_pv(input_.modelchain)
        kwargs = input_.model_dump(exclude={"modelchain", "weather", "monthly_normal_ghi"})

        if input_.weather is not None:
            tz = input_.location_tz
            frame = input_.weather.to_pandas(timezone=tz)
            kwargs["weather"] = prepare_supplied_weather(frame, input_.start, input_.end, tz)
            if input_.monthly_normal_ghi is not None:
                kwargs["scaling"] = monthly_scaling_factors(
                    frame, input_.monthly_normal_ghi, input_.start, input_.end, tz
                )

        return cls(modelchain=mc, **kwargs)

    async def load_resources(self, session: ClientSession | None = None) -> None:
        if self.weather is not None:
            return
        weather = await get_weather(
            latitude=self.modelchain.location.latitude,
            longitude=self.modelchain.location.longitude,
            start=self.start,
            end=self.end,
            tz=self.modelchain.location.tz,
            timeout=self.timeout,
            retry_count=self.retry_count,
            retry_backoff_seconds=self.retry_backoff_seconds,
        )
        self.weather = weather
