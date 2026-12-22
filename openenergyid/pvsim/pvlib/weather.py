"""
Weather data utilities for PV simulation.

Provides functions to retrieve and process weather data for PV simulations,
including timezone-aware handling and leap year adjustments.
"""

import asyncio
import datetime as dt
import threading
import time
import typing
from collections import Counter, OrderedDict
from dataclasses import dataclass

import pandas as pd
import pvlib
import requests

WeatherCacheKey = tuple[float, float, str]
_WEATHER_CACHE_MAX_SIZE = 256


@dataclass
class _InFlightWeatherRequest:
    condition: threading.Condition
    ready: bool = False
    value: pd.DataFrame | None = None
    error: Exception | None = None


class _NormalYearWeatherCache:
    """Thread-safe LRU cache with single-flight loading per weather key."""

    def __init__(self, max_size: int = _WEATHER_CACHE_MAX_SIZE) -> None:
        self._max_size = max_size
        self._cache: OrderedDict[WeatherCacheKey, pd.DataFrame] = OrderedDict()
        self._in_flight: dict[WeatherCacheKey, _InFlightWeatherRequest] = {}
        self._lock = threading.Lock()

    def clear(self) -> None:
        """Remove all completed cache entries."""
        with self._lock:
            self._cache.clear()

    def get_or_load(
        self, key: WeatherCacheKey, loader: typing.Callable[[], pd.DataFrame]
    ) -> pd.DataFrame:
        creator = False

        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                return cached

            entry = self._in_flight.get(key)
            if entry is None:
                entry = _InFlightWeatherRequest(condition=threading.Condition(self._lock))
                self._in_flight[key] = entry
                creator = True
            else:
                while not entry.ready:
                    entry.condition.wait()

                if entry.error is not None:
                    raise entry.error
                if entry.value is None:
                    raise RuntimeError("Weather cache load completed without a value.")
                return entry.value

        if not creator:
            raise RuntimeError("Unreachable cache loading state.")

        try:
            value = loader()
        except Exception as exc:
            with self._lock:
                entry.error = exc
                entry.ready = True
                self._in_flight.pop(key, None)
                entry.condition.notify_all()
            raise

        with self._lock:
            self._cache[key] = value
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_size:
                self._cache.popitem(last=False)

            entry.value = value
            entry.ready = True
            self._in_flight.pop(key, None)
            entry.condition.notify_all()

        return value


_NORMAL_YEAR_WEATHER_CACHE = _NormalYearWeatherCache()


def get_utc_offset_on_1_jan(timezone: str) -> int:
    """
    Get the UTC offset in hours for the given timezone on January 1st.

    Args:
        timezone: The timezone string (e.g., "Europe/Amsterdam").

    Returns:
        The UTC offset in hours as an integer.

    Raises:
        ValueError: If the UTC offset cannot be determined.
    """
    jan_first = pd.Timestamp("2020-01-01 00:00:00", tz=timezone)
    utc_offset = jan_first.utcoffset()
    if utc_offset is None:
        raise ValueError(f"Could not determine UTC offset for timezone {timezone}")
    return int(utc_offset.total_seconds() / 3600)


def clear_weather_cache() -> None:
    """Clear the process-local PVGIS normal-year weather cache."""
    _NORMAL_YEAR_WEATHER_CACHE.clear()


def _download_normal_year_weather_sync(
    latitude: float,
    longitude: float,
    tz: str,
    timeout: int,
) -> pd.DataFrame:
    """
    Retrieve and process weather data for the specified location and date range.

    Downloads a "normal year" TMY dataset from PVGIS, aligns it to the requested
    date range and timezone, and handles leap year adjustments.

    Args:
        latitude: Latitude of the location.
        longitude: Longitude of the location.
        tz: Timezone string.
        timeout: PVGIS request timeout in seconds.

    Returns:
        A pandas DataFrame indexed by timestamp with normal-year weather data.
    """
    # Get a "normal year" from pvgis, it will be indexed in 1990
    utc_offset = get_utc_offset_on_1_jan(tz)
    weather = pvlib.iotools.get_pvgis_tmy(
        latitude=latitude,
        longitude=longitude,
        timeout=timeout,
        roll_utc_offset=utc_offset,
    )[0]
    weather = typing.cast(pd.DataFrame, weather)
    weather = weather.tz_convert(tz)
    weather.index.name = None
    return weather


def _materialize_weather_for_range_sync(
    normal_year_weather: pd.DataFrame, start: dt.date, end: dt.date, tz: str
) -> pd.DataFrame:
    """
    Align cached normal-year weather to the requested date range.

    Args:
        normal_year_weather: Cached normal-year weather for the site.
        start: Start date (inclusive).
        end: End date (exclusive).
        tz: Timezone string.

    Returns:
        A pandas DataFrame indexed by timestamp with weather data.
    """
    weather = normal_year_weather.copy()

    # Check if 29 februari is included in the weather data
    weather_index = typing.cast(pd.DatetimeIndex, weather.index)
    leap_included = "02-29" in weather_index.strftime("%m-%d").unique()

    # Construct our desired index
    new_index = pd.date_range(start, end, freq="15min", tz=tz)
    temp_df = pd.DataFrame(index=new_index)
    # Add a key that doesn't contain year
    temp_df["tkey"] = new_index.tz_convert("UTC").strftime("%m-%dT%H:%M:%S%z")
    temp_df["timestamp"] = new_index
    if not leap_included:
        # Replace all tkey's starting with "02-29" with "02-28"
        temp_df.loc[temp_df.tkey.str.startswith("02-29"), "tkey"] = temp_df.loc[
            temp_df.tkey.str.startswith("02-29"), "tkey"
        ].str.replace("02-29", "02-28")

    # Add the key to the weather frame and join
    weather["tkey"] = weather_index.tz_convert("UTC").strftime("%m-%dT%H:%M:%S%z")
    df = (
        pd.merge(temp_df, weather, on="tkey", how="left")
        .set_index("timestamp")
        .drop(columns=["tkey"])
    )

    # Interpolate and drop last value
    df = df.interpolate(method="time")
    df = df.iloc[:-1]

    return df


def _load_normal_year_weather_with_retry_sync(
    latitude: float,
    longitude: float,
    tz: str,
    timeout: int,
    retry_count: int,
    retry_backoff_seconds: float,
) -> pd.DataFrame:
    """Download normal-year weather with retry logic for transient failures."""
    transient_exceptions = (requests.Timeout, requests.ConnectionError)

    for attempt in range(retry_count + 1):
        try:
            return _download_normal_year_weather_sync(
                latitude=latitude,
                longitude=longitude,
                tz=tz,
                timeout=timeout,
            )
        except transient_exceptions:
            if attempt == retry_count:
                raise

            delay = retry_backoff_seconds * (2**attempt)
            time.sleep(delay)

    raise RuntimeError("Unreachable retry loop state")


def _get_cached_normal_year_weather_sync(
    latitude: float,
    longitude: float,
    tz: str,
    timeout: int,
    retry_count: int,
    retry_backoff_seconds: float,
) -> pd.DataFrame:
    """Load normal-year weather from the shared cache or fetch on cache miss."""
    key: WeatherCacheKey = (latitude, longitude, tz)
    return _NORMAL_YEAR_WEATHER_CACHE.get_or_load(
        key,
        lambda: _load_normal_year_weather_with_retry_sync(
            latitude=latitude,
            longitude=longitude,
            tz=tz,
            timeout=timeout,
            retry_count=retry_count,
            retry_backoff_seconds=retry_backoff_seconds,
        ),
    )


def _get_weather_sync(
    latitude: float,
    longitude: float,
    start: dt.date,
    end: dt.date,
    tz: str,
    timeout: int,
    retry_count: int,
    retry_backoff_seconds: float,
) -> pd.DataFrame:
    """Load request-specific weather using cached normal-year weather when available."""
    normal_year_weather = _get_cached_normal_year_weather_sync(
        latitude=latitude,
        longitude=longitude,
        tz=tz,
        timeout=timeout,
        retry_count=retry_count,
        retry_backoff_seconds=retry_backoff_seconds,
    )
    return _materialize_weather_for_range_sync(
        normal_year_weather=normal_year_weather,
        start=start,
        end=end,
        tz=tz,
    )


async def get_weather(
    latitude: float,
    longitude: float,
    start: dt.date,
    end: dt.date,
    tz: str,
    timeout: int = 30,
    retry_count: int = 2,
    retry_backoff_seconds: float = 1.0,
) -> pd.DataFrame:
    """
    Retrieve weather data asynchronously using shared cached normal-year weather.

    Args:
        latitude: Latitude of the location.
        longitude: Longitude of the location.
        start: Start date (inclusive).
        end: End date (exclusive).
        tz: Timezone string.
        timeout: PVGIS request timeout in seconds per attempt.
        retry_count: Number of retries after the initial failed attempt.
        retry_backoff_seconds: Base delay in seconds for exponential retry backoff.

    Returns:
        A pandas DataFrame indexed by timestamp with weather data.
    """
    return await asyncio.to_thread(
        _get_weather_sync,
        latitude,
        longitude,
        start,
        end,
        tz,
        timeout,
        retry_count,
        retry_backoff_seconds,
    )


SUPPLIED_WEATHER_REQUIRED_COLUMNS = ("ghi", "dni", "dhi")
"""Irradiance columns (W/m²) a supplied weather frame must have."""

SUPPLIED_WEATHER_OPTIONAL_COLUMNS = ("temp_air", "wind_speed")
"""Columns a supplied weather frame may have; pvlib uses 20 °C and 0 m/s without them."""

MAX_GAP_HOURS = 3
"""Longest run of missing hours in supplied weather that is interpolated rather than refused."""


def _hourly_supplied_weather(
    frame: pd.DataFrame,
    start: dt.date,
    end: dt.date,
    tz: str,
    max_gap_hours: int = MAX_GAP_HOURS,
) -> pd.DataFrame:
    """Supplied hourly weather on a complete hourly grid over the simulated period.

    Each value is the mean of the hour that ends at its timestamp, so the grid runs from
    one hour after ``start`` up to and including ``end`` (both local midnight in ``tz``).
    Runs of up to ``max_gap_hours`` missing hours are interpolated in time. An optional
    column without a single value in the period is dropped, as if it was not supplied.

    Raises:
        ValueError: on a missing or unknown column, missing coverage of the period, or a
            longer gap.
    """
    columns = set(frame.columns)
    missing = [col for col in SUPPLIED_WEATHER_REQUIRED_COLUMNS if col not in columns]
    if missing:
        raise ValueError(f"Supplied weather lacks the column(s) {', '.join(missing)}.")
    allowed = set(SUPPLIED_WEATHER_REQUIRED_COLUMNS) | set(SUPPLIED_WEATHER_OPTIONAL_COLUMNS)
    unknown = sorted(columns - allowed)
    if unknown:
        raise ValueError(
            f"Supplied weather has unknown column(s) {', '.join(unknown)}; "
            f"allowed are {', '.join(sorted(allowed))}."
        )

    index = typing.cast(pd.DatetimeIndex, frame.index)
    if index.tz is None:
        raise ValueError("Supplied weather needs a timezone-aware index.")
    weather = frame.tz_convert(tz).sort_index()
    weather = weather[~weather.index.duplicated(keep="last")].astype(float)

    first = pd.Timestamp(start, tz=tz) + pd.Timedelta(hours=1)
    last = pd.Timestamp(end, tz=tz)
    grid = pd.date_range(first, last, freq="1h")
    off_grid = weather.index.difference(grid)
    off_grid = off_grid[(off_grid >= first) & (off_grid <= last)]
    if len(off_grid) > 0:
        raise ValueError(
            f"Supplied weather must be hourly; {off_grid[0].isoformat()} is not on the hour."
        )

    weather = weather.reindex(grid)
    if weather.empty:
        raise ValueError("Supplied weather is empty for the simulated period.")
    empty_optional = [
        col
        for col in SUPPLIED_WEATHER_OPTIONAL_COLUMNS
        if col in weather.columns and weather[col].isna().all()
    ]
    weather = weather.drop(columns=empty_optional)
    filled = weather.interpolate(method="time", limit_area="inside")
    for column in weather.columns:
        missing_hours = weather[column].isna()
        if not missing_hours.any():
            continue
        runs = (missing_hours != missing_hours.shift()).cumsum()[missing_hours]
        for _, run in runs.groupby(runs):
            run_start, run_end = run.index[0], run.index[-1]
            at_edge = run_start == grid[0] or run_end == grid[-1]
            if at_edge or len(run) > max_gap_hours:
                interval_start = (run_start - pd.Timedelta(hours=1)).isoformat()
                raise ValueError(
                    f"Supplied weather lacks {column} for {len(run)} hour(s) from "
                    f"{interval_start} to {run_end.isoformat()}"
                    + (
                        " at the edge of the simulated period."
                        if at_edge
                        else f"; at most {max_gap_hours} missing hours are interpolated."
                    )
                )
    return filled


def prepare_supplied_weather(
    frame: pd.DataFrame,
    start: dt.date,
    end: dt.date,
    tz: str,
    max_gap_hours: int = MAX_GAP_HOURS,
) -> pd.DataFrame:
    """Turn supplied hourly weather into the quarter-hourly frame the simulation runs on.

    ``frame`` holds hourly values, each the mean of the hour that ends at its timestamp
    (irradiance in W/m²). Each value is placed at the middle of its hour, interpolated in
    time to quarter hours, and clipped to ``[start, end)``. The first and last quarter
    hours, before the first and after the last hour's middle, take the nearest value.

    Args:
        frame: Weather with columns ``ghi``, ``dni``, ``dhi`` and optionally ``temp_air``
            and ``wind_speed``, on a timezone-aware hourly index.
        start: Start date (inclusive), local to ``tz``.
        end: End date (exclusive), local to ``tz``.
        tz: Timezone of the simulated location.
        max_gap_hours: Longest run of missing hours that is interpolated.

    Raises:
        ValueError: when the weather does not cover the period, has a longer gap, or has a
            missing or unknown column.
    """
    hourly = _hourly_supplied_weather(frame, start, end, tz, max_gap_hours)
    hourly_index = typing.cast(pd.DatetimeIndex, hourly.index)
    centred = hourly.set_axis(hourly_index - pd.Timedelta(minutes=30))
    quarter_index = pd.date_range(
        pd.Timestamp(start, tz=tz), pd.Timestamp(end, tz=tz), freq="15min"
    )[:-1]
    # The hours' middles run from 00:30 to 23:30, so interpolation leaves the edges of the
    # period empty: bfill gives 00:00 and 00:15 the first value, ffill gives 23:45 the last.
    weather = (
        centred.reindex(centred.index.union(quarter_index))
        .interpolate(method="time", limit_area="inside")
        .reindex(quarter_index)
        .ffill()
        .bfill()
    )
    irradiance = list(SUPPLIED_WEATHER_REQUIRED_COLUMNS)
    weather[irradiance] = weather[irradiance].clip(lower=0.0)
    weather.index.name = None
    return weather


def monthly_scaling_factors(
    frame: pd.DataFrame,
    monthly_normal_ghi: typing.Mapping[int, float],
    start: dt.date,
    end: dt.date,
    tz: str,
    max_gap_hours: int = MAX_GAP_HOURS,
) -> dict[pd.Period, float]:
    """Per-month factors that scale production on supplied weather to a normal year.

    The factor of a month is its normal global horizontal irradiation divided by the
    irradiation of the supplied weather in that month. A month only partly inside
    ``[start, end)`` is compared with the normal pro rata to the hours it covers.

    Scaling production by an irradiance ratio is an approximation: the irradiance on the
    tilted panels, and with it the production, does not change in exactly the same
    proportion as the horizontal irradiance. Over a month the difference is small.

    Args:
        frame: Supplied hourly weather, as for :func:`prepare_supplied_weather`.
        monthly_normal_ghi: Normal global horizontal irradiation per calendar month
            (1 to 12), in kWh/m².
        start: Start date (inclusive), local to ``tz``.
        end: End date (exclusive), local to ``tz``.
        tz: Timezone of the simulated location.
        max_gap_hours: Longest run of missing hours that is interpolated.

    Returns:
        A factor per month, keyed by its monthly period.

    Raises:
        ValueError: when a month lacks a normal or the supplied weather has no irradiance
            in a month.
    """
    hourly = _hourly_supplied_weather(frame, start, end, tz, max_gap_hours)
    # Each hour belongs to the month in which it starts.
    hour_starts = typing.cast(pd.DatetimeIndex, hourly.index) - pd.Timedelta(hours=1)
    months = hour_starts.tz_localize(None).to_period("M")
    ghi_kwh = (hourly["ghi"] / 1000).groupby(months).sum()
    hours = Counter(months)

    factors: dict[pd.Period, float] = {}
    for month, actual in ghi_kwh.items():
        month = typing.cast(pd.Period, month)
        normal = monthly_normal_ghi.get(month.month)
        if normal is None:
            raise ValueError(f"monthly_normal_ghi lacks month {month.month}.")
        if actual <= 0:
            raise ValueError(f"Supplied weather has no irradiance in {month}.")
        month_start = month.start_time.tz_localize(tz)
        month_end = (month + 1).start_time.tz_localize(tz)
        hours_in_month = (month_end - month_start) / pd.Timedelta(hours=1)
        expected = normal * hours[month] / hours_in_month
        factors[month] = float(expected / actual)
    return factors
