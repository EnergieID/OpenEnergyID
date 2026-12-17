"""Forecasts with a realistic error, for simulating systems that plan ahead (such as a smart battery)."""

from .load import LoadForecaster
from .pv import clear_sky_envelope, downscale_pv, generate_pv_forecast

__all__ = ["LoadForecaster", "clear_sky_envelope", "downscale_pv", "generate_pv_forecast"]
