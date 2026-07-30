"""Mojo acceleration for mplfinance OHLC aggregation and plot preparation."""

from ._arg_validators import _check_and_prepare_data
from ._utils import (
    _calculate_atr,
    _construct_candlestick_collections,
    _construct_hollow_candlestick_collections,
    _construct_mpf_collections,
    _construct_ohlc_collections,
    _updown_colors,
    coalesce_volume_dates,
    combine_adjacent,
)
from .data import (
    CandleGeometry,
    OHLCGeometry,
    OHLCV,
    aggregate_ohlcv,
    exponential_moving_average,
    prepare_candles,
    prepare_ohlc,
    resample_ohlcv,
    rolling_mean,
)

__all__ = [
    "CandleGeometry",
    "OHLCGeometry",
    "OHLCV",
    "aggregate_ohlcv",
    "exponential_moving_average",
    "prepare_candles",
    "prepare_ohlc",
    "resample_ohlcv",
    "rolling_mean",
]

__version__ = "0.1.0"
