"""Public OHLCV aggregation and plot-geometry preparation APIs."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ._lib import addr, checked_status, f64, i64, lib


class OHLCV(NamedTuple):
    timestamps: np.ndarray
    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray | None


class CandleGeometry(NamedTuple):
    vertices: np.ndarray
    wick_segments: np.ndarray
    up: np.ndarray


class OHLCGeometry(NamedTuple):
    range_segments: np.ndarray
    open_segments: np.ndarray
    close_segments: np.ndarray
    up: np.ndarray


def _time_values(timestamps) -> tuple[np.ndarray, bool]:
    values = np.asarray(timestamps)
    is_datetime = np.issubdtype(values.dtype, np.datetime64)
    if is_datetime:
        converted = values.astype("datetime64[ns]")
        if np.any(np.isnat(converted)):
            raise ValueError("timestamps must not contain NaT or overflow datetime64[ns]")
        values = converted.astype(np.int64)
    return i64(values), is_datetime


def _interval_ns(interval) -> int:
    if isinstance(interval, (int, np.integer)):
        value = int(interval)
    else:
        try:
            import pandas as pd

            value = int(pd.Timedelta(interval).value)
        except (TypeError, ValueError) as exc:
            raise ValueError("interval must be a positive fixed duration") from exc
    if value <= 0:
        raise ValueError("interval must be positive")
    return value


def aggregate_ohlcv(
    timestamps,
    opens,
    highs,
    lows,
    closes,
    volumes=None,
    interval="1min",
    origin=0,
) -> OHLCV:
    """Aggregate sorted bars into fixed-width, left-labelled OHLC(V) buckets.

    Datetime inputs and duration strings use nanoseconds internally. Integer
    timestamps require an integer interval in the same unit.
    """
    times, is_datetime = _time_values(timestamps)
    if times.ndim != 1:
        raise ValueError("timestamps must be one-dimensional")
    if not is_datetime and not isinstance(interval, (int, np.integer)):
        raise ValueError("integer timestamps require an integer interval")
    n = times.size
    arrays = [f64(values) for values in (opens, highs, lows, closes)]
    if any(values.ndim != 1 or values.size != n for values in arrays):
        raise ValueError("timestamps and O,H,L,C must be one-dimensional and equal length")
    if n > 1 and np.any(times[1:] < times[:-1]):
        raise ValueError("timestamps must be sorted in nondecreasing order")
    interval_value = _interval_ns(interval)
    if is_datetime and not isinstance(origin, (int, np.integer)):
        origin_value = int(np.datetime64(origin, "ns").astype(np.int64))
    else:
        origin_value = int(origin)
    int64 = np.iinfo(np.int64)
    if not int64.min <= origin_value <= int64.max:
        raise ValueError("origin must fit in int64")
    if n:
        first_delta = int(times[0]) - origin_value
        last_delta = int(times[-1]) - origin_value
        if not (
            int64.min <= first_delta <= int64.max
            and int64.min <= last_delta <= int64.max
        ):
            raise ValueError("timestamp minus origin would overflow int64")
    volume_values = None
    if volumes is not None:
        volume_values = f64(volumes)
        if volume_values.ndim != 1 or volume_values.size != n:
            raise ValueError("volumes must be one-dimensional and match timestamps")
    if n == 0:
        out_times = np.empty(0, dtype=np.int64)
        outputs = [np.empty(0, dtype=np.float64) for _ in range(4)]
        return OHLCV(
            out_times.astype("datetime64[ns]") if is_datetime else out_times,
            *outputs,
            None if volumes is None else np.empty(0, dtype=np.float64),
        )
    first_bucket = (int(times[0]) - origin_value) // interval_value
    last_bucket = (int(times[-1]) - origin_value) // interval_value
    first_label = origin_value + first_bucket * interval_value
    last_label = origin_value + last_bucket * interval_value
    if not (
        int64.min <= first_label <= int64.max
        and int64.min <= last_label <= int64.max
    ):
        raise ValueError("bucket label would overflow int64")
    capacity = min(n, last_bucket - first_bucket + 1)
    out_times = np.empty(capacity, dtype=np.int64)
    outputs = [np.full(capacity, np.nan) for _ in range(4)]
    common = [
        addr(times),
        *(addr(values) for values in arrays),
    ]
    if volumes is None:
        count = lib().mmf_aggregate_ohlc(
            *common,
            n,
            interval_value,
            origin_value,
            addr(out_times),
            *(addr(values) for values in outputs),
        )
        out_volumes = None
    else:
        out_volumes = np.zeros(capacity, dtype=np.float64)
        count = lib().mmf_aggregate_ohlcv(
            *common,
            addr(volume_values),
            n,
            interval_value,
            origin_value,
            addr(out_times),
            *(addr(values) for values in outputs),
            addr(out_volumes),
        )
        out_volumes = out_volumes[:count]
    if count < 0 or count > capacity:
        raise RuntimeError("Mojo aggregation kernel rejected invalid buffers")
    labels = out_times[:count]
    if is_datetime:
        labels = labels.astype("datetime64[ns]")
    return OHLCV(labels, *(values[:count] for values in outputs), out_volumes)


def resample_ohlcv(
    data,
    rule,
    *,
    origin="start_day",
    offset=None,
    drop_empty=True,
):
    """Specialized DataFrame OHLCV resampler backed by the Mojo aggregation kernel."""
    import pandas as pd

    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expect data as DataFrame")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("Expect data.index as DatetimeIndex")
    columns = ("Open", "High", "Low", "Close", "Volume")
    if all(name.lower() in data.columns for name in columns[:4]):
        columns = tuple(name.lower() for name in columns)
    required = columns[:4]
    missing = [name for name in required if name not in data.columns]
    if missing:
        raise ValueError(f"Column {missing[0]!r} NOT FOUND in Input DataFrame")
    frame = data if data.index.is_monotonic_increasing else data.sort_index()
    interval = _interval_ns(rule)
    index_unit = frame.index.unit
    unit_ns = {"s": 1_000_000_000, "ms": 1_000_000, "us": 1_000, "ns": 1}[
        index_unit
    ]
    first_ns = int(frame.index[0].value) if len(frame) else 0
    if origin == "epoch":
        origin_ns = 0
    elif origin == "start":
        origin_ns = first_ns
    elif origin == "start_day":
        origin_ns = int(frame.index[0].normalize().value) if len(frame) else 0
    else:
        origin_ns = int(pd.Timestamp(origin).value)
    if offset is not None:
        origin_ns += int(pd.Timedelta(offset).value)
    if interval % unit_ns:
        raise ValueError(f"rule {rule!r} is incompatible with index unit {index_unit!r}")
    times = frame.index.asi8
    interval_value = interval // unit_ns
    origin_value = origin_ns // unit_ns
    volume_name = columns[4]
    result = aggregate_ohlcv(
        times,
        *(frame[name].to_numpy() for name in required),
        volumes=frame[volume_name].to_numpy() if volume_name in frame else None,
        interval=interval_value,
        origin=origin_value,
    )
    result_columns = list(required)
    values = [result.opens, result.highs, result.lows, result.closes]
    if result.volumes is not None:
        result_columns.append(volume_name)
        values.append(result.volumes)
    labels = result.timestamps.view(f"datetime64[{index_unit}]")
    index = pd.DatetimeIndex(labels)
    if frame.index.tz is not None:
        index = index.tz_localize("UTC").tz_convert(frame.index.tz)
    output = pd.DataFrame(dict(zip(result_columns, values)), index=index)
    if not drop_empty and len(output):
        full_index = pd.date_range(
            output.index[0], output.index[-1], freq=pd.Timedelta(interval)
        ).as_unit(frame.index.unit)
        output = output.reindex(full_index)
        if result.volumes is not None:
            output[volume_name] = output[volume_name].fillna(0.0)
    return output


def _checked_ohlc(dates, opens, highs, lows, closes):
    arrays = [f64(values) for values in (dates, opens, highs, lows, closes)]
    n = arrays[0].size
    if any(values.ndim != 1 or values.size != n for values in arrays):
        raise ValueError("dates and O,H,L,C must be one-dimensional and equal length")
    missing = [np.isnan(values) for values in arrays[1:]]
    if not all(np.array_equal(missing[0], mask) for mask in missing[1:]):
        raise ValueError("O,H,L,C must have the same missing data!")
    return arrays


def prepare_candles(dates, opens, highs, lows, closes, width=0.6) -> CandleGeometry:
    """Build candle polygon and wick arrays without creating matplotlib artists."""
    dates, opens, highs, lows, closes = _checked_ohlc(
        dates, opens, highs, lows, closes
    )
    n = dates.size
    vertices = np.empty((n, 4, 2), dtype=np.float64)
    segments = np.empty((2 * n, 2, 2), dtype=np.float64)
    up = np.empty(n, dtype=np.bool_)
    if n:
        status = lib().mmf_candle_geometry(
            *(addr(values) for values in (dates, opens, highs, lows, closes)),
            n,
            float(width) / 2.0,
            addr(vertices),
            addr(segments),
            addr(up),
        )
        checked_status(status, "candlestick geometry")
    return CandleGeometry(vertices, segments, up)


def prepare_ohlc(dates, opens, highs, lows, closes, ticksize=0.35) -> OHLCGeometry:
    """Build the three segment arrays needed by an OHLC-bar plot."""
    dates, opens, highs, lows, closes = _checked_ohlc(
        dates, opens, highs, lows, closes
    )
    n = dates.size
    ranges = np.empty((n, 2, 2), dtype=np.float64)
    open_segments = np.empty_like(ranges)
    close_segments = np.empty_like(ranges)
    up = np.empty(n, dtype=np.bool_)
    if n:
        status = lib().mmf_ohlc_geometry(
            *(addr(values) for values in (dates, opens, highs, lows, closes)),
            n,
            float(ticksize),
            addr(ranges),
            addr(open_segments),
            addr(close_segments),
            addr(up),
        )
        checked_status(status, "OHLC geometry")
    return OHLCGeometry(ranges, open_segments, close_segments, up)


def rolling_mean(values, period) -> np.ndarray:
    """Match ``pandas.Series(values).rolling(period).mean()``."""
    values = f64(values)
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if not isinstance(period, (int, np.integer)) or period <= 0:
        raise ValueError("period must be a positive integer")
    result = np.full(values.size, np.nan)
    if values.size:
        status = lib().mmf_rolling_mean(
            addr(values), values.size, int(period), addr(result)
        )
        checked_status(status, "rolling mean")
    return result


def exponential_moving_average(values, span) -> np.ndarray:
    """Match pandas EWM with ``span=span, adjust=False``."""
    values = f64(values)
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if not isinstance(span, (int, np.integer)) or span <= 0:
        raise ValueError("span must be a positive integer")
    result = np.empty(values.size, dtype=np.float64)
    if values.size:
        status = lib().mmf_ema(addr(values), values.size, int(span), addr(result))
        checked_status(status, "exponential moving average")
    return result
