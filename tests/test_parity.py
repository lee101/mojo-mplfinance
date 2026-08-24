from itertools import cycle

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

import mplfinance
from mplfinance import _arg_validators as upstream_args
from mplfinance import _utils as upstream_utils
from mplfinance import plotting as upstream_plotting

import mojo_mplfinance as mmf
from mojo_mplfinance import plotting as mojo_plotting


def sample_frame(n=1000, seed=0):
    rng = np.random.default_rng(seed)
    index = pd.date_range("2024-01-02 09:30:00", periods=n, freq="s")
    close = 100 + rng.normal(scale=0.1, size=n).cumsum()
    opens = close + rng.normal(scale=0.04, size=n)
    highs = np.maximum(opens, close) + rng.random(n) * 0.2
    lows = np.minimum(opens, close) - rng.random(n) * 0.2
    volume = rng.integers(1, 1000, size=n).astype(float)
    return pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": close,
            "Volume": volume,
        },
        index=index,
    )


def assert_frame_equal_values(got, expected):
    pd.testing.assert_index_equal(got.index, expected.index)
    assert list(got.columns) == list(expected.columns)
    assert np.allclose(got.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_real_upstream_is_installed():
    assert mplfinance.__version__ == "0.12.10b0"


def test_aggregate_ohlcv_matches_pandas_resample():
    frame = sample_frame()
    got = mmf.resample_ohlcv(frame, "1min", origin="start_day")
    expected = frame.resample("1min", origin="start_day").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    )
    assert_frame_equal_values(got, expected)


def test_array_aggregate_ohlc_without_volume():
    frame = sample_frame(65)
    got = mmf.aggregate_ohlcv(
        frame.index.to_numpy(),
        frame.Open,
        frame.High,
        frame.Low,
        frame.Close,
        interval="1min",
    )
    expected = frame.drop(columns="Volume").resample("1min").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    )
    assert got.volumes is None
    assert np.array_equal(got.timestamps, expected.index.to_numpy())
    assert np.allclose(
        np.column_stack(got[1:5]), expected.to_numpy(), equal_nan=True
    )


def test_aggregate_nan_semantics_match_pandas():
    frame = sample_frame(20)
    frame.iloc[[0, 1, 7], 0] = np.nan
    frame.iloc[[3, 8], 1] = np.nan
    frame.iloc[[4, 9], 2] = np.nan
    frame.iloc[[5, 10], 3] = np.nan
    frame.iloc[[2, 6, 11], 4] = np.nan
    got = mmf.resample_ohlcv(frame, "10s")
    expected = frame.resample("10s").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    )
    assert_frame_equal_values(got, expected)


def test_aggregate_simd_tail_matches_pandas():
    frame = sample_frame(17)
    frame.iloc[[0, 8, 9, 16], 1:] = np.nan
    got = mmf.resample_ohlcv(frame, "9s")
    expected = frame.resample("9s").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    )
    assert_frame_equal_values(got, expected)


def test_resample_sorts_and_can_retain_empty_buckets():
    frame = sample_frame(4).iloc[[3, 0, 1, 2]]
    frame.index = pd.DatetimeIndex(
        [
            "2024-01-02 09:32",
            "2024-01-02 09:30",
            "2024-01-02 09:30:10",
            "2024-01-02 09:30:20",
        ]
    )
    got = mmf.resample_ohlcv(frame, "1min", drop_empty=False)
    expected = frame.sort_index().resample("1min").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }
    )
    assert_frame_equal_values(got, expected)


def test_resample_lowercase_timezone_and_offset():
    frame = sample_frame(100).rename(columns=str.lower).tz_localize("US/Eastern")
    got = mmf.resample_ohlcv(frame, "30s", offset="5s")
    expected = frame.resample("30s", offset="5s").agg(
        {
            "open": "first",
            "high": "max",
            "low": "min",
            "close": "last",
            "volume": "sum",
        }
    )
    assert_frame_equal_values(got, expected)


def test_resample_subresolution_rule_errors_like_pandas():
    frame = sample_frame(4)
    frame.index = pd.date_range("2024-01-02", periods=4, freq="us")
    with pytest.raises(ValueError):
        mmf.resample_ohlcv(frame, "1500ns")
    with pytest.raises(ValueError):
        frame.resample("1500ns")


def test_array_aggregation_rejects_unsorted_input():
    values = np.arange(3.0)
    with pytest.raises(ValueError, match="sorted"):
        mmf.aggregate_ohlcv([2, 1, 3], values, values, values, values, interval=1)


def test_ffi_conversions_reject_lossy_values():
    values = np.arange(3.0)
    with pytest.raises(TypeError, match="complex"):
        mmf.prepare_candles(values, values + 1j, values, values, values)
    with pytest.raises(ValueError, match="exact float64"):
        mmf.rolling_mean(np.array([2**53 + 1], dtype=np.int64), 1)
    with pytest.raises(ValueError, match="fit in int64"):
        mmf.aggregate_ohlcv(
            np.array([2**63], dtype=np.uint64),
            values[:1],
            values[:1],
            values[:1],
            values[:1],
            interval=1,
        )


def test_aggregation_rejects_unsafe_timestamp_arithmetic():
    value = np.array([1.0])
    with pytest.raises(ValueError, match="overflow int64"):
        mmf.aggregate_ohlcv(
            np.array([np.iinfo(np.int64).max], dtype=np.int64),
            value,
            value,
            value,
            value,
            interval=1,
            origin=np.iinfo(np.int64).min,
        )


def test_aggregation_handles_last_int64_timestamp_without_bucket_overflow():
    value = np.array([1.0])
    result = mmf.aggregate_ohlcv(
        np.array([np.iinfo(np.int64).max], dtype=np.int64),
        value,
        value,
        value,
        value,
        interval=1,
    )
    assert result.timestamps[0] == np.iinfo(np.int64).max


def test_empty_array_aggregation():
    empty = np.array([], dtype=float)
    got = mmf.aggregate_ohlcv(
        np.array([], dtype="datetime64[ns]"),
        empty,
        empty,
        empty,
        empty,
        empty,
        interval="1min",
    )
    assert all(values is None or values.size == 0 for values in got)


def test_candle_geometry_matches_upstream_formulas():
    frame = sample_frame(50)
    dates = np.arange(len(frame), dtype=float)
    width = 0.61
    got = mmf.prepare_candles(
        dates, frame.Open, frame.High, frame.Low, frame.Close, width
    )
    half = width / 2
    expected_vertices = np.array(
        [
            ((date - half, opn), (date - half, close), (date + half, close), (date + half, opn))
            for date, opn, close in zip(dates, frame.Open, frame.Close)
        ]
    )
    low_segments = [
        ((date, low), (date, min(opn, close)))
        for date, low, opn, close in zip(dates, frame.Low, frame.Open, frame.Close)
    ]
    high_segments = [
        ((date, high), (date, max(opn, close)))
        for date, high, opn, close in zip(dates, frame.High, frame.Open, frame.Close)
    ]
    assert np.array_equal(got.vertices, expected_vertices)
    assert np.array_equal(got.wick_segments, np.array(low_segments + high_segments))
    assert np.array_equal(got.up, frame.Open.to_numpy() < frame.Close.to_numpy())


def test_geometry_simd_tail():
    n = 17
    dates = np.arange(n, dtype=float)
    opens = dates + 1.0
    highs = dates + 3.0
    lows = dates - 1.0
    closes = dates + 2.0
    candles = mmf.prepare_candles(dates, opens, highs, lows, closes, width=0.6)
    ohlc = mmf.prepare_ohlc(dates, opens, highs, lows, closes, ticksize=0.35)
    assert np.array_equal(candles.vertices[:, 3, 1], opens)
    assert np.array_equal(candles.wick_segments[n:, 0, 1], highs)
    assert np.array_equal(ohlc.range_segments[:, 0, 1], lows)
    assert np.array_equal(ohlc.close_segments[:, 1, 0], dates + 0.35)
    assert candles.up.all()
    assert ohlc.up.all()


@pytest.mark.parametrize("n", [32_767, 32_771])
def test_large_geometry_with_simd_remainder(n):
    dates = np.arange(n, dtype=float)
    opens = dates + 1.0
    highs = dates + 3.0
    lows = dates - 1.0
    closes = dates + 2.0
    candles = mmf.prepare_candles(dates, opens, highs, lows, closes)
    ohlc = mmf.prepare_ohlc(dates, opens, highs, lows, closes)
    assert np.array_equal(candles.vertices[:, 0, 0], dates - 0.3)
    assert np.array_equal(candles.wick_segments[n:, 1, 1], closes)
    assert np.array_equal(ohlc.range_segments[:, 1, 1], highs)
    assert np.array_equal(ohlc.open_segments[:, 0, 0], dates - 0.35)
    assert candles.up.all()
    assert ohlc.up.all()


def collection_config():
    return {
        "_width_config": {
            "candle_width": 0.61,
            "candle_linewidth": 0.8,
            "ohlc_ticksize": 0.35,
            "ohlc_linewidth": 0.9,
            "line_width": 1.2,
        },
        "marketcolor_overrides": None,
        "mco_faceonly": False,
    }


def marketcolors():
    return {
        "candle": {"up": "green", "down": "red"},
        "edge": {"up": "darkgreen", "down": "darkred"},
        "wick": {"up": "lime", "down": "maroon"},
        "ohlc": {"up": "blue", "down": "orange"},
        "volume": {"up": "green", "down": "red"},
        "vcedge": {"up": "green", "down": "red"},
        "vcdopcod": False,
        "alpha": 0.9,
    }


def test_candlestick_collections_match_upstream():
    frame = sample_frame(40)
    dates = np.arange(len(frame), dtype=float)
    args = (
        dates,
        frame.Open.to_numpy(),
        frame.High.to_numpy(),
        frame.Low.to_numpy(),
        frame.Close.to_numpy(),
    )
    got = mmf._construct_candlestick_collections(
        *args, marketcolors=marketcolors(), config=collection_config()
    )
    expected = upstream_utils._construct_candlestick_collections(
        *args, marketcolors=marketcolors(), config=collection_config()
    )
    assert np.array_equal(np.asarray(got[0].get_segments()), np.asarray(expected[0].get_segments()))
    got_paths = np.asarray([path.vertices for path in got[1].get_paths()])
    expected_paths = np.asarray([path.vertices for path in expected[1].get_paths()])
    assert np.array_equal(got_paths, expected_paths)
    assert np.array_equal(got[0].get_colors(), expected[0].get_colors())
    assert np.array_equal(got[1].get_facecolors(), expected[1].get_facecolors())
    assert np.array_equal(got[1].get_edgecolors(), expected[1].get_edgecolors())


def test_ohlc_collections_match_upstream():
    frame = sample_frame(40)
    dates = np.arange(len(frame), dtype=float)
    args = (
        dates,
        frame.Open.to_numpy(),
        frame.High.to_numpy(),
        frame.Low.to_numpy(),
        frame.Close.to_numpy(),
    )
    got = mmf._construct_ohlc_collections(
        *args, marketcolors=marketcolors(), config=collection_config()
    )
    expected = upstream_utils._construct_ohlc_collections(
        *args, marketcolors=marketcolors(), config=collection_config()
    )
    for ours, theirs in zip(got, expected):
        assert np.array_equal(np.asarray(ours.get_segments()), np.asarray(theirs.get_segments()))
        assert np.array_equal(ours.get_colors(), theirs.get_colors())
        assert np.array_equal(ours.get_linewidths(), theirs.get_linewidths())


def test_hollow_candlestick_collections_match_upstream():
    frame = sample_frame(40)
    dates = np.arange(len(frame), dtype=float)
    args = (
        dates,
        frame.Open.to_numpy(),
        frame.High.to_numpy(),
        frame.Low.to_numpy(),
        frame.Close.to_numpy(),
    )
    colors = marketcolors()
    colors["hollow"] = "none"
    got = mmf._construct_hollow_candlestick_collections(
        *args, marketcolors=colors, config=collection_config()
    )
    expected = upstream_utils._construct_hollow_candlestick_collections(
        *args, marketcolors=colors, config=collection_config()
    )
    assert np.array_equal(
        np.asarray(got[0].get_segments()), np.asarray(expected[0].get_segments())
    )
    got_paths = np.asarray([path.vertices for path in got[1].get_paths()])
    expected_paths = np.asarray([path.vertices for path in expected[1].get_paths()])
    assert np.array_equal(got_paths, expected_paths)
    assert np.array_equal(got[0].get_colors(), expected[0].get_colors())
    assert np.array_equal(got[1].get_facecolors(), expected[1].get_facecolors())


@pytest.mark.parametrize("ptype", ["candle", "hollow_and_filled", "ohlc"])
def test_construct_mpf_collections_dispatch_matches_upstream(ptype):
    frame = sample_frame(12)
    dates = np.arange(len(frame), dtype=float)
    config = collection_config()
    colors = marketcolors()
    colors["hollow"] = "none"
    style = {"marketcolors": colors}
    args = (
        ptype,
        dates,
        dates,
        frame.Open.to_numpy(),
        frame.High.to_numpy(),
        frame.Low.to_numpy(),
        frame.Close.to_numpy(),
        frame.Volume.to_numpy(),
        config,
        style,
    )
    got = mmf._construct_mpf_collections(*args)
    expected = upstream_utils._construct_mpf_collections(*args)
    assert len(got) == len(expected)
    for ours, theirs in zip(got, expected):
        if isinstance(ours, plt.matplotlib.collections.PolyCollection):
            ours_values = np.asarray([path.vertices for path in ours.get_paths()])
            theirs_values = np.asarray([path.vertices for path in theirs.get_paths()])
        else:
            ours_values = np.asarray(ours.get_segments())
            theirs_values = np.asarray(theirs.get_segments())
        assert np.array_equal(ours_values, theirs_values)


def test_uint8_candle_colors_match_upstream():
    frame = sample_frame(4)
    dates = np.arange(len(frame), dtype=float)
    args = (
        dates,
        frame.Open.to_numpy(),
        frame.High.to_numpy(),
        frame.Low.to_numpy(),
        frame.Close.to_numpy(),
    )
    colors = marketcolors()
    colors["candle"] = {"up": (10, 120, 240), "down": (220, 30, 20)}
    got = mmf._construct_candlestick_collections(
        *args, marketcolors=colors, config=collection_config()
    )
    expected = upstream_utils._construct_candlestick_collections(
        *args, marketcolors=colors, config=collection_config()
    )
    assert np.array_equal(got[1].get_facecolors(), expected[1].get_facecolors())


@pytest.mark.parametrize("period", [2, 7, 30])
def test_rolling_mean_matches_pandas(period):
    values = sample_frame(500).Close.to_numpy(copy=True)
    values[[4, 100, 101]] = np.nan
    expected = pd.Series(values).rolling(period).mean().values
    assert np.allclose(mmf.rolling_mean(values, period), expected, equal_nan=True)


@pytest.mark.parametrize("span", [2, 7, 30])
def test_ema_matches_pandas(span):
    values = sample_frame(500).Close.to_numpy(copy=True)
    values[:2] = np.nan
    values[[20, 21, 200]] = np.nan
    expected = pd.Series(values).ewm(span=span, adjust=False).mean().values
    assert np.allclose(
        mmf.exponential_moving_average(values, span),
        expected,
        equal_nan=True,
        rtol=1e-14,
    )


def test_ema_all_nan_output_is_initialized():
    values = np.full(33, np.nan)
    assert np.isnan(mmf.exponential_moving_average(values, 7)).all()


def plot_config():
    return {
        "style": {},
        "mav": {"period": (3, 8), "shift": (0, 2)},
        "ema": {"period": (3, 8), "shift": (0, -1)},
        "_ma_color_cycle": cycle(("blue", "red")),
        "_width_config": {"line_width": 1.1},
    }


def test_plot_mav_and_ema_return_upstream_values():
    prices = sample_frame(100).Close.to_numpy()
    xdates = np.arange(prices.size)
    for ours_fn, theirs_fn in (
        (mojo_plotting._plot_mav, upstream_plotting._plot_mav),
        (mojo_plotting._plot_ema, upstream_plotting._plot_ema),
    ):
        ours_fig, ours_ax = plt.subplots()
        theirs_fig, theirs_ax = plt.subplots()
        ours = ours_fn(ours_ax, plot_config(), xdates, prices)
        theirs = theirs_fn(theirs_ax, plot_config(), xdates, prices)
        assert len(ours) == len(theirs)
        for got, expected in zip(ours, theirs):
            assert np.allclose(got, expected, equal_nan=True)
        plt.close(ours_fig)
        plt.close(theirs_fig)


def test_plot_mav_limits_periods_to_seven():
    prices = sample_frame(100).Close.to_numpy()
    config = plot_config()
    config["mav"] = tuple(range(2, 11))
    figure, axis = plt.subplots()
    result = mojo_plotting._plot_mav(
        axis, config, np.arange(prices.size), prices
    )
    assert len(result) == 7
    plt.close(figure)


@pytest.mark.parametrize("length", [1, 14, 99])
def test_atr_matches_upstream(length):
    frame = sample_frame(500)
    high = frame.High.to_numpy()
    low = frame.Low.to_numpy()
    close = frame.Close.to_numpy()
    got = mmf._calculate_atr(length, high, low, close)
    expected = upstream_utils._calculate_atr(
        length, high, low, close
    )
    assert got == pytest.approx(expected, rel=1e-14)


def test_atr_errors_match_upstream():
    values = np.arange(5.0)
    for length in (0, 5):
        with pytest.raises(ValueError):
            mmf._calculate_atr(length, values, values, values)
        with pytest.raises(ValueError):
            upstream_utils._calculate_atr(length, values, values, values)


def test_combine_adjacent_matches_upstream_and_mutation():
    original = [1.0, 2.0, -1.0, -3.0, -2.0, 5.0, -4.0]
    ours_input = original.copy()
    theirs_input = original.copy()
    assert mmf.combine_adjacent(ours_input) == upstream_utils.combine_adjacent(
        theirs_input
    )
    assert ours_input == theirs_input == []


def test_coalesce_volume_dates_matches_upstream():
    volumes = [10.0, 20.0, 5.0, 7.0, 9.0, 1.0]
    dates = list(pd.date_range("2024-01-01", periods=len(volumes)))
    indexes = [0, 2, 5]
    assert mmf.coalesce_volume_dates(
        volumes, dates, indexes
    ) == upstream_utils.coalesce_volume_dates(volumes, dates, indexes)


@pytest.mark.parametrize("previous", [False, True])
def test_updown_colors_match_upstream(previous):
    opens = [1.0, 3.0, np.nan, 2.0]
    closes = [2.0, 1.0, np.nan, 4.0]
    assert mmf._updown_colors(
        "g", "r", opens, closes, previous
    ) == upstream_utils._updown_colors("g", "r", opens, closes, previous)


def prep_config(**updates):
    config = {
        "columns": None,
        "volume": True,
        "tz_localize": True,
        "warn_too_much_data": 1_000_000,
        "type": "candle",
    }
    config.update(updates)
    return config


def test_check_and_prepare_data_matches_upstream():
    frame = sample_frame(20).tz_localize("UTC")
    ours = mmf._check_and_prepare_data(frame, prep_config())
    theirs = upstream_args._check_and_prepare_data(frame, prep_config())
    for got, expected in zip(ours, theirs):
        if got is None:
            assert expected is None
        else:
            assert np.array_equal(got, expected)


def test_check_and_prepare_data_lowercase_without_volume():
    frame = sample_frame(20).drop(columns="Volume").rename(columns=str.lower)
    config = prep_config(volume=False)
    ours = mmf._check_and_prepare_data(frame, config)
    theirs = upstream_args._check_and_prepare_data(frame, config)
    for got, expected in zip(ours, theirs):
        if got is None:
            assert expected is None
        else:
            assert np.array_equal(got, expected)
