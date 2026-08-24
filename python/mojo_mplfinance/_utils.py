"""Covered mplfinance utility APIs, accelerated by Mojo."""

from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib import colors as mcolors
from matplotlib.path import Path

from ._lib import addr, checked_status, f64, i64, lib
from .data import prepare_candles, prepare_ohlc


def _check_input(opens, closes, highs, lows):
    if not (len(opens) == len(highs) == len(lows) == len(closes)):
        raise ValueError("O,H,L,C must have the same length!")
    masks = [np.where(np.isnan(values))[0] for values in (opens, highs, lows, closes)]
    if not all(len(mask) == len(masks[0]) for mask in masks):
        raise ValueError("O,H,L,C must have the same amount of missing data!")
    if not all(np.array_equal(mask, masks[0]) for mask in masks[1:]):
        raise ValueError("O,H,L,C must have the same missing data!")


def _calculate_atr(atr_length, highs, lows, closes):
    if atr_length < 1:
        raise ValueError("Specified atr_length may not be less than 1")
    if atr_length >= len(closes):
        raise ValueError(
            "Specified atr_length is larger than the length of the dataset: "
            + str(len(closes))
        )
    highs, lows, closes = (f64(values) for values in (highs, lows, closes))
    if any(values.ndim != 1 for values in (highs, lows, closes)):
        raise ValueError("highs, lows, and closes must be one-dimensional")
    if not (highs.size == lows.size == closes.size):
        raise ValueError("highs, lows, and closes must have the same length")
    return lib().mmf_atr(
        int(atr_length), addr(highs), addr(lows), addr(closes), closes.size
    )


def combine_adjacent(arr):
    values = f64(arr)
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if np.any(values == 0):
        raise ZeroDivisionError("float division by zero")
    sums = np.empty(values.size, dtype=np.float64)
    indexes = np.empty(values.size, dtype=np.int64)
    count = 0
    if values.size:
        count = lib().mmf_combine_adjacent(
            addr(values), values.size, addr(sums), addr(indexes)
        )
        if count < 0 or count > values.size:
            raise RuntimeError("Mojo adjacent-combination kernel rejected invalid buffers")
    if hasattr(arr, "clear"):
        arr.clear()
    return sums[:count].tolist(), indexes[:count].tolist()


def coalesce_volume_dates(in_volumes, in_dates, indexes):
    volumes = f64(in_volumes)
    group_indexes = i64(indexes)
    if volumes.ndim != 1 or group_indexes.ndim != 1:
        raise ValueError("volumes and indexes must be one-dimensional")
    if group_indexes.size and (
        group_indexes[0] < 0
        or np.any(group_indexes[1:] <= group_indexes[:-1])
        or group_indexes[-1] >= volumes.size
    ):
        raise ValueError("indexes must be sorted valid positions")
    output = np.empty(group_indexes.size, dtype=np.float64)
    if group_indexes.size:
        status = lib().mmf_coalesce_volumes(
            addr(volumes),
            addr(group_indexes),
            volumes.size,
            group_indexes.size,
            addr(output),
        )
        checked_status(status, "volume coalescing")
    return output.tolist(), [in_dates[index] for index in indexes]


def _updown_colors(upcolor, downcolor, opens, closes, use_prev_close=False):
    if upcolor == downcolor:
        return [upcolor] * len(opens)
    if not use_prev_close:
        return [upcolor if opn < cls else downcolor for opn, cls in zip(opens, closes)]
    first = upcolor if opens[0] < closes[0] else downcolor
    rest = [
        upcolor if previous < close else downcolor
        for close, previous in zip(closes[1:], closes)
    ]
    return [first] + rest


def _updownhollow_colors(upcolor, downcolor, hollowcolor, opens, closes):
    if upcolor == downcolor:
        return upcolor
    first = hollowcolor if closes[0] > opens[0] else upcolor
    rest = [
        (hollowcolor if close > opn else upcolor)
        if close > previous
        else (hollowcolor if close > opn else downcolor)
        for previous, opn, close in zip(closes[:-1], opens[1:], closes[1:])
    ]
    return [first] + rest


def _make_updown_color_list(key, marketcolors, opens, closes, overrides=None):
    length = len(opens)
    ups = [marketcolors[key]["up"]] * length
    downs = [marketcolors[key]["down"]] * length
    if overrides is not None:
        for index, override in enumerate(overrides):
            if override is None:
                continue
            if mcolors.is_color_like(override):
                ups[index] = downs[index] = override
            else:
                ups[index] = override[key]["up"]
                downs[index] = override[key]["down"]
    return [
        up if opn < close else down
        for up, down, opn, close in zip(ups, downs, opens, closes)
    ]


def _rgba(color, alpha):
    if (
        isinstance(color, (tuple, list))
        and len(color) in (3, 4)
        and all(isinstance(value, (int, np.integer)) and 0 <= value <= 255 for value in color)
        and any(value > 1 for value in color[:3])
    ):
        color = tuple(value / 255.0 for value in color[:3]) + tuple(color[3:])
    return mcolors.to_rgba(color, alpha=alpha)


def _updown_rgba_array(upcolor, downcolor, up, alpha=None):
    up_rgba = _rgba(upcolor, alpha)
    down_rgba = _rgba(downcolor, alpha)
    colors = np.empty((up.size, 4), dtype=np.float64)
    colors[up] = up_rgba
    colors[~up] = down_rgba
    return colors


def _line_collection(segments, *, colors, linewidths):
    collection = LineCollection([], colors=colors, linewidths=linewidths)
    if len(segments):
        template = Path._fast_from_codes_and_verts(segments[0], None)
        collection._paths = [template] + [
            Path._fast_from_codes_and_verts(segment, None, template)
            for segment in segments[1:]
        ]
        collection.stale = True
    return collection


def _construct_candlestick_collections(
    dates, opens, highs, lows, closes, marketcolors=None, config=None
):
    _check_input(opens, highs, lows, closes)
    if marketcolors is None:
        marketcolors = {
            "candle": {"up": "w", "down": "k"},
            "edge": {"up": "k", "down": "k"},
            "wick": {"up": "k", "down": "k"},
            "alpha": 0.9,
        }
    if config is None:
        raise TypeError("config is required")
    geometry = prepare_candles(
        dates,
        opens,
        highs,
        lows,
        closes,
        width=config["_width_config"]["candle_width"],
    )
    overrides = config["marketcolor_overrides"]
    face_only = config["mco_faceonly"]
    if overrides is None:
        colors = _updown_rgba_array(
            marketcolors["candle"]["up"],
            marketcolors["candle"]["down"],
            geometry.up,
            marketcolors["alpha"],
        )
    else:
        colors = _make_updown_color_list(
            "candle", marketcolors, opens, closes, overrides
        )
        colors = [_rgba(color, marketcolors["alpha"]) for color in colors]
    if face_only:
        overrides = None
    if overrides is None:
        edgecolor = _updown_rgba_array(
            marketcolors["edge"]["up"],
            marketcolors["edge"]["down"],
            geometry.up,
        )
        wickcolor = _updown_rgba_array(
            marketcolors["wick"]["up"],
            marketcolors["wick"]["down"],
            geometry.up,
        )
    else:
        edgecolor = _make_updown_color_list(
            "edge", marketcolors, opens, closes, overrides
        )
        wickcolor = _make_updown_color_list(
            "wick", marketcolors, opens, closes, overrides
        )
    linewidth = config["_width_config"]["candle_linewidth"]
    return [
        _line_collection(
            geometry.wick_segments, colors=wickcolor, linewidths=linewidth
        ),
        PolyCollection(
            geometry.vertices,
            facecolors=colors,
            edgecolors=edgecolor,
            linewidths=linewidth,
        ),
    ]


def _construct_hollow_candlestick_collections(
    dates, opens, highs, lows, closes, marketcolors=None, config=None
):
    _check_input(opens, highs, lows, closes)
    if marketcolors is None:
        marketcolors = {
            "candle": {"up": "w", "down": "k"},
            "edge": {"up": "k", "down": "k"},
            "wick": {"up": "k", "down": "k"},
            "alpha": 0.9,
        }
    if config is None:
        raise TypeError("config is required")
    geometry = prepare_candles(
        dates,
        opens,
        highs,
        lows,
        closes,
        width=config["_width_config"]["candle_width"],
    )
    alpha = marketcolors["alpha"]
    up = mcolors.to_rgba(marketcolors["candle"]["up"], alpha)
    down = mcolors.to_rgba(marketcolors["candle"]["down"], alpha)
    hollow = (
        mcolors.to_rgba(marketcolors["hollow"])
        if "hollow" in marketcolors
        else (0, 0, 0, 0)
    )
    colors = _updownhollow_colors(up, down, hollow, opens, closes)
    edges = _updown_colors(up, down, opens, closes, use_prev_close=True)
    linewidth = 1.25 * config["_width_config"]["candle_linewidth"]
    return [
        _line_collection(
            geometry.wick_segments, colors=edges, linewidths=linewidth
        ),
        PolyCollection(
            geometry.vertices,
            facecolors=colors,
            edgecolors=edges,
            linewidths=linewidth,
        ),
    ]


def _construct_ohlc_collections(
    dates, opens, highs, lows, closes, marketcolors=None, config=None
):
    _check_input(opens, highs, lows, closes)
    if config is None:
        raise TypeError("config is required")
    if marketcolors is None:
        marketcolors = {"ohlc": {"up": "k", "down": "k"}}
    colors_spec = marketcolors["ohlc"]
    geometry = prepare_ohlc(
        dates,
        opens,
        highs,
        lows,
        closes,
        ticksize=config["_width_config"]["ohlc_ticksize"],
    )
    if (
        colors_spec["up"] == colors_spec["down"]
        and config["marketcolor_overrides"] is None
    ):
        colors = colors_spec["up"]
    elif config["marketcolor_overrides"] is None:
        colors = _updown_rgba_array(
            colors_spec["up"], colors_spec["down"], geometry.up
        )
    else:
        colors = _make_updown_color_list(
            "ohlc",
            marketcolors,
            opens,
            closes,
            config["marketcolor_overrides"],
        )
    linewidth = config["_width_config"]["ohlc_linewidth"]
    return [
        _line_collection(geometry.range_segments, colors=colors, linewidths=linewidth),
        _line_collection(geometry.open_segments, colors=colors, linewidths=linewidth),
        _line_collection(geometry.close_segments, colors=colors, linewidths=linewidth),
    ]


def _construct_mpf_collections(
    ptype,
    dates,
    xdates,
    opens,
    highs,
    lows,
    closes,
    volumes,
    config,
    style,
):
    if ptype in ("candle", "candlestick"):
        return _construct_candlestick_collections(
            xdates,
            opens,
            highs,
            lows,
            closes,
            marketcolors=style["marketcolors"],
            config=config,
        )
    if ptype == "hollow_and_filled":
        return _construct_hollow_candlestick_collections(
            xdates,
            opens,
            highs,
            lows,
            closes,
            marketcolors=style["marketcolors"],
            config=config,
        )
    if ptype in ("ohlc", "bars", "ohlc_bars"):
        return _construct_ohlc_collections(
            xdates,
            opens,
            highs,
            lows,
            closes,
            marketcolors=style["marketcolors"],
            config=config,
        )
    if ptype in ("renko", "pnf"):
        raise NotImplementedError(f'plot type "{ptype}" is not covered')
    raise TypeError('Unknown ptype="', str(ptype), '"')
