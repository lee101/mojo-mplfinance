"""Covered moving-average plot preparation helpers."""

from __future__ import annotations

from .data import exponential_moving_average, rolling_mean


def _periods_and_shifts(value):
    shift = None
    if isinstance(value, dict):
        shift = value["shift"]
        value = value["period"]
    if isinstance(value, int):
        value = (value,)
    return value[:7], shift


def _plot_mav(ax, config, xdates, prices, apmav=None, apwidth=None):
    mavgs = apmav if apmav is not None else config["mav"]
    result = []
    if mavgs is None:
        return result
    mavgs, shifts = _periods_and_shifts(mavgs)
    colors = config["_ma_color_cycle"]
    for index, period in enumerate(mavgs):
        values = rolling_mean(prices, period)
        if shifts is not None:
            import pandas as pd

            values = pd.Series(values).shift(periods=shifts[index]).values
        kwargs = {"linewidth": config["_width_config"]["line_width"]}
        if colors:
            kwargs["color"] = next(colors)
        ax.plot(xdates, values, **kwargs)
        result.append(values)
    return result


def _plot_ema(ax, config, xdates, prices, apmav=None, apwidth=None):
    mavgs = apmav if apmav is not None else config["ema"]
    result = []
    if mavgs is None:
        return result
    mavgs, shifts = _periods_and_shifts(mavgs)
    colors = config["_ma_color_cycle"]
    for index, period in enumerate(mavgs):
        values = exponential_moving_average(prices, period)
        if shifts is not None:
            import pandas as pd

            values = pd.Series(values).shift(periods=shifts[index]).values
        kwargs = {"linewidth": config["_width_config"]["line_width"]}
        if colors:
            kwargs["color"] = next(colors)
        ax.plot(xdates, values, **kwargs)
        result.append(values)
    return result
