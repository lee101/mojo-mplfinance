"""The mplfinance DataFrame-to-array preparation contract."""

from __future__ import annotations

import warnings

import matplotlib.dates as mdates
import pandas as pd


def _check_and_prepare_data(data, config):
    if not isinstance(data, pd.DataFrame):
        raise TypeError("Expect data as DataFrame")
    if not isinstance(data.index, pd.DatetimeIndex):
        raise TypeError("Expect data.index as DatetimeIndex")
    columns = config["columns"]
    if columns is None:
        columns = ("Open", "High", "Low", "Close", "Volume")
        if all(column.lower() in data for column in columns[:4]):
            columns = ("open", "high", "low", "close", "volume")
    o, h, l, c, v = columns
    cols = [o, h, l, c]
    expected = columns if config["volume"] is not False else cols
    for column in expected:
        if column not in data.columns:
            for data_column in data.columns:
                if data_column.strip() != data_column:
                    warnings.warn(
                        f'Input DataFrame column name "{data_column}" contains '
                        "leading and/or trailing whitespace.",
                        UserWarning,
                    )
            raise ValueError(f'Column "{column}" NOT FOUND in Input DataFrame!')
    opens = data[o].values
    highs = data[h].values
    lows = data[l].values
    closes = data[c].values
    if v in data.columns:
        volumes = data[v].values
        cols.append(v)
    else:
        volumes = None
    for column in cols:
        if not all(isinstance(value, (float, int)) for value in data[column]):
            raise ValueError(f'Data for column "{column}" must be ALL float or int.')
    index = data.index.tz_localize(None) if config["tz_localize"] else data.index
    dates = mdates.date2num(index.to_pydatetime())
    if (
        len(data.index) > config["warn_too_much_data"]
        and config["type"] in ("candle", "ohlc", "hollow_and_filled")
    ):
        warnings.warn(
            "YOU ARE PLOTTING SO MUCH DATA THAT IT MAY NOT BE POSSIBLE TO SEE DETAILS",
            UserWarning,
        )
    return dates, opens, highs, lows, closes, volumes
