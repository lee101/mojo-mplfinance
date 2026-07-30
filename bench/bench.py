"""Honest same-input benchmarks against mplfinance/Pandas."""

from __future__ import annotations

import gc
import math
import os
import platform
import sys
import time

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "python"))

import mojo_mplfinance as mmf  # noqa: E402
from mplfinance import _utils as upstream_utils  # noqa: E402


def timeit(function, repeat=3):
    best = math.inf
    for _ in range(repeat):
        gc.collect()
        start = time.perf_counter()
        result = function()
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)
        del result
    return best


def prices(n, seed=0):
    rng = np.random.default_rng(seed)
    close = np.ascontiguousarray(100 + rng.normal(scale=0.05, size=n).cumsum())
    opens = np.ascontiguousarray(close + rng.normal(scale=0.02, size=n))
    highs = np.ascontiguousarray(np.maximum(opens, close) + rng.random(n) * 0.1)
    lows = np.ascontiguousarray(np.minimum(opens, close) - rng.random(n) * 0.1)
    volumes = np.ascontiguousarray(rng.integers(1, 1000, n).astype(float))
    return opens, highs, lows, close, volumes


def collection_config():
    return {
        "_width_config": {
            "candle_width": 0.61,
            "candle_linewidth": 0.8,
            "ohlc_ticksize": 0.35,
            "ohlc_linewidth": 0.9,
        },
        "marketcolor_overrides": None,
        "mco_faceonly": False,
    }


def marketcolors():
    return {
        "candle": {"up": "green", "down": "red"},
        "edge": {"up": "darkgreen", "down": "darkred"},
        "wick": {"up": "green", "down": "red"},
        "ohlc": {"up": "green", "down": "red"},
        "alpha": 0.9,
    }


CASES = []


def case(name):
    def register(builder):
        CASES.append((name, builder))
        return builder

    return register


@case("OHLCV resample (2M ticks -> 1-minute)")
def aggregation_case():
    n = 2_000_000
    index = pd.date_range("2024-01-02", periods=n, freq="ms")
    arrays = prices(n)
    frame = pd.DataFrame(
        dict(zip(("Open", "High", "Low", "Close", "Volume"), arrays)), index=index
    )
    aggregation = {
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    }
    return (
        lambda: mmf.resample_ohlcv(frame, "1min"),
        lambda: frame.resample("1min").agg(aggregation),
    )


@case("Candlestick collections (100k bars)")
def candle_case():
    n = 100_000
    values = prices(n)
    args = (np.arange(n, dtype=float), *values[:4])
    config = collection_config()
    colors = marketcolors()
    return (
        lambda: mmf._construct_candlestick_collections(
            *args, marketcolors=colors, config=config
        ),
        lambda: upstream_utils._construct_candlestick_collections(
            *args, marketcolors=colors, config=config
        ),
    )


@case("OHLC-bar collections (100k bars)")
def ohlc_case():
    n = 100_000
    values = prices(n)
    args = (np.arange(n, dtype=float), *values[:4])
    config = collection_config()
    colors = marketcolors()
    return (
        lambda: mmf._construct_ohlc_collections(
            *args, marketcolors=colors, config=config
        ),
        lambda: upstream_utils._construct_ohlc_collections(
            *args, marketcolors=colors, config=config
        ),
    )


@case("Rolling mean period=20 (5M)")
def rolling_case():
    values = prices(5_000_000)[3]
    return (
        lambda: mmf.rolling_mean(values, 20),
        lambda: pd.Series(values).rolling(20).mean().values,
    )


@case("EMA span=20 (5M)")
def ema_case():
    values = prices(5_000_000)[3]
    return (
        lambda: mmf.exponential_moving_average(values, 20),
        lambda: pd.Series(values).ewm(span=20, adjust=False).mean().values,
    )


@case("ATR tail length=500k")
def atr_case():
    arrays = prices(500_001)
    args = (500_000, arrays[1], arrays[2], arrays[3])
    return (
        lambda: mmf._calculate_atr(*args),
        lambda: upstream_utils._calculate_atr(*args),
    )


def machine_name():
    cpu = platform.processor()
    if (not cpu or cpu in ("x86_64", "AMD64")) and sys.platform.startswith("linux"):
        try:
            with open("/proc/cpuinfo", encoding="utf-8") as handle:
                cpu = next(
                    line.split(":", 1)[1].strip()
                    for line in handle
                    if line.startswith("model name")
                )
        except (OSError, StopIteration):
            cpu = "unknown CPU"
    return f"{cpu or 'unknown CPU'}; {platform.system()} {platform.machine()}"


def main():
    mmf.rolling_mean(np.arange(10.0), 2)
    print(f"Machine: {machine_name()}")
    print()
    print("| case | mojo-mplfinance | upstream/reference | speedup |")
    print("| --- | ---: | ---: | ---: |")
    for name, builder in CASES:
        ours, reference = builder()
        ours_time = timeit(ours)
        reference_time = timeit(reference)
        ratio = reference_time / ours_time
        print(
            f"| {name} | {ours_time * 1000:.2f} ms | "
            f"{reference_time * 1000:.2f} ms | {ratio:.2f}x |"
        )


if __name__ == "__main__":
    main()
