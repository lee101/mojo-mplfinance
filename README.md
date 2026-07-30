# mojo-mplfinance

`mojo-mplfinance` is a Mojo port of the compute-heavy data preparation behind
[`mplfinance`](https://github.com/matplotlib/mplfinance). It aggregates sorted
OHLCV bars, builds the numerical geometry used by candlestick and OHLC plots,
and calculates the moving statistics used during plotting.

It does not replace matplotlib or redraw mplfinance's user interface. The covered
mplfinance functions keep their upstream names and signatures, while the public
aggregation and raw-geometry APIs make the kernels useful without creating
matplotlib artists.

## Install

The repository pins the tested Mojo nightly and all Python dependencies:

```bash
pixi install
pixi run build
pixi run test
```

`pixi run build` produces `dist/libmojo-mplfinance.so`.

## Usage

This example resamples one-second OHLCV bars into one-minute bars, then prepares
the candle polygons and wick segments that a renderer needs:

```python
import numpy as np
import pandas as pd
import mojo_mplfinance as mmf

index = pd.date_range("2026-01-02 09:30", periods=120, freq="s")
close = 100.0 + np.sin(np.arange(120) / 10)
frame = pd.DataFrame(
    {
        "Open": close - 0.05,
        "High": close + 0.20,
        "Low": close - 0.20,
        "Close": close,
        "Volume": np.full(120, 100.0),
    },
    index=index,
)

minute = mmf.resample_ohlcv(frame, "1min")
geometry = mmf.prepare_candles(
    np.arange(len(minute), dtype=float),
    minute["Open"],
    minute["High"],
    minute["Low"],
    minute["Close"],
    width=0.6,
)

assert minute.shape == (2, 5)
assert geometry.vertices.shape == (2, 4, 2)
assert geometry.wick_segments.shape == (4, 2, 2)
```

For array-oriented code, `aggregate_ohlcv()` accepts sorted integer timestamps
with an integer interval, or `datetime64[ns]` timestamps with a fixed-duration
string. It returns an `OHLCV` named tuple of NumPy arrays.

## Covered subset

- Fixed-width OHLC and OHLCV aggregation with Pandas-compatible `first`, `max`,
  `min`, `last`, and `sum` NaN behavior.
- `resample_ohlcv()` for DataFrames with standard capitalized or lowercase
  columns, timezone-aware indexes, `origin`, `offset`, sorting, and optional
  empty buckets.
- Raw candlestick and OHLC-bar geometry through `prepare_candles()` and
  `prepare_ohlc()`.
- Drop-in covered mplfinance utilities:
  `_construct_candlestick_collections()`,
  `_construct_hollow_candlestick_collections()`,
  `_construct_ohlc_collections()`, `_construct_mpf_collections()` for those
  three plot types, `_calculate_atr()`, `combine_adjacent()`,
  `coalesce_volume_dates()`, and `_updown_colors()`.
- `_check_and_prepare_data()` with the upstream DataFrame contract.
- `_plot_mav()` and `_plot_ema()` plus array APIs `rolling_mean()` and
  `exponential_moving_average()`. Up to seven periods and upstream shift
  behavior are retained.

The 43 tests compare numerical values, NaN behavior, datetime indexes,
matplotlib collection segments, polygon paths, colors, line widths, mutations,
exceptions, SIMD tails, and the geometry parallel threshold against real
`mplfinance==0.12.10b0` and Pandas.

## Not covered

- `mplfinance.plot()`, figure layout, styles, panels, annotations, and
  `make_addplot()`. Rendering remains matplotlib's job.
- Renko and point-and-figure calculation, and the broader plotting helpers
  unrelated to OHLC data preparation.
- Calendar frequencies such as month ends. Aggregation rules must be fixed
  durations; bucket boundaries are left-closed and left-labelled.
- Arbitrary market calendars, exchange sessions, or automatic removal of
  out-of-session bars.

Import from `mojo_mplfinance`, not `mplfinance`, so both packages can coexist for
parity testing and gradual adoption.

## Benchmarks

Measured with `pixi run bench` on an Intel Xeon E5-2697 v4 at 2.30 GHz, Linux
x86-64. The environment used Mojo `1.0.0b3.dev2026072406`, mplfinance
`0.12.10b0`, Pandas `3.0.5`, NumPy `2.5.1`, and matplotlib `3.11.1`. Times are
the best of three same-process runs after loading the shared library.

| case | mojo-mplfinance | upstream/reference | speedup |
| --- | ---: | ---: | ---: |
| OHLCV resample (2M ticks -> 1-minute) | 32.47 ms | 82.66 ms | 2.55x |
| Candlestick collections (100k bars) | 1004.86 ms | 3188.93 ms | 3.17x |
| OHLC-bar collections (100k bars) | 1459.69 ms | 2174.43 ms | 1.49x |
| Rolling mean period=20 (5M) | 39.78 ms | 402.73 ms | 10.12x |
| EMA span=20 (5M) | 39.20 ms | 214.44 ms | 5.47x |
| ATR tail length=500k | 1.80 ms | 439.96 ms | 244.27x |

Resampling keeps the DatetimeIndex at its existing resolution, so the two-million
timestamp input remains zero-copy instead of being converted to nanoseconds.
Bucket high, low, and volume reductions and both geometry kernels use native
SIMD widths with scalar tails. Geometry generation switches to eight CPU workers
at 32,768 bars; smaller inputs stay serial. Matplotlib's per-segment `Path`
construction remains the dominant cost in the two collection benchmarks. These
are measured end-to-end results, not projected kernel-only numbers.

There is no GPU path. Aggregation and geometry are memory-bound at well below
two floating-point operations per byte moved, while EMA has a loop-carried
dependency. Device transfer and launch overhead therefore have no arithmetic
intensity to amortize.

## How it works

All kernels live in one Mojo compilation unit. Python rejects lossy dtype
conversions, converts inputs to C-contiguous NumPy arrays, allocates every result,
and passes only buffer addresses and scalar sizes through a small `ctypes` C ABI.
The arrays remain strongly referenced for each synchronous native call. Mojo
checks sizes and non-null addresses before reconstructing
`UnsafePointer[..., AnyOrigin[mut=True]]` values, reports invalid-buffer status
to Python, and never owns or frees Python memory.

Timestamps cross the ABI as sorted `int64` values in the DatetimeIndex's native
resolution. Aggregation scans bucket boundaries once and writes group labels
plus column-major output arrays. Prices and volumes are `float64`. Candle
vertices use contiguous `(n, 4, 2)` layout; wick segments use `(2n, 2, 2)` with
all lower segments followed by all upper segments, exactly as mplfinance
expects. OHLC bars use three `(n, 2, 2)` segment arrays. The
matplotlib-compatible wrappers turn those arrays into `LineCollection` and
`PolyCollection` objects in Python.

## Development

```bash
pixi run build
pixi run test
pixi run bench
```

The benchmark task holds `/tmp/mojo-bench.lock` to avoid overlapping factory
benchmark jobs.

MIT licensed.
