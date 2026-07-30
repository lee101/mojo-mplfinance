"""ctypes bridge to the compiled Mojo kernels."""

from __future__ import annotations

import ctypes
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
LIB = os.environ.get(
    "MOJO_MPLFINANCE_LIB",
    os.path.join(ROOT, "dist", "libmojo-mplfinance.so"),
)

I = ctypes.c_int64
F = ctypes.c_double

_SIGNATURES = {
    "mmf_aggregate_ohlc": ([I] * 13, I),
    "mmf_aggregate_ohlcv": ([I] * 15, I),
    "mmf_candle_geometry": ([I, I, I, I, I, I, F, I, I, I], I),
    "mmf_ohlc_geometry": ([I, I, I, I, I, I, F, I, I, I, I], I),
    "mmf_rolling_mean": ([I, I, I, I], I),
    "mmf_ema": ([I, I, I, I], I),
    "mmf_atr": ([I, I, I, I, I], F),
    "mmf_combine_adjacent": ([I, I, I, I], I),
    "mmf_coalesce_volumes": ([I, I, I, I, I], I),
}

_lib: ctypes.CDLL | None = None


def lib() -> ctypes.CDLL:
    global _lib
    if _lib is None:
        if not os.path.exists(LIB):
            raise RuntimeError(
                f"Mojo library not found at {LIB}; run `pixi run build` first"
            )
        _lib = ctypes.CDLL(LIB)
        for name, (argtypes, restype) in _SIGNATURES.items():
            fn = getattr(_lib, name)
            fn.argtypes = argtypes
            fn.restype = restype
    return _lib


def f64(values) -> np.ndarray:
    source = np.asarray(values)
    if np.issubdtype(source.dtype, np.complexfloating):
        raise TypeError("complex values cannot be represented as float64")
    if np.issubdtype(source.dtype, np.floating) and source.dtype.itemsize > 8:
        raise TypeError(f"{source.dtype} values would be narrowed to float64")
    if np.issubdtype(source.dtype, np.integer) and source.size:
        limit = 1 << 53
        if np.any(source > limit) or np.any(source < -limit):
            raise ValueError("integer values outside the exact float64 range")
    return np.ascontiguousarray(source, dtype=np.float64)


def i64(values) -> np.ndarray:
    source = np.asarray(values)
    if not np.issubdtype(source.dtype, np.integer):
        raise TypeError("values must have an integer dtype")
    if source.dtype.itemsize > 8 or (
        np.issubdtype(source.dtype, np.unsignedinteger)
        and source.size
        and np.any(source > np.iinfo(np.int64).max)
    ):
        raise ValueError("integer values do not fit in int64")
    return np.ascontiguousarray(source, dtype=np.int64)


def addr(array: np.ndarray) -> int:
    address = int(array.ctypes.data)
    if array.size and address == 0:
        raise ValueError("non-empty NumPy array has a null data pointer")
    return address


def checked_status(status: int, operation: str) -> None:
    if status != 0:
        raise RuntimeError(f"Mojo kernel rejected invalid buffers for {operation}")
