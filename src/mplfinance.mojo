"""Numerical kernels for OHLC aggregation and mplfinance plot preparation."""

from std.algorithm import parallelize
from std.math import abs, isnan
from std.sys import simd_width_of as simdwidthof

comptime FPtr = UnsafePointer[Float64, AnyOrigin[mut=True]]
comptime IPtr = UnsafePointer[Int64, AnyOrigin[mut=True]]
comptime BPtr = UnsafePointer[UInt8, AnyOrigin[mut=True]]
comptime GEOMETRY_PARALLEL_THRESHOLD = 32768
comptime GEOMETRY_CHUNK_SIZE = 4096


def floor_div(value: Int64, divisor: Int64) -> Int64:
    var q = value // divisor
    var r = value % divisor
    if r != 0 and ((r < 0) != (divisor < 0)):
        q -= 1
    return q


def aggregate_first(values: FPtr, start: Int, stop: Int, dst: FPtr, group: Int):
    for i in range(start, stop):
        var value = values[i]
        if not isnan(value):
            dst[group] = value
            return


def aggregate_last(values: FPtr, start: Int, stop: Int, dst: FPtr, group: Int):
    for offset in range(stop - start):
        var value = values[stop - offset - 1]
        if not isnan(value):
            dst[group] = value
            return


def aggregate_max(values: FPtr, start: Int, stop: Int, dst: FPtr, group: Int):
    comptime W = simdwidthof[DType.float64]()
    var i = start
    var result = 0.0
    var found = False
    while i < stop and not found:
        var value = values[i]
        if not isnan(value):
            result = value
            found = True
        i += 1
    if not found:
        return
    while i + W <= stop:
        var values_vec = values.load[width=W](i)
        var clean = isnan(values_vec).select(
            SIMD[DType.float64, W](result), values_vec
        )
        result = max(result, clean.reduce_max())
        i += W
    while i < stop:
        var value = values[i]
        if not isnan(value):
            result = max(result, value)
        i += 1
    dst[group] = result


def aggregate_min(values: FPtr, start: Int, stop: Int, dst: FPtr, group: Int):
    comptime W = simdwidthof[DType.float64]()
    var i = start
    var result = 0.0
    var found = False
    while i < stop and not found:
        var value = values[i]
        if not isnan(value):
            result = value
            found = True
        i += 1
    if not found:
        return
    while i + W <= stop:
        var values_vec = values.load[width=W](i)
        var clean = isnan(values_vec).select(
            SIMD[DType.float64, W](result), values_vec
        )
        result = min(result, clean.reduce_min())
        i += W
    while i < stop:
        var value = values[i]
        if not isnan(value):
            result = min(result, value)
        i += 1
    dst[group] = result


def aggregate_sum(values: FPtr, start: Int, stop: Int) -> Float64:
    comptime W = simdwidthof[DType.float64]()
    var vector_total = SIMD[DType.float64, W](0.0)
    var i = start
    while i + W <= stop:
        var values_vec = values.load[width=W](i)
        vector_total += isnan(values_vec).select(
            SIMD[DType.float64, W](0.0), values_vec
        )
        i += W
    var total = vector_total.reduce_add()
    while i < stop:
        var value = values[i]
        if not isnan(value):
            total += value
        i += 1
    return total


def aggregate_range(
    op: FPtr,
    hi: FPtr,
    lo: FPtr,
    cl: FPtr,
    dst_o: FPtr,
    dst_h: FPtr,
    dst_l: FPtr,
    dst_c: FPtr,
    start: Int,
    stop: Int,
    group: Int,
):
    aggregate_first(op, start, stop, dst_o, group)
    aggregate_max(hi, start, stop, dst_h, group)
    aggregate_min(lo, start, stop, dst_l, group)
    aggregate_last(cl, start, stop, dst_c, group)


@export("mmf_aggregate_ohlc")
def mmf_aggregate_ohlc(
    times_addr: Int,
    opens_addr: Int,
    highs_addr: Int,
    lows_addr: Int,
    closes_addr: Int,
    n: Int,
    interval: Int64,
    origin: Int64,
    dst_times_addr: Int,
    dst_opens_addr: Int,
    dst_highs_addr: Int,
    dst_lows_addr: Int,
    dst_closes_addr: Int,
) abi("C") -> Int:
    if n <= 0 or interval <= 0:
        return 0
    if (
        times_addr == 0
        or opens_addr == 0
        or highs_addr == 0
        or lows_addr == 0
        or closes_addr == 0
        or dst_times_addr == 0
        or dst_opens_addr == 0
        or dst_highs_addr == 0
        or dst_lows_addr == 0
        or dst_closes_addr == 0
    ):
        return -1
    var times = IPtr(unsafe_from_address=times_addr)
    var op = FPtr(unsafe_from_address=opens_addr)
    var hi = FPtr(unsafe_from_address=highs_addr)
    var lo = FPtr(unsafe_from_address=lows_addr)
    var cl = FPtr(unsafe_from_address=closes_addr)
    var dst_times = IPtr(unsafe_from_address=dst_times_addr)
    var dst_o = FPtr(unsafe_from_address=dst_opens_addr)
    var dst_h = FPtr(unsafe_from_address=dst_highs_addr)
    var dst_l = FPtr(unsafe_from_address=dst_lows_addr)
    var dst_c = FPtr(unsafe_from_address=dst_closes_addr)
    var row = 0
    var group = 0
    while row < n:
        var start = row
        var bucket = floor_div(times[row] - origin, interval)
        row += 1
        while (
            row < n
            and floor_div(times[row] - origin, interval) == bucket
        ):
            row += 1
        dst_times[group] = origin + bucket * interval
        aggregate_range(
            op, hi, lo, cl, dst_o, dst_h, dst_l, dst_c, start, row, group
        )
        group += 1
    return group


@export("mmf_aggregate_ohlcv")
def mmf_aggregate_ohlcv(
    times_addr: Int,
    opens_addr: Int,
    highs_addr: Int,
    lows_addr: Int,
    closes_addr: Int,
    volumes_addr: Int,
    n: Int,
    interval: Int64,
    origin: Int64,
    dst_times_addr: Int,
    dst_opens_addr: Int,
    dst_highs_addr: Int,
    dst_lows_addr: Int,
    dst_closes_addr: Int,
    dst_volumes_addr: Int,
) abi("C") -> Int:
    if n <= 0 or interval <= 0:
        return 0
    if (
        times_addr == 0
        or opens_addr == 0
        or highs_addr == 0
        or lows_addr == 0
        or closes_addr == 0
        or volumes_addr == 0
        or dst_times_addr == 0
        or dst_opens_addr == 0
        or dst_highs_addr == 0
        or dst_lows_addr == 0
        or dst_closes_addr == 0
        or dst_volumes_addr == 0
    ):
        return -1
    var times = IPtr(unsafe_from_address=times_addr)
    var op = FPtr(unsafe_from_address=opens_addr)
    var hi = FPtr(unsafe_from_address=highs_addr)
    var lo = FPtr(unsafe_from_address=lows_addr)
    var cl = FPtr(unsafe_from_address=closes_addr)
    var volumes = FPtr(unsafe_from_address=volumes_addr)
    var dst_times = IPtr(unsafe_from_address=dst_times_addr)
    var dst_o = FPtr(unsafe_from_address=dst_opens_addr)
    var dst_h = FPtr(unsafe_from_address=dst_highs_addr)
    var dst_l = FPtr(unsafe_from_address=dst_lows_addr)
    var dst_c = FPtr(unsafe_from_address=dst_closes_addr)
    var dst_v = FPtr(unsafe_from_address=dst_volumes_addr)
    var row = 0
    var group = 0
    while row < n:
        var start = row
        var bucket = floor_div(times[row] - origin, interval)
        row += 1
        while (
            row < n
            and floor_div(times[row] - origin, interval) == bucket
        ):
            row += 1
        dst_times[group] = origin + bucket * interval
        aggregate_range(
            op, hi, lo, cl, dst_o, dst_h, dst_l, dst_c, start, row, group
        )
        dst_v[group] = aggregate_sum(volumes, start, row)
        group += 1
    return group


def candle_geometry_range(
    dates: FPtr,
    op: FPtr,
    hi: FPtr,
    lo: FPtr,
    cl: FPtr,
    n: Int,
    half_width: Float64,
    vertices: FPtr,
    segments: FPtr,
    up: BPtr,
    start: Int,
    stop: Int,
):
    comptime W = simdwidthof[DType.float64]()
    var i = start
    while i + W <= stop:
        var x = dates.load[width=W](i)
        var open_vec = op.load[width=W](i)
        var high_vec = hi.load[width=W](i)
        var low_vec = lo.load[width=W](i)
        var close_vec = cl.load[width=W](i)
        var left = x - half_width
        var right = x + half_width
        (vertices + i * 8).strided_store[width=W](left, 8)
        (vertices + i * 8 + 1).strided_store[width=W](open_vec, 8)
        (vertices + i * 8 + 2).strided_store[width=W](left, 8)
        (vertices + i * 8 + 3).strided_store[width=W](close_vec, 8)
        (vertices + i * 8 + 4).strided_store[width=W](right, 8)
        (vertices + i * 8 + 5).strided_store[width=W](close_vec, 8)
        (vertices + i * 8 + 6).strided_store[width=W](right, 8)
        (vertices + i * 8 + 7).strided_store[width=W](open_vec, 8)
        (segments + i * 4).strided_store[width=W](x, 4)
        (segments + i * 4 + 1).strided_store[width=W](low_vec, 4)
        (segments + i * 4 + 2).strided_store[width=W](x, 4)
        (segments + i * 4 + 3).strided_store[width=W](
            min(open_vec, close_vec), 4
        )
        (segments + (n + i) * 4).strided_store[width=W](x, 4)
        (segments + (n + i) * 4 + 1).strided_store[width=W](high_vec, 4)
        (segments + (n + i) * 4 + 2).strided_store[width=W](x, 4)
        (segments + (n + i) * 4 + 3).strided_store[width=W](
            max(open_vec, close_vec), 4
        )
        up.store(i, open_vec.lt(close_vec).cast[DType.uint8]())
        i += W
    while i < stop:
        var x = dates[i]
        var left = x - half_width
        var right = x + half_width
        var base = i * 8
        vertices[base] = left
        vertices[base + 1] = op[i]
        vertices[base + 2] = left
        vertices[base + 3] = cl[i]
        vertices[base + 4] = right
        vertices[base + 5] = cl[i]
        vertices[base + 6] = right
        vertices[base + 7] = op[i]
        var segment_base = i * 4
        segments[segment_base] = x
        segments[segment_base + 1] = lo[i]
        segments[segment_base + 2] = x
        segments[segment_base + 3] = min(op[i], cl[i])
        var high_base = (n + i) * 4
        segments[high_base] = x
        segments[high_base + 1] = hi[i]
        segments[high_base + 2] = x
        segments[high_base + 3] = max(op[i], cl[i])
        up[i] = UInt8(1) if op[i] < cl[i] else UInt8(0)
        i += 1


@export("mmf_candle_geometry")
def mmf_candle_geometry(
    dates_addr: Int,
    opens_addr: Int,
    highs_addr: Int,
    lows_addr: Int,
    closes_addr: Int,
    n: Int,
    half_width: Float64,
    vertices_addr: Int,
    segments_addr: Int,
    up_addr: Int,
) abi("C") -> Int:
    if n < 0:
        return -1
    if n == 0:
        return 0
    if (
        dates_addr == 0
        or opens_addr == 0
        or highs_addr == 0
        or lows_addr == 0
        or closes_addr == 0
        or vertices_addr == 0
        or segments_addr == 0
        or up_addr == 0
    ):
        return -1
    var dates = FPtr(unsafe_from_address=dates_addr)
    var op = FPtr(unsafe_from_address=opens_addr)
    var hi = FPtr(unsafe_from_address=highs_addr)
    var lo = FPtr(unsafe_from_address=lows_addr)
    var cl = FPtr(unsafe_from_address=closes_addr)
    var vertices = FPtr(unsafe_from_address=vertices_addr)
    var segments = FPtr(unsafe_from_address=segments_addr)
    var up = BPtr(unsafe_from_address=up_addr)
    if n < GEOMETRY_PARALLEL_THRESHOLD:
        candle_geometry_range(
            dates,
            op,
            hi,
            lo,
            cl,
            n,
            half_width,
            vertices,
            segments,
            up,
            0,
            n,
        )
    else:
        @__copy_capture(dates)
        @__copy_capture(op)
        @__copy_capture(hi)
        @__copy_capture(lo)
        @__copy_capture(cl)
        @__copy_capture(n)
        @__copy_capture(half_width)
        @__copy_capture(vertices)
        @__copy_capture(segments)
        @__copy_capture(up)
        @parameter
        def work(task: Int):
            var start = task * GEOMETRY_CHUNK_SIZE
            var stop = min(start + GEOMETRY_CHUNK_SIZE, n)
            candle_geometry_range(
                dates,
                op,
                hi,
                lo,
                cl,
                n,
                half_width,
                vertices,
                segments,
                up,
                start,
                stop,
            )

        parallelize[work](
            (n + GEOMETRY_CHUNK_SIZE - 1) // GEOMETRY_CHUNK_SIZE, 8
        )
    return 0


def ohlc_geometry_range(
    dates: FPtr,
    op: FPtr,
    hi: FPtr,
    lo: FPtr,
    cl: FPtr,
    tick_size: Float64,
    ranges: FPtr,
    open_ticks: FPtr,
    close_ticks: FPtr,
    up: BPtr,
    start: Int,
    stop: Int,
):
    comptime W = simdwidthof[DType.float64]()
    var i = start
    while i + W <= stop:
        var x = dates.load[width=W](i)
        var open_vec = op.load[width=W](i)
        var high_vec = hi.load[width=W](i)
        var low_vec = lo.load[width=W](i)
        var close_vec = cl.load[width=W](i)
        (ranges + i * 4).strided_store[width=W](x, 4)
        (ranges + i * 4 + 1).strided_store[width=W](low_vec, 4)
        (ranges + i * 4 + 2).strided_store[width=W](x, 4)
        (ranges + i * 4 + 3).strided_store[width=W](high_vec, 4)
        (open_ticks + i * 4).strided_store[width=W](x - tick_size, 4)
        (open_ticks + i * 4 + 1).strided_store[width=W](open_vec, 4)
        (open_ticks + i * 4 + 2).strided_store[width=W](x, 4)
        (open_ticks + i * 4 + 3).strided_store[width=W](open_vec, 4)
        (close_ticks + i * 4).strided_store[width=W](x, 4)
        (close_ticks + i * 4 + 1).strided_store[width=W](close_vec, 4)
        (close_ticks + i * 4 + 2).strided_store[width=W](x + tick_size, 4)
        (close_ticks + i * 4 + 3).strided_store[width=W](close_vec, 4)
        up.store(i, open_vec.lt(close_vec).cast[DType.uint8]())
        i += W
    while i < stop:
        var x = dates[i]
        var base = i * 4
        ranges[base] = x
        ranges[base + 1] = lo[i]
        ranges[base + 2] = x
        ranges[base + 3] = hi[i]
        open_ticks[base] = x - tick_size
        open_ticks[base + 1] = op[i]
        open_ticks[base + 2] = x
        open_ticks[base + 3] = op[i]
        close_ticks[base] = x
        close_ticks[base + 1] = cl[i]
        close_ticks[base + 2] = x + tick_size
        close_ticks[base + 3] = cl[i]
        up[i] = UInt8(1) if op[i] < cl[i] else UInt8(0)
        i += 1


@export("mmf_ohlc_geometry")
def mmf_ohlc_geometry(
    dates_addr: Int,
    opens_addr: Int,
    highs_addr: Int,
    lows_addr: Int,
    closes_addr: Int,
    n: Int,
    tick_size: Float64,
    ranges_addr: Int,
    open_ticks_addr: Int,
    close_ticks_addr: Int,
    up_addr: Int,
) abi("C") -> Int:
    if n < 0:
        return -1
    if n == 0:
        return 0
    if (
        dates_addr == 0
        or opens_addr == 0
        or highs_addr == 0
        or lows_addr == 0
        or closes_addr == 0
        or ranges_addr == 0
        or open_ticks_addr == 0
        or close_ticks_addr == 0
        or up_addr == 0
    ):
        return -1
    var dates = FPtr(unsafe_from_address=dates_addr)
    var op = FPtr(unsafe_from_address=opens_addr)
    var hi = FPtr(unsafe_from_address=highs_addr)
    var lo = FPtr(unsafe_from_address=lows_addr)
    var cl = FPtr(unsafe_from_address=closes_addr)
    var ranges = FPtr(unsafe_from_address=ranges_addr)
    var open_ticks = FPtr(unsafe_from_address=open_ticks_addr)
    var close_ticks = FPtr(unsafe_from_address=close_ticks_addr)
    var up = BPtr(unsafe_from_address=up_addr)
    if n < GEOMETRY_PARALLEL_THRESHOLD:
        ohlc_geometry_range(
            dates,
            op,
            hi,
            lo,
            cl,
            tick_size,
            ranges,
            open_ticks,
            close_ticks,
            up,
            0,
            n,
        )
    else:
        @__copy_capture(dates)
        @__copy_capture(op)
        @__copy_capture(hi)
        @__copy_capture(lo)
        @__copy_capture(cl)
        @__copy_capture(n)
        @__copy_capture(tick_size)
        @__copy_capture(ranges)
        @__copy_capture(open_ticks)
        @__copy_capture(close_ticks)
        @__copy_capture(up)
        @parameter
        def work(task: Int):
            var start = task * GEOMETRY_CHUNK_SIZE
            var stop = min(start + GEOMETRY_CHUNK_SIZE, n)
            ohlc_geometry_range(
                dates,
                op,
                hi,
                lo,
                cl,
                tick_size,
                ranges,
                open_ticks,
                close_ticks,
                up,
                start,
                stop,
            )

        parallelize[work](
            (n + GEOMETRY_CHUNK_SIZE - 1) // GEOMETRY_CHUNK_SIZE, 8
        )
    return 0


@export("mmf_rolling_mean")
def mmf_rolling_mean(
    values_addr: Int, n: Int, period: Int, dst_addr: Int
) abi("C") -> Int:
    if n < 0 or period <= 0:
        return -1
    if n == 0:
        return 0
    if values_addr == 0 or dst_addr == 0:
        return -1
    var values = FPtr(unsafe_from_address=values_addr)
    var dst = FPtr(unsafe_from_address=dst_addr)
    var total = 0.0
    var valid = 0
    for i in range(n):
        var value = values[i]
        if not isnan(value):
            total += value
            valid += 1
        if i >= period:
            var old = values[i - period]
            if not isnan(old):
                total -= old
                valid -= 1
        if i + 1 >= period and valid == period:
            dst[i] = total / Float64(period)
    return 0


@export("mmf_ema")
def mmf_ema(values_addr: Int, n: Int, span: Int, dst_addr: Int) abi("C") -> Int:
    if n < 0 or span <= 0:
        return -1
    if n == 0:
        return 0
    if values_addr == 0 or dst_addr == 0:
        return -1
    var values = FPtr(unsafe_from_address=values_addr)
    var dst = FPtr(unsafe_from_address=dst_addr)
    var alpha = 2.0 / Float64(span + 1)
    var old_factor = 1.0 - alpha
    var weighted = 0.0
    var old_weight = 1.0
    var have_value = False
    for i in range(n):
        var value = values[i]
        if not have_value:
            dst[i] = value
            if not isnan(value):
                weighted = value
                have_value = True
            continue
        if isnan(value):
            old_weight *= old_factor
        elif old_weight == 1.0:
            weighted = old_factor * weighted + alpha * value
        else:
            old_weight *= old_factor
            weighted = (old_weight * weighted + alpha * value) / (old_weight + alpha)
        if not isnan(value):
            old_weight = 1.0
        dst[i] = weighted
    return 0


@export("mmf_atr")
def mmf_atr(
    atr_length: Int, highs_addr: Int, lows_addr: Int, closes_addr: Int, n: Int
) abi("C") -> Float64:
    if (
        atr_length <= 0
        or n <= atr_length
        or highs_addr == 0
        or lows_addr == 0
        or closes_addr == 0
    ):
        return 0.0 / 0.0
    var highs = FPtr(unsafe_from_address=highs_addr)
    var lows = FPtr(unsafe_from_address=lows_addr)
    var closes = FPtr(unsafe_from_address=closes_addr)
    var total = 0.0
    for i in range(n - atr_length, n):
        var high = highs[i]
        var low = lows[i]
        var previous = closes[i - 1]
        total += max(abs(high - low), abs(high - previous), abs(low - previous))
    return total / Float64(atr_length)


@export("mmf_combine_adjacent")
def mmf_combine_adjacent(
    values_addr: Int, n: Int, sums_addr: Int, indexes_addr: Int
) abi("C") -> Int:
    if n <= 0:
        return 0
    if values_addr == 0 or sums_addr == 0 or indexes_addr == 0:
        return -1
    var values = FPtr(unsafe_from_address=values_addr)
    var sums = FPtr(unsafe_from_address=sums_addr)
    var indexes = IPtr(unsafe_from_address=indexes_addr)
    var group = 0
    var start = 0
    var total = values[0]
    var positive = values[0] > 0.0
    for i in range(1, n):
        var same = (values[i] > 0.0) == positive
        if same:
            total += values[i]
        else:
            sums[group] = total
            indexes[group] = Int64(start)
            group += 1
            start = i
            total = values[i]
            positive = values[i] > 0.0
    sums[group] = total
    indexes[group] = Int64(start)
    return group + 1


@export("mmf_coalesce_volumes")
def mmf_coalesce_volumes(
    volumes_addr: Int,
    indexes_addr: Int,
    n: Int,
    groups: Int,
    dst_addr: Int,
) abi("C") -> Int:
    if n < 0 or groups < 0 or groups > n:
        return -1
    if groups == 0:
        return 0
    if volumes_addr == 0 or indexes_addr == 0 or dst_addr == 0:
        return -1
    var volumes = FPtr(unsafe_from_address=volumes_addr)
    var indexes = IPtr(unsafe_from_address=indexes_addr)
    var dst = FPtr(unsafe_from_address=dst_addr)
    for group in range(groups):
        var stop = n
        if group + 1 < groups:
            stop = Int(indexes[group + 1])
        var total = 0.0
        for i in range(Int(indexes[group]), stop):
            total += volumes[i]
        dst[group] = total
    return 0
