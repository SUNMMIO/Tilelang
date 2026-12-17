"""Logical row slides for Sunmmio RSRAM buffers."""

from tvm import tir

from tilelang.language.utils import get_extent
from tilelang.utils.language import to_buffer_region


def _slide(src, dst, distance, axis, fill_value, direction):
    if isinstance(distance, tir.IntImm):
        distance = int(distance)
    if isinstance(distance, bool) or not isinstance(distance, int) or distance < 0:
        raise ValueError("slide distance must be a nonnegative compile-time integer")
    if distance > (1 << 63) - 1:
        raise ValueError("slide distance must fit int64")
    if axis != -1 or fill_value != 0:
        raise ValueError("Sunmmio slide currently supports axis=-1 and fill_value=0")
    source = to_buffer_region(src, "r", get_extent(src))
    destination = to_buffer_region(dst, "w", get_extent(dst))
    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.tileop.slide_" + direction),
        source,
        destination,
        tir.IntImm("int64", distance),
    )


def slide_down(src, dst, distance=1, axis=-1, fill_value=0):
    """Move each logical row toward lower indices: dst[j] = src[j + distance].

    Out-of-row elements become positive zero. ``distance`` is a nonnegative
    compile-time integer; zero copies the region, and distances at least the
    row width fill it with zeros. The source and destination must be same-shaped
    BF16 or FP32 RSRAM regions in distinct storage. Only the last axis is
    supported. Movement crosses vector blocks, never logical rows or cores.
    This is not a cyclic rotation or an elementwise scalar operation.
    """
    return _slide(src, dst, distance, axis, fill_value, "down")


def slide_up(src, dst, distance=1, axis=-1, fill_value=0):
    """Move each logical row toward higher indices: dst[j] = src[j - distance].

    See :func:`slide_down` for the storage, dtype and distance contract.
    Out-of-row elements become positive zero. Use distances 1, 2, 4, ... for
    a parallel prefix scan, preserving the previous stage until all its reads
    finish. This operation does not exchange data between cores.
    """
    return _slide(src, dst, distance, axis, fill_value, "up")
