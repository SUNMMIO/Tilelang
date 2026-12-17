"""Bit-preserving even/odd lane compaction for Sunmmio."""

from tvm import tir
from tilelang.language.utils import get_extent
from tilelang.utils.language import to_buffer_region


def _region(buffer, access):
    # TIR script printing already serializes a normalized region call.
    if isinstance(buffer, tir.Call) and buffer.op.same_as(tir.op.Op.get("tl.tileop.region")):
        return buffer
    return to_buffer_region(buffer, access, get_extent(buffer))


def _pack(src, dst, parity):
    return tir.call_intrin(
        "handle",
        tir.op.Op.get("tl.tileop.pack_odd" if parity else "tl.tileop.pack_even"),
        _region(src, "r"),
        _region(dst, "w"),
    )


def pack_even(src, dst):
    """Copy src[..., 2*j] into dst[..., j], preserving every BF16 bit.

    Operands are distinct contiguous row-major BF16 RSRAM buffers or full-row
    regions with matching leading extents. The source's last dimension is twice
    the destination's; on A4E the destination width must be a positive multiple
    of 32 elements (64 bytes). Row subsets are allowed; partial columns,
    overlapping storage and other dtypes are rejected. Each core packs its own
    local rows with no cross-core communication. No source elements are changed.
    """
    return _pack(src, dst, 0)


def pack_odd(src, dst):
    """Copy src[..., 2*j+1] into dst[..., j], preserving every BF16 bit.

    Storage, shape and alignment requirements are the same as :func:`pack_even`.
    """
    return _pack(src, dst, 1)
