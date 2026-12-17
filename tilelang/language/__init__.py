"""The language interface for tl programs."""

from __future__ import annotations

# from .parser import *
# now is fully compatible with the upstream
# tir script
# TODO(lei): remove this import once the
# upstream tir script is fully compatible
from tvm.script.parser.tir import *
from . import overrides as _overrides  # noqa: F401

# from .tir import prim_func, macro,  # noqa: F401
from .eager import *  # noqa: F401
from .tir.ir import *  # noqa: F401
from tilelang.layout import Layout, Fragment  # noqa: F401
from .proxy import ptr, make_tensor, Buffer, Tensor, StridedTensor, FragmentBuffer, SharedBuffer, LocalBuffer  # noqa: F401
from . import placement  # noqa: F401
from . import dist  # noqa: F401
from .placement import MeshReplicationType, MeshShardingPolicy, PlacementSpec  # noqa: F401
from .mesh_tensor import (  # noqa: F401
    MeshTensor,
    TensorWithMeta,
    get_rank_extent,
    get_local_extent,
)
from .mesh_symbols import mesh_nrows, mesh_ncols, mesh_ncores, nrows, ncols  # noqa: F401
from .loop import (
    Parallel,  # noqa: F401
    Tiles,  # noqa: F401
    Persistent,  # noqa: F401
    Pipelined,  # noqa: F401
    serial,  # noqa: F401
    unroll,  # noqa: F401
    vectorized,  # noqa: F401
    Serial,  # noqa: F401
    Unroll,  # noqa: F401
    Vectorized,  # noqa: F401
)
from .frame import has_let_value, get_let_value  # noqa: F401
from .math_intrinsics import *  # noqa: F401
from .kernel import (
    Kernel,  # noqa: F401
    KernelLaunchFrame,  # noqa: F401
    get_thread_binding,  # noqa: F401
    get_thread_bindings,  # noqa: F401
    get_block_binding,  # noqa: F401
    get_block_bindings,  # noqa: F401
)
from .warpgroup import ws  # noqa: F401
from .allocate import (
    alloc_var,  # noqa: F401
    alloc_local,  # noqa: F401
    alloc_shared,  # noqa: F401
    alloc_fragment,  # noqa: F401
    alloc_barrier,  # noqa: F401
    alloc_tmem,  # noqa: F401
    alloc_reducer,  # noqa: F401
    alloc_descriptor,  # noqa: F401
    alloc_wgmma_desc,  # noqa: F401
    alloc_tcgen05_smem_desc,  # noqa: F401
    alloc_tcgen05_instr_desc,  # noqa: F401
    empty,  # noqa: F401
)
from .copy_op import copy, c2d_im2col  # noqa: F401
from .mx import mx_pack, mx_unpack, mx_view  # noqa: F401
from .transpose_op import transpose  # noqa: F401
from .slide_op import slide_down, slide_up  # noqa: F401
from .pack_op import pack_even, pack_odd  # noqa: F401
from .dma import dma_load, dma_store  # noqa: F401
from tilelang.tileop.base import GemmWarpPolicy  # noqa: F401
from .gemm_op import gemm, gemm_v1, gemm_v2  # noqa: F401
from .experimental.gemm_sp import gemm_sp, gemm_sp_v2  # noqa: F401
from .fill_op import fill, clear  # noqa: F401
from .reduce_op import (
    reduce,  # noqa: F401
    reduce_max,  # noqa: F401
    reduce_min,  # noqa: F401
    reduce_sum,  # noqa: F401
    reduce_abssum,  # noqa: F401
    reduce_absmax,  # noqa: F401
    reduce_bitand,  # noqa: F401
    reduce_bitor,  # noqa: F401
    reduce_bitxor,  # noqa: F401
    cumsum,  # noqa: F401
    finalize_reducer,  # noqa: F401
    warp_reduce_sum,  # noqa: F401
    warp_reduce_max,  # noqa: F401
    warp_reduce_min,  # noqa: F401
    warp_reduce_bitand,  # noqa: F401
    warp_reduce_bitor,  # noqa: F401
)
from .print_op import print, device_assert  # noqa: F401
from .customize import (
    atomic_max,  # noqa: F401
    atomic_min,  # noqa: F401
    atomic_add,  # noqa: F401
    atomic_addx2,  # noqa: F401
    atomic_addx4,  # noqa: F401
    dp4a,  # noqa: F401
    clamp,  # noqa: F401
    reshape,  # noqa: F401
    view,  # noqa: F401
    atomic_load,  # noqa: F401
    atomic_store,  # noqa: F401
    loop_break,  # noqa: F401
)
from .logical import any_of, all_of  # noqa: F401
from .builtin import *  # noqa: F401
from .builtin import __ldg as __ldg  # noqa: F401
from .builtin import ldg32 as ldg32  # noqa: F401
from .builtin import ldg64 as ldg64  # noqa: F401
from .builtin import ldg128 as ldg128  # noqa: F401
from .builtin import ldg256 as ldg256  # noqa: F401
from .builtin import stg32 as stg32  # noqa: F401
from .builtin import stg64 as stg64  # noqa: F401
from .builtin import stg128 as stg128  # noqa: F401
from .builtin import stg256 as stg256  # noqa: F401

from . import comm  # noqa: F401

from .utils import index_to_coordinates  # noqa: F401

from .symbolics import dynamic, symbolic  # noqa: F401
from .annotations import (  # noqa: F401
    use_swizzle,
    annotate_layout,
    annotate_tileview,
    annotate_safe_value,
    annotate_l2_hit_ratio,
    annotate_restrict_buffers,
)

from .random import (
    rng_init,  # noqa: F401
    rng_rand,  # noqa: F401
    rng_rand_float,  # noqa: F401
)

from .pdl import (
    pdl_trigger,  # noqa: F401
    pdl_sync,  # noqa: F401
)

from .device_lib import _device_lib, _device_lib_call, topk, exp_refined, log_refined, reciprocal_refined, rsqrt_refined  # noqa: F401

from tvm.script.ir_builder.tir import match_buffer as _tvm_match_buffer
from . import dtypes as _dtypes


def match_buffer(param, shape=None, dtype=_dtypes.float32, *args, **kwargs):  # noqa: F811
    return _tvm_match_buffer(param, shape, _dtypes.normalize_dtype(dtype), *args, **kwargs)


def import_source(source: str | None = None):
    # source is the source code to be imported
    return block_attr({"pragma_import_c": source}) if source is not None else None
