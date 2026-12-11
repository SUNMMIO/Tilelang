"""Tests for the standalone Sunmmio Layout Inference pass.

Verifies that SunmmioLayoutInference correctly assigns CuteLayout
to SRAM and DRAM buffers via priority-based inference (kStrict > kCommon > kFree).
"""

import tilelang
import pytest
import tvm_ffi
from tilelang import tvm as tvm
from tvm import tir
from tvm.tir import PyStmtExprVisitor
from tvm.tir.transform import prim_func_pass
from tilelang.utils.target import determine_target
import tilelang as tl
import tilelang.language as T
import tilelang.env as env
from tilelang.layout import is_same_layout, make_mxznz_layout, make_mxzz_layout, make_zz_layout, make_nz_layout
from testing.python.sunmmio.common.compile_pipeline import target as sunmmio_target

tilelang.env.disable_cache()


# ---------------------------------------------------------------------------
# Test harness: the canonical layout-inference pipeline + a layout classifier.
# Every test runs `run_sunmmio_layout_inference` (so the pass order never
# drifts) and asserts with `assert_layout` (kind + block shape).
# ---------------------------------------------------------------------------

_dim_levels = tvm_ffi.get_global_func("tl.CuteLayout_dim_levels")
_mode_shape = tvm_ffi.get_global_func("tl.CuteLayout_mode_shape")
_mode_stride = tvm_ffi.get_global_func("tl.CuteLayout_mode_stride")

# Populated by LayoutVisual; run_sunmmio_layout_inference returns a fresh copy.
collected_result = {}


@sunmmio_target("sunmmio")
def mx_weight_staging_kernel(
    n=64,
    dtype=T.mxfp8,
    stages=1,
    communication="copy",
    input_kind="mxznz",
    stage_kind=None,
    transpose_b=False,
    k=512,
    activation_conflict=False,
):
    m = 32
    weight_shape = (n, k) if transpose_b else (k, n)
    input_shape = (k // 4, n) if communication == "gather" else weight_shape
    input_layout = (make_mxznz_layout if input_kind == "mxznz" else make_mxzz_layout)(input_shape, dtype=dtype)
    stage_layout = (
        None if stage_kind is None else (make_mxznz_layout if stage_kind == "mxznz" else make_mxzz_layout)(weight_shape, dtype=dtype)
    )
    send_layout = (
        None if stage_kind is None else (make_mxznz_layout if stage_kind == "mxznz" else make_mxzz_layout)(input_shape, dtype=dtype)
    )
    replicated = T.placement.replicated()

    def transfer(source, dest):
        if communication == "gather":
            return T.comm.all_gather(source, dest, direction="v", axis=0)
        if communication == "broadcast":
            return T.comm.broadcast(source, dest, 0, direction="v")
        if communication == "put":
            return T.comm.put(source, dest, 0, 4)
        return T.copy(source, dest)

    @T.prim_func
    def main(
        A: T.MeshTensor((m, k), replicated, dtype, layout=make_mxzz_layout((m, k), dtype=dtype)),
        W: T.MeshTensor(input_shape, replicated, dtype, layout=input_layout),
        C: T.MeshTensor((m, n), replicated, T.float32, layout=make_zz_layout((m, n))),
    ):
        with T.Kernel():
            a_stage = T.alloc_shared((m, k), dtype, scope="shared.rsram")
            a = T.alloc_shared((m, k), dtype)
            w = T.alloc_shared(weight_shape, dtype)
            c = T.alloc_shared((m, n), T.float32)
            T.copy(A, a_stage)
            T.copy(a_stage, a)
            if communication != "copy":
                w_send = T.alloc_shared(input_shape, dtype, scope="shared.rsram")
                if stage_kind is not None:
                    T.annotate_layout({w_send: send_layout})
                T.copy(W, w_send)
            if stages > 0:
                w_stage = T.alloc_shared(weight_shape, dtype, scope="shared.rsram")
                if stage_kind is not None:
                    T.annotate_layout({w_stage: stage_layout})
                if communication == "copy":
                    T.copy(W, w_stage)
                else:
                    transfer(w_send, w_stage)
                if stages > 1:
                    w_stage2 = T.alloc_shared(weight_shape, dtype, scope="shared.rsram")
                    if stage_kind is not None:
                        T.annotate_layout({w_stage2: stage_layout})
                    T.copy(w_stage, w_stage2)
                    T.copy(w_stage2, w)
                else:
                    T.copy(w_stage, w)
            elif communication == "copy":
                T.copy(W, w)
            else:
                transfer(w_send, w)
            T.gemm(a, w, c, transpose_B=transpose_b, clear_accum=True)
            if activation_conflict:
                other_a = T.alloc_shared(weight_shape, dtype)
                other_w = T.alloc_shared((n, 64), dtype)
                other_c = T.alloc_shared((k, 64), T.float32)
                T.copy(w_stage, other_a)
                T.gemm(other_a, other_w, other_c, clear_accum=True)
            T.copy(c, C)

    return main


@pytest.mark.parametrize("dtype", [T.mxfp8, T.mxfp4])
@pytest.mark.parametrize("n", [32, 64, 512])
@pytest.mark.parametrize("stages", [0, 1, 2])
@pytest.mark.parametrize("communication", ["copy", "gather"])
def test_mx_weight_requirement_propagates_through_staging(dtype, n, stages, communication):
    kernel = mx_weight_staging_kernel(n, dtype, stages, communication)
    layouts = run_sunmmio_layout_inference(tvm.IRModule({"main": kernel}), determine_target("sunmmio", return_object=True))
    weight_shape = (512, n)
    expected_weight = tvm_ffi.get_global_func("tl.sunmmio.make_mxznn")(list(weight_shape), [0, 1], dtype)
    assert is_same_layout(layouts["w"], expected_weight)
    for name in ("w_stage", "w_stage2", "w_send"):
        if name in layouts:
            shape = (128, n) if name == "w_send" else weight_shape
            assert is_same_layout(layouts[name], make_mxznz_layout(shape, dtype=dtype))
    input_shape = (128, n) if communication == "gather" else weight_shape
    assert is_same_layout(layouts["W"], make_mxznz_layout(input_shape, dtype=dtype))
    assert is_same_layout(layouts["a_stage"], make_mxzz_layout((32, 512), dtype=dtype))
    assert is_same_layout(layouts["a"], make_mxzz_layout((32, 512), dtype=dtype))


@pytest.mark.parametrize("communication", ["copy", "gather", "broadcast", "put"])
@pytest.mark.parametrize("n", [32, 64, 512])
@pytest.mark.parametrize("stages", [0, 2])
def test_mx_weight_rejects_wrong_input_during_inference(communication, n, stages):
    kernel = mx_weight_staging_kernel(n=n, stages=stages, communication=communication, input_kind="mxzz")
    with pytest.raises(Exception, match="MX weight layout conflict.*requires MXZNZ"):
        run_sunmmio_layout_inference(tvm.IRModule({"main": kernel}), determine_target("sunmmio", return_object=True))


@pytest.mark.parametrize("communication", ["copy", "gather", "broadcast", "put"])
def test_mx_weight_rejects_immutable_staging_conflict(communication):
    kernel = mx_weight_staging_kernel(stages=2, communication=communication, stage_kind="mxzz")
    with pytest.raises(Exception, match="MX weight layout conflict.*requires MXZNZ"):
        run_sunmmio_layout_inference(tvm.IRModule({"main": kernel}), determine_target("sunmmio", return_object=True))


@pytest.mark.parametrize("communication", ["copy", "gather", "broadcast", "put"])
def test_mx_weight_accepts_explicit_staging(communication):
    kernel = mx_weight_staging_kernel(stages=2, communication=communication, stage_kind="mxznz")
    layouts = run_sunmmio_layout_inference(tvm.IRModule({"main": kernel}), determine_target("sunmmio", return_object=True))
    for name in ("w_stage", "w_stage2"):
        assert is_same_layout(layouts[name], make_mxznz_layout((512, 64), dtype=T.mxfp8))


def test_mx_weight_rejects_conflicting_activation_consumer():
    kernel = mx_weight_staging_kernel(activation_conflict=True)
    with pytest.raises(Exception, match="MX weight layout conflict.*ASRAM MXZZ"):
        run_sunmmio_layout_inference(tvm.IRModule({"main": kernel}), determine_target("sunmmio", return_object=True))


@sunmmio_target("sunmmio")
def mx_weight_slot_region_kernel(column=64, dtype=T.mxfp8):
    replicated = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor((32, 512), replicated, dtype, layout=make_mxzz_layout((32, 512), dtype=dtype)),
        W: T.MeshTensor((2, 512, 128), replicated, dtype, layout=make_mxznz_layout((2, 512, 128), dtype=dtype)),
        C: T.MeshTensor((32, 64), replicated, T.float32, layout=make_zz_layout((32, 64))),
    ):
        with T.Kernel():
            a = T.alloc_shared((32, 512), dtype)
            w_stage = T.alloc_shared((512, 64), dtype, scope="shared.rsram")
            w = T.alloc_shared((512, 64), dtype)
            c = T.alloc_shared((32, 64), T.float32)
            T.copy(A, a)
            T.copy(W[1:2, :, column : column + 64], w_stage)
            T.copy(w_stage, w)
            T.gemm(a, w, c, clear_accum=True)
            T.copy(c, C)

    return main


def test_mx_weight_rejects_unaligned_region_during_inference():
    kernel = mx_weight_slot_region_kernel(column=1)
    with pytest.raises(Exception, match="MX weight region.*whole aligned 32x32 blocks"):
        run_sunmmio_layout_inference(tvm.IRModule({"main": kernel}), determine_target("sunmmio", return_object=True))


@tir.functor.visitor
class _LayoutVisualVisitor(PyStmtExprVisitor):
    def visit_block_(self, op: tir.Block) -> None:
        anns = op.annotations
        # ApplyToIR annotates every block with the final maps; capture the SRAM
        # layout_map and the DRAM global_layout_map, merged by buffer name.
        if "layout_map" not in anns and "global_layout_map" not in anns:
            return
        collected_result.clear()
        for map_key in ("layout_map", "global_layout_map"):
            if map_key in anns:
                for key, layout in anns[map_key].items():
                    collected_result[key.name] = layout


def LayoutVisual():
    """Pass that records the final layout maps into ``collected_result``."""

    def pass_fn(func: tir.PrimFunc, mod, ctx):
        _LayoutVisualVisitor().visit_stmt(func.body)
        return func

    return prim_func_pass(pass_fn, opt_level=0)


def apply_passes_up_to_layout_inference(mod, target):
    """Run the canonical Sunmmio layout-inference pipeline."""
    mod = tvm.tir.transform.BindTarget(target)(mod)
    mod = tl.transform.ResolveSunmmioMeshSymbols()(mod)
    mod = tl.transform.AddWrapperForSingleBufStore()(mod)
    mod = tl.transform.LegalizeNegativeIndex()(mod)
    mod = tl.transform.InjectAssumes()(mod)
    mod = tl.transform.Simplify()(mod)
    mod = tl.transform.InferSramScope()(mod)
    mod = tl.transform.LegalizeSunmmioDataPath()(mod)
    mod = tl.transform.LayoutReducer()(mod)
    mod = tl.transform.SunmmioLayoutInference()(mod)
    return mod


def extract_layout_maps(func):
    """Return the SRAM and DRAM layout maps from block annotations."""
    layout_map = None
    global_layout_map = None

    def visit(node):
        nonlocal layout_map, global_layout_map
        if isinstance(node, tir.Block):
            anns = node.annotations
            if "layout_map" in anns:
                layout_map = anns["layout_map"]
            if "global_layout_map" in anns:
                global_layout_map = anns["global_layout_map"]

    tvm.tir.stmt_functor.post_order_visit(func.body, visit)
    return layout_map, global_layout_map


def get_buf_by_name(layout_map, name):
    """Return ``(buffer, layout)`` for a layout-map entry by buffer name."""
    for buf, layout in layout_map.items():
        if buf.name == name:
            return buf, layout
    return None, None


def run_sunmmio_layout_inference(mod, target):
    """Run the canonical Sunmmio layout-inference pipeline and return the
    inferred per-buffer layouts as ``{buffer_name: Layout}``.

    Negative tests that expect a failure inside ``SunmmioLayoutInference`` should
    wrap this call in ``pytest.raises`` (they never reach the capture step).
    """
    with tvm.target.Target(target):
        mod = apply_passes_up_to_layout_inference(mod, target)
        LayoutVisual()(mod)
    return dict(collected_result)


def _maybe_int(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return x  # symbolic stride/shape; leave as-is


def _per_dim_modes(layout):
    """Split the flat (mode_shape, mode_stride) arrays into per-dim modes,
    innermost-mode-first (index 0 is innermost), matching the C++ convention."""
    inner = getattr(layout, "_layout", layout)
    dim_levels = [int(x) for x in _dim_levels(inner)]
    shapes = [_maybe_int(x) for x in _mode_shape(inner)]
    strides = [_maybe_int(x) for x in _mode_stride(inner)]
    dims = []
    i = 0
    for n in dim_levels:
        dims.append({"shape": shapes[i : i + n], "stride": strides[i : i + n]})
        i += n
    return dims


def layout_kind(layout):
    """Classify a CuteLayout as RowMajor, ZZ (any ZZ-like: ZZ/ZZZ/ZZN), or NZ.
    Mirrors C++ ``sunmmio::IsZZLike``: among the last two blocked dims, ZZ-like
    means the higher-indexed dim's innermost stride is smaller."""
    dims = _per_dim_modes(layout)
    blocked = [d for d, m in enumerate(dims) if len(m["shape"]) > 1]
    if len(blocked) < 2:
        return "RowMajor"
    ax0, ax1 = blocked[-2], blocked[-1]
    s0 = dims[ax0]["stride"][0]
    s1 = dims[ax1]["stride"][0]
    if isinstance(s0, int) and isinstance(s1, int):
        return "ZZ" if s1 < s0 else "NZ"
    return "ZZ" if s1 == 1 else "NZ"  # fallback: inner stride 1 is ZZ-like


def block_shape(layout):
    """Return ``(height, width)`` block extent of a blocked layout, or None."""
    dims = _per_dim_modes(layout)
    blocked = [d for d, m in enumerate(dims) if len(m["shape"]) > 1]
    if len(blocked) < 2:
        return None
    ax0, ax1 = blocked[-2], blocked[-1]
    return (dims[ax0]["shape"][0], dims[ax1]["shape"][0])


def assert_layout(layouts, name, kind, block=(32, 32)):
    """Assert ``layouts[name]`` has the expected kind (and block shape, unless
    RowMajor or ``block`` is None)."""
    assert name in layouts, f"{name!r} not in layout_map; have {sorted(layouts)}"
    lay = layouts[name]
    got = layout_kind(lay)
    assert got == kind, f"{name}: expected {kind}, got {got}  ({lay})"
    if kind != "RowMajor" and block is not None:
        got_block = block_shape(lay)
        assert tuple(got_block) == tuple(block), f"{name}: expected block {tuple(block)}, got {got_block}  ({lay})"


# ---------------------------------------------------------------------------
# Test: GEMM layout values — ZZ for A/C, ZZ/NZ for B based on transB
# ---------------------------------------------------------------------------

M, N, K = 128, 128, 64
BLOCK_M, BLOCK_N, BLOCK_K = 64, 64, 32
DTYPE = T.float16
ACCUM_DTYPE = T.float32


def gemm_kernel_notransB():
    @T.prim_func
    def main(
        A: T.Tensor((M, K), DTYPE),
        B: T.Tensor((K, N), DTYPE),
        C: T.Tensor((M, N), ACCUM_DTYPE),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((BLOCK_M, BLOCK_K), DTYPE)
            B_shared = T.alloc_shared((BLOCK_K, BLOCK_N), DTYPE)
            C_shared = T.alloc_shared((BLOCK_M, BLOCK_N), ACCUM_DTYPE)

            for bx in T.serial(T.ceildiv(N, BLOCK_N)):
                for by in T.serial(T.ceildiv(M, BLOCK_M)):
                    T.clear(C_shared)
                    for k in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=3):
                        T.copy(A[by * BLOCK_M, k * BLOCK_K], A_shared)
                        T.copy(B[k * BLOCK_K, bx * BLOCK_N], B_shared)
                        T.gemm(A_shared, B_shared, C_shared, transpose_B=False)

                    T.copy(C_shared, C[by * BLOCK_M, bx * BLOCK_N])

    return tvm.IRModule({"main": main})


def gemm_kernel_transB():
    @T.prim_func
    def main(
        A: T.Tensor((M, K), DTYPE),
        B: T.Tensor((N, K), DTYPE),  # transposed shape
        C: T.Tensor((M, N), ACCUM_DTYPE),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((BLOCK_M, BLOCK_K), DTYPE)
            B_shared = T.alloc_shared((BLOCK_N, BLOCK_K), DTYPE)  # transposed tile
            C_shared = T.alloc_shared((BLOCK_M, BLOCK_N), ACCUM_DTYPE)

            for bx in T.serial(T.ceildiv(N, BLOCK_N)):
                for by in T.serial(T.ceildiv(M, BLOCK_M)):
                    T.clear(C_shared)
                    for k in T.Pipelined(T.ceildiv(K, BLOCK_K), num_stages=3):
                        T.copy(A[by * BLOCK_M, k * BLOCK_K], A_shared)
                        T.copy(B[bx * BLOCK_N, k * BLOCK_K], B_shared)
                        T.gemm(A_shared, B_shared, C_shared, transpose_B=True)

                    T.copy(C_shared, C[by * BLOCK_M, bx * BLOCK_N])

    return tvm.IRModule({"main": main})


def test_gemm_layout_inference():
    """Verify Gemm assigns ZZ to A(ASRAM), NZ to B(WSRAM, transB=False), ZZ to C(RSRAM)."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(gemm_kernel_notransB(), target)

    # DRAM params are captured too (row-major by default).
    for name in ("A", "B", "C"):
        assert name in layouts, f"{name} (DRAM) not in layouts, got {sorted(layouts)}"

    # A (ASRAM): ZZ, B (WSRAM): NZ (transB=False, TMM.MN), C (RSRAM): ZZ — fp16 block (32,32)
    assert_layout(layouts, "A_shared", "ZZ", block=(32, 32))
    assert_layout(layouts, "B_shared", "NZ", block=(32, 32))
    assert_layout(layouts, "C_shared", "ZZ", block=(32, 32))


def test_gemm_transB_layout_inference():
    """Verify Gemm with transB=True assigns ZZ (not NZ) to B(WSRAM)."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(gemm_kernel_transB(), target)

    # B (WSRAM): ZZ for transB=True (TMM.MT mode)
    assert_layout(layouts, "B_shared", "ZZ", block=(32, 32))


# ---------------------------------------------------------------------------
# Test: Copy-only kernel — default ZZ for RSRAM
# ---------------------------------------------------------------------------


def copy_only_kernel():
    M, N = 128, 128
    block_M, block_N = 64, 64
    dtype = T.float16

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        B: T.Tensor((M, N), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")

            for bx in T.serial(T.ceildiv(N, block_N)):
                for by in T.serial(T.ceildiv(M, block_M)):
                    T.copy(A[by * block_M, bx * block_N], A_shared)
                    T.copy(A_shared, B[by * block_M, bx * block_N])

    return tvm.IRModule({"main": main})


def test_copy_only_layout_inference():
    """Copy-only kernel: RSRAM gets layout from Phase 3 scope-dependent defaults.

    Copy is the most flexible op — it bridges any layout mismatch via
    dma_layout_transform and does not propagate layouts.  In a copy-only
    kernel (no Gemm/Comm/Reduce to seed SRAM layouts), RSRAM receives the
    scope-dependent default: ZZ with (32, 32) block shape.
    """
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(copy_only_kernel(), target)

    # RSRAM buffer A_shared gets the Phase 3 default: ZZ(32, 32).
    assert_layout(layouts, "A_shared", "ZZ", block=(32, 32))


# ---------------------------------------------------------------------------
# Test: Every SRAM buffer gets a layout (completeness)
# ---------------------------------------------------------------------------


def test_all_sram_buffers_get_layouts():
    """Verify every allocated SRAM buffer ends up with a layout."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(gemm_kernel_notransB(), target)

    # A_shared (ASRAM), B_shared (WSRAM), C_shared (RSRAM) — one per SRAM scope.
    for name in ("A_shared", "B_shared", "C_shared"):
        assert name in layouts, f"{name} missing a layout, got {sorted(layouts)}"


# ---------------------------------------------------------------------------
# Test: Non-Sunmmio target raises error
# ---------------------------------------------------------------------------


def test_pass_requires_sunmmio_target():
    """SunmmioLayoutInference should error on non-Sunmmio targets."""
    target = determine_target("cuda", return_object=True)
    if target is None:
        pytest.skip("CUDA target not available")

    with tvm.target.Target(target):
        mod = gemm_kernel_notransB()
        mod = tvm.tir.transform.BindTarget(target)(mod)

        # Should raise an error because target is not Sunmmio
        with pytest.raises(tvm.error.InternalError):
            mod = tl.transform.SunmmioLayoutInference()(mod)


# ---------------------------------------------------------------------------
# Test: DRAM buffers get global_layout_map entries (row-major by default)
# ---------------------------------------------------------------------------


def test_dram_default_row_major():
    """Verify DRAM buffers without tensor_meta get row-major layout."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(copy_only_kernel(), target)

    # DRAM buffers without tensor_meta default to row-major.
    assert_layout(layouts, "A", "RowMajor")
    assert_layout(layouts, "B", "RowMajor")


# ---------------------------------------------------------------------------
# Test: Reduce along blockwise axis — dst should be row-major
# ---------------------------------------------------------------------------


def reduce_blockwise_kernel():
    """Gemm produces ZZ on C_shared (RSRAM), then reduce along axis 1 (blockwise)."""
    M, N, K = 128, 128, 64
    block_M, block_N, block_K = 64, 64, 32
    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M,), accum_dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)
            C_reduce = T.alloc_shared((block_M,), accum_dtype, scope="shared.rsram")

            for bx in T.serial(T.ceildiv(M, block_M)):
                T.clear(C_shared)
                for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                    T.copy(A[bx * block_M, k * block_K], A_shared)
                    T.copy(B[k * block_K, 0], B_shared)
                    T.gemm(A_shared, B_shared, C_shared, transpose_B=False)

                T.reduce_sum(C_shared, C_reduce, dim=1)
                T.copy(C_reduce, C[bx * block_M])

    return tvm.IRModule({"main": main})


def test_reduce_blockwise_axis_gives_row_major():
    """Reduce along blockwise axis (dim=1 of 2D ZZ) → dst should be row-major."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(reduce_blockwise_kernel(), target)

    # Reduce lowering materializes the reduced source/result as canonical
    # src_buffer/dst_buffer entries. The source keeps C_shared's ZZ layout, and
    # the result becomes row-major because the reduced axis was blocked.
    assert_layout(layouts, "src_buffer", "ZZ", block=(32, 32))
    assert_layout(layouts, "dst_buffer", "RowMajor")


# ---------------------------------------------------------------------------
# Test: Reduce along outer axis — dst should preserve ZZ
# ---------------------------------------------------------------------------


def reduce_outer_kernel():
    """3D buffer annotated with ZZ on last two dims, reduce along axis 0 (outer)."""
    block_M, block_N = 64, 64
    batch = 32
    dtype = T.float16

    # Create ZZ layout for the 3D buffer (ZZ on inner two dims)
    zz_3d = make_zz_layout((batch, block_M, block_N), axes=[1, 2], block_shape=[32, 32])

    @T.prim_func
    def main(
        A: T.Tensor((batch, block_M, block_N), dtype),
        B: T.Tensor((block_M, block_N), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((batch, block_M, block_N), dtype, scope="shared.rsram")
            B_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")

            T.annotate_layout({A_shared: zz_3d})
            T.copy(A[0, 0, 0], A_shared)
            T.reduce_sum(A_shared, B_shared, dim=0)
            T.copy(B_shared, B[0, 0])

    return tvm.IRModule({"main": main})


def test_reduce_outer_axis_preserves_zz():
    """Reduce along outer axis (dim=0 of 3D ZZ) → dst should preserve ZZ on inner dims."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(reduce_outer_kernel(), target)

    # Reduce lowering rewrites the source/result to canonical buffer names.
    # Reducing the outer axis preserves ZZ on the 2D result.
    assert_layout(layouts, "src_buffer", "ZZ", block=(32, 32))
    assert_layout(layouts, "dst_buffer", "ZZ", block=(32, 32))


# ---------------------------------------------------------------------------
# Test: 3D ZZ, reduce along blocked axis → row-major
# ---------------------------------------------------------------------------


def reduce_3d_zz_blocked_axis_kernel():
    """3D ZZ on dims [1,2], reduce along dim 2 (a blocked axis)."""
    batch = 8
    block_M, block_N = 64, 64
    dtype = T.float16

    zz_3d = make_zz_layout((batch, block_M, block_N), axes=[1, 2], block_shape=[32, 32])

    @T.prim_func
    def main(
        A: T.Tensor((batch, block_M, block_N), dtype),
        B: T.Tensor((batch, block_M), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((batch, block_M, block_N), dtype, scope="shared.rsram")
            B_shared = T.alloc_shared((batch, block_M), dtype, scope="shared.rsram")

            T.annotate_layout({A_shared: zz_3d})
            T.copy(A[0, 0, 0], A_shared)
            T.reduce_sum(A_shared, B_shared, dim=2)
            T.copy(B_shared, B[0, 0])

    return tvm.IRModule({"main": main})


def test_reduce_3d_zz_blocked_axis_gives_row_major():
    """3D ZZ, reduce along blocked axis (dim=2) → dst should be row-major."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(reduce_3d_zz_blocked_axis_kernel(), target)

    # Reducing a blocked axis destroys the block structure.
    assert_layout(layouts, "dst_buffer", "RowMajor")


# ---------------------------------------------------------------------------
# Test: 3D NZ, reduce along outer axis → preserves 2D NZ
# ---------------------------------------------------------------------------


def reduce_3d_nz_outer_axis_kernel():
    """3D NZ on dims [1,2], reduce along dim 0 (outer axis)."""
    batch = 8
    block_M, block_N = 64, 64
    dtype = T.float16

    nz_3d = make_nz_layout((batch, block_M, block_N), axes=[1, 2], block_shape=[32, 32])

    @T.prim_func
    def main(
        A: T.Tensor((batch, block_M, block_N), dtype),
        B: T.Tensor((block_M, block_N), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((batch, block_M, block_N), dtype, scope="shared.rsram")
            B_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")

            T.annotate_layout({A_shared: nz_3d})
            T.copy(A[0, 0, 0], A_shared)
            T.reduce_sum(A_shared, B_shared, dim=0)
            T.copy(B_shared, B[0, 0])

    return tvm.IRModule({"main": main})


def test_reduce_3d_nz_outer_axis_preserves_nz():
    """3D NZ, reduce along outer axis (dim=0) → dst should preserve 2D NZ."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(reduce_3d_nz_outer_axis_kernel(), target)

    # Reducing the outer axis of a 3D NZ preserves NZ on the 2D result.
    assert_layout(layouts, "dst_buffer", "NZ", block=(32, 32))


# ---------------------------------------------------------------------------
# Test: 3D row-major, reduce along outer axis → 2D row-major
# ---------------------------------------------------------------------------


def reduce_3d_row_major_outer_axis_kernel():
    """3D row-major, reduce along dim 0 (outer axis)."""
    batch = 8
    block_M, block_N = 64, 64
    dtype = T.float16

    from tilelang.layout.sunmmio_layouts import make_row_major

    rm_3d = make_row_major([batch, block_M, block_N])

    @T.prim_func
    def main(
        A: T.Tensor((batch, block_M, block_N), dtype),
        B: T.Tensor((block_M, block_N), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((batch, block_M, block_N), dtype, scope="shared.rsram")
            B_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")

            T.annotate_layout({A_shared: rm_3d})
            T.copy(A[0, 0, 0], A_shared)
            T.reduce_sum(A_shared, B_shared, dim=0)
            T.copy(B_shared, B[0, 0])

    return tvm.IRModule({"main": main})


def test_reduce_3d_row_major_outer_axis_preserves_row_major():
    """3D row-major, reduce along outer axis (dim=0) → dst should be 2D row-major."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(reduce_3d_row_major_outer_axis_kernel(), target)

    # Row-major in, row-major out (outer-axis reduce).
    assert_layout(layouts, "dst_buffer", "RowMajor")


# ---------------------------------------------------------------------------
# Test: 4D ZZ, reduce along outer axis → 3D with ZZ on last 2 dims
# ---------------------------------------------------------------------------


def reduce_4d_zz_outer_axis_kernel():
    """4D ZZ on dims [2,3], reduce along dim 0 (outer axis)."""
    d0, d1 = 2, 4
    block_M, block_N = 64, 64
    dtype = T.float16

    zz_4d = make_zz_layout((d0, d1, block_M, block_N), axes=[2, 3], block_shape=[32, 32])

    @T.prim_func
    def main(
        A: T.Tensor((d0, d1, block_M, block_N), dtype),
        B: T.Tensor((d1, block_M, block_N), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((d0, d1, block_M, block_N), dtype, scope="shared.rsram")
            B_shared = T.alloc_shared((d1, block_M, block_N), dtype, scope="shared.rsram")

            T.annotate_layout({A_shared: zz_4d})
            T.copy(A[0, 0, 0, 0], A_shared)
            T.reduce_sum(A_shared, B_shared, dim=0)
            T.copy(B_shared, B[0, 0, 0])

    return tvm.IRModule({"main": main})


def test_reduce_4d_zz_outer_axis_preserves_zz():
    """4D ZZ, reduce along outer axis (dim=0) → 3D dst with ZZ on last 2 dims."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(reduce_4d_zz_outer_axis_kernel(), target)

    # 4D ZZ, reduce outer axis: 3D with ZZ preserved on the inner two dims.
    assert_layout(layouts, "dst_buffer", "ZZ", block=(32, 32))


# ---------------------------------------------------------------------------
# Test: Broadcast propagates ZZ layout from src to dst
# ---------------------------------------------------------------------------


def broadcast_zz_kernel():
    """Gemm produces ZZ on C_shared (RSRAM), broadcast to B_shared (RSRAM)."""
    M, N, K = 128, 128, 64
    block_M, block_N, block_K = 64, 64, 32
    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), accum_dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)
            C_bcast = T.alloc_shared((block_M, block_N), accum_dtype, scope="shared.rsram")

            for bx in T.serial(T.ceildiv(N, block_N)):
                for by in T.serial(T.ceildiv(M, block_M)):
                    T.clear(C_shared)
                    for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                        T.copy(A[by * block_M, k * block_K], A_shared)
                        T.copy(B[k * block_K, bx * block_N], B_shared)
                        T.gemm(A_shared, B_shared, C_shared, transpose_B=False)

                    T.comm.broadcast(C_shared, C_bcast, (1, 2), direction="all")
                    T.copy(C_bcast, C[by * block_M, bx * block_N])

    return tvm.IRModule({"main": main})


def test_broadcast_propagates_zz():
    """Broadcast: src has ZZ from Gemm → dst should also get ZZ."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(broadcast_zz_kernel(), target)

    # C_shared has ZZ from Gemm; broadcast propagates ZZ to C_bcast.
    assert_layout(layouts, "C_shared", "ZZ", block=(32, 32))
    assert_layout(layouts, "C_bcast", "ZZ", block=(32, 32))


# ---------------------------------------------------------------------------
# Test: Broadcast propagates annotated NZ layout
# ---------------------------------------------------------------------------


def broadcast_nz_kernel():
    """Annotate src with NZ, broadcast to dst — dst should get NZ."""
    block_M, block_N = 64, 64
    dtype = T.float16

    nz_layout = make_nz_layout((block_M, block_N), axes=[0, 1], block_shape=[32, 32])

    @T.prim_func
    def main(
        A: T.Tensor((block_M, block_N), dtype),
        B: T.Tensor((block_M, block_N), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")
            B_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")

            T.annotate_layout({A_shared: nz_layout})
            T.copy(A[0, 0], A_shared)
            T.comm.broadcast(A_shared, B_shared, (1, 2), direction="all")
            T.copy(B_shared, B[0, 0])

    return tvm.IRModule({"main": main})


def test_broadcast_propagates_nz():
    """Broadcast: src annotated NZ → dst should also get NZ (not ZZ)."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(broadcast_nz_kernel(), target)

    # Annotated NZ src → dst also gets NZ.
    assert_layout(layouts, "B_shared", "NZ", block=(32, 32))


def broadcast_from_global_to_rsram_kernel():
    """Broadcast directly from a global input into RSRAM."""
    block_M, block_N = 64, 64
    dtype = T.float16

    @T.prim_func
    def main(
        A: T.Tensor((block_M, block_N), dtype),
        B: T.Tensor((block_M, block_N), dtype),
    ):
        with T.Kernel():
            B_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")

            T.comm.broadcast(A, B_shared, (1, 2), direction="h")
            T.copy(B_shared, B[0, 0])

    return tvm.IRModule({"main": main})


def test_broadcast_accepts_global_src_for_layout_inference():
    """Comm layout inference should accept global src and keep DRAM layout separate."""
    target = determine_target("Sunmmio", return_object=True)
    with tvm.target.Target(target):
        mod = broadcast_from_global_to_rsram_kernel()
        mod = apply_passes_up_to_layout_inference(mod, target)

        func = list(mod.functions.values())[0]
        layout_map, global_layout_map = extract_layout_maps(func)
        assert layout_map is not None
        assert global_layout_map is not None

        buf_b, _ = get_buf_by_name(layout_map, "B_shared")
        assert buf_b is not None, "B_shared not in layout_map"
        assert all(buf.name != "A" for buf in layout_map)
        assert any(buf.name == "A" for buf in global_layout_map)


# ---------------------------------------------------------------------------
# Test: repeated comm propagation ignores stride differences on unit modes
# ---------------------------------------------------------------------------


def comm_put_singleton_stride_kernel():
    """Two row transfers that previously derived equivalent singleton strides."""

    @T.prim_func
    def main():
        with T.Kernel():
            src = T.alloc_shared((2, 4, 4, 8), T.bfloat16, scope="shared.rsram")
            dst = T.alloc_shared((2, 4, 4, 8), T.bfloat16, scope="shared.rsram")
            T.comm.put(src, dst, (1, 0), (0, 0))
            T.comm.put(src, dst, (2, 0), (0, 0))

    return tvm.IRModule({"main": main})


def test_comm_put_accepts_equivalent_singleton_mode_strides():
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(comm_put_singleton_stride_kernel(), target)

    assert_layout(layouts, "src", "ZZ", block=(32, 32))
    assert_layout(layouts, "dst", "ZZ", block=(32, 32))


def comm_put_non_singleton_conflict_kernel():
    """Two incompatible source layouts must still conflict on one destination."""

    shape = (64, 64)
    zz = make_zz_layout(shape, axes=[0, 1], block_shape=[32, 32])
    zn = make_nz_layout(shape, axes=[0, 1], block_shape=[32, 32])

    @T.prim_func
    def main():
        with T.Kernel():
            zz_src = T.alloc_shared(shape, T.float16, scope="shared.rsram")
            zn_src = T.alloc_shared(shape, T.float16, scope="shared.rsram")
            dst = T.alloc_shared(shape, T.float16, scope="shared.rsram")
            T.annotate_layout({zz_src: zz, zn_src: zn})
            T.comm.put(zz_src, dst, (0, 0), (1, 0))
            T.comm.put(zn_src, dst, (2, 0), (1, 0))

    return tvm.IRModule({"main": main})


def test_comm_put_still_rejects_non_singleton_layout_conflict():
    target = determine_target("Sunmmio", return_object=True)
    with pytest.raises(tvm.error.InternalError, match='layout conflict on buffer "dst"'):
        run_sunmmio_layout_inference(comm_put_non_singleton_conflict_kernel(), target)


# ---------------------------------------------------------------------------
# Test: Put propagates ZZ layout between src and dst
# ---------------------------------------------------------------------------


def put_zz_kernel():
    """Gemm produces ZZ on C_shared, put to C_put — C_put should get ZZ."""
    M, N, K = 128, 128, 64
    block_M, block_N, block_K = 64, 64, 32
    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), accum_dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)
            C_put = T.alloc_shared((block_M, block_N), accum_dtype, scope="shared.rsram")

            for bx in T.serial(T.ceildiv(N, block_N)):
                for by in T.serial(T.ceildiv(M, block_M)):
                    T.clear(C_shared)
                    for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                        T.copy(A[by * block_M, k * block_K], A_shared)
                        T.copy(B[k * block_K, bx * block_N], B_shared)
                        T.gemm(A_shared, B_shared, C_shared, transpose_B=False)

                    T.comm.put(C_shared, C_put, (1, 2), (2, 3))
                    T.copy(C_put, C[by * block_M, bx * block_N])

    return tvm.IRModule({"main": main})


def test_put_propagates_zz():
    """Put: src has ZZ from Gemm → dst should get ZZ."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(put_zz_kernel(), target)

    # put propagates the Gemm ZZ from C_shared to C_put.
    assert_layout(layouts, "C_put", "ZZ", block=(32, 32))


# ---------------------------------------------------------------------------
# Test: Allgather propagates ZZ layout (2D send → 3D recv)
# ---------------------------------------------------------------------------


def allgather_zz_kernel():
    """Gemm produces ZZ on C_shared, allgather to C_gather (3D)."""
    M, N, K = 128, 128, 64
    block_M, block_N, block_K = 64, 64, 32
    dtype = T.float16
    accum_dtype = T.float32

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), accum_dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)
            C_gather = T.alloc_shared((16, block_M, block_N), accum_dtype, scope="shared.rsram")

            for bx in T.serial(T.ceildiv(N, block_N)):
                for by in T.serial(T.ceildiv(M, block_M)):
                    T.clear(C_shared)
                    for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                        T.copy(A[by * block_M, k * block_K], A_shared)
                        T.copy(B[k * block_K, bx * block_N], B_shared)
                        T.gemm(A_shared, B_shared, C_shared, transpose_B=False)

                    T.comm.all_gather(C_shared, C_gather, direction="all")

    return tvm.IRModule({"main": main})


def test_allgather_propagates_zz():
    """Allgather: 2D ZZ send → 3D recv. ZZ should land on last 2 dims of recv."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(allgather_zz_kernel(), target)

    # 2D ZZ send → 3D recv: ZZ lands on the last two dims.
    assert_layout(layouts, "C_gather", "ZZ", block=(32, 32))


# ---------------------------------------------------------------------------
# Test: Allgather propagates row-major layout
# ---------------------------------------------------------------------------


def allgather_row_major_kernel():
    """Row-major src, allgather to 3D recv — recv should be row-major."""
    block_M, block_N = 64, 64
    dtype = T.float16

    from tilelang.layout.sunmmio_layouts import make_row_major

    rm_layout = make_row_major([block_M, block_N])

    @T.prim_func
    def main(
        A: T.Tensor((block_M, block_N), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")
            A_gather = T.alloc_shared((16, block_M, block_N), dtype, scope="shared.rsram")

            T.annotate_layout({A_shared: rm_layout})
            T.copy(A[0, 0], A_shared)
            T.comm.all_gather(A_shared, A_gather, direction="all")

    return tvm.IRModule({"main": main})


def test_allgather_propagates_row_major():
    """Allgather: 2D row-major send → 3D recv should be row-major."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(allgather_row_major_kernel(), target)

    # Row-major src → 3D recv stays row-major.
    assert_layout(layouts, "A_gather", "RowMajor")


# ---------------------------------------------------------------------------
# Test: Immutable conflict — T.annotate_layout vs Gemm hardware requirement
# ---------------------------------------------------------------------------


def gemm_annotate_conflict_asram_kernel():
    """Annotate ASRAM buffer with NZ, but Gemm.A requires ZZ → conflict."""
    block_M, block_K = 64, 32
    block_N = 64
    dtype = T.float16
    accum_dtype = T.float32

    # NZ layout — incompatible with Gemm.A's ZZ requirement
    wrong_layout = make_nz_layout((block_M, block_K), axes=[0, 1], block_shape=[32, 32])

    @T.prim_func
    def main(
        A: T.Tensor((block_M, block_K), dtype),
        B: T.Tensor((block_K, block_N), dtype),
        C: T.Tensor((block_M, block_N), accum_dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            T.annotate_layout({A_shared: wrong_layout})
            T.clear(C_shared)
            T.copy(A[0, 0], A_shared)
            T.copy(B[0, 0], B_shared)
            T.gemm(A_shared, B_shared, C_shared, transpose_B=False)
            T.copy(C_shared, C[0, 0])

    return tvm.IRModule({"main": main})


def test_immutable_conflict_annotate_vs_gemm():
    """T.annotate_layout(NZ) on ASRAM buffer conflicts with Gemm's ZZ → hard error."""
    target = determine_target("Sunmmio", return_object=True)
    mod = gemm_annotate_conflict_asram_kernel()
    with pytest.raises(Exception, match="immutable layout"):
        run_sunmmio_layout_inference(mod, target)


def gemm_annotate_conflict_wsram_kernel():
    """Annotate WSRAM buffer with ZZ, but Gemm.B (transB=False) requires NZ → conflict."""
    block_M, block_K = 64, 32
    block_N = 64
    dtype = T.float16
    accum_dtype = T.float32

    # ZZ layout — incompatible with Gemm.B's NZ requirement when transB=False
    wrong_layout = make_zz_layout((block_K, block_N), axes=[0, 1], block_shape=[32, 32])

    @T.prim_func
    def main(
        A: T.Tensor((block_M, block_K), dtype),
        B: T.Tensor((block_K, block_N), dtype),
        C: T.Tensor((block_M, block_N), accum_dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            T.annotate_layout({B_shared: wrong_layout})
            T.clear(C_shared)
            T.copy(A[0, 0], A_shared)
            T.copy(B[0, 0], B_shared)
            T.gemm(A_shared, B_shared, C_shared, transpose_B=False)
            T.copy(C_shared, C[0, 0])

    return tvm.IRModule({"main": main})


def test_immutable_conflict_wsram_annotate_vs_gemm():
    """T.annotate_layout(ZZ) on WSRAM buffer conflicts with Gemm.B(transB=False)'s NZ → hard error."""
    target = determine_target("Sunmmio", return_object=True)
    mod = gemm_annotate_conflict_wsram_kernel()
    with pytest.raises(Exception, match="immutable layout"):
        run_sunmmio_layout_inference(mod, target)


def gemm_annotate_conflict_rsram_kernel():
    """Annotate RSRAM buffer with NZ, but Gemm.C requires ZZ → conflict."""
    block_M, block_N = 64, 64
    block_K = 32
    dtype = T.float16
    accum_dtype = T.float32

    # NZ layout — incompatible with Gemm.C's ZZ requirement
    wrong_layout = make_nz_layout((block_M, block_N), axes=[0, 1], block_shape=[32, 32])

    @T.prim_func
    def main(
        A: T.Tensor((block_M, block_K), dtype),
        B: T.Tensor((block_K, block_N), dtype),
        C: T.Tensor((block_M, block_N), accum_dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            T.annotate_layout({C_shared: wrong_layout})
            T.clear(C_shared)
            T.copy(A[0, 0], A_shared)
            T.copy(B[0, 0], B_shared)
            T.gemm(A_shared, B_shared, C_shared, transpose_B=False)
            T.copy(C_shared, C[0, 0])

    return tvm.IRModule({"main": main})


def test_immutable_conflict_rsram_annotate_vs_gemm():
    """T.annotate_layout(NZ) on RSRAM buffer conflicts with Gemm.C's ZZ → hard error."""
    target = determine_target("Sunmmio", return_object=True)
    mod = gemm_annotate_conflict_rsram_kernel()
    with pytest.raises(Exception, match="immutable layout"):
        run_sunmmio_layout_inference(mod, target)


# ---------------------------------------------------------------------------
# Test: DRAM NZ layout → Copy to ASRAM should fail IsZZLike validation
# ---------------------------------------------------------------------------


def dram_nz_to_asram_kernel():
    """DRAM buffer with NZ layout (via MeshTensor) copied to ASRAM → IsZZLike check should fail."""

    M, K, N = 64, 32, 64
    block_M, block_K, block_N = 64, 32, 64
    dtype = "float16"
    accum_dtype = "float32"

    policy = T.placement.full_shard(0, 1)

    # NZ layout on DRAM — incompatible with ASRAM (Gemm.A requires ZZ-like)
    nz_dram = make_nz_layout((M, K), axes=[0, 1], block_shape=[32, 32])

    A_tensor = T.MeshTensor((M, K), policy, dtype=dtype, layout=nz_dram)
    B_tensor = T.MeshTensor((K, N), policy, dtype=dtype)
    C_tensor = T.MeshTensor((M, N), policy, dtype=accum_dtype)

    @T.prim_func
    def kernel(A: A_tensor, B: B_tensor, C: C_tensor):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            T.clear(C_shared)
            T.copy(A[0, 0], A_shared)
            T.copy(B[0, 0], B_shared)
            T.gemm(A_shared, B_shared, C_shared, transpose_B=False)
            T.copy(C_shared, C[0, 0])

    return tvm.IRModule({"main": kernel})


def test_dram_nz_to_asram_succeeds_via_staged_rsram():
    """DRAM with NZ layout → Copy to ASRAM succeeds via LegalizeSunmmioDataPath staging through RSRAM.

    LegalizeSunmmioDataPath rewrites global→asram into global→rsram + rsram→asram,
    so layout inference assigns a ZZ layout to the ASRAM buffer regardless of the
    DRAM layout.
    """
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(dram_nz_to_asram_kernel(), target)

    # LegalizeSunmmioDataPath stages global→asram through RSRAM, so the ASRAM
    # buffer still gets an inferred layout despite the DRAM NZ source.
    assert "A_shared" in layouts, f"A_shared should have an inferred layout. Got: {sorted(layouts)}"


# ---------------------------------------------------------------------------
# Test: DRAM NZ layout → Copy to WSRAM should also fail IsZZLike validation
# ---------------------------------------------------------------------------


def dram_nz_to_wsram_kernel():
    """DRAM buffer with NZ layout (via MeshTensor) copied to WSRAM → IsZZLike check should fail."""

    M, K, N = 64, 32, 64
    block_M, block_K, block_N = 64, 32, 64
    dtype = "float16"
    accum_dtype = "float32"

    policy = T.placement.full_shard(0, 1)

    # NZ layout on DRAM B — incompatible with WSRAM DMA (requires ZZ-like)
    nz_dram = make_nz_layout((K, N), axes=[0, 1], block_shape=[32, 32])

    A_tensor = T.MeshTensor((M, K), policy, dtype=dtype)
    B_tensor = T.MeshTensor((K, N), policy, dtype=dtype, layout=nz_dram)
    C_tensor = T.MeshTensor((M, N), policy, dtype=accum_dtype)

    @T.prim_func
    def kernel(A: A_tensor, B: B_tensor, C: C_tensor):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            T.clear(C_shared)
            T.copy(A[0, 0], A_shared)
            T.copy(B[0, 0], B_shared)
            T.gemm(A_shared, B_shared, C_shared, transpose_B=False)
            T.copy(C_shared, C[0, 0])

    return tvm.IRModule({"main": kernel})


def test_dram_nz_to_wsram_fails():
    """DRAM with NZ layout → Copy to WSRAM should fail (IsZZLike rejects NZ)."""
    target = determine_target("Sunmmio", return_object=True)
    mod = dram_nz_to_wsram_kernel()
    with pytest.raises(Exception, match="ZZ-like DRAM layout"):
        run_sunmmio_layout_inference(mod, target)


# ---------------------------------------------------------------------------
# Test: Correct T.annotate_layout matching Gemm's requirement passes silently
# ---------------------------------------------------------------------------


def gemm_correct_annotate_kernel():
    """Annotate all three Gemm buffers with the correct hardware-mandated layouts.

    A (ASRAM): ZZ(32,32) for fp16
    B (WSRAM): NZ(32,32) for transB=False
    C (RSRAM): ZZ(32,32) for fp32
    """
    block_M, block_K = 64, 32
    block_N = 64
    dtype = T.float16
    accum_dtype = T.float32

    correct_a = make_zz_layout((block_M, block_K), axes=[0, 1], block_shape=[32, 32])
    correct_b = make_nz_layout((block_K, block_N), axes=[0, 1], block_shape=[32, 32])
    correct_c = make_zz_layout((block_M, block_N), axes=[0, 1], block_shape=[32, 32])

    @T.prim_func
    def main(
        A: T.Tensor((block_M, block_K), dtype),
        B: T.Tensor((block_K, block_N), dtype),
        C: T.Tensor((block_M, block_N), accum_dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            T.annotate_layout(
                {
                    A_shared: correct_a,
                    B_shared: correct_b,
                    C_shared: correct_c,
                }
            )
            T.clear(C_shared)
            T.copy(A[0, 0], A_shared)
            T.copy(B[0, 0], B_shared)
            T.gemm(A_shared, B_shared, C_shared, transpose_B=False)
            T.copy(C_shared, C[0, 0])

    return tvm.IRModule({"main": main})


def test_correct_annotate_accepted():
    """T.annotate_layout matching Gemm's requirement should pass without error."""
    target = determine_target("Sunmmio", return_object=True)
    # Should not raise — correct annotations match Gemm's hardware requirement.
    layouts = run_sunmmio_layout_inference(gemm_correct_annotate_kernel(), target)

    # The annotated layouts are preserved.
    assert_layout(layouts, "A_shared", "ZZ", block=(32, 32))
    assert_layout(layouts, "B_shared", "NZ", block=(32, 32))
    assert_layout(layouts, "C_shared", "ZZ", block=(32, 32))


# ---------------------------------------------------------------------------
# Note: Same-level conflict (two ops proposing different layouts at the same
# InferLevel for the same buffer) is guarded by LOG(FATAL) in TryAssign, but
# cannot be triggered by end-to-end tests with current Sunmmio ops — only
# Gemm proposes at kStrict, and no op proposes at kCommon. The guard exists
# for future ops that may propose conflicting layouts.
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Test: Copy→Reduce→Copy — Reduce derives dst layout from src's kFree default
# ---------------------------------------------------------------------------


def copy_reduce_copy_kernel():
    """Copy→Reduce→Copy: the motivating case for phase reordering.

    With defaults assigned before BFS (Phase 3), A_shared gets kFree
    ZZ(32,32).  In Phase 5 BFS, Reduce sees A_shared has a layout and
    derives B_shared's layout.  Since dim=1 is blocked in ZZ(32,32),
    B_shared should get row-major (not a generic ZZ default).
    """
    M, N = 128, 128
    block_M, block_N = 64, 64
    dtype = T.float16

    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        B: T.Tensor((M,), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")
            B_shared = T.alloc_shared((block_M,), dtype, scope="shared.rsram")

            for bx in T.serial(T.ceildiv(M, block_M)):
                T.copy(A[bx * block_M, 0], A_shared)
                T.reduce_sum(A_shared, B_shared, dim=1)
                T.copy(B_shared, B[bx * block_M])

    return tvm.IRModule({"main": main})


def test_copy_reduce_copy_layout_derivation():
    """Copy→Reduce→Copy: Reduce derives B_shared from A_shared's kFree default.

    This test verifies the phase reordering fix.  Before the fix, defaults
    were assigned after BFS, so Reduce never saw A_shared's layout and
    both buffers got generic ZZ defaults.  Now:
      Phase 3: A_shared ← ZZ(32,32), B_shared ← row-major (1D default)
      Phase 5 BFS: Reduce derives B_shared from A_shared at kCommon —
                   dim=1 is blocked → row-major (overrides kFree)
    """
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(copy_reduce_copy_kernel(), target)

    # Reduce lowering materializes canonical src_buffer/dst_buffer entries.
    # src_buffer keeps the Phase 3 default ZZ(32,32), and dst_buffer is derived
    # as row-major from reducing a blocked ZZ dim.
    assert_layout(layouts, "src_buffer", "ZZ", block=(32, 32))
    assert_layout(layouts, "dst_buffer", "RowMajor")


# ---------------------------------------------------------------------------
# Test: Broadcast with incompatible immutable annotations
# ---------------------------------------------------------------------------


def broadcast_mismatched_layouts_kernel():
    """Annotate src with ZZ and dst with NZ — both immutable, broadcast derives conflict."""
    block_M, block_N = 64, 64
    dtype = T.float16

    zz_layout = make_zz_layout((block_M, block_N), axes=[0, 1], block_shape=[32, 32])
    nz_layout = make_nz_layout((block_M, block_N), axes=[0, 1], block_shape=[32, 32])

    @T.prim_func
    def main(
        A: T.Tensor((block_M, block_N), dtype),
        B: T.Tensor((block_M, block_N), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")
            B_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")

            T.annotate_layout({A_shared: zz_layout, B_shared: nz_layout})
            T.copy(A[0, 0], A_shared)
            T.comm.broadcast(A_shared, B_shared, (1, 2), direction="all")
            T.copy(B_shared, B[0, 0])

    return tvm.IRModule({"main": main})


def test_broadcast_mismatched_immutable_preserves_annotations():
    """Broadcast: both sides annotated with incompatible immutable layouts.

    When both src and dst have immutable annotations, the BFS proposals
    (derived from the other side) are silently rejected by TryAssign at
    kCommon level.  Both buffers keep their original annotations.  The
    incompatibility is a user error that downstream passes will catch.
    """
    target = determine_target("Sunmmio", return_object=True)
    # Both immutable annotations are preserved (no error at layout inference);
    # the BFS proposals derived from the other side are silently rejected.
    layouts = run_sunmmio_layout_inference(broadcast_mismatched_layouts_kernel(), target)

    assert_layout(layouts, "A_shared", "ZZ", block=(32, 32))
    assert_layout(layouts, "B_shared", "NZ", block=(32, 32))


# ---------------------------------------------------------------------------
# Test: GEMM operand layouts across gemm_v1 / gemm_v2 and block-size variants
# (formerly test_tilelang_transform_sunmmio_gemm_layout.py)
# ---------------------------------------------------------------------------


def matmul(M, N, K, block_M, block_N, block_K, version, dtype=T.float16, accum_dtype=T.float32):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), accum_dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            for bx in T.serial(T.ceildiv(N, block_N)):
                for by in T.serial(T.ceildiv(M, block_M)):
                    T.clear(C_shared)
                    for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                        T.copy(A[by * block_M, k * block_K], A_shared)
                        T.copy(B[k * block_K, bx * block_N], B_shared)
                        if version == 1:
                            T.gemm_v1(A_shared, B_shared, C_shared)
                        elif version == 2:
                            T.gemm_v2(A_shared, B_shared, C_shared)
                        else:
                            raise ValueError(f"unsupported gemm version: {version}")

                    T.copy(C_shared, C[by * block_M, bx * block_N])

    return tvm.IRModule({"main": main})


GEMM_TEST_CASES = [
    # (M, N, K, block_M, block_N, block_K, version)
    # gemm v1
    (128, 128, 128, 32, 32, 32, 1),
    (128, 128, 128, 64, 64, 64, 1),
    (128, 128, 128, 64, 32, 64, 1),
    (128, 128, 128, 32, 64, 64, 1),
    (128, 128, 128, 64, 64, 32, 1),
    (128, 128, 128, 64, 32, 32, 1),
    (128, 128, 128, 32, 64, 32, 1),
    (128, 128, 128, 32, 32, 64, 1),
    # gemm v2
    (128, 128, 128, 32, 32, 32, 2),
    (128, 128, 128, 64, 64, 64, 2),
    (128, 128, 128, 64, 32, 64, 2),
    (128, 128, 128, 32, 64, 64, 2),
    (128, 128, 128, 64, 64, 32, 2),
    (128, 128, 128, 64, 32, 32, 2),
    (128, 128, 128, 32, 64, 32, 2),
    (128, 128, 128, 32, 32, 64, 2),
]


@pytest.mark.parametrize(
    "M, N, K, block_M, block_N, block_K, version",
    GEMM_TEST_CASES,
)
def test_tilelang_gemm_sunmmio_layout(M, N, K, block_M, block_N, block_K, version):
    # Enable v2
    env.TILELANG_USE_GEMM_V1 = 0
    assert not env.use_gemm_v1()
    target = determine_target("Sunmmio", return_object=True)
    with tvm.target.Target(target):
        mod = matmul(M, N, K, block_M, block_N, block_K, version)
    layouts = run_sunmmio_layout_inference(mod, target)

    # A (ASRAM): ZZ, B (WSRAM): NZ (transB=False), C (RSRAM): ZZ — block (32,32) for fp16
    assert_layout(layouts, "A_shared", "ZZ", block=(32, 32))
    assert_layout(layouts, "B_shared", "NZ", block=(32, 32))
    assert_layout(layouts, "C_shared", "ZZ", block=(32, 32))


def matmul_persistent(M, N, K, block_M, block_N, block_K, num_stages, dtype=T.bfloat16, accum_dtype=T.float32):
    A_layout = make_zz_layout((M, K), [0, 1], (32, 32))
    B_layout = make_zz_layout((K, N), [0, 1], (32, 32))
    C_layout = make_zz_layout((M, N), [0, 1], (32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor((M, K), T.placement.full_shard(0, 1), dtype, layout=A_layout),
        B: T.MeshTensor((K, N), T.placement.full_shard(0, 1), dtype, layout=B_layout),
        C: T.MeshTensor((M, N), T.placement.full_shard(0, 1), accum_dtype, layout=C_layout),
    ):
        with T.Kernel() as (_cid):
            sharded_M, sharded_K = A.local_shape
            _, sharded_N = B.local_shape

            A_shared = T.alloc_shared((block_M, block_K), dtype)
            A_shared_dist = T.alloc_shared((block_M, block_K * T.ncols()), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            B_shared_dist = T.alloc_shared((block_K * T.nrows(), block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            # Each core iterates its own sharded tile grid with plain nested
            # loops. The MeshTensor sharding already distributes A/B/C across
            # the core mesh, so no persistent core-distribution loop is used.
            for bx in T.serial(T.ceildiv(sharded_M, block_M)):
                for by in T.serial(T.ceildiv(sharded_N, block_N)):
                    T.clear(C_shared)
                    for k in T.Pipelined(T.ceildiv(sharded_K, block_K), num_stages=num_stages):
                        # Stage each A/B tile into a shared buffer, then
                        # all-gather it across the core row / column.
                        # all_gather needs a Buffer source (not an indexed
                        # element) and an explicit concat axis.
                        T.copy(A[bx * block_M, k * block_K], A_shared)
                        T.comm.all_gather(A_shared, A_shared_dist, direction="horizontal", axis=-1)
                        T.copy(B[k * block_K, by * block_N], B_shared)
                        T.comm.all_gather(B_shared, B_shared_dist, direction="vertical", axis=0)
                        T.gemm(A_shared_dist, B_shared_dist, C_shared)

                    T.copy(C_shared, C[bx * block_M, by * block_N])

    return tvm.IRModule({"main": main})


def test_tilelang_sunmmio_persistent_gemm():
    target = determine_target("Sunmmio", return_object=True)
    block_M = block_N = block_K = 256
    with tvm.target.Target(target):
        mod = matmul_persistent(1024, 1024, 1024, block_M, block_N, block_K, num_stages=2)
    layouts = run_sunmmio_layout_inference(mod, target)

    # gemm(A_shared_dist, B_shared_dist, C_shared) operand layouts:
    assert_layout(layouts, "A_shared_dist", "ZZ", block=(32, 32))  # ASRAM, left operand
    assert_layout(layouts, "B_shared_dist", "NZ", block=(32, 32))  # WSRAM, right operand (transB=False)
    assert_layout(layouts, "C_shared", "ZZ", block=(32, 32))  # RSRAM, accumulator

    # The all_gather staging src into the NZ WSRAM operand stays ZZ — a NZ
    # WSRAM dst legally accepts a ZZ src, so comm must not force it to NZ.
    assert_layout(layouts, "B_shared", "ZZ", block=(32, 32))


# ---------------------------------------------------------------------------
# Test: RSRAM rank-<2 default, and the illegal rank-<2 ASRAM/WSRAM guard added
# alongside the alignment-padded row-major (MakeAlignedRowMajor) work.
# ---------------------------------------------------------------------------


def _rank1_copy_kernel(scope):
    """A rank-1 SRAM buffer touched only by copies, so it falls to the kFree
    scope default (no op-derived layout)."""

    @T.prim_func
    def main(A: T.Tensor((40,), "float16"), B: T.Tensor((40,), "float16")):
        with T.Kernel():
            X = T.alloc_shared((40,), "float16", scope=scope)
            T.copy(A, X)
            T.copy(X, B)

    return tvm.IRModule({"main": main})


def _rank1_load_kernel(scope):
    """A rank-1 SRAM buffer populated from DRAM without an unsupported
    operand-SRAM-to-DRAM copy."""

    @T.prim_func
    def main(A: T.Tensor((40,), "float16")):
        with T.Kernel():
            X = T.alloc_shared((40,), "float16", scope=scope)
            T.copy(A, X)

    return tvm.IRModule({"main": main})


def test_rsram_rank1_copy_buffer_is_row_major():
    """A rank-1 RSRAM buffer touched only by copies is layout-matched to the
    unpadded DRAM by propagation, overriding the aligned kFree default -- correct,
    since a pure DMA passthrough is never tile-accessed."""
    target = determine_target("Sunmmio", return_object=True)
    layouts = run_sunmmio_layout_inference(_rank1_copy_kernel("shared.rsram"), target)
    assert_layout(layouts, "X", "RowMajor")


def test_rank1_asram_buffer_is_rejected():
    """ASRAM/WSRAM only accept rank-2 tensors; a rank-1 one must fail loudly."""
    target = determine_target("Sunmmio", return_object=True)
    with pytest.raises(Exception, match="rank-2"):
        run_sunmmio_layout_inference(_rank1_load_kernel("shared.asram"), target)
