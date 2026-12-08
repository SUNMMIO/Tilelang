"""Post-inference GEMM snapshots retain layouts and the original source value."""

import numpy as np
import pytest

import tilelang as tl
import tilelang.language as T
from tilelang import tvm
from tilelang.layout import make_zz_layout, make_row_major, make_nz_layout, make_mxzz_layout, make_mxznz_layout
from tilelang.layout.cute_layout import is_same_layout
from testing.python.sunmmio.transform.test_legalize_gemm import (
    apply_pipeline_up_to_legalize_gemm,
    _collect_legalize_stage_shadows,
    _copy_buf,
)
from testing.python.sunmmio.common.compile_pipeline import compile_test
from testing.python.sunmmio.common.codegen_validation import (
    codegen_sunmmio_suvm_mlir,
    validate_sunmmio_codegen_with_npuir_opt,
    validate_suvm_mlir_with_npuir_opt,
)


def snapshot_kernel(shape=(32, 32), start=(0, 0), width=32, output_dtype="float32"):
    output_shape, weight_shape = (32, 32), (width, 32)
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        Q: T.MeshTensor(shape, placement, T.bfloat16, layout=make_zz_layout(shape)),
        W: T.MeshTensor(weight_shape, placement, T.bfloat16, layout=make_zz_layout(weight_shape)),
        O: T.MeshTensor(output_shape, placement, output_dtype, layout=make_zz_layout(output_shape)),
    ):
        with T.Kernel():
            source = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            activation = T.alloc_shared((32, width), T.bfloat16)
            weight = T.alloc_shared(weight_shape, T.bfloat16)
            accum = T.alloc_shared(output_shape, output_dtype, scope="shared.rsram")
            T.copy(Q, source)
            T.copy(W, weight)
            T.copy(source[start[0] : start[0] + 32, start[1] : start[1] + width], activation)
            T.clear(source)
            # Repeated consumers must restore stripe 0 on each iteration and
            # stripe 1 within each GEMM, using the snapshot captured before clear.
            for iteration in T.serial(2):
                T.gemm(activation, weight, accum, clear_accum=(iteration == 0))
            T.copy(accum, O)

    return main


def snapshot_layout(mod):
    shadows = _collect_legalize_stage_shadows(mod)
    assert len(shadows) == 1
    shadow, _ = shadows[0]
    layouts = []

    def visit(node):
        if isinstance(node, tvm.tir.Block) and any(b.same_as(shadow) for b in node.alloc_buffers):
            assert shadow in node.annotations["layout_map"]
            layouts.append(node.annotations["layout_map"][shadow])

    tvm.tir.stmt_functor.post_order_visit(mod["main"].body, visit)
    assert len(layouts) == 1
    return shadow, layouts[0]


CASES = [((32, 32), (0, 0), 32), ((64, 64), (32, 32), 32), ((64, 128), (32, 64), 64)]


@pytest.mark.parametrize("shape,start,width", CASES)
@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
def test_snapshot_region_lowering(shape, start, width, output_dtype, tmp_path):
    program = snapshot_kernel(shape, start, width, output_dtype)
    mod = apply_pipeline_up_to_legalize_gemm(tvm.IRModule({"main": program}))
    shadow, layout = snapshot_layout(mod)
    assert [int(v) for v in shadow.shape] == [32, width]
    assert is_same_layout(layout, make_zz_layout((32, width)))
    copy_offsets, gemm_offsets = [], []

    def inspect(node):
        if not isinstance(node, tvm.tir.Call):
            return
        if node.op.name == "tl.tileop.copy" and _copy_buf(node, 1).name == "activation":
            assert _copy_buf(node, 0).same_as(shadow)
            copy_offsets.append(int(node.annotations.get("src_offset_byte", 0)))
        if node.op.name == "tl.tileop.gemm_py":
            gemm_offsets.append(int(node.args[19]) if len(node.args) > 19 else 0)

    tvm.tir.stmt_functor.post_order_visit(mod["main"].body, inspect)
    assert copy_offsets == [0, 1024]
    assert gemm_offsets == [0, 1024 if output_dtype == "bfloat16" else 2048]
    # Full lowering checks copy/TC descriptors, including both byte-offset
    # variants; the pass-level layout assertion alone is not sufficient.
    validate_sunmmio_codegen_with_npuir_opt(program, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("kind", ["nd", "nz", "zz", "missing", "function", "scope"])
def test_snapshot_uses_declared_source_layout(kind, tmp_path):
    # Pass-level contract test. Deliberately vary the source layout *after*
    # inference; this does not claim every format is a legal ASRAM DMA route.
    expected = {
        "nd": make_row_major((32, 32)),
        "nz": make_nz_layout((32, 32), [0, 1], [32, 32]),
        "zz": make_zz_layout((32, 32)),
        "function": make_zz_layout((32, 64)),
        "scope": make_zz_layout((32, 32)),
    }
    seen = []

    def replace(node):
        if not isinstance(node, tvm.tir.Block) or "layout_map" not in node.annotations:
            return node
        layouts = dict(node.annotations["layout_map"].items())
        for buffer in list(layouts):
            if buffer.name == "source":
                seen.append(buffer)
                if kind in ("missing", "function"):
                    del layouts[buffer]
                else:
                    layouts[buffer] = getattr(expected[kind], "_layout", expected[kind])
        annotations = dict(node.annotations.items())
        annotations["layout_map"] = layouts
        return tvm.tir.Block(
            node.iter_vars,
            node.reads,
            node.writes,
            node.name_hint,
            node.body,
            node.init,
            node.alloc_buffers,
            node.match_buffers,
            annotations,
        )

    def set_source_layout(mod):
        func = mod["main"]
        mod["main"] = func.with_body(tvm.tir.stmt_functor.ir_transform(func.body, None, replace, ["tir.Block"]))
        assert seen
        if kind in ("function", "scope"):
            fallback = expected["nd"] if kind == "scope" else make_zz_layout(tuple(seen[0].shape))
            mod["main"] = mod["main"].with_attr("layout_map", {seen[0]: getattr(fallback, "_layout", fallback)})

    def check_snapshot(result):
        _, layout = snapshot_layout(result)
        assert is_same_layout(layout, expected[kind])
        tvm.ir.assert_structural_equal(result, tl.transform.LegalizeSunmmioGemm()(result))

    if kind == "function":
        # Move only the original source to function scope after inference.
        # The subsequent clear and replay must agree on ZZ through LLVM.
        program = snapshot_kernel((64, 128), (32, 64), 64)
        _, device = compile_test(
            program,
            target="sunmmio",
            test_config={
                "SunmmioLayoutInference": {"formal_verify": set_source_layout},
                "LegalizeSunmmioGemm": {"formal_verify": check_snapshot},
            },
        )
        ir = codegen_sunmmio_suvm_mlir(device)
        validate_suvm_mlir_with_npuir_opt(ir, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
        return

    mod = apply_pipeline_up_to_legalize_gemm(tvm.IRModule({"main": snapshot_kernel()}), legalize=False)
    set_source_layout(mod)
    if kind == "missing":
        with pytest.raises(tvm.error.InternalError, match="missing source layout"):
            tl.transform.LegalizeSunmmioGemm()(mod)
    else:
        check_snapshot(tl.transform.LegalizeSunmmioGemm()(mod))


@pytest.mark.parametrize("a_dtype", ["bfloat16", "custom[mxfp8]8"])
def test_mx_operand_scope(a_dtype, tmp_path):
    placement = T.placement.replicated()
    a_shape, w_shape, c_shape = (32, 128), (128, 32), (32, 32)
    a_layout = make_zz_layout(a_shape) if a_dtype == "bfloat16" else make_mxzz_layout(a_shape, dtype=a_dtype)
    w_layout = make_mxznz_layout(w_shape, dtype="custom[mxfp8]8")

    @T.prim_func
    def main(
        A: T.MeshTensor(a_shape, placement, a_dtype, layout=a_layout),
        W: T.MeshTensor(w_shape, placement, "custom[mxfp8]8", layout=w_layout),
        O: T.MeshTensor(c_shape, placement, T.float32, layout=make_zz_layout(c_shape)),
    ):
        with T.Kernel():
            source = T.alloc_shared(a_shape, a_dtype, scope="shared.rsram")
            a = T.alloc_shared(a_shape, a_dtype)
            w = T.alloc_shared(w_shape, "custom[mxfp8]8")
            c = T.alloc_shared(c_shape, T.float32, scope="shared.rsram")
            T.copy(A, source)
            T.copy(source, a)
            T.copy(W, w)
            T.copy(A, source)
            T.gemm(a, w, c, clear_accum=True)
            T.copy(c, O)

    before = apply_pipeline_up_to_legalize_gemm(tvm.IRModule({"main": main}), legalize=False)
    after = tl.transform.LegalizeSunmmioGemm()(before)
    if a_dtype == "bfloat16":
        shadow, layout = snapshot_layout(after)
        assert shadow.dtype == "bfloat16"
        assert is_same_layout(layout, make_zz_layout(a_shape))
    else:
        assert not _collect_legalize_stage_shadows(after)
        tvm.ir.assert_structural_equal(before, after)
    validate_sunmmio_codegen_with_npuir_opt(main, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("shape,start,width", CASES)
@pytest.mark.parametrize("output_dtype", ["bfloat16", "float32"])
@pytest.mark.sunmmio_closed_runtime
def test_snapshot_saved_value_device(shape, start, width, output_dtype, tmp_path):
    sunsim = pytest.importorskip("sunsim")
    ml_dtypes = pytest.importorskip("ml_dtypes")
    rng = np.random.default_rng(483)
    q = rng.integers(-2, 3, shape).astype(ml_dtypes.bfloat16)
    w = rng.integers(-2, 3, (width, 32)).astype(ml_dtypes.bfloat16)
    q_view = q[start[0] : start[0] + 32, start[1] : start[1] + width].astype(np.float32)
    expected = 2 * (q_view @ w.astype(np.float32))
    dtype = ml_dtypes.bfloat16 if output_dtype == "bfloat16" else np.float32
    expected = expected.astype(dtype)
    program = snapshot_kernel(shape, start, width, output_dtype)
    kernel = tl.compile(program, target="sunmmio", execution_backend="sunmmio_sunsim")
    placement = [sunsim.R(), sunsim.R()]
    args = dict(placement=placement, layout=sunsim.layout.blockwise())
    result = kernel(
        sunsim.Input(q, **args), sunsim.Input(w, **args), sunsim.Output((32, 32), dtype, **args), working_dir=tmp_path, timeout=240
    )
    assert result.exit_code == 0
    # One 32x32 ZZ tile is row-major within the tile. Compare both row halves,
    # all 16 replicated outputs, and the sum over two GEMM iterations.
    output_index = kernel.adapter.abi.device_param_names.index("O")
    for core in range(16):
        raw = (tmp_path / "outputs" / f"arg{output_index}" / f"core{core}.dat").read_bytes()
        assert raw == expected.tobytes(), f"core {core}"
