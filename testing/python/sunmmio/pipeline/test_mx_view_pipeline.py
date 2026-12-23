"""MX field and parent dependencies through both SunMMIO pipeline planners."""

import json

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.engine.lower import lower
from tilelang.layout import make_mxzz_layout, make_zz_layout
from testing.python.sunmmio.common.codegen_validation import validate_suvm_mlir_with_npuir_opt
from testing.python.sunmmio.common.compile_pipeline import target


BLOCK = (64, 128)
BATCH = (5 * BLOCK[0], BLOCK[1])


@target("sunmmio")
def producer_kernel(stages, *, declare_inside=False, partial=False, invariant_scale=False, incomplete=False):
    placement = T.placement.replicated()
    dense_layout = make_zz_layout(BATCH)
    packed_layout = make_mxzz_layout(BATCH, dtype=T.mxfp8)

    @T.macro
    def produce(A, src, data, scale, k):
        T.copy(A[k * BLOCK[0] : (k + 1) * BLOCK[0], :], src)
        if partial or incomplete:
            for i, j in T.Tiles((32, BLOCK[1])):
                data[i, j] = T.Cast(T.float8_e4m3fn, src[i, j])
            if partial:
                for i, j in T.Tiles((32, BLOCK[1])):
                    data[i + 32, j] = T.Cast(T.float8_e4m3fn, src[i + 32, j])
        else:
            for i, j in T.Tiles(BLOCK):
                data[i, j] = T.Cast(T.float8_e4m3fn, src[i, j])
        if not invariant_scale:
            for i, j in T.Tiles(scale.shape):
                scale[i, j] = T.Cast(T.float8_e8m0fnu, T.bfloat16(2))

    @T.prim_func
    def main(
        A: T.MeshTensor(BATCH, placement, T.bfloat16, layout=dense_layout),
        Output: T.MeshTensor(BATCH, placement, T.mxfp8, layout=packed_layout),
        start: T.int32,
        n: T.int32,
    ):
        with T.Kernel():
            src = T.alloc_shared(BLOCK, T.bfloat16, scope="shared.rsram")
            mx = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.rsram")
            if declare_inside:
                for k in T.Pipelined(start, start + n, num_stages=stages):
                    data, scale = T.mx_view(mx)
                    produce(A, src, data, scale, k)
                    T.copy(mx, Output[k * BLOCK[0] : (k + 1) * BLOCK[0], :])
            else:
                data, scale = T.mx_view(mx)
                if invariant_scale:
                    for i, j in T.Tiles(scale.shape):
                        scale[i, j] = T.Cast(T.float8_e8m0fnu, T.bfloat16(8))
                for k in T.Pipelined(start, start + n, num_stages=stages):
                    produce(A, src, data, scale, k)
                    T.copy(mx, Output[k * BLOCK[0] : (k + 1) * BLOCK[0], :])

    return main


@target("sunmmio")
def consumer_kernel(stages):
    placement = T.placement.replicated()
    packed_layout = make_mxzz_layout(BATCH, dtype=T.mxfp8)
    dense_layout = make_zz_layout(BATCH)

    @T.prim_func
    def main(
        Packed: T.MeshTensor(BATCH, placement, T.mxfp8, layout=packed_layout),
        Output: T.MeshTensor(BATCH, placement, T.bfloat16, layout=dense_layout),
    ):
        with T.Kernel():
            incoming = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.rsram")
            computed = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.rsram")
            out = T.alloc_shared(BLOCK, T.bfloat16, scope="shared.rsram")
            in_data, in_scale = T.mx_view(incoming)
            out_data, out_scale = T.mx_view(computed)
            for k in T.Pipelined(4, num_stages=stages):
                T.copy(Packed[k * BLOCK[0] : (k + 1) * BLOCK[0], :], incoming)
                T.copy(in_data, out_data)
                for i, j in T.Tiles(out_scale.shape):
                    out_scale[i, j] = in_scale[i, j]
                for i, j in T.Tiles(BLOCK):
                    out[i, j] = T.Cast(T.bfloat16, out_data[i, j])
                T.copy(out, Output[k * BLOCK[0] : (k + 1) * BLOCK[0], :])

    return main


@target("sunmmio")
def segmented_parent_dma_kernel(bottom_write):
    placement = T.placement.replicated()
    packed_layout = make_mxzz_layout(BATCH, dtype=T.mxfp8)
    half = BLOCK[0] // 2

    @T.macro
    def copy_bottom(Packed, mx, k):
        T.copy(Packed[k * BLOCK[0] + half : (k + 1) * BLOCK[0], :], mx[half:, :])

    @T.prim_func
    def main(
        Packed: T.MeshTensor(BATCH, placement, T.mxfp8, layout=packed_layout),
        Output: T.MeshTensor(BATCH, placement, T.mxfp8, layout=packed_layout),
    ):
        with T.Kernel():
            mx = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.rsram")
            copied = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.rsram")
            data, scale = T.mx_view(mx)
            copied_data, copied_scale = T.mx_view(copied)
            for k in T.Pipelined(BATCH[0] // BLOCK[0], num_stages=2):
                T.copy(Packed[k * BLOCK[0] : k * BLOCK[0] + half, :], mx[:half, :])
                if bottom_write == "before_read":
                    copy_bottom(Packed, mx, k)
                T.copy(data, copied_data)
                if bottom_write == "after_read":
                    copy_bottom(Packed, mx, k)
                for i, j in T.Tiles(copied_scale.shape):
                    copied_scale[i, j] = scale[i, j]
                T.copy(copied, Output[k * BLOCK[0] : (k + 1) * BLOCK[0], :])

    return main


@target("sunmmio")
def mixed_overwrite_kernel(stages):
    placement = T.placement.replicated()
    packed_layout = make_mxzz_layout(BATCH, dtype=T.mxfp8)
    half = BLOCK[0] // 2

    @T.prim_func
    def main(
        Packed: T.MeshTensor(BATCH, placement, T.mxfp8, layout=packed_layout),
        Output: T.MeshTensor(BATCH, placement, T.mxfp8, layout=packed_layout),
    ):
        with T.Kernel():
            mx = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.rsram")
            src = T.alloc_shared(BLOCK, T.bfloat16, scope="shared.rsram")
            data, scale = T.mx_view(mx)
            for i, j in T.Tiles(BLOCK):
                src[i, j] = T.bfloat16(-3)
            for k in T.Pipelined(4, num_stages=stages):
                for i, j in T.Tiles(BLOCK):
                    data[i, j] = T.Cast(T.float8_e4m3fn, src[i, j])
                for i, j in T.Tiles(scale.shape):
                    scale[i, j] = T.Cast(T.float8_e8m0fnu, T.bfloat16(8))
                T.copy(Packed[k * BLOCK[0] : k * BLOCK[0] + half, :], mx[:half, :])
                T.copy(mx, Output[k * BLOCK[0] : (k + 1) * BLOCK[0], :])

    return main


@target("sunmmio")
def partial_parent_read_kernel(read_lower_scale=False):
    placement = T.placement.replicated()
    half = BLOCK[0] // 2
    output_shape = (BATCH[0] // 2, BATCH[1])
    input_layout = make_mxzz_layout(BATCH, dtype=T.mxfp8)
    output_layout = make_mxzz_layout(output_shape, dtype=T.mxfp8)

    @T.prim_func
    def main(
        Packed: T.MeshTensor(BATCH, placement, T.mxfp8, layout=input_layout),
        Output: T.MeshTensor(output_shape, placement, T.mxfp8, layout=output_layout),
    ):
        with T.Kernel():
            mx = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.rsram")
            copied = T.alloc_shared((half, BLOCK[1]), T.mxfp8, scope="shared.rsram")
            data, scale = T.mx_view(mx)
            copied_data, copied_scale = T.mx_view(copied)
            for k in T.Pipelined(BATCH[0] // BLOCK[0], num_stages=2):
                T.copy(Packed[k * BLOCK[0] : k * BLOCK[0] + half, :], mx[:half, :])
                for i, j in T.Tiles((half, BLOCK[1])):
                    copied_data[i, j] = data[i, j]
                for i, j in T.Tiles(copied_scale.shape):
                    if read_lower_scale:
                        copied_scale[i, j] = scale[i + BLOCK[1] // 32, j]
                    else:
                        copied_scale[i, j] = scale[i, j]
                T.copy(copied, Output[k * half : (k + 1) * half, :])

    return main


@target("sunmmio")
def partial_parent_copy_kernel(read_lower=False, *, stages=2):
    placement = T.placement.replicated()
    half = BLOCK[0] // 2
    output_shape = (BATCH[0] // 2, BATCH[1])
    input_layout = make_mxzz_layout(BATCH, dtype=T.mxfp8)
    output_layout = make_mxzz_layout(output_shape, dtype=T.mxfp8)
    read_row = half if read_lower else 0

    @T.prim_func
    def main(
        Packed: T.MeshTensor(BATCH, placement, T.mxfp8, layout=input_layout),
        Output: T.MeshTensor(output_shape, placement, T.mxfp8, layout=output_layout),
    ):
        with T.Kernel():
            mx = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.rsram")
            _data, scale = T.mx_view(mx)
            for k in T.Pipelined(BATCH[0] // BLOCK[0], num_stages=stages):
                T.copy(Packed[k * BLOCK[0] : k * BLOCK[0] + half, :], mx[:half, :])
                for i, j in T.Tiles((BLOCK[1] // 32, 32)):
                    scale[i, j] = T.Cast(T.float8_e8m0fnu, T.bfloat16(8))
                T.copy(mx[read_row : read_row + half, :], Output[k * half : (k + 1) * half, :])

    return main


@target("sunmmio")
def initialized_partial_payload_kernel(observe_row=None, *, stages=2, initial_extent=None, tail_guard=None):
    placement = T.placement.replicated()
    half = BLOCK[0] // 2
    output_shape = (BATCH[0] // 2, BATCH[1])
    parent_shape = (BLOCK[0] + half, BLOCK[1])
    input_layout = make_zz_layout(BATCH)
    output_layout = make_zz_layout(output_shape)
    last_layout = make_zz_layout((half, BLOCK[1]))

    @T.prim_func
    def main(
        A: T.MeshTensor(BATCH, placement, T.bfloat16, layout=input_layout),
        Output: T.MeshTensor(output_shape, placement, T.bfloat16, layout=output_layout),
        Last: T.MeshTensor((half, BLOCK[1]), placement, T.bfloat16, layout=last_layout),
    ):
        with T.Kernel():
            if initial_extent is not None:
                limit = T.alloc_shared((256,), T.int32, scope="shared.rsram")
                limit[0] = initial_extent
            src = T.alloc_shared(BLOCK, T.bfloat16, scope="shared.rsram")
            mx = T.alloc_shared(parent_shape, T.mxfp8, scope="shared.rsram")
            out = T.alloc_shared((half, BLOCK[1]), T.bfloat16, scope="shared.rsram")
            data, _scale = T.mx_view(mx)
            for i, j in T.Tiles(parent_shape):
                data[i, j] = T.Cast(T.float8_e4m3fn, T.bfloat16(-3))
            for k in T.Pipelined(limit[0] if initial_extent is not None else 4, num_stages=stages):
                if initial_extent is not None:
                    limit[0] = 0
                T.copy(A[k * BLOCK[0] : (k + 1) * BLOCK[0], :], src)
                for i, j in T.Tiles(BLOCK):
                    data[i, j] = T.Cast(T.float8_e4m3fn, src[i, j])
                if tail_guard == "inside":
                    for i, j in T.Tiles((half, BLOCK[1])):
                        if k < 3:
                            data[i + BLOCK[0], j] = T.Cast(T.float8_e4m3fn, src[i, j])
                elif tail_guard == "outside" and k < 3:
                    for i, j in T.Tiles((half, BLOCK[1])):
                        data[i + BLOCK[0], j] = T.Cast(T.float8_e4m3fn, src[i, j])
                for i, j in T.Tiles((half, BLOCK[1])):
                    out[i, j] = T.Cast(T.bfloat16, data[i, j])
                T.copy(out, Output[k * half : (k + 1) * half, :])
            if observe_row is not None:
                for i, j in T.Tiles((half, BLOCK[1])):
                    out[i, j] = T.Cast(T.bfloat16, data[i + observe_row, j])
                T.copy(out, Last)

    return main


@target("sunmmio")
def parent_only_kernel(segmented):
    placement = T.placement.replicated()
    packed_layout = make_mxzz_layout(BATCH, dtype=T.mxfp8)
    seen_layout = make_zz_layout(BLOCK)
    half = BLOCK[0] // 2

    @T.prim_func
    def main(
        A: T.MeshTensor(BATCH, placement, T.mxfp8, layout=packed_layout),
        Output: T.MeshTensor(BATCH, placement, T.mxfp8, layout=packed_layout),
        Seen: T.MeshTensor(BLOCK, placement, T.bfloat16, layout=seen_layout),
    ):
        with T.Kernel():
            mx = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.rsram")
            out = T.alloc_shared(BLOCK, T.bfloat16, scope="shared.rsram")
            for k in T.Pipelined(4, num_stages=2):
                if segmented:
                    T.copy(A[k * BLOCK[0] : k * BLOCK[0] + half, :], mx[:half, :])
                    T.copy(A[k * BLOCK[0] + half : (k + 1) * BLOCK[0], :], mx[half:, :])
                else:
                    T.copy(A[k * BLOCK[0] : (k + 1) * BLOCK[0], :], mx)
                T.copy(mx, Output[k * BLOCK[0] : (k + 1) * BLOCK[0], :])
            data, _scale = T.mx_view(mx)
            for i, j in T.Tiles(BLOCK):
                out[i, j] = T.Cast(T.bfloat16, data[i, j])
            T.copy(out, Seen)

    return main


@target("sunmmio")
def gemm_consumer_kernel():
    placement = T.placement.replicated()
    out_shape = (BATCH[0], BLOCK[0])
    input_layout = make_zz_layout(BATCH)
    weight_layout = make_mxzz_layout(BLOCK, dtype=T.mxfp8)
    output_layout = make_zz_layout(out_shape)

    @T.prim_func
    def main(
        A: T.MeshTensor(BATCH, placement, T.bfloat16, layout=input_layout),
        Weight: T.MeshTensor(BLOCK, placement, T.mxfp8, layout=weight_layout),
        Output: T.MeshTensor(out_shape, placement, T.float32, layout=output_layout),
    ):
        with T.Kernel():
            src = T.alloc_shared(BLOCK, T.bfloat16, scope="shared.rsram")
            mx = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.rsram")
            a = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.asram")
            w = T.alloc_shared(BLOCK, T.mxfp8, scope="shared.wsram")
            accum = T.alloc_shared((BLOCK[0], BLOCK[0]), T.float32, scope="shared.rsram")
            data, scale = T.mx_view(mx)
            T.copy(Weight, w)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[k * BLOCK[0] : (k + 1) * BLOCK[0], :], src)
                for i, j in T.Tiles(BLOCK):
                    data[i, j] = T.Cast(T.float8_e4m3fn, src[i, j])
                for i, j in T.Tiles(scale.shape):
                    scale[i, j] = T.Cast(T.float8_e8m0fnu, T.bfloat16(2))
                T.copy(mx, a)
                T.gemm(a, w, accum, clear_accum=True, transpose_B=True)
                T.copy(accum, Output[k * BLOCK[0] : (k + 1) * BLOCK[0], :])

    return main


def compile_pipeline(kernel, mode, tmp_path, monkeypatch, *, check_plan=None, check_device=None):
    problem_path = tmp_path / "problem.json"
    monkeypatch.setenv(
        "TL_SUNMMIO_PIPELINE_GRAPH_JSON" if mode == "greedy" else "TL_SUNMMIO_ILP_PROBLEM_JSON",
        str(problem_path),
    )
    plans = []

    @tvm.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in ("tl.SunmmioPipelinePlanning", "tl.SunmmioPipelinePlanningILP"):
                for func in mod.functions.values():
                    tvm.tir.stmt_functor.post_order_visit(
                        func.body,
                        lambda node: plans.append(node.annotations)
                        if isinstance(node, tvm.tir.For) and "tl.sunmmio.pipeline.applied" in node.annotations
                        else None,
                    )

    with tilelang.transform.PassContext(config={"tl.sunmmio_pipeline_mode": mode, "tl.sunmmio_faster": 64}, instruments=[Capture()]):
        artifact = lower(kernel, target="sunmmio")

    assert len(plans) == 1
    assert bool(plans[0]["tl.sunmmio.pipeline.applied"])
    assert str(plans[0]["tl.sunmmio.pipeline.mode"]) == mode
    assert "mx_pipeline_slots" in plans[0]
    if check_plan is not None:
        check_plan(plans[0])
    if check_device is not None:
        check_device(artifact.device_mod)
    assert "tl.mx_pack" not in artifact.device_mod.script()
    validate_suvm_mlir_with_npuir_opt(artifact.kernel_source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
    return json.loads(problem_path.read_text()), artifact.kernel_source


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("decl", ["outside", "inside", "invariant"])
def test_mx_view_pipeline_field_producers(mode, decl, tmp_path, monkeypatch):
    graph, source = compile_pipeline(
        producer_kernel(2, declare_inside=decl == "inside", partial=decl == "outside", invariant_scale=decl == "invariant"),
        mode,
        tmp_path,
        monkeypatch,
    )
    assert source.count("suvm.unpack ") == 2
    if decl == "outside" and mode == "greedy":
        edges = {(edge["source"], edge["target"], edge["kind"], edge["distance"]) for edge in graph["edges"]}
        assert {(1, 2, "WAW", 0), (2, 4, "RAW", 0), (3, 4, "RAW", 0), (4, 1, "WAR", 2), (4, 3, "WAR", 2)} <= edges
    elif decl == "outside":
        assert {"1,2": 0, "2,4": 0, "3,4": 0, "4,1": 2, "4,3": 2}.items() <= graph["delta"].items()


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_mx_view_pipeline_dma_producer_and_independent_parents(mode, tmp_path, monkeypatch):
    _, source = compile_pipeline(consumer_kernel(2), mode, tmp_path, monkeypatch)
    assert source.count("suvm.unpack ") == 3


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_mx_view_pipeline_segmented_parent_dma(mode, tmp_path, monkeypatch):
    graph, source = compile_pipeline(segmented_parent_dma_kernel("before_read"), mode, tmp_path, monkeypatch)
    assert source.count("suvm.unpack ") == 4
    # DMA 0 precedes DMA 1, which in turn precedes the payload and scale reads.
    if mode == "greedy":
        edges = {(edge["source"], edge["target"], edge["kind"]) for edge in graph["edges"] if edge["distance"] == 0}
        assert {(0, 1, "WAW"), (1, 2, "RAW"), (1, 3, "RAW")} <= edges
    else:
        assert {"0,1": 0, "1,2": 0, "1,3": 0}.items() <= graph["delta"].items()


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("bottom_write", ["omitted", "after_read"])
def test_mx_view_pipeline_rejects_incomplete_parent_dma(mode, bottom_write):
    with (
        tilelang.transform.PassContext(config={"tl.sunmmio_pipeline_mode": mode}),
        pytest.raises(tvm.error.InternalError, match=r"MX view pipeline for 'mx' cannot prove complete payload"),
    ):
        lower(segmented_parent_dma_kernel(bottom_write), target="sunmmio")


def test_greedy_mx_parent_overwrite_respects_payload_writer(tmp_path, monkeypatch):
    def check_prologue(plan):
        assert {"0-2", "0-3"}.isdisjoint(str(order) for order in plan["prologue_orders"])

    _, source = compile_pipeline(mixed_overwrite_kernel(2), "greedy", tmp_path, monkeypatch, check_plan=check_prologue)
    assert source.count("suvm.unpack ") == 2


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_partial_mx_parent_dma_defines_matching_field_regions(mode, tmp_path, monkeypatch):
    _, source = compile_pipeline(partial_parent_read_kernel(), mode, tmp_path, monkeypatch)
    assert source.count("suvm.unpack ") == 4


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_partial_mx_parent_dma_rejects_unwritten_scale_region(mode):
    with (
        tilelang.transform.PassContext(config={"tl.sunmmio_pipeline_mode": mode}),
        pytest.raises(tvm.error.InternalError, match=r"MX view pipeline for 'mx' cannot prove complete scale"),
    ):
        lower(partial_parent_read_kernel(read_lower_scale=True), target="sunmmio")


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_partial_mx_parent_dma_can_read_the_written_parent_region(mode, tmp_path, monkeypatch):
    _, source = compile_pipeline(partial_parent_copy_kernel(), mode, tmp_path, monkeypatch)
    assert source.count("suvm.unpack ") == 2


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_partial_mx_parent_dma_rejects_unwritten_parent_region(mode):
    with (
        tilelang.transform.PassContext(config={"tl.sunmmio_pipeline_mode": mode}),
        pytest.raises(tvm.error.InternalError, match=r"MX view pipeline for 'mx' cannot prove complete payload"),
    ):
        lower(partial_parent_copy_kernel(read_lower=True), target="sunmmio")


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_mx_initialization_before_pipeline_does_not_create_live_out(mode, tmp_path, monkeypatch):
    def check_live_out(plan):
        assert not plan["mx_pipeline_live_out_regions"]

    _, source = compile_pipeline(initialized_partial_payload_kernel(), mode, tmp_path, monkeypatch, check_plan=check_live_out)
    assert source.count("suvm.unpack ") == 2


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("observe_row", [0, 32])
def test_mx_pipeline_live_out_copies_only_written_payload_region(mode, observe_row, tmp_path, monkeypatch):
    def check_live_out(plan):
        (region,) = plan["mx_pipeline_live_out_regions"]
        assert str(region.buffer.name) == "data"
        assert [(int(axis.min), int(axis.extent)) for axis in region.region] == [(observe_row, 32), (0, 128)]

    _, source = compile_pipeline(initialized_partial_payload_kernel(observe_row), mode, tmp_path, monkeypatch, check_plan=check_live_out)
    assert source.count("suvm.unpack ") == 2


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("initial_extent", [3, 4], ids=["odd", "even"])
def test_mx_pipeline_live_out_uses_entry_extent(mode, initial_extent, tmp_path, monkeypatch):
    def check_plan(plan):
        assert len(plan["mx_pipeline_live_out_regions"]) == 1

    def check_device(mod):
        tir = tvm.tir
        bindings = []
        parity_tests = []

        def visit_condition(expr):
            if isinstance(expr, tir.BufferLoad):
                assert expr.buffer.name != "limit"
            if isinstance(expr, tir.FloorMod):
                parity_tests.append(expr)

        def visit(node):
            if isinstance(node, tir.LetStmt) and isinstance(node.value, tir.BufferLoad) and node.value.buffer.name == "limit":
                bindings.append(node.var)
            if isinstance(node, tir.IfThenElse):
                tir.stmt_functor.post_order_visit(node.condition, visit_condition)

        for func in mod.functions.values():
            tir.stmt_functor.post_order_visit(func.body, visit)
        (entry_extent,) = bindings
        assert any(test.a.same_as(entry_extent) and isinstance(test.b, tir.IntImm) and int(test.b) == 2 for test in parity_tests)

    compile_pipeline(
        initialized_partial_payload_kernel(0, initial_extent=initial_extent),
        mode,
        tmp_path,
        monkeypatch,
        check_plan=check_plan,
        check_device=check_device,
    )


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("tail_guard", [None, "inside", "outside"], ids=["never-written", "inside-tiles", "outside-tiles"])
def test_mx_pipeline_rejects_unwritten_live_out_region(mode, tail_guard):
    with (
        tilelang.transform.PassContext(config={"tl.sunmmio_pipeline_mode": mode}),
        pytest.raises(tvm.error.InternalError, match=r"cannot prove complete payload writes for the tiles read after loop exit.*T.serial"),
    ):
        lower(initialized_partial_payload_kernel(observe_row=64, tail_guard=tail_guard), target="sunmmio")


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("segmented", [False, True], ids=["whole", "segmented"])
def test_mx_view_pipeline_parent_access_only(mode, segmented, tmp_path, monkeypatch):
    def check_live_out(plan):
        (region,) = plan["mx_pipeline_live_out_regions"]
        assert str(region.buffer.name) == "data"
        assert [(int(axis.min), int(axis.extent)) for axis in region.region] == [(0, 64), (0, 128)]

    _, source = compile_pipeline(parent_only_kernel(segmented), mode, tmp_path, monkeypatch, check_plan=check_live_out)
    assert source.count("suvm.unpack ") == 2


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_mx_view_pipeline_gemm_consumer(mode, tmp_path, monkeypatch):
    _, source = compile_pipeline(gemm_consumer_kernel(), mode, tmp_path, monkeypatch)
    assert source.count("suvm.unpack ") == 2
    assert "suvm.tc.mma " in source


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_mx_view_pipeline_rejects_uninitialized_slice(mode):
    with (
        tilelang.transform.PassContext(config={"tl.sunmmio_pipeline_mode": mode}),
        pytest.raises(tvm.error.InternalError, match=r"MX view pipeline for 'mx' cannot prove complete payload"),
    ):
        lower(producer_kernel(2, incomplete=True), target="sunmmio")
