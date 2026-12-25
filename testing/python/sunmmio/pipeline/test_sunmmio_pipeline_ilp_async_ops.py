import json
import os
from contextlib import contextmanager

import pytest
import tilelang as tl
from tilelang import tvm
from tilelang.utils.target import SUNMMIO_TARGET_DESC
from tvm import tir


def _region(buffer, indices, access_mask, extents):
    return tir.Call(
        "handle",
        tvm.ir.Op.get("tl.tileop.region"),
        [tir.BufferLoad(buffer, indices), access_mask, *extents],
    )


def _async_call(op_name, *args):
    return tir.Evaluate(tir.Call("handle", tvm.ir.Op.get(op_name), list(args)))


@pytest.mark.parametrize(
    ("columns", "reduction", "clear_cycles", "accumulate_cycles"),
    [(640, 512, 357, 357), (64, 128, 45, 49)],
)
def test_gem5_mma_cost_with_dynamic_clear_accum(columns, reduction, clear_cycles, accumulate_cycles):
    a = tir.decl_buffer((32, reduction), "bfloat16", scope="shared.asram")
    w = tir.decl_buffer((reduction, columns), "bfloat16", scope="shared.wsram")
    c = tir.decl_buffer((32, columns), "float32", scope="shared.rsram")
    estimate_cost = tvm.get_global_func("tl.sunmmio.EstimateCostForTesting")

    def estimate(clear):
        mma = _async_call(
            "tl.mma_sunmmio",
            _region(a, [0, 0], 1, [32, reduction]),
            _region(w, [0, 0], 1, [reduction, columns]),
            _region(c, [0, 0], 3, [32, columns]),
            False,
            False,
            clear,
            0,
        )
        stmt = tir.BlockRealize([], True, tir.Block([], [], [], "mma", mma))
        return estimate_cost(1, stmt, "gem5_a4e_2026", True)

    assert int(estimate(True)["latency_cycles"]) == clear_cycles
    assert int(estimate(False)["latency_cycles"]) == accumulate_cycles
    dynamic = estimate(tir.Var("clear", "bool"))
    if clear_cycles == accumulate_cycles:
        assert dynamic["status"] == "exact_static"
        assert int(dynamic["latency_cycles"]) == clear_cycles
    else:
        assert dynamic["status"] == "fallback"
        assert dynamic["fallback_reason"] == "dynamic_clear_accum"


def test_gem5_mma_separate_writeback_uses_final_output_heuristic():
    shape = (32, 32)
    a = tir.decl_buffer(shape, "bfloat16", scope="shared.asram")
    w = tir.decl_buffer(shape, "bfloat16", scope="shared.wsram")
    c = tir.decl_buffer(shape, "float32", scope="shared.rsram")
    out = tir.decl_buffer(shape, "bfloat16", scope="shared.rsram")
    estimate = tvm.get_global_func("tl.sunmmio.EstimateCostForTesting")

    def mma(write):
        call = _async_call(
            "tl.mma_sunmmio",
            _region(a, [0, 0], 1, shape),
            _region(w, [0, 0], 1, shape),
            _region(c, [0, 0], 3, shape),
            False,
            False,
            True,
            0,
            _region(out, [0, 0], 2, shape),
            write,
            0,
        )
        return tir.BlockRealize([], True, tir.Block([], [], [], "mma", call))

    assert estimate(1, mma(False), "gem5_a4e_2026", True)["status"] == "exact_static"
    for write in (True, tir.Var("last_k", "bool")):
        stmt = mma(write)
        result = estimate(1, stmt, "gem5_a4e_2026", True)
        assert result["fallback_reason"] == "separate_final_out"
        assert result["latency_cycles"] == estimate(1, stmt, "heuristic", True)["latency_cycles"]


def test_gem5_standalone_scalar_store_reads_destination_tile():
    dst = tir.decl_buffer((32,), "int32", scope="shared.rsram")
    store = tir.BufferStore(dst, tir.IntImm("int32", 7), [0])
    with tvm.target.Target(SUNMMIO_TARGET_DESC):
        estimate = tvm.get_global_func("tl.sunmmio.EstimateCostForTesting")(2, store, "gem5_a4e_2026", False)
    assert int(estimate["load_ops"]) == 1
    assert int(estimate["store_ops"]) == 1


def _make_layout_transform_pipeline():
    A = tir.decl_buffer((8, 16), "float32", name="A")
    B = tir.decl_buffer((8, 16), "float32", name="B")
    src = tir.decl_buffer((16,), "float32", name="src", scope="shared.rsram")
    dst = tir.decl_buffer((16,), "float32", name="dst", scope="shared.rsram")
    k = tir.Var("k", "int32")

    body = tir.SeqStmt(
        [
            _async_call(
                "tl.dma_copy",
                _region(A, [k, 0], 1, [1, 16]),
                _region(src, [0], 2, [16]),
                0,
            ),
            _async_call(
                "tl.sunmmio_layout_transform",
                _region(src, [0], 1, [16]),
                _region(dst, [0], 2, [16]),
            ),
            _async_call(
                "tl.dma_copy",
                _region(dst, [0], 1, [16]),
                _region(B, [k, 0], 2, [1, 16]),
                0,
            ),
        ]
    )
    loop = tir.For(
        k,
        0,
        8,
        tir.ForKind.SERIAL,
        body,
        annotations={"num_stages": tir.IntImm("int32", 2)},
    )
    root = tir.Block([], [], [], "root", loop, alloc_buffers=[src, dst])
    return tir.PrimFunc(
        [A.data, B.data],
        tir.BlockRealize([], True, root),
        buffer_map={A.data: A, B.data: B},
    )


@contextmanager
def _scoped_env(updates):
    old = {key: os.environ.get(key) for key in updates}
    os.environ.update({key: str(value) for key, value in updates.items()})
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


@pytest.mark.parametrize("profile", ["heuristic", "gem5_a4e_2026"])
def test_ilp_models_layout_transform_destination_as_write(tmp_path, profile):
    problem_path = tmp_path / "layout_transform_ilp_problem.json"
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    mod = tvm.IRModule.from_expr(_make_layout_transform_pipeline().with_attr("global_symbol", "main"))
    mod = tir.transform.BindTarget(target)(mod)
    mod = tl.transform.ResolveSunmmioUnit()(mod)

    with (
        tvm.target.Target(target),
        tl.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_COST_MODEL: profile}),
        _scoped_env(
            {
                "TL_SUNMMIO_FASTER": "20",
                "TL_SUNMMIO_ILP_PROBLEM_JSON": problem_path,
            }
        ),
    ):
        mod = tir.transform.BindTarget(target)(mod)
        mod = tl.transform.ResolveSunmmioUnit()(mod)
        tl.transform.SunmmioPipelinePlanningILP(debug=False)(mod)

    problem = json.loads(problem_path.read_text(encoding="utf-8"))
    assert problem["N"] == 3
    assert [1, 2] in problem["dep_edges"]
    assert problem["delta"]["1,2"] == 0
    if profile == "gem5_a4e_2026":
        estimate = problem["commands"]["1"]["cost_estimate"]
        assert estimate["status"] == "fallback"
        assert estimate["fallback_reason"] == "missing_layout_context"
        assert estimate["latency_cycles"] > 0


@pytest.mark.parametrize(("dtype", "rows"), [("bfloat16", 8), ("float32", 4)])
@pytest.mark.parametrize(("kind", "cycles"), [("sum", 14), ("min", 2), ("max", 2)])
def test_gem5_counts_each_in_tile_reduction(dtype, rows, kind, cycles):
    src = tir.decl_buffer((rows, 32), dtype, scope="shared.rsram")
    dst = tir.decl_buffer((128,), dtype, scope="shared.rsram")
    i = tir.Var("i", "int32")
    reduce = _async_call(
        "tl.vector_core_in_tile_reduce",
        tir.StringImm(kind),
        _region(dst, [i * rows], 2, [rows]),
        _region(src, [0, 0], 1, [rows, 32]),
        1,
    )
    count = 128 // rows
    loop = tir.For(i, 0, count, tir.ForKind.SERIAL, reduce)
    with tvm.target.Target(SUNMMIO_TARGET_DESC):
        estimate = tvm.get_global_func("tl.sunmmio.EstimateCostForTesting")(2, loop, "gem5_a4e_2026", False)
    assert int(estimate["reduce_ops"]) == count
    assert int(estimate["latency_cycles"]) == count * cycles
