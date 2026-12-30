import json
import os
from contextlib import contextmanager

import pytest
import tilelang as tl
from tilelang import language as T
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


def _mma(source, weight, accumulator, row):
    body = _async_call(
        "tl.mma_sunmmio",
        _region(source, [0, 0], 1, [1, 16]),
        _region(weight, [0, 0], 1, [16, 1]),
        _region(accumulator, [row, 0], 3, [1, 1]),
        tir.const(False, "bool"),
        tir.const(False, "bool"),
        tir.const(False, "bool"),
        0,
    )
    block = tir.Block(
        [],
        [],
        [],
        "consume_scratch",
        body,
    )
    return tir.BlockRealize([], True, block)


def _make_banked_pipeline(bank, *, reuse_group=None, trips=8, stages=2, post_read=False):
    source = tir.decl_buffer((8, 16), "bfloat16", name="source")
    weight = tir.decl_buffer((16, 1), "bfloat16", name="weight", scope="shared.wsram")
    accumulator = tir.decl_buffer((8, 1), "float32", name="accumulator", scope="shared.rsram")
    staging = tir.decl_buffer((1, 16), "bfloat16", name="staging", scope="shared.rsram")
    scratch = tir.decl_buffer((1, 16), "bfloat16", name="scratch", scope="shared.asram")
    k = tir.Var("k", "int32")
    body = tir.SeqStmt(
        [
            _async_call(
                "tl.dma_copy",
                _region(source, [k, 0], 1, [1, 16]),
                _region(staging, [0, 0], 2, [1, 16]),
                0,
            ),
            _async_call(
                "tl.dma_copy",
                _region(staging, [0, 0], 1, [1, 16]),
                _region(scratch, [0, 0], 2, [1, 16]),
                0,
            ),
            _mma(scratch, weight, accumulator, k),
        ]
    )
    params = [source.data, weight.data, accumulator.data]
    if trips is None:
        n = tir.Var("n", "int32")
        params.append(n)
        trips = 1 + n % 7
    loop = tir.For(
        k,
        0,
        trips,
        tir.ForKind.SERIAL,
        body,
        annotations={"num_stages": tir.IntImm("int32", stages)},
    )
    annotations = {"tl.sunmmio_alloc_ping_pong": {scratch.data: bank}}
    if reuse_group is not None:
        annotations["tl.sunmmio_alloc_reuse_group"] = {scratch.data: reuse_group}
    root = tir.Block(
        [],
        [],
        [],
        "root",
        tir.SeqStmt([loop, _mma(scratch, weight, accumulator, 7)]) if post_read else loop,
        alloc_buffers=[staging, scratch],
        annotations=annotations,
    )
    return tir.PrimFunc(
        params,
        tir.BlockRealize([], True, root),
        buffer_map={
            source.data: source,
            weight.data: weight,
            accumulator.data: accumulator,
        },
    ).with_attr("global_symbol", "main")


def _resolve_units(mod, target):
    mod = tir.transform.BindTarget(target)(mod)
    return tl.transform.ResolveSunmmioUnit()(mod)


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


def _physical_banks(func):
    result = {}

    def visit(node):
        if not isinstance(node, tir.Block):
            return
        banks = node.annotations.get("tl.sunmmio_alloc_ping_pong")
        if banks is not None:
            result.update({var.name: str(value) for var, value in banks.items()})

    tir.stmt_functor.post_order_visit(func.body, visit)
    return result


def test_alloc_shared_bank_option_reaches_allocate():
    @T.prim_func
    def main():
        with T.Kernel(1):
            ping = T.alloc_shared((32,), T.bfloat16, scope="shared.asram", bank="ping")
            pong = T.alloc_shared((32,), T.bfloat16, scope="shared.wsram", bank="pong")
            ping[0] = T.bfloat16(1)
            pong[0] = T.bfloat16(2)

    result = tl.transform.LowerOpaqueBlock()(tvm.IRModule({"main": main}))["main"]
    banks = {}

    def visit(node):
        if isinstance(node, tir.Allocate):
            bank = node.annotations.get("tl.sunmmio_alloc_ping_pong")
            if bank is not None:
                banks[node.buffer_var.name] = str(bank)

    tir.stmt_functor.post_order_visit(result.body, visit)
    assert banks == {"ping": "ping", "pong": "pong"}


@pytest.mark.parametrize("bank", ["left", "", 0])
def test_alloc_shared_rejects_invalid_bank(bank):
    with pytest.raises(ValueError, match="invalid SunMMIO SRAM bank"):

        @T.prim_func
        def main():
            with T.Kernel(1):
                scratch = T.alloc_shared((32,), T.bfloat16, scope="shared.asram", bank=bank)
                scratch[0] = T.bfloat16(1)


@pytest.mark.parametrize("scope", ["shared.dyn", "shared.rsram"])
def test_alloc_shared_rejects_unsupported_scope(scope):
    with pytest.raises(ValueError, match="bank requires"):

        @T.prim_func
        def main():
            with T.Kernel(1):
                scratch = T.alloc_shared((32,), T.bfloat16, scope=scope, bank="ping")
                scratch[0] = T.bfloat16(1)


def test_alloc_shared_rejects_bool_bank():
    with pytest.raises(ValueError, match="bank does not support dtype='bool'"):

        @T.prim_func
        def main():
            with T.Kernel(1):
                scratch = T.alloc_shared((32,), "bool", scope="shared.asram", bank="ping")
                scratch[0] = True


@pytest.mark.parametrize("bank,phase", [("ping", 0), ("pong", 1)])
def test_frontend_bank_constrains_ilp(bank, phase, tmp_path):
    problem_path = tmp_path / f"{bank}_problem.json"
    solution_path = tmp_path / f"{bank}_solution.json"
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    mod = _resolve_units(tvm.IRModule.from_expr(_make_banked_pipeline(bank)), target)

    with (
        target,
        _scoped_env(
            {
                "TL_SUNMMIO_FASTER": "20",
                "TL_SUNMMIO_ILP_PROBLEM_JSON": problem_path,
                "TL_SUNMMIO_ILP_SOLUTION_JSON": solution_path,
            }
        ),
    ):
        planned = tl.transform.SunmmioPipelinePlanningILP(debug=False)(mod)
        injected = tl.transform.InjectSunmmioPipelineILP()(planned)

    flows = [flow for flow in json.loads(problem_path.read_text(encoding="utf-8"))["flows"] if flow["buffer_name"] == "scratch"]
    assert flows
    assert {flow["phase_anchor"] for flow in flows} == {phase}
    solved = [flow for flow in json.loads(solution_path.read_text(encoding="utf-8"))["flows"] if flow["buffer_name"] == "scratch"]
    assert solved
    assert {flow["start_bank"] for flow in solved} == {bank}
    assert _physical_banks(injected["main"]) == {
        "scratch_ping": "ping",
        "scratch_pong": "pong",
    }


@pytest.mark.parametrize("bank,phase", [("ping", 0), ("pong", 1)])
def test_frontend_bank_constrains_greedy(bank, phase):
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    mod = _resolve_units(tvm.IRModule.from_expr(_make_banked_pipeline(bank)), target)
    with target:
        planned = tl.transform.SunmmioPipelinePlanning(debug=False)(mod)
        injected = tl.transform.InjectSunmmioPipeline()(planned)

    loops = []
    tir.stmt_functor.post_order_visit(
        planned["main"].body,
        lambda node: loops.append(node) if isinstance(node, tir.For) and node.annotations.get("tl.sunmmio.pipeline.applied") else None,
    )
    assert len(loops) == 1
    writer_phases = loops[0].annotations["runtime_bank_writer_phases"]
    scratch_phases = next(per_command for buffer, per_command in writer_phases.items() if buffer.name == "scratch")
    assert {int(value) for value in scratch_phases.values()} == {phase}
    assert _physical_banks(injected["main"]) == {
        "scratch_ping": "ping",
        "scratch_pong": "pong",
    }


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("bank", ["ping", "pong"])
@pytest.mark.parametrize("trips", [5, 6, None])
def test_pipeline_preserves_bank_for_post_loop_reader(mode, bank, trips):
    func = _make_banked_pipeline(bank, trips=trips, post_read=True)
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    mod = _resolve_units(tvm.IRModule.from_expr(func), target)
    with target:
        if mode == "greedy":
            planned = tl.transform.SunmmioPipelinePlanning(debug=False)(mod)
            injected = tl.transform.InjectSunmmioPipeline()(planned)
        else:
            planned = tl.transform.SunmmioPipelinePlanningILP(debug=False)(mod)
            injected = tl.transform.InjectSunmmioPipelineILP()(planned)
    assert _physical_banks(injected["main"]) == {"scratch": bank}


@pytest.mark.sunmmio_toolchain
@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("trips", [5, 6])
@pytest.mark.parametrize("bank", ["ping", "pong"])
def test_last_weight_after_pipeline(tmp_path, mode, trips, bank):
    import numpy as np
    from tilelang.layout import make_zz_layout

    sunsim = pytest.importorskip("sunsim")
    bf16 = pytest.importorskip("ml_dtypes").bfloat16
    p = T.placement.replicated()
    # Reserve a second block row for the shifted BF16 activation transfer.
    activation = (64, 32)
    weights = (trips * 32, 32)
    output = (128, 128)

    @T.prim_func
    def main(
        X: T.MeshTensor(activation, p, T.bfloat16, layout=make_zz_layout(activation)),
        W: T.MeshTensor(weights, p, T.bfloat16, layout=make_zz_layout(weights)),
        Y: T.MeshTensor(output, T.placement.full_shard(0, 1), T.float32, layout=make_zz_layout(output)),
    ):
        with T.Kernel():
            a = T.alloc_shared((32, 32), T.bfloat16, scope="shared.asram")
            b = T.alloc_shared((32, 32), T.bfloat16, scope="shared.wsram", bank=bank)
            c = T.alloc_shared((32, 32), T.float32, scope="shared.rsram")
            T.copy(X[0:32, 0:32], a)
            for i in T.Pipelined(trips, num_stages=2):
                T.copy(W[i * 32, 0], b)
                T.gemm(a, b, c, clear_accum=i == 0)
            T.gemm(a, b, c)
            T.copy(c, Y[0:32, 0:32])

    kernel = tl.compile(main, target="sunmmio", execution_backend="sunmmio_sunsim", pass_configs={"tl.sunmmio_pipeline_mode": mode})
    zz = sunsim.layout.blockwise(dims=(0, 1))
    x = np.ones(activation, dtype=bf16)
    w = np.repeat(np.arange(1, trips + 1), 32 * 32).reshape(weights).astype(bf16)
    y = sunsim.Output(output, np.float32, [sunsim.S(0), sunsim.S(1)], zz)
    status = kernel(sunsim.Input(x, layout=zz), sunsim.Input(w, layout=zz), y, working_dir=tmp_path, timeout=90)
    assert status.exit_code == 0
    np.testing.assert_array_equal(y.data, 32 * (sum(range(1, trips + 1)) + trips))


@pytest.mark.parametrize("bank,other", [("ping", "pong"), ("pong", "ping")])
def test_greedy_odd_stage_cycle_restarts_on_anchor(bank, other):
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    mod = _resolve_units(tvm.IRModule.from_expr(_make_banked_pipeline(bank, stages=3, trips=4)), target)
    with target:
        planned = tl.transform.SunmmioPipelinePlanning(debug=False)(mod)
        injected = tl.transform.InjectSunmmioPipeline()(planned)["main"]
    banks = _physical_banks(injected)
    writes, reads = [], []

    def collect(node):
        if not isinstance(node, tir.Call) or node.op.name not in ("tl.dma_copy", "tl.mma_sunmmio"):
            return
        writer = node.op.name == "tl.dma_copy"
        load = node.args[1 if writer else 0].args[0]
        if load.buffer.data.name in banks:
            (writes if writer else reads).append((banks[load.buffer.data.name], int(load.indices[0])))

    tir.stmt_functor.post_order_visit(injected.body, collect)
    assert reads == writes == [(bank, 0), (other, 0), (bank, 1), (bank, 0)]


@pytest.mark.parametrize(
    "planner, injector",
    [
        (tl.transform.SunmmioPipelinePlanning, tl.transform.InjectSunmmioPipeline),
        (tl.transform.SunmmioPipelinePlanningILP, tl.transform.InjectSunmmioPipelineILP),
    ],
)
def test_reuse_group_follows_both_physical_versions(planner, injector):
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    mod = _resolve_units(tvm.IRModule.from_expr(_make_banked_pipeline("pong", reuse_group="scratch")), target)
    with target:
        injected = injector()(planner()(mod))
        lowered = tl.transform.LowerOpaqueBlock()(injected)
    members = {}

    def collect(node):
        if isinstance(node, tir.Allocate) and "tl.sunmmio_alloc_reuse_group" in node.annotations:
            members[node.buffer_var.name] = (
                str(node.annotations["tl.sunmmio_alloc_ping_pong"]),
                str(node.annotations["tl.sunmmio_alloc_reuse_group"]),
            )

    tir.stmt_functor.post_order_visit(lowered["main"].body, collect)
    assert members == {"scratch_ping": ("ping", "scratch"), "scratch_pong": ("pong", "scratch")}
