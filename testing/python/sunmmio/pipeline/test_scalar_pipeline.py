"""Pipeline regression kernels derived from DeepSeek V4 task and scale preparation."""

import json

import pytest
import tilelang as tl
import tilelang.language as T
from tilelang import tvm
from tilelang.engine.phase import LowerAndLegalize
from tilelang.layout import make_row_major, make_zz_layout
from tilelang.utils.target import SUNMMIO_TARGET_DESC

from testing.python.sunmmio.transform.test_inject_sync import _apply, _dma_regions, _make_module, _region_slice


TASK_CASES = [(3, True), (4, True), (5, True), (5, False)]


def _task_row_kernel(experts, clear_row=True, indirect=False, mutable_binding=False):
    # quantized_schedule_expand_prefill.py, with the per-expert maximum counts
    # supplied as input. A task row is one 1 KiB DMA transfer.
    width = 256
    row_shape = (width,)
    task_shape = (experts + 1, width)
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        Counts: T.MeshTensor(row_shape, placement, T.int32, layout=make_row_major(row_shape)),
        Initial: T.MeshTensor(row_shape, placement, T.int32, layout=make_row_major(row_shape)),
        Tasks: T.MeshTensor(task_shape, placement, T.int32, layout=make_row_major(task_shape)),
    ):
        with T.Kernel():
            counts = T.alloc_shared(row_shape, T.int32, scope="shared.rsram")
            task_row = T.alloc_shared(row_shape, T.int32, scope="shared.rsram")
            scan = T.alloc_shared(row_shape, T.int32, scope="shared.rsram")
            T.copy(Counts, counts)
            T.copy(Initial, task_row)
            T.copy(Initial, scan)
            scan[0] = 11
            for expert in T.Pipelined(experts, num_stages=2):
                aligned_rows = T.ceildiv(counts[expert] + (scan[0] if mutable_binding else 0), 32) * 32
                if clear_row:
                    T.clear(task_row)
                if indirect:
                    task_row[T.min(T.max(counts[expert], 0), width - 1)] = expert
                else:
                    task_row[0] = expert
                task_row[1] = scan[0]
                task_row[2] = aligned_rows // 32
                T.copy(task_row, Tasks[expert, :])
                scan[0] = scan[0] + aligned_rows
            task_row[1] = scan[0]
            T.copy(task_row, Tasks[experts, :])

    return main


def _scale_kernel(tail=None, split_input=False, dma_index=None, dynamic=False, shared_copy=None, shared_binding=False):
    # prepare_megamoe_inputs.py, through scale storage and normalization.
    blocks = 4 if tail else 5
    shape = (32 * blocks, 32)
    tile = (32, 32)
    placement = T.placement.replicated()
    layout = make_zz_layout(shape)
    tile_layout = make_zz_layout(tile)
    vector_tail = tail in ("tiles", "outer-let")
    copy_tail = tail in ("copy", "dma-source", "dma-destination", "adjacent", "view")

    @T.macro
    def copy_final_tile(Input, Initial, x, observed, Snapshot, Observed):
        if tail == "dma-source":
            # Keep the load in the DMA descriptor so a LetStmt does not
            # already expose the out-of-loop use to the compiler.
            T.copy(
                Input[
                    32 * T.min(3, T.max(0, (0 - T.Cast(T.int32, x[0, 0])) // 1000)) : 32
                    * T.min(3, T.max(0, (0 - T.Cast(T.int32, x[0, 0])) // 1000))
                    + 32,
                    :,
                ],
                observed,
            )
            T.copy(observed, Observed)
        elif tail == "dma-destination":
            T.copy(Initial, observed)
            T.copy(
                observed,
                Snapshot[
                    32 * T.min(3, T.max(0, (0 - T.Cast(T.int32, x[0, 0])) // 1000)) : 32
                    * T.min(3, T.max(0, (0 - T.Cast(T.int32, x[0, 0])) // 1000))
                    + 32,
                    :,
                ],
            )
            T.copy(observed, Observed)
        elif tail == "adjacent":
            for _q in T.Pipelined(4, num_stages=2):
                T.copy(x, observed)
                T.copy(observed, Observed)
        elif tail == "view":
            view = T.decl_buffer(tile, T.bfloat16, data=x.data, scope="shared.rsram")
            for row, col in T.Tiles(tile):
                observed[row, col] = view[row, col] + T.bfloat16(1)
            T.copy(observed, Observed)
        else:
            T.copy(x, Observed)

    @T.prim_func
    def main(
        Input: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        Initial: T.MeshTensor(tile, placement, T.bfloat16, layout=tile_layout),
        Normalized: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        Snapshot: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        Observed: T.MeshTensor(tile, placement, T.bfloat16, layout=tile_layout),
    ):
        with T.Kernel():
            x = T.alloc_shared(tile, T.bfloat16, scope="shared.rsram")
            scales = T.alloc_shared(tile, T.bfloat16, scope="shared.rsram")
            maxima = T.alloc_shared((32,), T.float32, scope="shared.rsram")
            y = T.alloc_shared(tile, T.bfloat16, scope="shared.rsram")
            observed = T.alloc_shared(tile, T.bfloat16, scope="shared.rsram")
            limit = T.alloc_shared(tile, T.bfloat16, scope="shared.rsram")
            idx = T.alloc_shared((256,), T.int32, scope="shared.rsram")
            T.copy(Initial, scales)
            if dynamic:
                T.copy(Initial, x)
                T.copy(Initial, limit)
            if dma_index is not None:
                idx[0] = 0
            for k in T.Pipelined(T.Cast(T.int32, limit[0, 0]) + 1 if dynamic else blocks, num_stages=2):
                if dma_index is not None:
                    idx[0] = k
                if dma_index == "source":
                    T.copy(Input[32 * idx[0] : 32 * idx[0] + 32, :], x)
                elif split_input:
                    T.copy(Input[32 * k : 32 * k + 16, :], x[:16, :])
                    T.copy(Input[32 * k + 16 : 32 * k + 32, :], x[16:, :])
                    scales[1 + k, 0] = x[0, 0]
                else:
                    T.copy(Input[32 * k : 32 * k + 32, :], x)
                T.reduce_absmax(x, maxima, dim=1, clear=True)
                scales[0, 0] = T.Cast(T.bfloat16, T.max(T.float32(1e-4), maxima[0]) * T.float32(1.0 / 448.0))
                for row, col in T.Tiles(tile):
                    y[row, col] = T.Cast(T.bfloat16, T.Cast(T.float32, x[row, col]) / T.Cast(T.float32, scales[0, row]))
                if dma_index == "destination":
                    T.copy(y, Normalized[32 * idx[0] : 32 * idx[0] + 32, :])
                else:
                    T.copy(y, Normalized[32 * k : 32 * k + 32, :])
                T.copy(scales, Snapshot[32 * k : 32 * k + 32, :])
            if tail == "serial":
                T.copy(Initial, observed)
                observed[0, 0] = x[0, 0]
                T.copy(observed, Observed)
            elif tail == "scalar":
                T.copy(Initial, observed)
                for _t in T.Pipelined(3, 4, num_stages=2):
                    observed[0, 0] = x[0, 0]
                T.copy(observed, Observed)
            elif tail == "dma":
                for _t in T.Pipelined(4, num_stages=2):
                    T.copy(x, Observed)
            elif copy_tail:
                copy_final_tile(Input, Initial, x, observed, Snapshot, Observed)
            elif vector_tail:
                if tail == "outer-let":
                    last = x[0, 0]
                    for row, col in T.Tiles(tile):
                        observed[row, col] = (scales[row, col] + last) + last
                else:
                    for row, col in T.Tiles(tile):
                        observed[row, col] = x[row, col] + T.bfloat16(1)
                T.copy(observed, Observed)
            elif tail == "mutable":
                T.copy(Initial, observed)
                for _j in T.Pipelined(4, num_stages=2):
                    saved = observed[0, 0] + T.bfloat16(1)
                    observed[0, 0] = saved
                    observed[0, 1] = saved + T.bfloat16(2)
                    if shared_copy == "input":
                        T.copy(x, Snapshot[:32, :])
                    elif shared_copy == "output":
                        T.copy(y, Snapshot[:32, :])
                T.copy(observed, Observed)
            elif tail == "indirect":
                T.copy(Initial, observed)
                idx[0] = 2
                index = T.Cast(T.int32, x[0, 0] if shared_copy == "input" else y[0, 0]) if shared_binding else idx[0]
                for _j in T.Pipelined(4, num_stages=2):
                    if not shared_binding and shared_copy == "input":
                        T.copy(x, Snapshot[:32, :])
                    elif not shared_binding and shared_copy == "output":
                        T.copy(y, Snapshot[:32, :])
                    observed[0, T.min(T.max(index, 0), 31)] = T.bfloat16(1)
                    if shared_binding:
                        observed[1, T.min(T.max(index, 0), 31)] = T.bfloat16(2)
                    else:
                        observed[0, 1] = T.bfloat16(2)
                T.copy(observed, Observed)
            else:
                T.copy(Initial, Observed)

    return main


def _config(mode):
    return {tl.PassConfigKey.TL_SUNMMIO_PIPELINE_MODE: mode}


def _pipeline_loops(mod):
    loops = {}
    for func in mod.functions.values():

        def visit(node):
            if isinstance(node, tvm.tir.For) and "tl.sunmmio.pipeline.requested" in node.annotations:
                loops[str(node.loop_var.name)] = node

        tvm.tir.stmt_functor.post_order_visit(func.body, visit)
    return loops


def _inspect_compile(kernel, mode, *, inspect_plan=None, inspect_injected=None):
    plan_pass = "tl.SunmmioPipelinePlanningILP" if mode == "ilp" else "tl.SunmmioPipelinePlanning"
    inject_pass = "tl.InjectSunmmioPipelineILP" if mode == "ilp" else "tl.InjectSunmmioPipeline"
    passes = {}

    @tvm.instrument.pass_instrument
    class Capture:
        def run_after_pass(self, mod, info):
            if info.name in (plan_pass, inject_pass):
                passes[info.name] = _pipeline_loops(mod)
            if info.name == plan_pass and inspect_plan is not None:
                inspect_plan(mod)
            if info.name == inject_pass and inspect_injected is not None:
                inspect_injected(mod)

    with tl.transform.PassContext(config=_config(mode), instruments=[Capture()]):
        tl.lower(kernel, target="sunmmio")
    return passes[plan_pass], passes[inject_pass]


def _dma_operands(body):
    copies = []

    def visit(node):
        if isinstance(node, tvm.tir.Call) and node.op.same_as(tvm.ir.Op.get("tl.dma_copy")):
            copies.append(node.args[:2])

    tvm.tir.stmt_functor.post_order_visit(body, visit)
    return copies


def _assert_applied(loop, mode, fixed=()):
    plan = loop.annotations
    assert bool(plan["tl.sunmmio.pipeline.applied"]), plan
    assert str(plan["tl.sunmmio.pipeline.mode"]) == mode
    assert set(fixed).isdisjoint(str(buffer.name) for buffer in plan["versioned_buffers"])


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize(("experts", "clear_row"), TASK_CASES)
def test_task_row_applies_pipeline(mode, experts, clear_row):
    planned, injected = _inspect_compile(_task_row_kernel(experts, clear_row), mode)
    _assert_applied(planned["expert"], mode, fixed=("task_row", "scan", "counts"))
    assert not injected


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize(
    "tail", [None, "scalar", "dma", "serial", "copy", "tiles", "outer-let", "dma-source", "dma-destination", "view", "adjacent"]
)
def test_scale_commands_apply_pipeline_and_preserve_single_command(mode, tail):
    bindings = []
    modules = []

    def inspect_plan(mod):
        def collect_last(node):
            if isinstance(node, tvm.tir.LetStmt) and node.var.name == "last":
                bindings.append(node)

        tvm.tir.stmt_functor.post_order_visit(mod["main"].body, collect_last)

    planned, injected = _inspect_compile(
        _scale_kernel(tail), mode, inspect_plan=inspect_plan if tail == "outer-let" else None, inspect_injected=modules.append
    )
    loop = planned["k"]
    _assert_applied(loop, mode, fixed=("scales", "dst_buffer"))
    (input_tile,) = [dest.args[0].buffer for source, dest in _dma_operands(loop.body) if source.args[0].buffer.name == "Input"]
    if tail == "outer-let":
        assert len(bindings) == 1
        assert isinstance(bindings[0].value, tvm.tir.BufferLoad)
        assert bindings[0].value.buffer.data.same_as(input_tile.data)
        tile_loops = []

        def collect_tile(node):
            if isinstance(node, tvm.tir.For) and "tile.scope_entry" in node.annotations:
                tile_loops.append(node)

        tvm.tir.stmt_functor.post_order_visit(bindings[0].body, collect_tile)
        assert tile_loops
    versions_input = any(buffer.data.same_as(input_tile.data) for buffer in loop.annotations["versioned_buffers"])
    if tail:
        assert not versions_input
        body = modules[0]["main"].body
        accesses = []

        def collect_access(node):
            if isinstance(node, (tvm.tir.BufferLoad, tvm.tir.BufferStore)) and node.buffer.name == input_tile.name:
                assert len(node.indices) == len(input_tile.shape)
                assert tvm.ir.structural_equal(node.buffer.shape, input_tile.shape)
                accesses.append(node.buffer.data)

        tvm.tir.stmt_functor.post_order_visit(body, collect_access)
        assert len(set(accesses)) == 1
        if tail in ("dma-source", "dma-destination"):
            operand_id = 0 if tail == "dma-source" else 1
            address_regions = [operands[operand_id] for operands in _dma_operands(body)]
            assert any(
                _buffer_access_roots(bound).intersection(accesses)
                for region in address_regions
                for bound in [*region.args[0].indices, *region.args[2:]]
            )
    elif mode == "greedy":
        assert versions_input
    if tail in ("scalar", "dma"):
        assert set(injected) == {"_t"}
        assert not bool(planned["_t"].annotations["tl.sunmmio.pipeline.applied"])
        assert str(injected["_t"].annotations["tl.sunmmio.pipeline.fallback_reason"]) == "single_command"
    else:
        assert not injected
    if tail == "adjacent":
        _assert_applied(planned["_q"], mode)


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize(
    ("options", "reason"),
    [({"indirect": True}, "unsupported_scalar_store"), ({"mutable_binding": True}, "scalar_control_flow")],
    ids=["indirect-index", "mutable-binding"],
)
def test_unsafe_scalar_commands_are_not_scheduled(mode, options, reason):
    kernel = _task_row_kernel(5, **options)
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    with target, tl.transform.PassContext(config=_config(mode)):
        mod = LowerAndLegalize(tvm.IRModule.from_expr(kernel), target)
        mod = tl.transform.IfStmtBinding()(mod)
        planner = tl.transform.SunmmioPipelinePlanning if mode == "greedy" else tl.transform.SunmmioPipelinePlanningILP
        planned = planner()(mod)
    annotations = _pipeline_loops(planned)["expert"].annotations
    assert not bool(annotations["tl.sunmmio.pipeline.applied"])
    assert str(annotations["tl.sunmmio.pipeline.fallback_reason"]) == reason


def test_greedy_scale_pipeline_overlaps_input_and_previous_compute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    graph_path = tmp_path / "graph.json"
    monkeypatch.setenv("TL_SUNMMIO_PIPELINE_GRAPH_JSON", str(graph_path))
    kernel = _scale_kernel()
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    with target, tl.transform.PassContext(config=_config("greedy")):
        mod = LowerAndLegalize(tvm.IRModule.from_expr(kernel), target)
        mod = tl.transform.IfStmtBinding()(mod)
        planned = tl.transform.SunmmioPipelinePlanning(debug=True)(mod)
        injected = tl.transform.InjectSunmmioPipeline()(planned)
    _assert_applied(_pipeline_loops(planned)["k"], "greedy")
    assert not _pipeline_loops(injected)

    graph = json.loads(graph_path.read_text())
    input_copy = next(command for command in graph["commands"] if command["hardware"] == 0 and "Input" in command["reads"])
    dma = input_copy["id"]
    slots = set()

    def collect_slot(node):
        if isinstance(node, tvm.tir.BufferLoad) and node.buffer.name in input_copy["writes"]:
            assert tuple(int(size) for size in node.buffer.shape) == (2, 32, 32)
            assert isinstance(node.indices[0], tvm.tir.IntImm)
            slots.add(int(node.indices[0]))

    tvm.tir.stmt_functor.post_order_visit(injected["main"].body, collect_slot)
    assert slots == {0, 1}
    vector = {command["id"] for command in graph["commands"] if command["hardware"] == 2}
    intervals = {}
    for line in (tmp_path / "body.log").read_text().splitlines():
        command, _, start, delay = line.split()
        iteration, command_id = map(int, command.removeprefix("p:").split("-"))
        intervals[iteration, command_id] = (float(start), float(start) + float(delay))
    assert any(
        max(start, dma_span[0]) < min(end, dma_span[1])
        for (iteration, command_id), (start, end) in intervals.items()
        if command_id in vector and (dma_span := intervals.get((iteration + 1, dma))) is not None
    )


def test_scalar_store_waits_for_both_in_flight_dma_writes():
    def body(src, dst):
        return [
            _dma_regions(_region_slice(src, 1, 0, 16), _region_slice(dst, 2, 0, 16), unit="odma0"),
            _dma_regions(_region_slice(src, 1, 16, 16), _region_slice(dst, 2, 16, 16), unit="odma1"),
            tvm.tir.BufferStore(dst, tvm.tir.FloatImm("bfloat16", 1), [0, 0]),
        ]

    script = _apply(_make_module(body)).script()
    assert script.count("T.sunmmio_sync(") == 1
    assert "T.sunmmio_sync(3)" in script


def test_scalar_read_can_share_storage_with_dma_read():
    def body(src, dst):
        result = tvm.tir.decl_buffer((32, 32), "bfloat16", name="result", scope="shared.rsram")
        read = _dma_regions(_region_slice(src, 1, 0, 16), _region_slice(dst, 2, 0, 16))
        scalar = tvm.tir.BufferStore(result, tvm.tir.BufferLoad(src, [0, 0]), [0, 0])
        return tvm.tir.DeclBuffer(result, tvm.tir.SeqStmt([read, scalar]))

    assert "T.sunmmio_sync(" not in _apply(_make_module(body)).script()


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_scalar_read_depends_on_both_disjoint_dma_regions(mode, tmp_path, monkeypatch):
    graph_path = tmp_path / "graph.json"
    env_var = "TL_SUNMMIO_PIPELINE_GRAPH_JSON" if mode == "greedy" else "TL_SUNMMIO_ILP_PROBLEM_JSON"
    monkeypatch.setenv(env_var, str(graph_path))
    planned, injected = _inspect_compile(_scale_kernel(split_input=True), mode)
    _assert_applied(planned["k"], mode)
    assert not injected

    graph = json.loads(graph_path.read_text())
    # The two disjoint input copies precede the scalar read of x[0, 0].
    if mode == "greedy":
        dependencies = {
            (edge["source"], edge["target"]) for edge in graph["edges"] if edge["kind"] == "scalar_storage" and edge["distance"] == 0
        }
    else:
        dependencies = {(src, dst) for src, dst in graph["dep_edges"] if graph["delta"][f"{src},{dst}"] == 0}
    assert {(0, 2), (1, 2)} <= dependencies


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("dma_index", ["source", "destination"])
def test_scalar_index_write_precedes_dma(mode, dma_index, tmp_path, monkeypatch):
    graph_path = tmp_path / "graph.json"
    env_var = "TL_SUNMMIO_PIPELINE_GRAPH_JSON" if mode == "greedy" else "TL_SUNMMIO_ILP_PROBLEM_JSON"
    monkeypatch.setenv(env_var, str(graph_path))
    planned, injected = _inspect_compile(_scale_kernel(dma_index=dma_index), mode)
    _assert_applied(planned["k"], mode, fixed=("idx",))
    assert not injected

    graph = json.loads(graph_path.read_text())
    if mode == "greedy":
        dma = next(
            command
            for command in graph["commands"]
            if ("Input" in command["reads"] if dma_index == "source" else "Normalized" in command["writes"])
        )
        assert "idx" in dma["reads"]
        assert any(
            edge["source"] == 0 and edge["target"] == dma["id"] and edge["buffer"] == "idx" and edge["distance"] == 0
            for edge in graph["edges"]
        )
    else:
        operand = "dma_copy(Input@global->" if dma_index == "source" else "->Normalized@global)"
        dma = next(command_id for command_id, command in graph["commands"].items() if operand in command["name"])
        assert graph["delta"][f"0,{dma}"] == 0


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_scalar_clear_flag_orders_both_mma_stripes(mode, tmp_path, monkeypatch):
    shape = (32, 32)
    placement = T.placement.replicated()
    layout = make_zz_layout(shape)

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        B: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        Flags: T.MeshTensor((4, 256), placement, T.int32, layout=make_row_major((4, 256))),
        C: T.MeshTensor(shape, placement, T.float32, layout=layout),
    ):
        with T.Kernel():
            a = T.alloc_shared(shape, T.bfloat16)
            b = T.alloc_shared(shape, T.bfloat16)
            c = T.alloc_shared(shape, T.float32)
            source = T.alloc_shared((256,), T.int32, scope="shared.rsram")
            flag = T.alloc_shared((256,), T.int32, scope="shared.rsram")
            T.clear(c)
            T.copy(A, a)
            T.copy(B, b)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(Flags[k, :], source)
                flag[0] = source[0]
                T.gemm(a, b, c, clear_accum=flag[0] != 0)
            T.copy(c, C)

    graph_path = tmp_path / "graph.json"
    env_var = "TL_SUNMMIO_PIPELINE_GRAPH_JSON" if mode == "greedy" else "TL_SUNMMIO_ILP_PROBLEM_JSON"
    monkeypatch.setenv(env_var, str(graph_path))
    planned, _ = _inspect_compile(main, mode)
    _assert_applied(planned["k"], mode, fixed=("flag",))
    graph = json.loads(graph_path.read_text())
    commands = graph["commands"]
    if mode == "greedy":
        (store,) = [cmd["id"] for cmd in commands if "flag" in cmd["writes"]]
        stripes = [cmd["id"] for cmd in commands if "flag" in cmd["reads"]]
        edges = {(e["source"], e["target"], e["distance"]) for e in graph["edges"]}
    else:
        (store,) = [int(i) for i, cmd in commands.items() if "BufferStore" in cmd["name"]]
        stripes = [int(i) for i, cmd in commands.items() if "mma_sunmmio" in cmd["name"]]
        edges = {(src, dst, graph["delta"][f"{src},{dst}"]) for src, dst in graph["dep_edges"]}
    assert len(stripes) == 2
    for stripe in stripes:
        assert (store, stripe, 0) in edges
        assert (stripe, store, 1) in edges


def _dma_copies_at_limit(func, limit_values):
    tir = tvm.tir

    def simplify(body):
        return tir.transform.Simplify()(tvm.IRModule.from_expr(func.with_body(body)))["main"].body

    def preserve_region(node):
        # The BufferLoad carrying a region identifies its storage, including
        # the DMA destination used to initialize the runtime limit.
        if isinstance(node, tir.Call) and node.op.same_as(tvm.ir.Op.get("tl.tileop.region")) and node.args[0].buffer.name == "limit":
            return node
        return None

    def specialize_limit(node):
        if isinstance(node, tir.BufferLoad) and node.buffer.name == "limit":
            return tir.const(limit_values[int(node.indices[0])], node.dtype)
        return None

    def unroll_input_copies(node):
        if not any(source.args[0].buffer.name == "Input" for source, _ in _dma_operands(node.body)):
            return None
        assert isinstance(node.min, tir.IntImm) and isinstance(node.extent, tir.IntImm)
        copies = [
            tir.stmt_functor.substitute(node.body, {node.loop_var: tir.const(i, node.loop_var.dtype)})
            for i in range(int(node.min), int(node.min) + int(node.extent))
        ]
        if not copies:
            return tir.Evaluate(0)
        return copies[0] if len(copies) == 1 else tir.SeqStmt(copies)

    body = simplify(tir.stmt_functor.ir_transform(func.body, preserve_region, specialize_limit, ["tir.Call", "tir.BufferLoad"]))
    body = simplify(tir.stmt_functor.ir_transform(body, None, unroll_input_copies, ["tir.For"]))
    return _dma_operands(body)


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_dynamic_pipeline_fetches_only_the_requested_tiles(mode):
    modules = []
    planned, injected = _inspect_compile(_scale_kernel("serial", dynamic=True), mode, inspect_injected=modules.append)
    _assert_applied(planned["k"], mode)
    assert all(str(loop.annotations["tl.sunmmio.pipeline.fallback_reason"]) == "runtime_short_extent" for loop in injected.values())

    for iterations in range(5):
        copies = _dma_copies_at_limit(modules[0]["main"], (iterations - 1,))
        source_rows = [source.args[0].indices[0] for source, _ in copies if source.args[0].buffer.name == "Input"]
        assert all(isinstance(row, tvm.tir.IntImm) for row in source_rows), (iterations, source_rows)
        assert sorted(int(row) for row in source_rows) == [32 * k for k in range(iterations)]


def _mutable_loop_bounds_kernel(dynamic_min):
    shape = (128, 32)
    tile = (32, 32)
    bounds_shape = (256,)
    placement = T.placement.replicated()
    layout = make_zz_layout(shape)

    @T.prim_func
    def main(
        Input: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        Bounds: T.MeshTensor(bounds_shape, placement, T.int32, layout=make_row_major(bounds_shape)),
        Output: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
    ):
        with T.Kernel():
            limit = T.alloc_shared(bounds_shape, T.int32, scope="shared.rsram")
            src = T.alloc_shared(tile, T.bfloat16, scope="shared.rsram")
            dst = T.alloc_shared(tile, T.bfloat16, scope="shared.rsram")
            T.copy(Bounds, limit)
            for k in T.Pipelined(limit[1] if dynamic_min else 0, limit[0], num_stages=2):
                limit[0] = 0
                if dynamic_min:
                    limit[1] = 0
                T.copy(Input[k * 32 : (k + 1) * 32, :], src)
                for i, j in T.Tiles(tile):
                    dst[i, j] = src[i, j] + T.bfloat16(1)
                T.copy(dst, Output[k * 32 : (k + 1) * 32, :])

    return main


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("dynamic_min", [False, True], ids=["extent", "min-and-extent"])
def test_pipeline_snapshots_mutable_loop_bounds(mode, dynamic_min):
    modules = []
    planned, _ = _inspect_compile(_mutable_loop_bounds_kernel(dynamic_min), mode, inspect_injected=modules.append)
    _assert_applied(planned["k"], mode, fixed=("limit",))
    # Discard block region metadata so only executable loads are counted.
    func = tl.transform.LowerOpaqueBlock()(modules[0])["main"]
    tir = tvm.tir
    region_op = tvm.ir.Op.get("tl.tileop.region")

    def count_limit_loads(stmt):
        loads = []

        def skip_limit_descriptor(node):
            # The initial DMA uses a BufferLoad to identify the destination
            # storage. It does not read the value of the loop bound.
            if isinstance(node, tir.Call) and node.op.same_as(region_op) and node.args[0].buffer.name == "limit":
                return node
            return None

        def collect_load(node):
            if isinstance(node, tir.BufferLoad) and node.buffer.name == "limit":
                loads.append(node)

        tir.stmt_functor.ir_transform(stmt, skip_limit_descriptor, collect_load, ["tir.Call", "tir.BufferLoad"])
        return len(loads)

    bound_loads = []

    def collect_binding(node):
        if isinstance(node, tir.LetStmt):
            count = count_limit_loads(tir.Evaluate(node.value))
            if count:
                bound_loads.append(count)

    tir.stmt_functor.post_order_visit(func.body, collect_binding)
    assert len(bound_loads) == (2 if dynamic_min else 1)
    assert count_limit_loads(func.body) == sum(bound_loads)

    for start, stop in [(1, 1), (3, 4), (1, 4)] if dynamic_min else [(0, 0), (0, 1), (0, 4)]:
        copies = _dma_copies_at_limit(func, (stop, start))
        output_rows = [dest.args[0].indices[0] for _, dest in copies if dest.args[0].buffer.name == "Output"]
        assert all(isinstance(row, tir.IntImm) for row in output_rows), (start, stop, output_rows)
        assert sorted(int(row) for row in output_rows) == [32 * k for k in range(start, stop)]


def _remapped_buffers(loop, mode):
    plan = loop.annotations
    if mode == "greedy":
        return list(plan["versioned_buffers"])
    return [*plan["runtime_multiversion_buffers"], *plan["runtime_banked_buffers"]]


def _buffer_access_roots(node):
    roots = set()

    def visit(access):
        if isinstance(access, (tvm.tir.BufferLoad, tvm.tir.BufferStore)):
            roots.add(access.buffer.data)

    tvm.tir.stmt_functor.post_order_visit(node, visit)
    return roots


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize(
    ("tail", "access"),
    [
        ("indirect", "independent"),
        ("indirect", "shared-dma"),
        ("indirect", "shared-binding"),
        ("mutable", "independent"),
        ("mutable", "shared-dma"),
    ],
)
def test_scalar_fallback_preserves_only_isolated_pipeline(mode, tail, access):
    shared_copy = ("input" if mode == "greedy" else "output") if access != "independent" else None
    kernel = _scale_kernel(tail, shared_copy=shared_copy, shared_binding=access == "shared-binding")
    modules = []
    planned, injected = _inspect_compile(kernel, mode, inspect_plan=modules.append)
    _assert_applied(planned["k"], mode)
    fallback_loop = planned["_j"]
    reason = "scalar_control_flow" if tail == "mutable" else "unsupported_scalar_store"
    assert str(fallback_loop.annotations["tl.sunmmio.pipeline.fallback_reason"]) == reason
    assert not bool(fallback_loop.annotations["tl.sunmmio.pipeline.applied"])

    remapped = {buffer.data for buffer in _remapped_buffers(planned["k"], mode)}
    accessed = _buffer_access_roots(fallback_loop)
    if access == "shared-binding":
        binding_reads = set()

        def collect_binding(node):
            if isinstance(node, tvm.tir.LetStmt) and node.var.name == "index":
                binding_reads.update(_buffer_access_roots(node.value))

        tvm.tir.stmt_functor.post_order_visit(modules[0]["main"].body, collect_binding)
        assert binding_reads and remapped.isdisjoint(binding_reads)
        assert remapped.isdisjoint(accessed)
    else:
        assert remapped.isdisjoint(accessed)
        if access == "independent":
            assert remapped
    assert set(injected) == {"_j"}
    assert str(injected["_j"].annotations["tl.sunmmio.pipeline.fallback_reason"]) == reason
    assert tvm.ir.structural_equal(injected["_j"].body, fallback_loop.body, map_free_vars=True)


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("observer", ["binding", "store", "header"])
def test_injector_rejects_versioned_access_added_after_planning(mode, observer):
    modules = []
    planned, _ = _inspect_compile(_scale_kernel("indirect" if observer == "binding" else None), mode, inspect_plan=modules.append)
    buffers = _remapped_buffers(planned["k"], mode)
    assert buffers
    buffer = buffers[0]
    tir = tvm.tir
    destination = []

    def collect_output(node):
        if isinstance(node, tir.BufferStore) and node.buffer.name == "scales":
            destination.append(node.buffer)

    tir.stmt_functor.post_order_visit(planned["k"].body, collect_output)
    loop_var = planned["_j" if observer == "binding" else "k"].loop_var

    def add_observer(node):
        if node.loop_var.same_as(loop_var):
            value = tir.BufferLoad(buffer, [0] * len(buffer.shape))
            if observer == "store":
                out = destination[0]
                return tir.SeqStmt([node, tir.BufferStore(out, tir.Cast(out.dtype, value), [0, 1])])
            if observer == "header":
                return tir.For(
                    node.loop_var,
                    node.min,
                    node.extent + tir.Cast(node.extent.dtype, value),
                    node.kind,
                    node.body,
                    node.thread_binding,
                    node.annotations,
                )
            gate = tir.Var("gate", value.dtype)
            return tir.LetStmt(gate, value, tir.IfThenElse(gate > tir.FloatImm(value.dtype, 0), node, None))
        return None

    # Insert a read after planning so the source really is still versioned.
    func = modules[0]["main"]
    body = tir.stmt_functor.ir_transform(func.body, None, add_observer, ["tir.For"])
    inject = tl.transform.InjectSunmmioPipeline if mode == "greedy" else tl.transform.InjectSunmmioPipelineILP
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    with target, tl.transform.PassContext(config=_config(mode)):
        injected = _pipeline_loops(inject()(tvm.IRModule.from_expr(func.with_body(body))))
    assert set(injected) == ({"k", "_j"} if observer == "binding" else {"k"})
    for loop in injected.values():
        assert str(loop.annotations["tl.sunmmio.pipeline.fallback_reason"]) == "invalid_versioned_access"
        assert str(buffer.name) in str(loop.annotations["tl.sunmmio.pipeline.fallback_detail"])
