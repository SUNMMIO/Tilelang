"""Recursive planning coverage for explicit SunMMIO pipeline nests."""

import json

import pytest
import tilelang as tl
from tilelang import tvm
from tilelang.engine.phase import (
    _has_sunmmio_nested_pipeline_request,
    _lower_sunmmio_after_sync,
    _plan_sunmmio_multilayer_compact_phases,
    _select_sunmmio_multilayer_post_sync_candidate,
    _strip_sunmmio_parent_pipeline_requests,
    get_sunmmio_pipeline_mode,
    should_enable_sunmmio_multilayer_post_sync_selection,
)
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


def _make_multilayer_pipeline(depth, *, include_boundary_commands=True):
    """Build the scheduling shape shared by CK-MoE, QKV, and FFN tiles."""
    assert 2 <= depth <= 4
    extents = [4] * depth
    global_shape = (*extents, 16)
    source = tir.decl_buffer(global_shape, "float32", name="source")
    destination = tir.decl_buffer(global_shape, "float32", name="destination")
    input_tile = tir.decl_buffer((16,), "float32", name="input_tile", scope="shared.rsram")
    output_tile = tir.decl_buffer((16,), "float32", name="output_tile", scope="shared.rsram")
    accumulator = tir.decl_buffer((16,), "float32", name="accumulator", scope="shared.rsram")
    loop_vars = [tir.Var(f"axis_{axis}", "int32") for axis in range(depth)]
    global_indices = [*loop_vars, 0]
    global_extents = [*([1] * depth), 16]

    body = tir.SeqStmt(
        [
            _async_call(
                "tl.dma_copy",
                _region(source, global_indices, 1, global_extents),
                _region(input_tile, [0], 2, [16]),
                0,
            ),
            _async_call(
                "tl.sunmmio_layout_transform",
                _region(input_tile, [0], 1, [16]),
                _region(output_tile, [0], 2, [16]),
            ),
            _async_call(
                "tl.sunmmio_layout_transform",
                _region(accumulator, [0], 1, [16]),
                _region(accumulator, [0], 2, [16]),
            ),
            _async_call(
                "tl.dma_copy",
                _region(output_tile, [0], 1, [16]),
                _region(destination, global_indices, 2, global_extents),
                0,
            ),
        ]
    )
    for nested_level, (loop_var, extent) in enumerate(reversed(list(zip(loop_vars, extents)))):
        body = tir.For(
            loop_var,
            0,
            extent,
            tir.ForKind.SERIAL,
            body,
            annotations={"num_stages": tir.IntImm("int32", 2)},
        )
        if nested_level == 0 and depth > 1 and include_boundary_commands:
            boundary_indices = [*loop_vars[:-1], 0, 0]
            body = tir.SeqStmt(
                [
                    _async_call(
                        "tl.dma_copy",
                        _region(source, boundary_indices, 1, global_extents),
                        _region(accumulator, [0], 2, [16]),
                        0,
                    ),
                    body,
                    _async_call(
                        "tl.dma_copy",
                        _region(accumulator, [0], 1, [16]),
                        _region(destination, boundary_indices, 2, global_extents),
                        0,
                    ),
                ]
            )

    root = tir.Block([], [], [], "root", body, alloc_buffers=[input_tile, output_tile, accumulator])
    func = tir.PrimFunc(
        [source.data, destination.data],
        tir.BlockRealize([], True, root),
        buffer_map={source.data: source, destination.data: destination},
    ).with_attr("global_symbol", "main")
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    mod = tir.transform.BindTarget(target)(tvm.IRModule.from_expr(func))
    with target:
        mod = tl.transform.ResolveSunmmioUnit()(mod)
    return mod, target


def test_child_only_baseline_strips_every_parent_request():
    mod, _ = _make_multilayer_pipeline(3)
    assert _has_sunmmio_nested_pipeline_request(mod)

    stripped = _strip_sunmmio_parent_pipeline_requests(mod)
    requested = []
    serial_parents = []

    def collect(node):
        if not isinstance(node, tir.For):
            return
        if "num_stages" in node.annotations:
            requested.append(node)
        if node.annotations.get("tl.sunmmio.multilayer.child_only_baseline") is not None:
            serial_parents.append(node)

    tir.stmt_functor.post_order_visit(stripped["main"].body, collect)
    assert len(requested) == 1
    assert str(requested[0].loop_var.name) == "axis_2"
    assert len(serial_parents) == 2
    assert not _has_sunmmio_nested_pipeline_request(stripped)


def test_post_sync_selector_runs_on_real_nested_pipeline():
    mod, target = _make_multilayer_pipeline(2)
    with target:
        selected = _select_sunmmio_multilayer_post_sync_candidate(mod)
        lowered = _lower_sunmmio_after_sync(selected)

    selections = {
        str(func.attrs["tl.sunmmio.multilayer.selected_candidate"])
        for func in selected.functions.values()
        if isinstance(func, tir.PrimFunc) and func.attrs is not None and "tl.sunmmio.multilayer.selected_candidate" in func.attrs
    }
    assert selections in ({"multilayer"}, {"child_only"})
    comparisons = {
        str(func.attrs["tl.sunmmio.multilayer.post_sync_comparison"])
        for func in selected.functions.values()
        if isinstance(func, tir.PrimFunc) and func.attrs is not None and "tl.sunmmio.multilayer.post_sync_comparison" in func.attrs
    }
    assert comparisons <= {
        "multilayer_better",
        "equal",
        "child_only_better",
        "incomparable",
    }
    assert comparisons
    remaining_requests = []
    for func in selected.functions.values():
        if isinstance(func, tir.PrimFunc):
            tir.stmt_functor.post_order_visit(
                func.body,
                lambda node: remaining_requests.append(node) if isinstance(node, tir.For) and "num_stages" in node.annotations else None,
            )
    assert not remaining_requests
    assert any(isinstance(func, tir.PrimFunc) for func in lowered.functions.values())


def _make_resource_saturated_multilayer_pipeline(outer_extent=4):
    """Build a nested pipeline whose only resource is occupied for all of M."""
    source = tir.decl_buffer((outer_extent, 4, 16), "float32", name="source")
    scratch = tir.decl_buffer((16,), "float32", name="scratch", scope="shared.rsram")
    outer_var = tir.Var("outer", "int32")
    inner_var = tir.Var("inner", "int32")
    copy = _async_call(
        "tl.dma_copy",
        _region(source, [outer_var, inner_var, 0], 1, [1, 1, 16]),
        _region(scratch, [0], 2, [16]),
        0,
    )
    inner = tir.For(
        inner_var,
        0,
        4,
        tir.ForKind.SERIAL,
        copy,
        annotations={"num_stages": tir.IntImm("int32", 2)},
    )
    outer = tir.For(
        outer_var,
        0,
        outer_extent,
        tir.ForKind.SERIAL,
        inner,
        annotations={"num_stages": tir.IntImm("int32", 2)},
    )
    root = tir.Block([], [], [], "root", outer, alloc_buffers=[scratch])
    func = tir.PrimFunc(
        [source.data],
        tir.BlockRealize([], True, root),
        buffer_map={source.data: source},
    ).with_attr("global_symbol", "main")
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    mod = tir.transform.BindTarget(target)(tvm.IRModule.from_expr(func))
    with target:
        mod = tl.transform.ResolveSunmmioUnit()(mod)
    return mod, target


def _make_sibling_multilayer_pipeline():
    """Build one parent with two direct, independent child pipelines."""
    shape = (4, 4, 16)
    source_a = tir.decl_buffer(shape, "float32", name="source_a")
    source_b = tir.decl_buffer(shape, "float32", name="source_b")
    destination_a = tir.decl_buffer(shape, "float32", name="destination_a")
    destination_b = tir.decl_buffer(shape, "float32", name="destination_b")
    input_a = tir.decl_buffer((16,), "float32", name="input_a", scope="shared.rsram")
    output_a = tir.decl_buffer((16,), "float32", name="output_a", scope="shared.rsram")
    input_b = tir.decl_buffer((16,), "float32", name="input_b", scope="shared.rsram")
    output_b = tir.decl_buffer((16,), "float32", name="output_b", scope="shared.rsram")
    outer_var = tir.Var("outer", "int32")

    def make_child(name, inner_var, source, destination, input_tile, output_tile):
        indices = [outer_var, inner_var, 0]
        body = tir.SeqStmt(
            [
                _async_call(
                    "tl.dma_copy",
                    _region(source, indices, 1, [1, 1, 16]),
                    _region(input_tile, [0], 2, [16]),
                    0,
                ),
                _async_call(
                    "tl.sunmmio_layout_transform",
                    _region(input_tile, [0], 1, [16]),
                    _region(output_tile, [0], 2, [16]),
                ),
                _async_call(
                    "tl.dma_copy",
                    _region(output_tile, [0], 1, [16]),
                    _region(destination, indices, 2, [1, 1, 16]),
                    0,
                ),
            ]
        )
        return tir.For(
            inner_var,
            0,
            4,
            tir.ForKind.SERIAL,
            body,
            annotations={
                "num_stages": tir.IntImm("int32", 2),
                "showcase.branch": name,
            },
        )

    child_a = make_child(
        "a",
        tir.Var("inner_a", "int32"),
        source_a,
        destination_a,
        input_a,
        output_a,
    )
    child_b = make_child(
        "b",
        tir.Var("inner_b", "int32"),
        source_b,
        destination_b,
        input_b,
        output_b,
    )
    outer = tir.For(
        outer_var,
        0,
        4,
        tir.ForKind.SERIAL,
        tir.SeqStmt([child_a, child_b]),
        annotations={"num_stages": tir.IntImm("int32", 2)},
    )
    root = tir.Block(
        [],
        [],
        [],
        "root",
        outer,
        alloc_buffers=[input_a, output_a, input_b, output_b],
    )
    buffers = [source_a, source_b, destination_a, destination_b]
    func = tir.PrimFunc(
        [buffer.data for buffer in buffers],
        tir.BlockRealize([], True, root),
        buffer_map={buffer.data: buffer for buffer in buffers},
    ).with_attr("global_symbol", "main")
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    mod = tir.transform.BindTarget(target)(tvm.IRModule.from_expr(func))
    with target:
        mod = tl.transform.ResolveSunmmioUnit()(mod)
    return mod, target


def _make_cross_resource_multilayer_pipeline():
    """Build a nest where the parent can overlap DMA and layout resources."""
    source = tir.decl_buffer((4, 4, 16), "float32", name="source")
    dma_tile = tir.decl_buffer((16,), "float32", name="dma_tile", scope="shared.rsram")
    layout_destination = tir.decl_buffer((16,), "float32", name="layout_destination", scope="shared.rsram")
    outer_var = tir.Var("outer", "int32")
    inner_var = tir.Var("inner", "int32")
    inner = tir.For(
        inner_var,
        0,
        4,
        tir.ForKind.SERIAL,
        _async_call(
            "tl.dma_copy",
            _region(source, [outer_var, inner_var, 0], 1, [1, 1, 16]),
            _region(dma_tile, [0], 2, [16]),
            0,
        ),
        annotations={"num_stages": tir.IntImm("int32", 2)},
    )
    parent_layout = _async_call(
        "tl.sunmmio_layout_transform",
        _region(dma_tile, [0], 1, [16]),
        _region(layout_destination, [0], 2, [16]),
    )
    outer = tir.For(
        outer_var,
        0,
        4,
        tir.ForKind.SERIAL,
        tir.SeqStmt([inner, parent_layout]),
        annotations={"num_stages": tir.IntImm("int32", 2)},
    )
    root = tir.Block(
        [],
        [],
        [],
        "root",
        outer,
        alloc_buffers=[dma_tile, layout_destination],
    )
    func = tir.PrimFunc(
        [source.data],
        tir.BlockRealize([], True, root),
        buffer_map={source.data: source},
    ).with_attr("global_symbol", "main")
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    mod = tir.transform.BindTarget(target)(tvm.IRModule.from_expr(func))
    with target:
        mod = tl.transform.ResolveSunmmioUnit()(mod)
    return mod, target


def _make_mixed_control_multilayer_pipeline(mixed_extent=2, include_child=True):
    """Build a parent with a child pipeline and a static DMA/vector loop."""
    source = tir.decl_buffer((4, 4, mixed_extent, 16), "float32", name="source")
    destination = tir.decl_buffer((4, mixed_extent, 16), "float32", name="destination")
    child_tile = tir.decl_buffer((16,), "float32", name="child_tile", scope="shared.rsram")
    vector_input = tir.decl_buffer((16,), "float32", name="vector_input", scope="shared.rsram")
    vector_output = tir.decl_buffer((16,), "float32", name="vector_output", scope="shared.rsram")
    outer_var = tir.Var("outer", "int32")
    inner_var = tir.Var("inner", "int32")
    phase_var = tir.Var("phase", "int32")
    lane_var = tir.Var("lane", "int32")

    inner = tir.For(
        inner_var,
        0,
        4,
        tir.ForKind.SERIAL,
        _async_call(
            "tl.dma_copy",
            _region(
                source,
                [outer_var, inner_var, 0, 0],
                1,
                [1, 1, 1, 16],
            ),
            _region(child_tile, [0], 2, [16]),
            0,
        ),
        annotations={"num_stages": tir.IntImm("int32", 2)},
    )
    vector = tir.For(
        lane_var,
        0,
        16,
        tir.ForKind.SERIAL,
        tir.BufferStore(
            vector_output,
            tir.BufferLoad(vector_input, [lane_var]) + 1.0,
            [lane_var],
        ),
        annotations={"tile.scope_entry": tir.IntImm("int32", 1)},
    )
    mixed_phase = tir.For(
        phase_var,
        0,
        mixed_extent,
        tir.ForKind.SERIAL,
        tir.SeqStmt(
            [
                _async_call(
                    "tl.dma_copy",
                    _region(
                        source,
                        [outer_var, 0, phase_var, 0],
                        1,
                        [1, 1, 1, 16],
                    ),
                    _region(vector_input, [0], 2, [16]),
                    0,
                ),
                vector,
                _async_call(
                    "tl.dma_copy",
                    _region(vector_output, [0], 1, [16]),
                    _region(
                        destination,
                        [outer_var, phase_var, 0],
                        2,
                        [1, 1, 16],
                    ),
                    0,
                ),
            ]
        ),
    )
    outer = tir.For(
        outer_var,
        0,
        4,
        tir.ForKind.SERIAL,
        tir.SeqStmt([inner, mixed_phase]) if include_child else mixed_phase,
        annotations={"num_stages": tir.IntImm("int32", 2)},
    )
    root = tir.Block(
        [],
        [],
        [],
        "root",
        outer,
        alloc_buffers=[child_tile, vector_input, vector_output],
    )
    func = tir.PrimFunc(
        [source.data, destination.data],
        tir.BlockRealize([], True, root),
        buffer_map={
            source.data: source,
            destination.data: destination,
        },
    ).with_attr("global_symbol", "main")
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    mod = tir.transform.BindTarget(target)(tvm.IRModule.from_expr(func))
    with target:
        mod = tl.transform.ResolveSunmmioUnit()(mod)
    return mod, target


def _planned_loops(stmt):
    loops = []

    def visit(node):
        if isinstance(node, tir.For) and node.annotations and "tl.sunmmio.pipeline.requested" in node.annotations:
            loops.append(node)

    tir.stmt_functor.post_order_visit(stmt, visit)
    return loops


@pytest.mark.parametrize("depth", [2, 3], ids=["qkv_ffn_2level", "ck_moe_3level"])
def test_multilayer_planner_summarizes_children_before_parents(depth):
    mod, target = _make_multilayer_pipeline(depth)
    with target, tvm.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False}):
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)

    loops = _planned_loops(planned["main"].body)
    assert len(loops) == depth
    assert sorted(int(loop.annotations["tl.sunmmio.pipeline.nested_depth"]) for loop in loops) == list(range(1, depth + 1))
    for loop in loops:
        annotations = loop.annotations
        assert bool(annotations["tl.sunmmio.pipeline.applied"])
        assert str(annotations["tl.sunmmio.pipeline.mode"]) == "multilayer_ilp"
        makespan = int(annotations["tl.sunmmio.pipeline.summary_raw_makespan"])
        template_makespan = int(annotations["tl.sunmmio.pipeline.summary_raw_template_makespan"])
        ii = int(annotations["tl.sunmmio.pipeline.summary_raw_ii"])
        logical_extent = int(annotations["tl.sunmmio.pipeline.summary_logical_extent"])
        assert makespan > 0
        assert template_makespan > 0
        assert ii > 0
        assert logical_extent == 4
        assert makespan == template_makespan + (logical_extent - 1) * ii
        assert bool(annotations["tl.sunmmio.pipeline.summary_finite_horizon"])
        assert annotations["tl.sunmmio.pipeline.summary_resources"]
        assert bool(annotations["tl.sunmmio.pipeline.summary_observed"])
        assert str(annotations["tl.sunmmio.pipeline.summary_model_version"]) == "finite_horizon_resource_windows_data_frontiers"
        assert "tl.sunmmio.pipeline.summary_resource_windows_raw" in annotations
        assert "tl.sunmmio.pipeline.summary_buffer_frontiers_raw" in annotations
    assert any(bool(loop.annotations["tl.sunmmio.pipeline.summary_data_frontiers_applied"]) for loop in loops)


def test_nested_summary_exposes_complete_inner_horizon_to_parent():
    mod, target = _make_resource_saturated_multilayer_pipeline()
    with target, tvm.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False}):
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)

    loops_by_depth = {int(loop.annotations["tl.sunmmio.pipeline.nested_depth"]): loop for loop in _planned_loops(planned["main"].body)}
    inner = loops_by_depth[1]
    outer = loops_by_depth[2]
    inner_annotations = inner.annotations
    outer_annotations = outer.annotations

    inner_template = int(inner_annotations["tl.sunmmio.pipeline.summary_raw_template_makespan"])
    inner_ii = int(inner_annotations["tl.sunmmio.pipeline.summary_raw_ii"])
    inner_span = int(inner_annotations["tl.sunmmio.pipeline.summary_raw_makespan"])
    assert inner_span == inner_template + 3 * inner_ii

    resource_windows = inner_annotations["tl.sunmmio.pipeline.summary_resource_windows_raw"]
    assert max(int(window[2]) for window in resource_windows) == inner_span

    # The parent contains only the child command, so its one-iteration
    # template must use the child's complete finite-horizon latency.
    assert int(outer_annotations["tl.sunmmio.pipeline.summary_raw_template_makespan"]) == inner_span


@pytest.mark.parametrize("depth", [2, 3], ids=["two_level", "three_level"])
def test_multilayer_planning_exposes_compact_child_phases_to_parent(depth):
    mod, target = _make_multilayer_pipeline(depth)
    with target, tvm.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False}):
        planned = _plan_sunmmio_multilayer_compact_phases(mod)
        injected = tl.transform.InjectSunmmioPipelineILP()(planned)

    loops = _planned_loops(planned["main"].body)
    assert len(loops) == 1
    outer = loops[0]
    annotations = outer.annotations
    assert bool(annotations["tl.sunmmio.pipeline.child_phases_exposed"])
    assert not bool(annotations["tl.sunmmio.pipeline.parent_consumed_child_summary"])
    assert str(annotations["tl.sunmmio.pipeline.child_phase_representation"]) == "compact_finite_horizon_phase_dag"
    assert int(annotations["tl.sunmmio.pipeline.compact_child_group_count"]) == 1
    assert int(annotations["tl.sunmmio.pipeline.compact_child_phase_count"]) <= 3
    assert int(annotations["tl.sunmmio.pipeline.nested_depth"]) == depth
    assert int(annotations["prologue_duration"]) == int(annotations["epilogue_duration"])
    assert int(annotations["prologue_duration"]) == (int(annotations["stage_count"]) - 1) * int(annotations["ii"])

    # The child remains executable, but only its finite-horizon phase DAG is
    # parent-visible.  There is no atomic child loop and no per-iteration leaf
    # expansion: each nesting boundary contributes at most
    # prologue/body/epilogue.  At depth three the already-compact grandchild
    # phases can occur inside each of the direct child's three phases, so the
    # total materialized-block bound is phase-count based, not a flat three.
    atomic_children = []
    compact_phases = []

    def collect_atomic_child(node):
        if (
            isinstance(node, tir.For)
            and not node.same_as(outer)
            and node.annotations
            and "tl.sunmmio.pipeline.summary_raw_makespan" in node.annotations
        ):
            atomic_children.append(node)
        if (
            isinstance(node, tir.BlockRealize)
            and node.block.annotations
            and "tl.sunmmio.pipeline.compact_child_phase" in node.block.annotations
        ):
            compact_phases.append(node)

    tir.stmt_functor.post_order_visit(outer.body, collect_atomic_child)
    assert not atomic_children
    assert 1 <= len(compact_phases) <= 3 ** (depth - 1)
    exposed_leaf_event_count = sum(
        int(phase.block.annotations["tl.sunmmio.pipeline.compact_phase_event_count"]) for phase in compact_phases
    )
    assert exposed_leaf_event_count > len(compact_phases)
    assert int(annotations["tl.sunmmio.pipeline.parent_command_count"]) < exposed_leaf_event_count
    assert {str(phase.block.annotations["tl.sunmmio.pipeline.compact_phase_kind"]) for phase in compact_phases}.issubset(
        {"prologue", "body", "epilogue"}
    )
    assert not _planned_loops(injected["main"].body)


def test_multilayer_supports_two_direct_sibling_pipelines():
    mod, target = _make_sibling_multilayer_pipeline()
    with target, tvm.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False}):
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)
        injected = tl.transform.InjectSunmmioPipelineILP()(planned)

    loops = _planned_loops(planned["main"].body)
    children = [loop for loop in loops if int(loop.annotations["tl.sunmmio.pipeline.nested_depth"]) == 1]
    parents = [loop for loop in loops if int(loop.annotations["tl.sunmmio.pipeline.nested_depth"]) == 2]
    assert len(children) == 2
    assert len(parents) == 1
    assert {str(loop.annotations["showcase.branch"]) for loop in children} == {
        "a",
        "b",
    }
    for child in children:
        annotations = child.annotations
        assert bool(annotations["tl.sunmmio.pipeline.applied"])
        assert bool(annotations["tl.sunmmio.pipeline.summary_finite_horizon"])
        assert int(annotations["tl.sunmmio.pipeline.summary_logical_extent"]) == 4
        assert annotations["tl.sunmmio.pipeline.summary_resource_windows_raw"]

    parent = parents[0]
    assert bool(parent.annotations["tl.sunmmio.pipeline.applied"])
    parent_body = parent.body
    if isinstance(parent_body, tir.BlockRealize):
        parent_body = parent_body.block.body
    assert isinstance(parent_body, tir.SeqStmt)
    assert (
        sum(isinstance(stmt, tir.For) and "tl.sunmmio.pipeline.summary_raw_makespan" in stmt.annotations for stmt in parent_body.seq) == 2
    )

    injected_script = injected.script(show_meta=True)
    assert not _planned_loops(injected["main"].body)
    assert '"tl.sunmmio.pipeline.fallback_reason"' not in injected_script
    assert injected_script.count("T.dma_copy") >= 4


def test_compact_parent_keeps_two_sibling_children_bounded():
    mod, target = _make_sibling_multilayer_pipeline()
    with target, tvm.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False}):
        planned = _plan_sunmmio_multilayer_compact_phases(mod)

    loops = _planned_loops(planned["main"].body)
    assert len(loops) == 1
    parent = loops[0]
    annotations = parent.annotations
    assert int(annotations["tl.sunmmio.pipeline.compact_child_group_count"]) == 2
    assert int(annotations["tl.sunmmio.pipeline.compact_child_phase_count"]) <= 6

    phases = []

    def collect(node):
        if (
            isinstance(node, tir.BlockRealize)
            and node.block.annotations
            and "tl.sunmmio.pipeline.compact_child_phase" in node.block.annotations
        ):
            phases.append(node)

    tir.stmt_functor.post_order_visit(parent.body, collect)
    assert 2 <= len(phases) <= 6
    assert len({str(phase.block.annotations["tl.sunmmio.pipeline.compact_phase_group"]) for phase in phases}) == 2
    assert int(annotations["tl.sunmmio.pipeline.parent_command_count"]) < sum(
        int(phase.block.annotations["tl.sunmmio.pipeline.compact_phase_event_count"]) for phase in phases
    )


@pytest.mark.parametrize("depth", [2, 3], ids=["two_level", "three_level"])
def test_multilayer_injector_expands_every_planned_level(depth):
    mod, target = _make_multilayer_pipeline(depth)
    with target, tvm.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False}):
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)
        injected = tl.transform.InjectSunmmioPipelineILP()(planned)

    script = injected.script(show_meta=True)
    assert '"tl.sunmmio.pipeline.fallback_reason"' not in script
    assert not _planned_loops(injected["main"].body)
    assert script.count("T.call_extern") == 0
    assert script.count("T.dma_copy") >= 2


def test_multilayer_planner_rejects_more_than_three_levels_atomically():
    mod, target = _make_multilayer_pipeline(4)
    with target:
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)

    outer = planned["main"].body.block.body
    assert isinstance(outer, tir.For)
    assert not bool(outer.annotations["tl.sunmmio.pipeline.applied"])
    assert str(outer.annotations["tl.sunmmio.pipeline.fallback_reason"]) == "nested_depth_unsupported"


def test_multilayer_profitability_guard_preserves_child_when_parent_has_no_gain():
    mod, target = _make_resource_saturated_multilayer_pipeline()
    with target:
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)

    loops = _planned_loops(planned["main"].body)
    assert len(loops) == 2
    fallback = [loop for loop in loops if not bool(loop.annotations["tl.sunmmio.pipeline.applied"])]
    applied = [loop for loop in loops if bool(loop.annotations["tl.sunmmio.pipeline.applied"])]
    assert len(fallback) == 1
    assert len(applied) == 1
    assert str(fallback[0].annotations["tl.sunmmio.pipeline.fallback_reason"]) == "finite_horizon_unprofitable"
    assert str(fallback[0].annotations["tl.sunmmio.pipeline.fallback_stage"]) == "profitability"
    assert int(applied[0].annotations["tl.sunmmio.pipeline.nested_depth"]) == 1


def test_multilayer_profitability_fallback_survives_inject_validation():
    mod, target = _make_resource_saturated_multilayer_pipeline()
    with target:
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)
        injected = tl.transform.InjectSunmmioPipelineILP()(planned)

    loops = _planned_loops(injected["main"].body)
    assert len(loops) == 1
    assert not bool(loops[0].annotations["tl.sunmmio.pipeline.applied"])
    assert str(loops[0].annotations["tl.sunmmio.pipeline.fallback_reason"]) == "finite_horizon_unprofitable"
    script = injected.script(show_meta=True)
    assert "candidate_fallback" not in script
    assert script.count("T.dma_copy") == 1


@pytest.mark.parametrize(
    "outer_extent, expected_reason",
    [
        (1, "short_extent_unsupported"),
        (4, "finite_horizon_unprofitable"),
    ],
)
def test_compact_parent_fallback_rolls_back_to_executable_child_only_plan(outer_extent, expected_reason):
    mod, target = _make_resource_saturated_multilayer_pipeline(outer_extent)
    with target:
        planned = _plan_sunmmio_multilayer_compact_phases(mod)

    loops = _planned_loops(planned["main"].body)
    applied = [loop for loop in loops if bool(loop.annotations["tl.sunmmio.pipeline.applied"])]
    assert len(applied) == 1
    rollback = []
    tir.stmt_functor.post_order_visit(
        planned["main"].body,
        lambda node: (
            rollback.append(node)
            if isinstance(node, tir.For) and node.annotations and "tl.sunmmio.multilayer.transaction_rollback" in node.annotations
            else None
        ),
    )
    assert len(rollback) == 1
    assert str(rollback[0].annotations["tl.sunmmio.multilayer.rollback_reason"]) == expected_reason

    compact_phases = []
    tir.stmt_functor.post_order_visit(
        planned["main"].body,
        lambda node: (
            compact_phases.append(node)
            if isinstance(node, tir.BlockRealize)
            and node.block.annotations
            and "tl.sunmmio.pipeline.compact_child_phase" in node.block.annotations
            else None
        ),
    )
    assert not compact_phases

    injected = tl.transform.InjectSunmmioPipelineILP()(planned)
    assert not _planned_loops(injected["main"].body)
    assert injected.script(show_meta=False).count("T.dma_copy") == 1


def test_multilayer_profitability_uses_raw_cycle_model_without_magic_thresholds():
    mod, target = _make_cross_resource_multilayer_pipeline()
    with target:
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)

    applied = [
        loop
        for loop in _planned_loops(planned["main"].body)
        if bool(loop.annotations["tl.sunmmio.pipeline.applied"]) and "tl.sunmmio.pipeline.profitability_model" in loop.annotations
    ]
    assert applied
    for loop in applied:
        annotations = loop.annotations
        assert str(annotations["tl.sunmmio.pipeline.profitability_model"]) == "finite_horizon_pre_sync"
        assert str(annotations["tl.sunmmio.pipeline.profitability_scope"]) == "pre_sync_ideal"
        assert int(annotations["tl.sunmmio.pipeline.profitability_raw_scale"]) >= 1
        assert int(annotations["tl.sunmmio.pipeline.profitability_candidate_cycles"]) < int(
            annotations["tl.sunmmio.pipeline.profitability_baseline_cycles"]
        )
        assert "tl.sunmmio.pipeline.profitability_required_gain" not in annotations


def test_multilayer_expands_static_mixed_hardware_control_loop():
    mod, target = _make_mixed_control_multilayer_pipeline()
    with target, tvm.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False}):
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)
        injected = tl.transform.InjectSunmmioPipelineILP()(planned)

    loops = {int(loop.annotations["tl.sunmmio.pipeline.nested_depth"]): loop for loop in _planned_loops(planned["main"].body)}
    assert set(loops) == {1, 2}
    outer = loops[2]
    assert bool(outer.annotations["tl.sunmmio.pipeline.applied"])
    assert int(outer.annotations["tl.sunmmio.pipeline.expanded_mixed_control_loops"]) == 1
    assert "for phase" not in planned.script(show_meta=False)
    assert not _planned_loops(injected["main"].body)
    assert "tl.sunmmio.pipeline.fallback_reason" not in injected.script(show_meta=True)


def test_multilayer_leaf_expands_static_mixed_hardware_control_loop():
    mod, target = _make_mixed_control_multilayer_pipeline(include_child=False)
    with target, tvm.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False}):
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)
        injected = tl.transform.InjectSunmmioPipelineILP()(planned)

    loops = _planned_loops(planned["main"].body)
    assert len(loops) == 1
    assert bool(loops[0].annotations["tl.sunmmio.pipeline.applied"])
    assert int(loops[0].annotations["tl.sunmmio.pipeline.expanded_mixed_control_loops"]) == 1
    assert "for phase" not in planned.script(show_meta=False)
    assert not _planned_loops(injected["main"].body)
    assert "tl.sunmmio.pipeline.fallback_reason" not in injected.script(show_meta=True)


@pytest.mark.parametrize("model_blocking_issue", [False, True])
def test_fast_scheduler_and_verifier_share_vc_blocking_issue_model(tmp_path, monkeypatch, model_blocking_issue):
    mod, target = _make_mixed_control_multilayer_pipeline()
    solution_path = tmp_path / "solution.json"
    monkeypatch.setenv("TL_SUNMMIO_ILP_SOLUTION_JSON", str(solution_path))
    monkeypatch.setenv("TL_SUNMMIO_ILP_FAST_VERIFIED_SCHEDULER", "1")
    with (
        target,
        tvm.transform.PassContext(
            config={
                tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False,
                tl.PassConfigKey.TL_SUNMMIO_ILP_MODEL_VC_BLOCKING_ISSUE: (model_blocking_issue),
            }
        ),
    ):
        tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)

    solution = json.loads(solution_path.read_text(encoding="utf-8"))
    assert solution["fast_verified_schedule"]
    assert solution["vc_blocking_issue_modeled"] is model_blocking_issue
    assert int(solution["vc_blocking_issue_constraints"]) == (int(solution["ii"]) if model_blocking_issue else 0)
    assert solution["verify"]["ok"]
    assert solution["verify"]["vc_blocking_issue_ok"]


def test_multilayer_mixed_control_expansion_limit_falls_back():
    mod, target = _make_mixed_control_multilayer_pipeline(mixed_extent=65)
    with target, tvm.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False}):
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(mod)

    loops = _planned_loops(planned["main"].body)
    parent = next(loop for loop in loops if not bool(loop.annotations["tl.sunmmio.pipeline.applied"]))
    assert str(parent.annotations["tl.sunmmio.pipeline.fallback_reason"]) == "mixed_hardware_control_loop_unsupported"
    assert str(parent.annotations["tl.sunmmio.pipeline.fallback_detail"]) == "mixed_hardware_loop_extent_unsupported"


def test_multilayer_pipeline_mode_is_public():
    with tvm.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_PIPELINE_MODE: "multilayer_ilp"}):
        assert get_sunmmio_pipeline_mode() == "multilayer_ilp"


def test_multilayer_post_sync_selection_defaults_on_with_explicit_opt_out():
    with tvm.transform.PassContext():
        assert should_enable_sunmmio_multilayer_post_sync_selection()
    with tvm.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_POST_SYNC_SELECTION: False}):
        assert not should_enable_sunmmio_multilayer_post_sync_selection()
