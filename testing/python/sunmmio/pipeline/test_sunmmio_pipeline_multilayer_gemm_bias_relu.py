"""End-to-end planning proof for the nested GEMM+bias+ReLU sample."""

import tilelang as tl
import tilelang.language as T
from tilelang import tvm
from tilelang.engine.phase import (
    LowerAndLegalizeSunmmio,
    _infer_sunmmio_noalias,
    _plan_sunmmio_multilayer_compact_phases,
)
from tilelang.layout import make_aligned_row_major, make_zz_layout, make_zzn_layout
from tilelang.utils.target import SUNMMIO_TARGET_DESC
from tvm import tir


def _gemm_bias_relu(m=128, n=4096, k=4096, overwrite=False):
    block_m, block_n, block_k = 32, 256, 256
    placement = T.placement.full_shard(0, 1)

    @T.prim_func
    def main(
        A: T.MeshTensor((m, k), placement, T.bfloat16, layout=make_zz_layout((m, k))),
        B: T.MeshTensor(
            (k, n),
            placement,
            T.bfloat16,
            layout=make_zzn_layout((k, n), (0, 1), (32, 32), (8, 8)),
        ),
        Bias: T.MeshTensor(
            (n,),
            T.placement.col_shard(0),
            T.bfloat16,
            layout=make_aligned_row_major((n,), T.bfloat16),
        ),
        C: T.MeshTensor((m, n), placement, T.bfloat16, layout=make_zz_layout((m, n))),
    ):
        with T.Kernel(T.mesh_ncores()):
            a = T.alloc_shared((block_m, block_k * T.mesh_ncols()), T.bfloat16)
            b = T.alloc_shared((block_k * T.mesh_nrows(), block_n), T.bfloat16)
            acc = T.alloc_shared((block_m, block_n), T.float32, scope="shared.rsram")
            out = T.alloc_shared((block_m, block_n), T.bfloat16, scope="shared.rsram")
            bias = T.alloc_shared((block_n,), T.bfloat16, scope="shared.rsram")
            for mi in T.serial(A.local_shape[0] // block_m):
                for ni in T.Pipelined(C.local_shape[1] // block_n, num_stages=2):
                    T.copy(Bias[ni * block_n : (ni + 1) * block_n], bias)
                    if not overwrite:
                        T.clear(acc)
                    for ki in T.Pipelined(A.local_shape[1] // block_k, num_stages=2):
                        T.comm.all_gather(
                            A[
                                mi * block_m : (mi + 1) * block_m,
                                ki * block_k : (ki + 1) * block_k,
                            ],
                            a,
                            direction="horizontal",
                            axis=1,
                        )
                        T.comm.all_gather(
                            B[
                                ki * block_k : (ki + 1) * block_k,
                                ni * block_n : (ni + 1) * block_n,
                            ],
                            b,
                            direction="vertical",
                            axis=0,
                        )
                        if overwrite:
                            T.gemm(a, b, acc, clear_accum=ki == 0)
                        else:
                            T.gemm(a, b, acc)
                    for i, j in T.Tiles((block_m, block_n), parallel=True):
                        out[i, j] = T.Cast(
                            T.bfloat16,
                            T.max(
                                acc[i, j] + T.Cast(T.float32, bias[j]),
                                0.0,
                            ),
                        )
                    T.copy(
                        out,
                        C[
                            mi * block_m : (mi + 1) * block_m,
                            ni * block_n : (ni + 1) * block_n,
                        ],
                    )

    return main


def _lower_before_planning(func, target):
    with target:
        mod = LowerAndLegalizeSunmmio(tvm.IRModule.from_expr(func), target)
        mod = _infer_sunmmio_noalias(mod)
        return tl.transform.IfStmtBinding()(mod)


def _planned_loops(stmt):
    loops = []

    def visit(node):
        if isinstance(node, tir.For) and node.annotations and "tl.sunmmio.pipeline.requested" in node.annotations:
            loops.append(node)

    tir.stmt_functor.post_order_visit(stmt, visit)
    return loops


def _strings(values):
    return [str(value) for value in values]


def test_gemm_bias_relu_exposes_complete_child_horizon_and_fuses_epilogue():
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    preplanning = _lower_before_planning(_gemm_bias_relu(), target)
    with (
        target,
        tvm.transform.PassContext(
            opt_level=3,
            config={tl.PassConfigKey.TL_SUNMMIO_FASTER: 122},
        ),
    ):
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(preplanning)
        injected = tl.transform.InjectSunmmioPipelineILP()(planned)

    loops = {int(loop.annotations["tl.sunmmio.pipeline.nested_depth"]): loop for loop in _planned_loops(planned["main"].body)}
    assert set(loops) == {1, 2}
    inner = loops[1].annotations
    outer = loops[2].annotations

    assert bool(inner["tl.sunmmio.pipeline.summary_finite_horizon"])
    assert bool(inner["tl.sunmmio.pipeline.summary_observed"])
    inner_template = int(inner["tl.sunmmio.pipeline.summary_raw_template_makespan"])
    inner_ii = int(inner["tl.sunmmio.pipeline.summary_raw_ii"])
    inner_extent = int(inner["tl.sunmmio.pipeline.summary_logical_extent"])
    inner_span = int(inner["tl.sunmmio.pipeline.summary_raw_makespan"])
    assert (inner_template, inner_ii, inner_extent, inner_span) == (
        2196,
        1464,
        4,
        6588,
    )
    assert inner_span == inner_template + (inner_extent - 1) * inner_ii
    assert max(int(window[2]) for window in inner["tl.sunmmio.pipeline.summary_resource_windows_raw"]) == inner_span
    assert _strings(inner["prologue_orders"]) == [
        "0-0",
        "0-1",
        "0-2",
        "0-4",
        "0-3",
    ]
    assert _strings(inner["body_orders"]) == [
        "1-0",
        "0-5",
        "1-1",
        "1-2",
        "1-4",
        "1-3",
    ]
    assert _strings(inner["epilogue_orders"]) == ["1-5"]

    assert bool(outer["tl.sunmmio.pipeline.summary_applied"])
    assert bool(outer["tl.sunmmio.pipeline.summary_data_frontiers_applied"])
    outer_scale = int(outer["tl.sunmmio.pipeline.summary_latency_gcd"]) * int(outer["tl.sunmmio.pipeline.summary_solver_scale"])
    outer_template = int(outer["tl.sunmmio.pipeline.summary_raw_template_makespan"])
    starts = [int(value) for value in outer["tl.sunmmio.pipeline.command_start_times"]]
    outer_ii = int(outer["ii"])

    # Commands are bias, clear, child, Vector epilogue, and output store.
    # Command 2 is the complete child pipeline. The parent template must cover
    # its fill, all four ki iterations, and its final drain.
    assert starts[2] * outer_scale + inner_span <= outer_template

    # In steady state the next ni prefix is issued before the previous ni
    # Vector epilogue and output store.
    assert _strings(outer["prologue_orders"]) == ["0-0", "0-1", "0-2"]
    assert _strings(outer["body_orders"]) == [
        "1-0",
        "1-1",
        "1-2",
        "0-3",
        "0-4",
    ]
    assert _strings(outer["epilogue_orders"]) == ["1-3", "1-4"]
    assert outer_ii + starts[2] < starts[3]
    assert outer_ii + starts[2] < starts[4]

    script = injected.script(show_meta=False)
    assert not _planned_loops(injected["main"].body)
    assert "acc = T.Buffer((2, 32, 256)" in script
    assert "bias = T.Buffer((2, 256)" in script
    assert "a_ping" in script and "a_pong" in script
    assert "b_ping" in script and "b_pong" in script

    steady = script.index("for ni in range(3):")
    next_bias = script.index("Bias[(ni + 1) * 256]", steady)
    next_child = script.index("acc[(ni + 1) % 2", next_bias)
    previous_vector = script.index("acc[ni % 2", next_child)
    previous_store = script.index("C[0, ni * 256]", previous_vector)
    assert steady < next_bias < next_child < previous_vector < previous_store

    # The last ni Vector/store pair is emitted after the steady-state loop.
    assert script.index("acc[1, ki, j * 32 + kj]", previous_store) > previous_store
    assert script.index("C[0, T.Mul(3, 256)]", previous_store) > previous_store


def test_gemm_bias_relu_default_auto_scale_remains_bounded():
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    preplanning = _lower_before_planning(_gemm_bias_relu(), target)
    with target, tvm.transform.PassContext(opt_level=3):
        planned = tl.transform.SunmmioMultilayerPipelinePlanningILP(debug=False)(preplanning)

    loops = {int(loop.annotations["tl.sunmmio.pipeline.nested_depth"]): loop for loop in _planned_loops(planned["main"].body)}
    assert set(loops) == {1, 2}
    inner = loops[1].annotations
    outer = loops[2].annotations

    # The automatic raw-cycle reduction is split between the exact latency
    # GCD and the remaining solver scale instead of multiplying both twice.
    assert int(inner["tl.sunmmio.pipeline.summary_latency_gcd"]) == 2
    assert int(inner["tl.sunmmio.pipeline.summary_solver_scale"]) == 61
    inner_scale = 2 * 61
    inner_template = int(inner["tl.sunmmio.pipeline.summary_raw_template_makespan"])
    inner_ii = int(inner["tl.sunmmio.pipeline.summary_raw_ii"])
    inner_extent = int(inner["tl.sunmmio.pipeline.summary_logical_extent"])
    inner_span = int(inner["tl.sunmmio.pipeline.summary_raw_makespan"])
    assert (inner_template, inner_ii, inner_extent, inner_span) == (
        14 * inner_scale,
        10 * inner_scale,
        4,
        (14 + 3 * 10) * inner_scale,
    )

    assert bool(outer["tl.sunmmio.pipeline.summary_applied"])
    assert bool(outer["tl.sunmmio.pipeline.summary_data_frontiers_applied"])
    assert [int(value) for value in outer["tl.sunmmio.pipeline.command_start_times"]] == [0, 0, 1, 12, 15]
    assert int(outer["ii"]) == 10
    assert int(outer["makespan"]) == 16


def test_compact_parent_reuses_materialized_child_banks_without_rebanking():
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    preplanning = _lower_before_planning(_gemm_bias_relu(), target)
    with (
        target,
        tvm.transform.PassContext(
            opt_level=3,
            config={
                "tl.sunmmio_cost_model": "gem5_a4e_2026",
                tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False,
            },
        ),
    ):
        planned = _plan_sunmmio_multilayer_compact_phases(preplanning)
        injected = tl.transform.InjectSunmmioPipelineILP()(planned)

    loops = _planned_loops(planned["main"].body)
    assert len(loops) == 1
    parent = loops[0]
    annotations = parent.annotations
    assert bool(annotations["tl.sunmmio.pipeline.applied"])
    assert bool(annotations["tl.sunmmio.pipeline.child_phases_exposed"])
    assert str(annotations["tl.sunmmio.pipeline.child_phase_representation"]) == "compact_finite_horizon_phase_dag"
    assert int(annotations["tl.sunmmio.pipeline.summary_solver_scale"]) > 1
    assert "tl.sunmmio.pipeline.fallback_reason" not in annotations

    planned_script = planned.script(show_meta=False)
    assert "a_ping" in planned_script and "a_pong" in planned_script
    assert "b_ping" in planned_script and "b_pong" in planned_script
    assert "compact_child_physical_bank_reuse_requires_parent_rebanking" not in (planned_script)

    injected_script = injected.script(show_meta=False)
    assert not _planned_loops(injected["main"].body)
    assert "a_ping" in injected_script and "a_pong" in injected_script
    assert "b_ping" in injected_script and "b_pong" in injected_script


def test_short_ping_pong_body_drops_dead_super_iteration_before_parent_analysis():
    target = tvm.target.Target(SUNMMIO_TARGET_DESC)
    preplanning = _lower_before_planning(_gemm_bias_relu(n=2048, k=2048, overwrite=True), target)
    with (
        target,
        tvm.transform.PassContext(
            opt_level=3,
            config={
                "tl.sunmmio_cost_model": "gem5_a4e_2026",
                tl.PassConfigKey.TL_SUNMMIO_MULTILAYER_PROFITABILITY_GUARD: False,
            },
        ),
    ):
        planned = _plan_sunmmio_multilayer_compact_phases(preplanning)
        injected = tl.transform.InjectSunmmioPipelineILP()(planned)

    loops = _planned_loops(planned["main"].body)
    assert len(loops) == 1
    annotations = loops[0].annotations
    assert bool(annotations["tl.sunmmio.pipeline.applied"])
    assert bool(annotations["tl.sunmmio.pipeline.child_phases_exposed"])
    assert "tl.sunmmio.pipeline.fallback_reason" not in annotations

    planned_script = planned.script(show_meta=False)
    assert "for ki in range(0):" not in planned_script
    assert "a_ping" in planned_script and "a_pong" in planned_script
    assert "b_ping" in planned_script and "b_pong" in planned_script
    assert not _planned_loops(injected["main"].body)
