"""Signal/SignalList declarations, kind/scope inference, allocation, and sender constraints."""

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.utils.target import determine_target
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import (
    base_mod,
    collect_calls,
    collect_nodes,
    collect_op_names,
    signal_counts,
    single_prim_func,
)


@tilelang.jit(target="sunmmio")
def mixed_scope_signal_kernel_factory(M, N, world_size: int = 1):
    placement = T.placement.full_shard(0, 1)

    @T.prim_func
    def main(
        B: T.MeshTensor((M, N), placement, T.bfloat16),  # type: ignore
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            local_M, local_N = B.local_shape
            src = T.alloc_shared((local_M, local_N), T.bfloat16)
            sram_dst = T.alloc_shared((local_M, local_N), T.bfloat16)
            signal = T.dist.signal()
            peer_rank = (rank_id + 1) % world_size
            T.dist.put(src, sram_dst, dst_rank=peer_rank, signal=signal)
            T.dist.put(src, B, dst_rank=peer_rank, signal=signal)
            T.dist.submit()
            T.dist.wait_signal(signal)

    return main


@tilelang.jit(target="sunmmio")
def explicit_sram_signal_on_dram_kernel_factory(M, N, world_size: int = 1):
    placement = T.placement.full_shard(0, 1)

    @T.prim_func
    def main(
        B: T.MeshTensor((M, N), placement, T.bfloat16),  # type: ignore
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            local_M, local_N = B.local_shape
            src = T.alloc_shared((local_M, local_N), T.bfloat16)
            signal = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            peer_rank = (rank_id + 1) % world_size
            T.dist.put(src, B, dst_rank=peer_rank, signal=signal)
            T.dist.submit()
            T.dist.wait_signal(signal)

    return main


@tilelang.jit(target="sunmmio")
def too_many_explicit_sram_inc_flagregs_kernel_factory(world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((32,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            signal_0 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            signal_1 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            signal_2 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            signal_3 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            signal_4 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            signal_5 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            signal_6 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            signal_7 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            signal_8 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            peer_rank = (rank_id + 1) % world_size
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_0)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_1)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_2)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_3)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_4)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_5)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_6)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_7)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_8)
            T.dist.submit()

    return main


@tilelang.jit(target="sunmmio")
def signal_list_kernel_factory(signal_kind=None, world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src0 = T.alloc_shared((32,), T.bfloat16)
            src1 = T.alloc_shared((32,), T.bfloat16)
            dst = T.alloc_shared((64,), T.bfloat16)
            signal_list = T.dist.signals(2, kind=signal_kind)
            peer_rank = (rank_id + 1) % world_size

            T.dist.put(src0, dst[0:32], dst_rank=peer_rank, signal=signal_list[0])
            T.dist.put(src1, dst[32:64], dst_rank=peer_rank, signal=signal_list[1])
            T.dist.submit()
            T.dist.wait_all(signal_list)

    return main


@tilelang.jit(target="sunmmio")
def mixed_scope_signal_list_kernel_factory(world_size: int = 1):
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        B: T.MeshTensor((32,), placement, T.bfloat16),  # type: ignore
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            src = T.alloc_shared((32,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            signal_list = T.dist.signals(2)
            peer_rank = (rank_id + 1) % world_size
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_list[0])
            T.dist.put(src, B, dst_rank=peer_rank, signal=signal_list[1])
            T.dist.submit()

    return main


@tilelang.jit(target="sunmmio")
def multiple_sender_one_signal_kernel_factory(signal_kind=None, world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((32,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            signal = T.dist.signal(kind=signal_kind)
            T.dist.put(src, dst, dst_rank=0, signal=signal)
            T.dist.submit()
            T.dist.wait_signal(signal)

    return main


@tilelang.jit(target="sunmmio")
def too_many_signals_kernel_factory(world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((32,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            signal_0 = T.dist.signal()
            signal_1 = T.dist.signal()
            signal_2 = T.dist.signal()
            signal_3 = T.dist.signal()
            signal_4 = T.dist.signal()
            signal_5 = T.dist.signal()
            signal_6 = T.dist.signal()
            signal_7 = T.dist.signal()
            signal_8 = T.dist.signal()
            peer_rank = (rank_id + 1) % world_size
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_0)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_1)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_2)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_3)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_4)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_5)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_6)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_7)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_8)
            T.dist.submit()

    return main


@tilelang.jit(target="sunmmio")
def invalid_payload_scope_kernel_factory(world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((32, 32), T.bfloat16, scope="shared.asram")
            dst = T.alloc_shared((32, 32), T.bfloat16, scope="shared.asram")
            signal = T.dist.signal()
            peer_rank = (rank_id + 1) % T.dist.world_size()
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal)
            T.dist.submit()
            T.dist.wait_signal(signal)

    return main


@tilelang.jit(target="sunmmio")
def signal_in_loop_kernel_factory(world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            for _step in T.serial(2):
                T.dist.signal()

    return main


@tilelang.jit(target="sunmmio")
def all_signal_kinds_kernel_factory(M, N, world_size: int = 1):
    placement = T.placement.full_shard(0, 1)

    @T.prim_func
    def main(
        B: T.MeshTensor((M, N), placement, T.bfloat16),  # type: ignore
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            local_M, local_N = B.local_shape
            src = T.alloc_shared((local_M, local_N), T.bfloat16)
            sram_dst = T.alloc_shared((local_M, local_N), T.bfloat16)
            sram_inc = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            dram_inc = T.dist.signal(kind=T.dist.SignalKind.DRAM_FLAGREG_INC)
            sram_value = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_VALUE)
            dram_value = T.dist.signal(kind=T.dist.SignalKind.DRAM_FLAGREG_VALUE)
            sram_memory = T.dist.signal(kind=T.dist.SignalKind.SRAM_MEMORY)
            dram_memory = T.dist.signal(kind=T.dist.SignalKind.DRAM_MEMORY)
            peer_rank = (rank_id + 1) % world_size

            T.dist.put(src, sram_dst, dst_rank=peer_rank, signal=sram_inc)
            T.dist.put(src, B, dst_rank=peer_rank, signal=dram_inc)
            T.dist.put(src, sram_dst, dst_rank=peer_rank, signal=sram_value)
            T.dist.put(src, B, dst_rank=peer_rank, signal=dram_value)
            T.dist.put(src, sram_dst, dst_rank=peer_rank, signal=sram_memory)
            T.dist.put(src, B, dst_rank=peer_rank, signal=dram_memory)
            T.dist.submit()

    return main


@tilelang.jit(target="sunmmio")
def generation_cost_planning_kernel_factory(world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((32,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            signal_0 = T.dist.signal()
            signal_1 = T.dist.signal()
            signal_2 = T.dist.signal()
            signal_3 = T.dist.signal()
            signal_4 = T.dist.signal()
            signal_5 = T.dist.signal()
            signal_6 = T.dist.signal()
            signal_7 = T.dist.signal()
            signal_8 = T.dist.signal()
            peer_rank = (rank_id + 1) % world_size
            if rank_id == 0:
                T.dist.put(src, dst, dst_rank=1, signal=signal_0)
                T.dist.put(src, dst, dst_rank=2, signal=signal_0)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_1)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_2)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_3)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_4)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_5)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_6)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_7)
            T.dist.put(src, dst, dst_rank=peer_rank, signal=signal_8)
            T.dist.submit()

    return main


@tilelang.jit(target="sunmmio")
def guarded_send_kernel(case, world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId, limit: T.int32, enabled: T.int32):
        with T.Kernel() as core:
            src = T.alloc_shared((32,), T.int32)
            dst = T.alloc_shared((32,), T.int32)
            ctrl = T.alloc_shared((32,), T.int32)
            T.fill(ctrl, enabled)
            signals = T.dist.signals(4, kind=T.dist.SignalKind.SRAM_FLAGREG_VALUE, expect="manual")
            with T.LetStmt(ctrl[0]) as count:
                if case == "repeat":
                    for i in T.serial(32):
                        if count >= 0 and i < count and ctrl[1] > 0:
                            T.dist.put(src, dst, (rank_id + 1) % world_size, signal=signals[i % 4])
                elif case == "assume":
                    T.assume(limit == 0)
                    if count > 0 and rank_id < 2 and rank_id <= limit:
                        T.dist.put(src, dst, 2, signal=signals[0])
                elif case == "overwrite":
                    ctrl[0] = 0
                    updated = ctrl[0]
                    if count != updated:
                        T.dist.put(src, dst, (rank_id + 1) % world_size, signal=signals[0])
                elif case in ("query", "alias"):
                    first = T.dist.test_signal(signals[1], expected_delta=1)
                    if case == "query":
                        second = T.dist.test_signal(signals[1], expected_delta=1)
                    else:
                        second = first
                    if not first and second and rank_id < 2:
                        T.dist.put(src, dst, 2, signal=signals[0])
                elif case == "empty_iteration":
                    for i in T.serial(2):
                        if i == 0 and count > 0:
                            T.dist.put(
                                src,
                                dst,
                                (rank_id + 1) % world_size,
                                dst_row=(core // T.mesh_ncols() + 1) % T.mesh_nrows(),
                                signal=signals[i],
                            )
                else:
                    column = rank_id if case == "separate_columns" else 0
                    if count > 0 and rank_id < 2 and core % T.mesh_ncols() == column:
                        T.dist.put(src, dst, 2, signal=signals[0])
            T.dist.submit()

    return main


def _plan_guarded_send(case):
    func = guarded_send_kernel.get_tir(case=case, world_size=4)
    mod = tilelang.transform.InjectAssumes()(base_mod(func))
    mod = tilelang.transform.LowerDistCollectives()(mod)
    mod = tilelang.transform.InferSramScope()(mod)
    return single_prim_func(tilelang.transform.PlanDistSignals()(mod))


def test_repeated_load_guard_keeps_runtime_condition_and_signal_members():
    # The planner enumerates 32 instances. The emitted loop must still load
    # the control buffer at runtime, even for an endpoint-independent guard.
    planned = _plan_guarded_send("repeat")
    assert signal_counts(planned)["sram_flagreg_value"] == 4
    (put,) = collect_calls(planned, "tl.tileop.dist_put")
    assert int(put.annotations["tl.dist.put_locality"]) == 2
    (branch,) = collect_nodes(planned, tvm.tir.IfThenElse)
    (loop,) = collect_nodes(planned, tvm.tir.For)
    assert int(loop.extent) == 32
    assert branch.then_case.value.same_as(put)
    assert tvm.tir.analysis.expr_deep_equal(put.args[4].args[1], loop.loop_var % 4)
    loads = []

    def collect_load(node):
        if isinstance(node, tvm.tir.BufferLoad):
            loads.append(node.buffer.name)

    tvm.tir.stmt_functor.post_order_visit(branch.condition, collect_load)
    assert loads == ["ctrl"]


@pytest.mark.parametrize("case", ["separate_columns", "assume"])
def test_load_guard_respects_column_and_enclosing_constraints(case):
    # Either each sender targets a distinct physical column, or the outer
    # assumption excludes Rank 1. A VALUE signal is legal in both cases.
    planned = _plan_guarded_send(case)
    assert signal_counts(planned)["sram_flagreg_value"] == 4


@pytest.mark.parametrize("case", ["same_column", "query"])
def test_guard_cannot_hide_multiple_senders_in_one_column(case):
    with pytest.raises(tvm.error.InternalError, match="multiple physical senders"):
        _plan_guarded_send(case)


def test_reusing_one_query_result_cannot_create_extra_senders():
    planned = _plan_guarded_send("alias")
    (put,) = collect_calls(planned, "tl.tileop.dist_put")
    assert int(put.annotations["tl.dist.put_locality"]) == 0


def test_loads_separated_by_a_store_can_observe_different_values():
    planned = _plan_guarded_send("overwrite")
    (put,) = collect_calls(planned, "tl.tileop.dist_put")
    assert int(put.annotations["tl.dist.put_locality"]) == 2


def test_inactive_iteration_keeps_cross_row_route_guard():
    planned = _plan_guarded_send("empty_iteration")
    (put,) = collect_calls(planned, "tl.tileop.dist_put")
    (loop,) = collect_nodes(planned, tvm.tir.For)
    ((guard, rows),) = put.annotations["tl.dist.put_row_cases"]
    assert [tuple(map(int, row)) for row in rows] == [(0, 1, 0), (1, 2, 0), (2, 3, 0), (3, 0, 0)]
    analyzer = tvm.arith.Analyzer()
    for rank in range(4):
        for i in range(2):
            active = tvm.tir.stmt_functor.substitute(guard, {planned.params[0]: rank, loop.loop_var: i})
            assert int(analyzer.simplify(active)) == (i == 0)


def test_plan_dist_signals_rejects_mixed_destination_scopes():
    func = mixed_scope_signal_kernel_factory.get_tir(32, 32, world_size=4)
    with pytest.raises(tvm.error.InternalError, match="inconsistent destination scopes"):
        lower_to_device_tir(func)


def test_plan_dist_signals_rejects_sram_flagreg_for_dram_destination():
    func = explicit_sram_signal_on_dram_kernel_factory.get_tir(32, 32, world_size=4)
    with pytest.raises(tvm.error.InternalError, match="explicitly requests sram_flagreg_inc"):
        lower_to_device_tir(func)


def test_plan_dist_signals_rejects_explicit_flagreg_capacity_overflow():
    func = too_many_explicit_sram_inc_flagregs_kernel_factory.get_tir(world_size=4)
    with pytest.raises(tvm.error.InternalError, match="sram_flagreg_inc signal capacity exceeded"):
        lower_to_device_tir(func)


def test_plan_dist_signals_resolves_all_six_explicit_kinds():
    func = all_signal_kinds_kernel_factory.get_tir(32, 32, world_size=4)
    result = lower_to_device_tir(func, capture_passes="tl.PlanDistSignals")
    planned = single_prim_func(result.pass_snapshot("tl.PlanDistSignals").mod)
    assert signal_counts(planned) == {
        "sram_flagreg_inc": 1,
        "dram_flagreg_inc": 1,
        "sram_flagreg_value": 1,
        "dram_flagreg_value": 1,
        "sram_memory": 1,
        "dram_memory": 1,
    }
    script = planned.script()
    for kind in signal_counts(planned):
        assert f'T.dist_signal("{kind}", 0, "auto")' in script


def test_plan_dist_signals_is_idempotent_after_resources_are_resolved():
    func = all_signal_kinds_kernel_factory.get_tir(32, 32, world_size=4)
    target = tvm.target.Target(determine_target("sunmmio", return_object=True))
    mod = tvm.IRModule({"main": func.with_attr("target", target)})
    mod = tilelang.transform.ResolveSunmmioMeshSymbols()(mod)
    mod = tilelang.transform.InferSramScope()(mod)
    planned = tilelang.transform.PlanDistSignals()(mod)
    planned_again = tilelang.transform.PlanDistSignals()(planned)
    assert tvm.ir.structural_equal(planned_again, planned)


def test_global_planning_keeps_high_generation_cost_signal_in_inc_capacity():
    func = generation_cost_planning_kernel_factory.get_tir(world_size=4)
    result = lower_to_device_tir(func, capture_passes="tl.PlanDistSignals")
    planned = result.pass_snapshot("tl.PlanDistSignals").mod["main"]
    counts = signal_counts(planned)
    assert counts["sram_flagreg_inc"] == 8
    assert counts["sram_flagreg_value"] == 1
    script = planned.script()
    assert 'signal_0: T.handle = T.dist_signal("sram_flagreg_inc", 0, "auto")' in script
    assert 'signal_8: T.handle = T.dist_signal("sram_flagreg_value", 0, "auto")' in script


@pytest.mark.parametrize("signal_kind", [None, T.dist.SignalKind.SRAM_FLAGREG_INC])
def test_signals_and_wait_all_expand_to_independent_waits(signal_kind):
    func = signal_list_kernel_factory.get_tir(signal_kind=signal_kind, world_size=4)
    frontend_names = collect_op_names(tvm.IRModule({"main": func}))
    assert frontend_names.count("tl.dist_signal_group_decl") == 1
    assert "tl.dist_signal_decl" not in frontend_names
    assert frontend_names.count("tl.dist_signal_ref") == 2
    assert frontend_names.count("tl.dist_wait_all") == 1

    result = lower_to_device_tir(func, capture_passes=("tl.PlanDistSignals", "tl.LowerDistCommunication"))
    planned = result.pass_snapshot("tl.PlanDistSignals").mod["main"]
    assert int(planned.attrs["tl.dist.signal_counts"]["sram_flagreg_inc"]) == 2
    assert int(planned.attrs["tl.dist.signal_counts"]["sram_flagreg_value"]) == 0
    assert 'T.dist_signal_group("sram_flagreg_inc", 0, 2, "auto")' in planned.script()

    lowered_names = collect_op_names(result.pass_snapshot("tl.LowerDistCommunication").mod)
    assert "tl.dist_wait_all" not in lowered_names
    assert lowered_names.count("tl.dist_wait_signal_") == 2


def test_signal_list_rejects_mixed_destination_scopes():
    func = mixed_scope_signal_list_kernel_factory.get_tir(world_size=4)
    with pytest.raises(tvm.error.InternalError, match="inconsistent destination scopes"):
        lower_to_device_tir(func)


def test_signal_list_rejects_out_of_range_static_index():
    with pytest.raises(IndexError, match="index out of range"):

        @tilelang.jit(target="sunmmio")
        def invalid_kernel_factory(world_size: int = 1):
            @T.prim_func
            def main(rank_id: T.dist.RankId):
                with T.Kernel():
                    signal_list = T.dist.signals(2)
                    T.evaluate(signal_list[2])

            return main

        invalid_kernel_factory.get_tir(world_size=4)


def test_increment_signal_allows_multiple_physical_senders():
    func = multiple_sender_one_signal_kernel_factory.get_tir(world_size=4)
    result = lower_to_device_tir(func, capture_passes="tl.LowerDistSync")
    script = result.pass_snapshot("tl.LowerDistSync").mod.script()
    assert "signal_expect" in script
    assert "T.Select(rank_id == 0, 3, 0)" in script


@pytest.mark.parametrize(
    "signal_kind",
    [T.dist.SignalKind.SRAM_FLAGREG_VALUE, T.dist.SignalKind.SRAM_MEMORY],
)
def test_value_and_memory_signals_reject_multiple_physical_senders(signal_kind):
    func = multiple_sender_one_signal_kernel_factory.get_tir(
        signal_kind=signal_kind,
        world_size=4,
    )
    with pytest.raises(tvm.error.InternalError, match="multiple physical senders"):
        lower_to_device_tir(func)


def test_signal_planning_spills_ninth_auto_signal_to_value_flagreg():
    func = too_many_signals_kernel_factory.get_tir(world_size=4)
    result = lower_to_device_tir(func, capture_passes="tl.PlanDistSignals")
    planned = result.pass_snapshot("tl.PlanDistSignals").mod["main"]
    counts = planned.attrs["tl.dist.signal_counts"]
    assert int(counts["sram_flagreg_inc"]) == 8
    assert int(counts["sram_flagreg_value"]) == 1


def test_signal_planning_rejects_unsupported_destination_scope():
    func = invalid_payload_scope_kernel_factory.get_tir(world_size=4)
    target = tvm.target.Target(determine_target("sunmmio", return_object=True))
    mod = tvm.IRModule({"main": func})
    mod = tvm.tir.transform.BindTarget(target)(mod)
    with pytest.raises(tvm.error.InternalError, match="destination must use shared.rsram or global/DRAM"):
        tilelang.transform.PlanDistSignals()(mod)


def test_signal_rejects_loop_local_declaration():
    with pytest.raises(RuntimeError, match="outside loops and conditionals"):
        signal_in_loop_kernel_factory.get_tir(world_size=4)
