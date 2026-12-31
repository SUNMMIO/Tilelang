"""Read-only probes of cumulative manual receiver signals."""

import re

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from testing.python.sunmmio.common.codegen_validation import codegen_sunmmio_suvm_mlir
from testing.python.sunmmio.common.suvm_trace import trace_suvm_control_flow
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_calls, collect_nodes, strip_casts

tir = tvm.tir


@tilelang.jit(target="sunmmio")
def repeated_probe_kernel(kind=T.dist.SignalKind.DRAM_FLAGREG_INC, world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            ready = T.dist.signals(3, kind=kind, expect="manual")
            trace = T.alloc_shared((32,), T.int32)
            slot = rank_id % 3
            first = T.dist.test_signal(ready[slot], expected_delta=1)
            trace[0] = T.if_then_else(first, 1, 0)
            second = T.dist.test_signal(ready[slot], expected_delta=1)
            trace[1] = T.if_then_else(second, 1, 0)
            T.dist.wait_signal(ready[slot], expected_delta=1)
            current = T.dist.test_signal(ready[slot])
            trace[2] = T.if_then_else(current, 1, 0)

    return main


@pytest.mark.parametrize("kind", [T.dist.SignalKind.DRAM_FLAGREG_INC, T.dist.SignalKind.SRAM_MEMORY])
def test_repeated_probes_share_the_wait_target_without_advancing_it(kind):
    func = repeated_probe_kernel.get_tir(kind=kind, world_size=4)
    assert len(collect_calls(func, "tl.dist_test_signal")) == 3
    result = lower_to_device_tir(func, capture_passes="tl.LowerDistCommunication")
    lowered = result.pass_snapshot("tl.LowerDistCommunication").mod
    (advance,) = collect_calls(lowered, "tl.dist_expect_")
    assert int(advance.args[1]) == 1
    (wait,) = collect_calls(lowered, "tl.dist_wait_signal_")
    expected = strip_casts(wait.args[2])
    assert tvm.ir.structural_equal(advance.args[0], expected)
    assert not isinstance(wait.args[1], tir.IntImm)
    analyzer = tvm.arith.Analyzer()
    probes = collect_calls(lowered, "tl.dist_test_signal_")
    assert len(probes) == 3
    for probe, delta in zip(probes, (1, 1, 0)):
        resource, index, current, extra = probe.args
        assert probe.dtype == "bool" and resource.value == kind.value
        assert analyzer.can_prove_equal(index, wait.args[1])
        assert analyzer.can_prove_equal(strip_casts(current), expected)
        assert int(extra) == delta

    device = result.device_mod
    (wait,) = collect_calls(device, "tl.dist_wait_signal_")
    current = strip_casts(wait.args[2])
    updates = collect_nodes(
        device, tir.BufferStore, lambda node: node.buffer.data.same_as(current.buffer.data) and not isinstance(node.value, tir.IntImm)
    )
    assert len(updates) == 1
    assert analyzer.can_prove_equal(updates[0].indices[0], current.indices[0])
    source = codegen_sunmmio_suvm_mlir(device)
    assert source.count("suvm.dist.signal_fetch") == 3
    assert source.count("suvm.dist.signal_wait") == 1
    assert source.count("arith.cmpi uge") >= 3


@tilelang.jit(target="sunmmio")
def scalar_probe_kernel(expect="manual", world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId, extra: T.uint32):
        with T.Kernel():
            ready = T.dist.signal(kind=T.dist.SignalKind.DRAM_FLAGREG_INC, expect=expect)
            T.evaluate(T.dist.test_signal(ready, expected_delta=extra))

    return main


def test_dynamic_delta_is_widened_before_adding_to_the_scalar_target():
    result = lower_to_device_tir(scalar_probe_kernel.get_tir(world_size=4), capture_passes="tl.LowerDistCommunication")
    mod = result.pass_snapshot("tl.LowerDistCommunication").mod
    (probe,) = collect_calls(mod, "tl.dist_test_signal_")
    _, _, expected, delta = probe.args
    assert isinstance(strip_casts(expected), tir.BufferLoad)
    assert delta.dtype == "uint32" and delta.name == "extra"
    assert not collect_calls(mod, "tl.dist_expect_")
    assert not collect_calls(mod, "tl.dist_wait_signal_")
    source = codegen_sunmmio_suvm_mlir(result.device_mod)
    assert re.search(r"arith\.extui %\S+ : i32 to i64", source)
    compare = re.search(r"arith\.cmpi uge, %\S+, (%\S+) : i64", source)
    assert compare and re.search(rf"{compare[1]} = arith\.addi %\S+, %\S+ : i64", source)


@pytest.mark.parametrize("expect", [None, "auto"])
def test_probe_requires_explicit_manual_expectation(expect):
    with pytest.raises(ValueError, match="expect='manual'"):
        scalar_probe_kernel.get_tir(expect=expect, world_size=4)


def test_probe_requires_a_signal():
    with pytest.raises(TypeError, match="signal must be created by"):
        T.dist.test_signal(None)


@tilelang.jit(target="sunmmio")
def invalid_delta_kernel(delta, world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            ready = T.dist.signal(expect="manual")
            T.evaluate(T.dist.test_signal(ready, expected_delta=delta))

    return main


@pytest.mark.parametrize(
    "delta,error",
    [
        (-1, ValueError),
        (2**32, ValueError),
        (True, TypeError),
        (0.5, TypeError),
        (tir.IntImm("int64", 1), TypeError),
        (tir.IntImm("int32", -1), ValueError),
    ],
)
def test_probe_rejects_invalid_delta(delta, error):
    with pytest.raises(error, match="expected_delta"):
        invalid_delta_kernel.get_tir(delta, world_size=4)


@T.macro
def _probe_once(signal):
    hit = T.dist.test_signal(signal, expected_delta=1)
    return hit


@tilelang.jit(target="sunmmio")
def misplaced_probe_kernel(use, world_size: int = 4):
    @T.prim_func
    def main(rank_id: T.dist.RankId, slot: T.int32):
        with T.Kernel():
            ready = T.dist.signals(2, kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            idx = T.alloc_shared((32,), T.int32)
            if use == "while":
                # Hoisting the index out of the loop would keep polling slot 1.
                idx[0] = 1
                while not T.dist.test_signal(ready[idx[0] % 2], expected_delta=1):
                    idx[0] = 0
            elif use == "macro_while":
                idx[0] = 1
                while not _probe_once(ready[idx[0] % 2]):
                    idx[0] = 0
            elif use == "short_circuit":
                if slot >= 0 and T.dist.test_signal(ready[slot], expected_delta=1):
                    idx[0] = 1
            elif use == "lazy":
                # A negative slot must never reach an eagerly lifted bounds check.
                idx[0] = T.if_then_else(slot < 0, 0, T.if_then_else(T.dist.test_signal(ready[slot], expected_delta=1), 1, 2))
            elif use == "if":
                if T.dist.test_signal(ready[0], expected_delta=1):
                    T.dist.wait_signal(ready[0], expected_delta=1)
            elif use == "negated_binding":
                missing = not T.dist.test_signal(ready[0], expected_delta=1)
                idx[0] = T.if_then_else(missing, 1, 0)
            elif use == "wait_delta":
                T.dist.wait_signal(ready[0], expected_delta=T.if_then_else(T.dist.test_signal(ready[0], expected_delta=1), 1, 0))
            elif use == "probe_index":
                T.evaluate(T.dist.test_signal(ready[T.if_then_else(T.dist.test_signal(ready[0], expected_delta=1), 0, 1)]))

    return main


@pytest.mark.parametrize("use", ["if", "negated_binding", "wait_delta", "probe_index"])
def test_probe_must_be_a_standalone_binding_or_evaluate(use):
    with pytest.raises((ValueError, tvm.error.InternalError), match="test_signal"):
        lower_to_device_tir(misplaced_probe_kernel.get_tir(use))


@pytest.mark.parametrize("use", ["while", "macro_while", "short_circuit", "lazy"])
def test_probe_cannot_be_hoisted_out_of_a_runtime_condition(use):
    with pytest.raises(ValueError, match=r"test_signal.*statement branch"):
        misplaced_probe_kernel.get_tir(use)


@tilelang.jit(target="sunmmio")
def polling_kernel(negative_on_retry=False, world_size: int = 4):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            ready = T.dist.signals(2, kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            state = T.alloc_shared((32,), T.int32)
            state[0] = 1
            state[1] = 1
            state[2] = 1
            while state[1] > 0:
                if not negative_on_retry:
                    state[2] = rank_id + 1
                hit = T.dist.test_signal(ready[state[0] % 2], expected_delta=state[2])
                if hit:
                    state[1] = 0
                else:
                    state[0] = 0
                    if negative_on_retry:
                        state[2] = -1

    return main


def test_standalone_probe_resamples_the_slot_and_checks_loop_carried_deltas():
    result = lower_to_device_tir(polling_kernel.get_tir())
    source = codegen_sunmmio_suvm_mlir(result.device_mod)
    _, events = trace_suvm_control_flow(result, source, rank_id=0, signal_values={1: 0, 0: 1}, max_loop_iterations=3)
    assert [event[3] for event in events if event[0] == "fetch"] == [1, 0]
    assert not any(event[0] == "wait" for event in events)
    with pytest.raises(tvm.error.InternalError, match="non-negative"):
        lower_to_device_tir(polling_kernel.get_tir(negative_on_retry=True))


@tilelang.jit(target="sunmmio")
def signed_probe_kernel(through_buffer, offset, world_size: int = 4):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            ready = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            counts = T.alloc_shared((32,), T.int32)
            counts[0] = rank_id + offset
            hit = T.dist.test_signal(ready, expected_delta=counts[0] if through_buffer else rank_id + offset)
            if hit:
                counts[1] = 1

    return main


@pytest.mark.parametrize("through_buffer", [False, True], ids=["rank", "buffer"])
def test_signed_probe_proves_nonnegative_delta_without_a_consuming_wait(through_buffer):
    result = lower_to_device_tir(signed_probe_kernel.get_tir(through_buffer, offset=0))
    (probe,) = collect_calls(result.device_mod, "tl.dist_test_signal_")
    assert probe.args[3].dtype == "int32"
    if through_buffer:
        assert isinstance(probe.args[3], tir.BufferLoad)
    assert not collect_calls(result.device_mod, "tl.dist_wait_signal_")
    with pytest.raises(tvm.error.InternalError, match="non-negative"):
        lower_to_device_tir(signed_probe_kernel.get_tir(through_buffer, offset=-1))


@tilelang.jit(target="sunmmio")
def raw_probe_kernel(expect, delta, dtype, world_size: int = 4):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            ready = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect=expect)
            # Bypass the Python API to exercise the high-level TIR checks.
            T.evaluate(tir.call_intrin(dtype, tvm.ir.Op.get("tl.dist_test_signal"), ready.handle, delta))

    return main


@pytest.mark.parametrize(
    "expect,delta,dtype,message",
    [
        (None, 1, "bool", "test_signal"),
        ("auto", 1, "bool", "test_signal"),
        ("manual", 1, "int32", "test_signal"),
        ("manual", tir.IntImm("bool", 1), "bool", "test_signal"),
        ("manual", tir.IntImm("int64", 1), "bool", "test_signal"),
        ("manual", -1, "bool", "non-negative"),
    ],
)
def test_high_level_tir_cannot_bypass_probe_checks(expect, delta, dtype, message):
    func = raw_probe_kernel.get_tir(expect, delta, dtype)
    with pytest.raises(tvm.error.InternalError, match=message):
        lower_to_device_tir(func)


@tilelang.jit(target="sunmmio")
def guarded_probe_kernel(world_size: int = 4):
    @T.prim_func
    def main(rank_id: T.dist.RankId, slot: T.int32):
        with T.Kernel():
            ready = T.dist.signals(2, kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            if slot >= 0:
                first = T.dist.test_signal(ready[slot], expected_delta=1)
                second = T.dist.test_signal(ready[slot], expected_delta=1)
                if first and second:
                    T.dist.wait_signal(ready[slot], expected_delta=1)

    return main


def test_explicit_branch_guards_index_checks_and_repeated_hits_do_not_consume():
    result = lower_to_device_tir(guarded_probe_kernel.get_tir())
    source = codegen_sunmmio_suvm_mlir(result.device_mod)
    # No guard failure or fetch on the branch with an invalid slot.
    _, skipped = trace_suvm_control_flow(result, source, rank_id=0, slot=-1)
    assert not any(event[0] in ("fetch", "wait") for event in skipped)
    _, events = trace_suvm_control_flow(result, source, rank_id=0, slot=1, signal_values={1: 1})
    assert [event[0] for event in events if event[0] in ("fetch", "wait")] == ["fetch", "fetch", "wait"]
    assert ("wait", 1) in events
