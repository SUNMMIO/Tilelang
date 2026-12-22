"""Opt-in overflow checks for FLAGREG_VALUE sender and receiver state."""

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from testing.python.sunmmio.common.codegen_validation import codegen_sunmmio_suvm_mlir
from testing.python.sunmmio.common.suvm_trace import SuvmGuardFailure, trace_suvm_control_flow
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_calls

_CHECKED = "tl.dist.checked_flagreg_value"


def _lower_checked(func):
    result = lower_to_device_tir(func.with_attr(_CHECKED, True))
    assert collect_calls(result.device_mod, "tl.dist_check_expected")
    return result, codegen_sunmmio_suvm_mlir(result.device_mod, log_ir=False)


@tilelang.jit(target="sunmmio")
def sender_kernel(payload, world_size: int = 2):
    @T.prim_func
    def main(
        src: T.MeshTensor((256,), T.placement.replicated(), T.int32),
        dst: T.MeshTensor((256,), T.placement.replicated(), T.int32),
        rank_id: T.dist.RankId,
        count: T.int32,
    ):
        with T.Kernel():
            ready = T.dist.signal(kind=T.dist.SignalKind.DRAM_FLAGREG_VALUE, expect="manual")
            peer = (rank_id + 1) % world_size
            for _ in T.serial(count):
                if payload:
                    T.dist.put(src, dst, peer, signal=ready, submit=True)
                else:
                    T.dist.put_signal(ready, peer, submit=True)

    return main


@pytest.mark.parametrize("payload", [False, True], ids=["put_signal", "put"])
def test_checked_sender_guards_each_generation_before_enqueue(payload):
    # There are no waits here. Only the sender guard can stop a wrapped assignment.
    func = sender_kernel.get_tir(payload)
    assert not collect_calls(lower_to_device_tir(func).device_mod, "tl.dist_check_expected")
    result, source = _lower_checked(func)
    assert source.index("llvm.intr.trap") < source.index("suvm.dist.batch_put" if payload else "suvm.dist.batch_signal")
    batches, _ = trace_suvm_control_flow(result, source, rank_id=0, count=255)
    signals = [item for batch in batches for item in batch if item[0] == "signal"]
    assert signals == [("signal", 1, 0, i) for i in range(1, 256)]
    with pytest.raises(SuvmGuardFailure):
        trace_suvm_control_flow(result, source, rank_id=0, count=256)


@tilelang.jit(target="sunmmio")
def receiver_kernel(kind, rounds=256, world_size: int = 2):
    @T.prim_func
    def main(rank_id: T.dist.RankId, count: T.int32):
        with T.Kernel():
            ready = T.dist.signal(kind=kind, expect="manual")
            for i in T.serial(rounds):
                if i < count:
                    T.dist.wait_signal(ready, expected_delta=1)

    return main


def test_checked_receiver_counts_only_executed_waits():
    func = receiver_kernel.get_tir(T.dist.SignalKind.DRAM_FLAGREG_VALUE)
    result, source = _lower_checked(func)
    _, events = trace_suvm_control_flow(result, source, rank_id=0, count=255)
    assert [event[1] for event in events if event[0] == "wait"] == list(range(1, 256))
    with pytest.raises(SuvmGuardFailure):
        trace_suvm_control_flow(result, source, rank_id=0, count=256)


@pytest.mark.parametrize("kind", [T.dist.SignalKind.DRAM_FLAGREG_VALUE, T.dist.SignalKind.DRAM_FLAGREG_INC])
def test_default_value_and_opted_in_increment_keep_the_static_bound(kind):
    for rounds in (255, 256):
        func = receiver_kernel.get_tir(kind, rounds)
        if kind == T.dist.SignalKind.DRAM_FLAGREG_INC:
            func = func.with_attr(_CHECKED, True)
        if rounds == 255:
            assert not collect_calls(lower_to_device_tir(func).device_mod, "tl.dist_check_expected")
        else:
            with pytest.raises(tvm.error.InternalError, match="cumulative expected"):
                lower_to_device_tir(func)


@tilelang.jit(target="sunmmio")
def probe_kernel(world_size: int = 2):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            ready = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_VALUE, expect="manual")
            T.dist.wait_signal(ready, expected_delta=254)
            first = T.dist.test_signal(ready, expected_delta=1)
            second = T.dist.test_signal(ready, expected_delta=1)
            if first and second:
                T.dist.wait_signal(ready, expected_delta=1)
            beyond = T.dist.test_signal(ready, expected_delta=1)
            if beyond:
                T.dist.wait_signal(ready, expected_delta=0)

    return main


def test_checked_probe_does_not_consume_or_wrap_at_255():
    result, source = _lower_checked(probe_kernel.get_tir())
    _, events = trace_suvm_control_flow(result, source, rank_id=0, signal_values={0: 255})
    assert [event[0] for event in events if event[0] in ("fetch", "wait")] == ["wait", "fetch", "fetch", "wait", "fetch"]
    assert [event[1] for event in events if event[0] == "wait"] == [254, 255]


@tilelang.jit(target="sunmmio")
def delta_kernel(mode="dynamic", world_size: int = 2):
    @T.prim_func
    def main(rank_id: T.dist.RankId, delta: T.uint64):
        with T.Kernel():
            ready = T.dist.signals(2, kind=T.dist.SignalKind.SRAM_FLAGREG_VALUE, expect="manual")
            T.dist.wait_signal(ready[0], expected_delta=254)
            if mode == "negative":
                T.dist.wait_signal(ready[rank_id], expected_delta=rank_id - 1)
            elif mode == "oversized":
                T.dist.wait_signal(ready[rank_id], expected_delta=256)
            else:
                T.dist.wait_signal(ready[rank_id], expected_delta=delta)

    return main


def test_checked_receiver_checks_original_delta_before_cast_or_add():
    result, source = _lower_checked(delta_kernel.get_tir())
    # Member 0 has room for only one more, while member 1 is still empty.
    for rank, delta in ((0, 1), (1, 255)):
        _, events = trace_suvm_control_flow(result, source, rank_id=rank, delta=delta)
        assert [event[1] for event in events if event[0] == "wait"] == [254, 255]
    for delta in (2, 256, 2**32 + 1, 2**64 - 1):
        with pytest.raises(SuvmGuardFailure):
            trace_suvm_control_flow(result, source, rank_id=0, delta=delta)


@pytest.mark.parametrize("mode,message", [("negative", "non-negative"), ("oversized", "cumulative expected")])
def test_checked_receiver_rejects_invalid_deltas(mode, message):
    with pytest.raises(tvm.error.InternalError, match=message):
        lower_to_device_tir(delta_kernel.get_tir(mode).with_attr(_CHECKED, True))


@tilelang.jit(target="sunmmio")
def completion_kernel(world_size: int = 2):
    @T.prim_func
    def main(rank_id: T.dist.RankId, delta: T.uint32):
        with T.Kernel():
            ready = T.dist.signals(2, kind=T.dist.SignalKind.DRAM_FLAGREG_VALUE, expect="manual")
            T.dist.wait_signal(ready[1], expected_delta=254)
            deltas = T.alloc_shared((16,), T.uint32)
            deltas[0] = T.uint32(0)
            deltas[1] = delta
            done = T.dist.completion(ready, expected_deltas=deltas[0:2])
            T.dist.wait_all(done)

    return main


def test_checked_completion_guards_the_snapshot_before_polling():
    result, source = _lower_checked(completion_kernel.get_tir())
    _, events = trace_suvm_control_flow(result, source, rank_id=0, delta=1, signal_values={1: [254, 255]})
    assert [event[-1] for event in events if event[0] == "fetch"] == [254, 255]
    # An overflowing snapshot must trap before the first signal fetch.
    with pytest.raises(SuvmGuardFailure):
        trace_suvm_control_flow(result, source, rank_id=0, delta=2)
