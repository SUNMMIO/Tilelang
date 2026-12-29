"""MEMORY software state uses u32 and preserves the i64 signal interface."""

import os

import pytest
import tilelang
import tilelang.testing
import tilelang.language as T
from tilelang import tvm

from testing.python.sunmmio.common.codegen_validation import (
    codegen_sunmmio_suvm_mlir,
    validate_suvm_mlir_with_npuir_opt,
    write_sunmmio_codegen_logs,
)
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.common.suvm_trace import trace_suvm_control_flow
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_calls, collect_nodes, single_prim_func, strip_casts

os.environ.setdefault("SUNMMIO_TEST_PRINT", "0")
os.environ.setdefault("SUNMMIO_TEST_LOG_IR", "0")


@tilelang.jit(target="sunmmio")
def memory_wait_kernel(value=1, extra=0, group=False, world_size: int = 1, python_int=False):
    value_expr = value if python_int else tvm.tir.const(value, "uint64")
    extra_expr = tvm.tir.const(extra, "uint64")

    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            if group:
                signals = T.dist.signals(2, kind=T.dist.SignalKind.SRAM_MEMORY, expect="manual")
            else:
                signal = T.dist.signal(kind=T.dist.SignalKind.SRAM_MEMORY, expect="manual")
            T.dist.wait_signal(signals[0] if group else signal, expected_delta=value_expr)
            T.dist.wait_signal(signals[0] if group else signal, expected_delta=extra_expr)

    return main


@tilelang.jit(target="sunmmio")
def memory_integer_delta_kernel(base=127, mode="cast", group=False, through_array=False, world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            if group:
                ready = T.dist.signals(2, kind=T.dist.SignalKind.SRAM_MEMORY, expect="manual")
            else:
                ready = T.dist.signal(kind=T.dist.SignalKind.SRAM_MEMORY, expect="manual")
            if mode == "cast":
                delta = T.Cast("int8", rank_id + base)
            elif mode == "add":
                delta = T.Cast("int8", rank_id) + T.int8(base)
            elif mode == "mul":
                delta = T.Cast("int8", rank_id + 1) * T.int8(base)
            else:
                delta = T.if_then_else(T.Cast("int8", rank_id + base) > 0, 1, T.Cast("int8", rank_id + base))
            if through_array:
                deltas = T.alloc_shared((16,), T.int32)
                deltas[0] = T.Cast("int32", delta)
                T.dist.wait_signal(ready[0] if group else ready, expected_delta=deltas[0])
            else:
                T.dist.wait_signal(ready[0] if group else ready, expected_delta=delta)

    return main


@pytest.mark.parametrize("group", [False, True])
@pytest.mark.parametrize("value,extra", [(2**31 + 1, 0), (2**32 - 1, 0), (2**32 - 2, 1)])
def test_memory_software_representation_preserves_uint32_values(group, value, extra):
    func = memory_wait_kernel.get_tir(value, extra, group, world_size=2)
    result = lower_to_device_tir(func)
    waits = collect_calls(result.device_mod, "tl.dist_wait_signal_")
    assert all(wait.args[2].dtype == "uint64" for wait in waits)
    for wait in waits:
        state = strip_casts(wait.args[2])
        assert state.dtype == "uint32"
        assert state.buffer.scope() == ("shared.rsram" if group else "local.var")


@pytest.mark.parametrize("group", [False, True])
def test_memory_wait_proves_cumulative_expected(group):
    value = 2**32 - 2
    result = lower_to_device_tir(memory_wait_kernel.get_tir(value, 1, group, world_size=2))
    assert not collect_calls(result.device_mod, "tl.dist_check_expected")
    source = codegen_sunmmio_suvm_mlir(result.device_mod)
    _, events = trace_suvm_control_flow(result, source, rank_id=0)
    assert [event[1] for event in events if event[0] == "wait"] == [value, value + 1]
    with pytest.raises(tvm.error.InternalError, match="MEMORY cumulative expected exceeds 4294967295"):
        lower_to_device_tir(memory_wait_kernel.get_tir(value + 1, 1, group, world_size=2))


@pytest.mark.parametrize("delta", [2**31 - 1, 2**31, 2**32 - 1])
def test_memory_python_delta_preserves_uint32_range(delta):
    result = lower_to_device_tir(memory_wait_kernel.get_tir(delta, world_size=2, python_int=True))
    source = codegen_sunmmio_suvm_mlir(result.device_mod)
    _, events = trace_suvm_control_flow(result, source, rank_id=0)
    assert [event[1] for event in events if event[0] == "wait"] == [delta, delta]


def test_memory_python_delta_rejects_overflow():
    with pytest.raises(ValueError, match="expected_delta must fit in uint32"):
        memory_wait_kernel.get_tir(2**32, world_size=2, python_int=True)


@pytest.mark.parametrize("value", [2**32, 2**64 - 1])
def test_memory_wait_rejects_oversized_constant_delta(value):
    with pytest.raises(tvm.error.InternalError, match="MEMORY cumulative expected exceeds 4294967295"):
        lower_to_device_tir(memory_wait_kernel.get_tir(value, world_size=2))


@tilelang.jit(target="sunmmio")
def memory_unroll_kernel(delta, world_size: int = 2):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            signal = T.dist.signal(kind=T.dist.SignalKind.SRAM_MEMORY, expect="manual")
            for _ in T.unroll(3, explicit=True):
                T.dist.wait_signal(signal, expected_delta=T.uint64(delta))

    return main


def test_memory_proof_counts_each_unrolled_wait_once():
    delta = (2**32 - 1) // 3
    result = lower_to_device_tir(memory_unroll_kernel.get_tir(delta))
    assert not collect_calls(result.device_mod, "tl.dist_check_expected")
    with pytest.raises(tvm.error.InternalError, match="MEMORY cumulative expected exceeds 4294967295"):
        lower_to_device_tir(memory_unroll_kernel.get_tir(delta + 1))


@tilelang.jit(target="sunmmio")
def memory_dynamic_loop_kernel(world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId, rounds: T.int32):
        with T.Kernel():
            signal = T.dist.signal(kind=T.dist.SignalKind.SRAM_MEMORY, expect="manual")
            T.dist.wait_signal(signal, expected_delta=T.uint64(2**32 - 2))
            i = T.alloc_var(T.int32, init=0)
            while i < rounds:
                T.dist.wait_signal(signal, expected_delta=1)
                i += 1

    return main


def test_memory_unproven_loop_keeps_only_its_guard():
    result = lower_to_device_tir(memory_dynamic_loop_kernel.get_tir(world_size=2))
    assert len(collect_calls(result.device_mod, "tl.dist_check_expected")) == 1
    loop = collect_nodes(result.device_mod, tvm.tir.While)[0]
    assert collect_calls(single_prim_func(result.device_mod).with_body(loop.body), "tl.dist_check_expected")
    source = codegen_sunmmio_suvm_mlir(result.device_mod)
    _, events = trace_suvm_control_flow(result, source, rank_id=0, rounds=1)
    assert [e[1] for e in events if e[0] == "wait"] == [2**32 - 2, 2**32 - 1]
    with pytest.raises(OverflowError, match="signal expected value overflow"):
        trace_suvm_control_flow(result, source, rank_id=0, rounds=2)


@pytest.mark.parametrize("group", [False, True])
def test_memory_unsigned_extension_generates_extui(group, tmp_path):
    kernel = memory_wait_kernel.get_tir(2**31 + 7, group=group, world_size=2)
    write_sunmmio_codegen_logs(case_name=tmp_path.name, kernel=kernel)
    result = lower_to_device_tir(kernel)
    func = single_prim_func(result.device_mod)

    def consume_wait(node):
        if isinstance(node, tvm.tir.Call) and node.op.same_as(tvm.ir.Op.get("tl.dist_wait_signal_")):
            return node.args[2]

    # Retain and consume the actual interface operand while isolating the
    # scalar/storage backend from communication.
    body = tvm.tir.stmt_functor.ir_transform(func.body, None, consume_wait, ["tir.Call"])
    # Remove the physical-resource request together with the communication.
    isolated = func.with_body(body).without_attr("tl.dist.signal_counts")
    mod = tvm.IRModule({"memory_state": isolated})
    write_sunmmio_codegen_logs(case_name=tmp_path.name, tir_mod=mod)
    source = codegen_sunmmio_suvm_mlir(mod, log_case_name=tmp_path.name)
    assert "arith.extui" in source and "i32 to i64" in source
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-device-validate", "--suvm-to-llvm-pipeline"))


@tilelang.jit(target="sunmmio")
def memory_completion_kernel(initial=0, delta=2**31 + 7, world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            signals = T.dist.signals(2, kind=T.dist.SignalKind.SRAM_MEMORY, expect="manual")
            if initial:
                T.dist.wait_signal(signals[0], expected_delta=T.uint64(initial))
            deltas = T.alloc_shared((16,), T.uint32)
            deltas[0] = T.uint32(delta)
            deltas[1] = T.uint32(0)
            done = T.dist.completion(signals, expected_deltas=deltas[0:2])
            T.dist.wait_all(done)

    return main


def test_memory_completion_snapshot_and_update_use_unsigned_u32():
    result = lower_to_device_tir(memory_completion_kernel.get_tir(world_size=2), capture_passes="tl.LowerDistCommunication")
    initializer = collect_calls(result.pass_snapshot("tl.LowerDistCommunication").mod, "tl.dist_completion_init_")[0]
    for region in initializer.args[:2]:
        assert region.args[0].buffer.dtype == "uint32"
        assert region.args[0].buffer.scope() == "shared.rsram"
    wait_any = collect_calls(result.device_mod, "tl.dist_wait_any_")[0]
    assert wait_any.args[3].args[0].buffer.dtype == "uint32"
    assert int(wait_any.args[2]) == 2
    snapshot = wait_any.args[3].args[0].buffer
    stores = collect_nodes(result.device_mod, tvm.tir.BufferStore, lambda node: node.buffer.data.same_as(snapshot.data))
    assert stores and all(node.value.dtype == "uint32" for node in stores)


def test_memory_completion_proves_expected_before_snapshot():
    initial = 2**32 - 2
    result = lower_to_device_tir(memory_completion_kernel.get_tir(initial=initial, delta=1, world_size=2))
    assert not collect_calls(result.device_mod, "tl.dist_check_expected")
    source = codegen_sunmmio_suvm_mlir(result.device_mod)
    _, events = trace_suvm_control_flow(result, source, signal_values={0: [initial, initial + 1]}, rank_id=0)
    assert [event[-1] for event in events if event[0] == "fetch"] == [initial, initial + 1]
    with pytest.raises(tvm.error.InternalError, match="MEMORY cumulative expected exceeds 4294967295"):
        lower_to_device_tir(memory_completion_kernel.get_tir(initial=initial + 1, delta=1, world_size=2))


@pytest.mark.parametrize(
    "mode,base,valid",
    [
        ("cast", 126, True),
        ("cast", 127, False),
        ("add", 126, True),
        ("add", 127, False),
        ("mul", 63, True),
        ("mul", 64, False),
        ("select", 126, True),
        ("select", 127, False),
    ],
)
@pytest.mark.parametrize("group", [False, True])
@pytest.mark.parametrize("through_array", [False, True])
def test_memory_delta_nonnegative_proof_observes_integer_width(tmp_path, mode, base, valid, group, through_array):
    func = memory_integer_delta_kernel.get_tir(base=base, mode=mode, group=group, through_array=through_array, world_size=2)
    if not valid:
        with pytest.raises(tvm.error.InternalError, match="non-negative"):
            lower_to_device_tir(func)
        return
    result = lower_to_device_tir(func)
    source = codegen_sunmmio_suvm_mlir(result.device_mod, log_ir=False)
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-device-validate"))
    for rank in (0, 1):
        _, events = trace_suvm_control_flow(result, source, rank_id=rank)
        expected = (rank + 1) * base if mode == "mul" else 1 if mode == "select" else rank + base
        assert [e[1] for e in events if e[0] == "wait"] == [expected]


if __name__ == "__main__":
    tilelang.testing.main()
