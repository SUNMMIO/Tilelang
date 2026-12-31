"""Single-scan completion progress through the public DSL and Device TIR."""

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_calls, collect_nodes


def _ordinary_helper(done):
    return T.dist.try_wait_any(done)


@tilelang.jit(target="sunmmio")
def progress_kernel(mode="once", kind=T.dist.SignalKind.DRAM_FLAGREG_INC, world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            signals = T.dist.signals(3, kind=kind, expect="manual")
            deltas = T.alloc_shared((16,), T.int32)
            T.fill(deltas, 1)
            done = T.dist.completion(signals, expected_deltas=deltas[0:3])
            if mode == "once":
                member = T.dist.try_wait_any(done)
                deltas[0] = member
            elif mode == "helper":
                _ordinary_helper(done)
            elif mode == "conditional":
                T.evaluate(T.if_then_else(rank_id == 0, T.dist.try_wait_any(done), -1))
            elif mode == "short_circuit":
                T.evaluate(rank_id == 0 and T.dist.try_wait_any(done) == 0)
            else:
                while T.dist.try_wait_any(done) >= 0:
                    T.evaluate(rank_id)

    return main


@pytest.mark.parametrize("kind", list(T.dist.SignalKind))
def test_probe_lowers_to_a_distinct_six_argument_leaf(kind):
    func = progress_kernel.get_tir(kind=kind, world_size=4)
    assert len(collect_calls(func, "tl.dist_try_wait_any")) == 1
    result = lower_to_device_tir(func, capture_passes="tl.LowerDistCommunication")
    for mod in (result.pass_snapshot("tl.LowerDistCommunication").mod, result.device_mod):
        (leaf,) = collect_calls(mod, "tl.dist_try_wait_any_")
        assert len(leaf.args) == 6 and leaf.dtype == "int32"
        assert leaf.args[0].value == kind.value and int(leaf.args[2]) == 3
        assert not collect_calls(mod, "tl.dist_wait_any_")


def test_only_the_two_pending_state_writes_are_guarded_by_success():
    result = lower_to_device_tir(progress_kernel.get_tir(world_size=4), capture_passes="tl.LowerDistSync")
    mod = result.pass_snapshot("tl.LowerDistSync").mod
    (leaf,) = collect_calls(mod, "tl.dist_try_wait_any_")
    (binding,) = collect_nodes(mod, tvm.tir.LetStmt, lambda stmt: stmt.value.same_as(leaf))
    guard, user_store = binding.body.seq
    assert isinstance(guard, tvm.tir.IfThenElse) and guard.else_case is None
    analyzer = tvm.arith.Analyzer()
    assert analyzer.can_prove_equal(guard.condition, binding.var >= 0)
    clear, decrement = guard.then_case.seq
    pending, count = leaf.args[4].args[0].buffer, leaf.args[5]
    assert clear.buffer.data.same_as(pending.data) and int(clear.value) == 0
    assert analyzer.can_prove_equal(clear.indices[0], binding.var)
    assert decrement.buffer.data.same_as(count.buffer.data)
    assert analyzer.can_prove_equal(decrement.value, count - 1)
    assert user_store.value.same_as(binding.var)  # The caller also receives -1 on a miss.


@tilelang.jit(target="sunmmio")
def reuse_kernel(mode, world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            signals = T.dist.signals(2, expect="manual")
            deltas = T.alloc_shared((16,), T.int32)
            T.fill(deltas, 1)
            for _ in T.serial(2):
                done = T.dist.completion(signals, expected_deltas=deltas[0:2])
                if mode == "undrained":
                    T.dist.try_wait_any(done)
                else:
                    while T.dist.has_pending(done):
                        if mode == "wait_first":
                            T.dist.wait_any(done)
                        T.dist.try_wait_any(done)
                        if mode == "probe_first":
                            T.dist.wait_any(done)

    return main


@pytest.mark.parametrize("mode", ["undrained", "probe_only", "probe_first", "wait_first"])
def test_probe_or_mixed_loop_is_not_a_proof_of_drain(mode):
    with pytest.raises(tvm.error.InternalError, match="drained in that iteration"):
        lower_to_device_tir(reuse_kernel.get_tir(mode, world_size=4))


@pytest.mark.parametrize("mode", ["helper", "conditional", "short_circuit", "while_condition"])
def test_probe_rejects_speculative_placement(mode):
    with pytest.raises((ValueError, tvm.error.InternalError), match=r"try_wait_any.*statement branch"):
        lower_to_device_tir(progress_kernel.get_tir(mode, world_size=4))


def test_probe_requires_completion():
    with pytest.raises(TypeError, match="completion must be created by"):
        T.dist.try_wait_any(None)
