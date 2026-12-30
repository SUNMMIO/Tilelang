"""Distributed send-queue submission tests."""

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.layout import CuteLayout, make_row_major
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import (
    collect_nodes,
    collect_op_names,
)


@tilelang.jit(target="sunmmio")
def explicit_batch_kernel_factory(world_size: int = 1):
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor((64,), placement, T.float32),  # type: ignore
        B: T.MeshTensor((64,), placement, T.float32),  # type: ignore
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            signals = T.dist.signals(2)
            peer = (rank_id + 1) % world_size
            T.dist.put(A[0:32], B[0:32], peer, signal=signals[0])
            T.dist.put(A[32:64], B[32:64], peer, signal=signals[1])
            T.dist.submit()
            T.dist.wait_all(signals)

    return main


@tilelang.jit(target="sunmmio")
def submit_sugar_kernel_factory(world_size: int = 1):
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor((32,), placement, T.float32),  # type: ignore
        B: T.MeshTensor((32,), placement, T.float32),  # type: ignore
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            signal = T.dist.signal()
            T.dist.put(
                A,
                B,
                (rank_id + 1) % world_size,
                signal=signal,
                submit=True,
            )
            T.dist.wait_signal(signal)

    return main


@tilelang.jit(target="sunmmio")
def collective_submit_kernel_factory(world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((4, 8), T.bfloat16)
            dst = T.alloc_shared((world_size, 4, 8), T.bfloat16)
            signal = T.dist.signal()
            T.dist.all_gather(src, dst, signal=signal, submit=True)
            T.dist.wait_signal(signal)

    return main


@tilelang.jit(target="sunmmio")
def barrier_arrive_submit_kernel_factory(world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            signal = T.dist.signal()
            T.dist.barrier_arrive(signal, submit=True)
            T.dist.wait_signal(signal)

    return main


@tilelang.jit(target="sunmmio")
def missing_submit_kernel_factory(world_size: int = 1):
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor((32,), placement, T.float32),  # type: ignore
        B: T.MeshTensor((32,), placement, T.float32),  # type: ignore
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            signal = T.dist.signal()
            T.dist.put(A, B, (rank_id + 1) % world_size, signal=signal)

    return main


@tilelang.jit(target="sunmmio")
def nonempty_sugar_kernel_factory(world_size: int = 1):
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor((32,), placement, T.float32),  # type: ignore
        B: T.MeshTensor((32,), placement, T.float32),  # type: ignore
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            signals = T.dist.signals(2)
            peer = (rank_id + 1) % world_size
            T.dist.put(A, B, peer, signal=signals[0])
            T.dist.put(A, B, peer, signal=signals[1], submit=True)

    return main


@tilelang.jit(target="sunmmio")
def local_empty_submit_kernel_factory(world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((32,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            signal = T.dist.signal()
            T.dist.put(src, dst, rank_id, signal=signal)
            T.dist.submit()

    return main


@tilelang.jit(target="sunmmio")
def cross_iteration_submit_kernel_factory(world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((32,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            signal = T.dist.signal()
            for _ in T.serial(2):
                T.dist.submit()
                T.dist.wait_signal(signal)
                T.dist.put(src, dst, (rank_id + 1) % world_size, signal=signal)
            T.dist.submit()
            T.dist.wait_signal(signal)

    return main


@tilelang.jit(target="sunmmio")
def cross_iteration_while_submit_kernel_factory(world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((32,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            signals = T.dist.signals(1, expect="manual")
            iteration = T.alloc_var(T.int32, init=0)
            while iteration < 2:
                T.dist.submit()
                T.dist.wait_signal(signals[0], expected_delta=T.if_then_else(iteration == 0, 0, 1))
                T.dist.put(src, dst, (rank_id + 1) % world_size, signal=signals[0])
                iteration += 1
            T.dist.submit()
            T.dist.wait_signal(signals[0], expected_delta=1)

    return main


@tilelang.jit(target="sunmmio")
def early_return_kernel_factory(control_flow="if", world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId, stop: T.int32):
        with T.Kernel():
            src = T.alloc_shared((32,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            signal = T.dist.signal()
            step = T.alloc_var(T.int32, init=0)
            T.dist.put(src, dst, (rank_id + 1) % world_size, signal=signal, submit=True)
            if control_flow == "for":
                for _ in T.serial(2):
                    if stop != 0:
                        T.evaluate(tvm.tir.ret(1))
            elif control_flow == "while":
                while step < 2:
                    if stop != 0:
                        T.evaluate(tvm.tir.ret(1))
                    step += 1
            else:
                if stop != 0:
                    T.evaluate(tvm.tir.ret(1))

    return main


@tilelang.jit(target="sunmmio")
def source_lifetime_kernel_factory(mode="submitted_overlap", redundant_submit=False, world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((512,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            signal = T.dist.signal()
            T.dist.put(src[0:32], dst, (rank_id + 1) % world_size, signal=signal)
            if mode == "queued_overlap":
                src[0] = 0
            T.dist.submit()
            if redundant_submit:
                T.dist.submit()
            if mode == "submitted_overlap":
                src[0] = 0
            elif mode == "submitted_disjoint":
                src[256] = 0
            elif mode == "submitted_dma_overlap":
                T.copy(dst, src[0:32])

    return main


@tilelang.jit(target="sunmmio")
def mutable_source_index_kernel_factory(submitted=True, mutate=True, world_size: int = 1):
    @T.prim_func
    def main(initial: T.int32, rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((1024,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            position = T.alloc_var(T.int32, init=initial)
            signal = T.dist.signal(expect="manual")
            T.dist.put(
                src[position * 256 : position * 256 + 32],
                dst,
                (rank_id + 1) % world_size,
                signal=signal,
            )
            if submitted:
                T.dist.submit()
            if mutate:
                position += 1
                src[(position - 1) * 256] = 0
            else:
                src[(position + 1) * 256] = 0
            if not submitted:
                T.dist.submit()

    return main


@pytest.mark.parametrize("submitted", [False, True])
def test_mutable_source_index_update_preserves_source_protection(submitted):
    func = mutable_source_index_kernel_factory.get_tir(submitted=submitted, world_size=2)
    if not submitted:
        with pytest.raises(tvm.error.InternalError, match="modified before its queued batch is submitted"):
            lower_to_device_tir(func)
        return
    result = lower_to_device_tir(func, capture_passes="tl.LowerDistSync")
    for mod in (result.pass_snapshot("tl.LowerDistSync").mod, result.device_mod):
        events = _source_write_events(mod)
        assert "tl.dist_wait_send" in events[events.index("tl.dist_submit_") + 1 : events.index("source_write")]


def _source_write_events(mod):
    events = []
    for node in collect_nodes(mod, (tvm.tir.Evaluate, tvm.tir.BufferStore)):
        if isinstance(node, tvm.tir.BufferStore):
            if node.buffer.name == "src":
                events.append("source_write")
        elif isinstance(node.value, tvm.tir.Call) and isinstance(node.value.op, tvm.ir.Op):
            events.append(node.value.op.name)
    return events


@pytest.mark.parametrize("submitted", [False, True])
def test_unchanged_source_index_keeps_disjoint_access_legal(submitted):
    result = lower_to_device_tir(mutable_source_index_kernel_factory.get_tir(submitted=submitted, mutate=False, world_size=2))
    events = _source_write_events(result.device_mod)
    assert "tl.dist_wait_send" not in events[: events.index("source_write")]


@tilelang.jit(target="sunmmio")
def loop_source_lifetime_kernel_factory(loop_kind="serial", submit_each=True, world_size: int = 1):
    step = 2 if loop_kind == "step" else 1
    inner_count = 2 if loop_kind == "nested" else 1

    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((512,), T.bfloat16)
            dst = T.alloc_shared((512,), T.bfloat16)
            signal = T.dist.signal(expect="manual")
            if loop_kind == "while":
                position = T.alloc_var(T.int32, init=1)
                while position < 4:
                    src[(position - 1) * 32] = 0
                    T.dist.put(
                        src[position * 32 : (position + 1) * 32],
                        dst[position * 32 : (position + 1) * 32],
                        (rank_id + 1) % world_size,
                        signal=signal,
                    )
                    if submit_each:
                        T.dist.submit()
                    position += 1
            else:
                for outer in T.serial(step, 4 * step, step=step):
                    for inner in T.serial(inner_count):
                        offset = (outer * inner_count + inner) * 32
                        src[offset - step * 32] = 0
                        T.dist.put(
                            src[offset : offset + 32],
                            dst[offset : offset + 32],
                            (rank_id + 1) % world_size,
                            signal=signal,
                        )
                        if submit_each:
                            T.dist.submit()
                        if loop_kind == "continue":
                            continue
            if not submit_each:
                T.dist.submit()

    return main


@tilelang.jit(target="sunmmio")
def loop_jump_kernel_factory(jump="break", submit_after_loop=False, world_size: int = 1):
    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((32,), T.bfloat16)
            dst = T.alloc_shared((32,), T.bfloat16)
            signal = T.dist.signal(expect="manual")
            for _ in T.serial(2):
                T.dist.put(src, dst, (rank_id + 1) % world_size, signal=signal)
                if rank_id == 0:
                    if jump == "break":
                        break
                    else:
                        continue
                T.dist.submit()
            if submit_after_loop:
                T.dist.submit()

    return main


def test_explicit_submit_batches_two_puts():
    result = lower_to_device_tir(
        explicit_batch_kernel_factory.get_tir(world_size=4),
        capture_passes=("tl.LowerDistCommunication", "tl.LowerDistSync"),
    )

    lowered_names = collect_op_names(result.pass_snapshot("tl.LowerDistCommunication").mod)
    assert lowered_names.count("tl.dist_put_") == 2
    assert lowered_names.count("tl.dist_submit_") == 1

    injected_names = collect_op_names(result.pass_snapshot("tl.LowerDistSync").mod)
    injected_script = result.pass_snapshot("tl.LowerDistSync").mod.script()
    assert injected_names.count("tl.dist_submit_") == 1
    assert "tl.dist_batch_begin_" not in injected_names
    assert injected_names.count("tl.dist_wait_send") == 1
    first_put = injected_script.index("T.dist_put_(")
    submit = injected_script.index("T.dist_submit_()")
    exit_wait = injected_script.rindex("T.dist_wait_send()")
    assert first_put < submit < exit_wait
    device_script = result.device_mod.script()
    assert device_script.rindex("T.dist_wait_send()") < device_script.index("return 0")
    assert "            T.dist_wait_send()\n        return 0" in device_script


def test_submit_true_marks_one_strict_batch():
    func = submit_sugar_kernel_factory.get_tir(world_size=4)
    frontend_names = collect_op_names(func)
    assert frontend_names.count("tl.dist_batch_begin") == 1
    assert frontend_names.count("tl.dist_submit") == 1

    result = lower_to_device_tir(func, capture_passes="tl.LowerDistSync")
    names = collect_op_names(result.pass_snapshot("tl.LowerDistSync").mod)
    assert names.count("tl.dist_put_") == 1
    assert names.count("tl.dist_submit_") == 1
    assert "tl.dist_batch_begin_" not in names


@pytest.mark.parametrize(
    "factory, send_op, send_count",
    [
        (collective_submit_kernel_factory, "tl.dist_put_", 3),
        (barrier_arrive_submit_kernel_factory, "tl.dist_signal_put_", 3),
    ],
)
def test_collective_submit_true_submits_one_chain(factory, send_op, send_count):
    result = lower_to_device_tir(factory.get_tir(world_size=4), capture_passes="tl.LowerDistSync")
    names = collect_op_names(result.pass_snapshot("tl.LowerDistSync").mod)
    assert names.count(send_op) == send_count
    assert names.count("tl.dist_submit_") == 1


def test_missing_submit_is_rejected():
    with pytest.raises(tvm.error.InternalError, match="send queue is not submitted"):
        lower_to_device_tir(missing_submit_kernel_factory.get_tir(world_size=4))


def test_submit_true_rejects_a_nonempty_queue():
    with pytest.raises(tvm.error.InternalError, match="requires an empty send queue"):
        lower_to_device_tir(nonempty_sugar_kernel_factory.get_tir(world_size=4))


def test_statically_empty_submit_is_removed():
    result = lower_to_device_tir(
        local_empty_submit_kernel_factory.get_tir(world_size=4),
        capture_passes="tl.LowerDistSync",
    )
    names = collect_op_names(result.pass_snapshot("tl.LowerDistSync").mod)
    assert "tl.dist_put_" not in names
    assert "tl.dist_submit_" not in names
    assert "tl.dist_wait_send" not in names


@pytest.mark.parametrize(
    "factory",
    [cross_iteration_submit_kernel_factory, cross_iteration_while_submit_kernel_factory],
)
def test_loop_submit_keeps_a_submission_needed_on_later_iterations(factory):
    result = lower_to_device_tir(
        factory.get_tir(world_size=4),
        capture_passes="tl.LowerDistSync",
    )
    injected = result.pass_snapshot("tl.LowerDistSync").mod
    script = injected.script()
    assert collect_op_names(injected).count("tl.dist_submit_") == 2
    assert "T.dist_submit_()" in script
    assert script.count("T.dist_submit_()") == 2

    device = next(func for func in result.device_mod.functions.values() if isinstance(func, tvm.tir.PrimFunc))
    source_allocations = []
    tvm.tir.stmt_functor.post_order_visit(
        device.body,
        lambda node: source_allocations.append(node) if isinstance(node, tvm.tir.Allocate) and node.buffer_var.name == "src" else None,
    )
    assert len(source_allocations) == 1
    source_ops = []
    tvm.tir.stmt_functor.post_order_visit(
        source_allocations[0].body,
        lambda node: source_ops.append(node.op.name) if isinstance(node, tvm.tir.Call) and isinstance(node.op, tvm.ir.Op) else None,
    )
    assert source_ops[-1] == "tl.dist_wait_send"


def _has_wait_before_return(func_or_mod, return_value):
    found = []
    funcs = func_or_mod.functions.values() if isinstance(func_or_mod, tvm.IRModule) else (func_or_mod,)

    def visit(node):
        if not isinstance(node, tvm.tir.SeqStmt):
            return
        for previous, current in zip(node.seq, node.seq[1:]):
            if (
                isinstance(current, tvm.tir.Evaluate)
                and isinstance(current.value, tvm.tir.Call)
                and current.value.op.same_as(tvm.ir.Op.get("tir.ret"))
                and int(current.value.args[0]) == return_value
            ):
                found.append(
                    isinstance(previous, tvm.tir.Evaluate)
                    and isinstance(previous.value, tvm.tir.Call)
                    and previous.value.op.same_as(tvm.ir.Op.get("tl.dist_wait_send"))
                )

    for func in funcs:
        tvm.tir.stmt_functor.post_order_visit(func.body, visit)
    return bool(found) and all(found)


@pytest.mark.parametrize("control_flow", ["if", "for", "while"])
def test_early_return_is_rejected_at_production_entry(control_flow):
    with pytest.raises(tvm.error.InternalError, match="explicit return/break/continue"):
        lower_to_device_tir(early_return_kernel_factory.get_tir(control_flow, world_size=4))


def test_manual_sender_wait_is_rejected():
    with pytest.raises(RuntimeError, match="inserted automatically"):
        T.dist.wait()


@tilelang.jit(target="sunmmio")
def compound_send_source(op, submitted, world_size: int = 2):
    device_lib = op in ("topk", "exp_refined")
    shape = (1, 512) if device_lib else (256,) if op == "cumsum" else (8, 128)
    dtype = T.bfloat16 if op.startswith("pack") else T.float32
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        remote: T.MeshTensor(shape, placement, dtype, layout=make_row_major(shape)),
        local: T.MeshTensor(shape, placement, dtype, layout=make_row_major(shape)),
        rank: T.dist.RankId,
    ):
        with T.Kernel():
            src = T.alloc_shared(shape, dtype, scope="shared.rsram")
            T.annotate_layout({src: make_row_major(shape)})
            ready = T.dist.signal()
            T.fill(src, T.cast(rank + 1, dtype))
            T.dist.put(src, remote, 1 - rank, signal=ready)
            if submitted:
                T.dist.submit()
            if op == "cumsum":
                T.cumsum(src)
            elif op == "topk":
                values = T.alloc_shared(shape, dtype, scope="shared.rsram")
                indices = T.alloc_shared(shape, T.int32, scope="shared.rsram")
                T.topk(src, values, indices, 8)
            elif op == "exp_refined":
                T.exp_refined(src, src)
            else:
                x = T.alloc_shared((8, 256), dtype, scope="shared.rsram")
                T.annotate_layout({x: make_row_major((8, 256))})
                T.fill(x, T.bfloat16(2))
                if op == "pack_even":
                    T.pack_even(x, src)
                else:
                    T.pack_odd(x, src)
            T.copy(src, local)
            if not submitted:
                T.dist.submit()
            T.dist.wait_signal(ready)

    return main


@pytest.mark.parametrize("op", ["cumsum", "pack_even", "pack_odd", "topk", "exp_refined"])
@pytest.mark.parametrize("submitted", [False, True])
def test_compound_send_source_lifetime(op, submitted):
    kernel = compound_send_source.get_tir(op, submitted, world_size=2)
    if not submitted:
        with pytest.raises(tvm.error.InternalError, match="modified before its queued batch is submitted"):
            lower_to_device_tir(kernel)
        return
    result = lower_to_device_tir(kernel, capture_passes="tl.LowerDistSync")
    for mod in (result.pass_snapshot("tl.LowerDistSync").mod, result.device_mod):
        script = mod.script()
        submit = script.index("T.dist_submit_()")
        write = "device_lib" if op in ("topk", "exp_refined") else f"T.sunmmio_{op}("
        assert script.index("T.dist_wait_send()", submit) < script.index(write, submit)


def test_source_write_before_submit_is_rejected():
    with pytest.raises(tvm.error.InternalError, match="modified before its queued batch is submitted"):
        lower_to_device_tir(source_lifetime_kernel_factory.get_tir(mode="queued_overlap", world_size=4))


@pytest.mark.parametrize("redundant_submit", [False, True])
def test_source_write_after_submit_gets_automatic_wait(redundant_submit):
    result = lower_to_device_tir(
        source_lifetime_kernel_factory.get_tir(mode="submitted_overlap", redundant_submit=redundant_submit, world_size=4),
        capture_passes="tl.LowerDistSync",
    )
    for mod in (result.pass_snapshot("tl.LowerDistSync").mod, result.device_mod):
        script = mod.script()
        assert collect_op_names(mod).count("tl.dist_submit_") == 1
        submit = script.index("T.dist_submit_()")
        wait = script.index("T.dist_wait_send()", submit)
        store = script.index("src[0] =", submit)
        assert submit < wait < store


@pytest.mark.parametrize("redundant_submit", [False, True])
def test_disjoint_source_write_keeps_wait_at_scope_exit(redundant_submit):
    result = lower_to_device_tir(
        source_lifetime_kernel_factory.get_tir(mode="submitted_disjoint", redundant_submit=redundant_submit, world_size=4),
        capture_passes="tl.LowerDistSync",
    )
    script = result.pass_snapshot("tl.LowerDistSync").mod.script()
    submit = script.index("T.dist_submit_()")
    store = script.index("src[256] =", submit)
    wait = script.index("T.dist_wait_send()", submit)
    assert submit < store < wait


def test_async_source_write_after_submit_gets_automatic_wait():
    result = lower_to_device_tir(
        source_lifetime_kernel_factory.get_tir(mode="submitted_dma_overlap", world_size=4),
        capture_passes="tl.LowerDistSync",
    )
    script = result.pass_snapshot("tl.LowerDistSync").mod.script()
    submit = script.index("T.dist_submit_()")
    wait = script.index("T.dist_wait_send()", submit)
    copy_loop = script.index("for i in", submit)
    assert submit < wait < copy_loop
    assert "T.dist_wait_send()" not in script[copy_loop:]


@pytest.mark.parametrize("loop_kind", ["serial", "step", "nested", "continue", "while"])
def test_loop_carried_source_overwrite_waits_for_previous_iteration(loop_kind):
    if loop_kind == "continue":
        with pytest.raises(tvm.error.InternalError, match="explicit return/break/continue"):
            lower_to_device_tir(loop_source_lifetime_kernel_factory.get_tir(loop_kind=loop_kind, world_size=4))
        return
    result = lower_to_device_tir(
        loop_source_lifetime_kernel_factory.get_tir(loop_kind=loop_kind, world_size=4),
        capture_passes="tl.LowerDistSync",
    )
    for mod in (result.pass_snapshot("tl.LowerDistSync").mod, result.device_mod):
        protected_stores = []
        for seq in collect_nodes(mod, tvm.tir.SeqStmt):
            for index, stmt in enumerate(seq.seq):
                if not isinstance(stmt, tvm.tir.BufferStore) or stmt.buffer.name != "src":
                    continue
                previous = seq.seq[index - 1] if index else None
                protected_stores.append(
                    isinstance(previous, tvm.tir.Evaluate)
                    and isinstance(previous.value, tvm.tir.Call)
                    and previous.value.op.same_as(tvm.ir.Op.get("tl.dist_wait_send"))
                )
        assert protected_stores and all(protected_stores)


@pytest.mark.parametrize("loop_kind", ["serial", "step", "nested", "continue", "while"])
def test_loop_carried_source_overwrite_before_submit_is_rejected(loop_kind):
    message = "explicit return/break/continue" if loop_kind == "continue" else "modified before its queued batch is submitted"
    with pytest.raises(tvm.error.InternalError, match=message):
        lower_to_device_tir(loop_source_lifetime_kernel_factory.get_tir(loop_kind=loop_kind, submit_each=False, world_size=4))


def _dist_leaf(name, *args):
    return tvm.tir.Evaluate(tvm.tir.call_intrin("handle", tvm.ir.Op.get("tl." + name), *args))


def _queued_signal_put():
    return _dist_leaf("dist_signal_put_", 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))


def _encoded_region(buffer, access_mask):
    return tvm.tir.Call(
        "handle",
        tvm.ir.Op.get("tl.tileop.region"),
        [buffer[0], access_mask, buffer.shape[0]],
    )


def _local_source_loop(jump, submitted):
    src = tvm.tir.decl_buffer((32,), "bfloat16", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((32,), "bfloat16", name="dst", scope="shared.rsram")
    statements = [
        _dist_leaf(
            "dist_put_",
            _encoded_region(src, 1),
            _encoded_region(dst, 2),
            1,
            "sram_flagreg_inc",
            0,
            tvm.tir.const(0, "uint8"),
        )
    ]
    if submitted:
        statements.append(_dist_leaf("dist_submit_"))
    statements.append(_loop_jump(jump))
    body = tvm.tir.Allocate(src.data, src.dtype, src.shape, True, tvm.tir.SeqStmt(statements))
    loop = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 2, tvm.tir.ForKind.SERIAL, body)
    return tvm.tir.Allocate(dst.data, dst.dtype, dst.shape, True, loop)


def _inject_queue_body(body, params=(), **attrs):
    core = tvm.te.thread_axis((0, 4), "blockIdx.x")
    body = tvm.tir.SeqStmt(
        [
            tvm.tir.AttrStmt(core, "thread_extent", 4, body),
            tvm.tir.Evaluate(tvm.tir.ret(0)),
        ]
    )
    func = tvm.tir.PrimFunc(params, body).with_attr("tl.dist.world_size", 4)
    for key, value in attrs.items():
        func = func.with_attr(key, value)
    mod = tilelang.transform.LowerDistSync()(tvm.IRModule({"main": func}))
    return mod["main"]


@pytest.mark.parametrize("stride", [3968, 4096])
@pytest.mark.parametrize("submitted", [False, True])
@pytest.mark.parametrize("scope,layout_key", [("shared.rsram", "layout_map"), ("global", "global_layout_map")])
def test_sender_checks_layout_before_excluding_disjoint_rows(stride, submitted, scope, layout_key):
    # The numeric envelopes are disjoint in logical coordinates. A DMA
    # write to row 1 may nevertheless overwrite the tail of row 0.
    src = tvm.tir.decl_buffer((5, 4096), "int32", name="src", scope=scope)
    dst = tvm.tir.decl_buffer((1, 4096), "int32", name="dst", scope="shared.rsram")
    layout = CuteLayout([5, 4096], [5, 4096], [stride, 1], [1, 1])._inner

    def row(buf, access, index):
        return tvm.tir.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [buf[index, 0], access, 1, 4096])

    put = _dist_leaf("dist_put_", row(src, 1, 0), row(dst, 2, 0), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    submit = _dist_leaf("dist_submit_")
    unit = tvm.tir.Call("handle", tvm.ir.Op.get("tl.odma_unit"), [tvm.tir.StringImm("odma0")])
    copy = _dist_leaf("dma_copy", row(dst, 1, 0), row(src, 2, 1), 0, unit)
    body = tvm.tir.SeqStmt([put, submit, copy] if submitted else [put, copy, submit])

    def lower():
        return _inject_queue_body(body, [src.data, dst.data], **{layout_key: {src: layout}})

    if stride == 3968 and not submitted:
        with pytest.raises(tvm.error.InternalError, match="source is modified"):
            lower()
        return
    events = _source_write_events(lower())
    assert events.count("tl.dist_wait_send") == 1
    assert (events.index("tl.dist_wait_send") < events.index("tl.dma_copy")) == (stride == 3968)


@pytest.mark.parametrize("control_flow", ["if", "for", "while"])
def test_sender_wait_before_explicit_return_in_single_pass(control_flow):
    stop = tvm.tir.Var("stop", "int32")
    exit_body = tvm.tir.IfThenElse(stop != 0, tvm.tir.Evaluate(tvm.tir.ret(1)), None)
    if control_flow != "if":
        exit_body = _queue_loop(control_flow, exit_body)
    func = _inject_queue_body(
        tvm.tir.SeqStmt([_queued_signal_put(), _dist_leaf("dist_submit_"), exit_body]),
        [stop],
    )
    assert _has_wait_before_return(func, 1)


@pytest.mark.parametrize("submitted", [False, True])
def test_continue_source_overwrite_lifetime_in_single_pass(submitted):
    src = tvm.tir.decl_buffer((32,), "bfloat16", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((32,), "bfloat16", name="dst", scope="shared.rsram")
    send = _dist_leaf("dist_put_", _encoded_region(src, 1), _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    statements = [tvm.tir.BufferStore(src, tvm.tir.const(0, "bfloat16"), [0]), send]
    if submitted:
        statements.append(_dist_leaf("dist_submit_"))
    statements.append(_loop_jump("continue"))
    loop = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 2, tvm.tir.ForKind.SERIAL, tvm.tir.SeqStmt(statements))
    body = tvm.tir.Allocate(src.data, src.dtype, src.shape, True, tvm.tir.Allocate(dst.data, dst.dtype, dst.shape, True, loop))
    if not submitted:
        with pytest.raises(tvm.error.InternalError, match="modified before its queued batch is submitted"):
            _inject_queue_body(body)
        return
    func = _inject_queue_body(body)
    loop = collect_nodes(func, tvm.tir.For)[0]
    seq = loop.body.seq
    store_index = next(i for i, stmt in enumerate(seq) if isinstance(stmt, tvm.tir.BufferStore))
    assert store_index > 0 and seq[store_index - 1].value.op.same_as(tvm.ir.Op.get("tl.dist_wait_send"))


@pytest.mark.parametrize("submitted", [False, True])
@pytest.mark.parametrize("index_write", ["alias", "async"])
@pytest.mark.parametrize("payload_write", ["store", "async"])
def test_index_storage_writes_preserve_queued_and_inflight_sources(submitted, index_write, payload_write):
    src = tvm.tir.decl_buffer((128,), "bfloat16", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((32,), "bfloat16", name="dst", scope="shared.rsram")
    index_scope = "shared.rsram" if index_write == "async" else "local.var"
    index = tvm.tir.decl_buffer((32,), "int32", name="index", scope=index_scope)
    alias = tvm.tir.decl_buffer(index.shape, index.dtype, name="alias", scope=index_scope, data=index.data)
    seed = tvm.tir.decl_buffer((32,), "int32", name="seed", scope="global")

    def region(buffer, access, start=0):
        return tvm.tir.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [buffer[start], access, 32])

    def copy(source, destination):
        unit = tvm.tir.Call("handle", tvm.ir.Op.get("tl.odma_unit"), [tvm.tir.StringImm("odma0")])
        return _dist_leaf("dma_copy", source, destination, 0, unit)

    statements = [
        _dist_leaf(
            "dist_put_",
            region(src, 1, index[0] * 32),
            region(dst, 2),
            1,
            "sram_flagreg_inc",
            0,
            tvm.tir.const(0, "uint8"),
        )
    ]
    if submitted:
        statements.append(_dist_leaf("dist_submit_"))
    statements.append(copy(region(seed, 1), region(index, 2)) if index_write == "async" else tvm.tir.BufferStore(alias, alias[0] + 1, [0]))
    position = (index[0] - 1) * 32
    statements.append(
        copy(region(dst, 1), region(src, 2, position))
        if payload_write == "async"
        else tvm.tir.BufferStore(src, tvm.tir.const(0, "bfloat16"), [position])
    )
    if not submitted:
        statements.append(_dist_leaf("dist_submit_"))
    body = tvm.tir.SeqStmt(statements)
    params = [src.data, dst.data, index.data, seed.data]
    if not submitted:
        with pytest.raises(tvm.error.InternalError, match="modified before its queued batch is submitted"):
            _inject_queue_body(body, params)
        return
    func = _inject_queue_body(body, params)
    events = _source_write_events(func)
    overwrite = events.index("source_write") if payload_write == "store" else len(events) - 1 - events[::-1].index("tl.dma_copy")
    assert "tl.dist_wait_send" in events[events.index("tl.dist_submit_") + 1 : overwrite]


@pytest.mark.parametrize(
    "mode", ["unique", "skipped-submit", "empty-batch", "continue-before", "continue-after", "current", "outer", "queued"]
)
def test_cross_iteration_source_provenance(mode):
    src = tvm.tir.decl_buffer((1024,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((256,), "int32", name="dst", scope="shared.rsram")
    i = tvm.tir.Var("i", "int32")
    # Skipping the middle submit leaves iteration 0 live when iteration 2
    # reuses its slot. A continue after submit has already drained iteration 0.
    reuse = mode in ("skipped-submit", "empty-batch", "continue-before", "continue-after")
    start = (i % 2 if reuse else i) * 256

    def region(buffer, access, offset):
        return tvm.tir.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [buffer[offset], access, 256])

    def put(offset):
        return _dist_leaf("dist_put_", region(src, 1, offset), region(dst, 2, 0), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))

    unit = tvm.tir.Call("handle", tvm.ir.Op.get("tl.odma_unit"), [tvm.tir.StringImm("odma0")])
    write = _dist_leaf("dma_copy", region(dst, 1, 0), region(src, 2, start), 0, unit)
    send = put(start)
    if mode not in ("queued", "empty-batch"):
        send = tvm.tir.SeqStmt([send, _dist_leaf("dist_submit_")])
    if mode == "empty-batch":
        # The submit runs every iteration, but iteration 1 enqueues nothing.
        body = [write, tvm.tir.IfThenElse(i != 1, send, None), _dist_leaf("dist_submit_")]
    elif mode in ("continue-before", "continue-after"):
        jump = tvm.tir.IfThenElse(i == 1, _loop_jump("continue"), None)
        body = [write, jump, send] if mode == "continue-before" else [write, send, jump]
    else:
        conditional = tvm.tir.IfThenElse(i != 1, send, None)
        body = [conditional, write] if mode in ("current", "queued") else [write, conditional]
    loop = tvm.tir.For(i, 0, 4, tvm.tir.ForKind.SERIAL, tvm.tir.SeqStmt(body))
    if mode == "outer":
        # An independent send is already in flight when this loop starts.
        loop = tvm.tir.SeqStmt([put(0), _dist_leaf("dist_submit_"), loop])
    if mode == "queued":
        with pytest.raises(tvm.error.InternalError, match="modified before its queued batch is submitted"):
            _inject_queue_body(tvm.tir.SeqStmt([loop, _dist_leaf("dist_submit_")]), [src.data, dst.data])
        return
    func = _inject_queue_body(loop, [src.data, dst.data])
    events = _source_write_events(func)
    copy = events.index("tl.dma_copy")
    needs_wait = mode not in ("unique", "continue-after")
    assert (copy > 0 and events[copy - 1] == "tl.dist_wait_send") == needs_wait
    assert not any(a == "tl.dist_wait_send" and b == "tl.dist_submit_" for a, b in zip(events, events[1:]))


@pytest.mark.parametrize("mode", ["empty", "conditional", "zero-trip", "both-branches", "unconditional"])
def test_only_nonempty_submit_releases_previous_source(mode):
    src = tvm.tir.decl_buffer((32,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((32,), "int32", name="dst", scope="shared.rsram")
    active = tvm.tir.Var("active", "int32")
    send = _dist_leaf("dist_put_", _encoded_region(src, 1), _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    body = [send, _dist_leaf("dist_submit_")]
    if mode in ("conditional", "both-branches"):
        otherwise = _queued_signal_put() if mode == "both-branches" else None
        body.append(tvm.tir.IfThenElse(active != 0, _queued_signal_put(), otherwise))
    elif mode == "zero-trip":
        body.append(tvm.tir.For(tvm.tir.Var("i", "int32"), 0, active, tvm.tir.ForKind.SERIAL, _queued_signal_put()))
    elif mode == "unconditional":
        body.append(_queued_signal_put())
    body.extend([_dist_leaf("dist_submit_"), tvm.tir.BufferStore(src, tvm.tir.const(0, "int32"), [0])])
    events = _source_write_events(_inject_queue_body(tvm.tir.SeqStmt(body), [src.data, dst.data, active]))
    assert events.count("tl.dist_submit_") == (1 if mode == "empty" else 2)
    last_submit = len(events) - 1 - events[::-1].index("tl.dist_submit_")
    write = events.index("source_write")
    assert events.count("tl.dist_wait_send") == 1
    wait = events.index("tl.dist_wait_send")
    assert last_submit < wait
    assert (wait < write) == (mode in ("empty", "conditional", "zero-trip"))


@pytest.mark.parametrize("first", [0, 256], ids=["old-source", "new-source"])
def test_optional_payload_waits_once_at_first_conflicting_write(first):
    src = tvm.tir.decl_buffer((768,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((256,), "int32", name="dst", scope="shared.rsram")
    active = tvm.tir.Var("active", "int32")

    def put(offset):
        region = tvm.tir.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [src[offset], 1, 256])
        return _dist_leaf("dist_put_", region, _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))

    def write(offset):
        return tvm.tir.BufferStore(src, tvm.tir.const(0, "int32"), [offset])

    body = tvm.tir.SeqStmt(
        [
            put(0),
            _dist_leaf("dist_submit_"),
            tvm.tir.IfThenElse(active != 0, put(256), None),
            _dist_leaf("dist_submit_"),
            write(512),  # Disjoint from both candidates.
            write(first),
            write(256 - first),  # One drain released whichever batch was live.
        ]
    )
    events = _source_write_events(_inject_queue_body(body, [src.data, dst.data, active]))
    assert events == [
        "tl.dist_put_",
        "tl.dist_submit_",
        "tl.dist_put_",
        "tl.dist_submit_",
        "source_write",
        "tl.dist_wait_send",
        "source_write",
        "source_write",
        "tir.ret",
    ]


@pytest.mark.parametrize("mode", ["unique", "wrap-inner", "wrap-outer", "second-write", "unconditional"])
def test_nested_linearized_send_slots(mode):
    # Each peer owns three slots. The fourth outer iteration normally
    # drains the pipeline without writing. Allow a spare element for the
    # negative case where that iteration aliases the next peer's slot.
    src = tvm.tir.decl_buffer((13, 32), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((1, 32), "int32", name="dst", scope="shared.rsram")
    chunk, peer = tvm.tir.Var("chunk", "int32"), tvm.tir.Var("peer", "int32")
    owner = (peer + 1) % (2 if mode == "wrap-inner" else 4)
    slot = owner * 3 + chunk

    def region(buf, access, index):
        return tvm.tir.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [buf[index, 0], access, 1, 32])

    def write(index):
        unit = tvm.tir.Call("handle", tvm.ir.Op.get("tl.odma_unit"), [tvm.tir.StringImm("odma0")])
        return _dist_leaf("dma_copy", region(dst, 1, 0), region(src, 2, index), 0, unit)

    writes = [write(slot)]
    if mode == "second-write":
        # Same numeric envelope as the safe write but a different residue.
        writes.append(write(owner * 3 + (chunk + 2) % 3))
    send = _dist_leaf("dist_put_", region(src, 1, slot), region(dst, 2, 0), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    batch = tvm.tir.SeqStmt([send, _dist_leaf("dist_submit_")])
    # Leave the first source live even across several skipped submissions.
    issue = tvm.tir.IfThenElse(tvm.tir.all(chunk == 0, peer == 0), batch, None)
    inner = tvm.tir.For(peer, 0, 4, tvm.tir.ForKind.SERIAL, tvm.tir.SeqStmt([*writes, issue]))
    outer_body = inner if mode in ("wrap-outer", "unconditional") else tvm.tir.IfThenElse(chunk < 3, inner, None)
    outer = tvm.tir.For(chunk, 0, 3 if mode == "unconditional" else 4, tvm.tir.ForKind.SERIAL, outer_body)
    func = _inject_queue_body(outer, [src.data, dst.data])
    events = _source_write_events(func)
    needs_wait = mode not in ("unique", "unconditional")
    assert ("tl.dist_wait_send" in events[: events.index("tl.dma_copy")]) == needs_wait
    assert events[-2:] == ["tl.dist_wait_send", "tir.ret"]


def test_loop_carried_source_preserves_invariant_disjoint_dimensions():
    src = tvm.tir.decl_buffer((16, 128), "bfloat16", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((16, 128), "bfloat16", name="dst", scope="shared.rsram")
    i = tvm.tir.Var("i", "int32")

    def region(buffer, access):
        return tvm.tir.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [buffer[0, i * 32], access, 1, 32])

    loop = tvm.tir.For(
        i,
        1,
        3,
        tvm.tir.ForKind.SERIAL,
        tvm.tir.SeqStmt(
            [
                tvm.tir.BufferStore(src, tvm.tir.const(0, "bfloat16"), [8, (i - 1) * 32]),
                _dist_leaf("dist_put_", region(src, 1), region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8")),
                _dist_leaf("dist_submit_"),
            ]
        ),
    )
    func = _inject_queue_body(loop, [src.data, dst.data])
    # Only the final drain is needed: row 8 is
    # in a different physical tile from every previous send, even as the column changes each round.
    assert collect_op_names(func).count("tl.dist_wait_send") == 1


def test_loop_local_let_address_is_not_reused_as_previous_iteration_value():
    src = tvm.tir.decl_buffer((128,), "bfloat16", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((128,), "bfloat16", name="dst", scope="shared.rsram")
    i = tvm.tir.Var("i", "int32")
    offset = tvm.tir.Var("offset", "int32")

    def region(buffer, access):
        return tvm.tir.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [buffer[offset], access, 32])

    store = tvm.tir.BufferStore(src, tvm.tir.const(0, "bfloat16"), [offset - 32])
    body = tvm.tir.LetStmt(
        offset,
        i * 32,
        tvm.tir.SeqStmt(
            [
                store,
                _dist_leaf("dist_put_", region(src, 1), region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8")),
                _dist_leaf("dist_submit_"),
            ]
        ),
    )
    func = _inject_queue_body(tvm.tir.For(i, 1, 3, tvm.tir.ForKind.SERIAL, body), [src.data, dst.data])
    loops = collect_nodes(func, tvm.tir.For)
    assert len(loops) == 1
    assert isinstance(loops[0].body, tvm.tir.LetStmt)
    statements = loops[0].body.body.seq
    assert statements[0].value.op.same_as(tvm.ir.Op.get("tl.dist_wait_send"))
    assert tvm.ir.structural_equal(statements[1], store)


@pytest.mark.parametrize("strict_batch", [False, True])
def test_early_return_rejects_unsubmitted_queue(strict_batch):
    stop = tvm.tir.Var("stop", "int32")
    statements = [_queued_signal_put()]
    if strict_batch:
        statements.insert(0, _dist_leaf("dist_batch_begin_"))
    statements.extend(
        [
            tvm.tir.IfThenElse(stop != 0, tvm.tir.Evaluate(tvm.tir.ret(1)), None),
            _dist_leaf("dist_submit_"),
            _dist_leaf("dist_wait_send"),
        ]
    )
    with pytest.raises(tvm.error.InternalError, match="before return"):
        _inject_queue_body(tvm.tir.SeqStmt(statements), [stop])


def test_unreachable_put_does_not_affect_exit_validation():
    func = _inject_queue_body(
        tvm.tir.SeqStmt(
            [
                _queued_signal_put(),
                _dist_leaf("dist_submit_"),
                tvm.tir.Evaluate(tvm.tir.ret(1)),
                _queued_signal_put(),
            ]
        )
    )
    assert _has_wait_before_return(func, 1)


def test_returned_branch_does_not_add_wait_to_completed_branch():
    stop = tvm.tir.Var("stop", "int32")
    func = _inject_queue_body(
        tvm.tir.SeqStmt(
            [
                _queued_signal_put(),
                _dist_leaf("dist_submit_"),
                tvm.tir.IfThenElse(
                    stop != 0,
                    tvm.tir.Evaluate(tvm.tir.ret(1)),
                    _dist_leaf("dist_wait_send"),
                ),
                tvm.tir.Evaluate(tvm.tir.ret(2)),
            ]
        ),
        [stop],
    )
    assert _has_wait_before_return(func, 1)
    # One early-exit wait and one explicit else-branch wait.
    assert collect_op_names(func).count("tl.dist_wait_send") == 2
    assert not _has_wait_before_return(func, 2)


@pytest.mark.parametrize("loop_kind", ["for", "while"])
def test_early_return_accounts_for_in_flight_loop_backedge(loop_kind):
    stop = tvm.tir.Var("stop", "int32")
    body = tvm.tir.SeqStmt(
        [
            tvm.tir.IfThenElse(stop != 0, tvm.tir.Evaluate(tvm.tir.ret(1)), None),
            _queued_signal_put(),
            _dist_leaf("dist_submit_"),
        ]
    )
    if loop_kind == "for":
        body = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 2, tvm.tir.ForKind.SERIAL, body)
    else:
        body = tvm.tir.While(stop < 2, body)
    func = _inject_queue_body(
        tvm.tir.SeqStmt(
            [
                body,
                _dist_leaf("dist_wait_send"),
            ]
        ),
        [stop],
    )
    assert _has_wait_before_return(func, 1)


def _loop_jump(jump):
    return tvm.tir.Evaluate(tvm.tir.call_intrin("int32", "tir." + jump + "_loop"))


def _queue_loop(loop_kind, body):
    if loop_kind == "for":
        return tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 2, tvm.tir.ForKind.SERIAL, body)
    counter = tvm.tir.decl_buffer((1,), "int32", name="step", scope="local")
    loop = tvm.tir.While(
        counter[0] < 2,
        tvm.tir.SeqStmt([tvm.tir.BufferStore(counter, counter[0] + 1, [0]), body]),
    )
    return tvm.tir.Allocate(
        counter.data,
        counter.dtype,
        [1],
        True,
        tvm.tir.SeqStmt([tvm.tir.BufferStore(counter, 0, [0]), loop]),
    )


@pytest.mark.parametrize(
    "mode,wait_before_write",
    [
        ("zero", True),
        ("one", False),
        ("many", False),
        ("conditional", True),
        ("nested", False),
        ("dynamic", True),
        ("nonunit", True),
        ("wrap", True),
        ("break", True),
        ("continue", True),
    ],
)
def test_loop_exit_batch_occupancy(mode, wait_before_write):
    src = tvm.tir.decl_buffer((32,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((32,), "int32", name="dst", scope="shared.rsram")
    active = tvm.tir.Var("active", "int32")
    send = _dist_leaf("dist_put_", _encoded_region(src, 1), _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    extent = {"zero": 0, "one": 1, "dynamic": active}.get(mode, 3)
    enqueue = _queued_signal_put()
    if mode == "conditional":
        enqueue = tvm.tir.IfThenElse(active != 0, enqueue, None)
    elif mode in ("break", "continue"):
        enqueue = tvm.tir.SeqStmt([tvm.tir.IfThenElse(active != 0, _loop_jump(mode), None), enqueue])
    elif mode == "nested":
        enqueue = _queue_loop("for", enqueue)
    start = 2**31 - 2 if mode == "wrap" else 1
    step = 2 if mode == "nonunit" else None
    loop = tvm.tir.For(tvm.tir.Var("peer", "int32"), start, extent, tvm.tir.ForKind.SERIAL, enqueue, step=step)
    write = tvm.tir.BufferStore(src, tvm.tir.const(0, "int32"), [0])
    body = tvm.tir.SeqStmt([send, _dist_leaf("dist_submit_"), loop, _dist_leaf("dist_submit_"), write])
    events = _source_write_events(_inject_queue_body(body, [src.data, dst.data, active]))
    assert events.count("tl.dist_submit_") == (1 if mode == "zero" else 2)
    assert events.count("tl.dist_wait_send") == 1
    assert (events.index("tl.dist_wait_send") < events.index("source_write")) == wait_before_write


@pytest.mark.parametrize("guard", ["lt", "ne", "add", "else", "skipped", "dynamic", "continue", "wrap"])
def test_last_iteration_does_not_flow_to_loop_header(guard):
    src = tvm.tir.decl_buffer((32,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((32,), "int32", name="dst", scope="shared.rsram")
    i = tvm.tir.Var("i", "int32")
    n = tvm.tir.Var("n", "int32")
    send = _dist_leaf("dist_put_", _encoded_region(src, 1), _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    drain = tvm.tir.SeqStmt([_queued_signal_put(), _dist_leaf("dist_submit_")])
    write = tvm.tir.BufferStore(src, tvm.tir.const(0, "int32"), [0])
    # For range(3, 7) the false path of i < 6 cannot reach a later iteration.
    condition = {
        "ne": i != 6,
        "add": i + 1 < 7,
        "skipped": i < 5,
        "dynamic": i < n,
        "wrap": tvm.tir.Cast("uint8", i + 252) < 2,
    }.get(guard, i < 6)
    body = [write, send, _dist_leaf("dist_submit_")]
    if guard == "continue":
        body.append(tvm.tir.IfThenElse(i == 4, _loop_jump("continue"), None))
    if guard == "else":
        body.append(tvm.tir.IfThenElse(i == 6, tvm.tir.Evaluate(0), drain))
    else:
        body.append(tvm.tir.IfThenElse(condition, drain, None))
    loop = tvm.tir.For(i, 3, 4, tvm.tir.ForKind.SERIAL, tvm.tir.SeqStmt(body))
    # The last iteration still owns the source when control leaves the loop.
    reuse = tvm.tir.BufferStore(src, tvm.tir.const(1, "int32"), [0])
    func = _inject_queue_body(tvm.tir.SeqStmt([loop, reuse]), [src.data, dst.data, n])
    events = _source_write_events(func)
    assert events[-3:] == ["tl.dist_wait_send", "source_write", "tir.ret"]
    assert events.count("tl.dist_submit_") == 2
    assert (events[0] == "tl.dist_wait_send") == (guard in ("skipped", "dynamic", "continue", "wrap"))


@pytest.mark.parametrize("trips", [2, 5])
@pytest.mark.parametrize("barrier_mode", ["matching", "skipped", "last-only"])
def test_first_iteration_correlates_send_and_barrier(trips, barrier_mode):
    src = tvm.tir.decl_buffer((32,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((32,), "int32", name="dst", scope="shared.rsram")
    i = tvm.tir.Var("i", "int32")
    put = _dist_leaf("dist_put_", _encoded_region(src, 1), _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    send = tvm.tir.SeqStmt([put, _dist_leaf("dist_submit_")])
    barrier = tvm.tir.SeqStmt([_queued_signal_put(), _dist_leaf("dist_submit_")])
    write = tvm.tir.BufferStore(src, tvm.tir.const(1, "int32"), [0])
    # A last-only barrier covers the sole send for two trips, but the
    # intermediate iterations of a longer loop still need protection.
    guard = {"matching": i > 0, "skipped": i > 2, "last-only": i == trips - 1}[barrier_mode]
    body = tvm.tir.SeqStmt(
        [
            tvm.tir.IfThenElse(i > 0, send, None),
            tvm.tir.IfThenElse(guard, barrier, None),
            write,
        ]
    )
    loop = tvm.tir.For(i, 0, trips, tvm.tir.ForKind.SERIAL, body)
    events = _source_write_events(_inject_queue_body(loop, [src.data, dst.data]))
    assert events.count("tl.dist_submit_") == 2
    hazard = barrier_mode == "skipped" or (barrier_mode == "last-only" and trips > 2)
    assert (events[events.index("source_write") - 1] == "tl.dist_wait_send") == hazard
    if not hazard:
        assert events[-2:] == ["tl.dist_wait_send", "tir.ret"]


def test_single_trip_has_no_backedge_to_the_first_write():
    src = tvm.tir.decl_buffer((32,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((32,), "int32", name="dst", scope="shared.rsram")
    write = tvm.tir.BufferStore(src, tvm.tir.const(0, "int32"), [0])
    send = _dist_leaf("dist_put_", _encoded_region(src, 1), _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    body = tvm.tir.SeqStmt([write, send, _dist_leaf("dist_submit_")])
    loop = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 1, tvm.tir.ForKind.SERIAL, body)
    events = _source_write_events(_inject_queue_body(loop, [src.data, dst.data]))
    assert events == ["source_write", "tl.dist_put_", "tl.dist_submit_", "tl.dist_wait_send", "tir.ret"]


def test_consuming_empty_loop_result_does_not_drain_live_payload():
    src = tvm.tir.decl_buffer((32,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((32,), "int32", name="dst", scope="shared.rsram")
    send = _dist_leaf("dist_put_", _encoded_region(src, 1), _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    # The first iteration submits the payload. The remaining submits consume
    # empty handles, so the write still needs a local completion wait.
    loop = _queue_loop("for", _dist_leaf("dist_submit_"))
    write = tvm.tir.BufferStore(src, tvm.tir.const(0, "int32"), [0])
    body = tvm.tir.SeqStmt([send, loop, _dist_leaf("dist_submit_"), write])
    events = _source_write_events(_inject_queue_body(body, [src.data, dst.data]))
    assert events == ["tl.dist_put_", "tl.dist_submit_", "tl.dist_submit_", "tl.dist_wait_send", "source_write", "tir.ret"]


@pytest.mark.parametrize("loop_kind", ["for", "while"])
def test_statically_empty_loop_submit_is_removed(loop_kind):
    loop = _queue_loop(loop_kind, _dist_leaf("dist_submit_"))
    body = tvm.tir.SeqStmt([loop, _queued_signal_put(), _dist_leaf("dist_submit_")])
    names = collect_op_names(_inject_queue_body(body))
    assert names.count("tl.dist_submit_") == 1
    assert names.count("tl.dist_signal_put_") == 1


@pytest.mark.parametrize("loop_kind", ["for", "while"])
def test_empty_loop_submit_is_removed_without_losing_exit_drain(loop_kind):
    loop = _queue_loop(loop_kind, _dist_leaf("dist_submit_"))
    body = tvm.tir.SeqStmt([_queued_signal_put(), _dist_leaf("dist_submit_"), loop])
    names = collect_op_names(_inject_queue_body(body))
    assert names.count("tl.dist_submit_") == 1
    assert names.count("tl.dist_wait_send") == 1
    assert names.index("tl.dist_submit_") < names.index("tl.dist_wait_send")


@pytest.mark.parametrize("jump", ["break", "continue"])
@pytest.mark.parametrize("submit_after_loop", [False, True])
def test_loop_jump_submission_is_rejected_at_production_entry(jump, submit_after_loop):
    func = loop_jump_kernel_factory.get_tir(jump, submit_after_loop, world_size=4)
    with pytest.raises(tvm.error.InternalError, match="explicit return/break/continue"):
        lower_to_device_tir(func)


@pytest.mark.parametrize("jump", ["break", "continue"])
def test_loop_jump_waits_before_releasing_local_source(jump):
    script = _inject_queue_body(_local_source_loop(jump, submitted=True)).script()
    jump_index = script.index("T." + jump + "_loop()")
    wait_index = script.rfind("T.dist_wait_send()", 0, jump_index)
    submit_index = script.rfind("T.dist_submit_()", 0, jump_index)
    assert submit_index < wait_index < jump_index


@pytest.mark.parametrize("jump", ["break", "continue"])
def test_loop_jump_rejects_releasing_unsubmitted_local_source(jump):
    with pytest.raises(tvm.error.InternalError, match="released by .* before its queued batch is submitted"):
        _inject_queue_body(_local_source_loop(jump, submitted=False))


@pytest.mark.parametrize("loop_kind", ["for", "while"])
@pytest.mark.parametrize("jump", ["break", "continue"])
@pytest.mark.parametrize("submit_after_loop", [False, True])
def test_loop_jump_preserves_pending_queue(loop_kind, jump, submit_after_loop):
    stop = tvm.tir.Var("stop", "int32")
    body = _queue_loop(
        loop_kind,
        tvm.tir.SeqStmt(
            [
                _queued_signal_put(),
                tvm.tir.IfThenElse(stop != 0, _loop_jump(jump), None),
                _dist_leaf("dist_submit_"),
            ]
        ),
    )
    if not submit_after_loop:
        with pytest.raises(tvm.error.InternalError, match="send queue is not submitted"):
            _inject_queue_body(body, [stop])
        return
    func = _inject_queue_body(tvm.tir.SeqStmt([body, _dist_leaf("dist_submit_")]), [stop])
    names = collect_op_names(func)
    assert names.count("tl.dist_submit_") == 2
    assert names.count("tl.dist_wait_send") == 1


@pytest.mark.parametrize("loop_kind", ["for", "while"])
@pytest.mark.parametrize("jump", ["break", "continue"])
def test_loop_jump_skipping_wait_keeps_exit_drain(loop_kind, jump):
    stop = tvm.tir.Var("stop", "int32")
    body = _queue_loop(
        loop_kind,
        tvm.tir.SeqStmt(
            [
                _queued_signal_put(),
                _dist_leaf("dist_submit_"),
                tvm.tir.IfThenElse(stop != 0, _loop_jump(jump), None),
                _dist_leaf("dist_wait_send"),
            ]
        ),
    )
    func = _inject_queue_body(body, [stop])
    exit_waits = []

    def visit(node):
        if isinstance(node, tvm.tir.SeqStmt):
            for previous, current in zip(node.seq, node.seq[1:]):
                if isinstance(previous, (tvm.tir.For, tvm.tir.While)):
                    exit_waits.append(
                        isinstance(current, tvm.tir.Evaluate)
                        and isinstance(current.value, tvm.tir.Call)
                        and current.value.op.same_as(tvm.ir.Op.get("tl.dist_wait_send"))
                    )

    tvm.tir.stmt_functor.post_order_visit(func.body, visit)
    assert exit_waits == [True]
    # A reachable explicit wait after the loop already supplies the drain.
    explicit = _inject_queue_body(tvm.tir.SeqStmt([body, _dist_leaf("dist_wait_send")]), [stop])
    assert collect_op_names(explicit).count("tl.dist_wait_send") == 2


@pytest.mark.parametrize("loop_kind", ["for", "while"])
@pytest.mark.parametrize("jump", ["break", "continue"])
def test_loop_jump_cannot_leave_strict_batch_open(loop_kind, jump):
    body = _queue_loop(
        loop_kind,
        tvm.tir.SeqStmt(
            [
                _dist_leaf("dist_batch_begin_"),
                _queued_signal_put(),
                _loop_jump(jump),
                _dist_leaf("dist_submit_"),
            ]
        ),
    )
    with pytest.raises(tvm.error.InternalError, match="submit boundary before " + jump):
        _inject_queue_body(tvm.tir.SeqStmt([body, _dist_leaf("dist_submit_")]))


@pytest.mark.parametrize("loop_kind", ["for", "while"])
@pytest.mark.parametrize("jump", ["break", "continue"])
def test_only_continue_propagates_pending_queue_to_loop_header(loop_kind, jump):
    body = _queue_loop(
        loop_kind,
        tvm.tir.SeqStmt(
            [
                _dist_leaf("dist_batch_begin_"),
                _queued_signal_put(),
                _dist_leaf("dist_submit_"),
                _queued_signal_put(),
                _loop_jump(jump),
            ]
        ),
    )
    body = tvm.tir.SeqStmt([body, _dist_leaf("dist_submit_")])
    if jump == "continue":
        with pytest.raises(tvm.error.InternalError, match="requires an empty send queue"):
            _inject_queue_body(body)
    else:
        assert collect_op_names(_inject_queue_body(body)).count("tl.dist_submit_") == 2


@pytest.mark.parametrize("jump", ["break", "continue"])
def test_nested_loop_jump_targets_innermost_loop(jump):
    inner = _queue_loop("while", tvm.tir.SeqStmt([_queued_signal_put(), _loop_jump(jump)]))
    outer = _queue_loop("for", tvm.tir.SeqStmt([inner, _dist_leaf("dist_submit_")]))
    func = _inject_queue_body(outer)
    assert collect_op_names(func).count("tl.dist_submit_") == 1
    assert collect_op_names(func).count("tl.dist_wait_send") == 1


@pytest.mark.parametrize("jump", ["break", "continue"])
def test_loop_jump_unreachable_suffix_does_not_affect_queue(jump):
    body = _queue_loop(
        "for",
        tvm.tir.SeqStmt(
            [
                _loop_jump(jump),
                _queued_signal_put(),
                tvm.tir.Evaluate(tvm.tir.ret(1)),
            ]
        ),
    )
    func = _inject_queue_body(body)
    assert "tl.dist_wait_send" not in collect_op_names(func)


def test_continue_retains_submit_needed_by_later_iterations():
    body = _queue_loop(
        "for",
        tvm.tir.SeqStmt(
            [
                _dist_leaf("dist_submit_"),
                _queued_signal_put(),
                _loop_jump("continue"),
            ]
        ),
    )
    func = _inject_queue_body(tvm.tir.SeqStmt([body, _dist_leaf("dist_submit_")]))
    assert collect_op_names(func).count("tl.dist_submit_") == 2


@pytest.mark.parametrize("jump", ["break", "continue"])
@pytest.mark.parametrize("submitted", [False, True])
def test_loop_jump_preserves_state_at_return(jump, submitted):
    statements = [_queued_signal_put()]
    if submitted:
        statements.append(_dist_leaf("dist_submit_"))
    statements.extend([_loop_jump(jump), _dist_leaf("dist_wait_send")])
    body = tvm.tir.SeqStmt(
        [
            _queue_loop("for", tvm.tir.SeqStmt(statements)),
            tvm.tir.Evaluate(tvm.tir.ret(1)),
        ]
    )
    if not submitted:
        with pytest.raises(tvm.error.InternalError, match="send queue is not submitted before return"):
            _inject_queue_body(body)
    else:
        assert _has_wait_before_return(_inject_queue_body(body), 1)


def _proxy_queue_events(body, params):
    with tvm.transform.PassContext(config={"tl.sunmmio_dist_mode": "proxy"}):
        func = _inject_queue_body(tvm.tir.SeqStmt(body), params)
    events = []
    for node in collect_nodes(func, (tvm.tir.Evaluate, tvm.tir.BufferStore)):
        if isinstance(node, tvm.tir.BufferStore):
            events.append(("write", int(node.indices[0])))
        elif isinstance(node.value, tvm.tir.Call):
            name = node.value.op.name
            if name in ("tl.dist_submit_", "tl.dist_wait_send"):
                tag = node.value.annotations.get("tl.dist.sequence")
                events.append(("submit" if name == "tl.dist_submit_" else "wait", int(tag) if tag is not None else None))
    return events


def test_proxy_only_reclaims_through_last_conflicting_submit():
    src = tvm.tir.decl_buffer((1024,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((256,), "int32", name="dst", scope="shared.rsram")

    def put(offset):
        region = tvm.tir.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [src[offset], 1, 256])
        return _dist_leaf("dist_put_", region, _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))

    def write(offset):
        return tvm.tir.BufferStore(src, tvm.tir.const(0, "int32"), [offset])

    body = []
    for offset in (0, 256, 0, 512):
        body.extend([put(offset), _dist_leaf("dist_submit_")])
    body.extend([write(768), write(0), write(256), write(512)])
    assert _proxy_queue_events(body, [src.data, dst.data]) == [
        ("submit", None),
        ("submit", None),
        ("submit", 1),
        ("submit", None),
        ("write", 768),  # disjoint
        ("wait", 1),  # covers both reads of 0 and the read of 256
        ("write", 0),
        ("write", 256),
        ("wait", None),  # the fourth batch is still outstanding
        ("write", 512),
    ]


@pytest.mark.parametrize("kind", ["empty", "signal", "conditional", "zero-trip"])
def test_proxy_prior_payload_survives_following_submit(kind):
    src = tvm.tir.decl_buffer((32,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((32,), "int32", name="dst", scope="shared.rsram")
    n = tvm.tir.Var("n", "int32")
    send = _dist_leaf("dist_put_", _encoded_region(src, 1), _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    body = [send, _dist_leaf("dist_submit_")]
    if kind == "signal":
        body.append(_queued_signal_put())
    elif kind == "conditional":
        body.append(tvm.tir.IfThenElse(n > 0, _queued_signal_put(), None))
    elif kind == "zero-trip":
        body.append(tvm.tir.For(tvm.tir.Var("i", "int32"), 0, n, tvm.tir.ForKind.SERIAL, _queued_signal_put()))
    body.extend([_dist_leaf("dist_submit_"), tvm.tir.BufferStore(src, tvm.tir.const(0, "int32"), [0])])
    events = _proxy_queue_events(body, [src.data, dst.data, n])
    if kind == "signal":
        assert events == [("submit", 1), ("submit", None), ("wait", 1), ("write", 0), ("wait", None)]
    else:
        assert events[-2:] == [("wait", None), ("write", 0)]
        assert all(seq is None for event, seq in events if event == "submit")


def test_proxy_loop_protects_sources_older_than_one_iteration():
    src = tvm.tir.decl_buffer((512,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((256,), "int32", name="dst", scope="shared.rsram")
    i = tvm.tir.Var("i", "int32")
    offset = i % 2 * 256
    region = tvm.tir.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [src[offset], 1, 256])
    send = _dist_leaf("dist_put_", region, _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    write = tvm.tir.BufferStore(src, tvm.tir.const(0, "int32"), [offset])
    body = tvm.tir.For(i, 0, 17, tvm.tir.ForKind.SERIAL, tvm.tir.SeqStmt([write, send, _dist_leaf("dist_submit_")]))
    with tvm.transform.PassContext(config={"tl.sunmmio_dist_mode": "proxy"}):
        result = _inject_queue_body(body, [src.data, dst.data])
    events = _source_write_events(result)
    assert events[events.index("source_write") - 1] == "tl.dist_wait_send"
    assert events.count("tl.dist_wait_send") == 2


def test_unknown_transport_mode_is_rejected():
    with (
        tvm.transform.PassContext(config={"tl.sunmmio_dist_mode": "invalid"}),
        pytest.raises(tvm.error.InternalError, match="tl.sunmmio_dist_mode"),
    ):
        _inject_queue_body(_dist_leaf("dist_submit_"))


@pytest.mark.parametrize("kind", ["store", "dma", "for", "while"])
@pytest.mark.parametrize("mode", ["direct", "proxy"])
def test_shared_write_waits_only_at_conflicting_occurrence(mode, kind):
    src = tvm.tir.decl_buffer((256,), "int32", name="src", scope="shared.rsram")
    dst = tvm.tir.decl_buffer((256,), "int32", name="dst", scope="shared.rsram")
    send = _dist_leaf("dist_put_", _encoded_region(src, 1), _encoded_region(dst, 2), 1, "sram_flagreg_inc", 0, tvm.tir.const(0, "uint8"))
    write = tvm.tir.BufferStore(src, tvm.tir.const(0, "int32"), [0])
    if kind == "dma":
        unit = tvm.tir.Call("handle", tvm.ir.Op.get("tl.odma_unit"), [tvm.tir.StringImm("odma0")])
        write = _dist_leaf("dma_copy", _encoded_region(dst, 1), _encoded_region(src, 2), 0, unit)
    elif kind == "for":
        write = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 2, tvm.tir.ForKind.SERIAL, write)
    elif kind == "while":
        write = tvm.tir.While(src[0] != 0, write)

    # Explicit unrolling can share an entire subtree, including a loop body.
    body = tvm.tir.SeqStmt([write, send, _dist_leaf("dist_submit_"), _queued_signal_put(), _dist_leaf("dist_submit_"), write])
    assert body.seq[0].same_as(body.seq[-1])
    with tvm.transform.PassContext(config={"tl.sunmmio_dist_mode": mode}):
        result = _inject_queue_body(body, [src.data, dst.data])
    name = "tl.dma_copy" if kind == "dma" else "source_write"
    expected = [name, "tl.dist_put_", "tl.dist_submit_", "tl.dist_signal_put_", "tl.dist_submit_"]
    if mode == "proxy":
        expected.append("tl.dist_wait_send")
    assert _source_write_events(result) == [*expected, name, "tl.dist_wait_send", "tir.ret"]


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def unrolled_source_reuse(world_size: int = 2):
    @T.prim_func
    def main(rank: T.dist.RankId):
        with T.Kernel() as core:
            a = T.alloc_shared((256,), T.int32)
            b = T.alloc_shared((256,), T.int32)
            received = T.alloc_shared((1024,), T.int32)
            ready = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            peer = (rank + 1) % world_size
            T.fill(b, core)
            T.fill(a, core + 1)
            for i in T.unroll(2, explicit=True):
                a[0] = core
                T.dist.put(a, received[i * 512 : i * 512 + 256], peer, signal=ready, submit=True)
                T.dist.put(b, received[i * 512 + 256 : i * 512 + 512], peer, signal=ready, submit=True)
            T.dist.wait_signal(ready, expected_delta=4)

    return main


@pytest.mark.parametrize("mode", ["direct", "proxy"])
def test_unrolled_source_wait_is_dominated_by_submit(mode):
    from testing.python.sunmmio.common.codegen_validation import codegen_sunmmio_suvm_mlir

    result = lower_to_device_tir(unrolled_source_reuse.get_tir(world_size=2), pass_configs={"tl.sunmmio_dist_mode": mode})
    source = codegen_sunmmio_suvm_mlir(result.device_mod, print_ir=False, log_ir=False)
    lines = source.splitlines()

    def positions(op):
        return [i for i, line in enumerate(lines) if op in line]

    first, second, third, fourth = positions("suvm.dist.batch_submit")
    stores = positions("suvm.tile.store")
    waits = positions("suvm.dist.wait ")
    (flush,) = positions("suvm.dist.flush")
    assert stores[-2] < first < second < stores[-1] < third < fourth < flush
    if mode == "proxy":
        (wait,) = waits
        assert second < wait < stores[-1]
        seq, submit = lines[first].strip().split(" = ")
        assert submit.startswith("suvm.dist.batch_submit_seq ")
        assert lines[wait].strip() == f"suvm.dist.wait {seq} : i32"
    else:
        assert not waits
        assert "suvm.dist.batch_submit_seq" not in source
