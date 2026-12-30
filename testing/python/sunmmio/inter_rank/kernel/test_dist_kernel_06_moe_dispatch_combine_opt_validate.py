"""Validate EP MoE dispatch and combine workloads for SunMMIO codegen.

Standalone copies preserve the communication and compute schedule; ordinary
scopes/layouts use inference. Explicit mesh dimensions match compile-time tile
geometry. Tests retain actual dist leaves through SUVM.
Counts, token indices and routing weights use 1 KiB aligned rows for
DRAM transfers. Padding does not change the logical expert count.

The three schedules run at 2/4 ranks through the production TIR pipeline and
SUVM/A4E verification. phase.txt and TIR snapshots identify a failure boundary.
"""

import os

import pytest

import tilelang
import tilelang.testing
import tilelang.language as T
from tilelang.utils.target import get_sunmmio_target_mesh_config
from tilelang.layout import make_aligned_row_major

from testing.python.sunmmio.common.codegen_validation import (
    codegen_sunmmio_suvm_mlir,
    validate_suvm_mlir_with_npuir_opt,
    write_sunmmio_codegen_logs,
)
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_calls, single_prim_func

os.environ.setdefault("SUNMMIO_TEST_PRINT", "0")
os.environ.setdefault("SUNMMIO_TEST_LOG_IR", "0")

_MESH_ROWS, _MESH_COLS = get_sunmmio_target_mesh_config()
_BATCH_EXPERTS = 7


def _route_tensor(shape, dtype):
    """Shard route entries over mesh rows and align each core's DRAM rows."""
    tensor = T.MeshTensor(
        shape,
        T.placement.row_shard(2),
        dtype=dtype,
        layout=make_aligned_row_major(shape, dtype, align_bytes=1024),
        device_mesh_config=(_MESH_ROWS, _MESH_COLS),
    )
    # DeriveLayoutLike drops padding on a resized axis. Here the sharded
    # capacity is the innermost axis, so reapply the alignment after sharding.
    tensor.meta_data["sharded_layout"] = make_aligned_row_major(tensor.local_shape, dtype, align_bytes=1024)
    return tensor


@T.macro
def _stage_metadata(send_expert_counts, route_token_indices, route_weights, send_counts, token_indices, token_weights):
    T.annotate_layout(
        {
            send_counts: make_aligned_row_major(send_counts, T.int32, align_bytes=1024),
            token_indices: make_aligned_row_major(token_indices, T.int32, align_bytes=1024),
            token_weights: make_aligned_row_major(token_weights, T.float32, align_bytes=1024),
        }
    )
    for peer in T.serial(send_counts.shape[0]):
        T.copy(send_expert_counts[peer, 0:1, :], send_counts[peer, 0:1, :])
    T.copy(route_token_indices, token_indices)
    T.copy(route_weights, token_weights)


@T.macro
def _combine_route(
    expert_rank,
    expert,
    slot,
    count,
    route_token_indices,
    route_weights,
    returned_tokens,
    output_shared,
):
    for item in T.serial(returned_tokens.shape[1]):
        if item < count:
            token = route_token_indices[expert_rank, expert, item]
            weight = route_weights[expert_rank, expert, item]
            T.assume(token >= 0 and token < output_shared.shape[0])
            for hidden in T.serial(returned_tokens.shape[2]):
                output_shared[token, hidden] = T.Cast("float32", returned_tokens[slot, item, hidden]) * weight


@T.macro
def _send_expert_inc(
    expert,
    source_expert,
    target_expert,
    source,
    target,
    counts,
    signal,
    rank_id,
    world_size,
):
    """Exchange fixed-capacity expert slots for nonzero counts, with sender-evaluated offsets."""
    local_capacity = target.shape[1]
    local_hidden = target.shape[2]
    if counts[rank_id, 0, expert] > 0:
        T.copy(
            source[source_expert * world_size + rank_id, 0:local_capacity, 0:local_hidden],
            target[target_expert * world_size + rank_id, 0:local_capacity, 0:local_hidden],
        )
    for rank_offset in T.serial(1, world_size):
        peer = (rank_id + rank_offset) % world_size
        if counts[peer, 0, expert] > 0:
            T.dist.put(
                source[source_expert * world_size + peer, 0:local_capacity, 0:local_hidden],
                target[target_expert * world_size + rank_id, 0:local_capacity, 0:local_hidden],
                dst_rank=peer,
                signal=signal,
            )


@T.macro
def _wait_expert_inc(expert, counts, signal, rank_id, world_size):
    """Advance once per active remote sender; local copies do not update the INC signal."""
    expected_delta = T.alloc_var(T.uint32, init=0)
    for peer in T.serial(world_size):
        if peer != rank_id and counts[peer, 0, expert] > 0:
            expected_delta += 1
    T.dist.wait_signal(signal, expected_delta=expected_delta)


@T.macro
def _send_expert(expert, source, target, counts, sender_signals, rank_id, world_size):
    local_capacity = target.shape[1]
    local_hidden = target.shape[2]
    local_slot = expert * world_size + rank_id
    if counts[rank_id, 0, expert] > 0:
        T.copy(source[local_slot, 0:local_capacity, 0:local_hidden], target[local_slot, 0:local_capacity, 0:local_hidden])
    for rank_offset in T.serial(1, world_size):
        destination_rank = (rank_id + rank_offset) % world_size
        if counts[destination_rank, 0, expert] > 0:
            T.dist.put(
                source[expert * world_size + destination_rank, 0:local_capacity, 0:local_hidden],
                target[local_slot, 0:local_capacity, 0:local_hidden],
                dst_rank=destination_rank,
                signal=sender_signals[rank_id],
            )


@tilelang.jit(target="sunmmio")
def moe_dispatch_combine_expert_signal_kernel_factory(
    num_tokens=512,
    hidden_size=128,
    num_local_experts=2,
    expert_capacity=128,
    world_size: int = 1,
):
    """Use separate dispatch/return INC signals for up to three experts, with count-based expectations."""

    local_tokens = num_tokens // world_size // _MESH_ROWS
    local_capacity = expert_capacity // _MESH_ROWS
    local_hidden = hidden_size // _MESH_COLS

    @T.prim_func
    def main(
        packed_tokens: T.MeshTensor(
            (num_local_experts * world_size, expert_capacity, hidden_size),
            T.placement.full_shard(1, 2),
            dtype=T.bfloat16,
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        send_expert_counts: T.MeshTensor(
            (world_size, _MESH_ROWS, num_local_experts),
            T.placement.row_shard(1),
            dtype=T.int32,
            layout=make_aligned_row_major((world_size, _MESH_ROWS, num_local_experts), T.int32, align_bytes=1024),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        route_token_indices: _route_tensor((world_size, num_local_experts, expert_capacity), T.int32),
        route_weights: _route_tensor((world_size, num_local_experts, expert_capacity), T.float32),
        output: T.MeshTensor(
            (num_tokens, hidden_size),
            T.placement.full_shard(0, 1),
            dtype=T.float32,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            T.assume(rank_id >= 0 and rank_id < world_size)
            # Scalar metadata access is local: stage the external inputs first.
            send_counts = T.alloc_shared((world_size, 1, num_local_experts), T.int32)
            token_indices = T.alloc_shared((world_size, num_local_experts, local_capacity), T.int32)
            token_weights = T.alloc_shared((world_size, num_local_experts, local_capacity), T.float32)
            _stage_metadata(send_expert_counts, route_token_indices, route_weights, send_counts, token_indices, token_weights)
            recv_expert_counts = T.alloc_shared((world_size, 1, num_local_experts), T.int32)
            output_shared = T.alloc_shared((local_tokens, local_hidden), T.float32)
            expert_tokens = T.alloc_shared((num_local_experts * world_size, local_capacity, local_hidden), T.bfloat16)
            expert_outputs = T.alloc_shared((num_local_experts * world_size, local_capacity, local_hidden), T.bfloat16)
            returned_tokens = T.alloc_shared((num_local_experts * world_size, local_capacity, local_hidden), T.bfloat16)
            count_ready = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            dispatch_ready = T.dist.signals(num_local_experts, kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            return_ready = T.dist.signals(num_local_experts, kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            T.dist.all_to_all(send_counts, recv_expert_counts, signal=count_ready, submit=True)
            T.dist.wait_signal(count_ready)
            T.clear(output_shared)
            for expert in T.serial(num_local_experts):
                _send_expert_inc(
                    expert,
                    expert,
                    expert,
                    packed_tokens,
                    expert_tokens,
                    send_counts,
                    dispatch_ready[expert],
                    rank_id,
                    world_size,
                )
            T.dist.submit()
            for expert in T.serial(num_local_experts):
                base = expert * world_size
                _wait_expert_inc(
                    expert,
                    recv_expert_counts,
                    dispatch_ready[expert],
                    rank_id,
                    world_size,
                )
                for source_rank in T.serial(world_size):
                    slot = base + source_rank
                    T.copy(
                        expert_tokens[slot, 0:local_capacity, 0:local_hidden],
                        expert_outputs[slot, 0:local_capacity, 0:local_hidden],
                    )
                    # Identity compute is a placeholder for the expert MLP.
                _send_expert_inc(
                    expert,
                    expert,
                    expert,
                    expert_outputs,
                    returned_tokens,
                    recv_expert_counts,
                    return_ready[expert],
                    rank_id,
                    world_size,
                )
                T.dist.submit()
            for expert in T.serial(num_local_experts):
                _wait_expert_inc(
                    expert,
                    send_counts,
                    return_ready[expert],
                    rank_id,
                    world_size,
                )
                for peer in T.serial(world_size):
                    slot = expert * world_size + peer
                    _combine_route(
                        peer,
                        expert,
                        slot,
                        send_counts[peer, 0, expert],
                        token_indices,
                        token_weights,
                        returned_tokens,
                        output_shared,
                    )
            T.copy(output_shared, output)

    return main


@tilelang.jit(target="sunmmio")
def moe_dispatch_combine_batched_kernel_factory(
    num_tokens=512,
    hidden_size=128,
    num_local_experts=16,
    expert_capacity=128,
    world_size: int = 1,
):
    """Batch seven experts with eight reusable INC signals and separate per-source count signals."""

    local_tokens = num_tokens // world_size // _MESH_ROWS
    local_capacity = expert_capacity // _MESH_ROWS
    local_hidden = hidden_size // _MESH_COLS

    @T.prim_func
    def main(
        packed_tokens: T.MeshTensor(
            (num_local_experts * world_size, expert_capacity, hidden_size),
            T.placement.full_shard(1, 2),
            dtype=T.bfloat16,
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        send_expert_counts: T.MeshTensor(
            (world_size, _MESH_ROWS, num_local_experts),
            T.placement.row_shard(1),
            dtype=T.int32,
            layout=make_aligned_row_major((world_size, _MESH_ROWS, num_local_experts), T.int32, align_bytes=1024),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        route_token_indices: _route_tensor((world_size, num_local_experts, expert_capacity), T.int32),
        route_weights: _route_tensor((world_size, num_local_experts, expert_capacity), T.float32),
        output: T.MeshTensor(
            (num_tokens, hidden_size),
            T.placement.full_shard(0, 1),
            dtype=T.float32,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            T.assume(rank_id >= 0 and rank_id < world_size)
            # Scalar metadata access is local: stage the external inputs first.
            send_counts = T.alloc_shared((world_size, 1, num_local_experts), T.int32)
            token_indices = T.alloc_shared((world_size, num_local_experts, local_capacity), T.int32)
            token_weights = T.alloc_shared((world_size, num_local_experts, local_capacity), T.float32)
            _stage_metadata(send_expert_counts, route_token_indices, route_weights, send_counts, token_indices, token_weights)
            recv_expert_counts = T.alloc_shared((world_size, 1, num_local_experts), T.int32)
            output_shared = T.alloc_shared((local_tokens, local_hidden), T.float32)
            expert_tokens = T.alloc_shared((_BATCH_EXPERTS * world_size, local_capacity, local_hidden), T.bfloat16)
            expert_outputs = T.alloc_shared((_BATCH_EXPERTS * world_size, local_capacity, local_hidden), T.bfloat16)
            returned_tokens = T.alloc_shared((_BATCH_EXPERTS * world_size, local_capacity, local_hidden), T.bfloat16)
            # Isolate count signals from payload/barrier INC signals to avoid premature count waits.
            count_ready = T.dist.signals(
                world_size,
                kind=(T.dist.SignalKind.SRAM_FLAGREG_VALUE if world_size <= 32 else T.dist.SignalKind.SRAM_MEMORY),
                expect="manual",
            )
            phase_ready = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            expert_ready = T.dist.signals(_BATCH_EXPERTS, kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            T.copy(
                send_counts[rank_id, 0:1, 0:num_local_experts],
                recv_expert_counts[rank_id, 0:1, 0:num_local_experts],
            )
            for rank_offset in T.serial(1, world_size):
                peer = (rank_id + rank_offset) % world_size
                T.dist.put(
                    send_counts[peer, 0:1, 0:num_local_experts],
                    recv_expert_counts[rank_id, 0:1, 0:num_local_experts],
                    dst_rank=peer,
                    signal=count_ready[rank_id],
                )
            T.dist.submit()
            for peer in T.serial(world_size):
                if peer != rank_id:
                    T.dist.wait_signal(count_ready[peer], expected_delta=1)
            T.clear(output_shared)
            num_batches = T.ceildiv(num_local_experts, _BATCH_EXPERTS)
            for batch in T.serial(num_batches):
                batch_start = batch * _BATCH_EXPERTS
                for batch_expert in T.serial(_BATCH_EXPERTS):
                    expert = batch_start + batch_expert
                    if expert < num_local_experts:
                        _send_expert_inc(
                            expert,
                            expert,
                            batch_expert,
                            packed_tokens,
                            expert_tokens,
                            send_counts,
                            expert_ready[batch_expert],
                            rank_id,
                            world_size,
                        )
                T.dist.submit()
                for batch_expert in T.serial(_BATCH_EXPERTS):
                    base = batch_expert * world_size
                    expert = batch_start + batch_expert
                    if expert < num_local_experts:
                        _wait_expert_inc(
                            expert,
                            recv_expert_counts,
                            expert_ready[batch_expert],
                            rank_id,
                            world_size,
                        )
                        for source_rank in T.serial(world_size):
                            slot = base + source_rank
                            T.copy(
                                expert_tokens[slot, 0:local_capacity, 0:local_hidden],
                                expert_outputs[slot, 0:local_capacity, 0:local_hidden],
                            )
                T.dist.barrier(signal=phase_ready)
                for batch_expert in T.serial(_BATCH_EXPERTS):
                    expert = batch_start + batch_expert
                    if expert < num_local_experts:
                        _send_expert_inc(
                            expert,
                            batch_expert,
                            batch_expert,
                            expert_outputs,
                            returned_tokens,
                            recv_expert_counts,
                            expert_ready[batch_expert],
                            rank_id,
                            world_size,
                        )
                T.dist.submit()
                for batch_expert in T.serial(_BATCH_EXPERTS):
                    expert = batch_start + batch_expert
                    if expert < num_local_experts:
                        _wait_expert_inc(
                            expert,
                            send_counts,
                            expert_ready[batch_expert],
                            rank_id,
                            world_size,
                        )
                        for peer in T.serial(world_size):
                            slot = batch_expert * world_size + peer
                            _combine_route(
                                peer,
                                expert,
                                slot,
                                send_counts[peer, 0, expert],
                                token_indices,
                                token_weights,
                                returned_tokens,
                                output_shared,
                            )
                if batch + 1 < num_batches:
                    T.dist.barrier(signal=phase_ready)
            T.copy(output_shared, output)

    return main


@tilelang.jit(target="sunmmio")
def moe_dispatch_combine_sender_wait_any_kernel_factory(
    num_tokens=512,
    hidden_size=128,
    num_local_experts=16,
    expert_capacity=128,
    world_size: int = 1,
):
    """Sender FIFO with source-ready identity compute and weighted combine."""

    local_tokens = num_tokens // world_size // _MESH_ROWS
    local_capacity = expert_capacity // _MESH_ROWS
    local_hidden = hidden_size // _MESH_COLS

    @T.prim_func
    def main(
        packed_tokens: T.MeshTensor(
            (num_local_experts * world_size, expert_capacity, hidden_size),
            T.placement.full_shard(1, 2),
            dtype=T.bfloat16,
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        send_expert_counts: T.MeshTensor(
            (world_size, _MESH_ROWS, num_local_experts),
            T.placement.row_shard(1),
            dtype=T.int32,
            layout=make_aligned_row_major((world_size, _MESH_ROWS, num_local_experts), T.int32, align_bytes=1024),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        route_token_indices: _route_tensor((world_size, num_local_experts, expert_capacity), T.int32),
        route_weights: _route_tensor((world_size, num_local_experts, expert_capacity), T.float32),
        output: T.MeshTensor(
            (num_tokens, hidden_size),
            T.placement.full_shard(0, 1),
            dtype=T.float32,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            T.assume(rank_id >= 0 and rank_id < world_size)
            # Scalar metadata access is local: stage the external inputs first.
            send_counts = T.alloc_shared((world_size, 1, num_local_experts), T.int32)
            token_indices = T.alloc_shared((world_size, num_local_experts, local_capacity), T.int32)
            token_weights = T.alloc_shared((world_size, num_local_experts, local_capacity), T.float32)
            _stage_metadata(send_expert_counts, route_token_indices, route_weights, send_counts, token_indices, token_weights)
            recv_expert_counts = T.alloc_shared((world_size, 1, num_local_experts), T.int32)
            output_shared = T.alloc_shared((local_tokens, local_hidden), T.float32)
            expert_tokens = T.alloc_shared((num_local_experts * world_size, local_capacity, local_hidden), T.bfloat16)
            expert_outputs = T.alloc_shared((num_local_experts * world_size, local_capacity, local_hidden), T.bfloat16)
            returned_tokens = T.alloc_shared((num_local_experts * world_size, local_capacity, local_hidden), T.bfloat16)
            expected_deltas = T.alloc_shared((world_size,), T.uint32)
            count_ready = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            sender_ready = T.dist.signals(
                world_size,
                kind=(T.dist.SignalKind.SRAM_FLAGREG_VALUE if world_size <= 32 else T.dist.SignalKind.SRAM_MEMORY),
                expect="manual",
            )
            T.dist.all_to_all(send_counts, recv_expert_counts, signal=count_ready, submit=True)
            T.dist.wait_signal(count_ready)
            T.clear(output_shared)
            for expert in T.serial(num_local_experts):
                _send_expert(
                    expert,
                    packed_tokens,
                    expert_tokens,
                    send_counts,
                    sender_ready,
                    rank_id,
                    world_size,
                )
            T.dist.submit()

            for expert in T.serial(num_local_experts):
                for peer in T.serial(world_size):
                    expected_deltas[peer] = T.if_then_else(peer != rank_id and recv_expert_counts[peer, 0, expert] > 0, 1, 0)
                local_slot = expert * world_size + rank_id
                if recv_expert_counts[rank_id, 0, expert] > 0:
                    T.copy(
                        expert_tokens[local_slot, 0:local_capacity, 0:local_hidden],
                        expert_outputs[local_slot, 0:local_capacity, 0:local_hidden],
                    )
                dispatch = T.dist.completion(sender_ready, expected_deltas=expected_deltas)
                while T.dist.has_pending(dispatch):
                    source_rank = T.dist.wait_any(dispatch)
                    # T.assume(source_rank >= 0 and source_rank < world_size)
                    slot = expert * world_size + source_rank
                    T.copy(expert_tokens[slot, 0:local_capacity, 0:local_hidden], expert_outputs[slot, 0:local_capacity, 0:local_hidden])
                T.dist.wait_all(dispatch)
                _send_expert(
                    expert,
                    expert_outputs,
                    returned_tokens,
                    recv_expert_counts,
                    sender_ready,
                    rank_id,
                    world_size,
                )
                T.dist.submit()

            for expert in T.serial(num_local_experts):
                for peer in T.serial(world_size):
                    expected_deltas[peer] = T.if_then_else(peer != rank_id and send_counts[peer, 0, expert] > 0, 1, 0)
                _combine_route(
                    rank_id,
                    expert,
                    expert * world_size + rank_id,
                    send_counts[rank_id, 0, expert],
                    token_indices,
                    token_weights,
                    returned_tokens,
                    output_shared,
                )
                returned = T.dist.completion(sender_ready, expected_deltas=expected_deltas)
                while T.dist.has_pending(returned):
                    expert_rank = T.dist.wait_any(returned)
                    T.assume(expert_rank >= 0 and expert_rank < world_size)
                    _combine_route(
                        expert_rank,
                        expert,
                        expert * world_size + expert_rank,
                        send_counts[expert_rank, 0, expert],
                        token_indices,
                        token_weights,
                        returned_tokens,
                        output_shared,
                    )
                T.dist.wait_all(returned)
            T.copy(output_shared, output)

    return main


@pytest.mark.parametrize("dist_mode", ["direct", "proxy"])
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize(
    "variant,factory,num_local_experts",
    [
        pytest.param("expert", moe_dispatch_combine_expert_signal_kernel_factory, 2, id="expert"),
        pytest.param("batched", moe_dispatch_combine_batched_kernel_factory, 16, id="batched"),
        pytest.param("sender", moe_dispatch_combine_sender_wait_any_kernel_factory, 16, id="sender"),
    ],
)
def test_full_workload_codegen_validates(tmp_path, dist_mode, variant, factory, num_local_experts, world_size):
    func = factory.get_tir(
        num_tokens=512,
        hidden_size=128,
        num_local_experts=num_local_experts,
        expert_capacity=128,
        world_size=world_size,
    )
    (tmp_path / "input_tir.py").write_text(func.script())
    write_sunmmio_codegen_logs(case_name=tmp_path.name, kernel=func)
    (tmp_path / "phase.txt").write_text("TIR lowering\n")
    result = lower_to_device_tir(func, pass_configs={"tl.sunmmio_dist_mode": dist_mode})
    (tmp_path / "device_tir.py").write_text(result.device_mod.script())
    write_sunmmio_codegen_logs(case_name=tmp_path.name, tir_mod=result.device_mod)
    (tmp_path / "phase.txt").write_text("SUVM codegen\n")
    assert collect_calls(result.device_mod, "tl.dist_put_")
    counts = single_prim_func(result.device_mod).attrs["tl.dist.signal_counts"]
    inc_count = 5 if variant == "expert" else 8 if variant == "batched" else 1
    assert int(counts["sram_flagreg_inc"]) == inc_count
    assert int(counts["sram_flagreg_value"]) == (0 if variant == "expert" else world_size)
    source = codegen_sunmmio_suvm_mlir(result.device_mod, log_case_name=tmp_path.name)
    (tmp_path / "phase.txt").write_text("SUVM verification\n")
    # The device verifier alone does not check DRAM copy legalization or missing ODMA syncs.
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-device-validate", "--suvm-to-llvm-pipeline"))
    for token in (
        "suvm.dist.batch_put",
        "suvm.dist.batch_signal",
        "suvm.dist.batch_submit",
        "suvm.dist.flush",
        "peer_writable",
        "suvm.copy_async",
        "!suvm.tile_view<256xi32>",
        f"!suvm.tile_view<{world_size}x{num_local_experts}x256xi32>",
        f"!suvm.tile_view<{world_size}x{num_local_experts}x256xf32>",
        "arith.mulf",
    ):
        assert token in source
    assert f"!suvm.dist.signal<kind = increment, space = rsram, count = {inc_count}>" in source
    assert "suvm.dist.signal_wait" in source
    if variant != "expert":
        assert f"!suvm.dist.signal<kind = assign, space = rsram, count = {world_size}>" in source
    if variant == "batched":
        # Every path to a subsequent batch crosses the phase barrier.
        # The last batch still needs the drain after the output copy.
        assert source.count("suvm.dist.batch_submit") == 5
    if variant == "sender":
        assert collect_calls(result.device_mod, "tl.dist_wait_any_")
        assert "suvm.dist.signal_fetch" in source
        assert "arith.cmpi uge" in source
        assert "scf.while" in source
    # Expert and sender use disjoint blocks even when a submit is empty.
    # The batched schedule reuses storage across a phase barrier. Its
    # nonempty submit releases earlier sources only on Direct.
    drains = 2 if dist_mode == "proxy" and variant == "batched" else 1
    assert len(collect_calls(result.device_mod, "tl.dist_wait_send")) == drains
    assert source.count("suvm.dist.flush") == drains
    if drains == 2:
        assert source.index("suvm.dist.batch_submit") < source.index("suvm.dist.flush") < source.rindex("suvm.dist.batch_submit")
    assert source.rindex("suvm.copy_async") < source.rindex("suvm.dist.flush") < source.rindex("return")
    (tmp_path / "phase.txt").write_text("validated\n")


if __name__ == "__main__":
    tilelang.testing.main()
