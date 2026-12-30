"""Validate the FlashDecode-AllGather workload for SunMMIO codegen.

Standalone copies preserve the communication and compute schedule; ordinary
scopes/layouts use inference. Explicit mesh dimensions match compile-time tile
geometry. Tests retain actual dist leaves through SUVM.

KV tiles span sequence/dim axes (1, 3), so their external layout stays explicit.
"""

import os

import pytest

import tilelang
import tilelang.testing
import tilelang.language as T
from tilelang.utils.target import get_sunmmio_target_mesh_config
from tilelang.layout import make_zz_layout

from testing.python.sunmmio.common.codegen_validation import (
    codegen_sunmmio_suvm_mlir,
    validate_suvm_mlir_with_npuir_opt,
    write_sunmmio_codegen_logs,
)
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_calls

os.environ.setdefault("SUNMMIO_TEST_PRINT", "0")
os.environ.setdefault("SUNMMIO_TEST_LOG_IR", "0")

_MESH_ROWS, _MESH_COLS = get_sunmmio_target_mesh_config()
_VALUE_SIGNAL_CAPACITY = 32


@tilelang.jit(target="sunmmio")
def flash_decode_allgather_overlap_meta_wait_any_kernel_factory(
    batch=8,
    heads=256,
    kv_heads=8,
    seqlen_kv=4096,
    dim=128,
    block_kv=128,
    num_stages=2,
    world_size: int = 1,
):
    """Send packed metadata and numerator while streaming attention groups."""

    heads_per_group = heads // kv_heads
    scale_log2 = dim**-0.5 * 1.4426950408889634
    query_shape = (batch, heads, dim)
    cache_shape = (batch, seqlen_kv, kv_heads, dim)
    query_placement = T.placement.full_shard(0, 1)
    cache_placement = T.placement.full_shard(0, 2)
    sender_signal_kind = T.dist.SignalKind.SRAM_FLAGREG_VALUE if world_size <= _VALUE_SIGNAL_CAPACITY else T.dist.SignalKind.SRAM_MEMORY

    @T.macro
    def compute_group(group, query, keys, values, partial_meta, partial_numerator):
        _, local_sequence, local_kv_heads, _ = keys.local_shape
        batch_index = group // local_kv_heads
        kv_head = group % local_kv_heads
        head_start = kv_head * heads_per_group
        query_tile = T.alloc_shared((heads_per_group, dim), T.bfloat16)
        key_tile = T.alloc_shared((block_kv, dim), T.bfloat16)
        value_tile = T.alloc_shared((block_kv, dim), T.bfloat16)
        scores = T.alloc_shared((heads_per_group, block_kv), T.float32)
        probabilities = T.alloc_shared((heads_per_group, block_kv), T.bfloat16)
        numerator = T.alloc_shared((heads_per_group, dim), T.float32)
        maximum = T.alloc_shared((heads_per_group,), T.float32)
        previous_maximum = T.alloc_shared((heads_per_group,), T.float32)
        rescale = T.alloc_shared((heads_per_group,), T.float32)
        block_sum = T.alloc_shared((heads_per_group,), T.float32)
        denominator = T.alloc_shared((heads_per_group,), T.float32)

        T.copy(
            query[batch_index, head_start : head_start + heads_per_group, 0:dim],
            query_tile,
        )
        T.clear(numerator)
        T.clear(denominator)
        T.fill(maximum, -T.infinity(T.float32))

        for kv_block in T.Pipelined(T.ceildiv(local_sequence, block_kv), num_stages=num_stages):
            sequence_start = kv_block * block_kv
            T.copy(
                keys[
                    batch_index,
                    sequence_start : sequence_start + block_kv,
                    kv_head,
                    0:dim,
                ],
                key_tile,
            )
            T.copy(
                values[
                    batch_index,
                    sequence_start : sequence_start + block_kv,
                    kv_head,
                    0:dim,
                ],
                value_tile,
            )
            T.gemm(query_tile, key_tile, scores, transpose_B=True, clear_accum=True)
            if local_sequence % block_kv != 0:
                for head, item in T.Tiles((heads_per_group, block_kv)):
                    scores[head, item] = T.if_then_else(
                        sequence_start + item < local_sequence,
                        scores[head, item],
                        -T.infinity(T.float32),
                    )

            T.copy(maximum, previous_maximum)
            T.reduce_max(scores, maximum, dim=1, clear=False)
            for head in T.Tiles((heads_per_group,)):
                rescale[head] = T.exp2((previous_maximum[head] - maximum[head]) * scale_log2)
            for head, item in T.Tiles((heads_per_group, block_kv)):
                scores[head, item] = T.exp2((scores[head, item] - maximum[head]) * scale_log2)
            T.reduce_sum(scores, block_sum, dim=1)
            for head in T.Tiles((heads_per_group,)):
                denominator[head] = denominator[head] * rescale[head] + block_sum[head]
            for head, feature in T.Tiles((heads_per_group, dim)):
                numerator[head, feature] *= rescale[head]
            T.copy(scores, probabilities)
            T.gemm(probabilities, value_tile, numerator)

        for head in T.Tiles((heads_per_group,)):
            partial_meta[group, 0, head] = maximum[head] * scale_log2
            partial_meta[group, 1, head] = denominator[head]
        T.copy(numerator, partial_numerator[group, 0:heads_per_group, 0:dim])

    @T.macro
    def broadcast_group(
        group,
        rank_id,
        partial_meta,
        partial_numerator,
        received_meta,
        received_numerator,
        sender_signals,
        num_groups,
    ):
        destination_slot = group * world_size + rank_id
        for destination_rank in T.serial(world_size):
            if group < num_groups and destination_rank != rank_id:
                T.dist.put(
                    partial_meta[group, 0:2, 0:heads_per_group],
                    received_meta[destination_slot, 0:2, 0:heads_per_group],
                    dst_rank=destination_rank,
                    signal=sender_signals[rank_id],
                )
                T.dist.put(
                    partial_numerator[group, 0:heads_per_group, 0:dim],
                    received_numerator[destination_slot, 0:heads_per_group, 0:dim],
                    dst_rank=destination_rank,
                    signal=sender_signals[rank_id],
                )

    @T.macro
    def combine_source(
        source_slot,
        received_meta,
        received_numerator,
        maximum,
        denominator,
        numerator,
    ):
        next_maximum = T.alloc_shared((heads_per_group,), T.float32)
        local_rescale = T.alloc_shared((heads_per_group,), T.float32)
        source_rescale = T.alloc_shared((heads_per_group,), T.float32)
        source_numerator = T.alloc_shared((heads_per_group, dim), T.float32)
        for head in T.Tiles((heads_per_group,)):
            next_maximum[head] = T.max(maximum[head], received_meta[source_slot, 0, head])
            local_rescale[head] = T.exp2(maximum[head] - next_maximum[head])
            source_rescale[head] = T.exp2(received_meta[source_slot, 0, head] - next_maximum[head])
            denominator[head] = local_rescale[head] * denominator[head] + source_rescale[head] * received_meta[source_slot, 1, head]
            maximum[head] = next_maximum[head]
        T.copy(received_numerator[source_slot, 0:heads_per_group, 0:dim], source_numerator)
        for head, feature in T.Tiles((heads_per_group, dim)):
            numerator[head, feature] = (
                local_rescale[head] * numerator[head, feature] + source_rescale[head] * source_numerator[head, feature]
            )

    @T.prim_func
    def main(
        query: T.MeshTensor(
            query_shape,
            query_placement,
            dtype=T.bfloat16,
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        keys: T.MeshTensor(
            cache_shape,
            cache_placement,
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(1),
            layout=make_zz_layout(cache_shape, (1, 3), (32, 32)),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        values: T.MeshTensor(
            cache_shape,
            cache_placement,
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(1),
            layout=make_zz_layout(cache_shape, (1, 3), (32, 32)),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        output: T.MeshTensor(
            query_shape,
            query_placement,
            dtype=T.float32,
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            T.assume(rank_id >= 0 and rank_id < world_size)
            local_batch, _, _ = query.local_shape
            _, _, local_kv_heads, _ = keys.local_shape
            num_groups = local_batch * local_kv_heads
            num_slots = num_groups * world_size
            partial_meta = T.alloc_shared((num_groups, 2, heads_per_group), T.float32)
            partial_numerator = T.alloc_shared((num_groups, heads_per_group, dim), T.float32)
            received_meta = T.alloc_shared((num_slots, 2, heads_per_group), T.float32)
            received_numerator = T.alloc_shared((num_slots, heads_per_group, dim), T.float32)
            sender_signals = T.dist.signals(world_size, kind=sender_signal_kind, expect="manual")

            maximum = T.alloc_shared((heads_per_group,), T.float32)
            denominator = T.alloc_shared((heads_per_group,), T.float32)
            numerator = T.alloc_shared((heads_per_group, dim), T.float32)
            expected_deltas = T.alloc_shared((world_size,), T.uint32)
            for source_rank in T.serial(world_size):
                expected_deltas[source_rank] = T.if_then_else(source_rank == rank_id, 0, 2)

            for step in T.serial(num_groups + 1):
                if step < num_groups:
                    compute_group(step, query, keys, values, partial_meta, partial_numerator)
                broadcast_group(
                    step,
                    rank_id,
                    partial_meta,
                    partial_numerator,
                    received_meta,
                    received_numerator,
                    sender_signals,
                    num_groups,
                )
                T.dist.submit()
                if step > 0:
                    group = step - 1
                    for head in T.Tiles((heads_per_group,)):
                        maximum[head] = partial_meta[group, 0, head]
                        denominator[head] = partial_meta[group, 1, head]
                    T.copy(partial_numerator[group, 0:heads_per_group, 0:dim], numerator)
                    completion = T.dist.completion(sender_signals, expected_deltas=expected_deltas)
                    while T.dist.has_pending(completion):
                        source_rank = T.dist.wait_any(completion)
                        T.assume(source_rank >= 0 and source_rank < world_size)
                        combine_source(
                            group * world_size + source_rank,
                            received_meta,
                            received_numerator,
                            maximum,
                            denominator,
                            numerator,
                        )
                    T.dist.wait_all(completion)
                    for head, feature in T.Tiles((heads_per_group, dim)):
                        numerator[head, feature] /= denominator[head]
                    batch_index = group // local_kv_heads
                    head_start = (group % local_kv_heads) * heads_per_group
                    T.copy(
                        numerator,
                        output[batch_index, head_start : head_start + heads_per_group, 0:dim],
                    )

    return main


@pytest.mark.parametrize("dist_mode", ["direct", "proxy"])
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("factory", [pytest.param(flash_decode_allgather_overlap_meta_wait_any_kernel_factory, id="overlap_meta")])
def test_full_workload_codegen_validates(tmp_path, dist_mode, factory, world_size):
    func = factory.get_tir(
        batch=4, heads=256, kv_heads=8, seqlen_kv=world_size * 256, dim=128, block_kv=128, num_stages=2, world_size=world_size
    )
    (tmp_path / "input_tir.py").write_text(func.script())
    write_sunmmio_codegen_logs(case_name=tmp_path.name, kernel=func)
    (tmp_path / "phase.txt").write_text("TIR lowering\n")
    result = lower_to_device_tir(func, pass_configs={"tl.sunmmio_dist_mode": dist_mode})
    (tmp_path / "device_tir.py").write_text(result.device_mod.script())
    write_sunmmio_codegen_logs(case_name=tmp_path.name, tir_mod=result.device_mod)
    (tmp_path / "phase.txt").write_text("SUVM codegen\n")
    assert collect_calls(result.device_mod, "tl.dist_put_")
    source = codegen_sunmmio_suvm_mlir(result.device_mod, log_case_name=tmp_path.name)
    (tmp_path / "phase.txt").write_text("SUVM verification\n")
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-device-validate"))
    for token in ("suvm.dist.batch_put", "suvm.dist.batch_signal", "suvm.dist.batch_submit", "suvm.dist.flush", "peer_writable"):
        assert token in source
    assert "suvm.tc.mma" in source
    assert "suvm.dist.signal_wait" in source or "suvm.dist.signal_fetch" in source
    # Only the exit drain should remain, after the final output copy.
    assert len(collect_calls(result.device_mod, "tl.dist_wait_send")) == 1
    assert source.count("suvm.dist.flush") == 1
    assert source.rindex("suvm.copy_async") < source.index("suvm.dist.flush") < source.index("return")


if __name__ == "__main__":
    tilelang.testing.main()
