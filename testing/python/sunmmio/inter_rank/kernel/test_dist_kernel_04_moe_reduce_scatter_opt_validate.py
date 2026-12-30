"""Validate the MoE-ReduceScatter workload for SunMMIO codegen.

Standalone copies preserve the communication and compute schedule; ordinary
scopes/layouts use inference. Explicit mesh dimensions match compile-time tile
geometry. Tests retain actual dist leaves through SUVM.
"""

import os

import pytest

import tilelang
import tilelang.testing
import tilelang.language as T
from tilelang.utils.target import get_sunmmio_target_mesh_config

from testing.python.sunmmio.common.codegen_validation import (
    codegen_sunmmio_suvm_mlir,
    validate_suvm_mlir_with_npuir_opt,
    write_sunmmio_codegen_logs,
)
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_calls

os.environ.setdefault("SUNMMIO_TEST_PRINT", "0")
os.environ.setdefault("SUNMMIO_TEST_LOG_IR", "0")

_BLOCK_M = 32
_BLOCK_N = 32
_BLOCK_K = 32
_VALUE_SIGNAL_CAPACITY = 32
_MESH_ROWS, _MESH_COLS = get_sunmmio_target_mesh_config()


@tilelang.jit(target="sunmmio")
def moe_gemm_reduce_scatter_summa_kernel_factory(
    num_tokens=1536,
    expert_size=1024,
    hidden_size=512,
    num_experts=3,
    world_size: int = 1,
):
    """Compute owner chunks with coherent Mesh SUMMA, then reduce by source.

    Input is BF16 [P,T/P,F], with the same Rank/core placement as the SUMMA
    up-projection output. Output is FP32 [T,H], Rank-sharded on T and
    core-sharded on T/H. Expert capacity, T/(P*4), F/(P*4) and H/4 must be
    multiples of 32. All cores participate in every expert's panel exchange.
    """

    tokens_per_rank = num_tokens // world_size
    core_tokens = tokens_per_rank // _MESH_ROWS
    core_expert_size = expert_size // world_size // _MESH_COLS
    core_hidden = hidden_size // _MESH_COLS
    expert_capacity = num_tokens // num_experts
    chunks_per_core = core_tokens // _BLOCK_M
    num_slots = world_size * chunks_per_core
    sender_signal_kind = T.dist.SignalKind.SRAM_FLAGREG_VALUE if world_size <= _VALUE_SIGNAL_CAPACITY else T.dist.SignalKind.SRAM_MEMORY

    @T.macro
    def compute_chunk(
        destination_rank,
        chunk,
        core_row,
        expert_activations,
        expert_weights,
        partial_chunks,
    ):
        local_start = chunk * _BLOCK_M
        token_start = destination_rank * tokens_per_rank + core_row * core_tokens + local_start
        slot = destination_rank * chunks_per_core + chunk
        activation_piece = T.alloc_shared((_BLOCK_M, _BLOCK_K), T.bfloat16)
        activation_panel = T.alloc_shared((_BLOCK_M, _BLOCK_K * _MESH_COLS), T.bfloat16)
        gemm_activations = T.alloc_shared((_BLOCK_M, _BLOCK_K * _MESH_COLS), T.bfloat16)
        weight_piece = T.alloc_shared((_BLOCK_K, _BLOCK_N), T.bfloat16)
        weight_panel = T.alloc_shared((_BLOCK_K * _MESH_ROWS, _BLOCK_N), T.bfloat16)
        partial_tile = T.alloc_shared((_BLOCK_M, _BLOCK_N), T.float32)

        for expert in T.serial(num_experts):
            for output_block in T.serial(core_hidden // _BLOCK_N):
                output_start = output_block * _BLOCK_N
                T.clear(partial_tile)
                for reduction_block in T.serial(core_expert_size // _BLOCK_K):
                    reduction_start = reduction_block * _BLOCK_K
                    T.copy(
                        expert_activations[
                            destination_rank,
                            local_start : local_start + _BLOCK_M,
                            reduction_start : reduction_start + _BLOCK_K,
                        ],
                        activation_piece,
                    )
                    T.comm.all_gather(
                        activation_piece,
                        activation_panel,
                        direction="horizontal",
                        axis=-1,
                    )
                    T.copy(
                        expert_weights[
                            expert,
                            reduction_start : reduction_start + _BLOCK_K,
                            output_start : output_start + _BLOCK_N,
                        ],
                        weight_piece,
                    )
                    T.comm.all_gather(
                        weight_piece,
                        weight_panel,
                        direction="vertical",
                        axis=0,
                    )
                    if token_start // expert_capacity == expert:
                        T.copy(activation_panel, gemm_activations)
                        T.gemm(gemm_activations, weight_panel, partial_tile)
                if token_start // expert_capacity == expert:
                    T.copy(
                        partial_tile,
                        partial_chunks[
                            slot,
                            0:_BLOCK_M,
                            output_start : output_start + _BLOCK_N,
                        ],
                    )

    @T.prim_func
    def main(
        expert_activations: T.MeshTensor(
            (world_size, tokens_per_rank, expert_size),
            T.placement.full_shard(1, 2),
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(2),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        expert_weights: T.MeshTensor(
            (num_experts, expert_size, hidden_size),
            T.placement.full_shard(1, 2),
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(1),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        output: T.MeshTensor(
            (num_tokens, hidden_size),
            T.placement.full_shard(0, 1),
            dtype=T.float32,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel() as core_id:
            T.assume(rank_id >= 0 and rank_id < world_size)
            core_row = core_id // _MESH_COLS
            partial_chunks = T.alloc_shared((num_slots, _BLOCK_M, core_hidden), T.float32)
            received_partials = T.alloc_shared((num_slots, _BLOCK_M, core_hidden), T.float32)
            expected_deltas = T.alloc_shared((world_size,), T.uint32)
            source_ready = T.dist.signals(world_size, kind=sender_signal_kind, expect="manual")

            accumulator = T.alloc_shared((_BLOCK_M, core_hidden), T.float32)
            source_partial = T.alloc_shared((_BLOCK_M, core_hidden), T.float32)

            for source_rank in T.serial(world_size):
                expected_deltas[source_rank] = T.if_then_else(source_rank == rank_id, 0, 1)

            for step in T.serial(chunks_per_core + 1):
                for rank_offset in T.serial(1, world_size + 1):
                    destination_rank = (rank_id + rank_offset) % world_size
                    if step < chunks_per_core:
                        compute_chunk(
                            destination_rank,
                            step,
                            core_row,
                            expert_activations,
                            expert_weights,
                            partial_chunks,
                        )
                        if destination_rank != rank_id:
                            send_slot = destination_rank * chunks_per_core + step
                            receive_slot = step * world_size + rank_id
                            T.dist.put(
                                partial_chunks[send_slot, 0:_BLOCK_M, 0:core_hidden],
                                received_partials[receive_slot, 0:_BLOCK_M, 0:core_hidden],
                                dst_rank=destination_rank,
                                signal=source_ready[rank_id],
                                submit=True,
                            )
                if step > 0:
                    chunk = step - 1
                    local_slot = rank_id * chunks_per_core + chunk
                    T.copy(partial_chunks[local_slot, 0:_BLOCK_M, 0:core_hidden], accumulator)
                    completion = T.dist.completion(source_ready, expected_deltas=expected_deltas)
                    while T.dist.has_pending(completion):
                        source_rank = T.dist.wait_any(completion)
                        T.assume(source_rank >= 0 and source_rank < world_size)
                        source_slot = chunk * world_size + source_rank
                        T.copy(
                            received_partials[source_slot, 0:_BLOCK_M, 0:core_hidden],
                            source_partial,
                        )
                        for row, hidden in T.Tiles((_BLOCK_M, core_hidden), parallel=True):
                            accumulator[row, hidden] += source_partial[row, hidden]
                    T.dist.wait_all(completion)
                    T.copy(
                        accumulator,
                        output[chunk * _BLOCK_M : (chunk + 1) * _BLOCK_M, 0:core_hidden],
                    )

    return main


@pytest.mark.parametrize("dist_mode", ["direct", "proxy"])
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("factory", [pytest.param(moe_gemm_reduce_scatter_summa_kernel_factory, id="summa")])
def test_full_workload_codegen_validates(tmp_path, dist_mode, factory, world_size):
    func = factory.get_tir(num_tokens=world_size * 384, hidden_size=128, expert_size=world_size * 128, num_experts=3, world_size=world_size)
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
