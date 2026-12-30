"""Validate the AllGather-MoE workload for SunMMIO codegen.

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

_ROUTE_WIDTH = 32
_BLOCK_M = 32
_BLOCK_N = 32
_BLOCK_K = 32
_VALUE_SIGNAL_CAPACITY = 32
_MESH_ROWS, _MESH_COLS = get_sunmmio_target_mesh_config()


@tilelang.jit(target="sunmmio")
def allgather_moe_gemm_summa_kernel_factory(
    num_tokens=1536,
    hidden_size=512,
    expert_size=1024,
    num_experts=3,
    world_size: int = 1,
):
    """Use coherent Mesh SUMMA tasks over core-sharded Rank input shards.

    Shares the fixed expert route with the baseline. Output is BF16 [P,T/P,F],
    Rank-sharded on F and core-sharded on inner token/F, matching the SUMMA
    down-projection input. Expert capacity, T/(P*4), H/4 and F/(P*4) must be
    multiples of 32 on the fixed 4x4 mesh.
    """

    tokens_per_rank = num_tokens // world_size
    core_tokens = tokens_per_rank // _MESH_ROWS
    core_hidden = hidden_size // _MESH_COLS
    core_expert_size = expert_size // world_size // _MESH_COLS
    placement = T.placement.full_shard(0, 1)
    sender_signal_kind = T.dist.SignalKind.SRAM_FLAGREG_VALUE if world_size <= _VALUE_SIGNAL_CAPACITY else T.dist.SignalKind.SRAM_MEMORY

    @T.macro
    def compute_source(source_rank, gathered_tokens, gathered_expert_ids, expert_weights, output):
        token_panel = T.alloc_shared((_BLOCK_M, _BLOCK_K * _MESH_COLS), T.bfloat16)
        gemm_tokens = T.alloc_shared((_BLOCK_M, _BLOCK_K * _MESH_COLS), T.bfloat16)
        weight_piece = T.alloc_shared((_BLOCK_K, _BLOCK_N), T.bfloat16)
        weight_panel = T.alloc_shared((_BLOCK_K * _MESH_ROWS, _BLOCK_N), T.bfloat16)
        output_tile = T.alloc_shared((_BLOCK_M, _BLOCK_N), T.float32)
        output_cast = T.alloc_shared((_BLOCK_M, _BLOCK_N), T.bfloat16)

        for expert in T.serial(num_experts):
            for block in T.serial(core_tokens // _BLOCK_M):
                local_start = block * _BLOCK_M
                gathered_start = source_rank * core_tokens + local_start
                for output_block in T.serial(core_expert_size // _BLOCK_N):
                    output_start = output_block * _BLOCK_N
                    T.clear(output_tile)
                    for reduction_block in T.serial(core_hidden // _BLOCK_K):
                        reduction_start = reduction_block * _BLOCK_K
                        T.comm.all_gather(
                            gathered_tokens[
                                gathered_start : gathered_start + _BLOCK_M,
                                reduction_start : reduction_start + _BLOCK_K,
                            ],
                            token_panel,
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
                        if gathered_expert_ids[gathered_start, 0] == expert:
                            T.copy(token_panel, gemm_tokens)
                            T.gemm(gemm_tokens, weight_panel, output_tile)
                    if gathered_expert_ids[gathered_start, 0] == expert:
                        T.copy(output_tile, output_cast)
                        T.copy(
                            output_cast,
                            output[
                                source_rank,
                                local_start : local_start + _BLOCK_M,
                                output_start : output_start + _BLOCK_N,
                            ],
                        )

    @T.prim_func
    def main(
        tokens: T.MeshTensor(
            (num_tokens, hidden_size),
            placement,
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        expert_ids: T.MeshTensor(
            (num_tokens, _ROUTE_WIDTH),
            T.placement.row_shard(0),
            dtype=T.int32,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        expert_weights: T.MeshTensor(
            (num_experts, hidden_size, expert_size),
            T.placement.full_shard(1, 2),
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(2),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        output: T.MeshTensor(
            (world_size, tokens_per_rank, expert_size),
            T.placement.full_shard(1, 2),
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(2),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            T.assume(rank_id >= 0 and rank_id < world_size)
            send_tokens = T.alloc_shared((core_tokens, core_hidden), T.bfloat16)
            gathered_tokens = T.alloc_shared((world_size * core_tokens, core_hidden), T.bfloat16)
            send_expert_ids = T.alloc_shared((core_tokens, _ROUTE_WIDTH), T.int32)
            gathered_expert_ids = T.alloc_shared((world_size * core_tokens, _ROUTE_WIDTH), T.int32)
            source_ready = T.dist.signals(world_size, kind=sender_signal_kind, expect="manual")

            T.copy(tokens, send_tokens)
            T.copy(expert_ids, send_expert_ids)
            token_start = rank_id * core_tokens
            T.copy(
                send_tokens,
                gathered_tokens[token_start : token_start + core_tokens, 0:core_hidden],
            )
            T.copy(
                send_expert_ids,
                gathered_expert_ids[token_start : token_start + core_tokens, 0:_ROUTE_WIDTH],
            )
            for destination_rank in T.serial(world_size):
                if destination_rank != rank_id:
                    T.dist.put(
                        send_tokens,
                        gathered_tokens[token_start : token_start + core_tokens, 0:core_hidden],
                        dst_rank=destination_rank,
                        signal=source_ready[rank_id],
                    )
                    T.dist.put(
                        send_expert_ids,
                        gathered_expert_ids[token_start : token_start + core_tokens, 0:_ROUTE_WIDTH],
                        dst_rank=destination_rank,
                        signal=source_ready[rank_id],
                    )
            T.dist.submit()

            for source_offset in T.serial(world_size):
                source_rank = (rank_id + source_offset) % world_size
                if source_offset > 0:
                    T.dist.wait_signal(source_ready[source_rank], expected_delta=2)
                compute_source(source_rank, gathered_tokens, gathered_expert_ids, expert_weights, output)

    return main


@pytest.mark.parametrize("dist_mode", ["direct", "proxy"])
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("factory", [pytest.param(allgather_moe_gemm_summa_kernel_factory, id="summa")])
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
    assert source.rindex("suvm.dist.flush") < source.rindex("return")


if __name__ == "__main__":
    tilelang.testing.main()
