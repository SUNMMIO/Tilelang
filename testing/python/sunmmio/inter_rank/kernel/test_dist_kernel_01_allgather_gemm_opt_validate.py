"""Validate full AllGather-GEMM workloads for SunMMIO codegen.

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
_MESH_ROWS, _MESH_COLS = get_sunmmio_target_mesh_config()


@T.macro
def _summa_gemm(
    source_tokens,
    qkv_weight,
    qkv_output,
    source_rank,
    input_row,
    output_row,
    num_rows,
    core_hidden,
    core_width,
):
    token_panel = T.alloc_shared((_BLOCK_M, _BLOCK_K * _MESH_COLS), T.bfloat16)
    weight_panel = T.alloc_shared((_BLOCK_K * _MESH_ROWS, _BLOCK_N), T.bfloat16)
    output_tile = T.alloc_shared((_BLOCK_M, _BLOCK_N), T.float32)

    for row_block in T.serial(num_rows // _BLOCK_M):
        for column_block in T.serial(core_width // _BLOCK_N):
            T.clear(output_tile)
            for reduction_block in T.serial(core_hidden // _BLOCK_K):
                row_start = input_row + row_block * _BLOCK_M
                reduction_start = reduction_block * _BLOCK_K
                column_start = column_block * _BLOCK_N
                T.comm.all_gather(
                    source_tokens[
                        row_start : row_start + _BLOCK_M,
                        reduction_start : reduction_start + _BLOCK_K,
                    ],
                    token_panel,
                    direction="horizontal",
                    axis=-1,
                )
                T.comm.all_gather(
                    qkv_weight[
                        reduction_start : reduction_start + _BLOCK_K,
                        column_start : column_start + _BLOCK_N,
                    ],
                    weight_panel,
                    direction="vertical",
                    axis=0,
                )
                T.gemm(token_panel, weight_panel, output_tile)
            T.copy(
                output_tile,
                qkv_output[
                    source_rank,
                    output_row + row_block * _BLOCK_M,
                    column_block * _BLOCK_N,
                ],
            )


@tilelang.jit(target="sunmmio")
def allgather_gemm_direct_chunked_kernel_factory(num_tokens=2048, hidden_size=512, world_size: int = 1):
    """Broadcast two alternating chunks and reuse them after consumption ACKs."""

    tokens_per_rank = num_tokens // world_size
    packed_width = 3 * hidden_size
    placement = T.placement.full_shard(0, 1)

    @T.macro
    def broadcast_chunk(chunk, tokens, send_tokens, gathered_tokens, signals):
        """Stage one chunk and enqueue its peer copies; main submits the batch."""
        core_hidden = send_tokens.shape[1]
        T.copy(
            tokens[chunk * _BLOCK_M : (chunk + 1) * _BLOCK_M, 0:core_hidden],
            send_tokens,
        )
        # Track completion per source rank so the slot can be reused after consumption ACKs.
        _completed = T.dist.all_gather(send_tokens, gathered_tokens, signals=signals, axis=0)

    @T.prim_func
    def main(
        tokens: T.MeshTensor(
            (num_tokens, hidden_size),
            placement,
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        qkv_weight: T.MeshTensor(
            (hidden_size, packed_width),
            placement,
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(1),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        qkv_output: T.MeshTensor(
            (world_size, tokens_per_rank, packed_width),
            T.placement.full_shard(1, 2),
            dtype=T.float32,
            rank_placement=T.dist.placement.shard(2),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            T.assume(rank_id >= 0 and rank_id < world_size)
            core_tokens, core_hidden = tokens.local_shape
            _, core_width = qkv_weight.local_shape
            num_rounds = core_tokens // _BLOCK_M
            send_tokens_0 = T.alloc_shared((_BLOCK_M, core_hidden), T.bfloat16)
            send_tokens_1 = T.alloc_shared((_BLOCK_M, core_hidden), T.bfloat16)
            gathered_tokens_0 = T.alloc_shared((world_size * _BLOCK_M, core_hidden), T.bfloat16)
            gathered_tokens_1 = T.alloc_shared((world_size * _BLOCK_M, core_hidden), T.bfloat16)
            data_ready_0 = T.dist.signals(world_size)
            data_ready_1 = T.dist.signals(world_size)
            consumed_0 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            consumed_1 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)

            broadcast_chunk(0, tokens, send_tokens_0, gathered_tokens_0, data_ready_0)
            T.dist.submit()
            if num_rounds > 1:
                broadcast_chunk(1, tokens, send_tokens_1, gathered_tokens_1, data_ready_1)
                T.dist.submit()

            for pair in T.serial(T.ceildiv(num_rounds, 2)):
                round_0 = pair * 2
                T.dist.wait_all(data_ready_0)
                for source_rank in T.serial(world_size):
                    _summa_gemm(
                        gathered_tokens_0,
                        qkv_weight,
                        qkv_output,
                        source_rank,
                        source_rank * _BLOCK_M,
                        round_0 * _BLOCK_M,
                        _BLOCK_M,
                        core_hidden,
                        core_width,
                    )
                T.dist.barrier_arrive(consumed_0, submit=True)

                if round_0 + 2 < num_rounds:
                    T.dist.wait_signal(consumed_0)
                    broadcast_chunk(
                        round_0 + 2,
                        tokens,
                        send_tokens_0,
                        gathered_tokens_0,
                        data_ready_0,
                    )
                    T.dist.submit()

                round_1 = round_0 + 1
                if round_1 < num_rounds:
                    T.dist.wait_all(data_ready_1)
                    for source_rank in T.serial(world_size):
                        _summa_gemm(
                            gathered_tokens_1,
                            qkv_weight,
                            qkv_output,
                            source_rank,
                            source_rank * _BLOCK_M,
                            round_1 * _BLOCK_M,
                            _BLOCK_M,
                            core_hidden,
                            core_width,
                        )
                    T.dist.barrier_arrive(consumed_1, submit=True)

                    if round_1 + 2 < num_rounds:
                        T.dist.wait_signal(consumed_1)
                        broadcast_chunk(
                            round_1 + 2,
                            tokens,
                            send_tokens_1,
                            gathered_tokens_1,
                            data_ready_1,
                        )
                        T.dist.submit()

            T.dist.wait_signal(consumed_0)
            if num_rounds > 1:
                T.dist.wait_signal(consumed_1)

    return main


@tilelang.jit(target="sunmmio")
def allgather_gemm_ring_kernel_factory(num_tokens=2048, hidden_size=512, world_size: int = 1):
    """Forward each source shard to the next Rank while computing its GEMM."""

    tokens_per_rank = num_tokens // world_size
    packed_width = 3 * hidden_size
    placement = T.placement.full_shard(0, 1)

    @T.prim_func
    def main(
        tokens: T.MeshTensor(
            (num_tokens, hidden_size),
            placement,
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        qkv_weight: T.MeshTensor(
            (hidden_size, packed_width),
            placement,
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(1),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        qkv_output: T.MeshTensor(
            (world_size, tokens_per_rank, packed_width),
            T.placement.full_shard(1, 2),
            dtype=T.float32,
            rank_placement=T.dist.placement.shard(2),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            T.assume(rank_id >= 0 and rank_id < world_size)
            core_tokens, core_hidden = tokens.local_shape
            _, core_width = qkv_weight.local_shape
            current_tokens = T.alloc_shared((core_tokens, core_hidden), T.bfloat16)
            received_tokens = T.alloc_shared((core_tokens, core_hidden), T.bfloat16)
            data_ready = T.dist.signal()
            round_barrier = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)

            T.copy(tokens, current_tokens)

            for step in T.serial(world_size):
                source_rank = (rank_id - step + world_size) % world_size
                if step + 1 < world_size:
                    T.dist.put(
                        current_tokens,
                        received_tokens,
                        dst_rank=(rank_id + 1) % world_size,
                        signal=data_ready,
                        submit=True,
                    )

                _summa_gemm(
                    current_tokens,
                    qkv_weight,
                    qkv_output,
                    source_rank,
                    0,
                    0,
                    core_tokens,
                    core_hidden,
                    core_width,
                )

                if step + 1 < world_size:
                    T.dist.wait_signal(data_ready)
                    T.dist.barrier(signal=round_barrier)
                    T.copy(received_tokens, current_tokens)

    return main


@pytest.mark.parametrize("dist_mode", ["direct", "proxy"])
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(allgather_gemm_direct_chunked_kernel_factory, id="direct_chunked"),
        pytest.param(allgather_gemm_ring_kernel_factory, id="ring"),
    ],
)
def test_full_workload_codegen_validates(tmp_path, dist_mode, factory, world_size):
    func = factory.get_tir(num_tokens=world_size * 384, hidden_size=512, world_size=world_size)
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
