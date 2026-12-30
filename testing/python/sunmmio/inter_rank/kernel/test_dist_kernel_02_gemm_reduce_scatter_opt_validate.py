"""Validate full GEMM-ReduceScatter workloads for SunMMIO codegen.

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
def _compute_chunk(
    owner,
    matrix_a,
    matrix_b,
    partial_chunks,
    slot,
    core_rows,
    core_reduction,
    core_columns,
):
    left_panel = T.alloc_shared((1, _BLOCK_M, _BLOCK_K * _MESH_COLS), T.bfloat16)
    right_panel = T.alloc_shared((_BLOCK_K * _MESH_ROWS, _BLOCK_N), T.bfloat16)
    partial_tile = T.alloc_shared((_BLOCK_M, _BLOCK_N), T.float32)
    for row_block in T.serial(core_rows // _BLOCK_M):
        for column_block in T.serial(core_columns // _BLOCK_N):
            T.clear(partial_tile)
            for reduction_block in T.serial(core_reduction // _BLOCK_K):
                T.comm.all_gather(
                    matrix_a[
                        owner,
                        row_block * _BLOCK_M : (row_block + 1) * _BLOCK_M,
                        reduction_block * _BLOCK_K : (reduction_block + 1) * _BLOCK_K,
                    ],
                    left_panel,
                    direction="horizontal",
                    axis=-1,
                )
                T.comm.all_gather(
                    matrix_b[
                        reduction_block * _BLOCK_K : (reduction_block + 1) * _BLOCK_K,
                        column_block * _BLOCK_N : (column_block + 1) * _BLOCK_N,
                    ],
                    right_panel,
                    direction="vertical",
                    axis=0,
                )
                T.gemm(
                    left_panel[0, 0:_BLOCK_M, 0 : _BLOCK_K * _MESH_COLS],
                    right_panel,
                    partial_tile,
                )
            T.copy(
                partial_tile,
                partial_chunks[slot, row_block * _BLOCK_M, column_block * _BLOCK_N],
            )


@T.macro
def _accumulate_slot(accumulator, partial_chunks, slot):
    for row, column in T.Tiles(accumulator, parallel=True):
        accumulator[row, column] += partial_chunks[slot, row, column]


@tilelang.jit(target="sunmmio")
def gemm_reduce_scatter_direct_kernel_factory(
    num_rows=1024,
    num_columns=256,
    reduction_size=1024,
    world_size: int = 1,
):
    rows_per_rank = num_rows // world_size

    @T.prim_func
    def main(
        matrix_a: T.MeshTensor(
            (world_size, rows_per_rank, reduction_size),
            T.placement.full_shard(1, 2),
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(2),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        matrix_b: T.MeshTensor(
            (reduction_size, num_columns),
            T.placement.full_shard(0, 1),
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        output: T.MeshTensor(
            (num_rows, num_columns),
            T.placement.full_shard(0, 1),
            dtype=T.float32,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            T.assume(rank_id >= 0 and rank_id < world_size)
            _, core_rows, core_reduction = matrix_a.local_shape
            _, core_columns = matrix_b.local_shape
            partial_chunks = T.alloc_shared((world_size, core_rows, core_columns), T.float32)
            received_partials = T.alloc_shared((world_size, core_rows, core_columns), T.float32)
            accumulator = T.alloc_shared((core_rows, core_columns), T.float32)
            expected_deltas = T.alloc_shared((world_size,), T.uint32)
            source_ready = T.dist.signals(
                world_size,
                kind=(T.dist.SignalKind.SRAM_FLAGREG_VALUE if world_size <= 32 else T.dist.SignalKind.SRAM_MEMORY),
                expect="manual",
            )
            for source_rank in T.serial(world_size):
                expected_deltas[source_rank] = T.if_then_else(source_rank == rank_id, 0, 1)
            for rank_offset in T.serial(1, world_size + 1):
                owner = (rank_id + rank_offset) % world_size
                _compute_chunk(
                    owner,
                    matrix_a,
                    matrix_b,
                    partial_chunks,
                    owner,
                    core_rows,
                    core_reduction,
                    core_columns,
                )
                if owner != rank_id:
                    T.dist.put(
                        partial_chunks[owner, 0:core_rows, 0:core_columns],
                        received_partials[rank_id, 0:core_rows, 0:core_columns],
                        dst_rank=owner,
                        signal=source_ready[rank_id],
                        submit=True,
                    )
            T.copy(partial_chunks[rank_id, 0:core_rows, 0:core_columns], accumulator)
            completion = T.dist.completion(source_ready, expected_deltas=expected_deltas)
            while T.dist.has_pending(completion):
                source_rank = T.dist.wait_any(completion)
                T.assume(source_rank >= 0 and source_rank < world_size)
                _accumulate_slot(accumulator, received_partials, source_rank)
            T.copy(accumulator, output)

    return main


@tilelang.jit(target="sunmmio")
def gemm_reduce_scatter_direct_dual_slot_kernel_factory(
    num_rows=1024,
    num_columns=256,
    reduction_size=1024,
    world_size: int = 1,
):
    rows_per_rank = num_rows // world_size

    @T.prim_func
    def main(
        matrix_a: T.MeshTensor(
            (world_size, rows_per_rank, reduction_size),
            T.placement.full_shard(1, 2),
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(2),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        matrix_b: T.MeshTensor(
            (reduction_size, num_columns),
            T.placement.full_shard(0, 1),
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        output: T.MeshTensor(
            (num_rows, num_columns),
            T.placement.full_shard(0, 1),
            dtype=T.float32,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            T.assume(rank_id >= 0 and rank_id < world_size)
            _, core_rows, core_reduction = matrix_a.local_shape
            _, core_columns = matrix_b.local_shape
            send_slots = T.alloc_shared((2, core_rows, core_columns), T.float32)
            recv_slots = T.alloc_shared((2, core_rows, core_columns), T.float32)
            local_partial = T.alloc_shared((1, core_rows, core_columns), T.float32)
            accumulator = T.alloc_shared((core_rows, core_columns), T.float32)
            data_ready = T.dist.signals(2, kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            consumed_0 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            consumed_1 = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            T.clear(accumulator)
            for round_id in T.serial(world_size - 1):
                slot = round_id % 2
                if round_id >= 2:
                    if slot == 0:
                        T.dist.wait_signal(consumed_0)
                    else:
                        T.dist.wait_signal(consumed_1)
                owner = (rank_id + round_id + 1) % world_size
                _compute_chunk(
                    owner,
                    matrix_a,
                    matrix_b,
                    send_slots,
                    slot,
                    core_rows,
                    core_reduction,
                    core_columns,
                )
                T.dist.put(
                    send_slots[slot, 0:core_rows, 0:core_columns],
                    recv_slots[slot, 0:core_rows, 0:core_columns],
                    dst_rank=owner,
                    signal=data_ready[slot],
                    submit=True,
                )
                if round_id > 0:
                    previous_slot = (round_id - 1) % 2
                    T.dist.wait_signal(data_ready[previous_slot], expected_delta=1)
                    _accumulate_slot(accumulator, recv_slots, previous_slot)
                    if previous_slot == 0:
                        T.dist.barrier_arrive(consumed_0, submit=True)
                    else:
                        T.dist.barrier_arrive(consumed_1, submit=True)
            _compute_chunk(
                rank_id,
                matrix_a,
                matrix_b,
                local_partial,
                0,
                core_rows,
                core_reduction,
                core_columns,
            )
            _accumulate_slot(accumulator, local_partial, 0)
            last_slot = (world_size - 2) % 2
            T.dist.wait_signal(data_ready[last_slot], expected_delta=1)
            _accumulate_slot(accumulator, recv_slots, last_slot)
            if last_slot == 0:
                T.dist.barrier_arrive(consumed_0, submit=True)
            else:
                T.dist.barrier_arrive(consumed_1, submit=True)
            T.dist.wait_signal(consumed_0)
            if world_size > 2:
                T.dist.wait_signal(consumed_1)
            T.copy(accumulator, output)

    return main


@tilelang.jit(target="sunmmio")
def gemm_reduce_scatter_ring_kernel_factory(
    num_rows=1024,
    num_columns=256,
    reduction_size=1024,
    world_size: int = 1,
):
    rows_per_rank = num_rows // world_size

    @T.prim_func
    def main(
        matrix_a: T.MeshTensor(
            (world_size, rows_per_rank, reduction_size),
            T.placement.full_shard(1, 2),
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(2),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        matrix_b: T.MeshTensor(
            (reduction_size, num_columns),
            T.placement.full_shard(0, 1),
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        output: T.MeshTensor(
            (num_rows, num_columns),
            T.placement.full_shard(0, 1),
            dtype=T.float32,
            rank_placement=T.dist.placement.shard(0),
            device_mesh_config=(_MESH_ROWS, _MESH_COLS),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            T.assume(rank_id >= 0 and rank_id < world_size)
            _, core_rows, core_reduction = matrix_a.local_shape
            _, core_columns = matrix_b.local_shape
            current_chunk = T.alloc_shared((1, core_rows, core_columns), T.float32)
            local_partial = T.alloc_shared((1, core_rows, core_columns), T.float32)
            received_partial = T.alloc_shared((1, core_rows, core_columns), T.float32)
            data_ready = T.dist.signal()
            round_barrier = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            for step in T.serial(world_size):
                owner = (rank_id - step - 1 + 2 * world_size) % world_size
                if step > 0:
                    T.dist.put(
                        current_chunk,
                        received_partial,
                        dst_rank=(rank_id + 1) % world_size,
                        signal=data_ready,
                        submit=True,
                    )
                _compute_chunk(
                    owner,
                    matrix_a,
                    matrix_b,
                    local_partial,
                    0,
                    core_rows,
                    core_reduction,
                    core_columns,
                )
                if step > 0:
                    T.dist.wait_signal(data_ready)
                    for row, column in T.Tiles((core_rows, core_columns), parallel=True):
                        local_partial[0, row, column] += received_partial[0, row, column]
                    T.dist.barrier(signal=round_barrier)
                T.copy(local_partial, current_chunk)
            T.copy(current_chunk[0, 0:core_rows, 0:core_columns], output)

    return main


@pytest.mark.parametrize("dist_mode", ["direct", "proxy"])
@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(gemm_reduce_scatter_direct_kernel_factory, id="direct"),
        pytest.param(gemm_reduce_scatter_direct_dual_slot_kernel_factory, id="dual_slot"),
        pytest.param(gemm_reduce_scatter_ring_kernel_factory, id="ring"),
    ],
)
def test_full_workload_codegen_validates(tmp_path, dist_mode, factory, world_size):
    func = factory.get_tir(num_rows=world_size * 256, num_columns=128, reduction_size=world_size * 128, world_size=world_size)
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
    if factory is gemm_reduce_scatter_ring_kernel_factory:
        # Only Direct can infer sender completion from the barrier submit.
        # Proxy protects current_chunk before the loop overwrites it.
        assert source.count("suvm.dist.batch_submit") == 2
        assert source.count("suvm.dist.flush") == 1
        if dist_mode == "proxy":
            assert source.rindex("suvm.dist.batch_submit") < source.index("suvm.dist.flush") < source.rindex("suvm.copy_async")
        else:
            assert source.rindex("suvm.copy_async") < source.index("suvm.dist.flush")
    if factory in (gemm_reduce_scatter_direct_kernel_factory, gemm_reduce_scatter_direct_dual_slot_kernel_factory):
        # With four ranks, a proxy sender may still be reading slot 0 when
        # the next round wants to reuse it, even after the receiver ACK.
        reuse = factory is gemm_reduce_scatter_direct_dual_slot_kernel_factory and world_size == 4
        drains = 2 if dist_mode == "proxy" and reuse else 1
        assert len(collect_calls(result.device_mod, "tl.dist_wait_send")) == drains
        assert source.count("suvm.dist.flush") == drains
        if drains == 2:
            assert source.index("suvm.dist.flush") < source.index("suvm.tc.mma")
        assert source.index("suvm.tc.mma") < source.index("suvm.dist.batch_put") < source.index("suvm.dist.batch_submit")
        assert source.rindex("suvm.dist.batch_submit") < source.rindex("suvm.dist.flush")
        if reuse:
            # Slot 0 is reused in round 2 and still needs the receiver's consumed signal.
            assert source.index("suvm.dist.signal_wait") < source.index("suvm.tc.mma")


if __name__ == "__main__":
    tilelang.testing.main()
