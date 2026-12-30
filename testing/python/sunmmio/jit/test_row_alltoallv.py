"""Check per-core slots and remote completions across two ROW exchanges."""

import numpy as np
import pytest

import tilelang
import tilelang.language as T
from tilelang.jit.adapter.sunmmio import SymmetricMemory, SymmetricTensorSpec


@T.macro
def _prepare(src, send, recv, rank, core, phase, base):
    for peer in T.serial(send.shape[0]):
        for row in T.serial(4):
            # The reverse edge generally has a different count. The receiver
            # evaluates the sender's formula with the endpoints transposed.
            send[peer, row] = (rank + 2 * peer + core // 4 + 2 * row + core % 4 + phase) % 3
            recv[peer, row] = (peer + 2 * rank + row + 2 * (core // 4) + core % 4 + phase) % 3
            # Distinguish the two tiles. A count of one still moves both.
            for k in T.serial(2):
                for i, j in T.Tiles([32, 32]):
                    src[peer, row, k, i, j] = T.Cast(T.float32, base + k * 20000 + rank * 10000 + core * 100 + peer * 4 + row)


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def row_slots(dram, world_size=2):
    shape = (world_size, 4, 2, 32, 32)
    placement = T.placement.mesh_as_line(0)

    @T.prim_func
    def main(
        output: T.MeshTensor((16 * world_size, 4, 2, 32, 32), placement, dtype=T.float32, device_mesh_config=(4, 4)),
        seen: T.MeshTensor((4096,), placement, dtype=T.int32, device_mesh_config=(4, 4)),
        rank: T.dist.RankId,
        seed: T.int32,
    ):
        with T.Kernel() as core:
            src = T.alloc_shared(shape, T.float32)
            dst = T.alloc_shared(shape, T.float32)
            send = T.alloc_shared((world_size, 4), T.int32)
            recv = T.alloc_shared((world_size, 4), T.int32)
            visits = T.alloc_shared((256,), T.int32)
            T.fill(visits, 0)
            if not dram:
                T.fill(dst, -1)
            ready = T.dist.signals(world_size * 4)
            _prepare(src, send, recv, rank, core, seed + 1, 50000)
            T.dist.barrier()
            first = T.dist.all_to_allv(
                src, output if dram else dst, send_counts=send, recv_counts=recv, signals=ready, domain="row", submit=True
            )
            T.dist.wait_all(first)
            # Drain all receivers before reusing the same slots and signals.
            T.dist.barrier()
            _prepare(src, send, recv, rank, core, seed, 0)
            T.dist.barrier()
            second = T.dist.all_to_allv(
                src, output if dram else dst, send_counts=send, recv_counts=recv, signals=ready, domain="row", submit=True
            )
            while T.dist.has_pending(second):
                member = T.dist.wait_any(second)
                if member >= 0 and member < world_size * 4:
                    visits[member] += 1
                else:
                    visits[255] += 1
            T.copy(visits, seen)
            if not dram:
                for peer in T.serial(world_size):
                    for row in T.serial(4):
                        for k in T.serial(2):
                            T.copy(dst[peer, row, k, :, :], output[peer, row, k, :, :])

    return main


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("dram", [False, True], ids=["rsram", "dram"])
def test_sparse_row_alltoallv_reuses_slots(tmp_path, dram):
    sunsim = pytest.importorskip("sunsim")
    if not hasattr(sunsim, "CommGroup"):
        pytest.skip("requires sunsim.CommGroup")
    world = 2
    kernel = row_slots.compile(dram, world_size=world)
    shape = (16 * world, 4, 2, 32, 32)
    group = sunsim.CommGroup(devices=world)
    placement = sunsim.S16(0)
    if dram:
        spec = SymmetricTensorSpec(shape, np.float32, placement)
        outputs = SymmetricMemory.create(group=group, kernels=[kernel], tensors={"output": spec})["output"]
    else:
        outputs = [group[r].global_tensor(shape, np.float32, placement=placement) for r in range(world)]
    args = []
    for rank, output in enumerate(outputs):
        output.array = np.full(shape, -1, np.float32)
        seen = group[rank].global_tensor(data=np.full(4096, -1, np.int32), placement=placement)
        args.append((output, seen, 1))
    result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path / "gem5")
    assert result.exit_code == 0
    for rank, (out, seen, seed) in enumerate(args):
        expected = np.full(shape, -1, np.float32)
        visits = np.zeros((16, 256), np.int32)
        for core, peer, row in np.ndindex(16, world, 4):
            my_row, col = divmod(core, 4)
            edge = peer + 2 * rank + row + 2 * my_row + col + seed
            payload = peer * 10000 + (4 * row + col) * 100 + rank * 4 + my_row
            for k in range(2):
                slot = (core * world + peer, row, k)
                if (edge + 1) % 3:
                    expected[slot] = 50000 + k * 20000 + payload
                if edge % 3:
                    expected[slot] = k * 20000 + payload
            if edge % 3 and peer != rank:
                visits[core, peer * 4 + row] = 1
        np.testing.assert_array_equal(out.result, expected)
        np.testing.assert_array_equal(seen.result.reshape(16, 256), visits)
