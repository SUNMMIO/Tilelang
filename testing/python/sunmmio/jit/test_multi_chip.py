"""Multi-rank JIT launch through Sunsim CommGroup.

Compile one kernel for two ranks and submit one argument tuple per chip. The
tuple at index r supplies the arguments for group[r]. TileLang inserts r at
the parameter annotated with T.dist.RankId, wherever it appears in the kernel
signature. Tensor placement describes sharding within each chip's 4x4 mesh.

With the SunMMIO toolchain and Sunsim configured, run the launch example with:
    python -m pytest -c testing/pytest.ini -q testing/python/sunmmio/jit/test_multi_chip.py -m sunmmio_sunsim
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import tilelang
import tilelang.language as T
from tilelang.jit.adapter.sunmmio import SunmmioKernelABI, SunmmioSunsimKernelAdapter, SunmmioSunsimLibraryGenerator


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def gather_vectors(world_size: int = 2):
    @T.prim_func
    def main(
        src: T.MeshTensor((256,), T.placement.replicated(), T.int32),
        dst: T.MeshTensor((world_size * 256,), T.placement.replicated(), T.int32),
        rank: T.dist.RankId,
    ):
        with T.Kernel():
            local = T.alloc_shared((256,), T.int32)
            gathered = T.alloc_shared((world_size * 256,), T.int32)
            ready = T.dist.signal()
            T.copy(src, local)
            T.dist.all_gather(local, gathered, axis=0, signal=ready, submit=True)
            T.dist.wait_signal(ready)
            T.copy(gathered, dst)

    return main


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def padded_collective(operation, world_size: int = 2):
    # Each logical 100-row plane occupies 128 rows in the blocked layout.
    plane = (100, 32)
    slots = (world_size, *plane)
    source = plane if operation == "gather" else slots

    @T.prim_func
    def main(
        src: T.MeshTensor(source, T.placement.replicated(), T.bfloat16),
        dst: T.MeshTensor(slots, T.placement.replicated(), T.bfloat16),
        rank: T.dist.RankId,
    ):
        with T.Kernel():
            ready = T.dist.signals(world_size)
            if operation == "alltoallv":
                counts = T.alloc_shared((world_size,), T.int32)
                T.fill(counts, 1)
            for i in T.serial(3):
                lo = i * 32
                if operation == "gather":
                    done = T.dist.all_gather(src[lo : lo + 32, :], dst[:, lo : lo + 32, :], signals=ready, submit=True)
                elif operation == "alltoall":
                    done = T.dist.all_to_all(src[:, lo : lo + 32, :], dst[:, lo : lo + 32, :], signals=ready, submit=True)
                else:
                    done = T.dist.all_to_allv(
                        src[:, lo : lo + 32, :], dst[:, lo : lo + 32, :], send_counts=counts, recv_counts=counts, signals=ready, submit=True
                    )
                T.dist.wait_all(done)

    return main


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def fill_by_rank(world_size: int = 2):
    @T.prim_func
    def main(dst: T.MeshTensor((256,), T.placement.replicated(), T.int32), rank_id: T.dist.RankId, bias: T.int32):
        with T.Kernel():
            local = T.alloc_shared((256,), T.int32)
            T.fill(local, rank_id + bias)
            T.copy(local, dst)

    return main


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def exchange_by_core(world_size: int = 2):
    @T.prim_func
    def main(
        rank_id: T.dist.RankId,
        dst: T.MeshTensor((4096,), T.placement.mesh_as_line(0), dtype=T.int32, device_mesh_config=(4, 4)),
    ):
        with T.Kernel() as core_id:
            src = T.alloc_shared((256,), T.int32)
            received = T.alloc_shared((256,), T.int32)
            T.fill(src, rank_id * 100 + core_id)
            T.fill(received, -1)
            T.comm.put(src, received, core_id, (core_id // 2) * 2 + 1 - core_id % 2)
            T.copy(received, dst)

    return main


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def local_row_chain(world_size: int = 2):
    shape = (4096,)
    placement = T.placement.mesh_as_line(0)

    @T.prim_func
    def main(
        rank_id: T.dist.RankId,
        first: T.MeshTensor(shape, placement, T.int32),
        second: T.MeshTensor(shape, placement, T.int32),
    ):
        with T.Kernel() as core:
            src = T.alloc_shared((256,), T.int32)
            mid = T.alloc_shared((256,), T.int32)
            dst = T.alloc_shared((256,), T.int32)
            ready = T.dist.signal(kind=T.dist.SignalKind.SRAM_MEMORY)
            T.fill(src, rank_id * 100 + core)
            T.fill(mid, -1)
            T.fill(dst, -1)
            T.dist.routed_put(src, mid, routes=[[0, rank_id, 1]], signal=ready, submit=True)
            T.dist.routed_put(mid, dst, routes=[[1, rank_id, 2]], signal=ready, submit=True)
            T.dist.wait_signal(ready)
            T.copy(mid, first[:256])
            T.copy(dst, second[:256])

    return main


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def put_to_dram(world_size: int = 2):
    @T.prim_func
    def main(
        src: T.MeshTensor((256,), T.placement.replicated(), T.int32),
        rank_id: T.dist.RankId,
        dst: T.MeshTensor((256,), T.placement.replicated(), T.int32),
    ):
        with T.Kernel():
            local = T.alloc_shared((256,), T.int32)
            ready = T.dist.signal(kind=T.dist.SignalKind.DRAM_FLAGREG_INC, expect="manual")
            if rank_id == 0:
                T.copy(src, local)
                T.dist.put(local, dst, 1, signal=ready, submit=True)
            else:
                T.dist.wait_signal(ready, expected_delta=1)

    return main


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def put_data_ring(notify: bool, world_size: int = 2):
    placement = T.placement.mesh_as_line(0)

    @T.prim_func
    def main(
        src: T.MeshTensor((8192,), placement, T.int32),
        inbox: T.MeshTensor((8192,), placement, T.int32),
        rank: T.dist.RankId,
    ):
        with T.Kernel():
            peer = (rank + 1) % world_size
            if notify:
                ready = T.dist.signal(kind=T.dist.SignalKind.DRAM_FLAGREG_INC)
                T.dist.put_data(src[:256], inbox[:256], peer)
                T.dist.put_data(src[256:512], inbox[256:512], peer)
                T.dist.put_signal(ready, peer)
                T.dist.submit()
                T.dist.wait_signal(ready)
                block = T.alloc_shared((512,), T.int32)
                T.copy(inbox[:512], block)
                T.copy(block, src[:512])
            else:
                T.dist.put_data(src, inbox, peer, submit=True)

    return main


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def put_data_rows(mode: str, world_size: int = 2):
    placement = T.placement.mesh_as_line(0)

    @T.prim_func
    def main(
        src: T.MeshTensor((4096,), placement, T.int32),
        dst: T.MeshTensor((4096,), placement, T.int32),
        rank: T.dist.RankId,
    ):
        with T.Kernel() as core:
            peer = (rank + 1) % world_size
            row = core // T.mesh_ncols()
            if mode == "shift":
                T.dist.put_data(src, dst, peer, dst_row=(row + 1) % T.mesh_nrows(), submit=True)
            elif mode == "first_row":
                if row == 0:
                    T.dist.put_data(src, dst, peer, submit=True)
            else:
                mask = T.alloc_shared((256,), T.int32)
                T.copy(src[:256], mask)
                if mask[0] > 0:
                    T.dist.put_data(src, dst, peer, submit=True)

    return main


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def dram_signal_ring(world_size: int = 2, members: int = 33):
    placement = T.placement.mesh_as_line(0)

    @T.prim_func
    def main(
        src: T.MeshTensor((8192,), placement, T.int32),
        inbox: T.MeshTensor((4096,), placement, T.int32),
        observed: T.MeshTensor((8192,), placement, T.int32),
        rank: T.dist.RankId,
    ):
        with T.Kernel():
            # Compare the last assign flag with the first group requiring MEMORY.
            ready = T.dist.signals(members, expect="manual")
            ack = T.dist.signal(kind=T.dist.SignalKind.DRAM_MEMORY, expect="manual")
            block = T.alloc_shared((256,), T.int32)
            peer = (rank + 1) % world_size
            prev = (rank + world_size - 1) % world_size
            for step in T.serial(2):
                start = step * 256
                T.dist.put(src[start : start + 256], inbox[:256], peer, signal=ready[members - 1], submit=True)
                T.dist.wait_signal(ready[members - 1], expected_delta=1)
                # Consume the payload immediately after the wait. The sender
                # must wait for the acknowledgement before reusing the inbox.
                T.copy(inbox[:256], block)
                T.copy(block, observed[start : start + 256])
                T.dist.put_signal(ack, prev, submit=True)
                T.dist.wait_signal(ack, expected_delta=1)

    return main


def _dram_signal_layout():
    offset, alignment = map(int, tilelang.tvm.ffi.get_global_func("tl.SuCommHeapLayout")())
    return offset, alignment, alignment // np.dtype(np.uint64).itemsize


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def dram_signal_boundary_completion(world_size: int = 2):
    placement = T.placement.mesh_as_line(0)
    _, _, boundary = _dram_signal_layout()

    @T.prim_func
    def main(
        src: T.MeshTensor((8192,), placement, T.int32),
        inbox: T.MeshTensor((8192,), placement, T.int32),
        observed: T.MeshTensor((8192,), placement, T.int32),
        counts: T.MeshTensor((4096,), placement, T.int32),
        rank: T.dist.RankId,
        send_left_slot: T.int32,
    ):
        with T.Kernel():
            ready = T.dist.signals(boundary + 1, kind=T.dist.SignalKind.DRAM_MEMORY, expect="manual")
            deltas = T.alloc_shared((2 * boundary,), T.int32)
            visits = T.alloc_shared((256,), T.int32)
            block = T.alloc_shared((256,), T.int32)
            T.fill(deltas, 0)
            T.fill(visits, 0)
            deltas[boundary] = 2
            # Use opposite directions and distinct generations for the two
            # words straddling the ODMA boundary, even with only two ranks.
            peer = (rank + 1) % world_size
            prev = (rank + world_size - 1) % world_size
            if send_left_slot != 0:
                deltas[boundary - 1] = 1
                T.dist.put(src[:256], inbox[:256], peer, signal=ready[boundary - 1])
            T.dist.put_signal(ready[boundary], prev)
            T.dist.put(src[256:512], inbox[256:512], prev, signal=ready[boundary])
            T.dist.submit()
            done = T.dist.completion(ready, expected_deltas=deltas[: boundary + 1])
            # On relaunch only one member is active. The second iteration
            # must recheck the count updated by the first wait_any.
            for _ in T.serial(2):
                if T.dist.has_pending(done):
                    member = T.dist.wait_any(done)
                    if member == boundary - 1:
                        T.copy(inbox[:256], block)
                        T.copy(block, observed[:256])
                        visits[0] += 1
                    elif member == boundary:
                        T.copy(inbox[256:512], block)
                        T.copy(block, observed[256:512])
                        visits[1] += 1
                    else:
                        visits[2] += 1
            if T.dist.has_pending(done):
                visits[3] = 1
            T.copy(visits, counts[:256])

    return main


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def copy_dynamic_shard(shard_first, world_size: int = 2):
    m = T.dynamic("m")

    def tensor(shard):
        placement = T.dist.placement.shard(0) if shard else T.dist.placement.replicated()
        return T.MeshTensor((m, 256), T.placement.replicated(), T.float32, rank_placement=placement)

    @T.prim_func
    def main(A: tensor(shard_first), B: tensor(not shard_first), rank: T.dist.RankId):
        with T.Kernel():
            if shard_first:
                T.copy(A[0:32, :], B[0:32, :])
            else:
                T.copy(B[0:32, :], A[0:32, :])

    return main


class _GlobalTensor:
    def __init__(self, device, addr):
        self.device = device
        self.addr = addr
        self.shape = (256,)
        self.dtype = np.dtype("int32")
        self.local_bytes = 1024
        self.placement = [SimpleNamespace(), SimpleNamespace()]


class _CommGroup:
    def __init__(self, devices=2):
        self.launches = []
        self.devices = [SimpleNamespace(compute=SimpleNamespace(launch=self._launcher(rank))) for rank in range(devices)]
        self._tensors = []

    def allocate_tensor(self, rank):
        tensor = _GlobalTensor(rank, 0x100000000)
        self._tensors.append(tensor)
        return tensor

    def _launcher(self, rank):
        def launch(elf, name, *, args):
            self.launches.append((rank, elf, name, args))

        return launch

    def __len__(self):
        return len(self.devices)

    def __getitem__(self, rank):
        return self.devices[rank]

    def run(self, **kwargs):
        return self.launches, kwargs


@pytest.fixture
def mock_sunsim(monkeypatch):
    def compile_lib(self):
        self.artifact = SimpleNamespace(elf_path=Path("kernel.elf"), runtime_kernel_name=self.runtime_kernel_name)

    monkeypatch.setattr(tilelang.env, "TILELANG_DISABLE_CACHE", "1")
    monkeypatch.setattr(SunmmioSunsimLibraryGenerator, "compile_lib", compile_lib)
    monkeypatch.setattr(SunmmioSunsimLibraryGenerator, "load_lib", lambda self: None)
    sunsim = SimpleNamespace(
        CommGroup=_CommGroup,
        commgroup=SimpleNamespace(GlobalTensor=_GlobalTensor),
        Input=_GlobalTensor,
        Output=_GlobalTensor,
        Inout=_GlobalTensor,
        Descriptor=type(None),
    )
    monkeypatch.setattr(SunmmioSunsimKernelAdapter, "_import_sunsim", staticmethod(lambda: sunsim))
    return sunsim


@pytest.fixture
def mock_compiled_kernel(mock_sunsim):
    return fill_by_rank.compile(world_size=2)


@pytest.mark.parametrize("world_size", [2, 4])
def test_allgather_local_copy_compiles_without_rank_assumptions(mock_sunsim, world_size):
    assert gather_vectors.compile(world_size=world_size).adapter.abi.requires_sucomm


@pytest.mark.parametrize("members,kind", [(32, "assign"), (33, "memory")])
def test_payload_wait_before_first_read_at_flag_boundary(mock_sunsim, members, kind):
    kernel = dram_signal_ring.compile(world_size=2, members=members)
    source = kernel.get_kernel_source()
    submit = source.index("suvm.dist.batch_submit")
    wait = source.index("suvm.dist.signal_wait", submit)
    assert f"kind = {kind}, space = global" in source[wait:].splitlines()[0]
    assert wait < source.index("suvm.copy_async", submit)
    # The explicit ACK uses one memory word in both cases.
    assert kernel.adapter.abi.dram_memory_signal_count == (1 if members == 32 else 34)


def test_dram_signal_pool_abi(mock_sunsim):
    kernel = dram_signal_ring.compile(world_size=2)
    abi = kernel.adapter.abi
    assert abi.requires_sucomm and abi.dram_memory_signal_count == 34
    assert abi.public_param_names == ("src", "inbox", "observed", "rank")
    signature = next(line for line in kernel.get_kernel_source().splitlines() if "func.func" in line)
    assert signature.count("!suvm.dist.signal") == 1
    assert "kind = memory, space = global, count = 34>" in signature
    metadata = abi.to_json_dict()
    assert SunmmioKernelABI.from_json_dict(metadata) == abi
    del metadata["dram_memory_signal_count"]
    with pytest.raises(ValueError, match="missing required field.*dram_memory_signal_count"):
        SunmmioKernelABI.from_json_dict(metadata)


def test_explicit_rank_checked_before_sunsim_launch(mock_compiled_kernel, mock_sunsim):
    launches = []
    mock_sunsim.run = lambda **kwargs: launches.append(kwargs["args"])
    output = _GlobalTensor(0, 0)
    for rank in (-1, 2, 2**32):
        with pytest.raises(ValueError, match=r"RankId must be in \[0, 2\)"):
            mock_compiled_kernel(output, rank, 42)
    for rank in (True, 1.5):
        with pytest.raises(TypeError, match="RankId must be an integer"):
            mock_compiled_kernel(output, rank, 42)
    assert not launches
    for rank in (0, np.int32(1)):
        mock_compiled_kernel(output, rank, 42)
    names = mock_compiled_kernel.adapter.abi.device_param_names
    assert [args[names.index("rank_id")] for args in launches] == [0, 1]
    assert [args[names.index("bias")] for args in launches] == [42, 42]


@pytest.mark.parametrize("shard_first", [True, False])
def test_rank_shape_uses_replicated_source_in_either_order(mock_sunsim, shard_first):
    kernel = copy_dynamic_shard.compile(shard_first)
    abi = kernel.adapter.abi
    assert abi.runtime_scalars[0].source_param_index == int(shard_first)
    group = _CommGroup()
    shard = [group.allocate_tensor(rank) for rank in range(2)]
    full = [group.allocate_tensor(rank) for rank in range(2)]
    rank_args = list(zip(shard, full)) if shard_first else list(zip(full, shard))
    for tensor in shard + full:
        tensor.dtype = np.dtype("float32")
        tensor.local_bytes = 96 * 256 * 4
    for tensor in shard:
        tensor.shape = (33, 256)
    for m in (65, 66):
        for tensor in full:
            tensor.shape = (m, 256)
        group.launches.clear()
        kernel(group=group, rank_args=rank_args)
        assert [args[abi.device_param_names.index("m")] for *_, args in group.launches] == [m, m]

    group.launches.clear()
    with pytest.raises(ValueError, match=r"shape\[0\] must be 65, got 66"):
        kernel(group=group, rank_args=[(*args, 65) for args in rank_args])
    shard[1].shape = (32, 256)
    with pytest.raises(ValueError, match=r"rank 1 .*shape\[0\] must be 33, got 32"):
        kernel(group=group, rank_args=rank_args)
    assert not group.launches


@pytest.mark.parametrize(
    "dtype,capacity,error,message",
    [
        ("int32", 512, ValueError, "1024 bytes per core, got 512"),
        ("int32", None, ValueError, "1024 bytes per core, got None"),
        ("float32", 1024, TypeError, "requires dtype int32, got float32"),
    ],
)
def test_remote_dram_rejects_invalid_receiver_before_staging(mock_sunsim, monkeypatch, dtype, capacity, error, message):
    kernel = put_to_dram.compile()
    group = _CommGroup()
    rank_args = [(group.allocate_tensor(rank), group.allocate_tensor(rank)) for rank in range(2)]
    for _, dst in rank_args:
        dst.dtype = np.dtype("int32")
        dst.local_bytes = 2048
    rank_args[1][1].dtype = np.dtype(dtype)
    rank_args[1][1].local_bytes = capacity
    monkeypatch.setattr(kernel.adapter, "_stage_sucomm_heaps", lambda *_: pytest.fail("staged before group validation"))
    with pytest.raises(error, match=f"rank 1 .*'dst'.*{message}"):
        kernel(group=group, rank_args=rank_args)
    assert not group.launches


@pytest.mark.parametrize(
    "slot,attribute,value,error,message",
    [
        (0, "dtype", np.dtype("float32"), TypeError, "requires dtype int32"),
        (1, "dtype", np.dtype("float32"), TypeError, "requires dtype int32"),
        (1, "local_bytes", 1024, ValueError, "2048 bytes per core"),
        (1, "shape", (256,), ValueError, r"shape\[0\] must be 512"),
        (0, "shape", (2, 128), ValueError, "requires a rank-1 tensor"),
        (0, "placement", [SimpleNamespace(dim=0), SimpleNamespace()], ValueError, "placement dimensions"),
    ],
)
def test_local_tensor_contract_before_staging(mock_sunsim, monkeypatch, slot, attribute, value, error, message):
    kernel = gather_vectors.compile(world_size=2)
    metadata = kernel.adapter.abi.to_json_dict()
    kernel.adapter.abi = SunmmioKernelABI.from_json_dict(metadata)
    del metadata["local_dram"]
    with pytest.raises(ValueError, match="missing required field.*local_dram"):
        SunmmioKernelABI.from_json_dict(metadata)

    group = _CommGroup()
    args = [(group.allocate_tensor(rank), group.allocate_tensor(rank)) for rank in range(2)]
    for _, dst in args:
        dst.shape = (512,)
        dst.local_bytes = 2048
    setattr(args[1][slot], attribute, value)
    monkeypatch.setattr(kernel.adapter, "_stage_sucomm_heaps", lambda *_: pytest.fail("staged before validation"))
    with pytest.raises(error, match=f"rank 1 .*{message}"):
        kernel(group=group, rank_args=args)
    assert not group.launches


def test_local_dynamic_capacity_uses_own_padded_layout(mock_sunsim, monkeypatch):
    from testing.python.sunmmio.codegen.test_dist_basic_opt_validate import dynamic_layout_kernel

    kernel = tilelang.compile(dynamic_layout_kernel.get_tir(world_size=2), target="sunmmio", execution_backend="sunmmio_sunsim")
    kernel.adapter.abi = SunmmioKernelABI.from_json_dict(kernel.adapter.abi.to_json_dict())
    group = _CommGroup()
    args = [(group.allocate_tensor(rank), group.allocate_tensor(rank)) for rank in range(2)]
    for rank, (src, dst) in enumerate(args):
        src.shape = dst.shape = ((257, 129)[rank],)
        src.dtype = dst.dtype = np.dtype("float32")
        src.local_bytes = (2048, 1024)[rank]
        dst.local_bytes = 2048
        src.addr += rank * 2048
    monkeypatch.setattr(kernel.adapter, "_stage_sucomm_heaps", lambda *_: [(0,), (0,)])
    kernel(group=group, rank_args=args)
    assert len(group.launches) == 2
    group.launches.clear()
    args[0][0].local_bytes = 257 * 4
    with pytest.raises(ValueError, match="rank 0 .*'A'.*2048 bytes per core"):
        kernel(group=group, rank_args=args)
    assert not group.launches


def test_dynamic_remote_dram_uses_largest_sender_layout(mock_sunsim, monkeypatch):
    from testing.python.sunmmio.codegen.test_dist_basic_opt_validate import dynamic_layout_kernel

    func = dynamic_layout_kernel.get_tir(world_size=2)
    kernel = tilelang.compile(func, target="sunmmio", execution_backend="sunmmio_sunsim")
    group = _CommGroup()
    rank_args = [(group.allocate_tensor(rank), group.allocate_tensor(rank)) for rank in range(2)]
    for (src, dst), size in zip(rank_args, (257, 129), strict=True):
        src.shape = dst.shape = (size,)
        src.dtype = dst.dtype = np.dtype("float32")
        src.local_bytes = dst.local_bytes = 2048
    monkeypatch.setattr(kernel.adapter, "_stage_sucomm_heaps", lambda *_: [(0,), (0,)])
    # Both allocations cover the larger padded footprint, including rank 1.
    kernel(group=group, rank_args=rank_args)
    assert len(group.launches) == 2
    group.launches.clear()

    # Rank 1 still fits its own layout but cannot receive rank 0's full span.
    rank_args[1][1].local_bytes = 1024
    with pytest.raises(ValueError, match="rank 1 .*'B'.*2048 bytes per core, got 1024"):
        kernel(group=group, rank_args=rank_args)
    assert not group.launches


def test_jit_launches_each_chip_in_one_group(mock_compiled_kernel, tmp_path):
    group = _CommGroup()
    outputs = [group.allocate_tensor(rank) for rank in range(2)]
    rank_args = [(outputs[0], 10), (outputs[1], 20)]
    launches, options = mock_compiled_kernel(group=group, rank_args=rank_args, timeout=7, working_dir=str(tmp_path))

    abi = mock_compiled_kernel.adapter.abi
    assert abi.public_param_names == ("dst", "rank_id", "bias")
    assert abi.rank_id_index == 1
    assert [rank for rank, *_ in launches] == [0, 1]
    for rank, elf, name, args in launches:
        assert elf == Path("kernel.elf") and name == abi.kernel_name
        assert dict(zip(abi.device_param_names, args, strict=True)) == {"rank_id": rank, "dst": outputs[rank], "bias": 10 * (rank + 1)}
    assert options == {"timeout": 7, "working_dir": tmp_path}


def test_invalid_multi_chip_arguments_do_not_register_partial_launches(mock_compiled_kernel):
    group = _CommGroup()
    output = group.allocate_tensor(0)
    with pytest.raises(ValueError, match="world_size=2"):
        mock_compiled_kernel(group=group, rank_args=[(output, 10)])
    with pytest.raises(TypeError, match="chip 1"):
        mock_compiled_kernel(group=group, rank_args=[(output, 10), (output, 20)])
    assert group.launches == []


def test_multi_chip_rejects_tensors_from_another_group(mock_compiled_kernel):
    group = _CommGroup()
    other_group = _CommGroup()
    dst0, dst1 = (group.allocate_tensor(rank) for rank in range(2))
    foreign_dst = other_group.allocate_tensor(1)
    assert (foreign_dst.device, foreign_dst.addr) == (dst1.device, dst1.addr)

    with pytest.raises(ValueError, match="chip 1 argument 0.*launch CommGroup"):
        mock_compiled_kernel(group=group, rank_args=[(dst0, 10), (foreign_dst, 20)])

    assert group.launches == []
    assert other_group.launches == []


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_sucomm_heaps_are_reused_and_reset_per_group():
    sunsim = pytest.importorskip("sunsim")
    if not hasattr(sunsim, "CommGroup"):
        pytest.skip("requires sunsim.CommGroup")

    stage = SunmmioSunsimKernelAdapter._stage_sucomm_heaps
    group = sunsim.CommGroup(devices=2)
    addresses = stage(group, sunsim)
    expected = [heap.array.copy() for heap in group._tensors]
    for heap in group._tensors:
        heap.array = np.full_like(heap.array, 0xA5)

    assert stage(group, sunsim) == addresses
    assert len(group._tensors) == len(group)
    for heap, blocks in zip(group._tensors, expected, strict=True):
        np.testing.assert_array_equal(heap.array, blocks)

    other_group = sunsim.CommGroup(devices=2)
    stage(other_group, sunsim)
    assert len(other_group._tensors) == len(other_group)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_dram_signal_pool_alignment_growth_and_reset():
    sunsim = pytest.importorskip("sunsim")
    if not hasattr(sunsim, "CommGroup"):
        pytest.skip("requires sunsim.CommGroup")

    stage = SunmmioSunsimKernelAdapter._stage_sucomm_heaps
    group = sunsim.CommGroup(devices=2)
    offset, alignment, boundary = _dram_signal_layout()
    cores = sunsim.commgroup.MESH_CORES
    control = stage(group, sunsim)
    for args, heap in zip(control, group._tilelang_sucomm_heaps, strict=True):
        assert args == (heap.addr,)
        assert heap.array.shape == (cores, offset)

    first = stage(group, sunsim, boundary)
    old_heaps = group._tilelang_sucomm_heaps
    assert first[0] == first[1]
    for args, heap in zip(first, old_heaps, strict=True):
        assert args == (heap.addr, heap.addr + offset)
        assert args[1] % alignment == 0
        assert heap.shape == (cores, offset + alignment)

    grown = stage(group, sunsim, boundary + 1)
    assert grown[0] == grown[1] and grown != first
    assert all(heap.array is None for heap in old_heaps)
    allocation_count = len(group._tensors)
    for heap in group._tilelang_sucomm_heaps:
        assert heap.shape == (cores, offset + 2 * alignment)
        assert not heap.array[:, offset:].any()
        heap.array[:, offset:] = 0xA5
    assert stage(group, sunsim, 1) == grown
    for heap in group._tilelang_sucomm_heaps:
        assert not heap.array[:, offset:].any()
    assert stage(group, sunsim) == [(addr,) for addr, _ in grown]
    assert stage(group, sunsim, boundary + 1) == grown
    assert len(group._tensors) == allocation_count


def test_signal_pool_growth_budget_without_runtime():
    size = SunmmioSunsimKernelAdapter._sucomm_heap_size
    offset, alignment, _ = _dram_signal_layout()
    previous = offset + 2 * alignment
    minimum = offset + 3 * alignment
    allocator = SimpleNamespace(high_water=previous, alignment=alignment, capacity=previous + minimum + alignment)
    assert size(allocator, offset, 3 * alignment, previous) == offset + 4 * alignment
    allocator.capacity -= 1
    assert size(allocator, offset, 3 * alignment, previous) == minimum
    allocator.capacity -= alignment
    with pytest.raises(MemoryError, match="SuComm heap"):
        size(allocator, offset, 3 * alignment, previous)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_signal_pool_growth_preflights_capacity():
    sunsim = pytest.importorskip("sunsim")
    group = sunsim.CommGroup(devices=2)
    stage = SunmmioSunsimKernelAdapter._stage_sucomm_heaps
    offset, alignment, boundary = _dram_signal_layout()
    original = stage(group, sunsim, 2 * boundary)
    declared = group._declared.copy()
    used = group._dram.high_water
    minimum = offset + 3 * alignment

    group._dram.capacity = used + minimum - 1
    with pytest.raises(MemoryError, match="SuComm heap"):
        stage(group, sunsim, 2 * boundary + 1)
    assert group._declared == declared and group._dram.high_water == used
    assert stage(group, sunsim, 2 * boundary) == original

    # Exact fit succeeds on the same group, despite insufficient headroom to double.
    group._dram.capacity = used + minimum
    grown = stage(group, sunsim, 2 * boundary + 1)
    assert grown[0] == grown[1] and grown != original
    assert group._dram.high_water == group._dram.capacity
    assert all(heap.local_bytes == minimum for heap in group._tilelang_sucomm_heaps)


@pytest.fixture(params=["fresh", "disk-cache"])
def sunsim_runtime(request, tmp_path, monkeypatch):
    from tilelang.cache import _dispatch_map
    from tilelang.env import CacheState

    sunsim = pytest.importorskip("sunsim")
    if not hasattr(sunsim, "CommGroup"):
        pytest.skip("requires sunsim.CommGroup")
    use_disk_cache = request.param == "disk-cache"
    monkeypatch.setattr(tilelang.env, "TILELANG_DISABLE_CACHE", "0" if use_disk_cache else "1")
    if use_disk_cache:
        monkeypatch.setattr(tilelang.env, "TILELANG_CACHE_DIR", str(tmp_path / "cache"))
        monkeypatch.setattr(CacheState, "_enabled", True)
        monkeypatch.setattr(_dispatch_map["sunmmio_sunsim"], "_memory_cache", {})

    def compile_kernel(factory, world_size=2, **kwargs):
        kernel = factory.compile(world_size=world_size, **kwargs)
        if not use_disk_cache:
            return kernel

        _dispatch_map["sunmmio_sunsim"]._memory_cache.clear()

        def fail_compile(self):
            pytest.fail("multi-chip launch should reuse the cached ELF")

        with monkeypatch.context() as cache_patch:
            cache_patch.setattr(SunmmioSunsimLibraryGenerator, "compile_lib", fail_compile)
            return factory.compile(world_size=world_size, **kwargs)

    return sunsim, compile_kernel


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_local_output_validation_on_real_group(sunsim_runtime, monkeypatch):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(gather_vectors)
    monkeypatch.setattr(kernel.adapter, "_stage_sucomm_heaps", lambda *_: pytest.fail("staged before validation"))
    for shape, dtype, placement, error in [
        ((256,), np.int32, None, ValueError),
        ((512,), np.int32, sunsim.S16(0), ValueError),
        ((512,), np.float32, None, TypeError),
    ]:
        group = sunsim.CommGroup(devices=2)
        args = [(group[r].global_tensor((256,), np.int32), group[r].global_tensor(shape, dtype, placement=placement)) for r in range(2)]
        with pytest.raises(error, match="rank 0 .*'dst'"):
            kernel(group=group, rank_args=args)
        assert not group._compute_launches


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("world_size", [2, 4])
def test_allgather_vectors_in_rank_order(sunsim_runtime, tmp_path, world_size):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(gather_vectors, world_size=world_size)
    group = sunsim.CommGroup(devices=world_size)
    inputs = [np.arange(256, dtype=np.int32) + (rank + 1) * 65536 for rank in range(world_size)]
    expected = np.concatenate(inputs)
    rank_args = [
        (group[rank].global_tensor(data=data), group[rank].global_tensor(data=np.full_like(expected, -1)))
        for rank, data in enumerate(inputs)
    ]
    result = kernel(group=group, rank_args=rank_args, timeout=120, working_dir=tmp_path / "gem5")
    assert result.exit_code == 0
    for _, output in rank_args:
        np.testing.assert_array_equal(output.result, expected)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("operation", ["gather", "alltoall", "alltoallv"])
def test_padded_collective_leaves_logical_tail_untouched(sunsim_runtime, tmp_path, operation):
    from ml_dtypes import bfloat16

    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(padded_collective, operation=operation)
    group = sunsim.CommGroup(devices=2)
    shape = (100, 32) if operation == "gather" else (2, 100, 32)
    inputs = [(np.arange(np.prod(shape)).reshape(shape) % 97 + rank * 100).astype(bfloat16) for rank in range(2)]
    sentinel = np.full((2, 100, 32), -1, dtype=bfloat16)
    args = [
        (
            group[rank].global_tensor(data=data, layout=sunsim.layout.blockwise()),
            group[rank].global_tensor(data=sentinel.copy(), layout=sunsim.layout.blockwise()),
        )
        for rank, data in enumerate(inputs)
    ]
    result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path / "gem5")
    assert result.exit_code == 0
    for rank, (src, dst) in enumerate(args):
        expected = sentinel.copy()
        for peer, data in enumerate(inputs):
            expected[peer, :96] = data[:96] if operation == "gather" else data[rank, :96]
        np.testing.assert_array_equal(src.result, inputs[rank])
        np.testing.assert_array_equal(dst.result, expected)
        # Reassembly can hide a bad replica. Check all physical copies too.
        for tensor in (src, dst):
            assert len(tensor.results) == sunsim.commgroup.MESH_CORES
            assert all(raw == tensor.results[0] for raw in tensor.results)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_sunsim_launches_two_ranks(sunsim_runtime, tmp_path):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(fill_by_rank)
    group = sunsim.CommGroup(devices=2)
    dst0 = group[0].global_tensor((256,), np.int32)
    dst1 = group[1].global_tensor((256,), np.int32)

    rank_args = [
        (dst0, 10),  # Chip 0 receives (dst0, rank_id=0, bias=10).
        (dst1, 20),  # Chip 1 receives (dst1, rank_id=1, bias=20).
    ]
    result = kernel(group=group, rank_args=rank_args, timeout=120, working_dir=tmp_path / "gem5")

    assert result.exit_code == 0
    np.testing.assert_array_equal(dst0.result, np.full((256,), 10, dtype=np.int32))
    np.testing.assert_array_equal(dst1.result, np.full((256,), 21, dtype=np.int32))


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_pair_put_uses_chip_local_core_ids_and_barriers(sunsim_runtime, tmp_path):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(exchange_by_core)
    group = sunsim.CommGroup(devices=2)
    outputs = [group[rank].global_tensor((4096,), np.int32, placement=sunsim.S16(0)) for rank in range(2)]
    result = kernel(group=group, rank_args=[(out,) for out in outputs], timeout=120, working_dir=tmp_path / "gem5")

    assert result.exit_code == 0
    # Each adjacent pair exchanges values within its chip, including on rank 1.
    peers = np.arange(16, dtype=np.int32) ^ 1
    for rank, out in enumerate(outputs):
        np.testing.assert_array_equal(out.result, np.repeat(rank * 100 + peers, 256))


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_local_row_chain_preserves_bypass_rows(sunsim_runtime, tmp_path):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(local_row_chain)
    group = sunsim.CommGroup(devices=2)
    outputs = [
        tuple(group[rank].global_tensor(data=np.full(4096, -2, np.int32), placement=sunsim.S16(0)) for _ in range(2)) for rank in range(2)
    ]
    result = kernel(group=group, rank_args=outputs, timeout=120, working_dir=tmp_path / "gem5")
    assert result.exit_code == 0
    for rank, pair in enumerate(outputs):
        for row, output in enumerate(pair, start=1):
            expected = np.full((4, 4, 256), -1, np.int32)
            expected[row] = (rank * 100 + np.arange(4))[:, None]
            np.testing.assert_array_equal(output.result.reshape(expected.shape), expected)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("notify", [False, True])
def test_put_data_ring(sunsim_runtime, tmp_path, notify):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(put_data_ring, notify=notify)
    abi = kernel.adapter.abi
    assert abi.requires_sucomm and abi.dram_memory_signal_count == 0
    assert abi.peer_writable_dram_indices == (abi.device_param_names.index("inbox"),)
    group = sunsim.CommGroup(devices=2)
    inputs = [np.arange(8192, dtype=np.int32) + 10000 * rank for rank in range(2)]
    args = [
        tuple(group[rank].global_tensor(data=data, placement=sunsim.S16(0)) for data in (src.copy(), np.full_like(src, -1)))
        for rank, src in enumerate(inputs)
    ]
    result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path / "gem5")
    assert result.exit_code == 0
    for rank, (src, inbox) in enumerate(args):
        np.testing.assert_array_equal(inbox.result, inputs[1 - rank])
        np.testing.assert_array_equal(src.result, inputs[1 - rank] if notify else inputs[rank])


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("mode", ["shift", "first_row", "mask"])
def test_put_data_rows(tmp_path, mode):
    sunsim = pytest.importorskip("sunsim")
    kernel = put_data_rows.compile(mode=mode, world_size=2)
    group = sunsim.CommGroup(devices=2)
    inputs = [np.arange(4096, dtype=np.int32).reshape(4, 4, 256) + 10000 * rank + 1 for rank in range(2)]
    args = []
    for rank, src in enumerate(inputs):
        # Vary the predicate across both rows and columns, independently per rank.
        src.reshape(16, 256)[rank::3, 0] = -10
        args.append(
            tuple(group[rank].global_tensor(data=data, placement=sunsim.S16(0)) for data in (src.flatten(), np.full(4096, -1, np.int32)))
        )
    result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path / "gem5")
    assert result.exit_code == 0
    for rank, (_, dst) in enumerate(args):
        expected = inputs[1 - rank].copy()
        if mode == "shift":
            expected = np.roll(expected, 1, axis=0)
        elif mode == "first_row":
            expected[1:] = -1
        else:
            expected[expected[:, :, 0] <= 0] = -1
        np.testing.assert_array_equal(dst.result.reshape(expected.shape), expected)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("members", [32, 33])
def test_dram_signal_ring_reuses_pool(sunsim_runtime, tmp_path, members):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(dram_signal_ring, members=members)
    abi = kernel.adapter.abi
    assert abi.dram_memory_signal_count == (1 if members == 32 else 34)
    assert abi.public_param_names == ("src", "inbox", "observed", "rank")
    group = sunsim.CommGroup(devices=2)
    args = [
        tuple(group[rank].global_tensor(data=np.full(size, -1, np.int32), placement=sunsim.S16(0)) for size in (8192, 4096, 8192))
        for rank in range(2)
    ]
    for launch in range(2):
        for rank, (src, _, _) in enumerate(args):
            src.array = np.arange(8192, dtype=np.int32) + 10000 * (2 * launch + rank)
        result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path / f"launch-{launch}")
        assert result.exit_code == 0
        for rank, (_, _, observed) in enumerate(args):
            np.testing.assert_array_equal(observed.result, args[1 - rank][0].array)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("world_size", [2, 4])
def test_dram_signal_boundary_completion(sunsim_runtime, tmp_path, world_size):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(dram_signal_boundary_completion, world_size)
    offset, _, boundary = _dram_signal_layout()
    assert kernel.adapter.abi.dram_memory_signal_count == boundary + 1
    cores = sunsim.commgroup.MESH_CORES
    group = sunsim.CommGroup(devices=world_size)
    tensors = [
        tuple(group[rank].global_tensor(data=np.full(size, -1, np.int32), placement=sunsim.S16(0)) for size in (8192, 8192, 8192, 4096))
        for rank in range(world_size)
    ]
    for launch, active in enumerate((1, 0)):
        for rank, (src, _, _, _) in enumerate(tensors):
            src.array = np.arange(8192, dtype=np.int32) + 10000 * (launch * world_size + rank)
        args = [(*buffers, active) for buffers in tensors]
        result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path / f"launch-{launch}")
        assert result.exit_code == 0
        for rank, (_, _, observed, counts) in enumerate(tensors):
            expected = np.full((cores, 512), -1, np.int32)
            if active:
                expected[:, :256] = tensors[(rank - 1) % world_size][0].array.reshape(cores, 512)[:, :256]
            expected[:, 256:] = tensors[(rank + 1) % world_size][0].array.reshape(cores, 512)[:, 256:]
            np.testing.assert_array_equal(observed.result.reshape(cores, 512), expected)
            # Per-core visits, unexpected members and remaining pending state.
            np.testing.assert_array_equal(counts.result.reshape(cores, 256)[:, :4], np.tile([active, 1, 0, 0], (cores, 1)))
            # An inactive slot on relaunch must not retain its old generation.
            dumps = group._tilelang_sucomm_heaps[rank].results
            assert len(dumps) == cores
            for raw in dumps:
                words = np.frombuffer(raw, dtype=np.uint64, offset=offset)
                np.testing.assert_array_equal(words[boundary - 1 : boundary + 1], [active, 2])


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_remote_dram_launch_requires_symmetric_destination(sunsim_runtime, tmp_path, monkeypatch):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(put_to_dram)
    group = sunsim.CommGroup(devices=2)
    slots = [
        [group[rank].global_tensor(data=np.full(256, value, dtype=np.int32)) for value in (23 if rank == 0 else -3, -1, -2)]
        for rank in range(2)
    ]
    asymmetric = [(slots[0][0], slots[0][2]), (slots[1][1], slots[1][0])]

    def fail_stage(*args):
        pytest.fail("invalid destinations must be rejected before staging SuComm heaps")

    with monkeypatch.context() as launch_patch:
        launch_patch.setattr(kernel.adapter, "_stage_sucomm_heaps", fail_stage)
        with pytest.raises(ValueError, match=r"remote-writable DRAM argument 'dst'.*same address.*rank 0=.*rank 1="):
            kernel(group=group, rank_args=asymmetric)

        small = sunsim.CommGroup(devices=2)
        small_args = [(chip.global_tensor((256,), np.int32), chip.global_tensor((128,), np.int32)) for chip in (small[0], small[1])]
        assert small_args[0][1].addr == small_args[1][1].addr
        with pytest.raises(ValueError, match=r"'dst'.*1024 bytes per core, got 512"):
            kernel(group=small, rank_args=small_args)

    # Local-only arguments can use different addresses. Only dst is symmetric.
    symmetric = [(slots[0][0], slots[0][2]), (slots[1][1], slots[1][2])]
    result = kernel(group=group, rank_args=symmetric, timeout=120, working_dir=tmp_path / "symmetric")
    assert result.exit_code == 0
    np.testing.assert_array_equal(slots[1][2].result, 23)
    np.testing.assert_array_equal(slots[1][0].result, -3)
    np.testing.assert_array_equal(slots[1][1].result, -1)
