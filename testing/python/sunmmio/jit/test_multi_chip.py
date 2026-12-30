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
from tilelang.jit.adapter.sunmmio.sunsim_symmetric_memory import SunsimSymmetricMemory
from tilelang.jit.adapter.sunmmio import (
    SunmmioKernelABI,
    SunmmioSunsimKernelAdapter,
    SunmmioSunsimLibraryGenerator,
    SymmetricMemory,
    SymmetricTensorSpec,
)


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


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def put_dynamic_prefix(world_size: int = 2):
    n = T.dynamic("n")

    @T.prim_func
    def main(
        A: T.MeshTensor((n,), T.placement.replicated(), T.float32),
        B: T.MeshTensor((n,), T.placement.replicated(), T.float32),
        rank: T.dist.RankId,
    ):
        with T.Kernel():
            ready = T.dist.signal()
            T.dist.put(A[:32], B[:32], (rank + 1) % world_size, signal=ready, submit=True)
            T.dist.wait_signal(ready)

    return main


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def put_dynamic_matrix_row(world_size: int = 2):
    m, n = T.dynamic("m"), T.dynamic("n")

    @T.prim_func
    def main(
        A: T.MeshTensor((m, n), T.placement.replicated(), T.float32),
        B: T.MeshTensor((m, n), T.placement.replicated(), T.float32),
        rank: T.dist.RankId,
    ):
        with T.Kernel():
            ready = T.dist.signal()
            T.dist.put(A[0, :32], B[32, :32], (rank + 1) % world_size, signal=ready, submit=True)
            T.dist.wait_signal(ready)

    return main


class _GlobalTensor:
    def __init__(self, device, addr):
        self.device = device
        self.addr = addr
        self.array = None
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
def test_remote_dram_rejects_invalid_receiver_before_staging(mock_sunsim, dtype, capacity, error, message):
    kernel = put_to_dram.compile()
    group = _CommGroup()
    rank_args = [(group.allocate_tensor(rank), group.allocate_tensor(rank)) for rank in range(2)]
    for _, dst in rank_args:
        dst.dtype = np.dtype("int32")
        dst.local_bytes = 2048
    rank_args[1][1].dtype = np.dtype(dtype)
    rank_args[1][1].local_bytes = capacity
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
    monkeypatch.setattr(SunsimSymmetricMemory, "build", lambda *_: pytest.fail("staged before validation"))
    with pytest.raises(error, match=f"rank 1 .*{message}"):
        kernel(group=group, rank_args=args)
    assert not group.launches


def test_unregistered_remote_dram_requires_explicit_declaration(mock_sunsim):
    kernel = put_to_dram.compile()
    group = _CommGroup()
    args = [(group.allocate_tensor(rank), group.allocate_tensor(rank)) for rank in range(2)]
    for _, dst in args:
        dst.dtype = np.dtype("int32")
        dst.local_bytes = 1024
    assert args[0][1].addr == args[1][1].addr
    with pytest.raises(ValueError, match="argument 'dst'.*SymmetricMemory.create"):
        kernel(group=group, rank_args=args)
    assert not group.launches


def test_local_dynamic_capacity_uses_own_padded_layout(mock_sunsim):
    kernel = put_dynamic_prefix.compile(world_size=2)
    kernel.adapter.abi = SunmmioKernelABI.from_json_dict(kernel.adapter.abi.to_json_dict())
    group = _CommGroup()
    args = [(group.allocate_tensor(rank), group.allocate_tensor(rank)) for rank in range(2)]
    for rank, (src, dst) in enumerate(args):
        src.shape = dst.shape = ((257, 129)[rank],)
        src.dtype = dst.dtype = np.dtype("float32")
        src.local_bytes = (2048, 1024)[rank]
        dst.local_bytes = 2048
        src.addr += rank * 2048
    group._tilelang_symmetric_memory = SimpleNamespace(validate_tensor=lambda *_: None, prepare_launch=lambda _: [(0,), (0,)])
    kernel(group=group, rank_args=args)
    assert len(group.launches) == 2
    group.launches.clear()
    args[0][0].local_bytes = 257 * 4
    with pytest.raises(ValueError, match="rank 0 .*'A'.*2048 bytes per core"):
        kernel(group=group, rank_args=args)
    assert not group.launches


def test_dynamic_remote_dram_uses_largest_sender_layout(mock_sunsim):
    kernel = put_dynamic_prefix.compile(world_size=2)
    group = _CommGroup()
    rank_args = [(group.allocate_tensor(rank), group.allocate_tensor(rank)) for rank in range(2)]
    for (src, dst), size in zip(rank_args, (257, 129), strict=True):
        src.shape = dst.shape = (size,)
        src.dtype = dst.dtype = np.dtype("float32")
        src.local_bytes = dst.local_bytes = 2048
    group._tilelang_symmetric_memory = SimpleNamespace(validate_tensor=lambda *_: None, prepare_launch=lambda _: [(0,), (0,)])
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


@pytest.mark.parametrize(
    "array,error,message",
    [
        (np.zeros(256, np.int64), TypeError, "dtype int32, got int64"),
        (np.zeros((2, 128), np.int32), ValueError, r"shape \(256,\), got \(2, 128\)"),
    ],
)
def test_staged_array_rejected_before_first_launch(mock_compiled_kernel, array, error, message):
    group = _CommGroup()
    args = [(group.allocate_tensor(rank), 10) for rank in range(2)]
    args[1][0].array = array
    with pytest.raises(error, match=f"rank 1 .*'dst'.*{message}"):
        mock_compiled_kernel(group=group, rank_args=args)
    assert not group.launches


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
def test_dynamic_remote_dram_rank_shapes(sunsim_runtime, tmp_path):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(put_dynamic_prefix)
    group = sunsim.CommGroup(devices=2)
    shapes = [(257,), (129,)]
    layout = sunsim.layout.HLayout(((512,),), ((1,),))
    spec = SymmetricTensorSpec.per_rank(shapes=shapes, dtype=np.float32, layout=layout)
    dst = SymmetricMemory.create(group=group, kernels=[kernel], tensors={"B": spec})["B"]
    assert [t.shape for t in dst] == shapes
    assert [t.local_bytes for t in dst] == [2048, 2048]
    args = []
    for rank, (size,) in enumerate(shapes):
        dst[rank].array = np.full(size, -1, np.float32)
        src = group[rank].global_tensor(data=np.arange(size, dtype=np.float32) + 1000 * rank, layout=layout)
        args.append((src, dst[rank]))

    # Within one rank, A and B must still agree on n.
    wrong = group[1].global_tensor((257,), np.float32, layout=layout)
    with pytest.raises(ValueError, match=r"rank 1 .*'B' shape\[0\] must be 257, got 129"):
        kernel(group=group, rank_args=[args[0], (wrong, dst[1])])
    assert not group._compute_launches

    result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path / "dynamic")
    assert result.exit_code == 0
    for rank, (size,) in enumerate(shapes):
        expected = np.full(size, -1, np.float32)
        expected[:32] = args[1 - rank][0].array[:32]
        np.testing.assert_array_equal(dst[rank].result, expected)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize(
    "peer_shape,compatible",
    [((128, 64), False), ((64, 128), True), ((64, 127), True)],
    ids=["different-stride", "same-shape", "same-padded-stride"],
)
def test_remote_matrix_coordinates(sunsim_runtime, tmp_path, peer_shape, compatible):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(put_dynamic_matrix_row)
    group = sunsim.CommGroup(devices=2)
    shapes = [(64, 128), peer_shape]
    layout = sunsim.layout.blockwise()
    spec = SymmetricTensorSpec.per_rank(shapes, np.float32, layout=layout)
    dst = SymmetricMemory.create(group=group, kernels=[kernel], tensors={"B": spec})["B"]
    args = []
    for rank, shape in enumerate(shapes):
        data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) + 10000 * rank
        src = group[rank].global_tensor(data=data, layout=layout)
        dst[rank].array = np.full(shape, -1, np.float32)
        assert src.local_bytes == dst[rank].local_bytes == 32768
        args.append((src, dst[rank]))

    if not compatible:
        with pytest.raises(ValueError, match="rank 1 .*'B'.*incompatible device layout.*strides"):
            kernel(group=group, rank_args=args)
        assert not group._compute_launches
        return

    result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path)
    assert result.exit_code == 0
    for rank, shape in enumerate(shapes):
        expected = np.full(shape, -1, np.float32)
        expected[32, :32] = args[1 - rank][0].array[0, :32]
        np.testing.assert_array_equal(dst[rank].result, expected)
        replicas = dst[rank].results
        assert len(replicas) == 16 and all(data == replicas[0] for data in replicas)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_local_output_validation_on_real_group(sunsim_runtime, monkeypatch):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(gather_vectors)
    monkeypatch.setattr(SunsimSymmetricMemory, "build", lambda *_: pytest.fail("staged before validation"))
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
    symm = SymmetricMemory.create(
        group=group, kernels=[kernel], tensors={"dst": SymmetricTensorSpec(sentinel.shape, bfloat16, layout=sunsim.layout.blockwise())}
    )
    args = []
    for rank, data in enumerate(inputs):
        dst = symm["dst"][rank]
        dst.array = sentinel.copy()
        args.append((group[rank].global_tensor(data=data, layout=sunsim.layout.blockwise()), dst))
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


def _ring_buffers(sunsim, group, kernel, inbox_size):
    placement = sunsim.S16(0)
    symm = SymmetricMemory.create(group=group, kernels=[kernel], tensors={"inbox": SymmetricTensorSpec((inbox_size,), np.int32, placement)})
    buffers = []
    for rank, inbox in enumerate(symm["inbox"]):
        inbox.array = np.full(inbox_size, -1, np.int32)
        src = group[rank].global_tensor((8192,), np.int32, placement=placement)
        observed = group[rank].global_tensor(data=np.full(8192, -1, np.int32), placement=placement)
        buffers.append((src, inbox, observed))
    return symm, buffers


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
    placement = sunsim.S16(0)
    symm = SymmetricMemory.create(group=group, kernels=[kernel], tensors={"inbox": SymmetricTensorSpec((8192,), np.int32, placement)})
    inputs = [np.arange(8192, dtype=np.int32) + 10000 * rank for rank in range(2)]
    args = []
    for rank, inbox in enumerate(symm["inbox"]):
        inbox.array = np.full_like(inputs[rank], -1)
        args.append((group[rank].global_tensor(data=inputs[rank].copy(), placement=placement), inbox))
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
    placement = sunsim.S16(0)
    symm = SymmetricMemory.create(group=group, kernels=[kernel], tensors={"dst": SymmetricTensorSpec((4096,), np.int32, placement)})
    inputs = [np.arange(4096, dtype=np.int32).reshape(4, 4, 256) + 10000 * rank + 1 for rank in range(2)]
    args = []
    for rank, src in enumerate(inputs):
        # Vary the predicate across both rows and columns, independently per rank.
        src.reshape(16, 256)[rank::3, 0] = -10
        dst = symm["dst"][rank]
        dst.array = np.full(4096, -1, np.int32)
        args.append((group[rank].global_tensor(data=src.flatten(), placement=placement), dst))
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
    _, args = _ring_buffers(sunsim, group, kernel, 4096)
    allocations = len(group._tensors)
    for launch in range(2):
        for rank, (src, _, _) in enumerate(args):
            src.array = np.arange(8192, dtype=np.int32) + 10000 * (2 * launch + rank)
        result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path / f"launch-{launch}")
        assert result.exit_code == 0
        assert len(group._tensors) == allocations
        for rank, (_, inbox, observed) in enumerate(args):
            np.testing.assert_array_equal(inbox.result.reshape(-1, 256), args[1 - rank][0].array.reshape(-1, 512)[:, 256:])
            np.testing.assert_array_equal(observed.result, args[1 - rank][0].array)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("world_size", [2, 4])
def test_dram_signal_boundary_completion(sunsim_runtime, tmp_path, world_size):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(dram_signal_boundary_completion, world_size)
    _, _, boundary = _dram_signal_layout()
    assert kernel.adapter.abi.dram_memory_signal_count == boundary + 1
    cores = sunsim.commgroup.MESH_CORES
    group = sunsim.CommGroup(devices=world_size)
    symm, buffers = _ring_buffers(sunsim, group, kernel, 8192)
    tensors = [
        (*values, group[rank].global_tensor(data=np.full(4096, -1, np.int32), placement=sunsim.S16(0)))
        for rank, values in enumerate(buffers)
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
            dumps = symm.signals[rank].results
            assert len(dumps) == cores
            for raw in dumps:
                words = np.frombuffer(raw, dtype=np.uint64)
                np.testing.assert_array_equal(words[boundary - 1 : boundary + 1], [active, 2])


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_invalid_input_before_implicit_build(sunsim_runtime, tmp_path):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(gather_vectors)
    group = sunsim.CommGroup(devices=2)
    inputs = [np.arange(256, dtype=np.int32) + 1000 * r for r in range(2)]
    args = [(group[r].global_tensor(data=data), group[r].global_tensor((512,), np.int32)) for r, data in enumerate(inputs)]

    def state():
        return dict(group._declared), tuple(group._tensor_slots), tuple(map(id, group._tensors)), group._dram.high_water

    before = state()
    args[1][0].array = inputs[1].astype(np.int64)
    with pytest.raises(TypeError, match="rank 1 .*'src'.*dtype int32, got int64"):
        kernel(group=group, rank_args=args)
    assert not group._compute_launches
    assert not hasattr(group, "_tilelang_symmetric_memory")
    assert state() == before

    # A corrected launch can still reserve a tensor for a later kernel.
    args[1][0].array = inputs[1]
    spec = SymmetricTensorSpec((256,), np.int32)
    SymmetricMemory.create(group=group, kernels=[kernel], tensors={"future": spec})
    result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path)
    assert result.exit_code == 0
    for _, out in args:
        np.testing.assert_array_equal(out.result, np.concatenate(inputs))


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_staged_arrays_protect_adjacent_symmetric_slot(sunsim_runtime, tmp_path):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(put_to_dram)
    group = sunsim.CommGroup(devices=2)
    memory = SymmetricMemory.create(
        group=group,
        kernels=[kernel],
        tensors={
            "dst": SymmetricTensorSpec((256,), np.int32),
            "guard": SymmetricTensorSpec((4096,), np.int32, sunsim.S16(0)),
            "matrix": SymmetricTensorSpec((2, 32), np.int32, layout=sunsim.layout.HLayout(((2,), (128,)), ((2,), (1,)))),
        },
    )
    args = [(group[r].global_tensor(data=np.full(256, 47, np.int32)), memory["dst"][r]) for r in range(2)]
    dst = memory["dst"][1]
    dst.array = np.arange(256, dtype=np.int64)
    with pytest.raises(TypeError, match="rank 1 .*'dst'.*dtype int32, got int64"):
        kernel(group=group, rank_args=args)
    assert not group._compute_launches
    dst.array = np.full(dst.shape, -1, dst.dtype)

    # The sharded guard is staged even though it is absent from rank_args.
    guard = memory["guard"][1]
    guard.array = np.zeros(4095, np.int32)
    with pytest.raises(ValueError, match=r"rank 1 .*'guard'.*shape \(4096,\), got \(4095,\)"):
        kernel(group=group, rank_args=args)
    assert not group._compute_launches
    for tensor in memory["guard"]:
        tensor.array = np.full(tensor.shape, -7, tensor.dtype)
    original = guard.layout
    guard.layout = sunsim.layout.HLayout(((8192,),), ((1,),))
    with pytest.raises(ValueError, match="rank 1 .*'guard'.*1024 bytes per core.*staged 2048"):
        kernel(group=group, rank_args=args)
    assert not group._compute_launches
    guard.layout = original

    # Equal byte counts can still disagree with the shape used at collection.
    matrix = memory["matrix"][1]
    matrix.array = np.ones(matrix.shape, matrix.dtype)
    original = matrix.layout
    matrix.layout = sunsim.layout.HLayout(((4,), (64,)), ((2,), (1,)))
    with pytest.raises(ValueError, match=r"rank 1 .*'matrix'.*per-core shape \(2, 128\), got \(4, 64\)"):
        kernel(group=group, rank_args=args)
    assert not group._compute_launches
    matrix.layout = original

    result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path)
    assert result.exit_code == 0
    np.testing.assert_array_equal(dst.result, 47)
    for tensor in memory["guard"]:
        np.testing.assert_array_equal(tensor.result, -7)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_remote_dram_launch_requires_symmetric_destination(sunsim_runtime, tmp_path, monkeypatch):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(put_to_dram)
    group = sunsim.CommGroup(devices=2)
    spec = SymmetricTensorSpec((256,), np.int32)
    symm = SymmetricMemory.create(group=group, kernels=[kernel], tensors={"dst": spec, "other": spec})
    slots = [
        [group[rank].global_tensor(data=np.full(256, value, dtype=np.int32)) for value in (23 if rank == 0 else -3, -1)]
        for rank in range(2)
    ]
    with monkeypatch.context() as patch:
        patch.setattr(symm, "prepare_launch", lambda *_: pytest.fail("invalid bindings must fail before staging"))
        # Ordinary tensors with equal addresses and mismatched symmetric declarations both fail.
        for targets in [(slots[0][1], slots[1][1]), (symm["dst"][0], symm["other"][1])]:
            with pytest.raises(ValueError, match="DRAM argument 'dst'.*same SymmetricMemory allocation"):
                kernel(group=group, rank_args=[(slots[r][0], targets[r]) for r in range(2)])

    # Local-only arguments can use different addresses.
    args = [(slots[0][0], symm["dst"][0]), (slots[1][1], symm["dst"][1])]
    result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path / "symmetric")
    assert result.exit_code == 0
    np.testing.assert_array_equal(symm["dst"][1].result, 23)
    np.testing.assert_array_equal(slots[1][0].result, -3)
    np.testing.assert_array_equal(slots[1][1].result, -1)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_dram_ring_at_distinct_heap_bases(tmp_path, monkeypatch):
    """Reserve two complete blocks per rank and use a different block on each."""
    from tilelang.jit.adapter.sunmmio import sunsim_symmetric_memory

    sunsim = pytest.importorskip("sunsim")
    if not hasattr(sunsim, "CommGroup"):
        pytest.skip("requires sunsim.CommGroup")
    kernel = dram_signal_ring.compile(world_size=2)
    group = sunsim.CommGroup(devices=2)
    allocate = sunsim_symmetric_memory._allocate_slots
    guards = []

    def distinct_blocks(device, specs):
        if device is not group[device.index]:
            return allocate(device, specs)
        blocks = [allocate(device, specs) for _ in range(2)]
        guard = blocks[1 - device.index][-1]
        guard.array = np.full(guard.shape, -7, guard.dtype)
        guards.append(guard)
        return blocks[device.index]

    monkeypatch.setattr(sunsim_symmetric_memory, "_allocate_slots", distinct_blocks)
    put = put_to_dram.compile(world_size=2)
    placement = sunsim.S16(0)
    memory = SymmetricMemory.create(
        group=group,
        kernels=[put, kernel],
        tensors={
            "dst": SymmetricTensorSpec((256,), np.int32),
            "src": SymmetricTensorSpec((8192,), np.int32, placement),
            "inbox": SymmetricTensorSpec((4096,), np.int32, placement),
        },
    )
    assert memory.bases[0] != memory.bases[1]
    for t0, t1 in (memory.signals, memory["inbox"]):
        assert t0.addr != t1.addr
        assert t0.addr - memory.bases[0] == t1.addr - memory.bases[1]
    # Use the same allocation set for a flag-only kernel and a DRAM signal kernel.
    inputs = [group[r].global_tensor(data=np.full(256, 42, np.int32)) for r in range(2)]
    args = [(memory["src"][r], memory["inbox"][r], group[r].global_tensor((8192,), np.int32, placement=placement)) for r in range(2)]
    allocations = len(group._tensors)
    result = put(group=group, rank_args=list(zip(inputs, memory["dst"])), timeout=120, working_dir=tmp_path / "put")
    assert result.exit_code == 0
    np.testing.assert_array_equal(memory["dst"][1].result, 42)

    for rank, (src, _, _) in enumerate(args):
        src.array = np.arange(8192, dtype=np.int32) + 10000 * rank
    result = kernel(group=group, rank_args=args, timeout=120, working_dir=tmp_path / "ring")
    assert result.exit_code == 0
    assert len(group._tensors) == allocations
    assert "User checkpoint 60417" not in (tmp_path / "ring/gem5/gem5_stdout.txt").read_text()
    for rank, (_, inbox, observed) in enumerate(args):
        expected = args[1 - rank][0].array
        np.testing.assert_array_equal(observed.result, expected)
        np.testing.assert_array_equal(inbox.result.reshape(16, 256), expected.reshape(16, 512)[:, 256:])
        np.testing.assert_array_equal(guards[rank].result, -7)


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def send_strided_rows(stride, world_size: int = 2):
    n = 4096
    src_layout = tilelang.layout.CuteLayout([5, n], [5, n], [stride, 1], [1, 1])._inner
    dst_layout = tilelang.layout.CuteLayout([4, n], [4, n], [n, 1], [1, 1])._inner

    @T.prim_func
    def main(rank: T.dist.RankId, out: T.MeshTensor((16 * 4 * n,), T.placement.mesh_as_line(0), T.int32)):
        with T.Kernel() as core:
            src = T.alloc_shared((5, n), T.int32)
            dst = T.alloc_shared((4, n), T.int32)
            T.annotate_layout({src: src_layout, dst: dst_layout})
            ready = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            for row in T.serial(4):
                for j in T.serial(n // 128):
                    for lane in T.Tiles((128,)):
                        src[row, j * 128 + lane] = T.int32(0)
            for i in T.serial(4):
                # For stride 3968 this overwrites column 3968 of the previous row.
                src[i, 0] = rank * 1000 + core * 10 + i + 1
                T.dist.put(src[i, :], dst[i, :], (rank + 1) % world_size, signal=ready, submit=True)
            T.dist.wait_signal(ready, expected_delta=4)
            for i in T.serial(4):
                T.copy(dst[i, :], out[i * n : (i + 1) * n])

    return main


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("stride", [3968, 4096])
def test_strided_rows_preserve_inflight_source(sunsim_runtime, tmp_path, stride):
    sunsim, compile_kernel = sunsim_runtime
    kernel = compile_kernel(send_strided_rows, stride=stride)
    group = sunsim.CommGroup(devices=2)
    outputs = [group[r].global_tensor(data=np.full(16 * 4 * 4096, -1, np.int32), placement=sunsim.S16(0)) for r in range(2)]
    result = kernel(group=group, rank_args=[(out,) for out in outputs], timeout=120, working_dir=tmp_path)
    assert result.exit_code == 0
    for rank, out in enumerate(outputs):
        expected = np.zeros((16, 4, 4096), np.int32)
        expected[:, :, 0] = (1 - rank) * 1000 + np.arange(16)[:, None] * 10 + np.arange(4)[None, :] + 1
        np.testing.assert_array_equal(out.result.reshape(expected.shape), expected)
