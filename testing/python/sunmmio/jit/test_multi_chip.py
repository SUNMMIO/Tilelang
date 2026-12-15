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
from tilelang.jit.adapter.sunmmio import SunmmioSunsimKernelAdapter, SunmmioSunsimLibraryGenerator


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


class _GlobalTensor:
    def __init__(self, device, addr):
        self.device = device
        self.addr = addr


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
def mock_compiled_kernel(monkeypatch):
    def compile_lib(self):
        self.artifact = SimpleNamespace(elf_path=Path("kernel.elf"), runtime_kernel_name=self.runtime_kernel_name)

    monkeypatch.setattr(tilelang.env, "TILELANG_DISABLE_CACHE", "1")
    monkeypatch.setattr(SunmmioSunsimLibraryGenerator, "compile_lib", compile_lib)
    monkeypatch.setattr(SunmmioSunsimLibraryGenerator, "load_lib", lambda self: None)
    sunsim = SimpleNamespace(CommGroup=_CommGroup, commgroup=SimpleNamespace(GlobalTensor=_GlobalTensor))
    monkeypatch.setattr(SunmmioSunsimKernelAdapter, "_import_sunsim", staticmethod(lambda: sunsim))
    return fill_by_rank.compile(world_size=2)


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

    def compile_kernel(factory):
        kernel = factory.compile(world_size=2)
        if not use_disk_cache:
            return kernel

        _dispatch_map["sunmmio_sunsim"]._memory_cache.clear()

        def fail_compile(self):
            pytest.fail("multi-chip launch should reuse the cached ELF")

        with monkeypatch.context() as cache_patch:
            cache_patch.setattr(SunmmioSunsimLibraryGenerator, "compile_lib", fail_compile)
            return factory.compile(world_size=2)

    return sunsim, compile_kernel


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
        pytest.fail("asymmetric destinations must be rejected before staging SuComm heaps")

    with monkeypatch.context() as launch_patch:
        launch_patch.setattr(kernel.adapter, "_stage_sucomm_heaps", fail_stage)
        with pytest.raises(ValueError, match=r"remote-writable DRAM argument 'dst'.*same address.*rank 0=.*rank 1="):
            kernel(group=group, rank_args=asymmetric)

    # Local-only arguments can use different addresses. Only dst is symmetric.
    symmetric = [(slots[0][0], slots[0][2]), (slots[1][1], slots[1][2])]
    result = kernel(group=group, rank_args=symmetric, timeout=120, working_dir=tmp_path / "symmetric")
    assert result.exit_code == 0
    np.testing.assert_array_equal(slots[1][2].result, 23)
    np.testing.assert_array_equal(slots[1][0].result, -3)
    np.testing.assert_array_equal(slots[1][1].result, -1)
