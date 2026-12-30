"""One SunSim kernel exercising both transport contracts and disk reload."""

import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import tilelang
import tilelang.language as T
from testing.python.sunmmio.common.codegen_validation import codegen_sunmmio_suvm_mlir, validate_suvm_mlir_with_npuir_opt
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_calls, single_prim_func
from tilelang.jit.adapter.sunmmio import SunmmioKernelABI, SunmmioSunsimKernelAdapter, SunmmioSunsimLibraryGenerator


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def reuse_slots(world_size: int = 2):
    @T.prim_func
    def main(rank: T.dist.RankId, out: T.MeshTensor((16 * 17 * 256,), T.placement.mesh_as_line(0), T.int32)):
        with T.Kernel() as core:
            a = T.alloc_shared((256,), T.int32)
            b = T.alloc_shared((256,), T.int32)
            received = T.alloc_shared((17 * 256,), T.int32)
            ready = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            peer = (rank + 1) % world_size
            T.fill(a, rank * 100 + core)
            T.fill(b, rank * 100 + core + 20)
            T.dist.put(a, received[:256], peer, signal=ready, submit=True)
            T.dist.put(b, received[256:512], peer, signal=ready, submit=True)
            # Only the first batch must complete before this write.
            T.fill(a, rank * 100 + core + 40)
            for i in T.serial(15):
                T.dist.put(a, received[(i + 2) * 256 : (i + 3) * 256], peer, signal=ready, submit=True)
            T.dist.wait_signal(ready, expected_delta=17)
            T.copy(received, out[: 17 * 256])

    return main


@pytest.mark.parametrize("mode", ["direct", "proxy"])
def test_sequence_survives_codegen(mode, tmp_path):
    result = lower_to_device_tir(reuse_slots.get_tir(world_size=2), pass_configs={"tl.sunmmio_dist_mode": mode})
    assert single_prim_func(result.device_mod).attrs["tl.sunmmio_dist_mode"] == mode
    waits = collect_calls(result.device_mod, "tl.dist_wait_send")
    assert len(waits) == (2 if mode == "proxy" else 1)
    source = codegen_sunmmio_suvm_mlir(result.device_mod, print_ir=False, log_ir=False)
    lowered = validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--suvm-to-llvm-pipeline",)).stdout
    assert source.count("suvm.dist.flush") == 1
    if mode == "proxy":
        seq = re.search(r"(%\w+) = suvm.dist.batch_submit_seq ", source)[1]
        assert source.index("suvm.dist.batch_submit_seq") < source.index("suvm.dist.batch_submit ") < source.index(f"suvm.dist.wait {seq} ")
        assert source.index("suvm.dist.wait ") < source.rindex("suvm.dist.batch_submit ") < source.index("suvm.dist.flush")
        assert "llvm.call @__suvm_dist_batch_submit_seq(" in lowered
        assert "llvm.call @__suvm_dist_wait(" in lowered
    else:
        assert "suvm.dist.batch_submit_seq" not in source
        assert "suvm.dist.wait " not in source


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("world_size", [2, 4])
def test_proxy_then_direct_on_same_group(world_size, tmp_path, monkeypatch):
    from tilelang.cache import _dispatch_map
    from tilelang.env import CacheState

    sunsim = pytest.importorskip("sunsim")
    monkeypatch.setattr(tilelang.env, "TILELANG_DISABLE_CACHE", "0")
    monkeypatch.setattr(tilelang.env, "TILELANG_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(CacheState, "_enabled", True)
    cache = _dispatch_map["sunmmio_sunsim"]
    monkeypatch.setattr(cache, "_memory_cache", {})
    func = reuse_slots.get_tir(world_size=world_size)

    def compile_mode(mode):
        return tilelang.compile(func, target="sunmmio", execution_backend="sunmmio_sunsim", pass_configs={"tl.sunmmio_dist_mode": mode})

    for mode in ("direct", "proxy"):
        kernel = compile_mode(mode)
        assert kernel.adapter.abi.dist_mode == mode
        metadata = kernel.adapter.abi.to_json_dict()
        assert SunmmioKernelABI.from_json_dict(metadata).requires_proxy == (mode == "proxy")

    def fail_compile(self):
        pytest.fail("the compute and CCU kernels must be available from the cache")

    cache._memory_cache.clear()
    monkeypatch.setattr(SunmmioSunsimLibraryGenerator, "compile_lib", fail_compile)
    group = sunsim.CommGroup(world_size)
    outputs = [group[r].global_tensor(data=np.full(16 * 17 * 256, -1, dtype=np.int32), placement=sunsim.S16(0)) for r in range(world_size)]

    def check_output(result, path):
        assert result.exit_code == 0
        assert "User checkpoint 60417" not in (path / "gem5/gem5_stdout.txt").read_text()
        for rank, out in enumerate(outputs):
            peer = (rank - 1) % world_size
            expected = peer * 100 + np.arange(16)[:, None] + np.repeat([0, 20] + [40] * 15, 256)
            np.testing.assert_array_equal(out.result.reshape(16, -1), expected)

    # Include repeated Proxy execution and a previously registered Direct
    # launch on two ranks. The four-rank case checks the normal switch.
    modes = ("proxy", "proxy", "direct", "proxy") if world_size == 2 else ("proxy", "direct")
    for step, mode in enumerate(modes):
        kernel = compile_mode(mode)
        artifact = kernel.adapter.lib_generator.artifact
        assert artifact.proxy_elf_path.is_file() == (mode == "proxy")
        before = group._compute_launches.copy(), group._comm_launches.copy()
        path = tmp_path / f"{step}-{mode}"
        result = kernel(group=group, rank_args=[(out,) for out in outputs], timeout=120, working_dir=path)
        check_output(result, path)
        if mode == "proxy":
            assert (group._compute_launches, group._comm_launches) == before
            if not any(before):
                with pytest.raises(ValueError, match="no launches registered"):
                    group.run(working_dir=tmp_path / "empty", timeout=5)

    if world_size == 2:
        assert len(group._compute_launches) == world_size and not group._comm_launches
        replay = tmp_path / "replay"
        check_output(group.run(working_dir=replay, timeout=120), replay)


@pytest.mark.parametrize("failure", ["comm", "compute", "run", None])
def test_proxy_restores_both_launch_tables(failure, tmp_path):
    error = RuntimeError("injected failure")

    class Group:
        def __init__(self):
            self._compute_launches = {0: object(), 1: object()}
            self._comm_launches = {0: object(), 1: object()}

        def __len__(self):
            return 2

        def __getitem__(self, rank):
            def scope(role, table):
                def launch(elf, name, *, args):
                    if rank == 1 and failure == role:
                        raise error
                    table[rank] = (elf, name, args)

                return SimpleNamespace(launch=launch)

            return SimpleNamespace(compute=scope("compute", self._compute_launches), comm=scope("comm", self._comm_launches))

        def run(self, **kwargs):
            if failure == "run":
                raise error
            return "done"

    group = Group()
    compute, comm = group._compute_launches, group._comm_launches
    before = compute.copy(), comm.copy()
    artifact = SimpleNamespace(elf_path=tmp_path / "kernel.elf", runtime_kernel_name="kernel")

    def launch():
        with SunmmioSunsimKernelAdapter._proxy_launches(group, tmp_path / "proxy.elf"):
            return SunmmioSunsimKernelAdapter._launch_group(group, artifact, [[], []], 1, tmp_path)

    if failure is None:
        assert launch() == "done"
    else:
        with pytest.raises(RuntimeError) as exc:
            launch()
        assert exc.value is error
    assert group._compute_launches is compute and group._comm_launches is comm
    assert (compute, comm) == before


def test_cache_rejects_missing_proxy_or_mismatched_mode(tmp_path, monkeypatch):
    from tilelang.jit.adapter.sunmmio.kernel_cache import SunmmioKernelCache

    abi = SunmmioKernelABI(
        kernel_name="test",
        public_arg_count=0,
        public_param_names=(),
        device_param_names=(),
        device_param_dtypes=(),
        runtime_scalars=(),
        requires_sucomm=True,
        dist_mode="proxy",
    )
    cache = SunmmioKernelCache()
    monkeypatch.setattr(cache, "_load_abi_metadata", lambda path: abi)
    for mode in ("proxy", "direct"):
        if mode == "direct":
            (tmp_path / "sucomm_proxy.elf").write_bytes(b"CCU")
        assert (
            cache._build_kernel(
                func=None,
                host_kernel_source=None,
                device_kernel_source="module {}",
                kernel_lib_path=str(tmp_path / "kernel.elf"),
                kernel_params=[object()],
                target="sunmmio",
                target_host=None,
                out_idx=None,
                execution_backend="sunmmio_sunsim",
                pass_configs={"tl.sunmmio_dist_mode": mode},
            )
            is None
        )


@pytest.mark.sunmmio_toolchain
@pytest.mark.sunmmio_closed_runtime
def test_proxy_ring_configuration_reaches_both_roles(tmp_path):
    """Build just the device library with a nondefault ring, without an LLVM SDK build."""
    from tilelang.jit.adapter.sunmmio.libgen import SunmmioToolchain

    try:
        toolchain = SunmmioToolchain.resolve()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))

    device_lib = Path(__file__).resolve().parents[4] / "3rdparty/NPU-IR/device_lib"
    (tmp_path / "CMakeLists.txt").write_text(
        "cmake_minimum_required(VERSION 3.20)\n"
        "project(ProxyRing NONE)\n"
        "set(CMAKE_CXX_STANDARD 20)\n"
        f'add_subdirectory("{device_lib}" device_lib)\n'
    )
    build = tmp_path / "build"
    flag = "-DSUCOMM_CONFIG_RING_ENTRIES=16"
    subprocess.run(
        [
            "cmake",
            "-S",
            str(tmp_path),
            "-B",
            str(build),
            "-G",
            "Ninja",
            f"-DSUNMMIO_TOOLCHAIN={toolchain.root}",
            f"-DNPUIR_DEVICE_FLAGS=-mno-relax;-O2;-flto;{flag}",
        ],
        check=True,
    )
    result = subprocess.run(
        ["cmake", "--build", str(build), "--target", "npuir-device-lib", "--verbose"],
        check=True,
        capture_output=True,
        text=True,
    )
    commands = [cmd for line in result.stdout.splitlines() for cmd in line.split(" && ") if "-DSUCOMM_TE_MODE=SUCOMM_TE_PROXY" in cmd]
    for source in ("sucomm.cpp", "kernels/proxy.cpp"):
        (command,) = [cmd for cmd in commands if source in cmd]
        assert flag in command.split()
    assert (build / "device_lib/sucomm_proxy.elf").is_file()
