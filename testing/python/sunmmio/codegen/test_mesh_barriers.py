"""Static barriers must preserve every mcast route and both link waits."""

import re

import pytest
import tilelang.language as T
from tilelang import PassConfigKey, tvm
from tilelang.utils.target import SUNMMIO_TARGET_DESC
from testing.python.sunmmio.common.compile_pipeline import compile_test, target
from testing.python.sunmmio.common.codegen_validation import codegen_sunmmio_suvm_mlir, validate_suvm_mlir_with_npuir_opt
from testing.python.sunmmio.codegen.test_comm_sync_kernels_opt_validate import comm_dynamic_row_ring_put_kernel, shared_mcast_barrier_kernel


@target("sunmmio")
def _paired():
    @T.prim_func
    def main(A: T.Tensor((32, 32), "bfloat16"), B: T.Tensor((32, 32), "bfloat16")):
        with T.Kernel():
            stage = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            h = T.alloc_shared((32, 32 * T.mesh_ncols()), "bfloat16", scope="shared.asram")
            v = T.alloc_shared((32 * T.mesh_nrows(), 32), "bfloat16", scope="shared.wsram")
            T.copy(A, stage)
            T.comm.all_gather(stage, h, direction="horizontal", axis=1)
            T.comm.all_gather(B, v, direction="vertical", axis=0)

    return main


def _lower(kernel, mode, share=None):
    cfg = {PassConfigKey.TL_SUNMMIO_MESH_BARRIERS: mode} if mode else {}
    if share is not None:
        cfg[PassConfigKey.TL_SUNMMIO_SHARE_MCAST_BARRIERS] = share
    _, mod = compile_test(kernel, target=tvm.target.Target(SUNMMIO_TARGET_DESC), remove_header=True, pass_configs=cfg)
    return codegen_sunmmio_suvm_mlir(mod)


@pytest.mark.parametrize(
    "policy, share, inits, waits",
    [
        (None, None, 8, 16),
        ("lines", None, 8, 16),
        ("whole", None, 1, 4),
        (None, True, 8, 16),
        ("lines", True, 8, 16),
        ("whole", False, 1, 4),
        ("whole", True, 1, 2),
        ("batch", None, 1, 2),
        ("batch", False, 1, 4),
    ],
)
def test_full_line_rendezvous(tmp_path, policy, share, inits, waits):
    source = _lower(_paired(), policy, share)
    assert source.count("suvm.barrier.init ") == inits
    assert source.count("suvm.barrier.arrive_and_wait ") == waits
    if inits == 1:
        assert "suvm.barrier.init mask = 65535" in source
    if waits == 2:
        events = re.findall(r"suvm\.(mcast\.(?:config|submit)|barrier.arrive_and_wait|sync [^\n]+)", source)
        events = [e for e in events if not e.startswith("sync odma")]
        assert events[:5] == ["mcast.config", "mcast.config", "barrier.arrive_and_wait", "mcast.submit", "mcast.submit"]
        assert events[-1] == "barrier.arrive_and_wait"
        links = [unit for item in events[5:-1] for unit in item.removeprefix("sync ").split(",")]
        assert sorted(links) == ["hlink", "vlink"]
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--suvm-to-llvm-pipeline", "--verify-each"))


@pytest.mark.parametrize("put", [True, False])
def test_partial_and_source_specific_groups_keep_their_protocol(tmp_path, put):
    kernel = comm_dynamic_row_ring_put_kernel() if put else shared_mcast_barrier_kernel(True, True)
    source = _lower(kernel, "whole", True)
    assert "suvm.barrier.init mask = 65535" not in source
    assert source.count("suvm.barrier.arrive_and_wait ") == _lower(kernel, None).count("suvm.barrier.arrive_and_wait ")
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--suvm-to-llvm-pipeline", "--verify-each"))
