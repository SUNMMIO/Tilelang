"""Keep device-library completions explicit while delegating ordinary tile hazards."""

import re

import pytest
import tilelang.language as T
from tilelang import PassConfigKey, tvm
from tilelang.layout import make_zz_layout
from tilelang.utils.target import SUNMMIO_TARGET_DESC
from testing.python.sunmmio.codegen.test_device_lib import topk_kernel
from testing.python.sunmmio.common.codegen_validation import codegen_sunmmio_suvm_mlir, validate_suvm_mlir_with_npuir_opt
from testing.python.sunmmio.common.compile_pipeline import compile_test, target


@target("sunmmio")
def _mixed(case):
    shape = (32, 256)
    placement = T.placement.replicated()
    layout = make_zz_layout(shape)
    steps = 2 if case == "loop" else 1
    disjoint = case == "disjoint"
    inplace = case == "inplace"
    ranks = case == "ranks"

    @T.prim_func
    def main(A: T.MeshTensor(shape, placement, T.float32, layout=layout), O: T.MeshTensor(shape, placement, T.float32, layout=layout)):
        with T.Kernel() as core:
            x = T.alloc_shared(shape, T.float32, scope="shared.rsram")
            a = T.alloc_shared(shape, T.float32, scope="shared.rsram")
            b = a if inplace else T.alloc_shared(shape, T.float32, scope="shared.rsram")
            T.copy(A, x)
            for _ in T.serial(steps):
                for i, j in T.Tiles(shape):
                    a[i, j] = x[i, j] * T.float32(0.5)
                if ranks:
                    if core % 2 == 0:
                        T.exp_refined(a, b)
                    else:
                        for i, j in T.Tiles(shape):
                            b[i, j] = a[i, j] + T.float32(1)
                elif disjoint:
                    T.exp_refined(x, b)
                else:
                    T.exp_refined(a, b)
                for i, j in T.Tiles(shape):
                    if disjoint:
                        x[i, j] = b[i, j] + a[i, j]
                    else:
                        x[i, j] = b[i, j] + T.float32(0.25)
            T.copy(x, O)

    return main


def _lower(kernel, enabled):
    config = {PassConfigKey.TL_SUNMMIO_DELEGATE_TILE_WAITS: True} if enabled else {}
    _, mod = compile_test(kernel, target=tvm.target.Target(SUNMMIO_TARGET_DESC), remove_header=True, pass_configs=config)
    return mod.script(), codegen_sunmmio_suvm_mlir(mod)


@pytest.mark.parametrize("case", ["chain", "disjoint", "inplace", "ranks", "loop"])
def test_only_ordinary_tile_waits_are_delegated(tmp_path, case):
    kernel = _mixed(case)
    baseline, stock = _lower(kernel, False)
    annotated, source = _lower(kernel, True)
    assert "tl.sunmmio_tile_wait" not in baseline
    assert "tl.sunmmio_tile_wait" in annotated
    assert baseline.count("T.sunmmio_sync(") == annotated.count("T.sunmmio_sync(")
    wait = "suvm.sync vector,rsram"
    assert stock.count(wait) >= 3
    assert source.count(wait) == 1
    assert source.index("suvm.device_lib.exp_fast") < source.index(wait) < source.rindex("suvm.copy_async")
    if case == "ranks":
        assert source.index("} else {") < source.index(wait)
    # Verify the downstream contract, including library entry without a RAW edge.
    result = validate_suvm_mlir_with_npuir_opt(
        source,
        tmp_path,
        opt_args=("--suvm-to-llvm-pipeline", "--verify-each", "--mlir-disable-threading", "--mlir-print-ir-after=suvm-insert-syncs"),
    )
    assert re.search(r"suvm.sync vector,rsram\s+suvm.device_lib.exp_fast", result.stderr)
    assert re.search(r"suvm.sync vector,rsram\s+suvm.(?:copy|transform_layout)_async", result.stderr)


@pytest.mark.parametrize("in_tiles", [False, True])
def test_topk_completion_is_not_delegated(tmp_path, in_tiles):
    kernel = topk_kernel(k_from_rsram=in_tiles)
    _, source = _lower(kernel, True)
    tail = source.split("suvm.device_lib.topk", 1)[1]
    assert tail.index("suvm.sync vector,rsram") < tail.index("suvm.copy_async")
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--suvm-to-llvm-pipeline", "--verify-each"))


@target("sunmmio")
def _reuse_receive_buffer(put, inplace):
    p = T.placement.replicated()
    shape = (32, 32) if put else (32, 128)
    layout = make_zz_layout(shape)

    @T.prim_func
    def main(
        X: T.MeshTensor((32, 32), p, T.float32, layout=make_zz_layout((32, 32))),
        A: T.MeshTensor(shape, p, T.float32, layout=layout),
        Y: T.MeshTensor(shape, p, T.float32, layout=layout),
        Z: T.MeshTensor(shape, p, T.float32, layout=layout),
    ):
        with T.Kernel() as cid:
            x = T.alloc_shared((32, 32), T.float32, scope="shared.rsram")
            z = T.alloc_shared(shape, T.float32, scope="shared.rsram")
            y = z if inplace else T.alloc_shared(shape, T.float32, scope="shared.rsram")
            T.copy(X, x)
            T.copy(A, z)
            for i, j in T.Tiles(shape, parallel=True):
                y[i, j] = z[i, j] + T.float32(1)
            if put:
                T.comm.put(x, z, cid, (cid // 2) * 2 + 1 - cid % 2)
            else:
                T.comm.all_gather(x, z, direction="horizontal", axis=1)
            T.copy(y, Y)
            T.copy(z, Z)

    return main


@pytest.mark.parametrize("put", [False, True])
@pytest.mark.parametrize("inplace", [False, True])
@pytest.mark.parametrize("mode", ["lines", "batch"])
def test_receiver_finishes_tile_access_before_multicast_launch(tmp_path, put, inplace, mode):
    config = {"tl.sunmmio_delegate_tile_waits": True, "tl.sunmmio_mesh_barriers": mode}
    _, mod = compile_test(
        _reuse_receive_buffer(put, inplace), target=tvm.target.Target(SUNMMIO_TARGET_DESC), remove_header=True, pass_configs=config
    )
    result = validate_suvm_mlir_with_npuir_opt(
        codegen_sunmmio_suvm_mlir(mod),
        tmp_path,
        opt_args=("--suvm-to-llvm-pipeline", "--verify-each", "--mlir-disable-threading", "--mlir-print-ir-after=suvm-insert-syncs"),
    )
    # A wait inserted just before submit cannot order remote writes on a peer.
    launch = result.stderr[: result.stderr.index("suvm.mcast.submit")]
    tile = launch.rindex("suvm.tile.store")
    assert launch.index("suvm.sync vector,rsram", tile) < launch.index("suvm.barrier.arrive_and_wait", tile)
