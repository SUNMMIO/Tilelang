"""Check that an independent link keeps its owner through a local tile loop."""

import pytest
import tilelang.language as T
from tilelang import tvm
from tilelang.layout import make_zzn_layout, make_zz_layout
from tilelang.utils.target import SUNMMIO_TARGET_DESC
from testing.python.sunmmio.common.compile_pipeline import compile_test, target
from testing.python.sunmmio.common.codegen_validation import codegen_sunmmio_suvm_mlir, validate_suvm_mlir_with_npuir_opt


@target("sunmmio")
def _sibling_links():
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor((32, 64), placement, "bfloat16", layout=make_zz_layout((32, 64))),
        B: T.MeshTensor((64, 64), placement, "bfloat16", layout=make_zzn_layout((64, 64), (0, 1), (32, 32), (8, 8))),
        Out: T.MeshTensor((32, 64), placement, "bfloat16", layout=make_zz_layout((32, 64))),
    ):
        with T.Kernel():
            x = T.alloc_shared((32, 64), "bfloat16", scope="shared.rsram")
            y = T.alloc_shared((32, 64), "bfloat16", scope="shared.rsram")
            top = T.alloc_shared((16, 64 * T.mesh_ncols()), "bfloat16", scope="shared.asram")
            bottom = T.alloc_shared((16, 64 * T.mesh_ncols()), "bfloat16", scope="shared.asram")
            w = T.alloc_shared((64 * T.mesh_nrows(), 64), "bfloat16", scope="shared.wsram")
            acc = T.alloc_shared((16, 64), "float32", scope="shared.rsram")
            T.copy(A, x)
            T.comm.all_gather(x[0:16, :], top, direction="horizontal", axis=1)
            T.comm.all_gather(x[16:32, :], bottom, direction="horizontal", axis=1)
            T.comm.all_gather(B, w, direction="vertical", axis=0)
            # The MMA consumes VLink but the lower half on HLink is independent.
            T.gemm(top, w, acc, clear_accum=True)
            for i, j in T.Tiles((32, 64)):
                y[i, j] = T.bfloat16(1)
            T.gemm(bottom, w, acc, clear_accum=False)
            T.copy(y, Out)

    return main


@pytest.mark.parametrize("mode", ["lines", "batch"])
@pytest.mark.parametrize("delegate", [False, True])
def test_preserve_sibling_link_until_tile_exit(tmp_path, mode, delegate):
    cfg = {"tl.sunmmio_mesh_barriers": mode, "tl.sunmmio_defer_tile_units": True, "tl.sunmmio_delegate_tile_waits": delegate}
    _, mod = compile_test(_sibling_links(), target=tvm.target.Target(SUNMMIO_TARGET_DESC), remove_header=True, pass_configs=cfg)
    source = codegen_sunmmio_suvm_mlir(mod)
    assert '"tl.sunmmio_tile_deferred_sync": 12' in mod.script()
    assert source.index("suvm.tc.mma") < source.index("suvm.tile.store") < source.index("suvm.sync tc,hlink") < source.rindex("suvm.tc.mma")
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--suvm-to-llvm-pipeline", "--verify-each"))
