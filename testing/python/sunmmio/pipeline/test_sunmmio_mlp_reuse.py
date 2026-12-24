"""A4E SwiGLU with two pipelined GEMMs sharing ASRAM and WSRAM across phases."""

import re

import pytest
import tilelang as tl
import tilelang.language as T
from tilelang.layout import make_zz_layout, make_zzn_layout

from testing.python.sunmmio.common.codegen_validation import validate_suvm_mlir_with_npuir_opt
from testing.python.sunmmio.common.compile_pipeline import target

X_SHAPE = (512, 3584)
UP_GATE_SHAPE = (3584, 2560)
DOWN_SHAPE = (1280, 3584)


@target("sunmmio")
def _mlp():
    placement = T.placement.full_shard(0, 1)
    up_gate_layout = make_zzn_layout(UP_GATE_SHAPE, axes=(0, 1), block_shape=(32, 32), cluster_shape=(4, 20))
    down_layout = make_zzn_layout(DOWN_SHAPE, axes=(0, 1), block_shape=(32, 32), cluster_shape=(10, 7))

    @T.prim_func
    def main(
        X: T.MeshTensor(X_SHAPE, placement, T.bfloat16, layout=make_zz_layout(X_SHAPE)),
        WUpGate: T.MeshTensor(UP_GATE_SHAPE, placement, T.bfloat16, layout=up_gate_layout),
        WDown: T.MeshTensor(DOWN_SHAPE, placement, T.bfloat16, layout=down_layout),
        Y: T.MeshTensor(X_SHAPE, placement, T.bfloat16, layout=make_zz_layout(X_SHAPE)),
    ):
        with T.Kernel(T.mesh_ncores()):
            x_panel = T.alloc_shared((32, 128 * T.mesh_ncols()), T.bfloat16, scope="shared.asram", bank="ping", reuse_group="activation")
            upgate_panel = T.alloc_shared((128 * T.mesh_nrows(), 640), T.bfloat16, scope="shared.wsram", bank="ping", reuse_group="weight")
            mid_panel = T.alloc_shared((32, 320 * T.mesh_ncols()), T.bfloat16, scope="shared.asram", bank="ping", reuse_group="activation")
            down_panel = T.alloc_shared((320 * T.mesh_nrows(), 224), T.bfloat16, scope="shared.wsram", bank="ping", reuse_group="weight")
            projection = T.alloc_shared((32, 640), T.float32, scope="shared.rsram")
            mid_local = T.alloc_shared((32, 320), T.bfloat16, scope="shared.rsram")
            out = T.alloc_shared((32, 224), T.float32, scope="shared.rsram")
            out_bf16 = T.alloc_shared((32, 224), T.bfloat16, scope="shared.rsram")

            # Repeat both handoffs across the outer loop backedge.
            for bm in T.serial(X.local_shape[0] // 32):
                for bk in T.Pipelined(X.local_shape[1] // 128, num_stages=2):
                    T.comm.all_gather(X[bm * 32 : (bm + 1) * 32, bk * 128 : (bk + 1) * 128], x_panel, direction="horizontal", axis=-1)
                    T.comm.all_gather(WUpGate[bk * 128 : (bk + 1) * 128, 0:640], upgate_panel, direction="vertical", axis=0)
                    T.gemm(x_panel, upgate_panel, projection, clear_accum=bk == 0)

                for i, j in T.Tiles((32, 320), parallel=True):
                    gate = projection[i, 320 + j]
                    sigmoid = T.float32(1) / (T.float32(1) + T.exp(-gate))
                    mid_local[i, j] = T.Cast(T.bfloat16, gate * sigmoid * projection[i, j])

                # The gathers replace the previous panels in their entirety.
                T.comm.all_gather(mid_local, mid_panel, direction="horizontal", axis=-1)
                for bh in T.Pipelined(Y.local_shape[1] // 224, num_stages=2):
                    T.comm.all_gather(WDown[0:320, bh * 224 : (bh + 1) * 224], down_panel, direction="vertical", axis=0)
                    T.gemm(mid_panel, down_panel, out, clear_accum=True)
                    for i, j in T.Tiles((32, 224), parallel=True):
                        out_bf16[i, j] = T.Cast(T.bfloat16, out[i, j])
                    T.copy(out_bf16, Y[bm * 32 : (bm + 1) * 32, bh * 224 : (bh + 1) * 224])

    return main


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_pipelined_mlp_fits_per_bank(mode, tmp_path):
    with tl.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_PIPELINE_MODE: mode}):
        src = tl.lower(_mlp(), target="sunmmio").kernel_source
    llvm = validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline")).stdout
    # A 4x4 mesh needs 640 + 560 KiB per WSRAM bank without sharing (limit 1024 KiB).
    for bank in ("ping", "pong"):
        assert re.search(rf"@sunmmio_wsram_{bank}_buf.*!llvm.array<{640 * 1024} x i8>", llvm)
    assert re.search(rf"@sunmmio_asram_ping_buf.*!llvm.array<{80 * 1024} x i8>", llvm)


@pytest.mark.sunmmio_toolchain
@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_pipelined_mlp_sunsim(tmp_path):
    import numpy as np

    torch = pytest.importorskip("torch")
    bf16 = pytest.importorskip("ml_dtypes").bfloat16
    sunsim = pytest.importorskip("sunsim")
    kernel = tl.compile(_mlp(), target="sunmmio", execution_backend="sunmmio_sunsim", pass_configs={"tl.sunmmio_pipeline_mode": "ilp"})

    rng = np.random.default_rng(123)
    arrays = [(rng.standard_normal(shape, dtype=np.float32) * 0.0625).astype(bf16) for shape in (X_SHAPE, UP_GATE_SHAPE, DOWN_SHAPE)]
    x, weights, down = [torch.from_numpy(a.astype(np.float32)) for a in arrays]
    # Each 640-column chunk holds 320 up columns followed by 320 gate columns.
    up, gate = weights.reshape(3584, -1, 2, 320).unbind(dim=2)
    mid = (torch.nn.functional.silu(x @ gate.reshape(3584, -1)) * (x @ up.reshape(3584, -1))).bfloat16()
    expected = (mid.float() @ down).bfloat16().float().numpy()

    placement = [sunsim.S(0), sunsim.S(1)]
    zz = sunsim.layout.blockwise(dims=(0, 1))
    up_gate_layout = sunsim.layout.matrix(layers=[(32, 32, "Z"), (4, 20, "Z"), (None, None, "N")])
    down_layout = sunsim.layout.matrix(layers=[(32, 32, "Z"), (10, 7, "Z"), (None, None, "N")])
    inputs = [sunsim.Input(a, placement, layout) for a, layout in zip(arrays, [zz, up_gate_layout, down_layout])]
    result = sunsim.Output(X_SHAPE, bf16, placement, zz)
    status = kernel(*inputs, result, working_dir=tmp_path, timeout=420)
    assert status.exit_code == 0
    np.testing.assert_allclose(np.asarray(result.data).astype(np.float32), expected, atol=0.003, rtol=0.02)
