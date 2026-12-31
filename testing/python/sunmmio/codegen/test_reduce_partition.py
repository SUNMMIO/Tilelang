"""Fused reduction helpers must respect a nonzero, aligned source partition."""

import pytest
import tilelang.language as T

from testing.python.sunmmio.common.codegen_validation import validate_sunmmio_codegen_with_npuir_opt
from testing.python.sunmmio.common.compile_pipeline import target


@target("Sunmmio")
def shifted_row_max(n, offset, width=256):
    rep = T.placement.replicated()

    @T.prim_func
    def main(
        src: T.MeshTensor((32, width), rep, T.float32),
        dst: T.MeshTensor((32, 32), rep, T.float32),
    ):
        with T.Kernel(T.mesh_ncores()):
            score = T.alloc_shared((32, width), T.float32)
            peaks = T.alloc_shared((32,), T.float32)
            result = T.alloc_shared((32, 32), T.float32)
            T.copy(src, score)
            T.fill(result, 0)
            for i, j in T.Tiles((n, width), tile_size=(n, 32), unroll=(None, 1)):
                score[offset + i, j] = score[offset + i, j] * T.float32(2)
            T.reduce_max(score[offset : offset + n, :], peaks[0:n], dim=1)
            for i, j in T.Tiles((n, 32), tile_size=(n, 32)):
                result[i, j] = peaks[i] + T.float32(3)
            T.copy(result, dst)

    return main


@pytest.mark.parametrize("n,offset", [(2, 0), (2, 8), (2, 16), (4, 8), (4, 24), (8, 16)])
def test_reduce_aligned_partition(tmp_path, n, offset):
    validate_sunmmio_codegen_with_npuir_opt(shifted_row_max(n, offset), tmp_path)


@pytest.mark.sunmmio_closed_runtime
@pytest.mark.sunmmio_toolchain
@pytest.mark.sunmmio_sunsim
@pytest.mark.parametrize("n,offset", [(2, 16), (4, 8), (4, 24)])
def test_reduce_aligned_partition_on_device(tmp_path, n, offset):
    import tilelang

    np = pytest.importorskip("numpy")
    sunsim = pytest.importorskip("sunsim")
    kernel = tilelang.compile(
        shifted_row_max(n, offset),
        target="sunmmio",
        execution_backend="sunmmio_sunsim",
        pass_configs={"tl.sunmmio_match_reduction_tiles": True},
    )
    # Every row and every 32-column slice is different, including padding.
    data = np.arange(32 * 256, dtype=np.float32).reshape(32, 256)
    expected = np.zeros((32, 32), dtype=np.float32)
    expected[:n] = data[offset : offset + n].max(axis=1, keepdims=True) * 2 + 3
    args = dict(placement=[sunsim.R(), sunsim.R()], layout=sunsim.layout.blockwise(dims=(0, 1)))
    run = kernel(
        sunsim.Input(data, **args),
        sunsim.Output(expected.shape, np.float32, **args),
        working_dir=tmp_path,
        timeout=300,
    )
    assert run.exit_code == 0
    slot = kernel.adapter.abi.device_param_names.index("dst")
    for core in range(16):
        path = tmp_path / "outputs" / f"arg{slot}" / f"core{core}.dat"
        np.testing.assert_array_equal(np.fromfile(path, np.float32).reshape(32, 32), expected)
