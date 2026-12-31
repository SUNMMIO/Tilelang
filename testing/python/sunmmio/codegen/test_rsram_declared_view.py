"""A new RSRAM coordinate system must keep the original allocation alive."""

import pytest
import tilelang.language as T
from tilelang import tvm
from tilelang.layout import make_row_major

from testing.python.sunmmio.common.codegen_validation import validate_sunmmio_codegen_with_npuir_opt
from testing.python.sunmmio.common.compile_pipeline import target


@target("Sunmmio")
def read_matrix(shape=(2048,), *, strides=None, offset=0, tile=None):
    rep = T.placement.replicated()
    result_shape = (32, 64)

    @T.prim_func
    def main(
        source: T.MeshTensor(shape, rep, T.bfloat16, layout=make_row_major(shape)),
        output: T.MeshTensor(result_shape, rep, T.float32, layout=make_row_major(result_shape)),
    ):
        with T.Kernel(T.mesh_ncores()):
            raw = T.alloc_buffer(shape, T.bfloat16, scope="shared.rsram")
            result = T.alloc_buffer(result_shape, T.float32, scope="shared.rsram")
            T.copy(source, raw)
            matrix = T.decl_buffer(result_shape, T.bfloat16, data=raw.data, strides=strides, elem_offset=offset)
            for part in T.serial(2):
                for i, j in T.Tiles((32, 32), tile_size=tile):
                    result[i, part * 32 + j] = T.Cast(T.float32, matrix[i, part * 32 + j]) * T.float32(2)
            T.copy(result, output)

    return main


@pytest.mark.parametrize("shape", [(2048,), (64, 32)])
@pytest.mark.parametrize("tile", [None, (1, 32)])
def test_local_alias_load_keeps_both_coordinates(tmp_path, shape, tile):
    ir = validate_sunmmio_codegen_with_npuir_opt(
        read_matrix(shape, tile=tile), tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline")
    )
    # An array of 32x1 broadcasts is verifier-legal, but repeats the first column.
    assert ir.count("suvm.reinterpret_cast") == 1
    assert "32x64xbf16, #suvm.layout<(32, 64), (64, 1)>" in ir
    assert "tile_view<1x32xbf16>" in ir
    assert "tile<32x1xbf16>" not in ir


@pytest.mark.parametrize("kwargs", [{"shape": (1024,)}, {"shape": (4096,)}, {"strides": (128, 1)}, {"offset": 1}])
def test_local_alias_requires_full_dense_storage(tmp_path, kwargs):
    with pytest.raises(tvm.error.InternalError, match="RSRAM DeclBuffer must be a full dense view"):
        validate_sunmmio_codegen_with_npuir_opt(read_matrix(**kwargs), tmp_path)


@target("Sunmmio")
def read_vector_prefix(length=256, offset=0):
    rep = T.placement.replicated()

    @T.prim_func
    def main(
        source: T.MeshTensor((512,), rep, T.bfloat16),
        output: T.MeshTensor((256,), rep, T.float32),
    ):
        with T.Kernel(T.mesh_ncores()):
            raw = T.alloc_shared((512,), T.bfloat16)
            result = T.alloc_buffer((256,), T.float32, scope="shared.rsram")
            T.copy(source, raw)
            prefix = T.decl_buffer((length,), T.bfloat16, data=raw.data, elem_offset=offset)
            for i in T.Tiles((256,)):
                result[i] = T.Cast(T.float32, prefix[i])
            T.copy(result, output)

    return main


@pytest.mark.parametrize("length,offset", [(256, 0), (768, 0), (256, 16)])
def test_inferred_rsram_vector_prefix(tmp_path, length, offset):
    def lower():
        return validate_sunmmio_codegen_with_npuir_opt(
            read_vector_prefix(length, offset), tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline")
        )

    if length == 256 and offset == 0:
        ir = lower()
        assert "suvm.reinterpret_cast" in ir
    else:
        with pytest.raises(tvm.error.InternalError, match="RSRAM DeclBuffer"):
            lower()


@target("Sunmmio")
def write_matrix():
    rep = T.placement.replicated()

    @T.prim_func
    def main(
        x: T.MeshTensor((32, 64), rep, T.float32, layout=make_row_major((32, 64))),
        y: T.MeshTensor((2048,), rep, T.float32, layout=make_row_major((2048,))),
    ):
        with T.Kernel(T.mesh_ncores()):
            src = T.alloc_buffer((32, 64), T.float32, scope="shared.rsram")
            raw = T.alloc_buffer((2048,), T.float32, scope="shared.rsram")
            T.copy(x, src)
            view = T.decl_buffer((32, 64), T.float32, data=raw.data)
            for i, j in T.Tiles((32, 64), tile_size=(1, 32)):
                view[i, j] = src[i, j] + T.float32(1)
            T.copy(raw, y)

    return main


def test_local_alias_store_keeps_original_dma_binding(tmp_path):
    ir = validate_sunmmio_codegen_with_npuir_opt(write_matrix(), tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
    assert ir.count("suvm.reinterpret_cast") == 1
    assert "32x64xf32, #suvm.layout<(32, 64), (64, 1)>" in ir
    assert "tile_view<2048xf32>" in ir


def test_incompatible_explicit_tile_is_not_a_column_broadcast(tmp_path):
    # Adjacent rows in a 32x64 dense view are 64 elements apart. A single
    # unstrided 32x32 tile cannot access a half-width slice of this layout.
    with pytest.raises(tvm.error.InternalError, match="Cannot realize T.Tiles"):
        validate_sunmmio_codegen_with_npuir_opt(read_matrix(tile=(32, 32)), tmp_path)


@pytest.mark.sunmmio_closed_runtime
@pytest.mark.sunmmio_toolchain
@pytest.mark.sunmmio_sunsim
@pytest.mark.parametrize("write", [False, True], ids=["load", "store"])
def test_rsram_view_on_device(write, tmp_path):
    """Vary both axes so a dropped index or a silent broadcast fails on every core."""
    import tilelang

    np = pytest.importorskip("numpy")
    sunsim = pytest.importorskip("sunsim")
    bf16 = pytest.importorskip("ml_dtypes").bfloat16
    pattern = (np.arange(2048) * 13 + 3) % 67 - 32
    if write:
        program = write_matrix()
        data = pattern.astype(np.float32).reshape(32, 64)
        expected = data.flatten() + np.float32(1)
    else:
        program = read_matrix()
        data = pattern.astype(bf16)
        expected = data.astype(np.float32).reshape(32, 64) * np.float32(2)
    kernel = tilelang.compile(program, target="sunmmio", execution_backend="sunmmio_sunsim")
    shared = dict(placement=[sunsim.R(), sunsim.R()], layout=sunsim.layout.row_major())
    result = kernel(
        sunsim.Input(data, **shared),
        sunsim.Output(expected.shape, np.float32, **shared),
        working_dir=tmp_path,
        timeout=120,
    )
    assert result.exit_code == 0
    slot = kernel.adapter.abi.device_param_names.index("y" if write else "output")
    for core in range(16):
        physical = np.fromfile(tmp_path / "outputs" / f"arg{slot}" / f"core{core}.dat", np.float32)
        np.testing.assert_array_equal(physical.reshape(expected.shape), expected)
