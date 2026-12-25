"""Single-store elementwise conditions in SunMMIO T.Tiles."""

import numpy as np
import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from testing.python.sunmmio.common.codegen_validation import validate_suvm_mlir_with_npuir_opt


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def conditional_vector(mode, extent=256):
    dtype = T.bfloat16 if mode == "bf16" else T.float32 if mode == "fp32" else T.int32
    shape = (512,) if mode == "bf16" else (256,)
    limit_dtype = T.int64 if mode == "wide" else T.int32

    @T.prim_func
    def main(
        src: T.MeshTensor(shape, T.placement.replicated(), dtype),
        dst: T.MeshTensor(shape, T.placement.replicated(), dtype),
        limit: limit_dtype,
    ):
        with T.Kernel():
            a = T.alloc_shared(shape, dtype)
            b = T.alloc_shared(shape, dtype)
            T.copy(src, a)
            if mode not in ("else", "uninitialized"):
                T.fill(b, -1)
            for i in T.Tiles([extent], parallel=True):
                if mode == "else":
                    if i < limit:
                        b[i] = a[i]
                    else:
                        b[i] = a[i] + 3
                elif mode == "mixed":
                    if limit < 200 and i < limit:
                        b[i] = a[i]
                elif mode == "mixed_or":
                    if limit < 200 or i < limit:
                        b[i] = a[i]
                elif mode == "data":
                    if a[i] > 0:
                        b[i] = a[i]
                elif mode == "scalar":
                    if limit > 0:
                        b[i] = a[i]
                elif mode == "division":
                    if a[i] != 0:
                        b[i] = 128 // a[i]
                elif mode == "shifted":
                    if i < limit:
                        b[i] = a[i + 1]
                elif mode == "different":
                    if i < limit:
                        b[i] = a[i]
                    else:
                        a[i] = 0
                else:
                    if i < limit:
                        b[i] = a[i]
            T.copy(b, dst)

    return main


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def conditional_matrix(mode):
    @T.prim_func
    def main(
        src: T.MeshTensor((32, 32), T.placement.replicated(), T.int32),
        dst: T.MeshTensor((32, 32), T.placement.replicated(), T.int32),
        limit: T.int32,
    ):
        with T.Kernel():
            a = T.alloc_shared((32, 32), T.int32)
            b = T.alloc_shared((32, 32), T.int32)
            T.copy(src, a)
            if mode == "partial":
                T.fill(b[:16, :], -1)
            else:
                T.fill(b, -1)
            for i, j in T.Tiles([23, 32]):
                if mode == "col" or mode == "partial":
                    if j < limit:
                        b[i, j] = a[i, j]
                elif mode == "row":
                    if i < limit:
                        b[i, j] = a[i, j]
                else:
                    if i < j:
                        b[i, j] = a[i, j]
            T.copy(b, dst)

    return main


def _kernel(mode, extent=256):
    if mode in ("row", "col", "triangle", "partial"):
        return conditional_matrix.get_tir(mode)
    return conditional_vector.get_tir(mode, 512 if mode == "bf16" else extent)


@pytest.mark.parametrize("mode", ["lane", "tail", "mixed", "data", "else", "col", "triangle", "scalar", "fp32"])
def test_tile_if_codegen(tmp_path, monkeypatch, mode):
    monkeypatch.setenv("TL_SUNMMIO_CODEGEN_COVERAGE_STRICT", "1")
    source = tilelang.lower(_kernel(mode, 173 if mode == "tail" else 256), target="sunmmio").kernel_source
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
    if mode == "scalar":
        assert "scf.if" in source and "suvm.tile.select" not in source
    else:
        assert "suvm.tile.select" in source
    if mode == "mixed":
        assert source.index("scf.if") < source.index("suvm.tile.select")
        assert "suvm.tile.andi" not in source


@pytest.mark.parametrize(
    "mode,reason",
    [
        ("row", "single buffer store"),
        ("different", "same address"),
        ("division", "cannot safely evaluate"),
        ("shifted", "one-sided guard around an interior loop"),
        ("mixed_or", "mixed conditions"),
        ("uninitialized", "initialized"),
        ("partial", "initialized"),
        ("bf16", "32-bit destination"),
        ("wide", "wide tile operand"),
    ],
)
def test_unsafe_tile_if_is_diagnosed(mode, reason):
    with pytest.raises(tvm.error.InternalError, match=rf"T\.Tiles.*{reason}"):
        tilelang.lower(_kernel(mode), target="sunmmio")


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize(
    "mode,extent,limit",
    [
        ("lane", 256, 0),
        ("lane", 256, 93),
        ("fp32", 256, 93),
        ("lane", 173, 256),
        ("mixed", 256, 93),
        ("mixed", 256, 222),
        ("data", 256, 0),
        ("else", 256, 93),
        ("col", 23, 11),
        ("triangle", 23, 0),
    ],
)
def test_tile_if_keeps_inactive_lanes(tmp_path, mode, extent, limit):
    sunsim = pytest.importorskip("sunsim")
    matrix = mode in ("col", "triangle")
    shape = (32, 32) if matrix else (256,)
    layout = sunsim.layout.blockwise(dims=(0, 1)) if matrix else sunsim.layout.row_major()
    kernel = conditional_matrix.compile(mode) if matrix else conditional_vector.compile(mode, extent)
    dtype = np.float32 if mode == "fp32" else np.int32
    src = np.arange(np.prod(shape), dtype=dtype).reshape(shape) - 101
    dst = sunsim.Output(shape, dtype, layout=layout)
    result = kernel(sunsim.Input(src, layout=layout), dst, limit, mesh=(4, 4), timeout=60, working_dir=tmp_path / "gem5")
    assert result.exit_code == 0
    if matrix:
        i, j = np.indices(shape)
        mask = (i < extent) & (j < limit if mode == "col" else i < j)
    elif mode == "data":
        mask = src > 0
    else:
        mask = np.arange(256) < min(extent, limit)
        if mode == "mixed":
            mask &= limit < 200
    expected = np.where(mask, src, src + 3 if mode == "else" else -1)
    np.testing.assert_array_equal(dst.data, expected)
