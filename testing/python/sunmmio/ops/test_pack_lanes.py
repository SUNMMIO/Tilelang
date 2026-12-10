"""Even/odd compaction preserves BF16 bits and full physical-row boundaries."""

import ml_dtypes
import numpy as np
import pytest

import tilelang
import tilelang.language as T
from tilelang.layout import make_row_major
from testing.python.sunmmio.common.codegen_validation import (
    codegen_sunmmio_suvm_mlir,
    lower_sunmmio_kernel_to_device_tir,
    validate_suvm_mlir_with_npuir_opt,
)


def make_pack(rows=16, width=256, pattern=False, subset=False, flat=False):
    source_shape = (rows * width,) if flat else (rows, width)
    output_shape = (rows * width // 2,) if flat else (rows, width // 2)
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor(source_shape, placement, T.bfloat16, layout=make_row_major(source_shape)),
        E: T.MeshTensor(output_shape, placement, T.bfloat16, layout=make_row_major(output_shape)),
        O: T.MeshTensor(output_shape, placement, T.bfloat16, layout=make_row_major(output_shape)),
        R: T.MeshTensor(source_shape, placement, T.bfloat16, layout=make_row_major(source_shape)),
    ):
        with T.Kernel():
            a = T.alloc_shared(source_shape, T.bfloat16, scope="shared.rsram")
            e = T.alloc_shared(output_shape, T.bfloat16, scope="shared.rsram")
            o = T.alloc_shared(output_shape, T.bfloat16, scope="shared.rsram")
            if pattern:
                T.annotate_layout({a: make_row_major(source_shape), e: make_row_major(output_shape), o: make_row_major(output_shape)})
            T.copy(A, a)
            if subset:
                for i, j in T.Tiles(output_shape, parallel=True):
                    e[i, j] = T.bfloat16(-3)
                    o[i, j] = T.bfloat16(-3)
                T.pack_even(a[1 : rows - 1, :], e[2:rows, :])
                T.pack_odd(a[1 : rows - 1, :], o[2:rows, :])
            elif pattern:
                for r in T.serial(rows):
                    for j in T.Tiles((width // 2,), parallel=True):
                        e[r, j] = a[r, 2 * j]
                    for j in T.Tiles((width // 2,), parallel=True):
                        o[r, j] = a[r, 2 * j + 1]
            else:
                T.pack_even(a, e)
                T.pack_odd(a, o)
            T.copy(e, E)
            T.copy(o, O)
            T.copy(a, R)

    return main


@pytest.mark.parametrize("width", [64, 128, 192, 256, 512, 768])
@pytest.mark.parametrize("pattern", [False, True])
def test_lowering(width, pattern, tmp_path):
    mod = lower_sunmmio_kernel_to_device_tir(make_pack(width=width, pattern=pattern))
    ir = codegen_sunmmio_suvm_mlir(mod)
    validate_suvm_mlir_with_npuir_opt(ir, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
    assert "suvm.tile.shrli" in ir
    assert "suvm.tile.cast" in ir
    assert "suvm.tile.pick" not in ir and "suvm.tile.set" not in ir
    assert "shuffle" not in ir


@pytest.mark.parametrize("flat,subset", [(True, False), (False, True)])
def test_shapes(flat, subset, tmp_path):
    mod = lower_sunmmio_kernel_to_device_tir(make_pack(flat=flat, subset=subset))
    ir = codegen_sunmmio_suvm_mlir(mod)
    validate_suvm_mlir_with_npuir_opt(ir, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
    assert "suvm.tile.pick" not in ir and "suvm.tile.set" not in ir


@pytest.mark.parametrize("reason", ["dtype", "width", "ratio", "columns", "alias", "leading"])
def test_reject_unsupported(reason):
    dtype = T.float32 if reason == "dtype" else T.bfloat16
    src_shape = (16, 256)
    dst_shape = (8 if reason == "leading" else 16, 31 if reason == "width" else 96 if reason == "ratio" else 128)
    placement = T.placement.replicated()

    @T.prim_func
    def main(A: T.MeshTensor(src_shape, placement, dtype), B: T.MeshTensor(dst_shape, placement, dtype)):
        with T.Kernel():
            a = T.alloc_shared(src_shape, dtype, scope="shared.rsram")
            b = T.alloc_shared(dst_shape, dtype, scope="shared.rsram")
            T.copy(A, a)
            if reason == "alias":
                T.pack_odd(a, a[:, :128])
            elif reason == "columns":
                T.pack_even(a[:, :128], b[:, :64])
            else:
                T.pack_even(a, b)
            T.copy(b, B)

    with pytest.raises(Exception, match="pack |layout"):
        lower_sunmmio_kernel_to_device_tir(main)


@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize(
    "rows,width,pattern,subset,flat",
    [
        (16, 64, False, False, False),
        (16, 192, False, False, False),
        (16, 256, True, False, False),
        (16, 768, True, False, False),
        (16, 512, False, True, False),
        (16, 256, False, False, True),
        (256, 256, False, False, False),
    ],
)
def test_device_bits(rows, width, pattern, subset, flat, tmp_path):
    sunsim = pytest.importorskip("sunsim")
    # The largest case exhausts all 65536 BF16 bit patterns in each parity.
    # Pair with a permutation so both parity outputs see NaNs/subnormals/-0.
    count = rows * width
    bits = np.arange(count, dtype=np.uint32).astype(np.uint16)
    if count == 65536:
        # Two launches cover the even and odd halves of all BF16 encodings.
        inputs = [bits, bits ^ np.uint16(1)]
    else:
        bits = np.random.default_rng(480).integers(0, 65536, count, dtype=np.uint16)
        bits[:8] = [0, 0x8000, 0x7FC1, 0x7F81, 0xFFFF, 0x0001, 0x7F80, 0xFF80]
        inputs = [bits]
    shape = (count,) if flat else (rows, width)
    out_shape = (count // 2,) if flat else (rows, width // 2)
    compiled = tilelang.compile(make_pack(rows, width, pattern, subset, flat), target="sunmmio", execution_backend="sunmmio_sunsim")
    args = dict(placement=[sunsim.R(), sunsim.R()], layout=sunsim.layout.row_major())
    for run, values in enumerate(inputs):
        source = values.reshape(shape)
        even = source[..., ::2].copy()
        odd = source[..., 1::2].copy()
        if subset:
            sentinel = np.asarray(-3, dtype=ml_dtypes.bfloat16).view(np.uint16).item()
            even.fill(sentinel)
            odd.fill(sentinel)
            even[2:] = source[1:-1, ::2]
            odd[2:] = source[1:-1, 1::2]
        directory = tmp_path / str(run)
        result = compiled(
            sunsim.Input(source.view(ml_dtypes.bfloat16), **args),
            sunsim.Output(out_shape, ml_dtypes.bfloat16, **args),
            sunsim.Output(out_shape, ml_dtypes.bfloat16, **args),
            sunsim.Output(shape, ml_dtypes.bfloat16, **args),
            working_dir=directory,
            timeout=240,
        )
        assert result.exit_code == 0
        for arg, expected in [(1, even), (2, odd), (3, source)]:
            for core in range(16):
                actual = (directory / "outputs" / f"arg{arg}" / f"core{core}.dat").read_bytes()
                assert actual == expected.tobytes(), (run, arg, core)
