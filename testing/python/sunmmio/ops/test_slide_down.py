"""Device checks for the logical last-axis slide, including all replicated outputs."""

import ml_dtypes
import numpy as np
import pytest

import tilelang
import tilelang.language as T
from tilelang.layout import make_row_major
from tilelang.utils.language import to_buffer_region
from tvm.ir import Op
from testing.python.sunmmio.common.codegen_validation import (
    codegen_sunmmio_suvm_mlir,
    lower_sunmmio_kernel_to_device_tir,
    validate_suvm_mlir_with_npuir_opt,
)


def slide_kernel(rows, pitch, width, produce):
    shape = (rows, pitch)
    placement = T.placement.replicated()
    layout = make_row_major(shape)
    start = 32 if produce else pitch - width

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        B: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
    ):
        with T.Kernel():
            a = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            b = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            T.copy(A, a)
            T.copy(A, b)
            if produce:
                tile = T.alloc_shared((rows, 32), T.bfloat16, scope="shared.rsram")
                for block in T.serial(width // 32):
                    for r in T.serial(rows):
                        for j in T.Tiles((32,), parallel=True):
                            tile[r, j] = a[r, start + block * 32 + j]
                    for r, j in T.Tiles((rows, 32), parallel=True):
                        tile[r, j] = tile[r, j] + T.bfloat16(1)
                    for r in T.serial(rows):
                        for j in T.Tiles((32,), parallel=True):
                            a[r, start + block * 32 + j] = tile[r, j]
            T.slide_down(a[:, start : start + width], b[:, start : start + width], 1)
            T.copy(b, B)

    return main


@pytest.mark.parametrize(
    "rows,pitch,width,produce",
    [
        (8, 256, 256, False),
        (8, 1088, 1024, True),
        (8, 512, 257, False),
        (8, 64, 33, False),
        (8, 64, 1, False),
    ],
)
@pytest.mark.sunmmio_closed_runtime
def test_slide_down_device(rows, pitch, width, produce, tmp_path):
    sunsim = pytest.importorskip("sunsim")
    bits = np.random.default_rng(455).integers(0, 65536, (rows, pitch), dtype=np.uint16)
    x = bits.view(ml_dtypes.bfloat16)
    start = 32 if produce else pitch - width
    end = start + width
    if produce:
        x[:] = np.random.default_rng(455).uniform(-5, 5, x.shape)
        x[:, start + 32] = np.arange(1, rows + 1)
    else:
        bits[:, -6:-2] = [0x8000, 0x7FA1, 0xFFC3, 0]
    expected = bits.copy()
    source = bits.copy()
    if produce:
        source[:, start:end] = (x[:, start:end] + ml_dtypes.bfloat16(1)).view(np.uint16)
    expected[:, start : end - 1] = source[:, start + 1 : end]
    expected[:, end - 1] = 0
    program = slide_kernel(rows, pitch, width, produce)
    tir = lower_sunmmio_kernel_to_device_tir(program)
    ir = codegen_sunmmio_suvm_mlir(tir)
    if produce:
        assert "tile<8x32xbf16>" in ir
        assert "suvm.tile.extract_slice" in ir and "tile<31xbf16>" in ir
    if width == 256:
        assert "suvm.tile.extract_slice" in ir
    compiled = tilelang.compile(program, target="sunmmio", execution_backend="sunmmio_sunsim")
    args = dict(placement=[sunsim.R(), sunsim.R()], layout=sunsim.layout.row_major())
    result = compiled(sunsim.Input(x, **args), sunsim.Output(x.shape, x.dtype, **args), working_dir=tmp_path, timeout=240)
    assert result.exit_code == 0
    for core in range(16):
        out = np.fromfile(tmp_path / "outputs" / "arg1" / f"core{core}.dat", dtype=np.uint16)
        np.testing.assert_array_equal(out.reshape(x.shape), expected, err_msg=f"core {core}")


@pytest.mark.parametrize("reason", ["storage", "BF16 or FP32", "shape"])
def test_reject_invalid_slide(reason):
    shape = (8, 256)
    dtype = T.int32 if reason == "BF16 or FP32" else T.bfloat16
    placement = T.placement.replicated()
    layout = make_row_major(shape)

    @T.prim_func
    def main(A: T.MeshTensor(shape, placement, dtype, layout=layout), B: T.MeshTensor(shape, placement, dtype, layout=layout)):
        with T.Kernel():
            a = T.alloc_shared(shape, dtype, scope="shared.rsram")
            b = T.alloc_shared(shape, dtype, scope="shared.rsram")
            T.copy(A, a)
            if reason == "storage":
                T.slide_down(a[:, :128], a[:, 64:192], 1)
            elif reason == "shape":
                T.slide_down(a[:, :128], b, 1)
            else:
                T.slide_down(a, b, 1)
            T.copy(b, B)

    with pytest.raises(Exception, match=reason):
        lower_sunmmio_kernel_to_device_tir(main)


def test_slide_direction():
    with pytest.raises(ValueError, match="axis=-1"):
        T.slide_down(None, None, axis=0)


def make_forwarding(observe_shift, producer, pitch=256):
    shape = (16, 256)
    src = (32, pitch)
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor(src, placement, T.bfloat16, layout=make_row_major(src)),
        D: T.MeshTensor(shape, placement, T.bfloat16, layout=make_row_major(shape)),
        E: T.MeshTensor(shape, placement, T.bfloat16, layout=make_row_major(shape)),
    ):
        with T.Kernel():
            a = T.alloc_shared(src, T.bfloat16, scope="shared.rsram")
            v = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            right = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            d = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            T.annotate_layout({a: make_row_major(src), d: make_row_major(shape)})
            T.copy(A, a)
            for r, j in T.Tiles(shape, parallel=True, unroll=2):
                if producer == "constant":
                    v[r, j] = T.bfloat16(2)
                elif producer == "folded":
                    v[r, j] = T.bfloat16(4) - T.bfloat16(2)
                else:
                    v[r, j] = T.max(a[2 * r, j], a[2 * r + 1, j])
            T.slide_down(v, right, 1)
            for r, j in T.Tiles(shape, parallel=True, unroll=2):
                if producer == "vector":
                    d[r, j] = T.max(v[r, j], right[r, j])
                else:
                    d[r, j] = v[r, j] + right[r, j]
            if observe_shift:
                T.copy(right, E)
            T.copy(d, D)

    return main


@pytest.mark.parametrize("observe_shift", [False, True])
@pytest.mark.parametrize("producer", ["vector", "constant", "folded"])
def test_full_row_forwarding_and_wait(observe_shift, producer, tmp_path):
    module = lower_sunmmio_kernel_to_device_tir(make_forwarding(observe_shift, producer))
    ir = codegen_sunmmio_suvm_mlir(module)
    validate_suvm_mlir_with_npuir_opt(ir, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
    if observe_shift:
        assert ir.count("suvm.tile.store") >= 3
    else:
        assert ir.count("suvm.tile.store") == 1
        assert ir.count("suvm.tile.load") == (2 if producer == "vector" else 0)
        wait = ir.index("suvm.sync vector,rsram")
        # Current InjectSunmmioSync may retain a backedge wait on annotated
        # loops. Forwarding must still eliminate scratch stores and complete
        # vector writes before the output DMA; this is not a wait-hoisting test.
        assert ir.index("suvm.tile.store") < wait < ir.rindex("suvm.copy_async")


@pytest.mark.sunmmio_closed_runtime
def test_neighbor_write_survives_tail_update(tmp_path):
    sunsim = pytest.importorskip("sunsim")
    shape = (8, 512)
    placement = T.placement.replicated()
    layout = make_row_major(shape)

    @T.prim_func
    def main(A: T.MeshTensor(shape, placement, T.bfloat16, layout=layout), B: T.MeshTensor(shape, placement, T.bfloat16, layout=layout)):
        with T.Kernel():
            a = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            b = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            T.copy(A, a)
            T.copy(A, b)
            T.evaluate(
                T.call_intrin(
                    "handle",
                    Op.get("tl.dma_copy"),
                    to_buffer_region(a[0:1, 0:32], "r", [1, 32]),
                    to_buffer_region(b[0:1, 64:96], "w", [1, 32]),
                    0,
                )
            )
            T.slide_down(a[0, 0:33], b[0, 0:33])
            T.copy(b, B)

    bits = np.arange(8 * 512, dtype=np.uint16).reshape(shape)
    expected = bits.copy()
    expected[0, 64:96] = bits[0, :32]
    expected[0, :32] = bits[0, 1:33]
    expected[0, 32] = 0
    args = dict(placement=[sunsim.R(), sunsim.R()], layout=sunsim.layout.row_major())
    kernel = tilelang.compile(main, target="sunmmio", execution_backend="sunmmio_sunsim")
    result = kernel(
        sunsim.Input(bits.view(ml_dtypes.bfloat16), **args),
        sunsim.Output(shape, ml_dtypes.bfloat16, **args),
        working_dir=tmp_path,
        timeout=240,
    )
    assert result.exit_code == 0
    for core in range(16):
        assert (tmp_path / "outputs" / "arg1" / f"core{core}.dat").read_bytes() == expected.tobytes()


@pytest.mark.sunmmio_closed_runtime
def test_compact_even_bf16_bits(tmp_path):
    sunsim = pytest.importorskip("sunsim")
    src, dst = (8, 256), (8, 128)
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor(src, placement, T.bfloat16, layout=make_row_major(src)),
        B: T.MeshTensor(dst, placement, T.bfloat16, layout=make_row_major(dst)),
    ):
        with T.Kernel():
            a = T.alloc_shared(src, T.bfloat16, scope="shared.rsram")
            b = T.alloc_shared(dst, T.bfloat16, scope="shared.rsram")
            T.annotate_layout({a: make_row_major(src), b: make_row_major(dst)})
            T.copy(A, a)
            for r in T.serial(8):
                for j in T.Tiles((128,), parallel=True):
                    b[r, j] = a[r, 2 * j]
            T.copy(b, B)

    ir = codegen_sunmmio_suvm_mlir(lower_sunmmio_kernel_to_device_tir(main))
    assert "suvm.tile.bitcast" in ir and "suvm.tile.pick" not in ir
    bits = np.random.default_rng(455).integers(0, 65536, src, dtype=np.uint16)
    bits[:, 0:8:2] = [0x8000, 0x7FA1, 0xFFC3, 0x7F80]
    kernel = tilelang.compile(main, target="sunmmio", execution_backend="sunmmio_sunsim")
    args = dict(placement=[sunsim.R(), sunsim.R()], layout=sunsim.layout.row_major())
    result = kernel(
        sunsim.Input(bits.view(ml_dtypes.bfloat16), **args),
        sunsim.Output(dst, ml_dtypes.bfloat16, **args),
        working_dir=tmp_path,
        timeout=240,
    )
    assert result.exit_code == 0
    for core in range(16):
        assert (tmp_path / "outputs" / "arg1" / f"core{core}.dat").read_bytes() == bits[:, ::2].tobytes()


@pytest.mark.parametrize("observe_shift", [False, True])
@pytest.mark.parametrize("producer", ["constant", "folded"])
@pytest.mark.sunmmio_closed_runtime
def test_scalar_producer_slide_device(observe_shift, producer, tmp_path):
    sunsim = pytest.importorskip("sunsim")
    shape = (16, 256)
    values = np.full((16, 1), 2, dtype=np.float32)
    expected = np.broadcast_to(values * 2, shape).astype(ml_dtypes.bfloat16).copy()
    expected[:, -1] = values[:, 0]
    shifted = np.broadcast_to(values, shape).astype(ml_dtypes.bfloat16).copy()
    shifted[:, -1] = 0
    placement = T.placement.replicated()
    layout = make_row_major(shape)

    @T.prim_func
    def main(
        D: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        E: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
    ):
        with T.Kernel():
            v = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            right = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            d = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            T.annotate_layout({d: make_row_major(shape)})
            for r, j in T.Tiles(shape, parallel=True, unroll=2):
                if producer == "constant":
                    v[r, j] = T.bfloat16(2)
                else:
                    v[r, j] = T.bfloat16(4) - T.bfloat16(2)
            T.slide_down(v, right, 1)
            for r, j in T.Tiles(shape, parallel=True, unroll=2):
                d[r, j] = v[r, j] + right[r, j]
            if observe_shift:
                T.copy(right, E)
            else:
                T.copy(d, E)
            T.copy(d, D)

    # Keep both output arguments live in both variants. An unused input/output
    # would exercise argument pruning instead of the scalar-slide regression.
    kernel = tilelang.compile(main, target="sunmmio", execution_backend="sunmmio_sunsim")
    args = dict(placement=[sunsim.R(), sunsim.R()], layout=sunsim.layout.row_major())
    result = kernel(
        sunsim.Output(shape, ml_dtypes.bfloat16, **args),
        sunsim.Output(shape, ml_dtypes.bfloat16, **args),
        working_dir=tmp_path,
        timeout=240,
    )
    assert result.exit_code == 0
    for core in range(16):
        assert (tmp_path / "outputs" / "arg0" / f"core{core}.dat").read_bytes() == expected.tobytes()
        expected_e = shifted if observe_shift else expected
        assert (tmp_path / "outputs" / "arg1" / f"core{core}.dat").read_bytes() == expected_e.tobytes()


@pytest.mark.parametrize("pitch", [320, 384])
def test_forwarding_keeps_split_producer_materialized(pitch, tmp_path):
    module = lower_sunmmio_kernel_to_device_tir(make_forwarding(False, "vector", pitch))
    ir = codegen_sunmmio_suvm_mlir(module)
    validate_suvm_mlir_with_npuir_opt(ir, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
    assert ir.count("suvm.tile.store") >= 3
