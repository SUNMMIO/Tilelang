"""Logical slides: block boundaries, exact bits, dependency ordering and scan."""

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


def make_slide(dtype, direction, distance, width=1024, pitch=1024, start=0):
    shape = (8, pitch)
    placement = T.placement.replicated()
    layout = make_row_major(shape)

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, placement, dtype, layout=layout),
        B: T.MeshTensor(shape, placement, dtype, layout=layout),
    ):
        with T.Kernel():
            a = T.alloc_shared(shape, dtype, scope="shared.rsram")
            b = T.alloc_shared(shape, dtype, scope="shared.rsram")
            T.copy(A, a)
            T.copy(A, b)
            if direction == "up":
                T.slide_up(a[:, start : start + width], b[:, start : start + width], distance)
            else:
                T.slide_down(a[:, start : start + width], b[:, start : start + width], distance)
            T.copy(b, B)

    return main


def check_device(program, bits, expected, tmp_path, dtype):
    sunsim = pytest.importorskip("sunsim")
    element_type = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.float32
    x = bits.view(element_type)
    kernel = tilelang.compile(program, target="sunmmio", execution_backend="sunmmio_sunsim")
    args = dict(placement=[sunsim.R(), sunsim.R()], layout=sunsim.layout.row_major())
    result = kernel(
        sunsim.Input(x, **args),
        sunsim.Output(x.shape, x.dtype, **args),
        working_dir=tmp_path,
        timeout=240,
    )
    assert result.exit_code == 0
    for core in range(16):
        raw = (tmp_path / "outputs" / "arg1" / f"core{core}.dat").read_bytes()
        np.testing.assert_array_equal(np.frombuffer(raw, bits.dtype).reshape(bits.shape), expected, err_msg=f"core {core}")


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("distance", [0, 1, 2, 3, 4, 8, 16, 32, 64, 127, 128, 129, 256, 257, 1023, 1024, 2048])
@pytest.mark.sunmmio_closed_runtime
def test_aligned_slide_device(dtype, direction, distance, tmp_path):
    # Eight complete rows on every core. Distances include register boundaries,
    # several whole registers, non-powers of two and the full-fill cases.
    bit_type = np.uint16 if dtype == "bfloat16" else np.uint32
    bits = np.random.default_rng(455).integers(0, np.iinfo(bit_type).max, (8, 1024), dtype=bit_type)
    bits[:, :4] = [0, 0x8000, 0x7FA1, 0xFFC3] if dtype == "bfloat16" else [0, 0x80000000, 0x7FA12345, 0xFFC54321]
    expected = np.zeros_like(bits)
    if distance < 1024:
        if direction == "up":
            expected[:, distance:] = bits[:, : 1024 - distance]
        else:
            expected[:, : 1024 - distance] = bits[:, distance:]
    program = make_slide(dtype, direction, distance)
    ir = codegen_sunmmio_suvm_mlir(lower_sunmmio_kernel_to_device_tir(program))
    assert "suvm.tile.pick" not in ir and "suvm.tile.set" not in ir
    check_device(program, bits, expected, tmp_path, dtype)


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("width,distance", [(1, 0), (1, 1), (33, 3), (257, 129), (257, 257)])
@pytest.mark.sunmmio_closed_runtime
def test_subregion_slide_preserves_neighbors(dtype, direction, width, distance, tmp_path):
    pitch = 512
    start = pitch - width  # final source element touches the allocated row end
    bit_type = np.uint16 if dtype == "bfloat16" else np.uint32
    bits = np.random.default_rng(456).integers(0, np.iinfo(bit_type).max, (8, pitch), dtype=bit_type)
    expected = bits.copy()
    expected[:, start:] = 0
    valid = width - min(distance, width)
    if valid:
        if direction == "up":
            expected[:, start + distance :] = bits[:, start : start + valid]
        else:
            expected[:, start : start + valid] = bits[:, start + distance :]
    check_device(make_slide(dtype, direction, distance, width, pitch, start), bits, expected, tmp_path, dtype)


@pytest.mark.parametrize("distance", [-1, 1.5, True, 1 << 64, T.Var("distance", "int32")])
@pytest.mark.parametrize("slide", [T.slide_up, T.slide_down])
def test_reject_nonstatic_distance(slide, distance):
    with pytest.raises(ValueError, match="distance"):
        slide(None, None, distance=distance)


@pytest.mark.sunmmio_closed_runtime
def test_prefix_scan_across_registers(tmp_path):
    shape = (8, 512)
    placement = T.placement.replicated()
    layout = make_row_major(shape)

    @T.macro
    def stage(src, dst, shifted, distance):
        T.slide_up(src, shifted, distance)
        for r, j in T.Tiles(shape, parallel=True):
            dst[r, j] = src[r, j] + shifted[r, j]

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, placement, T.float32, layout=layout),
        B: T.MeshTensor(shape, placement, T.float32, layout=layout),
    ):
        with T.Kernel():
            a = T.alloc_shared(shape, T.float32, scope="shared.rsram")
            b = T.alloc_shared(shape, T.float32, scope="shared.rsram")
            shifted = T.alloc_shared(shape, T.float32, scope="shared.rsram")
            T.copy(A, a)
            stage(a, b, shifted, 1)
            stage(b, a, shifted, 2)
            stage(a, b, shifted, 4)
            stage(b, a, shifted, 8)
            stage(a, b, shifted, 16)
            stage(b, a, shifted, 32)
            stage(a, b, shifted, 64)
            stage(b, a, shifted, 128)
            stage(a, b, shifted, 256)
            T.copy(b, B)

    # Exactly representable sums isolate scan indexing and inter-stage hazards
    # from the intentionally reassociated floating-point addition order.
    x = np.random.default_rng(457).integers(-4, 5, shape).astype(np.float32)
    expected = np.cumsum(x, axis=-1, dtype=np.float32)
    check_device(main, x.view(np.uint32), expected.view(np.uint32), tmp_path, "float32")


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("distance", [0, 1, 3, 128, 129, 256, 257, 1023, 1024, 2048, (1 << 63) - 1])
def test_vector_slide_lowering(dtype, direction, distance, tmp_path):
    program = make_slide(dtype, direction, distance)
    ir = codegen_sunmmio_suvm_mlir(lower_sunmmio_kernel_to_device_tir(program))
    assert "suvm.tile.pick" not in ir and "suvm.tile.set" not in ir
    validate_suvm_mlir_with_npuir_opt(ir, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.sunmmio_closed_runtime
def test_aligned_subregister_blocks(dtype, direction, tmp_path):
    shape, start, width, distance = (8, 1088), 32, 1024, 33
    bit_type = np.uint16 if dtype == "bfloat16" else np.uint32
    bits = np.arange(8 * 1088, dtype=bit_type).reshape(shape)
    expected = bits.copy()
    expected[:, start : start + width] = 0
    if direction == "up":
        expected[:, start + distance : start + width] = bits[:, start : start + width - distance]
    else:
        expected[:, start : start + width - distance] = bits[:, start + distance : start + width]
    program = make_slide(dtype, direction, distance, width, shape[1], start)
    ir = codegen_sunmmio_suvm_mlir(lower_sunmmio_kernel_to_device_tir(program))
    assert "suvm.tile.pick" not in ir and "suvm.tile.set" not in ir
    check_device(program, bits, expected, tmp_path, dtype)
