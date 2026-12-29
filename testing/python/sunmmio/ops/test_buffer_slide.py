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
        sunsim.Output(expected.shape, x.dtype, **args),
        working_dir=tmp_path,
        timeout=240,
    )
    assert result.exit_code == 0
    for core in range(16):
        raw = (tmp_path / "outputs" / "arg1" / f"core{core}.dat").read_bytes()
        np.testing.assert_array_equal(np.frombuffer(raw, bits.dtype).reshape(expected.shape), expected, err_msg=f"core {core}")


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


def make_backing_subregion_slide(dtype, direction, distance, pitches):
    # Logical widths deliberately divide neither backing row in the original
    # failing case. Mixed pitches ensure both source and destination constrain
    # the vector block choice, independently of the region width.
    scale = 2 if dtype == "bfloat16" else 1
    width = 96 * scale
    source_shape = (8, pitches[0] * scale)
    output_shape = (8, pitches[1] * scale)
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor(source_shape, placement, dtype, layout=make_row_major(source_shape)),
        B: T.MeshTensor(output_shape, placement, dtype, layout=make_row_major(output_shape)),
    ):
        with T.Kernel():
            a = T.alloc_shared(source_shape, dtype, scope="shared.rsram")
            b = T.alloc_shared(output_shape, dtype, scope="shared.rsram")
            T.copy(A, a)
            T.fill(b, 2)
            if direction == "up":
                T.slide_up(a[:, :width], b[:, :width], distance)
            else:
                T.slide_down(a[:, :width], b[:, :width], distance)
            T.copy(b, B)

    return main


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("distance", [1, 3])
@pytest.mark.parametrize("pitches", [(256, 256), (256, 384), (384, 256)])
def test_slide_backing_extent_lowering(dtype, direction, distance, pitches, tmp_path):
    program = make_backing_subregion_slide(dtype, direction, distance, pitches)
    ir = codegen_sunmmio_suvm_mlir(lower_sunmmio_kernel_to_device_tir(program))
    assert "suvm.tile.pick" not in ir and "suvm.tile.set" not in ir
    # A common block still exists: retain vector lowering rather than making
    # an unnecessarily scalar fallback merely to silence the verifier.
    lanes = 64 if dtype == "bfloat16" else 32
    element = "bf16" if dtype == "bfloat16" else "f32"
    assert f"!suvm.tile<{lanes}x{element}>" in ir
    validate_suvm_mlir_with_npuir_opt(ir, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("direction", ["up", "down"])
@pytest.mark.parametrize("pitches", [(256, 256), (256, 384), (384, 256)])
@pytest.mark.sunmmio_closed_runtime
def test_slide_backing_extent_device(dtype, direction, pitches, tmp_path):
    scale = 2 if dtype == "bfloat16" else 1
    width, distance = 96 * scale, 3
    bit_type = np.uint16 if dtype == "bfloat16" else np.uint32
    element_type = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.float32
    bits = np.random.default_rng(480).integers(0, np.iinfo(bit_type).max, (8, pitches[0] * scale), dtype=bit_type)
    expected = np.full((8, pitches[1] * scale), 2, dtype=element_type).view(bit_type)
    expected[:, :width] = 0
    if direction == "up":
        expected[:, distance:width] = bits[:, : width - distance]
    else:
        expected[:, : width - distance] = bits[:, distance:width]
    check_device(make_backing_subregion_slide(dtype, direction, distance, pitches), bits, expected, tmp_path, dtype)


@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("start", [0, 1])
def test_rank3_slide_updates_every_row(start, tmp_path):
    shape = (2, 2, 256)
    placement = T.placement.replicated()
    layout = make_row_major(shape)

    @T.prim_func
    def main(A: T.MeshTensor(shape, placement, T.float32, layout=layout), B: T.MeshTensor(shape, placement, T.float32, layout=layout)):
        with T.Kernel():
            a = T.alloc_shared(shape, T.float32, scope="shared.rsram")
            b = T.alloc_shared(shape, T.float32, scope="shared.rsram")
            T.copy(A, a)
            T.copy(A, b)
            T.slide_up(a[:, :, start : start + 128], b[:, :, start : start + 128], 31)
            T.copy(b, B)

    bits = np.arange(1, 1025, dtype=np.float32).reshape(shape).view(np.uint32)
    expected = bits.copy()
    expected[:, :, start : start + 31] = 0
    expected[:, :, start + 31 : start + 128] = bits[:, :, start : start + 97]
    check_device(main, bits, expected, tmp_path, "float32")
