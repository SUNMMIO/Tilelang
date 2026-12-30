import os

import pytest
import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.layout import make_aligned_row_major, make_zz_layout

from testing.python.sunmmio.common.codegen_validation import (
    codegen_sunmmio_suvm_mlir,
    lower_sunmmio_kernel_to_device_tir,
    validate_sunmmio_codegen_with_npuir_opt,
    validate_suvm_mlir_with_npuir_opt,
)
from testing.python.sunmmio.common.compile_pipeline import target


tilelang.env.disable_cache()
os.environ.setdefault("SUNMMIO_TEST_PRINT", "0")

RAW_MLIR_OPT_ARGS = ("--verify-each",)
STRICT_MLIR_OPT_ARGS = ("--verify-each", "--suvm-to-llvm-pipeline")


def _matrix_output_spec(h, w, dtype):
    shape = (16, h, w)
    return shape, T.placement.mesh_as_line(0), make_zz_layout(shape, [1, 2], (32, 32))


@target("Sunmmio")
def serialized_rank1_zz_slices_kernel(h=4, dtype=T.float32):
    output_rows = 8
    padded_width = 32
    out_shape, token_policy, out_layout = _matrix_output_spec(output_rows, padded_width, dtype)
    cm_layout = make_zz_layout((h, h), [0, 1], (32, 32))
    comb_layout = make_zz_layout((output_rows, padded_width), [0, 1], (32, 32))

    @T.prim_func
    def main(
        out: T.MeshTensor(out_shape, token_policy, dtype, layout=out_layout),  # type: ignore
    ):
        with T.Kernel():
            cm = T.alloc_shared((h, h), dtype)
            comb = T.alloc_shared((output_rows, padded_width), dtype)
            T.annotate_layout({cm: cm_layout, comb: comb_layout})

            T.fill(comb, 0)
            for i in T.serial(h):
                for j in T.serial(h):
                    for k in T.Tiles([h], parallel=True):
                        comb[i, j * h + k] = cm[j, k]

            T.copy(comb, out[0, 0:output_rows, 0:padded_width])

    return main


@target("Sunmmio")
def temp_stage_subaligned_then_direct_kernel(h=4, w=32, dtype=T.float32):
    output_rows = 8
    out_shape, token_policy, out_layout = _matrix_output_spec(output_rows, w, dtype)
    matrix_layout = make_zz_layout((output_rows, w), [0, 1], (32, 32))
    vector_layout = make_aligned_row_major((w,), dtype, align_bytes=64)

    @T.prim_func
    def main(
        out: T.MeshTensor(out_shape, token_policy, dtype, layout=out_layout),  # type: ignore
    ):
        with T.Kernel():
            cm = T.alloc_shared((output_rows, w), dtype)
            m_shared = T.alloc_shared((w,), dtype)
            temp = T.alloc_shared((w,), dtype)
            T.annotate_layout({cm: matrix_layout, m_shared: vector_layout, temp: vector_layout})

            T.fill(cm, 0)
            T.fill(m_shared, 1)
            for i in T.serial(h):
                T.fill(temp, 0)
                for j in T.Tiles([h], parallel=True):
                    temp[j] = m_shared[i * h + j]
                for j in T.Tiles([w], parallel=True):
                    cm[i, j] = temp[j]

            T.copy(cm, out[0, 0:output_rows, 0:w])

    return main


@target("Sunmmio")
def packed_1d_to_2d_rank1_fallback_kernel(h=4, base=8, vector_size=128, matrix_size=32, dtype=T.float32):
    assert base + h * h <= vector_size
    out_shape, token_policy, out_layout = _matrix_output_spec(matrix_size, matrix_size, dtype)
    vector_layout = make_aligned_row_major((vector_size,), dtype, align_bytes=64)
    matrix_layout = make_zz_layout((matrix_size, matrix_size), [0, 1], (32, 32))

    @T.prim_func
    def main(
        out: T.MeshTensor(out_shape, token_policy, dtype, layout=out_layout),  # type: ignore
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((vector_size,), dtype)
            B_shared = T.alloc_shared((matrix_size, matrix_size), dtype)
            T.annotate_layout({A_shared: vector_layout, B_shared: matrix_layout})

            T.fill(A_shared, 1)
            T.fill(B_shared, 0)
            for i, j in T.Tiles([h, h], parallel=True):
                B_shared[i, j] = A_shared[base + i * h + j]

            T.copy(B_shared, out[0, 0:matrix_size, 0:matrix_size])

    return main


@target("Sunmmio")
def packed_2d_to_1d_rank1_fallback_kernel(h=4, base=8, vector_size=128, matrix_size=32, dtype=T.float32):
    assert base + h * h <= vector_size
    out_shape, token_policy, out_layout = _matrix_output_spec(matrix_size, matrix_size, dtype)
    vector_layout = make_aligned_row_major((vector_size,), dtype, align_bytes=64)
    matrix_layout = make_zz_layout((matrix_size, matrix_size), [0, 1], (32, 32))

    @T.prim_func
    def main(
        out: T.MeshTensor(out_shape, token_policy, dtype, layout=out_layout),  # type: ignore
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((vector_size,), dtype)
            B_shared = T.alloc_shared((matrix_size, matrix_size), dtype)
            T.annotate_layout({A_shared: vector_layout, B_shared: matrix_layout})

            T.fill(A_shared, 0)
            T.fill(B_shared, 1)
            for i, j in T.Tiles([h, h], parallel=True):
                A_shared[base + i * h + j] = B_shared[i, j]

            for j in T.Tiles([matrix_size], parallel=True):
                B_shared[matrix_size - 1, j] = A_shared[j]
            T.copy(B_shared, out[0, 0:matrix_size, 0:matrix_size])

    return main


@target("Sunmmio")
def mixed_rank_unit_side_load_kernel(rows=64, cols=128, dtype=T.float32, tile_size=None):
    matrix_layout = make_aligned_row_major((rows, cols), dtype, align_bytes=64)
    vector_layout = make_aligned_row_major((rows,), dtype, align_bytes=64)

    @T.prim_func
    def main():
        with T.Kernel():
            A_shared = T.alloc_shared((rows, cols), dtype)
            B_shared = T.alloc_shared((rows,), dtype)
            T.annotate_layout({A_shared: matrix_layout, B_shared: vector_layout})

            T.fill(A_shared, 1)
            T.fill(B_shared, 2)
            for i, j in T.Tiles([rows, cols], parallel=True, tile_size=tile_size):
                A_shared[i, j] = A_shared[i, j] + B_shared[i]

    return main


@target("Sunmmio")
def exact_small_2d_fallback_baseline_kernel(dtype=T.float32, domain=(4, 4), tile_size=None):
    matrix_shape = (64, 64)
    vector_shape = (500,)
    matrix_layout = make_zz_layout(matrix_shape, [0, 1], (32, 32))
    vector_layout = make_aligned_row_major(vector_shape, dtype, align_bytes=64)

    @T.prim_func
    def main():
        with T.Kernel():
            A_shared = T.alloc_shared(matrix_shape, dtype)
            B_shared = T.alloc_shared(vector_shape, dtype)
            T.annotate_layout({A_shared: matrix_layout, B_shared: vector_layout})

            T.fill(A_shared, 1)
            T.fill(B_shared, 2)
            for i, j in T.Tiles(domain, parallel=True, tile_size=tile_size):
                A_shared[i, j] = A_shared[i, j] * B_shared[i]

    return main


@target("Sunmmio")
def cross_carrier_rank1_kernel(dtype=T.float32, tile_size=None):
    layout = make_aligned_row_major((64,), dtype, align_bytes=64)

    @T.prim_func
    def main():
        with T.Kernel():
            src = T.alloc_shared((64,), dtype)
            dst = T.alloc_shared((64,), dtype)
            T.annotate_layout({src: layout, dst: layout})

            for segment in T.serial(4):
                for lane in T.Tiles([14], parallel=True, tile_size=tile_size):
                    dst[segment * 14 + lane] = src[segment * 14 + lane]

    return main


@target("Sunmmio")
def non_unit_coefficient_scalar_fallback_kernel(domain=4, shape=16, dtype=T.float32):
    layout = make_aligned_row_major((shape, shape), dtype, align_bytes=64)

    @T.prim_func
    def main():
        with T.Kernel():
            src = T.alloc_shared((shape, shape), dtype)
            dst = T.alloc_shared((shape, shape), dtype)
            T.annotate_layout({src: layout, dst: layout})

            T.fill(src, 1)
            T.fill(dst, 0)
            for i, j in T.Tiles([domain, domain], parallel=True):
                dst[i, j] = src[i, 2 * j]

    return main


@target("Sunmmio")
def multi_axis_index_scalar_fallback_kernel(domain=4, shape=16, dtype=T.float32):
    layout = make_aligned_row_major((shape, shape), dtype, align_bytes=64)

    @T.prim_func
    def main():
        with T.Kernel():
            src = T.alloc_shared((shape, shape), dtype)
            dst = T.alloc_shared((shape, shape), dtype)
            T.annotate_layout({src: layout, dst: layout})

            T.fill(src, 1)
            T.fill(dst, 0)
            for i, j in T.Tiles([domain, domain], parallel=True):
                dst[i, j] = src[i + j, i + j]

    return main


@target("Sunmmio")
def transposed_access_scalar_fallback_kernel(domain=4, shape=16, dtype=T.float32):
    layout = make_aligned_row_major((shape, shape), dtype, align_bytes=64)

    @T.prim_func
    def main():
        with T.Kernel():
            src = T.alloc_shared((shape, shape), dtype)
            dst = T.alloc_shared((shape, shape), dtype)
            T.annotate_layout({src: layout, dst: layout})

            T.fill(src, 1)
            T.fill(dst, 0)
            for i, j in T.Tiles([domain, domain], parallel=True):
                dst[i, j] = src[j, i]

    return main


@target("Sunmmio")
def b08_dynamic_column_kernel(dtype, rows=32, alpha=1.0, *, aliased=False, extra_store=False):
    shape = (32, 64)
    layout = make_zz_layout(shape)

    @T.prim_func
    def main():
        with T.Kernel() as cid:
            src = T.alloc_shared(shape, dtype)
            dst = T.alloc_shared(shape, dtype)
            T.annotate_layout({src: layout, dst: layout})
            T.fill(src, 1)
            T.fill(dst, 0)
            source = dst if aliased else src
            source_col = cid % 32
            target_col = (3 * cid + 17) % 64
            for row in T.Tiles([rows], parallel=True):
                dst[row, target_col] = dst[row, target_col] + source[row, source_col] * T.Cast(dtype, alpha)
                if extra_store:
                    src[row, 33] = dst[row, target_col]

    return main


@target("Sunmmio")
def independent_tile_rows_kernel(dtype, stride, accumulate):
    shape = (32, 64)
    layout = make_zz_layout(shape)
    out_shape, placement, out_layout = _matrix_output_spec(*shape, dtype)

    @T.prim_func
    def main(out: T.MeshTensor(out_shape, placement, dtype, layout=out_layout)):  # type: ignore
        with T.Kernel() as cid:
            src = T.alloc_shared(shape, dtype)
            dst = T.alloc_shared(shape, dtype)
            T.annotate_layout({src: layout, dst: layout})
            T.fill(src, 1)
            T.fill(dst, 0)
            col = (3 * cid + 17) % 64
            for r in T.Tiles([4], parallel=True):
                if accumulate:
                    dst[r * stride, col] = dst[r * stride, col] + src[r * stride, cid % 32]
                else:
                    dst[r * stride, col] = src[r * stride, cid % 32]
            T.copy(dst, out[0, 0:32, 0:64])

    return main


def _validate_aligned_1d_bridge(kernel, tmp_path, filename):
    src = validate_sunmmio_codegen_with_npuir_opt(
        kernel,
        tmp_path,
        mlir_filename=filename,
        expected_tokens=("suvm.tile.extract_slice", "suvm.tile.insert_slice", "!suvm.tile_view<16xf32>"),
        opt_args=RAW_MLIR_OPT_ARGS,
    )
    assert "suvm.tile.pick" not in src
    assert "suvm.tile.set" not in src


def _validate_scalar_pick_set_fallback(kernel, tmp_path, filename):
    src = validate_sunmmio_codegen_with_npuir_opt(
        kernel,
        tmp_path,
        mlir_filename=filename,
        expected_tokens=("suvm.tile.pick", "suvm.tile.set", "suvm.tile.store"),
        opt_args=RAW_MLIR_OPT_ARGS,
    )
    assert "suvm.tile.extract_slice" not in src
    assert "suvm.tile.insert_slice" not in src


def test_serialized_rank1_zz_slices_lower_through_aligned_carriers(tmp_path):
    _validate_aligned_1d_bridge(
        serialized_rank1_zz_slices_kernel(),
        tmp_path,
        "serialized_rank1_zz_slices_suvm.mlir",
    )


def test_temp_stage_subaligned_then_direct_reaches_raw_suvm(tmp_path):
    _validate_aligned_1d_bridge(
        temp_stage_subaligned_then_direct_kernel(),
        tmp_path,
        "temp_stage_subaligned_then_direct_suvm.mlir",
    )


def test_packed_1d_to_2d_falls_back_to_rank1_carriers(tmp_path):
    _validate_aligned_1d_bridge(
        packed_1d_to_2d_rank1_fallback_kernel(),
        tmp_path,
        "packed_1d_to_2d_rank1_fallback_suvm.mlir",
    )


def test_packed_2d_to_1d_falls_back_to_rank1_carriers(tmp_path):
    _validate_aligned_1d_bridge(
        packed_2d_to_1d_rank1_fallback_kernel(),
        tmp_path,
        "packed_2d_to_1d_rank1_fallback_suvm.mlir",
    )


def test_mixed_rank_unit_side_load_broadcasts_rank1_tile(tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        mixed_rank_unit_side_load_kernel(tile_size=(64, 128)),
        tmp_path,
        mlir_filename="mixed_rank_unit_side_load_suvm.mlir",
        expected_tokens=("!suvm.tile<64x128xf32>", "!suvm.tile_view<64xf32>", "suvm.tile.unsqueeze"),
        opt_args=RAW_MLIR_OPT_ARGS,
    )
    assert "suvm.tile.extract_slice" not in src
    assert "suvm.tile.pick" not in src


def test_register_sized_mixed_rank_side_load_slices_aligned_carrier(tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        mixed_rank_unit_side_load_kernel(),
        tmp_path,
        mlir_filename="mixed_rank_register_side_load_suvm.mlir",
        expected_tokens=("!suvm.tile<2x128xf32>", "!suvm.tile_view<16xf32>", "suvm.tile.extract_slice", "suvm.tile.unsqueeze"),
        opt_args=RAW_MLIR_OPT_ARGS,
    )
    assert "suvm.tile.pick" not in src


@pytest.mark.parametrize("dtype", [T.float32, T.bfloat16])
def test_replay_small_2d_tile_size(dtype, tmp_path):
    def compile_tile(tile_size):
        return validate_sunmmio_codegen_with_npuir_opt(
            exact_small_2d_fallback_baseline_kernel(dtype, tile_size=tile_size),
            tmp_path,
            mlir_filename=f"small_2d_{dtype}_{'explicit' if tile_size else 'auto'}.mlir",
            opt_args=STRICT_MLIR_OPT_ARGS,
        )

    src = compile_tile(None)
    assert compile_tile((4, 4)) == src
    assert ("!suvm.tile_view<4x32xf32>" if dtype == T.float32 else "!suvm.tile_view<8x32xbf16>") in src
    assert "suvm.tile.extract_slice" in src and "suvm.tile.insert_slice" in src
    assert "suvm.tile.mulf" in src
    assert "suvm.tile.pick" not in src and "suvm.tile.set" not in src


@pytest.mark.parametrize(("domain", "size"), [((8, 8), (4, 4)), ((7, 64), (4, 32))])
def test_small_2d_tiles_cover_multiple_iterations(domain, size, tmp_path):
    # A narrow slice can repeat within a carrier. A full-width tile also
    # supports a partial row at the end of the outer loop.
    src = validate_sunmmio_codegen_with_npuir_opt(
        exact_small_2d_fallback_baseline_kernel(T.bfloat16, domain, size),
        tmp_path,
        mlir_filename="small_2d_repeated.mlir",
        opt_args=STRICT_MLIR_OPT_ARGS,
    )
    assert f"!suvm.tile<4x{size[1]}xbf16>" in src
    assert "suvm.tile.insert_slice" in src


def test_small_2d_slice_rejects_partial_rectangle():
    kernel = exact_small_2d_fallback_baseline_kernel(T.bfloat16, (55, 55), (4, 4))
    with pytest.raises(tvm.error.InternalError, match="Cannot realize T.Tiles tile_size"):
        lower_sunmmio_kernel_to_device_tir(kernel)


@pytest.mark.parametrize(
    "dtype,carrier,wide,mlir_dtype",
    [
        (T.bfloat16, 32, 64, "bf16"),
        (T.float32, 16, 32, "f32"),
    ],
)
@pytest.mark.parametrize("tile_size", [None, (14,)])
def test_cross_carrier_rank1_full_pipeline(dtype, carrier, wide, mlir_dtype, tile_size, tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        cross_carrier_rank1_kernel(dtype, tile_size),
        tmp_path,
        mlir_filename=f"rank1_cross_pipeline_{mlir_dtype}.mlir",
        expected_tokens=(
            f"!suvm.tile_view<{carrier}x{mlir_dtype}>",
            f"!suvm.tile<{wide}x{mlir_dtype}>",
            "scf.if",
        ),
        opt_args=STRICT_MLIR_OPT_ARGS,
    )
    assert f"!suvm.tile_view<{wide}x{mlir_dtype}>" not in src
    assert src.count("scf.if") >= 2
    assert src.count("suvm.tile.store") >= 3


@pytest.mark.parametrize(
    ("factory", "filename"),
    [
        (non_unit_coefficient_scalar_fallback_kernel, "tiles_non_unit_coefficient_scalar_fallback_suvm.mlir"),
        (multi_axis_index_scalar_fallback_kernel, "tiles_multi_axis_index_scalar_fallback_suvm.mlir"),
        (transposed_access_scalar_fallback_kernel, "tiles_transposed_access_scalar_fallback_suvm.mlir"),
    ],
)
def test_unplannable_tiles_fall_back_to_scalar_pick_set(factory, filename, tmp_path):
    _validate_scalar_pick_set_fallback(factory(), tmp_path, filename)


@pytest.mark.parametrize(("dtype", "tile", "alpha"), [(T.bfloat16, "8x32xbf16", 1.0), (T.float32, "4x32xf32", 0.5)])
def test_b08_dynamic_column_reuses_physical_tiles(dtype, tile, alpha, tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        b08_dynamic_column_kernel(dtype, alpha=alpha),
        tmp_path,
        expected_tokens=(f"!suvm.tile<{tile}>", "arith.addf"),
        opt_args=STRICT_MLIR_OPT_ARGS,
    )
    before, loop = src.split("iter_args(", 1)
    body, after = loop.split("scf.yield ", 1)
    result = before.splitlines()[-1].split(" = ", 1)[0].strip()
    updated = next(line for line in body.splitlines() if "suvm.tile.set" in line).split(" = ", 1)[0].strip()
    assert after.startswith(f"{updated} :")
    assert before.count("suvm.tile.load") == 2
    assert body.count("suvm.tile.pick") == 2
    assert ("arith.mulf" in body) == (alpha != 1.0)
    assert "suvm.tile.load" not in body
    assert "suvm.tile.store" not in body
    assert "suvm.sync" not in body
    store = f"suvm.tile.store {result},"
    assert after.count("suvm.tile.store") == 1
    assert after.index(store) < after.index("suvm.sync vector,rsram")


@pytest.mark.parametrize(
    "options",
    [
        pytest.param({"rows": 7}, id="partial-tile"),
        pytest.param({"aliased": True}, id="aliased-buffers"),
        pytest.param({"extra_store": True}, id="additional-store"),
    ],
)
def test_b08_dynamic_column_keeps_scalar_fallback(options, tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        b08_dynamic_column_kernel(T.bfloat16, **options),
        tmp_path,
        expected_tokens=("suvm.tile.pick", "suvm.tile.set", "suvm.tile.store"),
        opt_args=STRICT_MLIR_OPT_ARGS,
    )
    assert "iter_args(" not in src


@pytest.mark.parametrize(("dtype", "stride"), [(T.bfloat16, 8), (T.float32, 4)])
@pytest.mark.parametrize("accumulate", [False, True], ids=["assign", "accumulate"])
def test_independent_tile_rows_keep_scalar_sync_without_reuse(dtype, stride, accumulate, tmp_path):
    device_mod = lower_sunmmio_kernel_to_device_tir(independent_tile_rows_kernel(dtype, stride, accumulate))
    assert "tile.scalar_reuse" not in device_mod.script()
    src = codegen_sunmmio_suvm_mlir(
        device_mod,
        expected_tokens=("suvm.tile.pick", "suvm.tile.set", "suvm.copy_async"),
    )
    validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=STRICT_MLIR_OPT_ARGS)
    # Scalar RSRAM stores read and rewrite a tile. Keep the backedge wait
    # even for strided rows, without adding a second wait before DMA.
    body, after = src.rsplit("scf.for ", 1)[1].split("}", 1)
    assert "iter_args(" not in body
    assert body.count("suvm.sync") == 1
    assert body.index("suvm.tile.store") < body.index("suvm.sync vector,rsram")
    assert "suvm.sync" not in after.split("suvm.copy_async", 1)[0]


@target("Sunmmio")
def _matrix_bias(dtype, by_column, size=None, manual=None):
    shape = (64, 64)
    vector = (512 if dtype == T.bfloat16 else 256,)
    p = T.placement.replicated()
    zz = make_zz_layout(shape)

    @T.prim_func
    def main(
        X: T.MeshTensor(shape, p, dtype, layout=zz),
        V: T.MeshTensor(vector, p, dtype),
        Y: T.MeshTensor(shape, p, dtype, layout=zz),
    ):
        with T.Kernel(T.mesh_ncores()):
            x = T.alloc_shared(shape, dtype)
            v = T.alloc_shared(vector, dtype)
            y = T.alloc_shared(shape, dtype)
            if manual is not None:
                T.annotate_tileview({v: ([manual], [-1])})
            T.copy(X, x)
            T.copy(V, v)
            for i, j in T.Tiles(shape, parallel=True, tile_size=size):
                if by_column:
                    y[i, j] = x[i, j] + v[j]
                else:
                    y[i, j] = x[i, j] + v[i]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("dtype,extent", [(T.bfloat16, 32), (T.float32, 32), (T.float32, 16)])
def test_projected_manual_view_can_require_a_larger_matrix_tile(dtype, extent, tmp_path):
    inferred = tilelang.lower(_matrix_bias(dtype, False, manual=extent), target="sunmmio").kernel_source
    explicit = tilelang.lower(_matrix_bias(dtype, False, (extent, 32), extent), target="sunmmio").kernel_source
    assert inferred == explicit
    assert f"!suvm.tile<{extent}x32x" in inferred
    validate_suvm_mlir_with_npuir_opt(inferred, tmp_path, opt_args=STRICT_MLIR_OPT_ARGS)
    with pytest.raises(tvm.error.InternalError, match="Cannot realize T.Tiles tile_size"):
        tilelang.lower(_matrix_bias(dtype, False, (8, 32), extent), target="sunmmio")


def test_projected_column_view_keeps_default_budget():
    src = tilelang.lower(_matrix_bias(T.float32, True, manual=32), target="sunmmio").kernel_source
    assert "!suvm.tile<8x32xf32>" in src


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("dtype", [T.bfloat16, T.float32])
@pytest.mark.parametrize("by_column", [False, True])
def test_narrow_tile_broadcast_keeps_logical_row_pitch(tmp_path, dtype, by_column):
    import numpy as np

    sunsim = pytest.importorskip("sunsim")
    dt = pytest.importorskip("ml_dtypes").bfloat16 if dtype == T.bfloat16 else np.float32
    kernel = tilelang.compile(_matrix_bias(dtype, by_column, (4, 4)), target="sunmmio", execution_backend="sunmmio_sunsim")
    x = (np.arange(4096).reshape(64, 64) % 91 - 45).astype(dt)
    v = np.zeros(1024 // x.itemsize, dtype=dt)
    v[:64] = np.arange(1, 65)
    zz = sunsim.layout.blockwise(dims=(0, 1))
    y = sunsim.Output(x.shape, dt, layout=zz)
    result = kernel(sunsim.Input(x, layout=zz), sunsim.Input(v, layout=sunsim.layout.row_major()), y, working_dir=tmp_path, timeout=90)
    assert result.exit_code == 0
    bias = v[:64].astype(np.float32)
    np.testing.assert_array_equal(np.asarray(y.data).astype(np.float32), x.astype(np.float32) + (bias if by_column else bias[:, None]))


@pytest.mark.parametrize("width,columns", [(8, 64), (16, 64), (16, 55), (32, 64)])
def test_swapped_rank_reduction_keeps_interior_loop(width, columns, tmp_path):
    shape = (64, 64)
    p = T.placement.replicated()
    zz = make_zz_layout(shape)

    @T.prim_func
    def main(X: T.MeshTensor(shape, p, T.bfloat16, layout=zz), Y: T.MeshTensor(shape, p, T.bfloat16, layout=zz)):
        with T.Kernel(T.mesh_ncores()):
            a = T.alloc_shared(shape, T.bfloat16)
            c = T.alloc_shared(shape, T.bfloat16)
            T.copy(X, a)
            T.clear(c)
            for j, i in T.Tiles((columns, 64), parallel=True, tile_size=(width, 1)):
                c[i, j] = a[i, j] + a[i, j]
            T.copy(c, Y)

    src = tilelang.lower(main, target="sunmmio").kernel_source
    assert "suvm.tile.addf" in src
    validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=STRICT_MLIR_OPT_ARGS)


if __name__ == "__main__":
    tilelang.testing.main()
