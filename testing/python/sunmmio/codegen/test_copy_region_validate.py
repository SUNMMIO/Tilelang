import os

import pytest

import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.engine.lower import lower
from tilelang.layout import CuteLayout, make_aligned_row_major, make_mx_row_major_layout, make_mxzz_layout, make_row_major, make_zz_layout
from tilelang.utils import target as target_utils

from testing.python.sunmmio.common.codegen_validation import (
    codegen_sunmmio_suvm_mlir,
    lower_sunmmio_kernel_to_device_tir,
    validate_sunmmio_codegen_with_npuir_opt,
    validate_suvm_mlir_with_npuir_opt,
)
from testing.python.sunmmio.common.compile_pipeline import target


tilelang.env.disable_cache()
os.environ.setdefault("SUNMMIO_TEST_PRINT", "0")

DTYPE = "bfloat16"
LOOSE_OPT_ARGS = ("--verify-each",)
_SUMMA_COPY_SHAPES = (
    (256, 128, 128),
    (128, 128, 128),
    (256, 256, 128),
    (256, 256, 256),
)


@target("Sunmmio")
def zz_major_sub_block_copy_kernel():
    shape = (128, 128)
    placement = T.placement.replicated()
    global_layout = make_zz_layout(shape, axes=[0, 1], block_shape=(32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, placement, DTYPE, layout=global_layout),  # type: ignore
    ):
        with T.Kernel():
            A_shared = T.alloc_shared(shape, DTYPE, scope="shared.rsram")
            T.annotate_layout({A_shared: global_layout})
            T.copy(A[0:8, 0:32], A_shared[0:8, 0:32])

    return main


@target("Sunmmio")
def zz_non_major_sub_block_copy_kernel():
    shape = (128, 128)
    placement = T.placement.replicated()
    global_layout = make_zz_layout(shape, axes=[0, 1], block_shape=(32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, placement, DTYPE, layout=global_layout),  # type: ignore
    ):
        with T.Kernel():
            A_shared = T.alloc_shared(shape, DTYPE, scope="shared.rsram")
            T.annotate_layout({A_shared: global_layout})
            T.copy(A[0:32, 0:8], A_shared[0:32, 0:8])

    return main


@target("Sunmmio")
def zz_both_dims_sub_block_copy_kernel():
    shape = (128, 128)
    placement = T.placement.replicated()
    global_layout = make_zz_layout(shape, axes=[0, 1], block_shape=(32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, placement, DTYPE, layout=global_layout),  # type: ignore
    ):
        with T.Kernel():
            A_shared = T.alloc_shared(shape, DTYPE, scope="shared.rsram")
            T.annotate_layout({A_shared: global_layout})
            T.copy(A[0:8, 0:8], A_shared[0:8, 0:8])

    return main


@target("Sunmmio")
def zz_major_sub_block_multi_block_copy_kernel():
    shape = (128, 128)
    placement = T.placement.replicated()
    global_layout = make_zz_layout(shape, axes=[0, 1], block_shape=(32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, placement, DTYPE, layout=global_layout),  # type: ignore
    ):
        with T.Kernel():
            A_shared = T.alloc_shared(shape, DTYPE, scope="shared.rsram")
            T.annotate_layout({A_shared: global_layout})
            T.copy(A[0:8, 0:64], A_shared[0:8, 0:64])

    return main


@target("Sunmmio")
def zz_fully_coalesced_full_block_copy_kernel():
    shape = (64, 32)
    region_shape = (32, 32)
    placement = T.placement.replicated()
    global_layout = make_zz_layout(shape, axes=[0, 1], block_shape=(32, 32))
    shared_layout = make_row_major(region_shape)

    @T.prim_func
    def main(
        B: T.MeshTensor(shape, placement, DTYPE, layout=global_layout),  # type: ignore
    ):
        with T.Kernel():
            B_shared = T.alloc_shared(region_shape, DTYPE, scope="shared.rsram")
            T.annotate_layout({B_shared: shared_layout})
            for bk in T.serial(2):
                T.copy(B[bk * 32, 0], B_shared)

    return main


@target("Sunmmio")
def zz_fully_coalesced_non_major_sub_block_copy_kernel():
    shape = (64, 32)
    placement = T.placement.replicated()
    global_layout = make_zz_layout(shape, axes=[0, 1], block_shape=(32, 32))

    @T.prim_func
    def main(
        B: T.MeshTensor(shape, placement, DTYPE, layout=global_layout),  # type: ignore
    ):
        with T.Kernel():
            B_shared = T.alloc_shared(shape, DTYPE, scope="shared.rsram")
            T.annotate_layout({B_shared: global_layout})
            T.copy(B[0:32, 0:8], B_shared[0:32, 0:8])

    return main


@target("Sunmmio")
def let_bound_mesh_local_shape_copy_kernel():
    global_shape = (256, 256)
    shard_policy = T.placement.full_shard(0, 1)
    tensor_layout = make_zz_layout(global_shape, axes=[0, 1], block_shape=(32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor(global_shape, shard_policy, DTYPE, layout=tensor_layout),  # type: ignore
    ):
        with T.Kernel():
            local_m, local_n = A.local_shape
            A_shared = T.alloc_shared((local_m, local_n), DTYPE)
            T.copy(A, A_shared)

    return main


@target("Sunmmio")
def singleton_dimension_broadcast_kernel():
    src_shape = (1, 32, 32)
    dst_shape = (1, 32, 32)
    src_layout = make_zz_layout(src_shape, axes=[1, 2], block_shape=(32, 32))
    dst_layout = make_zz_layout(dst_shape, axes=[1, 2], block_shape=(32, 32))

    @T.prim_func
    def main():
        with T.Kernel():
            src_shared = T.alloc_shared(src_shape, DTYPE, scope="shared.rsram")
            dst_shared = T.alloc_shared(dst_shape, DTYPE, scope="shared.rsram")
            T.annotate_layout(
                {
                    src_shared: src_layout,
                    dst_shared: dst_layout,
                }
            )
            T.comm.broadcast(src_shared, dst_shared, (0, 0), direction="h")

    return main


@target("Sunmmio")
def singleton_axis_remap_copy_kernel():
    src_shape = (16, 32, 128)
    dst_shape = (2, 8, 128)
    src_layout = make_row_major(src_shape)
    dst_layout = make_row_major(dst_shape)

    @T.prim_func
    def main():
        with T.Kernel():
            src = T.alloc_shared(src_shape, DTYPE, scope="shared.rsram")
            dst = T.alloc_shared(dst_shape, DTYPE, scope="shared.rsram")
            T.annotate_layout({src: src_layout, dst: dst_layout})
            T.copy(src[8:16, 3:4, 0:128], dst[1:2, 0:8, 0:128])

    return main


@target("Sunmmio")
def incompatible_singleton_axis_remap_copy_kernel():
    src_shape = (16, 32, 128)
    dst_shape = (2, 8, 128)
    src_layout = make_row_major(src_shape)
    dst_layout = CuteLayout(
        list(dst_shape),
        list(dst_shape),
        [1, dst_shape[0], dst_shape[0] * dst_shape[1]],
        [1, 1, 1],
    )._inner

    @T.prim_func
    def main():
        with T.Kernel():
            src = T.alloc_shared(src_shape, DTYPE, scope="shared.rsram")
            dst = T.alloc_shared(dst_shape, DTYPE, scope="shared.rsram")
            T.annotate_layout({src: src_layout, dst: dst_layout})
            T.copy(src[8:16, 3:4, 0:128], dst[1:2, 0:8, 0:128])

    return main


@target("Sunmmio")
def misaligned_singleton_axis_remap_copy_kernel(misaligned_operand):
    if misaligned_operand not in ("source", "destination"):
        raise ValueError(f"Unsupported operand: {misaligned_operand}")

    src_shape = (16, 32, 128)
    dst_shape = (2, 16, 128)
    src_layout = make_row_major(src_shape)
    dst_layout = make_row_major(dst_shape)
    src_start = 1 if misaligned_operand == "source" else 8
    dst_start = 1 if misaligned_operand == "destination" else 0
    src_stop = src_start + 8
    dst_stop = dst_start + 8

    @T.prim_func
    def main():
        with T.Kernel():
            src = T.alloc_shared(src_shape, DTYPE, scope="shared.rsram")
            dst = T.alloc_shared(dst_shape, DTYPE, scope="shared.rsram")
            T.annotate_layout({src: src_layout, dst: dst_layout})
            T.copy(
                src[src_start:src_stop, 3:4, 0:128],
                dst[1:2, dst_start:dst_stop, 0:128],
            )

    return main


@target("Sunmmio")
def summa_output_copy_kernel(
    M=128,
    N=128,
    K=128,
    block_M=32,
    block_N=32,
    dtype="float16",
    accum_dtype="float32",
):
    shard_policy = T.placement.full_shard(0, 1)
    A_shape = (M, K)
    B_shape = (K, N)
    C_shape = (M, N)
    A_layout = make_zz_layout(A_shape, axes=[0, 1], block_shape=(32, 32))
    B_layout = make_zz_layout(B_shape, axes=[0, 1], block_shape=(32, 32))
    C_layout = make_zz_layout(C_shape, axes=[0, 1], block_shape=(32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor(A_shape, shard_policy, dtype, layout=A_layout),  # type: ignore
        B: T.MeshTensor(B_shape, shard_policy, dtype, layout=B_layout),  # type: ignore
        C: T.MeshTensor(C_shape, shard_policy, accum_dtype, layout=C_layout),  # type: ignore
    ):
        with T.Kernel():
            sharded_M, _ = A.local_shape
            _, sharded_N = B.local_shape
            C_local = T.alloc_shared((block_M, block_N), accum_dtype)

            for bx in T.serial(T.ceildiv(sharded_M, block_M)):
                for by in T.serial(T.ceildiv(sharded_N, block_N)):
                    T.copy(C_local, C[bx * block_M, by * block_N])

    return main


def _validate_copy_codegen(kernel, tmp_path, mlir_filename, tile_shape, element_type="bf16"):
    src = validate_sunmmio_codegen_with_npuir_opt(
        kernel,
        tmp_path,
        mlir_filename=mlir_filename,
        expected_tokens=("suvm.copy_async", "suvm.get_partitioned_tile_view"),
        opt_args=LOOSE_OPT_ARGS,
    )
    assert f"!suvm.tile_view<{tile_shape}x{element_type}>" in src
    return src


def test_zz_major_sub_block_copy_passes(tmp_path):
    _validate_copy_codegen(
        zz_major_sub_block_copy_kernel(),
        tmp_path,
        "zz_major_sub_block_copy.mlir",
        "8x32",
    )


def test_zz_non_major_sub_block_copy_lowers_in_compact_mode():
    lowered = lower_sunmmio_kernel_to_device_tir(zz_non_major_sub_block_copy_kernel())

    assert lowered.get_global_vars()


def test_zz_both_dims_sub_block_copy_lowers_in_compact_mode():
    lowered = lower_sunmmio_kernel_to_device_tir(zz_both_dims_sub_block_copy_kernel())

    assert lowered.get_global_vars()


def test_zz_major_sub_block_multi_block_copy_passes(tmp_path):
    _validate_copy_codegen(
        zz_major_sub_block_multi_block_copy_kernel(),
        tmp_path,
        "zz_major_sub_block_multi_block_copy.mlir",
        "8x64",
    )


def test_zz_fully_coalesced_full_block_copy_passes(tmp_path):
    _validate_copy_codegen(
        zz_fully_coalesced_full_block_copy_kernel(),
        tmp_path,
        "zz_fully_coalesced_full_block_copy.mlir",
        "32x32",
    )


def test_zz_fully_coalesced_non_major_sub_block_copy_lowers_in_compact_mode():
    lowered = lower_sunmmio_kernel_to_device_tir(zz_fully_coalesced_non_major_sub_block_copy_kernel())

    assert lowered.get_global_vars()


def test_let_bound_mesh_local_shape_copy_codegen_passes(tmp_path):
    src = _validate_copy_codegen(
        let_bound_mesh_local_shape_copy_kernel(),
        tmp_path,
        "let_bound_mesh_local_shape_copy.mlir",
        "64x64",
    )

    assert "sunmmio.fake" not in src
    assert src.count("suvm.copy_async") == 1
    assert src.count("suvm.get_partitioned_tile_view") == 2


def test_singleton_dimension_broadcast_codegen_passes(tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        singleton_dimension_broadcast_kernel(),
        tmp_path,
        mlir_filename="singleton_dimension_broadcast.mlir",
        expected_tokens=(
            "suvm.get_partitioned_tile_view",
            "suvm.mcast.config",
            "suvm.sync",
        ),
        opt_args=LOOSE_OPT_ARGS,
    )
    assert "!suvm.tile_view<32x32xbf16>" in src
    assert "tiled_dims = [1, 2]" in src
    assert src.count("suvm.mcast.config") >= 1
    assert "sunmmio.fake" not in src


def test_singleton_axis_remap_copy_uses_strided_odma1(tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        singleton_axis_remap_copy_kernel(),
        tmp_path,
        mlir_filename="rsram_strided_dma_copy.mlir",
        expected_tokens=(
            "suvm.copy_async",
            "!suvm.tile_view<128x8xbf16>",
            "odma1",
        ),
        opt_args=("--verify-each", "-suvm-device-validate"),
    )

    assert "tiled_dims = [2, 0]" in src or "tiled_dims = array<i64: 2, 0>" in src
    assert "tiled_dims = [2, 1]" in src or "tiled_dims = array<i64: 2, 1>" in src
    assert src.count("suvm.copy_async") == 1
    assert "suvm.tile.load" not in src
    assert "suvm.tile.store" not in src


def test_incompatible_singleton_axis_remap_is_rejected_before_dma_lowering():
    with pytest.raises(Exception, match="Unsupported RSRAM-to-RSRAM copy"):
        lower_sunmmio_kernel_to_device_tir(incompatible_singleton_axis_remap_copy_kernel())


@pytest.mark.parametrize("misaligned_operand", ("source", "destination"))
def test_misaligned_singleton_axis_remap_is_rejected_before_dma_lowering(misaligned_operand):
    previous = target_utils.ENABLE_SUNMMIO_REGION_VALIDATION
    target_utils.set_sunmmio_region_validation(False)
    try:
        with pytest.raises(Exception, match="Unsupported RSRAM-to-RSRAM copy"):
            lower_sunmmio_kernel_to_device_tir(misaligned_singleton_axis_remap_copy_kernel(misaligned_operand))
    finally:
        target_utils.set_sunmmio_region_validation(previous)


@pytest.mark.parametrize("M,N,K", _SUMMA_COPY_SHAPES)
def test_summa_output_copy_codegen_passes(tmp_path, M, N, K):
    src = _validate_copy_codegen(
        summa_output_copy_kernel(M=M, N=N, K=K),
        tmp_path,
        f"summa_output_copy_m{M}_n{N}_k{K}.mlir",
        "32x32",
        element_type="f32",
    )
    assert "sunmmio.fake" not in src
    assert src.count("suvm.copy_async") >= 1


@target("sunmmio")
def mx_copy_slot_kernel(
    dtype=T.mxfp8,
    route="rr",
    src_rank=2,
    dst_rank=3,
    extent=(32, 128),
    src_matrix=(32, 128),
    dst_matrix=(32, 128),
    src_min=(0, 0),
    dst_min=(0, 0),
    dynamic_slot=False,
    dst_extent=None,
    row_major=False,
    dynamic_row_stride=None,
):
    src_shape = (2,) * (src_rank - 2) + src_matrix
    dst_shape = (2,) * (dst_rank - 2) + dst_matrix
    dst_extent = extent if dst_extent is None else dst_extent

    def layout(shape):
        if dtype == T.bfloat16:
            return make_zz_layout(shape, axes=[len(shape) - 2, len(shape) - 1], block_shape=(32, 32))
        if row_major:
            return make_mx_row_major_layout(shape, dtype=dtype)
        return make_mxzz_layout(shape, dtype=dtype)

    def region(buffer, shape, start, size, slot):
        buffer = getattr(buffer, "buffer", buffer)
        mins = [slot] * (len(shape) - 2) + list(start)
        extents = [1] * (len(shape) - 2) + list(size)
        return tvm.tir.BufferRegion(buffer, [tvm.ir.Range.from_min_extent(m, e) for m, e in zip(mins, extents)])

    def copy_region(a, b, slot):
        start = src_min if dynamic_row_stride is None else (slot * dynamic_row_stride, 0)
        return T.copy(region(a, src_shape, start, extent, slot), region(b, dst_shape, dst_min, dst_extent, slot))

    @T.prim_func
    def main(
        G: T.MeshTensor(src_shape, T.placement.replicated(), dtype, layout=layout(src_shape)),
        H: T.MeshTensor(dst_shape, T.placement.replicated(), dtype, layout=layout(dst_shape)),
        slot: T.int32,
    ):
        with T.Kernel():
            A = T.alloc_shared(src_shape, dtype, scope="shared.rsram")
            B = T.alloc_shared(dst_shape, dtype, scope="shared.rsram")
            T.annotate_layout({A: layout(src_shape), B: layout(dst_shape)})
            if route == "gr":
                copy_region(G, B, slot if dynamic_slot else 1)
            elif route == "rg":
                copy_region(A, H, slot if dynamic_slot else 1)
            else:
                copy_region(A, B, slot if dynamic_slot else 1)

    return main


def _production_copy_artifact(kernel, pass_configs=None):
    with tvm.transform.PassContext(opt_level=3, config=pass_configs or {}):
        return lower(kernel, target="sunmmio")


def _calls_named(mod, name):
    calls = []

    def visit(node):
        if isinstance(node, tvm.tir.Call) and isinstance(node.op, tvm.ir.Op) and node.op.name == name:
            calls.append(node)

    for func in mod.functions.values():
        tvm.tir.stmt_functor.post_order_visit(func.body, visit)
    return calls


@target("Sunmmio")
def whole_dram_rsram_singleton_kernel(direction, cout, cin, width, *, retain_cin=False, fixed_zz=False):
    shape = (cout, cin, width, 1, 1)
    placement = T.placement.col_shard(1)

    @T.prim_func
    def kernel(Weight: T.MeshTensor(shape, placement, T.bfloat16, layout=make_row_major(shape))):
        with T.Kernel(T.mesh_ncores()):
            if retain_cin:
                local_shape = (cout, Weight.local_shape[1], width)
            else:
                local_shape = (cout, width)
            weights = T.alloc_shared(local_shape, T.bfloat16, scope="shared.rsram")
            if fixed_zz:
                T.annotate_layout({weights: make_zz_layout(local_shape)})
            if direction == "load":
                T.copy(Weight, weights)
            else:
                T.copy(weights, Weight)

    return kernel


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize(
    "case,cin",
    [
        ("free", 4),
        ("free", 5),
        ("free", 128),
        ("whole_zz", 4),
        ("partial_zz", 4),
    ],
    ids=["free_2d", "free_3d_uneven", "free_3d", "fixed_whole_zz", "fixed_partial_zz"],
)
def test_whole_dram_rsram_singleton_copy(monkeypatch, tmp_path, strict, direction, case, cin):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", strict)
    retain_cin = cin > 4
    aligned_zz = case == "whole_zz"
    cout, width = (64, 64) if aligned_zz else (512, 3)
    kernel = whole_dram_rsram_singleton_kernel(direction, cout, cin, width, retain_cin=retain_cin, fixed_zz=case != "free")
    artifact = _production_copy_artifact(kernel)
    source = artifact.kernel_source
    dma = [line for line in source.splitlines() if "suvm.copy_async" in line]
    assert len(dma) == 1
    tile_shape = f"{cout}x{(cin + 3) // 4}x{width}" if retain_cin else f"{cout}x{width}"
    assert dma[0].count(f"!suvm.tile_view<{tile_shape}xbf16>") == 2
    assert "unit = odma0" in dma[0]

    if case == "free":
        assert "_layout_stage" not in artifact.device_mod.script()
        assert "suvm.transform_layout_async" not in source
        assert "suvm.tile.set" not in source
    else:
        assert f"#suvm.layout<({cout}, {width}), ({width}, 1)>" in source
        assert "_layout_stage" in artifact.device_mod.script()
        if aligned_zz:
            assert "suvm.transform_layout_async" in source
            assert "unit = odma1" in source
        else:
            assert "suvm.transform_layout_async" not in source
            assert "suvm.tile.pick" in source and "suvm.tile.set" in source
            stores = []
            for func in artifact.device_mod.functions.values():
                tvm.tir.stmt_functor.post_order_visit(
                    func.body, lambda node: stores.append(node) if isinstance(node, tvm.tir.BufferStore) else None
                )
            assert len(stores) == 1
            assert len({axis.name for axis in stores[0].indices}) == 2
            if direction == "load":
                assert source.index("suvm.copy_async") < source.index("suvm.sync odma0") < source.index("suvm.tile.pick")
            else:
                assert source.index("suvm.tile.set") < source.index("suvm.sync vector") < source.index("suvm.copy_async")
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("strict", [False, True])
def test_whole_singleton_dma_rejects_dropping_mesh_axis(monkeypatch, strict):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", strict)
    kernel = whole_dram_rsram_singleton_kernel("load", 512, 8, 3)
    with pytest.raises(tvm.error.InternalError, match="requires matching effective region shapes"):
        _production_copy_artifact(kernel)


@pytest.mark.parametrize("strict", [False, True])
def test_whole_singleton_dma_rejects_partial_zz_without_a_legal_staging_tile(monkeypatch, strict):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", strict)
    kernel = whole_dram_rsram_singleton_kernel("load", 512, 5, 3, retain_cin=True, fixed_zz=True)
    with pytest.raises(tvm.error.InternalError, match="compact staging plane does not meet RSRAM vector alignment"):
        _production_copy_artifact(kernel)


@target("Sunmmio")
def whole_singleton_view_kernel(leading_stride, elem_offset, direction):
    storage_shape = (512, 64)
    storage_layout = make_row_major(storage_shape)

    @T.prim_func
    def kernel(storage: T.MeshTensor(storage_shape, T.placement.replicated(), T.bfloat16, layout=storage_layout)):
        with T.Kernel(T.mesh_ncores()):
            view = T.decl_buffer((256, 1, 64), T.bfloat16, data=storage.data, strides=(leading_stride, 64, 1), elem_offset=elem_offset)
            local = T.alloc_shared((256, 64), T.bfloat16, scope="shared.rsram")
            T.annotate_layout({local: make_row_major((256, 64))})
            if direction == "load":
                T.copy(view, local)
            else:
                T.copy(local, view)

    return kernel


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize(
    "stride,offset,diagnostic",
    [
        (128, 0, r"requires compact strides for buffer storage\w* at axis 0, got 128, expected 64"),
        (64, 512, r"requires zero elem_offset for buffer storage\w*, got 512"),
    ],
    ids=["stride", "elem_offset"],
)
def test_whole_singleton_dma_rejects_noncompact_buffer_address(monkeypatch, strict, direction, stride, offset, diagnostic):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", strict)
    with pytest.raises(tvm.error.InternalError, match=diagnostic):
        _production_copy_artifact(whole_singleton_view_kernel(stride, offset, direction))


@pytest.mark.parametrize("strict", [False, True])
def test_whole_singleton_dma_keeps_transpose_consumer_layout(monkeypatch, tmp_path, strict):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", strict)
    dram_shape, matrix_shape = (64, 1, 64, 1, 1), (64, 64)

    @target("Sunmmio")
    def make_kernel():
        @T.prim_func
        def kernel(weight: T.MeshTensor(dram_shape, T.placement.replicated(), T.bfloat16, layout=make_row_major(dram_shape))):
            with T.Kernel(T.mesh_ncores()):
                local = T.alloc_shared(matrix_shape, T.bfloat16, scope="shared.rsram")
                transposed = T.alloc_shared(matrix_shape, T.bfloat16, scope="shared.rsram")
                T.annotate_layout({transposed: make_zz_layout(matrix_shape, [0, 1], (32, 32))})
                T.copy(weight, local)
                T.transpose(local, transposed)

        return kernel

    artifact = _production_copy_artifact(make_kernel())
    source = artifact.kernel_source
    assert "suvm.transform_layout_async" in source
    assert "suvm.transpose_async" in source
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("strict", [False, True])
def test_whole_singleton_dma_supports_late_sunmmio_target(monkeypatch, tmp_path, strict):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", strict)
    assert tvm.target.Target.current(allow_none=True) is None

    @T.prim_func
    def kernel(weight: T.Tensor((256, 1, 64), T.bfloat16)):
        with T.Kernel():
            local = T.alloc_shared((256, 64), T.bfloat16, scope="shared.rsram")
            T.annotate_layout({local: make_row_major((256, 64))})
            T.copy(weight, local)

    artifact = _production_copy_artifact(kernel)
    copies = _calls_named(artifact.device_mod, "tl.dma_copy")
    assert len(copies) == 1
    assert tuple(int(x) for x in copies[0].args[0].args[2:]) == (256, 1, 64)
    assert tuple(int(x) for x in copies[0].args[1].args[2:]) == (256, 64)
    source = artifact.kernel_source
    assert "unit = odma0" in source
    assert "suvm.transform_layout_async" not in source
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@target("Sunmmio")
def singleton_copy_consumer_kernel(cin, *, write_back, read_scalar, shared_source=False, conditional=None):
    input_shape = (512, cin, 3, 1, 1)
    output_shape = (512, cin, 3)
    value_shape = (512, 4)
    channel = 0 if cin == 5 else 1
    placement = T.placement.col_shard(1)

    @T.prim_func
    def kernel(
        source: T.MeshTensor(input_shape, placement, T.bfloat16, layout=make_row_major(input_shape)),
        destination: T.MeshTensor(output_shape, placement, T.bfloat16, layout=make_row_major(output_shape)),
        values: T.MeshTensor(value_shape, placement, T.bfloat16, layout=make_row_major(value_shape)),
    ):
        with T.Kernel(T.mesh_ncores()):
            local_shape = (512, source.local_shape[1], 3)
            weights = T.alloc_shared(local_shape, T.bfloat16, scope="shared.rsram")
            T.copy(source, weights)
            if shared_source:
                other = T.alloc_shared(local_shape, T.bfloat16, scope="shared.rsram")
                T.copy(source, other)
                T.copy(other, destination)
            if read_scalar:
                selected = T.alloc_shared((512,), T.bfloat16, scope="shared.rsram")
                for row in T.serial(512):
                    if conditional == "statement":
                        if row < 511:
                            selected[row] = weights[row + 1, channel, 2]
                        else:
                            selected[row] = T.bfloat16(0)
                    elif conditional == "unsafe_expression":
                        selected[row] = T.if_then_else(row < 511, weights[row + 1, channel, 2], T.bfloat16(0))
                    elif conditional == "safe_expression":
                        selected[row] = T.if_then_else(row < 511, weights[row, channel, 2], T.bfloat16(0))
                    else:
                        selected[row] = weights[row, channel, 2]
                T.copy(selected, values)
            if write_back:
                T.copy(weights, destination)

    return kernel


@pytest.mark.parametrize("strict", [False, True])
def test_singleton_dma_keeps_nd_with_same_rank_writeback(monkeypatch, tmp_path, strict):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", strict)
    kernel = singleton_copy_consumer_kernel(5, write_back=True, read_scalar=False)
    source = _production_copy_artifact(kernel).kernel_source
    copies = [line for line in source.splitlines() if "suvm.copy_async" in line]
    assert len(copies) == 2
    assert all("unit = odma0" in line and line.count("!suvm.tile_view<512x2x3xbf16>") == 2 for line in copies)
    assert "suvm.transform_layout_async" not in source
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("cin,write_back", [(5, False), (8, True)])
def test_scalar_consumer_reads_compact_singleton_dma_buffer(monkeypatch, tmp_path, strict, cin, write_back):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", strict)
    kernel = singleton_copy_consumer_kernel(cin, write_back=write_back, read_scalar=True)
    artifact = _production_copy_artifact(kernel)
    source = artifact.kernel_source
    copies = [line for line in source.splitlines() if "suvm.copy_async" in line]
    weight_copies = [line for line in copies if "!suvm.tile_view<3072xbf16>" in line]
    assert len(copies) == 2 + int(write_back)
    assert len(weight_copies) == 1 + int(write_back)
    assert all("unit = odma0" in line and line.count("!suvm.tile_view<3072xbf16>") == 2 for line in weight_copies)
    assert "suvm.transform_layout_async" not in source
    pick = next(line for line in source.splitlines() if "suvm.tile.pick" in line)
    assert "!suvm.tile<32xbf16>" in pick
    assert source.index(weight_copies[0]) < source.index("suvm.sync odma0") < source.index(pick)
    assert "512x2x3" not in source
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


def test_compact_scalar_read_keeps_legal_trailing_tiles(monkeypatch, tmp_path):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", False)
    kernel = singleton_copy_consumer_kernel(128, write_back=False, read_scalar=True)
    source = _production_copy_artifact(kernel).kernel_source
    assert "!suvm.tile_view<512x32x3xbf16>" in source
    assert "suvm.tile.pick" in source
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


def test_compact_scalar_read_leaves_shared_dram_descriptor_alone(monkeypatch):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", False)
    kernel = singleton_copy_consumer_kernel(5, write_back=False, read_scalar=True, shared_source=True)
    with pytest.raises(tvm.error.InternalError, match="cannot infer a legal tile.pick view.*buffer=weights"):
        _production_copy_artifact(kernel)


@pytest.mark.parametrize("strict", [False, True])
def test_compact_scalar_read_rejects_expression_only_bounds(monkeypatch, strict):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", strict)
    kernel = singleton_copy_consumer_kernel(8, write_back=False, read_scalar=True, conditional="unsafe_expression")
    with pytest.raises(tvm.error.InternalError, match="cannot infer a legal tile.pick view.*buffer=weights"):
        _production_copy_artifact(kernel)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("conditional", ["statement", "safe_expression"])
def test_compact_scalar_read_accepts_valid_conditional_access(monkeypatch, tmp_path, strict, conditional):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", strict)
    kernel = singleton_copy_consumer_kernel(8, write_back=False, read_scalar=True, conditional=conditional)
    source = _production_copy_artifact(kernel).kernel_source
    pick = next(line for line in source.splitlines() if "suvm.tile.pick" in line)
    assert "!suvm.tile<32xbf16>" in pick
    if conditional == "statement":
        true_branch = source.split("scf.if", 1)[1].split("} else {", 1)[0]
        loaded_tile = pick.split("suvm.tile.pick ", 1)[1].split("[", 1)[0]
        assert f"{loaded_tile} = suvm.tile.load" in true_branch
        assert pick in true_branch
    else:
        assert "arith.select" in source
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("strict", [True, False])
@target("Sunmmio")
def test_all_unit_dma_round_trip(monkeypatch, tmp_path, strict):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", strict)
    layout = make_aligned_row_major((1, 1), T.bfloat16, align_bytes=1024)
    local_layout = make_aligned_row_major((1,), T.bfloat16, align_bytes=1024)
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor((1, 1), placement, T.bfloat16, layout=layout),
        B: T.MeshTensor((1, 1), placement, T.bfloat16, layout=layout),
    ):
        with T.Kernel():
            local = T.alloc_shared((1,), T.bfloat16, scope="shared.rsram")
            T.annotate_layout({local: local_layout})
            T.copy(A, local)
            T.copy(local, B)

    source = _production_copy_artifact(main).kernel_source
    copies = [line for line in source.splitlines() if "suvm.copy_async" in line]
    assert len(copies) == 2
    assert all(line.count("!suvm.tile_view<512xbf16>") == 2 for line in copies)
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@target("Sunmmio")
def aligned_singleton_copy_control(direction, row_offset):
    dram_shape = (1, 2 + row_offset, 500)
    rsram_shape = (2, 500)
    dram_layout = make_aligned_row_major(dram_shape, T.bfloat16, align_bytes=1024)
    rsram_layout = make_aligned_row_major(rsram_shape, T.bfloat16, align_bytes=1024)

    @T.prim_func
    def kernel(Weight: T.MeshTensor(dram_shape, T.placement.replicated(), T.bfloat16, layout=dram_layout)):
        with T.Kernel():
            weights = T.alloc_shared(rsram_shape, T.bfloat16, scope="shared.rsram")
            T.annotate_layout({weights: rsram_layout})
            if row_offset:
                if direction == "load":
                    T.copy(Weight[:, row_offset:, :], weights)
                else:
                    T.copy(weights, Weight[:, row_offset:, :])
            elif direction == "load":
                T.copy(Weight, weights)
            else:
                T.copy(weights, Weight)

    return kernel


@pytest.mark.parametrize("direction", ["load", "store"])
@pytest.mark.parametrize("row_offset", [0, 1], ids=["padded_whole", "padded_offset"])
def test_singleton_copy_preserves_aligned_row_carrier(monkeypatch, tmp_path, direction, row_offset):
    monkeypatch.setattr(target_utils, "ENABLE_SUNMMIO_REGION_VALIDATION", False)
    artifact = _production_copy_artifact(aligned_singleton_copy_control(direction, row_offset))
    source = artifact.kernel_source
    assert "suvm.copy_async" in source
    tile = "512" if row_offset else "2x512"
    assert f"!suvm.tile_view<{tile}xbf16>" in source
    assert "suvm.transform_layout_async" not in source
    assert "_layout_stage" not in artifact.device_mod.script()
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("dtype", [T.bfloat16, T.mxfp8, T.mxfp4])
@pytest.mark.parametrize("route", ["rr", "gr", "rg"])
@pytest.mark.parametrize("src_rank,dst_rank", [(2, 2), (2, 3), (3, 2), (3, 3), (4, 2), (2, 4)])
def test_copy_matrix_slots_production_pipeline(tmp_path, dtype, route, src_rank, dst_rank):
    # Retain multi-block-height BF16 coverage alongside the dedicated
    # size-one block-grid regression below.
    matrix = (64, 128) if dtype == T.bfloat16 else (32, 128)
    artifact = _production_copy_artifact(
        mx_copy_slot_kernel(
            dtype,
            route,
            src_rank,
            dst_rank,
            src_matrix=matrix,
            dst_matrix=matrix,
        )
    )
    source = artifact.kernel_source
    if dtype != T.bfloat16 or route != "rr" or src_rank != dst_rank:
        copies = _calls_named(artifact.device_mod, "tl.dma_copy")
        assert len(copies) == 1
        transforms = _calls_named(artifact.device_mod, "tl.sunmmio_layout_transform")
        original_endpoints = []
        for transfer in copies + transforms:
            for region_arg in transfer.args[:2]:
                load = region_arg.args[0]
                rank = len(load.indices)
                assert [int(x) for x in region_arg.args[2:]] == [1] * (rank - 2) + [32, 128]
                is_stage = load.buffer.name.endswith("_layout_stage")
                assert [int(x) for x in load.indices] == [0 if is_stage else 1] * (rank - 2) + [0, 0]
                if not is_stage:
                    original_endpoints.append(rank)
        assert sorted(original_endpoints) == sorted([src_rank, dst_rank])
        if dtype != T.bfloat16:
            assert not transforms
            assert "_layout_stage" not in artifact.device_mod.script()
        assert "suvm.tile.load" not in source
        expected_unit = "odma1" if route == "rr" else "odma0"
        assert f"unit = {expected_unit}" in source
        assert f"suvm.sync {expected_unit}" in source
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("route", ["gr", "rg", "rr"])
@pytest.mark.parametrize("rank", [3, 4])
@pytest.mark.parametrize("dynamic_slot", [False, True])
def test_bf16_zz_slot_copy_ignores_unit_mode_strides(tmp_path, route, rank, dynamic_slot):
    artifact = _production_copy_artifact(
        mx_copy_slot_kernel(
            dtype=T.bfloat16,
            route=route,
            src_rank=rank,
            dst_rank=rank,
            dynamic_slot=dynamic_slot,
        )
    )
    assert not _calls_named(artifact.device_mod, "tl.sunmmio_layout_transform")
    assert "_layout_stage" not in artifact.device_mod.script()
    if route != "rr":
        copies = _calls_named(artifact.device_mod, "tl.dma_copy")
        assert len(copies) == 1
        for region in copies[0].args[:2]:
            indices = region.args[0].indices
            assert [int(x) for x in region.args[2:]] == [1] * (rank - 2) + [32, 128]
            assert [int(x) for x in indices[-2:]] == [0, 0]
            for index in indices[:-2]:
                if dynamic_slot:
                    if isinstance(index, tvm.tir.Cast):
                        index = index.value
                    assert isinstance(index, tvm.tir.Var) and index.name == "slot"
                else:
                    assert int(index) == 1
        assert "suvm.tile.load" not in artifact.kernel_source
    validate_suvm_mlir_with_npuir_opt(artifact.kernel_source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("dtype", [T.bfloat16, T.mxfp8, T.mxfp4])
@pytest.mark.parametrize("reverse", [False, True])
def test_copy_matrix_slots_with_different_parent_strides(tmp_path, dtype, reverse):
    # Two block rows: the larger parent has a different block-row stride.
    ranks = (3, 2) if reverse else (2, 3)
    matrices = ((128, 256), (64, 128)) if reverse else ((64, 128), (128, 256))
    mins = ((64, 128), (0, 0)) if reverse else ((0, 0), (64, 128))
    artifact = _production_copy_artifact(
        mx_copy_slot_kernel(
            dtype,
            "rr",
            *ranks,
            extent=(64, 128),
            src_matrix=matrices[0],
            dst_matrix=matrices[1],
            src_min=mins[0],
            dst_min=mins[1],
            dynamic_slot=True,
        )
    )
    copies = _calls_named(artifact.device_mod, "tl.dma_copy")
    assert len(copies) == 1
    for arg, start in zip(copies[0].args[:2], mins):
        assert [int(x) for x in arg.args[0].indices[-2:]] == list(start)
    assert "_layout_stage" not in artifact.device_mod.script()
    validate_suvm_mlir_with_npuir_opt(artifact.kernel_source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("dtype", [T.mxfp8, T.mxfp4])
def test_mx_row_major_slot_copy_preserves_full_rows(tmp_path, dtype):
    artifact = _production_copy_artifact(mx_copy_slot_kernel(dtype, "rr", 3, 2, row_major=True))
    assert len(_calls_named(artifact.device_mod, "tl.dma_copy")) == 1
    validate_suvm_mlir_with_npuir_opt(artifact.kernel_source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("dtype", [T.mxfp8, T.mxfp4])
def test_mx_copy_rejects_partial_blocks(dtype):
    with pytest.raises(tvm.error.InternalError, match="requires whole blocks"):
        _production_copy_artifact(mx_copy_slot_kernel(dtype, extent=(16, 128)))


@pytest.mark.parametrize("dtype", [T.bfloat16, T.mxfp8, T.mxfp4])
def test_dma_copy_rejects_same_element_count_with_different_matrix_shape(dtype):
    message = "Unsupported RSRAM-to-RSRAM copy" if dtype == T.bfloat16 else "matching effective region shapes"
    with pytest.raises(tvm.error.InternalError, match=message):
        _production_copy_artifact(mx_copy_slot_kernel(dtype, dst_matrix=(64, 128), dst_extent=(64, 64)))


@pytest.mark.parametrize("dtype", [T.bfloat16, T.mxfp8, T.mxfp4])
@pytest.mark.parametrize("extent,offset", [((32, 128), 16), ((64, 128), 32)])
def test_dma_copy_rejects_truncated_partition_start_in_compact_mode(dtype, extent, offset):
    import tilelang.utils.target as target_utils

    previous = target_utils.ENABLE_SUNMMIO_REGION_VALIDATION
    target_utils.set_sunmmio_region_validation(False)
    try:
        message = "Unsupported RSRAM-to-RSRAM copy" if dtype == T.bfloat16 else "must be provably aligned to region extent"
        with pytest.raises(tvm.error.InternalError, match=message):
            _production_copy_artifact(
                mx_copy_slot_kernel(
                    dtype,
                    extent=extent,
                    src_matrix=extent,
                    dst_matrix=(128, 128),
                    dst_min=(offset, 0),
                )
            )
    finally:
        target_utils.set_sunmmio_region_validation(previous)


@pytest.mark.parametrize("stride", [1, 32])
def test_mx_copy_dynamic_start_requires_exact_partition(tmp_path, stride):
    kernel = mx_copy_slot_kernel(
        T.mxfp8,
        "gr",
        2,
        2,
        src_matrix=(128, 128),
        dynamic_slot=True,
        dynamic_row_stride=stride,
    )
    if stride == 1:
        with pytest.raises(tvm.error.InternalError, match="must be provably aligned"):
            _production_copy_artifact(kernel)
    else:
        artifact = _production_copy_artifact(kernel)
        validate_suvm_mlir_with_npuir_opt(artifact.kernel_source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@target("sunmmio")
def mx_copy_nontrailing_axes_kernel():
    @T.prim_func
    def main():
        with T.Kernel():
            A = T.alloc_shared((32, 2, 128), T.mxfp8, scope="shared.rsram")
            B = T.alloc_shared((32, 128), T.mxfp8, scope="shared.rsram")
            T.annotate_layout(
                {
                    A: make_mxzz_layout((32, 2, 128), axes=[0, 2], dtype=T.mxfp8),
                    B: make_mxzz_layout((32, 128), dtype=T.mxfp8),
                }
            )
            T.copy(A[:, 1, :], B)

    return main


def test_mx_copy_nontrailing_matrix_axes_are_rejected():
    with pytest.raises(tvm.error.InternalError, match="requires trailing matrix axes"):
        _production_copy_artifact(mx_copy_nontrailing_axes_kernel())


@target("sunmmio")
def mx_copy_pipeline_kernel(dtype):
    shape = (4, 32, 128)

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, T.placement.replicated(), dtype, layout=make_mxzz_layout(shape, dtype=dtype)),
        B: T.MeshTensor(shape, T.placement.replicated(), dtype, layout=make_mxzz_layout(shape, dtype=dtype)),
    ):
        with T.Kernel():
            X = T.alloc_shared((32, 128), dtype, scope="shared.rsram")
            Y = T.alloc_shared((32, 128), dtype, scope="shared.rsram")
            T.annotate_layout({X: make_mxzz_layout((32, 128), dtype=dtype), Y: make_mxzz_layout((32, 128), dtype=dtype)})
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A[k, :, :], X)
                T.copy(X, Y)
                T.copy(Y, B[k, :, :])

    return main


@target("sunmmio")
def mx_copy_chain_kernel(dtype):
    shape = (32, 128)

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, T.placement.replicated(), dtype, layout=make_mxzz_layout(shape, dtype=dtype)),
        B: T.MeshTensor(shape, T.placement.replicated(), dtype, layout=make_mxzz_layout(shape, dtype=dtype)),
    ):
        with T.Kernel():
            X = T.alloc_shared(shape, dtype, scope="shared.rsram")
            Y = T.alloc_shared(shape, dtype, scope="shared.rsram")
            T.annotate_layout({X: make_mxzz_layout(shape, dtype=dtype), Y: make_mxzz_layout(shape, dtype=dtype)})
            T.copy(A, X)
            T.copy(X, Y)
            T.copy(Y, B)

    return main


@pytest.mark.parametrize("dtype", [T.mxfp8, T.mxfp4])
def test_mx_copy_waits_before_other_unit_consumes_result(tmp_path, dtype):
    artifact = _production_copy_artifact(mx_copy_chain_kernel(dtype))
    lines = artifact.kernel_source.splitlines()
    transfers = [i for i, line in enumerate(lines) if "suvm.copy_async" in line]
    assert len(transfers) == 3
    assert "unit = odma0" in lines[transfers[0]]
    assert "unit = odma1" in lines[transfers[1]]
    assert "unit = odma0" in lines[transfers[2]]
    for begin, end, unit in [(transfers[0], transfers[1], "odma0"), (transfers[1], transfers[2], "odma1")]:
        assert any("suvm.sync" in line and unit in line for line in lines[begin + 1 : end])
    validate_suvm_mlir_with_npuir_opt(artifact.kernel_source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("dtype", [T.mxfp8, T.mxfp4])
@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_mx_copy_pipeline_keeps_dma_dependencies(tmp_path, dtype, mode):
    artifact = _production_copy_artifact(mx_copy_pipeline_kernel(dtype), {"tl.sunmmio_pipeline_mode": mode})
    source = artifact.kernel_source
    assert "suvm.tile.load" not in source
    assert "suvm.copy_async" in source
    assert "suvm.sync" in source
    validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@target("Sunmmio")
def _mesh_local_row_panel():
    shape = (32, 320 * T.mesh_nrows())

    @T.prim_func
    def main(
        X: T.MeshTensor(shape, T.placement.replicated(), "bfloat16", layout=make_zz_layout(shape)),
        Y: T.MeshTensor(shape, T.placement.replicated(), "bfloat16", layout=make_zz_layout(shape)),
    ):
        with T.Kernel(T.mesh_ncores()) as core:
            tile = T.alloc_shared((32, 320), "bfloat16", scope="shared.rsram")
            start = core // T.mesh_ncols() * 320
            T.copy(X[0:32, start : start + 320], tile)
            T.copy(tile, Y[0:32, 0:320])

    return main


def test_core_row_panel_exact_partition(tmp_path):
    kernel = lower_sunmmio_kernel_to_device_tir(_mesh_local_row_panel())
    src = codegen_sunmmio_suvm_mlir(kernel)
    assert "suvm.get_core_id" in src
    assert "suvm.copy_async" in src
    validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=("--verify-each",))


if __name__ == "__main__":
    tilelang.testing.main()
