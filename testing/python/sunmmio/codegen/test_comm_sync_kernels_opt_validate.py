import os

import pytest
import tilelang
import tilelang.language as T
import tilelang.testing

from testing.python.sunmmio.common.compile_pipeline import target
from testing.python.sunmmio.common.codegen_validation import (
    find_async_op_lines,
    validate_sunmmio_codegen_with_npuir_opt,
    validate_suvm_mlir_with_npuir_opt,
)


tilelang.env.disable_cache()
os.environ.setdefault("SUNMMIO_TEST_PRINT", "0")
# os.environ["SUNMMIO_TEST_LOG_IR"] = "1"

LOOSE_OPT_ARGS = ("--verify-each",)
STRICT_OPT_ARGS = ("--verify-each", "--suvm-to-llvm-pipeline")


@target("Sunmmio")
def comm_broadcast_kernel(M=128, N=128, block_M=32, block_N=32, dtype="bfloat16"):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        B: T.Tensor((M, N), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")
            B_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")

            for bx in T.serial(T.ceildiv(N, block_N)):
                T.copy(A[0, bx * block_N], A_shared)
                T.comm.broadcast(A_shared, B_shared, (0, 0), direction="h")
                T.copy(B_shared, B[0, bx * block_N])

    return main


@target("Sunmmio")
def comm_put_kernel(M=128, N=128, block_M=32, block_N=32, dtype="bfloat16"):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype)):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")
            B_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")

            for bx in T.serial(T.ceildiv(N, block_N)):
                T.copy(A[0, bx * block_N], A_shared)
                T.comm.put(A_shared, B_shared, (1, 2), (2, 3))

    return main


@target("Sunmmio")
def comm_dynamic_pair_put_kernel():
    @T.prim_func
    def main(
        A: T.Tensor((16, 32, 32), "bfloat16"),
        B: T.Tensor((16, 32, 32), "bfloat16"),
    ):
        with T.Kernel() as cid:
            src = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            dst = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            T.copy(A[cid, 0, 0], src)
            T.comm.put(src, dst, cid, (cid // 2) * 2 + 1 - cid % 2)
            T.copy(dst, B[cid, 0, 0])

    return main


@target("Sunmmio")
def comm_dynamic_column_pair_put_kernel():
    @T.prim_func
    def main(
        A: T.Tensor((16, 32, 32), "bfloat16"),
        B: T.Tensor((16, 32, 32), "bfloat16"),
    ):
        with T.Kernel() as cid:
            src = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            dst = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            T.copy(A[cid, 0, 0], src)
            row = cid // 4
            peer = (row // 2 * 2 + 1 - row % 2) * 4 + cid % 4
            T.comm.put(src, dst, cid, peer)
            T.copy(dst, B[cid, 0, 0])

    return main


@target("Sunmmio")
def comm_dynamic_row_ring_put_kernel():
    @T.prim_func
    def main(
        A: T.Tensor((16, 32, 32), "bfloat16"),
        B: T.Tensor((16, 32, 32), "bfloat16"),
    ):
        with T.Kernel() as cid:
            src = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            dst = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            T.copy(A[cid, 0, 0], src)
            row = cid // 4
            next_cid = row * 4 + (cid % 4 + 1) % 4
            T.comm.put(src, dst, cid, next_cid)
            T.copy(dst, B[cid, 0, 0])

    return main


@target("Sunmmio")
def comm_all_gather_kernel(
    *,
    M=128,
    N=128,
    block_M=32,
    block_N=32,
    dtype="bfloat16",
    direction="all",
    axis=None,
):
    @T.prim_func
    def main(A: T.Tensor((M, N), dtype)):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_N), dtype, scope="shared.rsram")
            if axis == 0:
                R_shared = T.alloc_shared((16 * block_M, block_N), dtype, scope="shared.rsram")
            elif axis == -1:
                extent = 4 * block_N if direction in ("h", "horizontal") else 16 * block_N
                R_shared = T.alloc_shared((block_M, extent), dtype, scope="shared.rsram")
            else:
                R_shared = T.alloc_shared((16, block_M, block_N), dtype, scope="shared.rsram")

            for bx in T.serial(T.ceildiv(N, block_N)):
                T.copy(A[0, bx * block_N], A_shared)
                if axis is None:
                    T.comm.all_gather(A_shared, R_shared, direction=direction)
                else:
                    T.comm.all_gather(A_shared, R_shared, direction=direction, axis=axis)

    return main


@target("Sunmmio")
def comm_all_reduce_horizontal_kernel(
    K=2,
    M=32,
    N=32,
    dtype="float32",
    reduce_type="sum",
    clear=True,
):
    @T.prim_func
    def main(
        A: T.Tensor((K, M, N), dtype),
        B: T.Tensor((K, M, N), dtype),
    ):
        with T.Kernel():
            reduce_src = T.alloc_shared((K, M, N), dtype, scope="shared.rsram")
            reduced = T.alloc_shared((K, M, N), dtype, scope="shared.rsram")
            for k in T.serial(K):
                T.copy(A[k, :, :], reduce_src[k, :, :])
            if not clear:
                T.fill(reduced, 1)
            T.comm.all_reduce(
                reduce_src,
                reduced,
                reduce_type,
                "horizontal",
                clear=clear,
            )
            for k in T.serial(K):
                T.copy(reduced[k, :, :], B[k, :, :])

    return main


@target("Sunmmio")
def comm_all_reduce_payload_kernel(shape, dtype="float32"):
    @T.prim_func
    def main():
        with T.Kernel():
            reduce_src = T.alloc_shared(shape, dtype, scope="shared.rsram")
            reduced = T.alloc_shared(shape, dtype, scope="shared.rsram")
            T.comm.all_reduce(reduce_src, reduced, "sum", "horizontal")

    return main


@target("Sunmmio")
def sync_simple_copy_kernel(M=128, N=128, block_M=32, block_N=32, dtype="bfloat16"):
    @T.prim_func
    def main(
        A: T.Tensor((M, N), dtype),
        B: T.Tensor((M, N), dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_N), dtype)

            for bx in T.serial(T.ceildiv(N, block_N)):
                T.copy(A[0, bx * block_N], A_shared)
                T.copy(A_shared, B[0, bx * block_N])

    return main


@target("Sunmmio")
def sync_mma_kernel(
    M=128,
    N=128,
    K=128,
    block_M=32,
    block_N=32,
    block_K=32,
    dtype="bfloat16",
    accum_dtype="float32",
):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), accum_dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            for bx in T.serial(T.ceildiv(N, block_N)):
                T.copy(A[0, 0], A_shared)
                T.copy(B[0, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_shared)
                T.copy(C_shared, C[0, bx * block_N])

    return main


@target("Sunmmio")
def independent_mcast_mma_kernel(dtype="bfloat16", accum_dtype="float32"):
    @T.prim_func
    def main(
        A: T.Tensor((32, 32), dtype),
        B: T.Tensor((32, 32), dtype),
    ):
        with T.Kernel():
            h_src = T.alloc_shared((32, 32), dtype, scope="shared.rsram")
            h_pong = T.alloc_shared((32, 32), dtype)
            v_src = T.alloc_shared((32, 32), dtype, scope="shared.rsram")
            v_pong = T.alloc_shared((32, 32), dtype)
            a_stage = T.alloc_shared((32, 32), dtype, scope="shared.rsram")
            b_stage = T.alloc_shared((32, 32), dtype, scope="shared.rsram")
            a_ping = T.alloc_shared((32, 32), dtype)
            b_ping = T.alloc_shared((32, 32), dtype)
            accum = T.alloc_shared((32, 32), accum_dtype, scope="shared.rsram")

            T.copy(A, a_stage)
            T.copy(a_stage, a_ping)
            T.copy(B, b_stage)
            T.copy(b_stage, b_ping)
            T.comm.broadcast(h_src, h_pong, (0, 0), direction="h")
            T.comm.broadcast(v_src, v_pong, (0, 0), direction="v")
            T.gemm(a_ping, b_ping, accum)

    return main


@target("Sunmmio")
def mcast_then_same_odma_copy_kernel(dtype="bfloat16"):
    @T.prim_func
    def main(A: T.Tensor((32, 32), dtype)):
        with T.Kernel():
            mcast_src = T.alloc_shared((32, 32), dtype, scope="shared.rsram")
            mcast_dst = T.alloc_shared((32, 32), dtype, scope="shared.rsram")
            copy_dst = T.alloc_shared((32, 32), dtype, scope="shared.rsram")

            T.comm.broadcast(mcast_src, mcast_dst, (0, 0), direction="v")
            T.copy(A, copy_dst)

    return main


@target("Sunmmio")
def sync_if_broadcast_kernel(
    M=128,
    N=128,
    K=128,
    block_M=32,
    block_N=32,
    block_K=32,
    dtype="bfloat16",
    accum_dtype="float32",
):
    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((K, N), dtype),
        C: T.Tensor((M, N), accum_dtype),
    ):
        with T.Kernel():
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)
            D_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            for bx in T.serial(T.ceildiv(N, block_N)):
                T.copy(A[0, 0], A_shared)
                T.copy(B[0, bx * block_N], B_shared)
                T.gemm(A_shared, B_shared, C_shared)

                if bx == 0:
                    T.comm.broadcast(C_shared, D_shared, (0, 0), direction="h")

    return main


@target("Sunmmio")
def sync_loop_broadcast_kernel(M=128, N=128, block_M=32, block_N=32, dtype="float32"):
    @T.prim_func
    def main(C: T.Tensor((M, N), dtype)):
        with T.Kernel():
            C_shared = T.alloc_shared((block_M, block_N), dtype)
            D_shared = T.alloc_shared((block_M, block_N), dtype)

            for bx in T.serial(T.ceildiv(N, block_N)):
                T.copy(C[0, bx * block_N], D_shared)
                for _i in T.serial(2):
                    T.comm.broadcast(C_shared, D_shared, (0, 0), direction="h")
                    T.comm.broadcast(D_shared, C_shared, (0, 0), direction="h")

    return main


def _validate_kernel(kernel, tmp_path, *, mlir_filename, expected_tokens=(), opt_args=LOOSE_OPT_ARGS):
    src = validate_sunmmio_codegen_with_npuir_opt(
        kernel,
        tmp_path,
        mlir_filename=mlir_filename,
        expected_tokens=expected_tokens,
        opt_args=opt_args,
    )
    assert "sunmmio.fake" not in src
    return src


def test_comm_broadcast_kernel_codegen_validates_with_npuir_opt(tmp_path):
    src = _validate_kernel(
        comm_broadcast_kernel(),
        tmp_path,
        mlir_filename="comm_broadcast_kernel_suvm.mlir",
        expected_tokens=(
            "suvm.copy_async",
            "suvm.mcast.config",
            "suvm.sync",
            "suvm.barrier.arrive_and_wait",
        ),
    )

    mcast_lines = find_async_op_lines(src, "suvm.mcast.config")
    assert all("<unit = odma1>" in line for line in mcast_lines)
    assert all("pinned" not in line for line in mcast_lines)
    assert all("send_mask =" in line and "recv_mask =" in line and "lane_mask =" in line for line in mcast_lines)
    lines = src.splitlines()
    barrier_indices = [i for i, line in enumerate(lines) if "suvm.barrier.arrive_and_wait" in line]
    config_index = next(i for i, line in enumerate(lines) if "suvm.mcast.config" in line)
    submit_index = next(i for i, line in enumerate(lines) if "suvm.mcast.submit" in line)
    link_sync_index = next(i for i, line in enumerate(lines) if "suvm.sync" in line and "hlink" in line)
    consumer_index = next(i for i, line in enumerate(lines) if i > submit_index and "suvm.copy_async" in line)
    consumer_sync_index = next(i for i, line in enumerate(lines) if i > consumer_index and "suvm.sync" in line and "odma0" in line)
    assert len(barrier_indices) >= 2
    assert config_index < barrier_indices[0] < submit_index < link_sync_index < consumer_index < consumer_sync_index < barrier_indices[1]

    scheduled = validate_suvm_mlir_with_npuir_opt(
        src,
        tmp_path,
        mlir_filename="comm_broadcast_kernel_scheduled_suvm.mlir",
        # Mirror the NPU-IR pipeline: the ODMA scheduler consumes element offsets.
        opt_args=("--verify-each", "--suvm-convert-partitioned-tile-views", "--suvm-schedule-odma-config"),
    ).stdout
    scheduled_lines = scheduled.splitlines()
    scheduled_config = next(i for i, line in enumerate(scheduled_lines) if "suvm.mcast.config" in line)
    first_useful_sync = next(i for i, line in enumerate(scheduled_lines) if "suvm.sync" in line)
    assert scheduled_config < first_useful_sync


def test_comm_put_kernel_codegen_validates_with_npuir_opt(tmp_path):
    src = _validate_kernel(
        comm_put_kernel(),
        tmp_path,
        mlir_filename="comm_put_kernel_suvm.mlir",
        expected_tokens=("suvm.copy_async", "suvm.mcast.config", "suvm.sync", "suvm.barrier.arrive_and_wait"),
    )

    mcast_lines = find_async_op_lines(src, "suvm.mcast.config")
    assert len(mcast_lines) >= 2
    assert all("send_mask =" in line and "recv_mask =" in line and "lane_mask =" in line for line in mcast_lines)


def test_comm_dynamic_pair_put_codegen_has_no_sender_guard(tmp_path):
    src = _validate_kernel(
        comm_dynamic_pair_put_kernel(),
        tmp_path,
        mlir_filename="comm_dynamic_pair_put_suvm.mlir",
        expected_tokens=("suvm.mcast.config", "suvm.sync", "suvm.barrier.arrive_and_wait"),
    )
    assert src.count("suvm.mcast.config") == 1
    assert src.count("suvm.get_core_id") == 1
    assert "lane_mask =" not in find_async_op_lines(src, "suvm.mcast.config")[0]


def test_comm_dynamic_column_pair_put_codegen_has_no_sender_guard(tmp_path):
    src = _validate_kernel(
        comm_dynamic_column_pair_put_kernel(),
        tmp_path,
        mlir_filename="comm_dynamic_column_pair_put_suvm.mlir",
        expected_tokens=("suvm.mcast.config", "suvm.sync", "suvm.barrier.arrive_and_wait"),
    )
    mcast_lines = find_async_op_lines(src, "suvm.mcast.config")
    assert len(mcast_lines) == 1
    assert "col" in mcast_lines[0]
    assert "lane_mask =" not in mcast_lines[0]
    assert src.count("suvm.get_core_id") == 1


def test_comm_dynamic_row_ring_put_codegen_uses_cycle_barriers(tmp_path):
    src = _validate_kernel(
        comm_dynamic_row_ring_put_kernel(),
        tmp_path,
        mlir_filename="comm_dynamic_row_ring_put_suvm.mlir",
        expected_tokens=("suvm.mcast.config", "suvm.sync", "suvm.barrier.arrive_and_wait"),
    )
    mcast_lines = find_async_op_lines(src, "suvm.mcast.config")
    assert len(mcast_lines) == 1
    assert "row" in mcast_lines[0]
    assert "lane_mask =" not in mcast_lines[0]
    assert src.count("suvm.get_core_id") == 1
    assert src.count("suvm.barrier.init") == 4
    for mask in (15, 240, 3840, 61440):
        assert f"suvm.barrier.init mask = {mask}" in src


@pytest.mark.parametrize(
    "case_name,direction,axis,min_mcast_count",
    [
        ("all_gather_axis0_all", "all", 0, 2),
        ("all_gather_axis_last_horizontal", "horizontal", -1, 1),
        ("all_gather_axis_last_all", "all", -1, 2),
    ],
)
def test_comm_all_gather_kernel_codegen_validates_with_npuir_opt(
    tmp_path,
    case_name,
    direction,
    axis,
    min_mcast_count,
):
    src = _validate_kernel(
        comm_all_gather_kernel(direction=direction, axis=axis),
        tmp_path,
        mlir_filename=f"comm_{case_name}_kernel_suvm.mlir",
        expected_tokens=("suvm.copy_async", "suvm.mcast.config", "suvm.sync"),
    )

    mcast_lines = find_async_op_lines(src, "suvm.mcast.config")
    assert len(mcast_lines) >= min_mcast_count
    for line in mcast_lines:
        direction = line.split("direction =", 1)[1].lstrip()
        expected_unit = "odma1" if direction.startswith("row") else "odma0"
        assert f"<unit = {expected_unit}>" in line
        assert "pinned" not in line
        assert "send_mask =" in line and "recv_mask =" in line
        assert "lane_mask =" not in line


def test_comm_all_reduce_horizontal_codegen_validates_with_npuir_opt(tmp_path):
    src = _validate_kernel(
        comm_all_reduce_horizontal_kernel(),
        tmp_path,
        mlir_filename="comm_all_reduce_horizontal_kernel_suvm.mlir",
        expected_tokens=("suvm.copy_async", "suvm.mcast.config"),
        opt_args=STRICT_OPT_ARGS,
    )

    # The local payload must stay one direct rank-3 multicast leaf.
    mcast_lines = find_async_op_lines(src, "suvm.mcast.config")
    assert len(mcast_lines) == 1
    assert mcast_lines[0].count("!suvm.tile_view<2x32x32xf32>") == 2


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((256,), "float32"),
        ((512,), "bfloat16"),
        ((8, 32), "float32"),
        ((16, 32), "bfloat16"),
        ((1, 8, 32), "float32"),
        ((1, 16, 32), "bfloat16"),
    ],
)
def test_comm_all_reduce_payload_boundary_codegen_validates_with_npuir_opt(
    shape,
    dtype,
    tmp_path,
):
    src = _validate_kernel(
        comm_all_reduce_payload_kernel(shape, dtype),
        tmp_path,
        mlir_filename=f"comm_all_reduce_{dtype}_{'x'.join(map(str, shape))}_suvm.mlir",
        expected_tokens=("suvm.mcast.config",),
        opt_args=STRICT_OPT_ARGS,
    )
    assert len(find_async_op_lines(src, "suvm.mcast.config")) == 1


@pytest.mark.parametrize(
    ("reduce_type", "tile_op"),
    [
        ("bitand", "suvm.tile.andi"),
        ("bitor", "suvm.tile.ori"),
        ("bitxor", "suvm.tile.xori"),
    ],
)
@pytest.mark.parametrize("dtype", ["int32", "uint32"])
@pytest.mark.parametrize("clear", [True, False], ids=["clear", "accumulate"])
def test_comm_all_reduce_rank3_bitwise_uses_hardware_tile(
    clear,
    dtype,
    reduce_type,
    tile_op,
    tmp_path,
):
    src = _validate_kernel(
        comm_all_reduce_horizontal_kernel(
            dtype=dtype,
            reduce_type=reduce_type,
            clear=clear,
        ),
        tmp_path,
        mlir_filename=f"comm_all_reduce_rank3_{dtype}_{reduce_type}_clear_{clear}_suvm.mlir",
        expected_tokens=("suvm.mcast.config", tile_op),
        opt_args=STRICT_OPT_ARGS,
    )

    mcast_lines = find_async_op_lines(src, "suvm.mcast.config")
    assert len(mcast_lines) == 1
    assert mcast_lines[0].count("!suvm.tile_view<2x32x32x") == 2
    assert tile_op in src


def test_sync_simple_copy_kernel_codegen_validates_with_npuir_opt(tmp_path):
    src = _validate_kernel(
        sync_simple_copy_kernel(),
        tmp_path,
        mlir_filename="sync_simple_copy_kernel_suvm.mlir",
        expected_tokens=("suvm.copy_async", "suvm.sync"),
    )

    copy_lines = find_async_op_lines(src, "suvm.copy_async")
    assert len(copy_lines) >= 2
    assert all("<unit = odma0>" in line for line in copy_lines)
    assert src.count("suvm.sync") == 2
    final_sync = next(line.strip() for line in reversed(src.splitlines()) if "suvm.sync" in line)
    assert "odma0" in final_sync
    assert all(unit not in final_sync for unit in ("odma1", "tc", "vector", "rsram"))


def test_sync_mma_kernel_codegen_validates_with_npuir_opt(tmp_path):
    src = _validate_kernel(
        sync_mma_kernel(),
        tmp_path,
        mlir_filename="sync_mma_kernel_suvm.mlir",
        expected_tokens=("suvm.copy_async", "suvm.tc.mma", "suvm.sync"),
    )

    copy_lines = find_async_op_lines(src, "suvm.copy_async")
    assert len(copy_lines) >= 3
    assert {unit for unit in ("odma0", "odma1") if any(unit in line for line in copy_lines)} == {
        "odma0",
        "odma1",
    }
    assert len(find_async_op_lines(src, "suvm.tc.mma")) == 2
    final_sync = next(line.strip() for line in reversed(src.splitlines()) if "suvm.sync" in line)
    assert "odma0" in final_sync
    assert all(unit not in final_sync for unit in ("odma1", "tc", "vector", "rsram"))


def test_multicast_batch_submits_both_links_before_independent_tc(tmp_path):
    src = _validate_kernel(
        independent_mcast_mma_kernel(),
        tmp_path,
        mlir_filename="independent_mcast_mma_overlap_suvm.mlir",
        expected_tokens=("suvm.mcast.submit", "suvm.tc.mma", "suvm.sync"),
        opt_args=STRICT_OPT_ARGS,
    )
    lines = src.splitlines()
    config_indices = [i for i, line in enumerate(lines) if "suvm.mcast.config" in line]
    submit_indices = [i for i, line in enumerate(lines) if "suvm.mcast.submit" in line]
    mma_indices = [i for i, line in enumerate(lines) if "suvm.tc.mma" in line]
    barrier_indices = [i for i, line in enumerate(lines) if "suvm.barrier.arrive_and_wait" in line]
    hlink_sync = next(i for i, line in enumerate(lines) if "suvm.sync" in line and "hlink" in line)
    vlink_sync = next(i for i, line in enumerate(lines) if "suvm.sync" in line and "vlink" in line)
    tc_sync_indices = [i for i, line in enumerate(lines) if "suvm.sync" in line and "tc" in line]
    assert len(submit_indices) == 2
    assert max(config_indices) < max(barrier_indices[:2]) < min(submit_indices)
    assert submit_indices[0] < submit_indices[1] < min(mma_indices) < hlink_sync
    assert max(mma_indices) < max(tc_sync_indices) < vlink_sync
    assert any(index > hlink_sync for index in barrier_indices)
    assert any(index > vlink_sync for index in barrier_indices)


def test_same_odma_copy_completes_pending_multicast_epoch(tmp_path):
    src = _validate_kernel(
        mcast_then_same_odma_copy_kernel(),
        tmp_path,
        mlir_filename="mcast_then_same_odma_copy_suvm.mlir",
        expected_tokens=("suvm.mcast.submit", "suvm.copy_async", "suvm.sync vlink"),
        opt_args=STRICT_OPT_ARGS,
    )
    lines = src.splitlines()
    submit_index = next(i for i, line in enumerate(lines) if "suvm.mcast.submit" in line)
    vlink_sync = next(i for i, line in enumerate(lines) if "suvm.sync" in line and "vlink" in line)
    post_barrier = next(i for i, line in enumerate(lines) if i > vlink_sync and "suvm.barrier.arrive_and_wait" in line)
    copy_index = next(i for i, line in enumerate(lines) if "suvm.copy_async" in line)
    assert "unit = odma0" in lines[copy_index]
    assert submit_index < vlink_sync < post_barrier < copy_index


def test_sync_if_broadcast_kernel_codegen_validates_with_npuir_opt(tmp_path):
    src = _validate_kernel(
        sync_if_broadcast_kernel(),
        tmp_path,
        mlir_filename="sync_if_broadcast_kernel_suvm.mlir",
        expected_tokens=(
            "scf.if",
            "suvm.copy_async",
            "suvm.tc.mma",
            "suvm.mcast.config",
            "suvm.sync",
            "suvm.barrier.arrive_and_wait",
        ),
    )

    assert src.count("suvm.mcast.config") >= 1


def test_sync_loop_broadcast_kernel_codegen_validates_with_npuir_opt(tmp_path):
    src = _validate_kernel(
        sync_loop_broadcast_kernel(),
        tmp_path,
        mlir_filename="sync_loop_broadcast_kernel_suvm.mlir",
        expected_tokens=("scf.for", "suvm.copy_async", "suvm.mcast.config", "suvm.sync", "suvm.barrier.arrive_and_wait"),
    )

    assert src.count("suvm.mcast.config") >= 2


if __name__ == "__main__":
    tilelang.testing.main()
