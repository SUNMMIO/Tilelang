import os

import pytest
import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.layout import make_aligned_row_major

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
def comm_put_kernel():
    @T.prim_func
    def main(A: T.Tensor((256,), T.int32)):
        with T.Kernel():
            src = T.alloc_shared((256,), T.int32, scope="shared.rsram")
            dst = T.alloc_shared((256,), T.int32, scope="shared.rsram")

            for _ in T.serial(2):
                T.copy(A, src)
                T.comm.put(src, dst, (1, 2), (2, 3))

    return main


@target("Sunmmio")
def comm_row_controlled_put_kernel(dtype):
    @T.prim_func
    def main(counts: T.Tensor((1, 256), dtype)):
        with T.Kernel() as cid:
            stage = T.alloc_shared((1, 256), dtype, scope="shared.rsram")
            ctrl = T.alloc_shared((1, 256), dtype, scope="shared.rsram")
            dst = T.alloc_shared((1, 256), dtype, scope="shared.rsram")
            row = make_aligned_row_major((1, 256), dtype, align_bytes=1024)
            T.annotate_layout({stage: row, ctrl: row, dst: row})
            if cid % 4 == 0:
                T.copy(counts, stage)
            T.comm.broadcast(stage, ctrl, cid // 4 * 4, direction="h")
            limit = T.cast(ctrl[0, 4], T.int32)
            count = T.cast(ctrl[0, cid // 4], T.int32)
            for i in T.serial(limit):
                if i < count:
                    T.comm.put(stage, dst, 0, 1)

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
def sync_invariant_copy_kernel():
    @T.prim_func
    def main(A: T.Tensor((32, 32), T.bfloat16), B: T.Tensor((32, 64), T.bfloat16)):
        with T.Kernel():
            shared = T.alloc_shared((32, 32), T.bfloat16)
            T.copy(A, shared)
            for block in T.serial(2):
                T.copy(shared, B[0:32, block * 32 : (block + 1) * 32])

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
def shared_mcast_barrier_kernel(batched, same_group):
    next_source = (0, 0) if same_group else (1, 0)

    @T.prim_func
    def main(
        A: T.Tensor((32, 32), "bfloat16"),
        H: T.Tensor((64, 32), "bfloat16"),
        V: T.Tensor((32, 32), "bfloat16"),
    ):
        with T.Kernel():
            a_stage = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            w_stage = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            h_ping = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            h_pong = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            v_panel = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")

            T.copy(A, a_stage)
            T.copy(A, w_stage)
            T.comm.broadcast(a_stage, h_ping, (0, 0), direction="h")
            if batched:
                T.comm.broadcast(w_stage, v_panel, (0, 0), direction="v")
            T.comm.broadcast(a_stage, h_pong, next_source, direction="h")
            T.copy(h_ping, H[0, 0])
            T.copy(h_pong, H[32, 0])
            if not batched:
                T.copy(w_stage, v_panel)
            T.copy(v_panel, V)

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
        opt_args=STRICT_OPT_ARGS,
    )

    mcast_lines = find_async_op_lines(src, "suvm.mcast.config")
    assert len(mcast_lines) == 2
    assert all("send_mask =" in line and "recv_mask =" in line and "lane_mask =" in line for line in mcast_lines)
    assert "suvm.barrier.init mask = 17476" in src
    assert "suvm.barrier.init mask = 3840" in src

    lines = src.splitlines()
    for direction, link in [("col", "vlink"), ("row", "hlink")]:
        index = next(i for i, line in enumerate(lines) if "suvm.mcast.config" in line and f"direction = {direction}" in line)
        guard, before_config, config, before_submit, submit, sync, after_sync, end = [line.strip() for line in lines[index - 2 : index + 6]]
        assert guard.startswith("scf.if ")
        assert before_config.startswith("suvm.barrier.arrive_and_wait ")
        assert config.startswith("%") and "pinned" in config
        assert before_config == before_submit == after_sync
        assert submit.startswith("suvm.mcast.submit ")
        assert sync == f"suvm.sync {link}"
        assert end == "}"


@pytest.mark.parametrize("dtype", ["int32", "uint32"])
def test_comm_row_controlled_put_waits_for_broadcast(tmp_path, dtype):
    src = _validate_kernel(
        comm_row_controlled_put_kernel(dtype),
        tmp_path,
        mlir_filename="comm_row_controlled_put_suvm.mlir",
        opt_args=STRICT_OPT_ARGS,
    )
    assert src.count("suvm.mcast.submit") == 2
    submitted = src.index("suvm.mcast.submit")
    synced = src.index("suvm.sync hlink", submitted)
    barrier = src.index("suvm.barrier.arrive_and_wait", synced)
    loop = src.index("scf.for")
    assert barrier < src.index("suvm.tile.load") < loop < src.rindex("suvm.mcast.submit")
    assert src[barrier:loop].count("suvm.tile.pick") == 2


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
    assert src.count("suvm.barrier.init") == 4
    for mask in (15, 240, 3840, 61440):
        assert f"suvm.barrier.init mask = {mask}" in src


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
    assert src.count("suvm.barrier.init") == 4
    for mask in (4369, 8738, 17476, 34952):
        assert f"suvm.barrier.init mask = {mask}" in src


def test_comm_dynamic_row_ring_put_codegen_uses_row_barriers(tmp_path):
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


def test_loop_invariant_copy_completes_producer_before_consumer(tmp_path):
    src = _validate_kernel(
        sync_invariant_copy_kernel(),
        tmp_path,
        mlir_filename="sync_invariant_copy.mlir",
        expected_tokens=("suvm.copy_async", "scf.for", "suvm.sync"),
    )
    lines = src.splitlines()
    loop_index = next(i for i, line in enumerate(lines) if "scf.for" in line)
    indent = len(lines[loop_index]) - len(lines[loop_index].lstrip())
    end = next(i for i in range(loop_index + 1, len(lines)) if lines[i].startswith(" " * indent + "}"))
    producer = next(i for i, line in enumerate(lines) if "suvm.copy_async" in line)
    consumer = next(i for i in range(loop_index + 1, end) if "suvm.copy_async" in lines[i])
    assert any("suvm.sync odma0" in line for line in lines[producer + 1 : consumer])
    assert any("suvm.sync odma0" in line for line in lines[end:])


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


@target("Sunmmio")
def loop_carried_dma_kernel(extent=4):
    @T.prim_func
    def main(
        A: T.Tensor(((extent + 1) * 32, 32), "bfloat16"),
        B: T.Tensor(((extent + 1) * 32, 32), "bfloat16"),
    ):
        with T.Kernel():
            stage = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            T.copy(A[0, 0], stage)
            for i in T.serial(extent):
                T.copy(stage, B[i * 32, 0])
                T.copy(A[(i + 1) * 32, 0], stage)
            T.copy(stage, B[extent * 32, 0])

    return main


@target("Sunmmio")
def loop_carried_tc_kernel():
    @T.prim_func
    def main(
        A: T.Tensor((32, 32), "bfloat16"),
        W: T.Tensor((32, 32), "bfloat16"),
        C: T.Tensor((32, 32), "float32"),
    ):
        with T.Kernel():
            a_stage = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            w_stage = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            a_panel = T.alloc_shared((32, 32), "bfloat16")
            w_panel = T.alloc_shared((32, 32), "bfloat16")
            accum = T.alloc_shared((32, 32), "float32", scope="shared.rsram")
            T.copy(A, a_stage)
            T.copy(W, w_stage)
            T.copy(a_stage, a_panel)
            T.comm.broadcast(w_stage, w_panel, (0, 0), direction="v")
            T.gemm(a_panel, w_panel, accum, clear_accum=True)
            for _ in T.serial(4):
                T.gemm(a_panel, w_panel, accum, clear_accum=False)
            T.copy(accum, C)

    return main


@target("Sunmmio")
def loop_carried_mcast_kernel(use_hlink, use_vlink, extent=4):
    @T.prim_func
    def main(
        A: T.Tensor((32, 32), "bfloat16"),
        W: T.Tensor((32, 32), "bfloat16"),
        H: T.Tensor((32, 32), "bfloat16"),
        V: T.Tensor((32, 32), "bfloat16"),
    ):
        with T.Kernel():
            a_stage = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            w_stage = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            h_ping = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            h_pong = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            v_ping = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            v_pong = T.alloc_shared((32, 32), "bfloat16", scope="shared.rsram")
            T.copy(A, a_stage)
            T.copy(W, w_stage)
            if not use_hlink:
                T.copy(a_stage, h_ping)
                T.copy(a_stage, h_pong)
            if not use_vlink:
                T.copy(w_stage, v_ping)
                T.copy(w_stage, v_pong)
            if use_hlink:
                T.comm.broadcast(a_stage, h_ping, (0, 0), direction="h")
            if use_vlink:
                T.comm.broadcast(w_stage, v_ping, (0, 0), direction="v")
            for _ in T.serial(extent):
                if use_hlink:
                    T.comm.broadcast(a_stage, h_pong, (0, 0), direction="h")
                if use_vlink:
                    T.comm.broadcast(w_stage, v_pong, (0, 0), direction="v")
                if use_hlink:
                    T.comm.broadcast(a_stage, h_ping, (0, 0), direction="h")
                if use_vlink:
                    T.comm.broadcast(w_stage, v_ping, (0, 0), direction="v")
            T.copy(h_ping, H)
            T.copy(v_ping, V)

    return main


def _split_serial_loop(src, operation):
    lines = src.splitlines()
    for start, line in enumerate(lines):
        if "scf.for" not in line:
            continue
        indent = line[: len(line) - len(line.lstrip())]
        end = next(i for i in range(start + 1, len(lines)) if lines[i] == indent + "}")
        body = lines[start + 1 : end]
        if any(operation in stmt for stmt in body):
            return lines[:start], body, lines[end + 1 :]
    raise AssertionError(f"expected a serial loop containing {operation}")


@target("Sunmmio")
def optional_dma_kernel(modulus):
    from tilelang.layout import make_zz_layout

    shape = (32, 32)
    rows = (modulus * 32, 32)
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor(rows, placement, T.float32, layout=make_zz_layout(rows)),
        B: T.MeshTensor(shape, placement, T.float32, layout=make_zz_layout(shape)),
    ):
        with T.Kernel(T.mesh_ncores()) as cid:
            stage = T.alloc_shared(shape, T.float32, scope="shared.rsram")
            T.copy(A[0, 0], stage)
            for i in T.serial(cid % modulus):
                T.copy(A[(i + 1) * 32, 0], stage)
            T.copy(stage, B)

    return main


@pytest.mark.parametrize("modulus", [2, 3])
def test_optional_dma_completion_validates_with_npuir_opt(tmp_path, modulus):
    src = _validate_kernel(optional_dma_kernel(modulus), tmp_path, mlir_filename="optional_dma.mlir", opt_args=STRICT_OPT_ARGS)
    _, body, _ = _split_serial_loop(src, "suvm.copy_async")
    ops = [line.strip() for line in body if "suvm.copy_async" in line or "suvm.sync" in line]
    assert len(ops) == 2 and "suvm.copy_async" in ops[0] and ops[1] == "suvm.sync odma0"


@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("modulus", [2, 3])
def test_optional_dma_values(tmp_path, modulus):
    import numpy as np
    import sunsim

    program = tilelang.compile(optional_dma_kernel(modulus), target="sunmmio", execution_backend="sunmmio_sunsim")
    data = np.arange(modulus * 32 * 32, dtype=np.float32).reshape(-1, 32)
    layout = sunsim.layout.blockwise()
    result = program(
        sunsim.Input(data, layout=layout),
        sunsim.Output((32, 32), np.float32, layout=layout),
        working_dir=tmp_path,
        timeout=120,
    )
    assert result.exit_code == 0
    output = program.adapter.abi.device_param_names.index("B")
    for core in range(16):
        values = np.fromfile(tmp_path / "outputs" / f"arg{output}" / f"core{core}.dat", np.float32).reshape(32, 32)
        start = (core % modulus) * 32
        np.testing.assert_array_equal(values, data[start : start + 32])


def test_dma_completion_can_cross_serial_loop(tmp_path):
    src = _validate_kernel(
        loop_carried_dma_kernel(),
        tmp_path,
        mlir_filename="loop_carried_dma.mlir",
        opt_args=STRICT_OPT_ARGS,
    )
    prologue, body, epilogue = _split_serial_loop(src, "suvm.copy_async")
    assert any("suvm.copy_async" in line for line in prologue)
    waits = [i for i, line in enumerate(body) if "suvm.sync odma0" in line]
    copies = [i for i, line in enumerate(body) if "suvm.copy_async" in line]
    assert len(copies) == len(waits) == 2
    assert waits[0] < copies[0] < waits[1] < copies[1]
    assert next(line.strip() for line in epilogue if line.strip()) == "suvm.sync odma0"


def test_tc_completion_can_cross_serial_loop(tmp_path):
    src = _validate_kernel(
        loop_carried_tc_kernel(),
        tmp_path,
        mlir_filename="loop_carried_tc.mlir",
        opt_args=STRICT_OPT_ARGS,
    )
    prologue, body, epilogue = _split_serial_loop(src, "suvm.tc.mma")
    assert any("suvm.tc.mma" in line for line in prologue)
    waits = [i for i, line in enumerate(body) if "suvm.sync tc" in line]
    mmas = [i for i, line in enumerate(body) if "suvm.tc.mma" in line]
    assert waits[0] < mmas[0] <= mmas[-1]
    assert waits[-1] < mmas[-1]
    assert any("suvm.sync tc" in line for line in epilogue)


@pytest.mark.parametrize("links", [("hlink",), ("vlink",), ("hlink", "vlink")])
def test_multicast_completion_can_cross_serial_loop(tmp_path, links):
    src = _validate_kernel(
        loop_carried_mcast_kernel("hlink" in links, "vlink" in links),
        tmp_path,
        mlir_filename="loop_carried_mcast.mlir",
        opt_args=STRICT_OPT_ARGS,
    )
    prologue, body, epilogue = _split_serial_loop(src, "suvm.mcast.submit")

    def is_link_wait(line):
        return "suvm.sync" in line and all(link in line for link in links)

    assert sum("suvm.mcast.submit" in line for line in prologue) == len(links)
    assert not any(is_link_wait(line) for line in prologue)
    submits = [i for i, line in enumerate(body) if "suvm.mcast.submit" in line]
    waits = [i for i, line in enumerate(body) if is_link_wait(line)]
    assert len(submits) == 2 * len(links)
    assert len(waits) == 2
    assert waits[0] < submits[0] <= submits[len(links) - 1] < waits[1] < submits[-1]
    for wait, submit in zip(waits, submits[:: len(links)]):
        assert any("suvm.barrier.arrive_and_wait" in line for line in body[wait + 1 : submit])
    wait = next(i for i, line in enumerate(epilogue) if is_link_wait(line))
    barrier = next(i for i, line in enumerate(epilogue) if "suvm.barrier.arrive_and_wait" in line)
    copy = next(i for i, line in enumerate(epilogue) if "suvm.copy_async" in line)
    assert wait < barrier < copy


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
    [vlink_sync] = [i for i, line in enumerate(lines) if "suvm.sync" in line and "vlink" in line]
    post_barrier = next(i for i, line in enumerate(lines) if i > vlink_sync and "suvm.barrier.arrive_and_wait" in line)
    copy_index = next(i for i, line in enumerate(lines) if "suvm.copy_async" in line)
    assert "unit = odma0" in lines[copy_index]
    assert submit_index < vlink_sync < post_barrier < copy_index


@pytest.mark.parametrize("batched, same_group, barrier_count", [(False, True, 3), (True, True, 5), (False, False, 4)])
def test_multicast_shares_post_and_pre_barriers(tmp_path, batched, same_group, barrier_count):
    src = _validate_kernel(
        shared_mcast_barrier_kernel(batched, same_group),
        tmp_path,
        mlir_filename="shared_mcast_barrier.mlir",
        opt_args=STRICT_OPT_ARGS,
    )
    lines = src.splitlines()
    configs = [i for i, line in enumerate(lines) if "suvm.mcast.config" in line]
    submits = [i for i, line in enumerate(lines) if "suvm.mcast.submit" in line]
    h_waits = [i for i, line in enumerate(lines) if "suvm.sync" in line and "hlink" in line]
    barriers = [i for i, line in enumerate(lines) if "suvm.barrier.arrive_and_wait" in line]
    assert len(h_waits) == 2
    assert len(barriers) == barrier_count
    assert len(configs) == len(submits) == 2 + int(batched)
    assert submits[0] < h_waits[0] < configs[-1] < submits[-1] < h_waits[-1] < barriers[-1]
    between = [i for i in barriers if h_waits[0] < i < submits[-1]]
    if batched:
        [v_wait] = [i for i, line in enumerate(lines) if "suvm.sync" in line and "vlink" in line]
        assert submits[1] < h_waits[0] < configs[-1] < v_wait < between[0] < between[1]
        assert lines[between[0]].strip() == lines[barriers[1]].strip()
    elif same_group:
        [shared] = between
        assert configs[-1] < shared
    else:
        [post_a, pre_b] = between
        assert post_a < configs[-1] < pre_b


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
