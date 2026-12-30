import os
import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang.layout import make_zz_layout

from testing.python.sunmmio.common.compile_pipeline import target
from testing.python.sunmmio.common.codegen_validation import (
    assert_source_contains,
    codegen_sunmmio_suvm_mlir,
    lower_sunmmio_kernel_to_device_tir,
    validate_sunmmio_codegen_with_npuir_opt,
)
from testing.python.sunmmio.common.suvm_trace import trace_suvm_control_flow
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir

os.environ["SUNMMIO_TEST_LOG_IR"] = "1"

tilelang.env.disable_cache()


@target("Sunmmio")
def alloc_var_scalar_state_kernel(
    M=32,
    N=32,
    dtype=T.float32,
):
    shard_policy = T.placement.full_shard(0, 1)
    A_layout = make_zz_layout((M, N))

    @T.prim_func
    def main(
        A: T.MeshTensor((M, N), shard_policy, dtype, layout=A_layout),  # type: ignore
    ):
        with T.Kernel() as _cid:
            running = T.alloc_var(dtype, init=1.0)

            for _i in T.serial(4):
                running = running + T.float32(1.0)

            if running > T.float32(3.0):
                running = running * T.float32(2.0)
            else:
                running = running - T.float32(1.0)

            T.evaluate(running)

    return main


@target("Sunmmio")
def alloc_var_all_control_flow_kernel(
    M=32,
    N=32,
    dtype=T.float32,
):
    shard_policy = T.placement.full_shard(0, 1)
    A_layout = make_zz_layout((M, N))

    @T.prim_func
    def main(
        A: T.MeshTensor((M, N), shard_policy, dtype, layout=A_layout),  # type: ignore
    ):
        with T.Kernel() as _cid:
            idx = T.alloc_var(T.int32, init=0)
            running = T.alloc_var(dtype, init=1.0)

            for _i in T.serial(4):
                running = running + T.float32(1.0)

            if running > T.float32(3.0):
                running = running * T.float32(2.0)
                idx = idx + 1
            else:
                running = running - T.float32(1.0)
                idx = idx + 2

            while idx < 4:
                running = running + T.float32(1.0)
                idx = idx + 1

            T.evaluate(running)

    return main


@target("Sunmmio")
def alloc_var_copy_mma_control_flow_kernel(
    M=128,
    N=128,
    K=128,
    block_M=32,
    block_N=32,
    block_K=32,
    dtype=T.bfloat16,
    accum_dtype=T.float32,
):
    shard_policy = T.placement.full_shard(0, 1)
    A_layout = make_zz_layout((M, K), [0, 1], (32, 32))
    B_layout = make_zz_layout((K, N), [0, 1], (32, 32))
    C_layout = make_zz_layout((M, N), [0, 1], (32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor((M, K), shard_policy, dtype, layout=A_layout),  # type: ignore
        B: T.MeshTensor((K, N), shard_policy, dtype, layout=B_layout),  # type: ignore
        C: T.MeshTensor((M, N), shard_policy, accum_dtype, layout=C_layout),  # type: ignore
    ):
        with T.Kernel() as _cid:
            A_shared = T.alloc_shared((block_M, block_K), dtype)
            B_shared = T.alloc_shared((block_K, block_N), dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            idx = T.alloc_var(T.int32, init=0)
            running = T.alloc_var(accum_dtype, init=1.0)

            T.clear(C_shared)
            for _i in T.serial(1):
                T.copy(A[0, 0], A_shared)
                T.copy(B[0, 0], B_shared)
                T.gemm(A_shared, B_shared, C_shared)
                running = running + T.float32(1.0)

            if running > T.float32(0.0):
                T.copy(C_shared, C[0, 0])
                running = running * T.float32(2.0)
                idx = idx + 1
            else:
                T.copy(C_shared, C[0, 0])
                running = running - T.float32(1.0)
                idx = idx + 2

            while idx < 2:
                T.copy(A[0, 0], A_shared)
                T.copy(B[0, 0], B_shared)
                T.gemm(A_shared, B_shared, C_shared)
                running = running + T.float32(1.0)
                idx = idx + 1

            T.copy(C_shared, C[0, 0])
            T.evaluate(running)

    return main


@target("Sunmmio")
def alloc_var_tiles_kernel(
    M=128,
    N=128,
    block_M=32,
    block_N=32,
    dtype=T.float32,
):
    shard_policy = T.placement.full_shard(0, 1)
    A_layout = make_zz_layout((M, N))
    B_layout = make_zz_layout((M, N))

    @T.prim_func
    def main(
        A: T.MeshTensor((M, N), shard_policy, dtype, layout=A_layout),  # type: ignore
        B: T.MeshTensor((M, N), shard_policy, dtype, layout=B_layout),  # type: ignore
    ):
        with T.Kernel() as _cid:
            A_shared = T.alloc_shared((block_M, block_N), dtype)
            bias = T.alloc_var(dtype, init=1.0)

            T.copy(A[0, 0], A_shared)
            for i, j in T.Tiles(A_shared, parallel=True):
                A_shared[i, j] = A_shared[i, j] + bias
            T.copy(A_shared, B[0, 0])

    return main


@target("Sunmmio")
def alloc_var_conditional_loop_extent_copy_kernel(
    M=128,
    N=128,
    block_M=32,
    block_N=32,
    dtype=T.bfloat16,
):
    shard_policy = T.placement.full_shard(0, 1)
    A_layout = make_zz_layout((M, N), [0, 1], (32, 32))
    B_layout = make_zz_layout((M, N), [0, 1], (32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor((M, N), shard_policy, dtype, layout=A_layout),  # type: ignore
        B: T.MeshTensor((M, N), shard_policy, dtype, layout=B_layout),  # type: ignore
    ):
        with T.Kernel() as _cid:
            stage = T.alloc_shared((block_M, block_N), dtype)
            trip_count = T.alloc_var(T.int32, init=0)
            trip_count = trip_count + 1

            for _i in T.serial(T.if_then_else(trip_count > 0, 1, 0)):
                T.copy(A[0, 0], stage)
                T.copy(stage, B[0, 0])

    return main


def test_macro_counter_does_not_alias_outer_counter():
    @T.macro
    def update_inner(values, selector):
        counter = T.alloc_var(T.int32, init=17)
        for _ in T.serial(3):
            if selector == 0:
                counter += 5
            else:
                counter += 3
        values[1] = counter

    @T.prim_func
    def main(selector: T.int32):
        with T.Kernel():
            values = T.alloc_shared((16,), T.int32)
            counter = T.alloc_var(T.int32, init=4)
            values[0] = counter
            update_inner(values, selector)
            counter += 1
            values[2] = counter

    result = lower_to_device_tir(main)
    source = codegen_sunmmio_suvm_mlir(result.device_mod)
    for selector, inner in [(0, 32), (1, 26)]:
        _, events = trace_suvm_control_flow(result, source, selector=selector, trace_memory=True)
        assert [event[1:] for event in events if event[0] == "set"] == [(0, 4), (1, inner), (2, 5)]


def test_alloc_var_survives_sunmmio_device_lowering():
    device_mod = lower_sunmmio_kernel_to_device_tir(alloc_var_scalar_state_kernel())
    tir_src = device_mod.script()
    assert_source_contains(
        tir_src,
        (
            "local.var",
            "T.allocate",
            "tl.local_var_init",
            "T.decl_buffer",
            "running",
            "[0]",
        ),
    )


def test_alloc_var_scalar_state_codegen_validates_with_npuir_opt(tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        alloc_var_scalar_state_kernel(),
        tmp_path,
        mlir_filename="alloc_var_scalar_state_suvm.mlir",
        expected_tokens=(
            "scf.for",
            "scf.if",
            "iter_args",
            "arith.addf",
            "arith.mulf",
        ),
    )
    assert "suvm.alloc" not in src


def test_alloc_var_all_control_flow_kernel_codegen_validates_with_npuir_opt(tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        alloc_var_all_control_flow_kernel(),
        tmp_path,
        mlir_filename="alloc_var_all_control_flow_suvm.mlir",
        expected_tokens=(
            "scf.for",
            "scf.if",
            "scf.while",
            "scf.condition",
            "iter_args",
            "arith.addi",
            "arith.addf",
            "arith.mulf",
        ),
    )
    assert "suvm.alloc" not in src


def test_alloc_var_copy_mma_control_flow_kernel_codegen_validates_with_npuir_opt(tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        alloc_var_copy_mma_control_flow_kernel(),
        tmp_path,
        mlir_filename="alloc_var_copy_mma_control_flow_suvm.mlir",
        expected_tokens=(
            "scf.for",
            "scf.if",
            "scf.while",
            "scf.condition",
            "-> (f32, i32)",
            ": (f32, i32) -> (f32, i32)",
            "suvm.copy_async",
            "suvm.tc.mma",
            "suvm.sync",
            "arith.addi",
            "arith.addf",
            "arith.mulf",
        ),
    )
    assert "sunmmio.fake" not in src
    assert "!suvm.token" not in src


def test_alloc_var_inside_tiles_codegen_validates_with_npuir_opt(tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        alloc_var_tiles_kernel(),
        tmp_path,
        mlir_filename="alloc_var_tiles_suvm.mlir",
        expected_tokens=(
            "suvm.tile.addf",
            "suvm.tile.store",
        ),
    )
    assert "sunmmio.fake" not in src


def test_alloc_var_conditional_loop_extent_copy_codegen_validates_with_npuir_opt(tmp_path):
    src = validate_sunmmio_codegen_with_npuir_opt(
        alloc_var_conditional_loop_extent_copy_kernel(),
        tmp_path,
        mlir_filename="alloc_var_conditional_loop_extent_copy_suvm.mlir",
        expected_tokens=(
            "scf.if",
            "scf.for",
            "suvm.copy_async",
            "suvm.sync",
        ),
    )
    assert "sunmmio.fake" not in src


if __name__ == "__main__":
    tilelang.testing.main()
