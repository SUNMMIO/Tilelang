import os

import pytest
import tilelang
import tilelang.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.layout import (
    make_mx_row_major_layout,
    make_mxznz_layout,
    make_mxzz_layout,
    make_zz_layout,
)

from testing.python.sunmmio.common.compile_pipeline import target
from testing.python.sunmmio.common.codegen_validation import (
    assert_source_contains,
    validate_sunmmio_codegen_with_npuir_opt,
    validate_suvm_mlir_with_npuir_opt,
)
from testing.python.sunmmio.transform.test_layout_inference import mx_weight_slot_region_kernel, mx_weight_staging_kernel
from tilelang.engine.lower import lower


tilelang.env.disable_cache()
os.environ.setdefault("SUNMMIO_TEST_PRINT", "0")
os.environ.setdefault("SUNMMIO_TEST_LOG_IR", "0")

MX_DTYPE_CASES = (
    pytest.param(T.mxfp8, "!suvm.mxfp8", 256, 64, id="mxfp8"),
    pytest.param(T.mxfp4, "!suvm.mxfp4", 128, 32, id="mxfp4"),
)

TC_INPUT_TYPE_PAIRS = (
    pytest.param(T.bfloat16, T.bfloat16, 128, 32, id="bf16-bf16"),
    pytest.param(T.bfloat16, T.mxfp8, 256, 64, id="bf16-mxfp8"),
    pytest.param(T.bfloat16, T.mxfp4, 128, 32, id="bf16-mxfp4"),
    pytest.param(T.mxfp8, T.mxfp8, 256, 64, id="mxfp8-mxfp8"),
    pytest.param(T.mxfp8, T.mxfp4, 128, 32, id="mxfp8-mxfp4"),
    pytest.param(T.mxfp4, T.mxfp8, 256, 64, id="mxfp4-mxfp8"),
    pytest.param(T.mxfp4, T.mxfp4, 128, 32, id="mxfp4-mxfp4"),
)


def _is_mx_dtype(dtype):
    return str(T.dtype(dtype)) in {"custom[mxfp8]8", "custom[mxfp4]4"}


def _dtype_filename(dtype):
    return str(T.dtype(dtype)).replace("[", "_").replace("]", "").replace(" ", "_")


@target("Sunmmio")
def matmul_mx_operand_kernel(
    M=128,
    N=128,
    K=128,
    block_M=32,
    block_N=32,
    block_K=32,
    a_dtype=T.bfloat16,
    b_dtype=T.bfloat16,
    a_layout_kind="default",
    b_layout_kind="default",
    accum_dtype=T.bfloat16,
    num_stages=0,
):
    shard_policy = T.placement.full_shard(0, 1)
    if _is_mx_dtype(a_dtype):
        A_layout = make_mxzz_layout((M, K), dtype=a_dtype) if a_layout_kind == "mxzz" else make_mx_row_major_layout((M, K), dtype=a_dtype)
    else:
        A_layout = make_zz_layout((M, K), [0, 1], (32, 32))

    if _is_mx_dtype(b_dtype):
        if b_layout_kind == "mxznz":
            B_layout = make_mxznz_layout((K, N), dtype=b_dtype)
        elif b_layout_kind == "mxzz":
            B_layout = make_mxzz_layout((K, N), dtype=b_dtype)
        elif b_layout_kind == "default":
            B_layout = make_mx_row_major_layout((K, N), dtype=b_dtype)
        else:
            raise ValueError(f"Unsupported user-visible MX B layout kind: {b_layout_kind}")
    else:
        B_layout = make_zz_layout((K, N), [0, 1], (32, 32))
    C_layout = make_zz_layout((M, N), [0, 1], (32, 32))

    @T.prim_func
    def main(
        A: T.MeshTensor((M, K), shard_policy, a_dtype, layout=A_layout),  # type: ignore
        B: T.MeshTensor((K, N), shard_policy, b_dtype, layout=B_layout),  # type: ignore
        C: T.MeshTensor((M, N), shard_policy, accum_dtype, layout=C_layout),  # type: ignore
    ):
        with T.Kernel() as _cid:
            sharded_M, sharded_K = A.local_shape
            _, sharded_N = B.local_shape

            A_shared_dist = T.alloc_shared((block_M, block_K * T.ncols()), a_dtype)
            B_shared_dist = T.alloc_shared((block_K * T.nrows(), block_N), b_dtype)
            C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

            for bx in T.serial(T.ceildiv(sharded_M, block_M)):
                for by in T.serial(T.ceildiv(sharded_N, block_N)):
                    T.clear(C_shared)
                    for k in T.Pipelined(T.ceildiv(sharded_K, block_K), num_stages=num_stages):
                        T.comm.all_gather(
                            A[
                                bx * block_M : (bx + 1) * block_M,
                                k * block_K : (k + 1) * block_K,
                            ],
                            A_shared_dist,
                            direction="horizontal",
                            axis=-1,
                        )
                        T.comm.all_gather(
                            B[
                                k * block_K : (k + 1) * block_K,
                                by * block_N : (by + 1) * block_N,
                            ],
                            B_shared_dist,
                            direction="vertical",
                            axis=0,
                        )
                        T.gemm(A_shared_dist, B_shared_dist, C_shared)

                    T.copy(C_shared, C[bx * block_M, by * block_N])

    return main


@pytest.mark.parametrize("b_dtype,mx_token,n,block_n", MX_DTYPE_CASES)
def test_mx_gemm_only_b_codegen_validates(tmp_path, b_dtype, mx_token, n, block_n):
    src = validate_sunmmio_codegen_with_npuir_opt(
        matmul_mx_operand_kernel(
            K=512,
            N=n,
            block_N=block_n,
            block_K=128,
            a_dtype=T.bfloat16,
            b_dtype=b_dtype,
            b_layout_kind="mxznz",
        ),
        tmp_path,
        mlir_filename=f"{_dtype_filename(b_dtype)}_only_b_matmul_suvm.mlir",
        expected_tokens=(
            mx_token,
            "suvm.mcast.config",
            "suvm.tc.mma",
            "#suvm.memory_space<asram>",
            "#suvm.memory_space<wsram>",
        ),
    )

    assert "sunmmio.fake" not in src
    assert_source_contains(src, (mx_token, "suvm.mcast.config", "suvm.tc.mma", "suvm.sync"))


@pytest.mark.parametrize("a_dtype,mx_token,n,block_n", MX_DTYPE_CASES)
def test_mx_gemm_row_major_a_uses_layout_transform_codegen_validates(tmp_path, a_dtype, mx_token, n, block_n):
    src = validate_sunmmio_codegen_with_npuir_opt(
        matmul_mx_operand_kernel(
            K=512,
            N=n,
            block_N=block_n,
            block_K=128,
            a_dtype=a_dtype,
            b_dtype=a_dtype,
            b_layout_kind="mxznz",
        ),
        tmp_path,
        mlir_filename=f"{_dtype_filename(a_dtype)}_row_major_a_matmul_suvm.mlir",
        expected_tokens=(
            mx_token,
            "suvm.transform_layout_async",
            "suvm.mcast.config",
            "suvm.tc.mma",
            "#suvm.memory_space<asram>",
            "#suvm.memory_space<rsram>",
        ),
    )

    assert "sunmmio.fake" not in src
    assert_source_contains(src, (mx_token, "suvm.transform_layout_async", "suvm.tc.mma"))


@pytest.mark.parametrize("mx_dtype,mx_token,n,block_n", MX_DTYPE_CASES)
def test_mx_gemm_both_a_b_codegen_validates(tmp_path, mx_dtype, mx_token, n, block_n):
    src = validate_sunmmio_codegen_with_npuir_opt(
        matmul_mx_operand_kernel(
            K=512,
            N=n,
            block_N=block_n,
            block_K=128,
            a_dtype=mx_dtype,
            b_dtype=mx_dtype,
            a_layout_kind="mxzz",
            b_layout_kind="mxznz",
        ),
        tmp_path,
        mlir_filename=f"{_dtype_filename(mx_dtype)}_both_a_b_matmul_suvm.mlir",
        expected_tokens=(
            mx_token,
            "suvm.mcast.config",
            "suvm.tc.mma",
            "suvm.copy_async",
            "#suvm.memory_space<asram>",
            "#suvm.memory_space<wsram>",
        ),
    )

    assert "sunmmio.fake" not in src
    assert_source_contains(src, (mx_token, "suvm.mcast.config", "suvm.tc.mma", "suvm.sync"))


@pytest.mark.parametrize("dtype", [T.mxfp8, T.mxfp4])
@pytest.mark.parametrize("n", [32, 64, 512])
@pytest.mark.parametrize("stages", [0, 1, 2])
@pytest.mark.parametrize("communication", ["copy", "gather"])
def test_mx_weight_staging_compiles_to_llvm(tmp_path, dtype, n, stages, communication):
    # Two full-width temporaries plus gather scratch must fit in RSRAM.
    k = 256 if stages == 2 and n == 512 else 512
    artifact = lower(mx_weight_staging_kernel(n, dtype, stages, communication, k=k), target="sunmmio")
    src = artifact.kernel_source
    assert "suvm.tc.mma" in src
    assert "suvm.transform_layout_async" not in src
    assert "suvm.tile.load" not in src
    validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("communication", ["broadcast", "put"])
def test_mx_weight_communication_staging_compiles_to_llvm(tmp_path, communication):
    artifact = lower(mx_weight_staging_kernel(stages=2, communication=communication), target="sunmmio")
    assert "suvm.transform_layout_async" not in artifact.kernel_source
    validate_suvm_mlir_with_npuir_opt(artifact.kernel_source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("dtype", [T.mxfp8, T.mxfp4])
@pytest.mark.parametrize("n", [32, 64, 512])
def test_transposed_mx_weight_staging_keeps_mxzz(tmp_path, dtype, n):
    artifact = lower(mx_weight_staging_kernel(n, dtype, stages=2, input_kind="mxzz", transpose_b=True), target="sunmmio")
    assert "suvm.transform_layout_async" not in artifact.kernel_source
    validate_suvm_mlir_with_npuir_opt(artifact.kernel_source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("dtype", [T.mxfp8, T.mxfp4])
def test_mx_weight_slot_region_compiles_to_llvm(tmp_path, dtype):
    artifact = lower(mx_weight_slot_region_kernel(dtype=dtype), target="sunmmio")
    assert "suvm.transform_layout_async" not in artifact.kernel_source
    validate_suvm_mlir_with_npuir_opt(artifact.kernel_source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("pipeline_mode", ("greedy", "ilp"))
@pytest.mark.parametrize("a_dtype,b_dtype,n,block_n", TC_INPUT_TYPE_PAIRS)
def test_a4e_tensorcore_type_pairs_pipeline_codegen_validates(tmp_path, pipeline_mode, a_dtype, b_dtype, n, block_n):
    with tilelang.transform.PassContext(config={tilelang.PassConfigKey.TL_SUNMMIO_PIPELINE_MODE: pipeline_mode}):
        artifact = tilelang.lower(
            matmul_mx_operand_kernel(
                K=2048,
                N=n,
                block_N=block_n,
                block_K=128,
                a_dtype=a_dtype,
                b_dtype=b_dtype,
                a_layout_kind="mxzz" if _is_mx_dtype(a_dtype) else "default",
                b_layout_kind="mxznz" if _is_mx_dtype(b_dtype) else "default",
                num_stages=2,
            ),
            target="sunmmio",
            enable_host_codegen=False,
            enable_device_compile=False,
        )
    src = artifact.kernel_source
    validate_suvm_mlir_with_npuir_opt(
        src,
        tmp_path,
        mlir_filename=(f"pipeline_{pipeline_mode}_{_dtype_filename(a_dtype)}_{_dtype_filename(b_dtype)}.mlir"),
        opt_args=("--verify-each",),
    )

    assert "sunmmio.fake" not in src
    assert "suvm.tc.mma" in src
    assert "suvm.ping_pong" in src


def test_a4e_pipeline_cost_model_rejects_mx_activation_with_bf16_weight():
    with (
        tilelang.transform.PassContext(config={tilelang.PassConfigKey.TL_SUNMMIO_PIPELINE_MODE: "ilp"}),
        pytest.raises(tvm.TVMError, match="Unsupported TensorCore input dtypes"),
    ):
        tilelang.lower(
            matmul_mx_operand_kernel(
                K=2048,
                N=128,
                block_N=32,
                block_K=128,
                a_dtype=T.mxfp4,
                b_dtype=T.bfloat16,
                a_layout_kind="mxzz",
                num_stages=2,
            ),
            target="sunmmio",
            enable_host_codegen=False,
            enable_device_compile=False,
        )


if __name__ == "__main__":
    tilelang.testing.main()
