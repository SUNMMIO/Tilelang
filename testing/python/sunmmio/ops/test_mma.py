import pytest

import tilelang
import tilelang as tl
import tilelang.language as T
from tilelang import tvm as tvm
from tilelang.env import env
from tilelang.layout import make_zz_layout
from tilelang.utils.target import determine_target
from testing.python.sunmmio.common.codegen_validation import validate_suvm_mlir_with_npuir_opt

tilelang.env.disable_cache()


def extract_sunmmio_mma_lines(mod):
    """Extract block attributes from TIR script"""
    return [line.lstrip() for line in mod.script().split("\n") if "T.mma_sunmmio(" in line]


def matmul(M, N, K, block_M, block_N, block_K, version, dtype=T.float16, accum_dtype=T.float32):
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

            # T.clear(C_shared)
            for bx in T.serial(T.ceildiv(N, block_N)):
                for by in T.serial(T.ceildiv(M, block_M)):
                    for k in T.Pipelined(T.ceildiv(K, block_K), num_stages=3):
                        T.copy(A[by * block_M, k * block_K], A_shared)
                        T.copy(B[k * block_K, bx * block_N], B_shared)
                        if version == 1:
                            T.gemm_v1(
                                A_shared[0:8, 16:32],
                                B_shared[0:16, 8:16],
                                C_shared[8:24, 16:32],
                                transpose_A=True,
                                transpose_B=True,
                            )
                        elif version == 2:
                            T.gemm_v2(
                                A_shared[0:8, 16:32],
                                B_shared[0:16, 8:16],
                                C_shared[8:24, 16:32],
                                transpose_A=True,
                                transpose_B=True,
                            )
                        else:
                            raise ValueError(f"unsupported gemm version: {version}")

                    T.copy(C_shared, C[by * block_M, bx * block_N])

    return tvm.IRModule({"main": main})


# The trailing `, 0` is the acc_offset_byte arg (default 0). It is set
# non-zero only by the LegalizeSunmmioGemm pass for bf16 + ASRAM A-operand
# GEMMs; standard GEMMs always emit 0 here.
stmts = [
    "T.mma_sunmmio(T.region(A_shared[0, 16], 1, 8, 16), T.region(B_shared[0, 8], 1, 16, 8), T.region(C_shared[8, 16], 3, 16, 16), T.bool(True), T.bool(True), T.bool(False), 0)",
    "T.mma_sunmmio(T.region(A_shared[0, 16], 1, 8, 16), T.region(B_shared[0, 8], 1, 16, 8), T.region(C_shared[8, 16], 3, 16, 16), T.bool(True), T.bool(True), T.bool(False), 0)",
]
TEST_CASES = [
    # gemm v1
    (128, 128, 128, 32, 32, 32, 1, [stmts[0]]),
    (128, 128, 128, 64, 32, 64, 1, [stmts[1]]),
    # # gemm v2
    (128, 128, 128, 32, 32, 32, 2, [stmts[0]]),
    (128, 128, 128, 64, 32, 64, 2, [stmts[1]]),
]


@pytest.mark.parametrize(
    "M, N, K, block_M, block_N, block_K, version, lower_stmt",
    TEST_CASES,
)
def test_tilelang_gemm_sunmmio_layout(M, N, K, block_M, block_N, block_K, version, lower_stmt):
    target_name = "Sunmmio"
    target = determine_target(target_name, return_object=True)
    with tvm.target.Target(target):
        mod = matmul(M, N, K, block_M, block_N, block_K, version)
        mod = tvm.tir.transform.BindTarget(target)(mod)
        mod = tilelang.transform.InferSramScope()(mod)
        mod = tilelang.transform.LegalizeSunmmioDataPath()(mod)
        mod = tl.transform.LayoutReducer()(mod)
        mod = tl.transform.SunmmioLayoutInference()(mod)
        mod = tl.transform.LowerTileOp()(mod)
        texts = extract_sunmmio_mma_lines(mod)
        assert len(texts) == len(lower_stmt), f"Expected {len(lower_stmt)} sunmmio_mma statements, got {len(texts)}"
        for i in range(len(texts)):
            assert texts[i] == lower_stmt[i], f"Line {i} mismatch:\n  actual:   {texts[i]}\n  expected: {lower_stmt[i]}"


def gemm_final_out_kernel(gemm=T.gemm_v2, *, mode="last_k", shape=(32, 32), dtype="bfloat16"):
    a_shape = (128, 512)
    b_shape = (512, 128)
    output_shape = (128, 128)
    shard = T.placement.full_shard(0, 1)

    @T.prim_func
    def kernel(
        A: T.MeshTensor(a_shape, shard, T.bfloat16, layout=make_zz_layout(a_shape)),
        B: T.MeshTensor(b_shape, shard, T.bfloat16, layout=make_zz_layout(b_shape)),
        C: T.MeshTensor(output_shape, shard, T.float32, layout=make_zz_layout(output_shape)),
        D: T.MeshTensor(output_shape, shard, T.bfloat16, layout=make_zz_layout(output_shape)),
    ):
        with T.Kernel():
            a = T.alloc_shared((32, 64), T.bfloat16)
            b = T.alloc_shared((64, 32), T.bfloat16)
            c = T.alloc_shared((32, 32), T.float32)
            d = T.alloc_shared(shape, dtype)
            T.clear(c)
            for k in T.serial(2):
                T.copy(A[0:32, k * 64 : (k + 1) * 64], a)
                T.copy(B[k * 64 : (k + 1) * 64, 0:32], b)
                if mode == "legacy":
                    gemm(a, b, c)
                elif mode == "no_predicate":
                    gemm(a, b, c, final_out=d)
                elif mode == "no_destination":
                    gemm(a, b, c, write_final_out=False)
                elif mode == "integer_predicate":
                    gemm(a, b, c, final_out=d, write_final_out=1)
                elif mode == "memory_predicate":
                    gemm(a, b, c, final_out=d, write_final_out=c[0, 0] > 0)
                else:
                    gemm(a, b, c, final_out=d, write_final_out=k == 1)
            if mode == "legacy":
                T.copy(c, C[0:32, 0:32])
            else:
                T.copy(d, D[0 : shape[0], 0:32])

    return kernel


@pytest.mark.parametrize("dispatch", [False, True])
def test_gemm_final_out_requires_v2(monkeypatch, dispatch):
    gemm = T.gemm_v1
    if dispatch:
        monkeypatch.setattr(env, "use_gemm_v1", lambda: True)
        gemm = T.gemm
    assert "suvm.tc.mma" in tl.lower(gemm_final_out_kernel(gemm, mode="legacy"), target="sunmmio").kernel_source
    with pytest.raises(ValueError, match="final_out requires GEMM v2"):
        tl.lower(gemm_final_out_kernel(gemm), target="sunmmio")


@pytest.mark.parametrize(
    ("mode", "message"),
    [
        ("no_predicate", "requires final_out and write_final_out together"),
        ("no_destination", "requires final_out and write_final_out together"),
        ("integer_predicate", "must be a scalar bool"),
        ("memory_predicate", "without memory effects"),
    ],
)
def test_gemm_final_out_requires_paired_arguments_and_scalar_bool(mode, message):
    with pytest.raises(ValueError, match=message):
        tl.lower(gemm_final_out_kernel(mode=mode), target="sunmmio")


@pytest.mark.parametrize(
    ("shape", "dtype", "message"),
    [
        ((64, 32), "bfloat16", "final_out shape must match C"),
        ((32, 32), "float32", "requires BF16 A and B, FP32 C, and BF16 final_out"),
        ((1, 32, 32), "bfloat16", "requires rank-2"),
    ],
)
def test_gemm_final_out_rejects_unsupported_output_tile(shape, dtype, message):
    with pytest.raises(ValueError, match=message):
        tl.lower(gemm_final_out_kernel(shape=shape, dtype=dtype), target="sunmmio")


def test_gemm_final_out_rejects_resolved_mesh_shape_mismatch():
    kernel = gemm_final_out_kernel(shape=(4 * T.nrows(), 32))
    with pytest.raises(tvm.error.InternalError, match=r"final_out shape must match C: C=\[32, 32\], final_out=\[16, 32\]"):
        tl.lower(kernel, target="sunmmio")


def test_gemm_final_out_compiles_when_resolved_mesh_shape_matches(tmp_path):
    kernel = gemm_final_out_kernel(shape=(8 * T.nrows(), 32))
    src = tl.lower(kernel, target="sunmmio").kernel_source
    assert "scf.if" in src
    assert any("suvm.tc.mma" in line and ": !suvm.tile_view<32x32xbf16>" in line for line in src.splitlines())
    result = validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
    assert "llvm.func" in result.stdout
