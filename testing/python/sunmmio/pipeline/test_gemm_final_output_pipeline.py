"""SUMMA with FP32 accumulation and a final BF16 tensor-core store."""

import pytest
import tilelang as tl
import tilelang.language as T
from tilelang.layout import make_zz_layout

from testing.python.sunmmio.common.codegen_validation import validate_suvm_mlir_with_npuir_opt
from testing.python.sunmmio.common.compile_pipeline import target


BLOCK_M = 32
BLOCK_N = 32
BLOCK_K = 128
MESH = (4, 4)


@target("Sunmmio")
def summa_final_output(k_blocks, *, write_out=True, final_k_from_end=1):
    m = BLOCK_M * MESH[0]
    n = BLOCK_N * MESH[1]
    k = BLOCK_K * MESH[1] * k_blocks
    a_shape, b_shape, c_shape = (m, k), (k, n), (m, n)
    shard = T.placement.full_shard(0, 1)
    has_final_out = write_out is not None

    @T.prim_func
    def main(
        A: T.MeshTensor(a_shape, shard, T.bfloat16, layout=make_zz_layout(a_shape)),
        B: T.MeshTensor(b_shape, shard, T.bfloat16, layout=make_zz_layout(b_shape)),
        Out: T.MeshTensor(c_shape, shard, T.bfloat16, layout=make_zz_layout(c_shape)),
        Acc: T.MeshTensor(c_shape, shard, T.float32, layout=make_zz_layout(c_shape)),
    ):
        with T.Kernel() as _cid:
            a_dist = T.alloc_shared((BLOCK_M, BLOCK_K * T.ncols()), T.bfloat16)
            b_dist = T.alloc_shared((BLOCK_K * T.nrows(), BLOCK_N), T.bfloat16)
            c = T.alloc_shared((BLOCK_M, BLOCK_N), T.float32)
            d = T.alloc_shared((BLOCK_M, BLOCK_N), T.bfloat16)
            local_k_blocks = T.ceildiv(A.local_shape[1], BLOCK_K)
            for bm in T.serial(T.ceildiv(A.local_shape[0], BLOCK_M)):
                for bn in T.serial(T.ceildiv(B.local_shape[1], BLOCK_N)):
                    T.clear(d)
                    for bk in T.Pipelined(local_k_blocks, num_stages=2):
                        T.comm.all_gather(
                            A[bm * BLOCK_M : (bm + 1) * BLOCK_M, bk * BLOCK_K : (bk + 1) * BLOCK_K],
                            a_dist,
                            direction="horizontal",
                            axis=-1,
                        )
                        T.comm.all_gather(
                            B[bk * BLOCK_K : (bk + 1) * BLOCK_K, bn * BLOCK_N : (bn + 1) * BLOCK_N],
                            b_dist,
                            direction="vertical",
                            axis=0,
                        )
                        if has_final_out:
                            T.gemm(
                                a_dist,
                                b_dist,
                                c,
                                clear_accum=(bk == 0),
                                final_out=d,
                                write_final_out=(write_out and bk == local_k_blocks - final_k_from_end),
                            )
                        else:
                            T.gemm(a_dist, b_dist, c, clear_accum=(bk == 0))
                    T.copy(d, Out[bm * BLOCK_M, bn * BLOCK_N])
                    T.copy(c, Acc[bm * BLOCK_M, bn * BLOCK_N])

    return main


def _pass_configs(mode):
    return {
        tl.PassConfigKey.TL_SUNMMIO_PIPELINE_MODE: mode,
        tl.PassConfigKey.TL_SUNMMIO_FASTER: 200,
    }


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("k_blocks", [3, 4])
def test_summa_final_output_pipelines_to_llvm(tmp_path, mode, k_blocks):
    with tl.tvm.transform.PassContext(config=_pass_configs(mode)):
        artifact = tl.lower(summa_final_output(k_blocks), target="sunmmio")

    tir_src = artifact.device_mod.script()
    assert "tl.sunmmio.pipeline.fallback_reason" not in tir_src
    src = artifact.kernel_source
    assert "#suvm.ping_pong<pong>" in src
    acc_allocs = [line for line in src.splitlines() if "suvm.alloc" in line and "memtensor<32x32x" in line]
    assert any("32x32xf32" in line for line in acc_allocs)
    assert any("32x32xbf16" in line for line in acc_allocs)
    assert all("suvm.ping_pong" not in line for line in acc_allocs)
    validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_summa_disabled_final_output_keeps_ordinary_pipeline(tmp_path, mode):
    mma_counts = []
    for case, write_out in [("ordinary", None), ("disabled", False)]:
        with tl.tvm.transform.PassContext(config=_pass_configs(mode)):
            artifact = tl.lower(summa_final_output(4, write_out=write_out), target="sunmmio")

        assert "tl.sunmmio.pipeline.fallback_reason" not in artifact.device_mod.script()
        src = artifact.kernel_source
        assert "#suvm.ping_pong<pong>" in src
        mmas = [line for line in src.splitlines() if "suvm.tc.mma " in line]
        assert mmas
        assert all(line.count("!suvm.tile_view<32x32xf32>") == 2 for line in mmas)
        mma_counts.append(len(mmas))
        validate_suvm_mlir_with_npuir_opt(
            src, tmp_path, mlir_filename=f"{case}.mlir", opt_args=("--verify-each", "--suvm-to-llvm-pipeline")
        )
    assert mma_counts[0] == mma_counts[1]


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_summa_nonfinal_write_falls_back_to_serial(tmp_path, mode):
    with tl.tvm.transform.PassContext(config=_pass_configs(mode)):
        artifact = tl.lower(summa_final_output(4, final_k_from_end=2), target="sunmmio")

    assert "tl.sunmmio.pipeline.fallback_reason" in artifact.device_mod.script()
    assert "unsupported_final_out" in artifact.device_mod.script()
    assert "#suvm.ping_pong<pong>" not in artifact.kernel_source
    validate_suvm_mlir_with_npuir_opt(artifact.kernel_source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
