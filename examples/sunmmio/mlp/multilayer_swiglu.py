"""Canonical SunMMIO multilayer-pipeline example based on production SwiGLU MLP."""

import tilelang
import tilelang.language as T
from tilelang.layout import make_zz_layout, make_zzn_layout


def reference(x, w_upgate, w_down, inner=1280, chunk=320):
    """Independent Torch oracle for the chunk-interleaved up/gate carrier."""
    import torch

    blocks = w_upgate.reshape(w_upgate.shape[0], inner // chunk, 2, chunk)
    w_up = blocks[:, :, 0].reshape(w_upgate.shape[0], inner)
    w_gate = blocks[:, :, 1].reshape(w_upgate.shape[0], inner)
    up = x.float() @ w_up.float()
    gate = x.float() @ w_gate.float()
    mid = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
    return (mid.float() @ w_down.float()).to(torch.bfloat16)


@tilelang.jit(
    target="sunmmio",
    execution_backend="sunmmio",
    pass_configs={
        tilelang.PassConfigKey.TL_SUNMMIO_PIPELINE_MODE: "multilayer_ilp",
        tilelang.PassConfigKey.TL_SUNMMIO_COST_MODEL: "gem5_a4e_2026",
    },
)
def multilayer_swiglu(
    m=512,
    hidden=3584,
    inner=1280,
    block_m=32,
    block_hidden=128,
    block_output=128,
    block_inner=320,
    interleave_chunk=320,
):
    """Build the MLP used by the multilayer finite-horizon and gem5 proof."""
    if block_inner != interleave_chunk:
        raise ValueError("block_inner must match the interleaved carrier chunk")

    activation_placement = T.placement.full_shard(0, 1)
    weight_placement = T.placement.full_shard(0, 1)
    x_shape = (m, hidden)
    upgate_shape = (hidden, 2 * inner)
    down_shape = (inner, hidden)

    @T.prim_func
    def main(
        X: T.MeshTensor(
            x_shape,
            activation_placement,
            T.bfloat16,
            layout=make_zz_layout(x_shape),
        ),
        WUpGate: T.MeshTensor(
            upgate_shape,
            weight_placement,
            T.bfloat16,
            layout=make_zzn_layout(
                upgate_shape,
                axes=(0, 1),
                block_shape=(32, 32),
                cluster_shape=(block_hidden // 32, 2 * block_inner // 32),
            ),
        ),
        WDown: T.MeshTensor(
            down_shape,
            weight_placement,
            T.bfloat16,
            layout=make_zzn_layout(
                down_shape,
                axes=(0, 1),
                block_shape=(32, 32),
                cluster_shape=(block_inner // 32, block_output // 32),
            ),
        ),
        Y: T.MeshTensor(
            x_shape,
            activation_placement,
            T.bfloat16,
            layout=make_zz_layout(x_shape),
        ),
    ):
        with T.Kernel(T.mesh_ncores()):
            x_panel = T.alloc_shared((block_m, block_hidden * T.mesh_ncols()), T.bfloat16)
            upgate_panel = T.alloc_shared((block_hidden * T.mesh_nrows(), 2 * block_inner), T.bfloat16)
            projection = T.alloc_shared((block_m, 2 * block_inner), T.float32, scope="shared.rsram")
            mid_local = T.alloc_shared((block_m, block_inner), T.bfloat16, scope="shared.rsram")
            mid_panel = T.alloc_shared((block_m, block_inner * T.mesh_ncols()), T.bfloat16)
            down_panel = T.alloc_shared((block_inner * T.mesh_nrows(), block_output), T.bfloat16)
            out = T.alloc_shared((block_m, block_output), T.float32, scope="shared.rsram")
            out_bf16 = T.alloc_shared((block_m, Y.local_shape[1]), T.bfloat16, scope="shared.rsram")

            # Parent pipeline: jointly schedules compact phases exported by
            # both child pipelines around the VectorCore command.
            for bm in T.Pipelined(X.local_shape[0] // block_m, num_stages=2):
                # Up/Gate child: exports prologue, repeated body, and epilogue.
                for bk in T.Pipelined(X.local_shape[1] // block_hidden, num_stages=2):
                    T.comm.all_gather(
                        X[
                            bm * block_m : (bm + 1) * block_m,
                            bk * block_hidden : (bk + 1) * block_hidden,
                        ],
                        x_panel,
                        direction="horizontal",
                        axis=-1,
                    )
                    T.comm.all_gather(
                        WUpGate[
                            bk * block_hidden : (bk + 1) * block_hidden,
                            0 : 2 * block_inner,
                        ],
                        upgate_panel,
                        direction="vertical",
                        axis=0,
                    )
                    T.gemm(
                        x_panel,
                        upgate_panel,
                        projection,
                        clear_accum=bk == 0,
                    )

                # T.Tiles stays one VectorCore command in the parent graph.
                for i, j in T.Tiles((block_m, block_inner), parallel=True):
                    up = projection[i, j]
                    gate = projection[i, block_inner + j]
                    sigmoid = T.float32(1) / (T.float32(1) + T.exp(-gate))
                    mid_local[i, j] = T.Cast(T.bfloat16, gate * sigmoid * up)

                T.comm.all_gather(mid_local, mid_panel, direction="horizontal", axis=-1)

                # Down child: also exports only three compact phases.  The two
                # children therefore contribute at most six parent nodes;
                # VectorCore and boundary transfers stay as sibling commands.
                for bh in T.Pipelined(Y.local_shape[1] // block_output, num_stages=2):
                    T.comm.all_gather(
                        WDown[
                            0:block_inner,
                            bh * block_output : (bh + 1) * block_output,
                        ],
                        down_panel,
                        direction="vertical",
                        axis=0,
                    )
                    T.gemm(mid_panel, down_panel, out, clear_accum=True)
                    for i, j in T.Tiles((block_m, block_output), parallel=True):
                        out_bf16[i, bh * block_output + j] = T.Cast(T.bfloat16, out[i, j])

                T.copy(
                    out_bf16,
                    Y[bm * block_m : (bm + 1) * block_m, :],
                )

    return main


def compile_example(**kwargs):
    """Compile with the public multilayer mode selected explicitly."""
    return multilayer_swiglu(**kwargs)


if __name__ == "__main__":
    compile_example()
