"""Pipeline coverage for local bindings in SunMMIO VectorCore tiles."""

import pytest
import tilelang as tl
import tilelang.language as T
from tilelang import tvm
from tilelang.layout import make_zz_layout


@pytest.mark.parametrize(
    ("mode", "planner"),
    [("greedy", "tl.SunmmioPipelinePlanning"), ("ilp", "tl.SunmmioPipelinePlanningILP")],
    ids=["greedy", "ilp"],
)
def test_vectorcore_position_mask_with_let_bindings(mode, planner):
    shape = (128, 64)
    tile = (32, 64)
    placement = T.placement.replicated()
    layout = make_zz_layout(shape)

    @T.prim_func
    def main(
        Input: T.MeshTensor(shape, placement, T.float32, layout=layout),
        Output: T.MeshTensor(shape, placement, T.float32, layout=layout),
    ):
        with T.Kernel():
            score = T.alloc_shared(tile, T.float32, scope="shared.rsram")
            for k in T.Pipelined(4, num_stages=2):
                T.copy(Input[k * 32 : (k + 1) * 32, :], score)
                for row, lane in T.Tiles(tile):
                    block_start = T.Cast(T.float32, k * 64)
                    key_pos = block_start + T.Cast(T.float32, lane)
                    key_active = T.if_then_else(key_pos >= T.Cast(T.float32, 20 + row), T.float32(1), T.float32(0)) * T.if_then_else(
                        key_pos <= T.Cast(T.float32, 204 - row), T.float32(1), T.float32(0)
                    ) > T.float32(0)
                    score[row, lane] = T.if_then_else(key_active, score[row, lane], -T.infinity(T.float32))
                T.copy(score, Output[k * 32 : (k + 1) * 32, :])

    plans = []
    bindings = set()

    @tvm.instrument.pass_instrument
    class CapturePlan:
        def run_after_pass(self, mod, info):
            if info.name != planner:
                return

            def visit(node):
                if isinstance(node, tvm.tir.LetStmt):
                    bindings.add(node.var.name)
                elif isinstance(node, tvm.tir.For) and "tl.sunmmio.pipeline.requested" in node.annotations:
                    plans.append(node.annotations)

            tvm.tir.stmt_functor.post_order_visit(mod["main"].body, visit)

    config = {tl.PassConfigKey.TL_SUNMMIO_PIPELINE_MODE: mode}
    with tl.transform.PassContext(config=config, instruments=[CapturePlan()]):
        artifact = tl.lower(main, target="sunmmio")

    assert {"block_start", "key_pos", "key_active"} <= bindings
    assert len(plans) == 1
    assert bool(plans[0]["tl.sunmmio.pipeline.applied"])
    assert str(plans[0]["tl.sunmmio.pipeline.mode"]) == mode
    assert "tl.sunmmio.pipeline.fallback_reason" not in artifact.device_mod.script()
