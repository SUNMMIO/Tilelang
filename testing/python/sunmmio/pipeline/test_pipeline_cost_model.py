"""Scheduling regressions exposed by the A4E cost model."""

import json

import pytest
import tilelang as tl
import tilelang.language as T
from tilelang.layout import make_row_major, make_zz_layout


def _lower_and_read_graph(main, mode, profile, tmp_path, monkeypatch):
    path = tmp_path / "graph.json"
    var = "TL_SUNMMIO_ILP_PROBLEM_JSON" if mode == "ilp" else "TL_SUNMMIO_PIPELINE_GRAPH_JSON"
    monkeypatch.setenv(var, str(path))
    monkeypatch.delenv("TL_SUNMMIO_FASTER", raising=False)
    config = {"tl.sunmmio_pipeline_mode": mode, "tl.sunmmio_cost_model": profile}
    with tl.transform.PassContext(config=config):
        tl.lower(main, target="sunmmio")
    return json.loads(path.read_text())


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_gem5_vector_clear_flag_precedes_both_mma_stripes(mode, tmp_path, monkeypatch):
    shape = (32, 32)
    layout = make_zz_layout(shape)
    rep = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, rep, T.bfloat16, layout=layout),
        B: T.MeshTensor(shape, rep, T.bfloat16, layout=layout),
        Flags: T.MeshTensor((4, 256), rep, T.int32, layout=make_row_major((4, 256))),
        C: T.MeshTensor(shape, rep, T.float32, layout=layout),
    ):
        with T.Kernel():
            a = T.alloc_shared(shape, T.bfloat16)
            b = T.alloc_shared(shape, T.bfloat16)
            c = T.alloc_shared(shape, T.float32)
            source = T.alloc_shared((256,), T.int32, scope="shared.rsram")
            flag = T.alloc_shared((256,), T.int32, scope="shared.rsram")
            T.clear(c)
            T.copy(B, b)
            for k in T.Pipelined(4, num_stages=2):
                T.copy(A, a)
                T.copy(Flags[k, :], source)
                for pos in T.Tiles([256], parallel=True):
                    flag[pos] = source[pos]
                T.gemm(a, b, c, clear_accum=flag[0] != 0)
            T.copy(c, C)

    graph = _lower_and_read_graph(main, mode, "gem5_a4e_2026", tmp_path, monkeypatch)
    commands = graph["commands"]
    if mode == "greedy":
        (store,) = [cmd["id"] for cmd in commands if "flag" in cmd["writes"]]
        stripes = [cmd["id"] for cmd in commands if "flag" in cmd["reads"]]
        edges = {(e["source"], e["target"]): e["distance"] for e in graph["edges"] if e["buffer"] == "flag"}
    else:
        (store,) = [int(i) for i, cmd in commands.items() if "store(flag@" in cmd["name"]]
        stripes = [int(i) for i, cmd in commands.items() if "mma_sunmmio" in cmd["name"]]
        edges = {(src, dst): graph["delta"][f"{src},{dst}"] for src, dst in graph["dep_edges"]}
    assert len(stripes) == 2
    for stripe in stripes:
        assert edges[store, stripe] == 0
    # Greedy records the last reader, ILP accounts for the number of slots.
    assert edges[max(stripes), store] > 0


@pytest.mark.parametrize("profile", ["heuristic", "gem5_a4e_2026"])
def test_ilp_keeps_loop_exit_read_in_single_slot(profile, tmp_path, monkeypatch):
    rep = T.placement.replicated()
    shape = (64, 64)
    layout = make_row_major(shape)

    @T.prim_func
    def main(
        A: T.MeshTensor((256, 64), rep, T.bfloat16, layout=make_zz_layout((256, 64))),
        Out: T.MeshTensor((576, 64), rep, T.bfloat16, layout=make_row_major((576, 64))),
    ):
        with T.Kernel():
            dst = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            other = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            T.annotate_layout({dst: layout, other: layout})
            T.fill(other, 5)
            for i in T.Pipelined(4, num_stages=2):
                T.copy(A[i * 64 : (i + 1) * 64, :], dst)
                T.copy(other, Out[(i + 4) * 64 : (i + 5) * 64, :])
                T.copy(dst, Out[i * 64 : (i + 1) * 64, :])
            T.copy(dst, Out[512:576, :])

    graph = _lower_and_read_graph(main, "ilp", profile, tmp_path, monkeypatch)
    assert "dst" not in graph["versioned_buffers"]
    # The independent layout staging buffer can still use multiple slots.
    assert graph["versioned_buffers"]


@pytest.mark.parametrize("profile", ["heuristic", "gem5_a4e_2026"])
@pytest.mark.parametrize("reload_src", [False, True], ids=["invariant-source", "pipelined-source"])
def test_ilp_transpose_keeps_both_operands_rank_two(profile, reload_src, tmp_path, monkeypatch):
    rep = T.placement.replicated()
    width = 64 if reload_src else 32
    input_shape = (128 if reload_src else 32, width)
    output_shape = (4 * width, 32)

    @T.prim_func
    def main(
        A: T.MeshTensor(input_shape, rep, T.bfloat16, layout=make_zz_layout(input_shape)),
        Out: T.MeshTensor(output_shape, rep, T.bfloat16, layout=make_zz_layout(output_shape)),
    ):
        with T.Kernel():
            src = T.alloc_shared((32, width), T.bfloat16, scope="shared.rsram")
            dst = T.alloc_shared((width, 32), T.bfloat16, scope="shared.rsram")
            T.annotate_layout({src: make_zz_layout((32, width)), dst: make_zz_layout((width, 32))})
            if not reload_src:
                T.copy(A, src)
            for i in T.Pipelined(4, num_stages=2):
                if reload_src:
                    T.copy(A[i * 32 : (i + 1) * 32, :], src)
                T.transpose(src, dst)
                T.copy(dst, Out[i * width : (i + 1) * width, :])

    graph = _lower_and_read_graph(main, "ilp", profile, tmp_path, monkeypatch)
    assert not {"src", "dst"}.intersection(graph["versioned_buffers"])
    # Each consumer must see this iteration's write before the next overwrite.
    for i in range(graph["N"] - 1):
        assert graph["delta"][f"{i},{i + 1}"] == 0
        assert graph["delta"][f"{i + 1},{i}"] == 1


@pytest.mark.parametrize("profile", ["heuristic", "gem5_a4e_2026"])
@pytest.mark.parametrize("mode", ["greedy", "ilp"])
def test_pipelined_natural_exponential(mode, profile, tmp_path, monkeypatch):
    """A vector producer with a real load below exp must keep its dependency."""
    rep = T.placement.replicated()

    @T.prim_func
    def main(x: T.MeshTensor((8192,), rep, T.float32), y: T.MeshTensor((8192,), rep, T.float32)):
        with T.Kernel():
            src = T.alloc_shared((2048,), T.float32, scope="shared.rsram")
            dst = T.alloc_shared((2048,), T.float32, scope="shared.rsram")
            for i in T.Pipelined(4, num_stages=2):
                T.copy(x[i * 2048], src)
                for j in T.Tiles((2048,), parallel=True, tile_size=(512,)):
                    dst[j] = T.exp(-src[j])
                T.copy(dst, y[i * 2048])

    graph = _lower_and_read_graph(main, mode, profile, tmp_path, monkeypatch)
    commands = graph["commands"]
    assert len(commands) >= 3
    if mode == "greedy":
        assert any("dst" in cmd["writes"] and "src" in cmd["reads"] for cmd in commands)
    else:
        assert any("store(dst@" in cmd["name"] for cmd in commands.values())
