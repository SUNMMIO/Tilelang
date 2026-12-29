"""Explicit whole-panel SRAM reuse from the frontend through SUVM lowering."""

import re

import pytest
import tilelang as tl
import tilelang.language as T
from tilelang import tvm
from tilelang.engine.lower import canon_target_host, lower
from tilelang.engine.phase import LowerAndLegalize, OptimizeForTarget
from tilelang.layout import make_zz_layout
from tilelang.layout.cute_layout import CuteLayout
from tilelang.utils.target import determine_target
from tvm import tir

from testing.python.sunmmio.common.codegen_validation import validate_suvm_mlir_with_npuir_opt

BANK = "tl.sunmmio_alloc_ping_pong"
GROUP = "tl.sunmmio_alloc_reuse_group"
GROUP_ID = "tl.sunmmio_reuse_group_id"
BYTES = "tl.sunmmio_reuse_bytes"
BACKING = "tl.sunmmio_reuse_backing"


def _target():
    target = tvm.target.Target(determine_target("sunmmio", return_object=True))
    return tvm.target.Target(target, tvm.target.Target.canon_target(canon_target_host(target, None)))


def _allocs(f):
    result = {}

    def visit(node):
        if isinstance(node, tir.Allocate):
            result[node.buffer_var.name] = node

    tir.stmt_functor.post_order_visit(f.body, visit)
    return result


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"reuse_group": ""}, "non-empty string"),
        ({"reuse_group": "  "}, "non-empty string"),
        ({"reuse_group": 5}, "non-empty string"),
        ({"bank": None}, "explicit.*bank"),
        ({"bank": "either"}, "invalid SunMMIO SRAM bank"),
        ({"scope": "shared.rsram"}, "bank requires"),
        ({"scope": "shared.dyn"}, "bank requires"),
        ({"dtype": "float32"}, "bfloat16"),
    ],
)
def test_invalid_frontend_group(kwargs, error):
    options = dict(scope="shared.asram", bank="ping", dtype=T.bfloat16, reuse_group="a")
    options.update(kwargs)
    with pytest.raises(ValueError, match=error):
        T.alloc_shared((32, 32), **options)


def _two_gemms(second_k=32, second_bank="ping", group="p"):
    place = T.placement.full_shard(0, 1)
    x_shape = (128, 256)
    w_shape = (256, 128)
    y_shape = (128, 128)

    @T.prim_func
    def main(
        X: T.MeshTensor(x_shape, place, T.bfloat16, layout=make_zz_layout(x_shape)),
        W: T.MeshTensor(w_shape, place, T.bfloat16, layout=make_zz_layout(w_shape)),
        Y: T.MeshTensor(y_shape, place, T.float32, layout=make_zz_layout(y_shape)),
    ):
        with T.Kernel(T.mesh_ncores()):
            c = T.alloc_shared((32, 32), T.float32, scope="shared.rsram")
            with T.block("first"):
                a = T.alloc_shared((32, 32 * T.mesh_ncols()), T.bfloat16, scope="shared.asram", bank="ping", reuse_group=group)
                b = T.alloc_shared((32 * T.mesh_nrows(), 32), T.bfloat16, scope="shared.wsram", bank="ping", reuse_group=group)
                T.comm.all_gather(X[0:32, 0:32], a, direction="horizontal", axis=-1)
                T.comm.all_gather(W[0:32, 0:32], b, direction="vertical", axis=0)
                T.gemm(a, b, c, clear_accum=True)
            with T.block("second"):
                h = T.alloc_shared((32, second_k * T.mesh_ncols()), T.bfloat16, scope="shared.asram", bank=second_bank, reuse_group=group)
                d = T.alloc_shared((second_k * T.mesh_nrows(), 32), T.bfloat16, scope="shared.wsram", bank=second_bank, reuse_group=group)
                T.comm.all_gather(X[0:32, 0:second_k], h, direction="horizontal", axis=-1)
                T.comm.all_gather(W[0:second_k, 0:32], d, direction="vertical", axis=0)
                T.gemm(h, d, c)
            T.copy(c, Y[0:32, 0:32])

    return main


def test_manual_groups_cross_blocks_and_keep_distinct_logical_buffers():
    target = _target()
    with target:
        mod = LowerAndLegalize(tvm.IRModule({"main": _two_gemms()}), target)
        mod = OptimizeForTarget(mod, target)
    (device,) = [f for f in mod.functions.values() if f.attrs.get("tl.sunmmio_reuse_group_count")]
    assert int(device.attrs["tl.sunmmio_reuse_group_count"]) == 2
    allocs = _allocs(device)
    assert set(allocs) >= {"a", "b", "h", "d"}
    for pair in (("a", "h"), ("b", "d")):
        x, y = [allocs[name] for name in pair]
        assert not x.buffer_var.same_as(y.buffer_var)
        assert x.annotations[GROUP] == y.annotations[GROUP] == "p"
        assert int(x.annotations[GROUP_ID]) == int(y.annotations[GROUP_ID])
        assert int(x.annotations[BYTES]) == int(y.annotations[BYTES]) == 8192
        assert sum(int(a.annotations[BACKING]) for a in (x, y)) == 1
    assert int(allocs["a"].annotations[GROUP_ID]) != int(allocs["b"].annotations[GROUP_ID])
    assert GROUP_ID not in allocs["c"].annotations


@pytest.mark.parametrize("bank", ["ping", "pong"])
def test_codegen_reuses_later_backing_across_sibling_blocks(bank, tmp_path):
    # The second block declares both larger panels. Each root must dominate
    # the views in the first block and preserve the selected physical bank.
    with _target() as target:
        src = lower(_two_gemms(second_k=64, second_bank=bank), target=target).kernel_source
    lines = src.splitlines()
    casts = [line for line in lines if "suvm.reinterpret_cast " in line]
    assert len(casts) == 4
    for space, small, large in [("asram", "32x128", "32x256"), ("wsram", "128x32", "256x32")]:
        roots = [line for line in lines if "suvm.alloc()" in line and f"memory_space<{space}>" in line]
        assert len(roots) == (1 if bank == "ping" else 2)
        views = [line for line in casts if f"memory_space<{space}>" in line]
        assert len(views) == 2
        for view, requested, shape in zip(views, ("ping", bank), (small, large)):
            (root,) = [line for line in roots if f"ping_pong<{requested}>" in line]
            assert f"reinterpret_cast {root.split()[0]} offsets" in view
            assert f"-> !suvm.memtensor<{shape}xbf16" in view
            assert lines.index(root) < lines.index(view)
            if bank == "ping":
                assert f"!suvm.memtensor<{large}xbf16" in root
    llvm = validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline")).stdout
    for space in ("asram", "wsram"):
        size = 16384 if bank == "ping" else 8192
        assert re.search(rf"@sunmmio_{space}_ping_buf.*!llvm.array<{size} x i8>", llvm)
        if bank == "pong":
            assert re.search(rf"@sunmmio_{space}_pong_buf.*!llvm.array<16384 x i8>", llvm)


def test_codegen_ungrouped_keeps_independent_allocations():
    with _target() as target:
        src = lower(_two_gemms(group=None), target=target).kernel_source
    assert "suvm.reinterpret_cast" not in src
    assert src.count("suvm.alloc() {suvm.ping_pong") == 4


def _region(buf, mode, rows=None):
    return tir.Call(
        "handle",
        tvm.ir.Op.get("tl.tileop.region"),
        [tir.BufferLoad(buf, [0, 0]), mode, rows if rows is not None else buf.shape[0], buf.shape[1]],
    )


def _copy(src, dst, rows=None):
    marker = tir.Call("handle", tvm.ir.Op.get("tl.odma_unit"), [tir.StringImm("odma0")])
    return tir.Evaluate(
        tir.Call(
            "handle",
            tvm.ir.Op.get("tl.dma_copy"),
            [_region(src, 1, dst.shape[0] if rows is None else rows), _region(dst, 2, rows), 0, marker],
        )
    )


def _gemm(a, w, out):
    return tir.Evaluate(
        tir.Call(
            "handle",
            tvm.ir.Op.get("tl.mma_sunmmio"),
            [_region(a, 1), _region(w, 1, 32), _region(out, 3), *[tir.const(False, "bool") for _ in range(3)], 0],
        )
    )


def _panels(body, *, bank="ping", group="w", shape=(64, 32), layout=None, versioned=False):
    def buf(name, scope, dims=(32, 32)):
        return tir.decl_buffer(dims, "bfloat16", name=name, scope=scope)

    x = buf("x", "global", shape)
    a = buf("a", "shared.asram")
    c = buf("c", "shared.rsram")
    w = buf("w", "shared.wsram")
    d = buf("d", "shared.wsram", shape)
    stmt = body(x, a, w, d, c)
    for panel, phase, label in [(d, bank, group), (w, "ping", "w")]:
        attrs = {BANK: phase}
        if label is not None:
            attrs[GROUP] = label
        if panel is d and versioned:
            attrs["tl.sunmmio_bank_version_axis"] = 0
        stmt = tir.Allocate(panel.data, panel.dtype, panel.shape, True, tir.DeclBuffer(panel, stmt), annotations=attrs)
    f = tir.PrimFunc([x.data, a.data, c.data], stmt).with_attr("tir.is_global_func", True)
    if layout is not None:
        f = f.with_attr("layout_map", {w: layout})
    return tir.transform.BindTarget(_target())(tvm.IRModule({"main": f}))


def _resolve(mod):
    return tl.transform.ResolveSunmmioReuseGroups()(mod)


def _ops(mod):
    ops = []

    def collect(n):
        if isinstance(n, tir.Evaluate) and isinstance(n.value, tir.Call):
            op = n.value.op.name
            ops.append(int(n.value.args[0]) if op == "tl.sunmmio_sync" else op)

    tir.stmt_functor.post_order_visit(mod["main"].body, collect)
    return ops


def _handoff(x, a, w, d, c):
    return tir.SeqStmt([_copy(x, w), _gemm(a, w, c), _copy(x, d)])


@pytest.mark.parametrize("bank,group,shared", [("ping", "w", True), ("pong", "w", False), ("ping", "other", False), ("ping", None, False)])
def test_group_identity_and_wait_before_overwrite(bank, group, shared):
    mod = _resolve(_panels(_handoff, bank=bank, group=group))
    allocs = _allocs(mod["main"])
    w, d = allocs["w"].annotations, allocs["d"].annotations
    assert int(w[BYTES]) == (4096 if shared else 2048)
    assert bool(w[BACKING]) is not shared
    if group is not None:
        assert (int(w[GROUP_ID]) == int(d[GROUP_ID])) == shared
        assert bool(d[BACKING])
    else:
        assert GROUP_ID not in d
    ops = _ops(tl.transform.InjectSunmmioSync()(mod))
    pos = ops.index("tl.mma_sunmmio")
    assert ops[pos + 1] == (4 if shared else "tl.dma_copy")


def test_group_capacity_includes_layout_padding():
    layout = CuteLayout([32, 32], [32, 32], [128, 1], [1, 1])._inner
    allocs = _allocs(_resolve(_panels(_handoff, layout=layout))["main"])
    assert int(allocs["w"].annotations[BYTES]) == (31 * 128 + 32) * 2
    assert bool(allocs["w"].annotations[BACKING])


@pytest.mark.parametrize("shape,match", [((32768, 32), "bank capacity"), ((tir.Var("n", "int32"), 32), "static positive")])
def test_reject_bad_extent(shape, match):
    with pytest.raises(tvm.error.InternalError, match=match):
        _resolve(_panels(_handoff, shape=shape))


def test_read_after_ownership_change_fails():
    def stale(x, a, w, d, c):
        return tir.SeqStmt([_copy(x, w), _copy(x, d), _gemm(a, w, c)])

    with pytest.raises(tvm.error.InternalError, match="reuse_group.*read of w"):
        _resolve(_panels(stale))


def test_incomplete_refill_fails():
    with pytest.raises(tvm.error.InternalError, match="full write"):
        _resolve(_panels(lambda x, a, w, d, c: tir.SeqStmt([_copy(x, w), _copy(x, d, 32)])))


@pytest.mark.parametrize("n", [1, 2, 3])
def test_loop_carried_old_value(n):
    def carried(x, a, w, d, c):
        loop = tir.For(tir.Var("i", "int32"), 0, n, tir.ForKind.SERIAL, tir.SeqStmt([_gemm(a, w, c), _copy(x, d)]))
        return tir.SeqStmt([_copy(x, w), loop])

    if n == 1:
        _resolve(_panels(carried))
    else:
        with pytest.raises(tvm.error.InternalError, match="reuse_group.*read of w"):
            _resolve(_panels(carried))


def test_reject_conditional_initialization():
    def maybe_refill(x, a, w, d, c):
        i = tir.Var("i", "int32")
        return tir.For(
            i,
            0,
            4,
            tir.ForKind.SERIAL,
            tir.SeqStmt(
                [
                    tir.IfThenElse(i == 0, _copy(x, w), None),
                    _gemm(a, w, c),
                    _copy(x, d),
                ]
            ),
        )

    with pytest.raises(tvm.error.InternalError, match="read of w"):
        _resolve(_panels(maybe_refill))


def test_loop_requires_sync_on_reuse_at_backedge():
    def repeat(x, a, w, d, c):
        return tir.For(
            tir.Var("i", "int32"), 0, 4, tir.ForKind.SERIAL, tir.SeqStmt([_copy(x, w), _gemm(a, w, c), _copy(x, d), _gemm(a, d, c)])
        )

    mod = tl.transform.InjectSunmmioSync()(_resolve(_panels(repeat)))
    assert _ops(mod) == ["tl.dma_copy", 1, "tl.mma_sunmmio", 4] * 2


def test_group_metadata_removed_with_dead_allocations():
    def unused(x, a, w, d, c):
        return _copy(x, w)

    mod = _panels(unused)
    f = mod["main"]
    grouped = {node.buffer_var: "w" for node in _allocs(f).values()}
    mod = tvm.IRModule({"main": f.with_attr(GROUP, grouped)})
    mod = tl.transform.RemoveUnusedSunmmioAllocations()(mod)
    assert [v.name for v in mod["main"].attrs[GROUP]] == ["w"]
    live = _allocs(_resolve(mod)["main"])
    assert set(live) == {"w"}
    assert int(live["w"].annotations[BYTES]) == 2048


def test_no_annotation_is_noop():
    f = tir.PrimFunc([], tir.Evaluate(0))
    mod = tvm.IRModule({"main": f})
    tvm.ir.assert_structural_equal(_resolve(mod), mod)


def test_alias_dependency_at_loop_entry():
    def refill_in_loop(x, a, w, d, c):
        loop = tir.For(tir.Var("i", "int32"), 0, 4, tir.ForKind.SERIAL, _copy(x, d))
        return tir.SeqStmt([_copy(x, w), _gemm(a, w, c), loop])

    mod = tl.transform.InjectSunmmioSync()(_resolve(_panels(refill_in_loop)))
    assert _ops(mod)[:5] == ["tl.dma_copy", 1, "tl.mma_sunmmio", 4, "tl.dma_copy"]


def test_revisit_after_full_refill():
    def refill(x, a, w, d, c):
        return tir.SeqStmt([_copy(x, w), _gemm(a, w, c), _copy(x, d), _gemm(a, d, c), _copy(x, w), _gemm(a, w, c)])

    resolved = _resolve(_panels(refill))
    tvm.ir.assert_structural_equal(_resolve(resolved), resolved)


def test_unresolved_allocation_rejects_missing_bank():
    @T.prim_func
    def bad():
        with T.Kernel(1):
            w = T.alloc_shared((32, 32), T.bfloat16, scope="shared.wsram")
            T.block_attr({"tl.sunmmio_alloc_reuse_group": {w.data: "p"}})
            T.evaluate(0)

    with pytest.raises(tvm.error.InternalError, match="requires explicit bank"):
        tl.transform.LowerOpaqueBlock()(tvm.IRModule({"main": bad}))


def test_complete_batched_weight_refill(tmp_path):
    shape, weights = (2, 16, 32), (2, 32, 32)
    p = T.placement.replicated()
    layout = make_zz_layout(shape, [1, 2], (32, 32))
    w_layout = make_zz_layout(weights, [1, 2], (32, 32))

    @T.prim_func
    def main(
        X: T.MeshTensor(shape, p, T.bfloat16, layout=layout),
        W0: T.MeshTensor(weights, p, T.bfloat16, layout=w_layout),
        W1: T.MeshTensor(weights, p, T.bfloat16, layout=w_layout),
        Y: T.MeshTensor(shape, p, T.float32, layout=layout),
    ):
        with T.Kernel(T.mesh_ncores()):
            a = T.alloc_shared(shape, T.bfloat16, scope="shared.asram", bank="ping")
            b = T.alloc_shared(weights, T.bfloat16, scope="shared.wsram", bank="ping", reuse_group="w")
            d = T.alloc_shared(weights, T.bfloat16, scope="shared.wsram", bank="ping", reuse_group="w")
            c = T.alloc_shared(shape, T.float32, scope="shared.rsram")
            T.copy(X, a)
            T.copy(W0, b)
            T.gemm(a, b, c, clear_accum=True)
            T.copy(W1, d)
            T.gemm(a, d, c)
            T.copy(c, Y)

    with _target() as target:
        src = lower(main, target=target).kernel_source
    assert src.count("suvm.reinterpret_cast ") == 2
    llvm = validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline")).stdout
    assert re.search(r"@sunmmio_wsram_ping_buf.*!llvm.array<4096 x i8>", llvm)


@pytest.mark.parametrize("case", ["missing", "duplicate", "reversed", "partial", "read", "other_owner"])
def test_split_refill_must_cover_every_matrix_before_use(case):
    def body(x, a, w, d, c):
        def matrix(batch, rows=32):
            def region(buf, mode):
                return tir.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [tir.BufferLoad(buf, [batch, 0, 0]), mode, 1, rows, 32])

            return tir.Evaluate(tir.Call("handle", tvm.ir.Op.get("tl.dma_copy"), [region(x, 1), region(d, 2), 0]))

        ops = [matrix(0)]
        if case == "read":
            ops.append(tir.Evaluate(tir.BufferLoad(d, [0, 0, 0])))
        if case == "other_owner":
            ops.append(_copy(a, w))
        if case != "missing":
            ops.append(matrix(0 if case == "duplicate" else 1, 16 if case == "partial" else 32))
        if case == "reversed":
            ops.reverse()
        return tir.SeqStmt(ops + [tir.Evaluate(tir.BufferLoad(d, [1, 0, 0]))])

    with pytest.raises(tvm.error.InternalError, match="full write"):
        _resolve(_panels(body, shape=(2, 32, 32)))


@pytest.mark.parametrize("vertical", [True, False])
@pytest.mark.parametrize("partial", [True, False])
def test_single_participant_gather(vertical, partial, tmp_path):
    rows, cols = (1, 4) if vertical else (4, 1)
    target = determine_target(f"llvm -mcpu=sunmmio-a4e -mattr=device_mesh_nrow_{rows},device_mesh_ncol_{cols}", return_object=True)
    shape = (32, 32)
    layout = make_zz_layout(shape)
    scope = "shared.wsram" if vertical else "shared.asram"

    @T.prim_func
    def main(W: T.MeshTensor(shape, T.placement.replicated(), T.bfloat16, layout=layout)):
        with T.Kernel(T.mesh_ncores()):
            panel = T.alloc_shared((64 if partial else 32, 32), T.bfloat16, scope=scope, bank="ping", reuse_group="p")
            if vertical:
                T.comm.all_gather(W, panel[0:32, :], direction="vertical", axis=0)
            else:
                T.comm.all_gather(W, panel[0:32, :], direction="horizontal", axis=-1)

    with tvm.target.Target(target):
        if partial:
            with pytest.raises(tvm.error.InternalError, match="full write"):
                lower(main, target=target)
            return
        src = lower(main, target=target).kernel_source
    assert "suvm.reinterpret_cast" in src
    validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("stages", [2, 3, 4])
def test_pipeline_slots_are_independent_of_batch(mode, stages, tmp_path):
    p = T.placement.replicated()
    tile = (32, 32)
    weights = (256, 32)

    @T.prim_func
    def main(
        A: T.MeshTensor(tile, p, T.bfloat16, layout=make_zz_layout(tile)),
        W: T.MeshTensor(weights, p, T.bfloat16, layout=make_zz_layout(weights)),
        Y: T.MeshTensor(tile, p, T.float32, layout=make_zz_layout(tile)),
    ):
        with T.Kernel():
            a = T.alloc_shared(tile, T.bfloat16, scope="shared.asram")
            b = T.alloc_shared(tile, T.bfloat16, scope="shared.wsram", bank="ping", reuse_group="w")
            d = T.alloc_shared(tile, T.bfloat16, scope="shared.wsram", bank="ping", reuse_group="w")
            c = T.alloc_shared(tile, T.float32, scope="shared.rsram")
            T.copy(A, a)
            for i in T.Pipelined(8, num_stages=stages):
                T.copy(W[i * 32, 0], b)
                T.gemm(a, b, c, clear_accum=i == 0)
            for j in T.Pipelined(8, num_stages=stages):
                T.copy(W[j * 32, 0], d)
                T.gemm(a, d, c)
            T.copy(c, Y)

    with tvm.transform.PassContext(config={"tl.sunmmio_pipeline_mode": mode}):
        src = lower(main, target="sunmmio").kernel_source
    assert src.count("suvm.reinterpret_cast ") == 4
    validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))


@pytest.mark.parametrize("case", ["unfilled", "switch", "branch", "partial", "span"])
def test_versioned_panel_requires_refill_of_each_read_slot(case):
    def body(x, a, w, d, c):
        def region(buf, mode, slot, rows=32, slots=1):
            return tir.Call("handle", tvm.ir.Op.get("tl.tileop.region"), [tir.BufferLoad(buf, [slot, 0, 0]), mode, slots, rows, 32])

        def fill(slot, rows=32):
            return tir.Evaluate(tir.Call("handle", tvm.ir.Op.get("tl.dma_copy"), [region(x, 1, slot, rows), region(d, 2, slot, rows), 0]))

        ops = [fill(0)]
        if case == "switch":
            ops.extend([fill(1), _copy(a, w), fill(0)])
        elif case == "branch":
            ops.append(tir.IfThenElse(tir.Var("flag", "bool"), fill(1), None))
        elif case == "partial":
            ops.append(fill(1, 16))
        read = region(d, 1, 0, slots=2) if case == "span" else region(d, 1, 1)
        return tir.SeqStmt([*ops, tir.Evaluate(read)])

    with pytest.raises(tvm.error.InternalError, match="full refill|full write|single pipeline slot"):
        _resolve(_panels(body, shape=(2, 32, 32), versioned=True))
