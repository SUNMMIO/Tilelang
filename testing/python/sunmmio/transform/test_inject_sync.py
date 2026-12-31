import pytest
import tilelang
from tilelang import tvm
from tilelang.utils.target import determine_target


def _target():
    target = determine_target("Sunmmio", return_object=True)
    target_host = "llvm" if tvm.runtime.enabled("llvm") else "c"
    return tvm.target.Target(target, tvm.target.Target.canon_target(target_host))


def _pointer_var(name, dtype="bfloat16", scope="shared.rsram"):
    return tvm.tir.Var(
        name,
        tvm.ir.PointerType(tvm.ir.PrimType(dtype), scope),
    )


def _region(buffer, access):
    return _region_slice(buffer, access, 0, 32)


def _region_slice(buffer, access, row, rows):
    return tvm.tir.call_intrin(
        "handle",
        tvm.ir.Op.get("tl.tileop.region"),
        tvm.tir.BufferLoad(
            buffer,
            [tvm.tir.IntImm("int32", row), tvm.tir.IntImm("int32", 0)],
        ),
        tvm.tir.IntImm("int32", access),
        tvm.tir.IntImm("int32", rows),
        tvm.tir.IntImm("int32", 32),
    )


def _region_at(buffer, access, row, col, rows=32, cols=32):
    return tvm.tir.call_intrin(
        "handle",
        tvm.ir.Op.get("tl.tileop.region"),
        tvm.tir.BufferLoad(buffer, [row, col]),
        tvm.tir.IntImm("int32", access),
        tvm.tir.IntImm("int32", rows),
        tvm.tir.IntImm("int32", cols),
    )


def _broadcast(
    src,
    dst,
    *,
    direction=0,
    mask=15,
    src_offset_byte=0,
    src_core=None,
):
    return _broadcast_regions(
        _region(src, 1),
        _region(dst, 2),
        direction=direction,
        mask=mask,
        src_offset_byte=src_offset_byte,
        src_core=src_core,
    )


def _broadcast_regions(
    src_region,
    dst_region,
    *,
    direction=0,
    mask=15,
    src_offset_byte=0,
    src_core=None,
):
    args = [
        src_region,
        dst_region,
        tvm.tir.IntImm("int32", direction),
        mask if isinstance(mask, tvm.tir.PrimExpr) else tvm.tir.IntImm("int64", mask),
        mask if isinstance(mask, tvm.tir.PrimExpr) else tvm.tir.IntImm("int64", mask),
        tvm.tir.IntImm("int64", -1),
        mask if isinstance(mask, tvm.tir.PrimExpr) else tvm.tir.IntImm("int64", mask),
        tvm.tir.IntImm("int32", src_offset_byte),
    ]
    if src_core is not None:
        args.append(src_core if isinstance(src_core, tvm.tir.PrimExpr) else tvm.tir.IntImm("int32", src_core))
    return tvm.tir.Evaluate(tvm.tir.Call("handle", tvm.ir.Op.get("tl.broadcast_"), args))


def _dma(src, dst, *, unit="odma0", src_offset_byte=0):
    return _dma_regions(
        _region(src, 1),
        _region(dst, 2),
        unit=unit,
        src_offset_byte=src_offset_byte,
    )


def _dma_regions(src_region, dst_region, *, unit="odma0", src_offset_byte=0):
    unit_marker = tvm.tir.Call(
        "handle",
        tvm.ir.Op.get("tl.odma_unit"),
        [tvm.tir.StringImm(unit)],
    )
    return tvm.tir.Evaluate(
        tvm.tir.Call(
            "handle",
            tvm.ir.Op.get("tl.dma_copy"),
            [
                src_region,
                dst_region,
                tvm.tir.IntImm("int32", src_offset_byte),
                unit_marker,
            ],
        )
    )


def _dist_put(src, dst):
    return tvm.tir.Evaluate(
        tvm.tir.Call(
            "handle",
            tvm.ir.Op.get("tl.dist_put_"),
            [
                _region(src, 1),
                _region(dst, 2),
                tvm.tir.IntImm("int32", 1),
                tvm.tir.StringImm("sram_flagreg_inc"),
                tvm.tir.IntImm("int32", 0),
                tvm.tir.IntImm("uint8", 0),
            ],
        )
    )


def _mx_compound(op_name, src, dst):
    if op_name == "tl.mx_pack":
        regions = [_region(src, 1), _region(src, 1), _region(dst, 2)]
    else:
        assert op_name == "tl.mx_unpack"
        regions = [_region(src, 1), _region(dst, 2), _region(dst, 2)]
    return tvm.tir.Evaluate(tvm.tir.Call("handle", tvm.ir.Op.get(op_name), regions))


def _make_module(statements, *, with_thread_extent=True, is_global=True, dtype="bfloat16"):
    src_data = _pointer_var("src", dtype=dtype)
    dst_data = _pointer_var("dst", dtype=dtype)
    src = tvm.tir.decl_buffer((32, 32), dtype, name="src", data=src_data, scope="shared.rsram")
    dst = tvm.tir.decl_buffer((32, 32), dtype, name="dst", data=dst_data, scope="shared.rsram")
    body_stmts = statements(src, dst)
    if not isinstance(body_stmts, list):
        body_stmts = [body_stmts]
    body = body_stmts[0] if len(body_stmts) == 1 else tvm.tir.SeqStmt(body_stmts)
    body = tvm.tir.DeclBuffer(src, tvm.tir.DeclBuffer(dst, body))
    if with_thread_extent:
        block = tvm.te.thread_axis("blockIdx.x")
        body = tvm.tir.AttrStmt(block, "thread_extent", tvm.tir.IntImm("int32", 16), body)
    func = tvm.tir.PrimFunc([src_data, dst_data], body).with_attr("global_symbol", "main")
    if is_global:
        func = func.with_attr("tir.is_global_func", True)
    mod = tvm.IRModule({"main": func})
    return tvm.tir.transform.BindTarget(_target())(mod)


def _make_physical_view_module(second_offset, *, first_src_offset_byte=0):
    source_data = _pointer_var("source", scope="global")
    backing_data = _pointer_var("backing")
    sink_data = _pointer_var("sink", scope="shared.asram")
    source = tvm.tir.decl_buffer(
        (32, 32),
        "bfloat16",
        name="source",
        data=source_data,
        scope="global",
    )
    first = tvm.tir.decl_buffer(
        (32, 32),
        "bfloat16",
        name="first",
        data=backing_data,
        elem_offset=0,
        scope="shared.rsram",
    )
    second = tvm.tir.decl_buffer(
        (32, 32),
        "bfloat16",
        name="second",
        data=backing_data,
        elem_offset=second_offset,
        scope="shared.rsram",
    )
    sink = tvm.tir.decl_buffer(
        (32, 32),
        "bfloat16",
        name="sink",
        data=sink_data,
        scope="shared.asram",
    )
    if first_src_offset_byte:
        operations = [
            _dma(first, sink, unit="odma1", src_offset_byte=first_src_offset_byte),
            _dma(source, second, unit="odma0"),
        ]
    else:
        operations = [
            _dma(source, first, unit="odma0"),
            _dma(second, sink, unit="odma1"),
        ]
    body = tvm.tir.SeqStmt(operations)
    for buffer in reversed([source, first, second, sink]):
        body = tvm.tir.DeclBuffer(buffer, body)
    function = (
        tvm.tir.PrimFunc([source_data, backing_data, sink_data], body)
        .with_attr("global_symbol", "main")
        .with_attr("tir.is_global_func", True)
    )
    return tvm.tir.transform.BindTarget(_target())(tvm.IRModule({"main": function}))


def _make_same_buffer_offset_module(src_offset_byte, *, stage_stride=None):
    source_data = _pointer_var("source", scope="global")
    backing_data = _pointer_var("backing")
    sink_data = _pointer_var("sink", scope="shared.asram")
    source = tvm.tir.decl_buffer((1, 32, 32), "bfloat16", name="source", data=source_data, scope="global")
    backing_kwargs = {
        "name": "backing",
        "data": backing_data,
        "scope": "shared.rsram",
    }
    if stage_stride is not None:
        backing_kwargs["strides"] = [stage_stride, 32, 1]
    backing = tvm.tir.decl_buffer((2, 32, 32), "bfloat16", **backing_kwargs)
    sink = tvm.tir.decl_buffer(
        (1, 32, 32),
        "bfloat16",
        name="sink",
        data=sink_data,
        scope="shared.asram",
    )

    def region(buffer, access, stage):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.tileop.region"),
            tvm.tir.BufferLoad(buffer, [stage, 0, 0]),
            tvm.tir.IntImm("int32", access),
            tvm.tir.IntImm("int32", 1),
            tvm.tir.IntImm("int32", 32),
            tvm.tir.IntImm("int32", 32),
        )

    body = tvm.tir.SeqStmt(
        [
            _dma_regions(
                region(backing, 1, 0),
                region(sink, 2, 0),
                unit="odma1",
                src_offset_byte=src_offset_byte,
            ),
            _dma_regions(
                region(source, 1, 0),
                region(backing, 2, 1),
                unit="odma0",
            ),
        ]
    )
    for buffer in reversed([source, backing, sink]):
        body = tvm.tir.DeclBuffer(buffer, body)
    function = (
        tvm.tir.PrimFunc([source_data, backing_data, sink_data], body)
        .with_attr("global_symbol", "main")
        .with_attr("tir.is_global_func", True)
    )
    return tvm.tir.transform.BindTarget(_target())(tvm.IRModule({"main": function}))


def _make_shifted_broadcast_version_module():
    source_data = _pointer_var("source", scope="global")
    backing_data = _pointer_var("backing")
    sink_data = _pointer_var("sink", scope="shared.asram")
    source = tvm.tir.decl_buffer((1, 32, 32), "bfloat16", name="source", data=source_data, scope="global")
    backing = tvm.tir.decl_buffer((2, 32, 32), "bfloat16", name="backing", data=backing_data, scope="shared.rsram")
    sink = tvm.tir.decl_buffer((1, 32, 32), "bfloat16", name="sink", data=sink_data, scope="shared.asram")

    def region(buffer, access, stage):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.tileop.region"),
            tvm.tir.BufferLoad(buffer, [stage, 0, 0]),
            tvm.tir.IntImm("int32", access),
            tvm.tir.IntImm("int32", 1),
            tvm.tir.IntImm("int32", 32),
            tvm.tir.IntImm("int32", 32),
        )

    body = tvm.tir.SeqStmt(
        [
            _broadcast_regions(
                region(backing, 1, 1),
                region(sink, 2, 0),
                src_offset_byte=1024,
                src_core=0,
            ),
            _dma_regions(
                region(source, 1, 0),
                region(backing, 2, 0),
                unit="odma0",
            ),
        ]
    )
    for buffer in reversed([source, backing, sink]):
        body = tvm.tir.DeclBuffer(buffer, body)
    function = (
        tvm.tir.PrimFunc([source_data, backing_data, sink_data], body)
        .with_attr("global_symbol", "main")
        .with_attr("tir.is_global_func", True)
    )
    return tvm.tir.transform.BindTarget(_target())(tvm.IRModule({"main": function}))


def _apply(mod):
    return tilelang.transform.InjectSunmmioSync()(mod)


def _call_lines(mod, name):
    return [line.strip() for line in mod.script().splitlines() if name in line]


def _calls_in_loop(mod, loop_var, op_name):
    loops = []

    def collect(node):
        if isinstance(node, tvm.tir.For) and node.loop_var.name == loop_var:
            loops.append(node)
        if isinstance(node, tvm.tir.While) and loop_var == "while":
            loops.append(node)

    tvm.tir.stmt_functor.post_order_visit(mod["main"].body, collect)
    assert len(loops) == 1
    calls = []

    def find(node):
        if isinstance(node, tvm.tir.Call) and node.op == tvm.ir.Op.get(op_name):
            calls.append(node)

    tvm.tir.stmt_functor.post_order_visit(loops[0].body, find)
    return calls


def test_non_collective_ops_remain_tokenless():
    def body(src, dst):
        return tvm.tir.Evaluate(
            tvm.tir.Call(
                "handle",
                tvm.ir.Op.get("tl.dma_copy"),
                [_region(src, 1), _region(dst, 2), tvm.tir.IntImm("int32", 0)],
            )
        )

    script = _apply(_make_module(body)).script()
    assert "T.dma_copy" in script
    assert "sync_token_id" not in script
    assert "sync_null_token" not in script
    assert "wait_token" not in script


def test_raw_dependency_inserts_producer_unit_sync():
    mod = _apply(
        _make_module(
            lambda src, dst: [
                _dma(src, dst, unit="odma0"),
                _dma(dst, src, unit="odma1"),
            ]
        )
    )
    script = mod.script()
    sync_lines = _call_lines(mod, "T.sunmmio_sync")
    assert sync_lines == ["T.sunmmio_sync(1)"]
    first_dma = script.index("T.dma_copy")
    sync = script.index("T.sunmmio_sync")
    second_dma = script.index("T.dma_copy", first_dma + 1)
    assert first_dma < sync < second_dma
    assert "token" not in script


def test_repeated_dma_write_inserts_waw_sync():
    def body(src, dst):
        src_first = tvm.tir.decl_buffer(
            (32, 32),
            "bfloat16",
            name="src_first",
            data=src.data,
            scope="shared.rsram",
            elem_offset=0,
        )
        dst_first = tvm.tir.decl_buffer(
            (32, 32),
            "bfloat16",
            name="dst_first",
            data=dst.data,
            scope="shared.rsram",
            elem_offset=0,
        )
        return [_dma(src_first, dst_first), _dma(src_first, dst_first)]

    # Two writes to the same region are a WAW dependency even when the source
    # reads are identical.
    script = _apply(_make_module(body)).script()
    assert "T.sunmmio_sync(1)" in script


def test_distinct_buffer_views_of_same_storage_insert_sync():
    def body(src, dst):
        src_alias = tvm.tir.decl_buffer(
            (32, 32),
            "bfloat16",
            name="src_alias",
            data=src.data,
            scope="shared.rsram",
        )
        dst_alias = tvm.tir.decl_buffer(
            (32, 32),
            "bfloat16",
            name="dst_alias",
            data=dst.data,
            scope="shared.rsram",
        )
        return [
            _dma(src, dst, unit="odma0"),
            _dma(dst_alias, src_alias, unit="odma1"),
        ]

    mod = _apply(_make_module(body))
    assert _call_lines(mod, "T.sunmmio_sync") == ["T.sunmmio_sync(1)"]


def test_equivalent_alias_views_preserve_disjoint_region_overlap():
    def body(src, dst):
        src_alias = tvm.tir.decl_buffer(
            (32, 32),
            "bfloat16",
            name="src_alias",
            data=src.data,
            scope="shared.rsram",
        )
        dst_alias = tvm.tir.decl_buffer(
            (32, 32),
            "bfloat16",
            name="dst_alias",
            data=dst.data,
            scope="shared.rsram",
        )
        return [
            _dma_regions(
                _region_slice(src, 1, 0, 16),
                _region_slice(dst, 2, 0, 16),
                unit="odma0",
            ),
            _dma_regions(
                _region_slice(src_alias, 1, 16, 16),
                _region_slice(dst_alias, 2, 16, 16),
                unit="odma1",
            ),
        ]

    assert "T.sunmmio_sync" not in _apply(_make_module(body)).script()


@pytest.mark.parametrize(
    "second_offset,expected_syncs",
    [
        (1024, []),
        (512, ["T.sunmmio_sync(1)"]),
    ],
)
def test_physical_view_elem_offset_controls_overlap(second_offset, expected_syncs):
    result = _apply(_make_physical_view_module(second_offset))
    assert _call_lines(result, "T.sunmmio_sync") == expected_syncs


@pytest.mark.parametrize(
    "second_offset,expected_syncs",
    [
        (1024, ["T.sunmmio_sync(2)"]),
        (1536, ["T.sunmmio_sync(2)"]),
    ],
)
def test_dma_source_shift_identity_follows_npuir_alias_contract(second_offset, expected_syncs):
    result = _apply(
        _make_physical_view_module(
            second_offset,
            first_src_offset_byte=1024,
        )
    )
    assert _call_lines(result, "T.sunmmio_sync") == expected_syncs


@pytest.mark.parametrize(
    "src_offset_byte,expected_syncs",
    [
        (0, []),
        (1024, ["T.sunmmio_sync(2)"]),
    ],
)
def test_dma_source_byte_offset_shifts_regions_of_same_buffer(src_offset_byte, expected_syncs):
    result = _apply(_make_same_buffer_offset_module(src_offset_byte))
    assert _call_lines(result, "T.sunmmio_sync") == expected_syncs


def test_shifted_broadcast_waits_before_disjoint_version_write():
    result = _apply(_make_shifted_broadcast_version_module())
    lines = result.script().splitlines()
    broadcast = next(i for i, line in enumerate(lines) if "T.broadcast_" in line)
    sync = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(8)" in line)
    dma = next(i for i, line in enumerate(lines) if "T.dma_copy" in line)
    assert broadcast < sync < dma


def test_noninjective_stride_keeps_wait_for_logically_disjoint_regions():
    result = _apply(_make_same_buffer_offset_module(0, stage_stride=0))
    assert _call_lines(result, "T.sunmmio_sync") == ["T.sunmmio_sync(2)"]


def test_hidden_async_region_index_inserts_producer_sync():
    zero = tvm.tir.IntImm("int32", 0)
    idx_src_data = _pointer_var("idx_src", dtype="int32", scope="global")
    idx_data = _pointer_var("idx", dtype="int32")
    data_data = _pointer_var("data")
    out_data = _pointer_var("out", scope="global")
    idx_src = tvm.tir.decl_buffer((32, 32), "int32", name="idx_src", data=idx_src_data, scope="global")
    idx = tvm.tir.decl_buffer((32, 32), "int32", name="idx", data=idx_data, scope="shared.rsram")
    data = tvm.tir.decl_buffer((32, 32), "bfloat16", name="data", data=data_data, scope="shared.rsram")
    out = tvm.tir.decl_buffer((32, 32), "bfloat16", name="out", data=out_data, scope="global")
    dynamic_row = tvm.tir.BufferLoad(idx, [zero, zero])
    body = tvm.tir.SeqStmt(
        [
            _dma_regions(_region(idx_src, 1), _region(idx, 2), unit="odma0"),
            _dma_regions(
                _region_at(data, 1, dynamic_row, zero, 1, 32),
                _region_at(out, 2, zero, zero, 1, 32),
                unit="odma0",
            ),
        ]
    )
    for buffer in reversed([idx_src, idx, data, out]):
        body = tvm.tir.DeclBuffer(buffer, body)
    func = (
        tvm.tir.PrimFunc([idx_src_data, idx_data, data_data, out_data], body)
        .with_attr("global_symbol", "main")
        .with_attr("tir.is_global_func", True)
    )
    mod = tvm.tir.transform.BindTarget(_target())(tvm.IRModule({"main": func}))

    lines = _apply(mod).script().splitlines()
    dma_indices = [i for i, line in enumerate(lines) if "T.dma_copy" in line]
    sync_index = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(1)" in line)
    assert dma_indices[0] < sync_index < dma_indices[1]


def test_dist_put_waits_for_local_source_producer():
    def body(src, dst):
        return [_dma(dst, src, unit="odma0"), _dist_put(src, dst)]

    lines = _apply(_make_module(body)).script().splitlines()
    dma_index = next(i for i, line in enumerate(lines) if "T.dma_copy" in line)
    sync_index = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(1)" in line)
    put_index = next(i for i, line in enumerate(lines) if "T.dist_put_" in line)
    assert dma_index < sync_index < put_index


def _index_update_module(case):
    scope = "shared.rsram" if case == "async" else "local.var"
    index = tvm.tir.decl_buffer((1, 32), "int32", name="index", scope=scope)
    alias = tvm.tir.decl_buffer(index.shape, index.dtype, name="index_alias", scope=scope, data=index.data)
    seed = tvm.tir.decl_buffer(index.shape, index.dtype, name="seed", scope="global")
    saved = tvm.tir.Var("saved", "int32")

    def body(src, dst):
        original = saved if case == "saved" else index[0, 0]
        producer = _dma_regions(_region_at(src, 1, 0, 0, 16, 16), _region_at(dst, 2, 0, original * 16, 16, 16), unit="odma1")
        if case == "async":
            update = _dma_regions(_region_at(seed, 1, 0, 0, 1, 32), _region_at(index, 2, 0, 0, 1, 32))
        else:
            target = alias if case == "alias" else index
            slot = 1 if case == "other_slot" else 0
            update = tvm.tir.BufferStore(target, target[0, slot] + 1, [0, slot])
        row = 16 if case == "other_row" else 0
        col = (original + 1) * 16 if case in ("saved", "other_slot") else (index[0, 0] - 1) * 16
        consumer = tvm.tir.Evaluate(
            tvm.tir.Call(
                "handle",
                tvm.ir.Op.get("tl.dist_put_"),
                [
                    _region_at(dst, 1, row, col, 16, 16),
                    _region_at(src, 2, 0, 0, 16, 16),
                    1,
                    tvm.tir.StringImm("sram_flagreg_inc"),
                    0,
                    tvm.tir.const(0, "uint8"),
                ],
            )
        )
        statements = tvm.tir.SeqStmt([producer, update, consumer])
        if case == "saved":
            statements = tvm.tir.LetStmt(saved, index[0, 0], statements)
        for buffer in (alias, index, seed):
            statements = tvm.tir.DeclBuffer(buffer, statements)
        return statements

    mod = _make_module(body)
    func = mod["main"]
    return tvm.IRModule({"main": tvm.tir.PrimFunc([*func.params, index.data, seed.data], func.body, attrs=func.attrs)})


@pytest.mark.parametrize("case", ["store", "alias", "async"])
def test_index_writes_invalidate_pending_producer_addresses(case):
    mod = _apply(_index_update_module(case))
    script = mod.script()
    put = script.index("T.dist_put_")
    assert any(mask & 2 for mask in _sync_masks(mod))
    # The ODMA1 producer is complete before its previously selected tile is sent.
    assert "T.sunmmio_sync" in script[script.index("T.dma_copy") : put]


@pytest.mark.parametrize("case", ["other_slot", "other_row", "saved"])
def test_index_invalidation_preserves_proven_disjoint_accesses(case):
    mod = _apply(_index_update_module(case))
    # Neither an unrelated index slot, an invariant row nor an immutable let
    # should turn the disjoint consumer into a dependency on ODMA1.
    assert not any(mask & 2 for mask in _sync_masks(mod))


def test_condition_load_is_synchronized_before_branch_async_write():
    zero = tvm.tir.IntImm("int32", 0)

    def body(src, dst):
        condition = tvm.tir.BufferLoad(dst, [zero, zero]) > tvm.tir.FloatImm("bfloat16", 0.0)
        return tvm.tir.IfThenElse(
            condition,
            _dma(src, dst, unit="odma0"),
            None,
        )

    lines = _apply(_make_module(body)).script().splitlines()
    if_index = next(i for i, line in enumerate(lines) if line.strip().startswith("if "))
    sync_index = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(96)" in line)
    dma_index = next(i for i, line in enumerate(lines) if "T.dma_copy" in line)
    assert if_index < sync_index < dma_index


def test_if_condition_snapshot_waits_for_async_write_before_reading():
    def body(src, dst):
        condition = dst[0, 0] > tvm.tir.FloatImm("bfloat16", 0.0)
        guarded = tvm.tir.IfThenElse(
            condition,
            tvm.tir.SeqStmt([_dma(src, dst, unit="odma0"), _dma(dst, src, unit="odma1")]),
            None,
        )
        return [_dma(src, dst, unit="odma0"), guarded]

    mod = tilelang.transform.IfStmtBinding()(_make_module(body))
    mod = tilelang.transform.MergeIfStmt()(mod)
    lines = _apply(mod).script().splitlines()
    first_dma = next(i for i, line in enumerate(lines) if "T.dma_copy" in line)
    snapshot = next(i for i, line in enumerate(lines) if line.strip().startswith("if_condition:"))
    sync = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(1)" in line)
    assert first_dma < sync < snapshot


def test_disjoint_dma_regions_do_not_insert_sync():
    def body(src, dst):
        return [
            _dma_regions(
                _region_slice(src, 1, 0, 16),
                _region_slice(dst, 2, 0, 16),
                unit="odma0",
            ),
            _dma_regions(
                _region_slice(src, 1, 16, 16),
                _region_slice(dst, 2, 16, 16),
                unit="odma1",
            ),
        ]

    assert "T.sunmmio_sync" not in _apply(_make_module(body)).script()


def test_unit_sync_clears_all_pending_accesses_on_that_unit():
    def body(src, dst):
        return [
            _dma_regions(
                _region_slice(src, 1, 0, 16),
                _region_slice(dst, 2, 0, 16),
                unit="odma0",
            ),
            _dma_regions(
                _region_slice(src, 1, 16, 16),
                _region_slice(dst, 2, 16, 16),
                unit="odma0",
            ),
            _dma_regions(
                _region_slice(dst, 1, 0, 16),
                _region_slice(src, 2, 0, 16),
                unit="odma1",
            ),
            _dma_regions(
                _region_slice(dst, 1, 16, 16),
                _region_slice(src, 2, 16, 16),
                unit="odma1",
            ),
        ]

    sync_lines = _call_lines(_apply(_make_module(body)), "T.sunmmio_sync")
    assert sync_lines == ["T.sunmmio_sync(1)"]


def test_mx_compound_write_is_synchronized_before_async_consumer():
    for op_name in ("tl.mx_pack", "tl.mx_unpack"):
        input_data = _pointer_var("input")
        mx_data = _pointer_var("mx")
        sink_data = _pointer_var("sink", scope="shared.asram")
        input_buffer = tvm.tir.decl_buffer((32, 32), "bfloat16", name="input", data=input_data, scope="shared.rsram")
        mx = tvm.tir.decl_buffer((32, 32), "bfloat16", name="mx", data=mx_data, scope="shared.rsram")
        sink = tvm.tir.decl_buffer((32, 32), "bfloat16", name="sink", data=sink_data, scope="shared.asram")
        body = tvm.tir.SeqStmt(
            [
                _mx_compound(op_name, input_buffer, mx),
                _dma_regions(_region(mx, 1), _region(sink, 2), unit="odma1"),
            ]
        )
        for buffer in reversed([input_buffer, mx, sink]):
            body = tvm.tir.DeclBuffer(buffer, body)
        func = (
            tvm.tir.PrimFunc([input_data, mx_data, sink_data], body)
            .with_attr("global_symbol", "main")
            .with_attr("tir.is_global_func", True)
        )
        input_mod = tvm.tir.transform.BindTarget(_target())(tvm.IRModule({"main": func}))

        result = _apply(input_mod)
        script = result.script()
        assert _call_lines(result, "T.sunmmio_sync") == ["T.sunmmio_sync(96)"]
        assert script.index(f"T.{op_name.removeprefix('tl.')}") < script.index("T.sunmmio_sync") < script.index("T.dma_copy")


@pytest.mark.parametrize(
    "scale_offset,source_offset,expected_syncs",
    [
        (4096, 0, []),
        (4096, 64, ["T.sunmmio_sync(1)"]),
        (0, 0, ["T.sunmmio_sync(1)"]),
    ],
)
def test_mx_fields_follow_shift_and_component_alias_order(scale_offset, source_offset, expected_syncs):
    make_cute = tvm.ffi.get_global_func("tl.make_cute_layout")

    def i32(value):
        return tvm.tir.IntImm("int32", value)

    layout = make_cute([i32(32), i32(32)], [i32(32), i32(32)], [i32(32), i32(1)], [1, 1])

    parent_data = _pointer_var("mx_parent", dtype="uint8")
    data_handle = _pointer_var("mx_data", dtype="uint8")
    scale_handle = _pointer_var("mx_scale", dtype="uint8")
    source_data = _pointer_var("source", dtype="uint8", scope="global")
    sink_data = _pointer_var("sink", dtype="uint8", scope="shared.asram")
    parent = tvm.tir.decl_buffer((8192,), "uint8", name="parent", data=parent_data, scope="shared.rsram")
    data = tvm.tir.decl_buffer((32, 32), "uint8", name="data", data=data_handle, scope="shared.rsram")
    scale = tvm.tir.decl_buffer((32, 32), "uint8", name="scale", data=scale_handle, scope="shared.rsram")
    source = tvm.tir.decl_buffer((32, 32), "uint8", name="source", data=source_data, scope="global")
    sink = tvm.tir.decl_buffer((32, 32), "uint8", name="sink", data=sink_data, scope="shared.asram")
    declaration = tvm.tir.Var("mx_declaration", "int32")

    def field_binding(role, offset):
        return tvm.tir.Call(
            "handle",
            tvm.ir.Op.get("tl.mx_field_handle"),
            [parent.data, tvm.tir.IntImm("int32", role)],
            annotations={
                "tl.mx_parent": parent,
                "tl.mx_declaration": declaration,
                "tl.mx_field_layout": layout,
                "tl.mx_parent_layout": layout,
                "tl.mx_field_offset": tvm.tir.IntImm("int64", offset),
            },
        )

    body = tvm.tir.SeqStmt(
        [
            _dma_regions(_region(source, 1), _region(data, 2), unit="odma0"),
            _dma_regions(
                _region(scale, 1),
                _region(sink, 2),
                unit="odma1",
                src_offset_byte=source_offset,
            ),
        ]
    )
    body = tvm.tir.LetStmt(
        data.data,
        field_binding(0, 0),
        tvm.tir.DeclBuffer(
            data,
            tvm.tir.LetStmt(
                scale.data,
                field_binding(1, scale_offset),
                tvm.tir.DeclBuffer(scale, body),
            ),
        ),
    )
    for buffer in reversed([parent, source, sink]):
        body = tvm.tir.DeclBuffer(buffer, body)
    function = (
        tvm.tir.PrimFunc(
            [parent_data, source_data, sink_data],
            body,
        )
        .with_attr("global_symbol", "main")
        .with_attr("tir.is_global_func", True)
    )
    mod = tvm.tir.transform.BindTarget(_target())(tvm.IRModule({"main": function}))
    assert _call_lines(_apply(mod), "T.sunmmio_sync") == expected_syncs


def test_predicated_store_synchronizes_condition_load():
    input_data = _pointer_var("input", dtype="int32", scope="global")
    mask_data = _pointer_var("mask", dtype="int32")
    output_data = _pointer_var("output", dtype="int32")
    input_buffer = tvm.tir.decl_buffer((32, 32), "int32", name="input", data=input_data, scope="global")
    mask = tvm.tir.decl_buffer((32, 32), "int32", name="mask", data=mask_data, scope="shared.rsram")
    output = tvm.tir.decl_buffer((32, 32), "int32", name="output", data=output_data, scope="shared.rsram")
    zero = tvm.tir.IntImm("int32", 0)
    body = tvm.tir.SeqStmt(
        [
            _dma_regions(_region(input_buffer, 1), _region(mask, 2)),
            tvm.tir.BufferStore(
                output,
                tvm.tir.IntImm("int32", 1),
                [zero, zero],
                predicate=tvm.tir.BufferLoad(mask, [zero, zero]) != zero,
            ),
        ]
    )
    for buffer in reversed([input_buffer, mask, output]):
        body = tvm.tir.DeclBuffer(buffer, body)
    func = (
        tvm.tir.PrimFunc([input_data, mask_data, output_data], body)
        .with_attr("global_symbol", "main")
        .with_attr("tir.is_global_func", True)
    )
    mod = tvm.tir.transform.BindTarget(_target())(tvm.IRModule({"main": func}))

    result = _apply(mod)
    script = result.script()
    assert _call_lines(result, "T.sunmmio_sync") == ["T.sunmmio_sync(1)"]
    assert script.index("T.dma_copy") < script.index("T.sunmmio_sync") < script.index(".vstore(")
    assert "predicate=mask_1[0, 0] != 0" in script


def test_loop_drains_pending_units_at_iteration_boundary():
    def body(src, dst):
        i = tvm.tir.Var("i", "int32")
        return tvm.tir.For(i, 0, 2, tvm.tir.ForKind.SERIAL, _dma(src, dst))

    script = _apply(_make_module(body)).script()
    assert script.index("T.dma_copy") < script.index("T.sunmmio_sync(1)")
    assert "sync_token_id" not in script
    assert "wait_token" not in script


def test_independent_if_carries_pending_dma_to_later_consumer():
    def body(src, dst):
        return [
            _dma(src, dst),
            tvm.tir.IfThenElse(
                tvm.tir.IntImm("bool", 1),
                tvm.tir.Evaluate(tvm.tir.IntImm("int32", 0)),
                None,
            ),
            _dma(dst, src, unit="odma1"),
        ]

    result = _apply(_make_module(body))
    lines = result.script().splitlines()
    first_dma, second_dma = [i for i, line in enumerate(lines) if "T.dma_copy" in line]
    branch = next(i for i, line in enumerate(lines) if line.strip().startswith("if "))
    sync = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(1)" in line)
    assert first_dma < branch < sync < second_dma


def test_branch_pending_dma_is_merged_at_join():
    def body(src, dst):
        return [
            tvm.tir.IfThenElse(
                tvm.tir.IntImm("bool", 1),
                _dma(src, dst),
                tvm.tir.Evaluate(tvm.tir.IntImm("int32", 0)),
            ),
            _dma(dst, src, unit="odma1"),
        ]

    result = _apply(_make_module(body))
    lines = result.script().splitlines()
    branch = next(i for i, line in enumerate(lines) if line.strip().startswith("if "))
    sync = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(1)" in line)
    second_dma = max(i for i, line in enumerate(lines) if "T.dma_copy" in line)
    assert branch < sync < second_dma


def test_independent_for_carries_pending_dma_to_later_consumer():
    def body(src, dst):
        i = tvm.tir.Var("i", "int32")
        return [
            _dma(src, dst),
            tvm.tir.For(
                i,
                0,
                4,
                tvm.tir.ForKind.SERIAL,
                tvm.tir.Evaluate(i),
            ),
            _dma(dst, src, unit="odma1"),
        ]

    result = _apply(_make_module(body))
    lines = result.script().splitlines()
    first_dma, second_dma = [i for i, line in enumerate(lines) if "T.dma_copy" in line]
    loop = next(i for i, line in enumerate(lines) if line.strip().startswith("for i in"))
    sync = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(1)" in line)
    assert first_dma < loop < sync < second_dma


def test_disjoint_for_iterations_share_one_exit_wait():
    def body(src, dst):
        i = tvm.tir.Var("i", "int32")
        j = tvm.tir.Var("j", "int32")
        store = tvm.tir.BufferStore(
            dst,
            tvm.tir.BufferLoad(src, [i * 8 + j, 0]),
            [i * 8 + j, 0],
        )
        return [
            tvm.tir.For(
                i,
                0,
                4,
                tvm.tir.ForKind.SERIAL,
                tvm.tir.For(
                    j,
                    0,
                    8,
                    tvm.tir.ForKind.PARALLEL,
                    store,
                ),
            ),
            _dma(dst, src, unit="odma1"),
        ]

    # A vector store covers its explicit region. A scalar RSRAM store lowers
    # to a read-modify-write and must conservatively cover the whole storage.
    result = _apply(_make_module(body, dtype="bfloat16x32"))
    assert not _calls_in_loop(result, "i", "tl.sunmmio_sync")
    assert _call_lines(result, "T.sunmmio_sync") == ["T.sunmmio_sync(96)"]


def test_overlapping_for_iterations_keep_backedge_wait():
    def body(src, dst):
        i = tvm.tir.Var("i", "int32")
        return tvm.tir.For(i, 0, 4, tvm.tir.ForKind.SERIAL, _dma(src, dst))

    result = _apply(_make_module(body))
    syncs = _calls_in_loop(result, "i", "tl.sunmmio_sync")
    assert len(syncs) == 1
    assert syncs[0].args[0].value == 1


def test_disjoint_dma_for_keeps_required_backedge_wait():
    def body(src, dst):
        i = tvm.tir.Var("i", "int32")
        return tvm.tir.For(
            i,
            0,
            4,
            tvm.tir.ForKind.SERIAL,
            _dma_regions(
                _region_at(src, 1, i * 8, 0, 8, 32),
                _region_at(dst, 2, i * 8, 0, 8, 32),
            ),
        )

    result = _apply(_make_module(body))
    syncs = _calls_in_loop(result, "i", "tl.sunmmio_sync")
    assert len(syncs) == 1
    assert syncs[0].args[0].value == 1


@pytest.mark.parametrize("extent, use_plan", [(0, False), (1, False), (3, True), (4, True)])
@pytest.mark.parametrize("dist_consumer", [False, True])
def test_dma_loop_with_prologue_proves_positive_static_trip_count(extent, use_plan, dist_consumer):
    def body(src, dst):
        i = tvm.tir.Var("i", "int32")
        loop = tvm.tir.For(i, 0, extent, tvm.tir.ForKind.SERIAL, _dma(src, dst))
        consumer = _dist_put(dst, src) if dist_consumer else _dma(dst, src, unit="odma1")
        return [_dma(src, dst), loop, consumer]

    result = _apply(_make_module(body))
    assert ("tl.sunmmio_loop_carried_sync" in result.script()) == use_plan
    if use_plan:
        syncs = _calls_in_loop(result, "i", "tl.sunmmio_sync")
        assert [sync.args[0].value for sync in syncs] == [1]
        assert _call_lines(result, "T.sunmmio_sync") == ["T.sunmmio_sync(1)", "T.sunmmio_sync(1)"]


def test_dma_loop_in_condition_keeps_conservative_wait():
    def body(src, dst):
        i = tvm.tir.Var("i", "int32")
        condition = tvm.tir.Var("condition", "bool")
        loop = tvm.tir.For(i, 0, 4, tvm.tir.ForKind.SERIAL, _dma(src, dst))
        return tvm.tir.IfThenElse(condition, tvm.tir.SeqStmt([_dma(src, dst), loop]), None)

    result = _apply(_make_module(body))
    assert "tl.sunmmio_loop_carried_sync" not in result.script()
    assert _calls_in_loop(result, "i", "tl.sunmmio_sync")[0].args[0].value == 1


def test_multicast_loop_cannot_carry_a_different_barrier_group():
    def body(src, dst):
        def broadcast(src_core):
            call = _broadcast(src, dst, src_core=src_core).value
            unit = tvm.tir.call_intrin("handle", tvm.ir.Op.get("tl.odma_unit"), tvm.tir.StringImm("odma1"))
            return tvm.tir.Evaluate(tvm.tir.Call("handle", call.op, [*call.args, unit]))

        i = tvm.tir.Var("i", "int32")
        loop = tvm.tir.For(i, 0, 3, tvm.tir.ForKind.SERIAL, broadcast(4))
        return [broadcast(0), loop]

    result = _apply(_make_module(body))
    assert "tl.sunmmio_loop_carried_sync" not in result.script()
    assert _calls_in_loop(result, "i", "tl.sunmmio_sync")[0].args[0].value == 8


@pytest.mark.parametrize("condition", [tvm.tir.IntImm("bool", 0), tvm.tir.Var("cond", "bool")])
def test_independent_while_carries_pending_dma_to_later_consumer(condition):
    def body(src, dst):
        return [
            _dma(src, dst),
            tvm.tir.While(
                condition,
                tvm.tir.Evaluate(tvm.tir.IntImm("int32", 0)),
            ),
            _dma(dst, src, unit="odma1"),
        ]

    result = _apply(_make_module(body))
    lines = result.script().splitlines()
    first_dma, second_dma = [i for i, line in enumerate(lines) if "T.dma_copy" in line]
    loop = next(i for i, line in enumerate(lines) if line.strip().startswith("while "))
    sync = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(1)" in line)
    assert first_dma < loop < sync < second_dma


def test_while_async_body_keeps_backedge_wait():
    def body(src, dst):
        return tvm.tir.While(tvm.tir.Var("cond", "bool"), _dma(src, dst))

    result = _apply(_make_module(body))
    syncs = _calls_in_loop(result, "while", "tl.sunmmio_sync")
    assert len(syncs) == 1
    assert syncs[0].args[0].value == 1


def test_loop_preserves_explicit_step():
    i = tvm.tir.Var("i", "int32")
    mod = _apply(
        _make_module(
            lambda src, dst: tvm.tir.For(
                i,
                0,
                8,
                tvm.tir.ForKind.SERIAL,
                tvm.tir.Evaluate(i),
                step=tvm.tir.IntImm("int32", 2),
            )
        )
    )
    steps = []

    def collect_steps(node):
        if isinstance(node, tvm.tir.For) and node.loop_var.name == "i":
            steps.append(node.step)

    tvm.tir.stmt_functor.post_order_visit(mod["main"].body, collect_steps)
    assert len(steps) == 1
    assert isinstance(steps[0], tvm.tir.IntImm)
    assert int(steps[0]) == 2


def _nodes(node, node_type):
    nodes = []
    roots = [func.body for func in node.functions.values()] if isinstance(node, tvm.IRModule) else [node]
    for root in roots:
        tvm.tir.stmt_functor.post_order_visit(root, lambda item: nodes.append(item) if isinstance(item, node_type) else None)
    return nodes


def _sync_masks(node):
    return [
        int(call.args[0]) for call in _nodes(node, tvm.tir.Call) if isinstance(call.op, tvm.ir.Op) and call.op.name == "tl.sunmmio_sync"
    ]


def _jump(name):
    return tvm.tir.Evaluate(tvm.tir.call_intrin("int32", "tir." + name + "_loop"))


@pytest.mark.parametrize("step", [1, 2])
@pytest.mark.parametrize("unit,mask", [("odma0", 1), ("odma1", 2)])
@pytest.mark.parametrize("index_dtype,with_continue", [("int32", False), ("int64", False), ("int32", True)])
@pytest.mark.parametrize("dist_consumer", [False, True])
def test_disjoint_dma_waits_on_each_backedge(step, unit, mask, index_dtype, with_continue, dist_consumer):
    def body(src, dst):
        i = tvm.tir.Var("i", index_dtype)
        copy = _dma_regions(
            _region_at(src, 1, 0, 0, 16, 32),
            _region_at(dst, 2, i * (16 // step), 0, 16, 32),
            unit=unit,
        )
        loop = tvm.tir.For(
            i,
            tvm.tir.const(0, index_dtype),
            tvm.tir.const(2 * step, index_dtype),
            tvm.tir.ForKind.SERIAL,
            tvm.tir.SeqStmt([copy, _jump("continue")]) if with_continue else copy,
            step=tvm.tir.const(step, index_dtype),
        )
        return [loop, _dist_put(dst, src)] if dist_consumer else loop

    mod = _apply(_make_module(body))
    loop = _nodes(mod, tvm.tir.For)[0]
    assert _sync_masks(loop.body) == [mask]
    assert _sync_masks(mod) == [mask]
    script = mod.script()
    wait = script.index(f"T.sunmmio_sync({mask})")
    assert script.index("T.dma_copy") < wait
    if dist_consumer:
        assert wait < script.index("T.dist_put_")
    if with_continue:
        assert wait < script.index("T.continue_loop")


def test_continue_does_not_drain_unrelated_incoming_dma():
    def body(src, dst):
        loop = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 3, tvm.tir.ForKind.SERIAL, _jump("continue"))
        return [_dma(src, dst), loop, _dist_put(dst, src)]

    mod = _apply(_make_module(body))
    assert _sync_masks(_nodes(mod, tvm.tir.For)[0].body) == []
    assert _sync_masks(mod) == [1]
    script = mod.script()
    assert script.index("T.continue_loop") < script.index("T.sunmmio_sync(1)") < script.index("T.dist_put_")


def test_loop_invariant_producer_is_waited_once_before_loop():
    def body(src, dst):
        loop = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 3, tvm.tir.ForKind.SERIAL, _dist_put(dst, src))
        return [_dma(src, dst), loop]

    mod = _apply(_make_module(body))
    assert _sync_masks(_nodes(mod, tvm.tir.For)[0].body) == []
    assert _sync_masks(mod) == [1]
    assert mod.script().index("T.sunmmio_sync(1)") < mod.script().index("for i")


def test_unknown_loop_step_keeps_conservative_backedge_sync():
    step = tvm.tir.Var("step", "int32")

    def body(src, dst):
        i = tvm.tir.Var("i", "int32")
        copy = _dma_regions(_region_at(src, 1, 0, 0, 16, 32), _region_at(dst, 2, i * 16, 0, 16, 32))
        return tvm.tir.For(i, 0, 2, tvm.tir.ForKind.SERIAL, copy, step=step)

    mod = _make_module(body)
    func = mod["main"]
    mod = tvm.IRModule({"main": tvm.tir.PrimFunc([*func.params, step], func.body, attrs=func.attrs)})
    mod = _apply(mod)
    loop = _nodes(mod, tvm.tir.For)[0]
    assert loop.step.same_as(step)
    assert _sync_masks(loop.body) == [1]


@pytest.mark.parametrize("control", ["loop", "if"])
def test_unrelated_control_flow_keeps_wait_at_actual_consumer(control):
    def body(src, dst):
        if control == "loop":
            middle = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 3, tvm.tir.ForKind.SERIAL, tvm.tir.Evaluate(0))
        else:
            middle = tvm.tir.IfThenElse(src[0, 0] > tvm.tir.const(0, "bfloat16"), tvm.tir.Evaluate(0), None)
        return [_dma(src, dst), middle, _dist_put(dst, src)]

    mod = _apply(_make_module(body))
    script = mod.script()
    assert _sync_masks(mod) == [1]
    control_index = script.index("for i" if control == "loop" else "if ")
    assert control_index < script.index("T.sunmmio_sync(1)") < script.index("T.dist_put_")


def test_dependency_two_iterations_later_is_not_missed():
    output = tvm.tir.decl_buffer((32, 32), "bfloat16", name="output", scope="shared.rsram")

    def body(src, dst):
        i = tvm.tir.Var("i", "int32")
        loop = tvm.tir.For(
            i,
            0,
            4,
            tvm.tir.ForKind.SERIAL,
            tvm.tir.SeqStmt(
                [
                    _dma_regions(_region_at(src, 1, 0, 0, 4, 32), _region_at(dst, 2, (i + 2) * 4, 0, 4, 32)),
                    _dma_regions(_region_at(dst, 1, i * 4, 0, 4, 32), _region_at(output, 2, i * 4, 0, 4, 32), unit="odma1"),
                ]
            ),
        )
        return tvm.tir.DeclBuffer(output, tvm.tir.SeqStmt([loop, _dist_put(output, src)]))

    mod = _make_module(body)
    func = mod["main"]
    mod = tvm.IRModule({"main": tvm.tir.PrimFunc([*func.params, output.data], func.body, attrs=func.attrs)})
    mod = _apply(mod)
    loop = _nodes(mod, tvm.tir.For)[0]
    # Iteration i writes a slot read at i + 2. Keep the ODMA0 dependency
    # and complete ODMA1's disjoint writes at the same backedge. Neither
    # transfer needs an extra wait within the iteration or after the loop.
    assert _sync_masks(loop.body) == [3]
    assert loop.body.seq[-1].value.op.name == "tl.sunmmio_sync"
    assert _sync_masks(mod) == [3]


def test_same_iteration_producer_wait_stays_before_consumer():
    mod = _apply(
        _make_module(
            lambda src, dst: tvm.tir.For(
                tvm.tir.Var("i", "int32"),
                0,
                3,
                tvm.tir.ForKind.SERIAL,
                tvm.tir.SeqStmt([_dma(src, dst), _dist_put(dst, src)]),
            )
        )
    )
    loop = _nodes(mod, tvm.tir.For)[0]
    assert _sync_masks(loop.body) == [1]
    script = loop.script()
    assert script.index("T.dma_copy") < script.index("T.sunmmio_sync(1)") < script.index("T.dist_put_")
    assert _sync_masks(mod) == [1]


@pytest.mark.parametrize("jump", ["break", "continue"])
@pytest.mark.parametrize("unit,mask", [("odma0", 1), ("odma1", 2)])
def test_loop_jump_preserves_producer_completion(jump, unit, mask):
    def body(src, dst):
        loop = tvm.tir.For(
            tvm.tir.Var("i", "int32"),
            0,
            3,
            tvm.tir.ForKind.SERIAL,
            tvm.tir.SeqStmt([_dma(src, dst, unit=unit), _jump(jump)]),
        )
        return [loop, _dist_put(dst, src)]

    mod = _apply(_make_module(body))
    loop = _nodes(mod, tvm.tir.For)[0]
    assert _sync_masks(mod) == [mask]
    if jump == "continue":
        assert _sync_masks(loop.body) == [mask]
        assert loop.script().index(f"T.sunmmio_sync({mask})") < loop.script().index("T.continue_loop")
    else:
        assert _sync_masks(loop.body) == []
        script = mod.script()
        assert script.index("T.break_loop") < script.index(f"T.sunmmio_sync({mask})") < script.index("T.dist_put_")


def test_conditional_break_propagates_pending_to_external_consumer():
    def body(src, dst):
        condition = src[0, 0] > tvm.tir.const(0, "bfloat16")
        branch = tvm.tir.IfThenElse(condition, tvm.tir.SeqStmt([_dma(src, dst), _jump("break")]), None)
        loop = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 3, tvm.tir.ForKind.SERIAL, branch)
        return [loop, _dist_put(dst, src)]

    mod = _apply(_make_module(body))
    assert _sync_masks(_nodes(mod, tvm.tir.For)[0].body) == []
    assert _sync_masks(mod) == [1]


def test_nested_break_only_exits_inner_loop():
    def body(src, dst):
        inner = tvm.tir.For(
            tvm.tir.Var("j", "int32"),
            0,
            2,
            tvm.tir.ForKind.SERIAL,
            tvm.tir.SeqStmt([_dma(src, dst), _jump("break")]),
        )
        return tvm.tir.For(
            tvm.tir.Var("i", "int32"),
            0,
            3,
            tvm.tir.ForKind.SERIAL,
            tvm.tir.SeqStmt([inner, _dist_put(dst, src)]),
        )

    mod = _apply(_make_module(body))
    loops = _nodes(mod, tvm.tir.For)
    assert _sync_masks(loops[0].body) == []
    assert _sync_masks(loops[1].body) == [1]
    statements = loops[1].body.seq
    assert isinstance(statements[0], tvm.tir.For)
    assert statements[1].value.op.name == "tl.sunmmio_sync"
    assert statements[2].value.op.name == "tl.dist_put_"


def test_while_condition_dependency_is_waited_before_continue():
    def body(src, dst):
        return tvm.tir.While(
            dst[0, 0] > tvm.tir.const(0, "bfloat16"),
            tvm.tir.SeqStmt([_dma(src, dst), _jump("continue")]),
        )

    mod = _apply(_make_module(body))
    loop = _nodes(mod, tvm.tir.While)[0]
    assert _sync_masks(loop.body) == [96, 1]
    assert loop.script().index("T.sunmmio_sync(1)") < loop.script().index("T.continue_loop")


@pytest.mark.parametrize("extent", [0, 1])
def test_zero_or_single_iteration_has_no_backedge_wait(extent):
    def body(src, dst):
        loop = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, extent, tvm.tir.ForKind.SERIAL, _dma(src, dst))
        return [loop, _dist_put(dst, src)]

    mod = _apply(_make_module(body))
    assert _sync_masks(_nodes(mod, tvm.tir.For)[0].body) == []
    assert _sync_masks(mod) == ([1] if extent else [])


@pytest.mark.parametrize("width", [127, 128, 256])
def test_symbolic_shard_loop_only_folds_exactly_one_iteration(width):
    block = tvm.te.thread_axis("blockIdx.x")
    # Each column handles a quarter of the width, in tiles of 32. For
    # width 127 the final column has no complete tile.
    extent = (width + 3 - block.var % 4) // 128

    def body(src, dst):
        loop = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, extent, tvm.tir.ForKind.SERIAL, _dma(src, dst))
        return tvm.tir.AttrStmt(block, "thread_extent", 16, tvm.tir.SeqStmt([loop, _dist_put(dst, src)]))

    mod = _apply(_make_module(body, with_thread_extent=False))
    (loop,) = _nodes(mod, tvm.tir.For)
    if width == 128:
        assert isinstance(loop.extent, tvm.tir.IntImm) and int(loop.extent) == 1
    else:
        tvm.ir.assert_structural_equal(loop.extent, extent)
    # For width 127 the loop may be empty. SUVM still sees a dynamic
    # backedge, so only cores that run the copy should wait for it.
    assert _sync_masks(loop.body) == ([] if width == 128 else [1])
    assert _sync_masks(mod) == [1]


@pytest.mark.parametrize("index_dtype,with_continue", [("int32", False), ("int64", False), ("int32", True)])
@pytest.mark.parametrize("unit,mask", [("odma0", 1), ("odma1", 2)])
def test_optional_dma_waits_inside_loop(index_dtype, with_continue, unit, mask):
    block = tvm.te.thread_axis("blockIdx.x")
    extent = tvm.tir.Cast(index_dtype, block.var % 2)

    def body(src, dst):
        copy = _dma(src, dst, unit=unit)
        loop = tvm.tir.For(
            tvm.tir.Var("i", index_dtype),
            tvm.tir.const(0, index_dtype),
            extent,
            tvm.tir.ForKind.SERIAL,
            tvm.tir.SeqStmt([copy, _jump("continue")]) if with_continue else copy,
        )
        return tvm.tir.AttrStmt(block, "thread_extent", 16, tvm.tir.SeqStmt([loop, _dist_put(dst, src)]))

    mod = _apply(_make_module(body, with_thread_extent=False))
    (loop,) = _nodes(mod, tvm.tir.For)
    tvm.ir.assert_structural_equal(loop.extent, extent)
    assert _sync_masks(loop.body) == [mask]
    assert _sync_masks(mod) == [mask]
    if with_continue:
        assert loop.script().index("T.sunmmio_sync") < loop.script().index("T.continue_loop")


def test_single_iteration_keeps_effectful_extent():
    # Even when the remainder bounds prove exactly one trip, the call
    # must still execute at loop entry.
    extent = (131 - tvm.tir.call_extern("int32", "read_column") % 4) // 128

    def body(src, dst):
        return tvm.tir.For(tvm.tir.Var("i", "int32"), 0, extent, tvm.tir.ForKind.SERIAL, _dma(src, dst))

    (loop,) = _nodes(_apply(_make_module(body)), tvm.tir.For)
    tvm.ir.assert_structural_equal(loop.extent, extent)
    assert _sync_masks(loop.body) == [1]


def test_return_wait_is_reachable_and_dead_suffix_does_not_change_state():
    mod = _apply(_make_module(lambda src, dst: [_dma(src, dst), tvm.tir.Evaluate(tvm.tir.ret(0)), _dma(dst, src)]))
    script = mod.script()
    assert _sync_masks(mod) == [1]
    assert script.index("T.sunmmio_sync(1)") < script.index("return 0")


@pytest.mark.parametrize("jump", ["break", "continue"])
def test_loop_jump_waits_before_local_allocation_is_released(jump):
    def body(src, dst):
        allocation = tvm.tir.Allocate(
            dst.data,
            dst.dtype,
            dst.shape,
            True,
            tvm.tir.SeqStmt([_dma(src, dst), _jump(jump)]),
        )
        return tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 3, tvm.tir.ForKind.SERIAL, allocation)

    mod = _apply(_make_module(body))
    allocation = _nodes(mod, tvm.tir.Allocate)[0]
    assert _sync_masks(allocation.body) == [1]
    script = allocation.body.script()
    assert script.index("T.sunmmio_sync(1)") < script.index("T." + jump + "_loop")


def test_source_guarded_broadcast_plans_epoch_and_exit_sync():
    mod = _apply(_make_module(lambda src, dst: _broadcast(src, dst, src_core=0)))
    lines = mod.script().splitlines()
    assert len(_call_lines(mod, "T.barrier_init")) == 1
    broadcast_index = next(i for i, line in enumerate(lines) if "T.broadcast_" in line)
    sync_index = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(8)" in line)
    assert not _call_lines(mod, "T.barrier_arrive_and_wait")
    assert broadcast_index < sync_index
    assert "tl.comm_barrier_mask" in lines[broadcast_index]
    assert "token" not in "\n".join(lines)


def test_unguarded_broadcast_carries_link_to_exit_sync():
    mod = _apply(_make_module(lambda src, dst: _broadcast(src, dst)))
    lines = mod.script().splitlines()
    assert _call_lines(mod, "T.sunmmio_sync") == ["T.sunmmio_sync(8)"]
    broadcast_index = next(i for i, line in enumerate(lines) if "T.broadcast_" in line)
    sync_index = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(8)" in line)
    assert not _call_lines(mod, "T.barrier_arrive_and_wait")
    assert broadcast_index < sync_index


def test_repeated_unguarded_broadcasts_complete_each_collective():
    mod = _apply(
        _make_module(
            lambda src, dst: [
                _broadcast_regions(
                    _region_slice(src, 1, 0, 16),
                    _region_slice(dst, 2, 0, 16),
                    direction=0,
                ),
                _broadcast_regions(
                    _region_slice(src, 1, 16, 16),
                    _region_slice(dst, 2, 16, 16),
                    direction=0,
                ),
            ]
        )
    )
    lines = mod.script().splitlines()
    assert _call_lines(mod, "T.sunmmio_sync") == ["T.sunmmio_sync(8)", "T.sunmmio_sync(8)"]
    broadcast_indices = [i for i, line in enumerate(lines) if "T.broadcast_" in line]
    sync_indices = [i for i, line in enumerate(lines) if "T.sunmmio_sync(8)" in line]
    assert not _call_lines(mod, "T.barrier_arrive_and_wait")
    assert broadcast_indices[0] < sync_indices[0] < broadcast_indices[1] < sync_indices[1]


def test_independent_links_share_one_launch_batch():
    mod = _make_module(
        lambda src, dst: [
            _broadcast_regions(
                _region_slice(src, 1, 0, 16),
                _region_slice(dst, 2, 0, 16),
                direction=0,
            ),
            _broadcast_regions(
                _region_slice(src, 1, 16, 16),
                _region_slice(dst, 2, 16, 16),
                direction=1,
            ),
        ]
    )
    mod = tilelang.transform.ResolveSunmmioUnit()(mod)
    mod = _apply(mod)
    lines = mod.script().splitlines()
    assert _call_lines(mod, "T.sunmmio_sync") == ["T.sunmmio_sync(24)"]
    broadcast_indices = [i for i, line in enumerate(lines) if "T.broadcast_" in line]
    sync_index = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(24)" in line)
    assert not _call_lines(mod, "T.barrier_arrive_and_wait")
    assert broadcast_indices[0] < broadcast_indices[1] < sync_index
    assert "tl.comm_mcast_batch_end" not in lines[broadcast_indices[0]]
    assert "tl.comm_mcast_batch_end" in lines[broadcast_indices[1]]


def test_multicast_pre_barrier_completes_unrelated_odma():
    mod = _apply(
        _make_module(
            lambda src, dst: [
                _dma_regions(
                    _region_slice(src, 1, 0, 8),
                    _region_slice(dst, 2, 0, 8),
                    unit="odma0",
                ),
                _broadcast_regions(
                    _region_slice(src, 1, 16, 8),
                    _region_slice(dst, 2, 16, 8),
                    direction=0,
                ),
            ]
        )
    )
    lines = mod.script().splitlines()
    assert _call_lines(mod, "T.sunmmio_sync") == ["T.sunmmio_sync(1)", "T.sunmmio_sync(8)"]
    dma_index = next(i for i, line in enumerate(lines) if "T.dma_copy" in line)
    odma_sync = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(1)" in line)
    broadcast_index = next(i for i, line in enumerate(lines) if "T.broadcast_" in line)
    assert dma_index < odma_sync < broadcast_index


@pytest.mark.parametrize("direction, link_mask", [(0, 8), (1, 16)])
def test_broadcast_waits_at_reuse_of_sending_odma(direction, link_mask):
    def body(src, dst):
        return [
            _broadcast_regions(_region_slice(src, 1, 0, 8), _region_slice(dst, 2, 0, 8), direction=direction),
            _dma_regions(_region_slice(src, 1, 8, 8), _region_slice(dst, 2, 8, 8), unit="odma1"),
            _broadcast_regions(_region_slice(src, 1, 0, 8), _region_slice(dst, 2, 16, 8), direction=direction),
        ]

    result = _apply(tilelang.transform.ResolveSunmmioUnit()(_make_module(body)))
    lines = result.script().splitlines()
    first, second = [i for i, line in enumerate(lines) if "T.broadcast_" in line]
    copy = next(i for i, line in enumerate(lines) if "T.dma_copy" in line)
    waits = [i for i, line in enumerate(lines) if "T.sunmmio_sync" in line]
    link_wait = f"T.sunmmio_sync({link_mask})"
    if direction == 0:  # HLink uses ODMA1, while VLink uses ODMA0.
        assert _call_lines(result, "T.sunmmio_sync") == [link_wait, "T.sunmmio_sync(2)", link_wait]
        assert first < waits[0] < copy < waits[1] < second < waits[2]
    else:
        assert _call_lines(result, "T.sunmmio_sync") == [f"T.sunmmio_sync({link_mask | 2})", link_wait]
        assert first < copy < waits[0] < second < waits[1]


@pytest.mark.parametrize("broadcast_in_branch", [False, True])
def test_sending_odma_reuse_waits_on_path_with_broadcast(broadcast_in_branch):
    def body(src, dst):
        broadcast = _broadcast_regions(_region_slice(src, 1, 0, 8), _region_slice(dst, 2, 0, 8), direction=0)
        copy = _dma_regions(_region_slice(src, 1, 8, 8), _region_slice(dst, 2, 8, 8), unit="odma1")
        condition = tvm.tir.Var("cond", "bool")
        if broadcast_in_branch:
            return [tvm.tir.IfThenElse(condition, broadcast, None), copy]
        return [broadcast, tvm.tir.IfThenElse(condition, copy, None)]

    result = _apply(tilelang.transform.ResolveSunmmioUnit()(_make_module(body)))
    lines = result.script().splitlines()
    assert _call_lines(result, "T.sunmmio_sync") == ["T.sunmmio_sync(8)"]
    branch = next(i for i, line in enumerate(lines) if line.strip().startswith("if "))
    broadcast = next(i for i, line in enumerate(lines) if "T.broadcast_" in line)
    sync = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(8)" in line)
    copy = next(i for i, line in enumerate(lines) if "T.dma_copy" in line)
    if broadcast_in_branch:
        assert branch < broadcast < sync < copy
        assert len(lines[sync]) - len(lines[sync].lstrip()) > len(lines[copy]) - len(lines[copy].lstrip())
    else:
        assert broadcast < sync < branch < copy


@pytest.mark.parametrize("control_kind", ["if", "for", "while"])
def test_independent_control_flow_preserves_incoming_link(control_kind):
    def body(src, dst):
        noop = tvm.tir.Evaluate(tvm.tir.IntImm("int32", 0))
        if control_kind == "if":
            control = tvm.tir.IfThenElse(tvm.tir.Var("cond", "bool"), noop, noop)
        elif control_kind == "for":
            i = tvm.tir.Var("i", "int32")
            control = tvm.tir.For(i, 0, 4, tvm.tir.ForKind.SERIAL, tvm.tir.Evaluate(i))
        else:
            control = tvm.tir.While(tvm.tir.IntImm("bool", 0), noop)
        return [
            _broadcast(src, dst, direction=0),
            control,
            _dma(dst, src, unit="odma1"),
        ]

    result = _apply(_make_module(body))
    lines = result.script().splitlines()
    broadcast = next(i for i, line in enumerate(lines) if "T.broadcast_" in line)
    sync = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(8)" in line)
    dma = next(i for i, line in enumerate(lines) if "T.dma_copy" in line)
    if control_kind == "if":
        control = next(i for i, line in enumerate(lines) if line.strip().startswith("if "))
    elif control_kind == "for":
        control = next(i for i, line in enumerate(lines) if "for i in" in line)
    else:
        control = next(i for i, line in enumerate(lines) if line.strip().startswith("while "))
    assert broadcast < control < sync < dma


@pytest.mark.parametrize("offset", [0, 1024])
def test_shifted_multicast_read_before_rsram_refill(offset):
    # Disjoint slices of the same RSRAM allocation. A nonzero source shift
    # creates a separate SUVM coordinate base and requires an explicit wait.
    def body(src, dst):
        return [
            _broadcast_regions(_region_slice(src, 1, 8, 8), _region_slice(dst, 2, 8, 8), direction=1, src_offset_byte=offset),
            _dma_regions(_region_slice(dst, 1, 0, 8), _region_slice(src, 2, 0, 8), unit="odma1"),
        ]

    # VLink uses ODMA0 and the local refill uses ODMA1. Only the shifted source needs a wait before refill.
    result = _apply(tilelang.transform.ResolveSunmmioUnit()(_make_module(body)))
    waits = _call_lines(result, "T.sunmmio_sync")
    assert waits == ["T.sunmmio_sync(16)"]
    script = result.script()
    assert (script.index("T.sunmmio_sync(") < script.index("T.dma_copy")) == (offset != 0)


@pytest.mark.parametrize("direction,link", [(0, 8), (1, 16)])
@pytest.mark.parametrize("use_else", [True, False])
def test_branch_with_tile_boundary_drains_incoming_link_once(direction, link, use_else):
    def body(src, dst):
        i = tvm.tir.Var("i", "int32")
        tile = tvm.tir.For(i, 0, 32, tvm.tir.ForKind.SERIAL, tvm.tir.Evaluate(i), annotations={"tile.domain": [32]})
        noop = tvm.tir.Evaluate(tvm.tir.IntImm("int32", 0))
        arms = (noop, tile) if use_else else (tile, noop)
        branch = tvm.tir.IfThenElse(tvm.tir.Var("cond", "bool"), *arms)
        return [_broadcast(src, dst, direction=direction), branch, _dma(dst, src, unit="odma1")]

    lines = _apply(_make_module(body)).script().splitlines()
    launch = next(i for i, line in enumerate(lines) if "T.broadcast_" in line)
    waits = [i for i, line in enumerate(lines) if f"T.sunmmio_sync({link})" in line]
    branch = next(i for i, line in enumerate(lines) if line.strip().startswith("if "))
    assert len(waits) == 1
    assert launch < waits[0] < branch


def test_broadcast_link_sync_is_placed_before_dependent_consumer():
    mod = _apply(
        _make_module(
            lambda src, dst: [
                _broadcast(src, dst, direction=0),
                _dma(dst, src, unit="odma1"),
            ]
        )
    )
    lines = mod.script().splitlines()
    assert _call_lines(mod, "T.sunmmio_sync") == ["T.sunmmio_sync(8)"]
    broadcast_index = next(i for i, line in enumerate(lines) if "T.broadcast_" in line)
    sync_index = next(i for i, line in enumerate(lines) if "T.sunmmio_sync(8)" in line)
    dma_index = next(i for i, line in enumerate(lines) if "T.dma_copy" in line)
    assert not _call_lines(mod, "T.barrier_arrive_and_wait")
    assert broadcast_index < sync_index < dma_index


def test_repeated_broadcasts_reuse_barrier_and_wait_each_launch():
    mod = _make_module(
        lambda src, dst: [
            _broadcast(src, dst, src_core=0),
            _broadcast(dst, src, src_core=0),
        ]
    )
    mod = _apply(tilelang.transform.ResolveSunmmioUnit()(mod))
    script = mod.script()
    assert len(_call_lines(mod, "T.barrier_init")) == 1
    assert not _call_lines(mod, "T.barrier_arrive_and_wait")
    assert script.count("T.broadcast_") == 2
    assert script.count("T.sunmmio_sync(8)") == 2
    assert "tl.comm_shared_mcast_barrier=0" in _call_lines(mod, "T.broadcast_")[1]


@pytest.mark.parametrize("horizontal_first", [True, False])
def test_multicast_batch_shares_barrier_for_matching_per_core_group(horizontal_first):
    def body(src, dst):
        row = _broadcast_regions(_region_slice(src, 1, 0, 8), _region_slice(dst, 2, 0, 8))
        col = _broadcast_regions(_region_slice(src, 1, 8, 8), _region_slice(dst, 2, 8, 8), direction=1)
        next_row = _broadcast_regions(_region_slice(src, 1, 0, 8), _region_slice(dst, 2, 16, 8))
        batch = [row, col] if horizontal_first else [col, row]
        return [*batch, next_row]

    mod = _apply(tilelang.transform.ResolveSunmmioUnit()(_make_module(body)))
    broadcasts = _call_lines(mod, "T.broadcast_")
    assert "tl.comm_shared_mcast_barrier=16" in broadcasts[-1]
    assert _call_lines(mod, "T.sunmmio_sync") == ["T.sunmmio_sync(8)", "T.sunmmio_sync(24)"]


@pytest.mark.parametrize("scope", ["serial_loop", "deferred_loop", "branch", "loop_boundary", "explicit_sync", "copy"])
def test_multicast_barrier_sharing_respects_control_and_access_boundaries(scope):
    def body(src, dst):
        first = _broadcast_regions(_region_slice(src, 1, 0, 8), _region_slice(dst, 2, 0, 8), src_core=0)
        second = _broadcast_regions(_region_slice(src, 1, 0, 8), _region_slice(dst, 2, 16, 8), src_core=0)
        if scope in ("serial_loop", "deferred_loop", "loop_boundary"):
            statements = first if scope == "loop_boundary" else tvm.tir.SeqStmt([first, second])
            annotations = {"tl.sunmmio_loop_deferred_sync": 4} if scope == "deferred_loop" else {}
            loop = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, 4, tvm.tir.ForKind.SERIAL, statements, annotations=annotations)
            return [loop, second] if scope == "loop_boundary" else loop
        if scope == "branch":
            return tvm.tir.IfThenElse(tvm.tir.Var("cond", "bool"), tvm.tir.SeqStmt([first, second]), None)
        if scope == "explicit_sync":
            wait = tvm.tir.Evaluate(tvm.tir.call_intrin("handle", tvm.ir.Op.get("tl.sunmmio_sync"), 8))
            return [first, wait, second]
        copy = _dma_regions(_region_slice(src, 1, 8, 8), _region_slice(dst, 2, 8, 8), unit="odma1")
        return [first, copy, second]

    mod = _apply(tilelang.transform.ResolveSunmmioUnit()(_make_module(body)))
    assert ("tl.comm_shared_mcast_barrier" in mod.script()) == (scope in ("serial_loop", "deferred_loop"))


def test_broadcast_without_src_core_uses_per_group_barriers():
    mod = _apply(_make_module(lambda src, dst: _broadcast(src, dst)))
    barrier_init = _call_lines(mod, "T.barrier_init")
    assert len(barrier_init) == 1
    assert not _call_lines(mod, "T.barrier_arrive_and_wait")
    broadcast = _call_lines(mod, "T.broadcast_")[0]
    for mask in (15, 240, 3840, 61440):
        assert str(mask) in barrier_init[0]
        assert str(mask) in broadcast
    assert "tl.comm_barrier_candidate_masks" in broadcast


def test_barrier_budget_rejects_more_than_a4e_limit():
    def body(_src, _dst):
        return [
            tvm.tir.Evaluate(
                tvm.tir.Call(
                    "handle",
                    tvm.ir.Op.get("tl.barrier_arrive_and_wait"),
                    [tvm.tir.IntImm("int64", 1 << core)],
                )
            )
            for core in range(15)
        ]

    with pytest.raises(Exception, match="requires 15 unique barriers.*only 14"):
        _apply(_make_module(body, with_thread_extent=False))


def test_column_broadcast_expands_vertical_participants():
    mod = _apply(_make_module(lambda src, dst: _broadcast(src, dst, direction=1, src_core=0)))
    assert "4369" in _call_lines(mod, "T.barrier_init")[0]
    assert not _call_lines(mod, "T.barrier_arrive_and_wait")
    assert "4369" in _call_lines(mod, "T.broadcast_")[0]
    assert _call_lines(mod, "T.sunmmio_sync") == ["T.sunmmio_sync(16)"]


def test_non_global_function_is_unchanged():
    mod = _make_module(lambda src, dst: _broadcast(src, dst, src_core=0), is_global=False)
    assert tvm.ir.structural_equal(mod, _apply(mod))


if __name__ == "__main__":
    tilelang.testing.main()


def _tile_loop(src, dst, name):
    i = tvm.tir.Var(name, "int32")
    store = tvm.tir.BufferStore(dst, tvm.tir.BufferLoad(src, [i, 0]), [i, 0])
    return tvm.tir.For(i, 0, 32, tvm.tir.ForKind.SERIAL, store, annotations={"tile.domain": [32]})


def _explicit_wait(mask=96, annotations=None):
    return tvm.tir.Evaluate(tvm.tir.Call("handle", tvm.ir.Op.get("tl.sunmmio_sync"), [tvm.tir.IntImm("int32", mask)], annotations))


def _delegated(mod, loop):
    calls = _calls_in_loop(mod, loop, "tl.sunmmio_sync")
    assert len(calls) == 1 and int(calls[0].args[0]) == 96
    return "tl.sunmmio_tile_wait" in calls[0].annotations


@pytest.mark.parametrize("boundary", ["explicit", "opaque", "barrier", "dist", "carrier"])
def test_tile_waits_across_protocols(boundary):
    def body(src, dst):
        fence = {
            "explicit": _explicit_wait(),
            "opaque": tvm.tir.Evaluate(tvm.tir.call_extern("int32", "opaque")),
            "barrier": tvm.tir.Evaluate(
                tvm.tir.call_intrin("handle", tvm.ir.Op.get("tl.barrier_arrive_and_wait"), tvm.tir.IntImm("int64", 1))
            ),
            "dist": _dist_put(src, dst),
            "carrier": tvm.tir.AttrStmt(src.data, "sunmmio.carrier_access", 1, tvm.tir.Evaluate(0)),
        }[boundary]
        return [_tile_loop(src, dst, "before"), fence, _tile_loop(dst, src, "after")]

    with tvm.transform.PassContext(config={"tl.sunmmio_delegate_tile_waits": True}):
        mod = _apply(_make_module(body))
    assert not _delegated(mod, "before")
    assert _delegated(mod, "after")
    assert "sunmmio.carrier_access" not in mod.script()
    if boundary == "explicit":
        assert _call_lines(mod, "T.sunmmio_sync(96)") == ["T.sunmmio_sync(96)"] * 2


@pytest.mark.parametrize("early_return", [False, True])
def test_tile_waits_join_control_paths(early_return):
    def body(src, dst):
        stop = tvm.tir.Evaluate(tvm.tir.ret(0)) if early_return else _explicit_wait()
        branch = tvm.tir.IfThenElse(tvm.tir.Var("cond", "bool"), stop, _tile_loop(dst, src, "other"))
        return [_tile_loop(src, dst, "before"), branch]

    with tvm.transform.PassContext(config={"tl.sunmmio_delegate_tile_waits": True}):
        mod = _apply(_make_module(body))
    assert not _delegated(mod, "before")
    assert _delegated(mod, "other")


@pytest.mark.parametrize("kind", ["for", "while"])
def test_tile_waits_reach_next_iteration_protocol(kind):
    def body(src, dst):
        seq = tvm.tir.SeqStmt([_explicit_wait(), _tile_loop(src, dst, "inner")])
        if kind == "while":
            return tvm.tir.While(tvm.tir.Var("cond", "bool"), seq)
        return tvm.tir.For(tvm.tir.Var("outer", "int32"), 0, 3, tvm.tir.ForKind.SERIAL, seq)

    with tvm.transform.PassContext(config={"tl.sunmmio_delegate_tile_waits": True}):
        mod = _apply(_make_module(body))
    assert not _delegated(mod, "inner")


@pytest.mark.parametrize("enabled", [False, True])
def test_user_cannot_forge_tile_wait(enabled):
    mod = _make_module(
        lambda src, dst: [_tile_loop(src, dst, "body"), _explicit_wait(annotations={"tl.sunmmio_tile_wait": tvm.tir.IntImm("int32", 1)})]
    )
    with (
        tvm.transform.PassContext(config={"tl.sunmmio_delegate_tile_waits": enabled}),
        pytest.raises(Exception, match="reserved TileLang tile-wait annotation"),
    ):
        _apply(mod)


@pytest.mark.parametrize("share", [False, True])
@pytest.mark.parametrize(
    "case", ["full", "partial", "source", "branch", "dynamic", "explicit", "external", "while", "early", "nested", "lane", "peers", "recv"]
)
def test_static_mesh_requires_matching_rendezvous(case, share):
    def body(src, dst):
        send = _broadcast(src, dst, mask=3 if case == "partial" else 15, src_core=0 if case == "source" else None)
        if case in ("lane", "peers", "recv"):
            args = list(send.value.args)
            args[{"recv": 4, "lane": 5, "peers": 6}[case]] = tvm.tir.IntImm("int64", 3)
            return tvm.tir.Evaluate(tvm.tir.Call("handle", send.value.op, args))
        cond = tvm.tir.Var("cond", "bool")
        if case == "branch":
            return tvm.tir.IfThenElse(cond, send, None)
        if case == "early":
            return [tvm.tir.IfThenElse(cond, tvm.tir.Evaluate(tvm.tir.ret(0)), None), send]
        if case == "explicit":
            return [_explicit_wait(), send]
        if case == "external":
            return [tvm.tir.Evaluate(tvm.tir.call_extern("int32", "side_effect")), send]
        if case == "while":
            return tvm.tir.While(cond, send)
        if case == "nested":
            return tvm.tir.AttrStmt(tvm.te.thread_axis("threadIdx.x"), "thread_extent", 1, send)
        extent = tvm.tir.Var("n", "int32") if case == "dynamic" else 3
        return tvm.tir.For(tvm.tir.Var("i", "int32"), 0, extent, tvm.tir.ForKind.SERIAL, send)

    mod = tilelang.transform.ResolveSunmmioUnit()(_make_module(body))
    config = {"tl.sunmmio_mesh_barriers": "whole", "tl.sunmmio_share_mcast_barriers": share}
    with tvm.transform.PassContext(config=config):
        planned = _apply(mod)
    assert ("tl.sunmmio_batch_barrier" in planned.script()) == (case == "full" and share)
    if case == "full":
        assert "tl.comm_barrier_mask=T.int64(65535)" in planned.script()
    else:
        tvm.ir.assert_structural_equal(planned, _apply(mod), map_free_vars=True)


def _local_module(buffers, statements, banks=None):
    body = tvm.tir.SeqStmt(statements)
    for buf in reversed(buffers):
        annotations = {}
        if banks and buf.name in banks:
            annotations["tl.sunmmio_alloc_ping_pong"] = tvm.runtime.convert(banks[buf.name])
        body = tvm.tir.Allocate(buf.data, buf.dtype, buf.shape, True, tvm.tir.DeclBuffer(buf, body), annotations)
    body = tvm.tir.AttrStmt(tvm.te.thread_axis("blockIdx.x"), "thread_extent", 16, body)
    f = tvm.tir.PrimFunc([], body).with_attr("tir.is_global_func", True)
    return tvm.tir.transform.BindTarget(_target())(tvm.IRModule({"main": f}))


def _shared(name, scope="shared.rsram"):
    return tvm.tir.decl_buffer((32, 32), "bfloat16", name=name, scope=scope)


@pytest.mark.parametrize("case", ["opposite", "same_a", "same_w", "source_alias", "disabled", "partial_batch", "reverse"])
def test_defer_tc_wait_for_independent_mcast_pair(case):
    a, na = (_shared(n, "shared.asram") for n in ("a", "na"))
    w, nw = (_shared(n, "shared.wsram") for n in ("w", "nw"))
    acc, src, src2 = (_shared(n) for n in ("acc", "src", "src2"))
    mma = tvm.tir.Evaluate(
        tvm.tir.Call(
            "handle",
            tvm.ir.Op.get("tl.mma_sunmmio"),
            [
                _region(a, 1),
                _region(w, 1),
                _region(acc, 3),
                tvm.tir.const(False, "bool"),
                tvm.tir.const(False, "bool"),
                tvm.tir.const(True, "bool"),
                tvm.tir.const(0, "int32"),
            ],
        )
    )

    def send(source, dst, direction, unit):
        call = _broadcast(source, dst, direction=direction).value
        tag = tvm.tir.call_intrin("handle", tvm.ir.Op.get("tl.odma_unit"), tvm.tir.StringImm(unit))
        return tvm.tir.Evaluate(tvm.tir.Call("handle", call.op, [*call.args, tag]))

    pair = [send(src, na, 0, "odma1"), send(acc if case == "source_alias" else src2, nw, 1, "odma0")]
    if case == "reverse":
        pair.reverse()
    if case == "partial_batch":
        pair[1] = send(src2, nw, 1, "odma1")
    banks = {"na": "ping" if case == "same_a" else "pong", "nw": "ping" if case == "same_w" else "pong"}
    mod = _local_module([a, na, w, nw, acc, src, src2], [mma, *pair, _explicit_wait(4)], banks)
    with tvm.transform.PassContext(config={"tl.sunmmio_overlap_banked_tc": case != "disabled"}):
        script = _apply(mod).script()
    if case in ("opposite", "reverse"):
        assert script.rindex("T.broadcast_") < script.index("T.sunmmio_sync(4)")
        assert script.count("tl.comm_mcast_deferred_sync=4") == 2
    else:
        assert script.index("T.sunmmio_sync(4)") < script.index("T.broadcast_")


@pytest.mark.parametrize("case", ["independent", "read", "write", "alias", "explicit", "opaque", "disabled", "zero", "dynamic"])
def test_move_only_independent_tile_entry_waits(case):
    a, b, x, y = (_shared(n) for n in ("a", "b", "x", "y"))
    src = b if case == "read" else x
    dst = a if case == "write" else y
    if case == "alias":
        src = tvm.tir.decl_buffer((32, 32), "bfloat16", name="alias", scope="shared.rsram", data=b.data)
    loop = _tile_loop(src, dst, "tile")
    body = loop.body
    if case == "explicit":
        body = tvm.tir.SeqStmt([body, _explicit_wait(1)])
    if case == "opaque":
        body = tvm.tir.SeqStmt([body, tvm.tir.Evaluate(tvm.tir.call_extern("int32", "opaque"))])
    extent = 0 if case == "zero" else tvm.tir.Var("n", "int32") if case == "dynamic" else 32
    loop = tvm.tir.For(loop.loop_var, 0, extent, loop.kind, body, annotations=loop.annotations)
    mod = _local_module([a, b, x, y], [_dma(a, b), loop])
    with tvm.transform.PassContext(config={"tl.sunmmio_defer_tile_units": case != "disabled"}):
        planned = _apply(mod)
    text = planned.script()
    eligible = case in ("independent", "zero")
    assert ("tl.sunmmio_tile_deferred_sync" in text) == eligible
    assert (text.index("T.sunmmio_sync(1)") > text.index("for tile")) == eligible
