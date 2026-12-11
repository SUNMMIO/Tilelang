import os

import pytest
import tilelang.testing
from tilelang import tvm
from tilelang.layout import make_nz_layout, make_zz_layout
from tilelang.utils.target import determine_target

from testing.python.sunmmio.common.codegen_validation import (
    assert_source_contains,
    codegen_sunmmio_suvm_mlir,
    validate_suvm_mlir_with_npuir_opt,
    write_sunmmio_codegen_logs,
)


os.environ.setdefault("SUNMMIO_TEST_PRINT", "0")
MCAST_VERIFY_ARGS = ("--verify-each", "--suvm-verify-mcast-sync")


def _to_device_kernel_func(func, name="main"):
    return (
        func.with_attr("global_symbol", name)
        .with_attr("calling_conv", int(tvm.ir.CallingConv.DEVICE_KERNEL_LAUNCH))
        .with_attr("tir.is_global_func", True)
    )


def _primfunc_from_stmt(stmt, params=None, name="main"):
    return _to_device_kernel_func(tvm.tir.PrimFunc(params or [], stmt), name)


def _resolve_transfer_units(mod, target, *, inject_sync=False):
    mod = tvm.tir.transform.BindTarget(target)(mod)
    mod = tvm.ffi.get_global_func("tl.transform.ResolveSunmmioUnit")()(mod)
    if inject_sync:
        mod = tvm.ffi.get_global_func("tl.transform.InjectSunmmioSync")()(mod)
    return mod


def _build_sunmmio_source_from_stmt(stmt, params=None, *, inject_sync=False):
    target = determine_target("Sunmmio", return_object=True)
    mod = tvm.IRModule({"main": _primfunc_from_stmt(stmt, params=params)})
    mod = _resolve_transfer_units(mod, target, inject_sync=inject_sync)
    builder = tvm.ffi.get_global_func("target.build.tilelang_sunmmio_without_compile")
    return mod, builder(mod, target, "suvm").inspect_source()


def _build_sunmmio_source_from_module(mod):
    target = determine_target("Sunmmio", return_object=True)
    mod = _resolve_transfer_units(mod, target)
    builder = tvm.ffi.get_global_func("target.build.tilelang_sunmmio_without_compile")
    return builder(mod, target, "suvm").inspect_source()


def _validate_stmt_codegen(
    stmt,
    tmp_path,
    *,
    mlir_filename,
    expected_fragments=(),
    params=None,
    opt_args=("-suvm-device-validate",),
):
    tir_mod, src = _build_sunmmio_source_from_stmt(stmt, params=params, inject_sync=True)
    assert_source_contains(src, ("module", "suvm.device_arch", "func.func @", *expected_fragments))
    assert "!suvm.token" not in src
    assert "suvm.wait_token" not in src
    write_sunmmio_codegen_logs(case_name=mlir_filename, tir_mod=tir_mod, mlir_src=src)
    validate_suvm_mlir_with_npuir_opt(
        src,
        tmp_path,
        mlir_filename=mlir_filename,
        opt_args=opt_args,
    )
    return src


def _shared_buffers(dtype="bfloat16", shape=(32, 32)):
    elem_ty = tvm.ir.PrimType(dtype)
    src_data = tvm.tir.Var("src_data", tvm.ir.PointerType(elem_ty, "shared.rsram"))
    dst_data = tvm.tir.Var("dst_data", tvm.ir.PointerType(elem_ty, "shared.asram"))
    src_buf = tvm.tir.decl_buffer(shape, dtype, name="Src", data=src_data, scope="shared.rsram")
    dst_buf = tvm.tir.decl_buffer(shape, dtype, name="Dst", data=dst_data, scope="shared.asram")
    return src_data, dst_data, src_buf, dst_buf


def _region(buf, access, extents=(32, 32)):
    return tvm.tir.call_intrin(
        "handle",
        tvm.ir.Op.get("tl.tileop.region"),
        tvm.tir.BufferLoad(buf, [tvm.tir.IntImm("int32", 0), tvm.tir.IntImm("int32", 0)]),
        tvm.tir.IntImm("int32", access),
        *[tvm.tir.IntImm("int32", extent) for extent in extents],
    )


def _broadcast(src_buf, dst_buf, *, direction=0, mask=None, src_core=None, extents=(32, 32)):
    args = [
        _region(src_buf, 1, extents=extents),
        _region(dst_buf, 2, extents=extents),
        tvm.tir.IntImm("int32", direction),
        mask if mask is not None else tvm.tir.IntImm("int64", 15),
        mask if mask is not None else tvm.tir.IntImm("int64", 15),
        tvm.tir.IntImm("int64", -1),
        mask if mask is not None else tvm.tir.IntImm("int64", 15),
        tvm.tir.IntImm("int32", 0),
    ]
    if src_core is not None:
        args.append(src_core)
    return tvm.tir.Call("handle", tvm.ir.Op.get("tl.broadcast_"), args)


def _dma(src_buf, dst_buf):
    return tvm.tir.Call(
        "handle",
        tvm.ir.Op.get("tl.dma_copy"),
        [
            _region(src_buf, 1),
            _region(dst_buf, 2),
            tvm.tir.IntImm("int32", 0),
        ],
    )


def _unit_sync(mask):
    return tvm.tir.Call(
        "handle",
        tvm.ir.Op.get("tl.sunmmio_sync"),
        [tvm.tir.IntImm("int32", mask)],
    )


def _with_decl_buffers(stmt, buffers):
    for buf in reversed(buffers):
        stmt = tvm.tir.DeclBuffer(buf, stmt)
    return stmt


def _with_thread_extent(stmt):
    block = tvm.te.thread_axis("blockIdx.x")
    return tvm.tir.AttrStmt(
        block,
        "thread_extent",
        tvm.tir.IntImm("int32", 16),
        stmt,
    )


def _broadcast_stmt(*, direction=0, mask=None, src_core=None):
    src_data, dst_data, src_buf, dst_buf = _shared_buffers()
    body = tvm.tir.Evaluate(_broadcast(src_buf, dst_buf, direction=direction, mask=mask, src_core=src_core))
    body = _with_thread_extent(body)
    return _with_decl_buffers(body, [src_buf, dst_buf]), [src_data, dst_data]


def test_unit_sync_marker_prunes_idle_units(tmp_path):
    # TileLang's mask is independent from NPU-IR's enum values: bit 0 is
    # ODMA0 and bit 2 is TC. Only ODMA0 is pending at the marker.
    elem_ty = tvm.ir.PrimType("bfloat16")
    src_data = tvm.tir.Var("src_data", tvm.ir.PointerType(elem_ty, "global"))
    dst_data = tvm.tir.Var("dst_data", tvm.ir.PointerType(elem_ty, "shared.rsram"))
    src_buf = tvm.tir.decl_buffer((32, 32), "bfloat16", name="Src", data=src_data, scope="global")
    dst_buf = tvm.tir.decl_buffer((32, 32), "bfloat16", name="Dst", data=dst_data, scope="shared.rsram")
    body = tvm.tir.SeqStmt(
        [
            tvm.tir.Evaluate(_dma(src_buf, dst_buf)),
            tvm.tir.Evaluate(_unit_sync(0b101)),
        ]
    )
    stmt = _with_decl_buffers(body, [src_buf, dst_buf])
    src = _validate_stmt_codegen(
        stmt,
        tmp_path,
        params=[src_data, dst_data],
        mlir_filename="unit_sync_suvm.mlir",
        expected_fragments=("suvm.copy_async", "suvm.sync"),
        opt_args=("--verify-each", "--suvm-to-llvm-pipeline"),
    )
    sync_line = next(line for line in src.splitlines() if "suvm.sync" in line)
    assert "odma0" in sync_line
    assert "tc" not in sync_line
    assert "!suvm.token" not in src
    assert "suvm.wait_token" not in src


@pytest.mark.parametrize(
    ("direction", "mcast_dst_scope", "link_name", "link_bit", "dma_order"),
    [
        pytest.param(0, "shared.asram", "hlink", 0b01000, ("odma0", "odma1"), id="hlink"),
        pytest.param(1, "shared.wsram", "vlink", 0b10000, ("odma1", "odma0"), id="vlink"),
    ],
)
def test_unit_sync_marker_prunes_link_completed_by_odma_reuse(
    tmp_path,
    direction,
    mcast_dst_scope,
    link_name,
    link_bit,
    dma_order,
):
    elem_ty = tvm.ir.PrimType("bfloat16")

    def make_buffer(name, scope):
        data = tvm.tir.Var(f"{name}_data", tvm.ir.PointerType(elem_ty, scope))
        return data, tvm.tir.decl_buffer((32, 32), "bfloat16", name=name, data=data, scope=scope)

    mcast_src_data, mcast_src = make_buffer("McastSrc", "shared.rsram")
    mcast_dst_data, mcast_dst = make_buffer("McastDst", mcast_dst_scope)
    odma0_src_data, odma0_src = make_buffer("Odma0Src", "global")
    odma0_dst_data, odma0_dst = make_buffer("Odma0Dst", "shared.rsram")
    odma1_src_data, odma1_src = make_buffer("Odma1Src", "shared.rsram")
    odma1_dst_data, odma1_dst = make_buffer("Odma1Dst", "shared.asram")
    dmas = {
        "odma0": tvm.tir.Evaluate(_dma(odma0_src, odma0_dst)),
        "odma1": tvm.tir.Evaluate(_dma(odma1_src, odma1_dst)),
    }
    body = tvm.tir.SeqStmt(
        [
            tvm.tir.Evaluate(_broadcast(mcast_src, mcast_dst, direction=direction)),
            *(dmas[name] for name in dma_order),
            tvm.tir.Evaluate(_unit_sync(0b00011 | link_bit)),
        ]
    )
    buffers = [mcast_src, mcast_dst, odma0_src, odma0_dst, odma1_src, odma1_dst]
    params = [mcast_src_data, mcast_dst_data, odma0_src_data, odma0_dst_data, odma1_src_data, odma1_dst_data]
    src = _validate_stmt_codegen(
        _with_decl_buffers(_with_thread_extent(body), buffers),
        tmp_path,
        params=params,
        mlir_filename=f"sync_marker_prunes_completed_{link_name}.mlir",
        expected_fragments=("suvm.mcast.submit", "suvm.copy_async", "suvm.sync"),
        opt_args=MCAST_VERIFY_ARGS,
    )

    sync_lines = [line.replace(" ", "") for line in src.splitlines() if "suvm.sync" in line]
    assert len(sync_lines) == 2
    assert sync_lines[0] == f"suvm.sync{link_name}"
    assert sync_lines[1] == "suvm.syncodma0,odma1"


@pytest.mark.parametrize(
    "extent, fallback, conflict",
    [
        pytest.param(None, False, "none", id="straight-line-independent"),
        pytest.param(None, False, "both", id="straight-line-overwrite"),
        pytest.param(0, True, "none", id="zero-iterations"),
        pytest.param(1, True, "none", id="one-iteration"),
        pytest.param(3, True, "none", id="ordinary-loop-independent"),
        pytest.param(3, True, "both", id="ordinary-loop-overwrite"),
        pytest.param(3, True, "backedge", id="ordinary-loop-backedge-overwrite"),
        pytest.param(3, False, "none", id="planned-loop-independent"),
    ],
)
def test_multicast_waits_only_for_dependent_local_work(tmp_path, extent, fallback, conflict):
    def make_buffer(name, scope, dtype="bfloat16"):
        data = tvm.tir.Var(f"{name}_data", tvm.ir.PointerType(tvm.ir.PrimType(dtype), scope))
        return tvm.tir.decl_buffer((32, 32), dtype, name=name, data=data, scope=scope)

    def mma(weight, clear):
        return tvm.tir.call_intrin(
            "handle",
            tvm.ir.Op.get("tl.mma_sunmmio"),
            _region(activation, 1),
            _region(weight, 1),
            _region(accum, 3),
            tvm.tir.IntImm("bool", False),
            tvm.tir.IntImm("bool", False),
            tvm.tir.IntImm("bool", clear),
            tvm.tir.IntImm("int32", 0),
        )

    activation = make_buffer("Activation", "shared.asram")
    ping = make_buffer("Ping", "shared.wsram")
    dst = ping if conflict == "both" else make_buffer("Pong", "shared.wsram")
    accum = make_buffer("Accum", "shared.rsram", "float32")
    weights = make_buffer("Weights", "shared.rsram")
    copy_src = make_buffer("CopySrc", "shared.rsram")
    copy_dst = make_buffer("CopyDst", "shared.rsram")
    buffers = [activation, ping, accum, weights, copy_src, copy_dst]
    if dst is not ping:
        buffers.append(dst)
    prologue = tvm.tir.Evaluate(mma(ping, clear=True))
    transfers = [tvm.tir.Evaluate(_dma(copy_src, copy_dst)), tvm.tir.Evaluate(_broadcast(weights, dst, direction=1))]
    if extent is None:
        body = tvm.tir.SeqStmt([prologue, *transfers, tvm.tir.Evaluate(mma(dst, clear=False))])
    else:
        link_wait = tvm.tir.Evaluate(_unit_sync(16))
        if fallback:
            # A lexical scope around the link wait selects ordinary loop analysis.
            link_wait = tvm.tir.LetStmt(tvm.tir.Var("link_wait_scope", "int32"), 0, link_wait)
        tail = tvm.tir.Evaluate(mma(dst if conflict == "backedge" else ping, clear=False))
        loop_body = [*transfers, link_wait, tail]
        loop = tvm.tir.For(tvm.tir.Var("i", "int32"), 0, extent, tvm.tir.ForKind.SERIAL, tvm.tir.SeqStmt(loop_body))
        body = tvm.tir.SeqStmt([prologue, loop, tvm.tir.Evaluate(mma(ping, clear=False))])
    for buf in reversed(buffers):
        body = tvm.tir.Allocate(buf.data, buf.dtype, buf.shape, True, tvm.tir.DeclBuffer(buf, body))
    stmt = _with_thread_extent(body)
    zz = make_zz_layout((32, 32))
    nz = make_nz_layout((32, 32), [0, 1], (32, 32))
    func = _primfunc_from_stmt(stmt).with_attr("layout_map", {activation: zz, accum: zz, weights: nz, ping: nz, dst: nz})
    target = determine_target("Sunmmio", return_object=True)
    mod = _resolve_transfer_units(tvm.IRModule({"main": func}), target, inject_sync=True)
    src = codegen_sunmmio_suvm_mlir(mod)
    validate_suvm_mlir_with_npuir_opt(src, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))

    tir = mod.script()
    [broadcast] = [line for line in tir.splitlines() if "T.broadcast_(" in line]
    ops = src.splitlines()
    mma_indices = [i for i, line in enumerate(ops) if "suvm.tc.mma" in line]
    first_mma, second_mma = mma_indices[:2]
    [copy] = [i for i, line in enumerate(ops) if "suvm.copy_async" in line]
    [submit] = [i for i, line in enumerate(ops) if "suvm.mcast.submit" in line]
    barriers = [i for i, line in enumerate(ops) if "suvm.barrier.arrive_and_wait" in line]
    assert "unit = odma1" in ops[copy]
    assert first_mma < copy < min(barriers) < submit < second_mma

    def wait_after(start, unit):
        return next(i for i in range(start + 1, len(ops)) if "suvm.sync" in ops[i] and unit in ops[i].strip().split()[1].split(","))

    tc_wait = wait_after(first_mma, "tc")
    if extent != 0:
        assert submit < wait_after(copy, "odma1")
    vlink_wait = wait_after(submit, "vlink")
    assert submit < vlink_wait < max(barriers)
    if extent is not None:
        assert ("tl.sunmmio_loop_deferred_sync" in tir) == (fallback and extent > 1)
        assert ("tl.sunmmio_loop_carried_sync" in tir) == (not fallback and extent > 1)
        loop_begin = next(i for i, line in enumerate(ops) if "scf.for" in line)
        last_mma = mma_indices[-1]
        assert first_mma < loop_begin < copy < submit < second_mma < last_mma
        assert second_mma < wait_after(second_mma, "tc") < last_mma
        if extent > 1:
            if conflict != "none":
                assert copy < tc_wait < min(barriers)
            else:
                assert submit < tc_wait < second_mma
                assert "tl.comm_mcast_deferred_sync=6" in broadcast
        return

    expected_deferred = 2 if conflict == "both" else 6  # ODMA1 can overlap in both cases.
    assert f"tl.comm_mcast_deferred_sync={expected_deferred}" in broadcast
    assert vlink_wait < second_mma
    if conflict == "both":
        assert copy < tc_wait < min(barriers)
    else:
        assert submit < tc_wait < second_mma


def test_broadcast_dynamic_row_mask_uses_per_group_barrier_ids(tmp_path):
    stmt, params = _broadcast_stmt()
    src = _validate_stmt_codegen(
        stmt,
        tmp_path,
        params=params,
        mlir_filename="broadcast_dynamic_row_mask_suvm.mlir",
        expected_fragments=(
            "suvm.get_partitioned_tile_view",
            "suvm.mcast.config",
            "suvm.mcast.submit",
            "suvm.sync",
        ),
        opt_args=MCAST_VERIFY_ARGS,
    )
    lines = src.splitlines()
    assert src.count("suvm.mcast.config") == 1
    assert src.count("suvm.mcast.submit") == 1
    barrier_indices = [i for i, line in enumerate(lines) if "suvm.barrier.arrive_and_wait" in line]
    config_index = next(i for i, line in enumerate(lines) if "suvm.mcast.config" in line)
    submit_index = next(i for i, line in enumerate(lines) if "suvm.mcast.submit" in line)
    sync_index = next(i for i, line in enumerate(lines) if "suvm.sync" in line)
    assert src.count("suvm.barrier.init") == 4
    for mask in (15, 240, 3840, 61440):
        assert f"suvm.barrier.init mask = {mask}" in src
    assert len(barrier_indices) == 8
    assert config_index < max(barrier_indices[:4]) < submit_index < sync_index < min(barrier_indices[4:])
    assert any("suvm.sync" in line and "hlink" in line for line in lines)


def test_independent_row_col_broadcasts_share_launch_batch(tmp_path):
    def make_rsram_buffer(name):
        elem_ty = tvm.ir.PrimType("bfloat16")
        data = tvm.tir.Var(
            f"{name}_data",
            tvm.ir.PointerType(elem_ty, "shared.rsram"),
        )
        buffer = tvm.tir.decl_buffer(
            (32, 32),
            "bfloat16",
            name=name,
            data=data,
            scope="shared.rsram",
        )
        return data, buffer

    src0_data, src0 = make_rsram_buffer("src0")
    dst0_data, dst0 = make_rsram_buffer("dst0")
    src1_data, src1 = make_rsram_buffer("src1")
    dst1_data, dst1 = make_rsram_buffer("dst1")
    body = tvm.tir.SeqStmt(
        [
            tvm.tir.Evaluate(_broadcast(src0, dst0, direction=0)),
            tvm.tir.Evaluate(_broadcast(src1, dst1, direction=1)),
        ]
    )
    stmt = _with_decl_buffers(
        _with_thread_extent(body),
        [src0, dst0, src1, dst1],
    )
    src = _validate_stmt_codegen(
        stmt,
        tmp_path,
        params=[src0_data, dst0_data, src1_data, dst1_data],
        mlir_filename="independent_row_col_broadcast_suvm.mlir",
        expected_fragments=("suvm.mcast.config", "suvm.mcast.submit", "suvm.sync"),
        opt_args=("--verify-each", "--suvm-to-llvm-pipeline"),
    )
    sync_lines = [line for line in src.splitlines() if "suvm.sync" in line]
    assert len(sync_lines) == 1
    assert "hlink" in sync_lines[0] and "vlink" in sync_lines[0]
    assert src.count("suvm.mcast.config") == 2
    assert src.count("suvm.mcast.submit") == 2
    assert src.count("suvm.barrier.init") == 8
    assert src.count("suvm.barrier.arrive_and_wait") == 16
    lines = src.splitlines()
    config_indices = [i for i, line in enumerate(lines) if "suvm.mcast.config" in line]
    pre_barriers = [i for i, line in enumerate(lines) if "suvm.barrier.arrive_and_wait" in line][:8]
    submit_indices = [i for i, line in enumerate(lines) if "suvm.mcast.submit" in line]
    sync_index = next(i for i, line in enumerate(lines) if "suvm.sync" in line)
    assert max(config_indices) < max(pre_barriers) < min(submit_indices)
    assert submit_indices[0] < submit_indices[1] < sync_index


@pytest.mark.parametrize("control_kind", ["if", "for", "while"])
def test_incoming_multicast_epoch_crosses_neutral_control_flow(control_kind, tmp_path):
    elem_ty = tvm.ir.PrimType("bfloat16")
    src_data = tvm.tir.Var("src_data", tvm.ir.PointerType(elem_ty, "shared.rsram"))
    dst_data = tvm.tir.Var("dst_data", tvm.ir.PointerType(elem_ty, "shared.rsram"))
    output_data = tvm.tir.Var("output_data", tvm.ir.PointerType(elem_ty, "global"))
    src_buf = tvm.tir.decl_buffer((32, 32), "bfloat16", name="Source", data=src_data, scope="shared.rsram")
    dst_buf = tvm.tir.decl_buffer((32, 32), "bfloat16", name="Destination", data=dst_data, scope="shared.rsram")
    output_buf = tvm.tir.decl_buffer((32, 32), "bfloat16", name="Output", data=output_data, scope="global")
    noop = tvm.tir.Evaluate(tvm.tir.IntImm("int32", 0))
    params = [src_data, dst_data, output_data]
    if control_kind == "if":
        cond = tvm.tir.Var("cond", "bool")
        control = tvm.tir.IfThenElse(cond, noop, noop)
        params.append(cond)
        control_op = "scf.if %arg3"
    elif control_kind == "for":
        i = tvm.tir.Var("i", "int32")
        control = tvm.tir.For(i, 0, 4, tvm.tir.ForKind.SERIAL, tvm.tir.Evaluate(i))
        control_op = "scf.for"
    else:
        control = tvm.tir.While(tvm.tir.IntImm("bool", 0), noop)
        control_op = "scf.while"
    stmt = _with_decl_buffers(
        _with_thread_extent(
            tvm.tir.SeqStmt(
                [
                    tvm.tir.Evaluate(_broadcast(src_buf, dst_buf)),
                    control,
                    tvm.tir.Evaluate(_dma(dst_buf, output_buf)),
                ]
            )
        ),
        [src_buf, dst_buf, output_buf],
    )
    src = _validate_stmt_codegen(
        stmt,
        tmp_path,
        params=params,
        mlir_filename=f"mcast_neutral_{control_kind}_suvm.mlir",
        expected_fragments=(control_op, "suvm.mcast.submit", "suvm.sync", "suvm.copy_async"),
        opt_args=MCAST_VERIFY_ARGS,
    )
    lines = src.splitlines()
    submit = next(i for i, line in enumerate(lines) if "suvm.mcast.submit" in line)
    control_index = next(i for i, line in enumerate(lines) if control_op in line)
    link_sync = next(i for i, line in enumerate(lines) if "suvm.sync" in line and "hlink" in line)
    copy = next(i for i, line in enumerate(lines) if "suvm.copy_async" in line)
    assert submit < control_index < link_sync < copy


def test_broadcast_local_dynamic_mask_uses_exact_domain_for_budget():
    src_data, dst_data, src_buf, dst_buf = _shared_buffers()
    bx = tvm.tir.Var("bx", "int32")
    bx_i64 = tvm.tir.Cast("int64", bx)
    one = tvm.tir.IntImm("int64", 1)
    mask = tvm.tir.bitwise_or(
        tvm.tir.shift_left(one, bx_i64),
        tvm.tir.shift_left(one, bx_i64 + tvm.tir.IntImm("int64", 1)),
    )
    body = tvm.tir.Evaluate(_broadcast(src_buf, dst_buf, mask=mask))
    stmt = _with_decl_buffers(
        _with_thread_extent(tvm.tir.For(bx, 0, 3, tvm.tir.ForKind.SERIAL, body)),
        [src_buf, dst_buf],
    )
    with pytest.raises(Exception, match="requires 28 unique barriers.*only 14"):
        _build_sunmmio_source_from_stmt(stmt, params=[src_data, dst_data], inject_sync=True)


def test_broadcast_missing_dynamic_mask_fails_loudly():
    src_data, dst_data, src_buf, dst_buf = _shared_buffers()
    body = tvm.tir.Evaluate(_broadcast(src_buf, dst_buf, mask=tvm.tir.Var("missing_mask", "int64")))
    stmt = _with_decl_buffers(body, [src_buf, dst_buf])
    with pytest.raises(Exception, match="unbound TIR var.*missing_mask"):
        _build_sunmmio_source_from_stmt(stmt, params=[src_data, dst_data])


def test_broadcast_a4e_alignment_fails_during_codegen():
    shape = (16, 16)
    src_data, dst_data, src_buf, dst_buf = _shared_buffers(shape=shape)
    body = tvm.tir.Evaluate(_broadcast(src_buf, dst_buf, extents=shape))
    stmt = _with_decl_buffers(_with_thread_extent(body), [src_buf, dst_buf])
    with pytest.raises(Exception, match="violates A4E multicast data-path constraints"):
        _build_sunmmio_source_from_stmt(stmt, params=[src_data, dst_data], inject_sync=True)


def test_broadcast_with_src_core_uses_uniform_mcast_control(tmp_path):
    stmt, params = _broadcast_stmt(src_core=tvm.tir.IntImm("int32", 0))
    src = _validate_stmt_codegen(
        stmt,
        tmp_path,
        params=params,
        mlir_filename="broadcast_src_core_uniform_suvm.mlir",
        expected_fragments=(
            "suvm.get_core_id",
            "send_mask",
            "recv_mask",
            "suvm.mcast.config",
            "suvm.mcast.submit",
            "suvm.sync",
        ),
        opt_args=MCAST_VERIFY_ARGS,
    )
    lines = src.splitlines()
    barrier_indices = [i for i, line in enumerate(lines) if "suvm.barrier.arrive_and_wait" in line]
    config_index = next(i for i, line in enumerate(lines) if "suvm.mcast.config" in line)
    submit_index = next(i for i, line in enumerate(lines) if "suvm.mcast.submit" in line)
    sync_index = next(i for i, line in enumerate(lines) if "suvm.sync" in line)
    assert len(barrier_indices) == 2
    assert "scf.if" not in src
    assert config_index < barrier_indices[0] < submit_index < sync_index < barrier_indices[1]


def test_broadcast_with_current_core_skips_sender_guard(tmp_path):
    src_data, dst_data, src_buf, dst_buf = _shared_buffers()
    block = tvm.te.thread_axis("blockIdx.x")
    body = tvm.tir.Evaluate(_broadcast(src_buf, dst_buf, src_core=block.var))
    body = tvm.tir.AttrStmt(block, "thread_extent", tvm.tir.IntImm("int32", 16), body)
    stmt = _with_decl_buffers(body, [src_buf, dst_buf])

    src = _validate_stmt_codegen(
        stmt,
        tmp_path,
        params=[src_data, dst_data],
        mlir_filename="broadcast_current_core_suvm.mlir",
        expected_fragments=("suvm.get_core_id", "suvm.mcast.config", "suvm.mcast.submit", "suvm.sync"),
        opt_args=MCAST_VERIFY_ARGS,
    )
    assert src.count("suvm.get_core_id") == 1
    assert src.count("suvm.mcast.config") == 1
    assert src.count("suvm.mcast.submit") == 1


def test_explicit_unit_sync_consumes_pending_codegen_state():
    src_data, dst_data, src_buf, dst_buf = _shared_buffers()
    body = tvm.tir.SeqStmt(
        [
            tvm.tir.Evaluate(_dma(src_buf, dst_buf)),
            tvm.tir.Evaluate(_unit_sync(0b11)),
        ]
    )
    stmt = _with_decl_buffers(body, [src_buf, dst_buf])
    _, src = _build_sunmmio_source_from_stmt(
        stmt,
        params=[src_data, dst_data],
    )
    assert src.count("suvm.copy_async") == 1
    assert src.count("suvm.sync") == 1


def test_explicit_unit_sync_without_pending_work_is_elided():
    src_data, dst_data, src_buf, dst_buf = _shared_buffers()
    stmt = _with_decl_buffers(
        tvm.tir.Evaluate(_unit_sync(0b1100000)),
        [src_buf, dst_buf],
    )
    _, src = _build_sunmmio_source_from_stmt(
        stmt,
        params=[src_data, dst_data],
    )
    assert "suvm.sync" not in src


@pytest.mark.parametrize("control_kind", ["if", "for", "while"])
def test_independent_control_flow_defers_dma_wait_to_consumer(control_kind, tmp_path):
    elem_ty = tvm.ir.PrimType("bfloat16")
    source_data = tvm.tir.Var("source", tvm.ir.PointerType(elem_ty, "global"))
    stage_data = tvm.tir.Var("stage", tvm.ir.PointerType(elem_ty, "shared.rsram"))
    output_data = tvm.tir.Var("output", tvm.ir.PointerType(elem_ty, "global"))
    source = tvm.tir.decl_buffer((32, 32), "bfloat16", name="Source", data=source_data, scope="global")
    stage = tvm.tir.decl_buffer((32, 32), "bfloat16", name="Stage", data=stage_data, scope="shared.rsram")
    output = tvm.tir.decl_buffer((32, 32), "bfloat16", name="Output", data=output_data, scope="global")
    noop = tvm.tir.Evaluate(tvm.tir.IntImm("int32", 0))
    if control_kind == "if":
        control = tvm.tir.IfThenElse(tvm.tir.IntImm("bool", 1), noop, None)
        control_op = "scf.if"
    elif control_kind == "for":
        i = tvm.tir.Var("i", "int32")
        control = tvm.tir.For(i, 0, 4, tvm.tir.ForKind.SERIAL, tvm.tir.Evaluate(i))
        control_op = "scf.for"
    else:
        control = tvm.tir.While(tvm.tir.IntImm("bool", 0), noop)
        control_op = "scf.while"

    stmt = _with_decl_buffers(
        tvm.tir.SeqStmt(
            [
                tvm.tir.Evaluate(_dma(source, stage)),
                control,
                tvm.tir.Evaluate(_dma(stage, output)),
            ]
        ),
        [source, stage, output],
    )
    src = _validate_stmt_codegen(
        stmt,
        tmp_path,
        params=[source_data, stage_data, output_data],
        mlir_filename=f"independent_{control_kind}_sync_placement.mlir",
        expected_fragments=(control_op, "suvm.copy_async", "suvm.sync"),
        opt_args=("--verify-each", "--suvm-to-llvm-pipeline"),
    )
    lines = src.splitlines()
    copies = [i for i, line in enumerate(lines) if "suvm.copy_async" in line]
    control_index = next(i for i, line in enumerate(lines) if control_op in line)
    sync_index = next(i for i, line in enumerate(lines) if "suvm.sync" in line)
    assert copies[0] < control_index < sync_index < copies[1]


def test_dma_source_offset_inserts_wait_for_physical_overlap(tmp_path):
    elem_ty = tvm.ir.PrimType("bfloat16")
    source_data = tvm.tir.Var("source", tvm.ir.PointerType(elem_ty, "global"))
    backing_data = tvm.tir.Var("backing", tvm.ir.PointerType(elem_ty, "shared.rsram"))
    sink_data = tvm.tir.Var("sink", tvm.ir.PointerType(elem_ty, "shared.asram"))
    source = tvm.tir.decl_buffer((1, 32, 32), "bfloat16", name="Source", data=source_data, scope="global")
    backing = tvm.tir.decl_buffer((2, 32, 32), "bfloat16", name="Backing", data=backing_data, scope="shared.rsram")
    sink = tvm.tir.decl_buffer((1, 32, 32), "bfloat16", name="Sink", data=sink_data, scope="shared.asram")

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

    first = tvm.tir.Call(
        "handle",
        tvm.ir.Op.get("tl.dma_copy"),
        [region(backing, 1, 0), region(sink, 2, 0), tvm.tir.IntImm("int32", 1024)],
    )
    second = tvm.tir.Call(
        "handle",
        tvm.ir.Op.get("tl.dma_copy"),
        [region(source, 1, 0), region(backing, 2, 1), tvm.tir.IntImm("int32", 0)],
    )
    body = tvm.tir.SeqStmt([tvm.tir.Evaluate(first), tvm.tir.Evaluate(second)])
    body = tvm.tir.DeclBuffer(
        source,
        tvm.tir.Allocate(
            backing_data,
            backing.dtype,
            backing.shape,
            tvm.tir.const(True),
            tvm.tir.DeclBuffer(
                backing,
                tvm.tir.Allocate(
                    sink_data,
                    sink.dtype,
                    sink.shape,
                    tvm.tir.const(True),
                    tvm.tir.DeclBuffer(sink, body),
                ),
            ),
        ),
    )
    src = _validate_stmt_codegen(
        body,
        tmp_path,
        params=[source_data],
        mlir_filename="dma_source_offset_overlap_sync.mlir",
        expected_fragments=("suvm.copy_async", "suvm.sync"),
        opt_args=("--verify-each", "--suvm-to-llvm-pipeline"),
    )
    lines = src.splitlines()
    copies = [i for i, line in enumerate(lines) if "suvm.copy_async" in line]
    sync = next(i for i, line in enumerate(lines) if "suvm.sync" in line and "odma1" in line)
    assert copies[0] < sync < copies[1]


def test_one_branch_sync_preserves_pending_state_on_other_branch():
    src_data, dst_data, src_buf, dst_buf = _shared_buffers()
    cond = tvm.tir.Var("cond", "bool")
    body = tvm.tir.SeqStmt(
        [
            tvm.tir.Evaluate(_dma(src_buf, dst_buf)),
            tvm.tir.IfThenElse(
                cond,
                tvm.tir.Evaluate(_unit_sync(0b11)),
                tvm.tir.Evaluate(tvm.tir.IntImm("int32", 0)),
            ),
        ]
    )
    stmt = _with_decl_buffers(body, [src_buf, dst_buf])
    _, src = _build_sunmmio_source_from_stmt(
        stmt,
        params=[src_data, dst_data, cond],
    )
    assert "scf.if" in src
    assert src.count("suvm.sync") == 2


def test_zero_trip_loop_preserves_entry_pending_state():
    src_data, dst_data, src_buf, dst_buf = _shared_buffers()
    i = tvm.tir.Var("i", "int32")
    extent = tvm.tir.Var("extent", "int32")
    body = tvm.tir.SeqStmt(
        [
            tvm.tir.Evaluate(_dma(src_buf, dst_buf)),
            tvm.tir.For(
                i,
                0,
                extent,
                tvm.tir.ForKind.SERIAL,
                tvm.tir.Evaluate(_unit_sync(0b11)),
            ),
        ]
    )
    stmt = _with_decl_buffers(body, [src_buf, dst_buf])
    _, src = _build_sunmmio_source_from_stmt(
        stmt,
        params=[src_data, dst_data, extent],
    )
    assert "scf.for" in src
    assert src.count("suvm.sync") == 2


def test_while_condition_tile_load_consumed_by_compare_needs_no_sync():
    elem_ty = tvm.ir.PrimType("int32")
    state_data = tvm.tir.Var(
        "state_data",
        tvm.ir.PointerType(elem_ty, "shared.rsram"),
    )
    state = tvm.tir.decl_buffer(
        (32, 32),
        "int32",
        name="State",
        data=state_data,
        scope="shared.rsram",
    )
    zero = tvm.tir.IntImm("int32", 0)
    condition = tvm.tir.BufferLoad(state, [zero, zero]) > zero
    body = tvm.tir.Evaluate(_unit_sync(0b1100000))
    stmt = _with_decl_buffers(tvm.tir.While(condition, body), [state])

    _, src = _build_sunmmio_source_from_stmt(stmt, params=[state_data])
    lines = src.splitlines()
    sync_indices = [i for i, line in enumerate(lines) if "suvm.sync" in line]
    return_index = next(i for i, line in enumerate(lines) if line.strip() == "return")
    assert "scf.while" in src
    assert "suvm.tile.load" in src
    assert not sync_indices
    assert return_index > 0


def test_while_initial_false_preserves_entry_pending_state():
    src_data, dst_data, src_buf, dst_buf = _shared_buffers()
    cond = tvm.tir.Var("cond", "bool")
    body = tvm.tir.SeqStmt(
        [
            tvm.tir.Evaluate(_dma(src_buf, dst_buf)),
            tvm.tir.While(cond, tvm.tir.Evaluate(_unit_sync(0b11))),
        ]
    )
    stmt = _with_decl_buffers(body, [src_buf, dst_buf])

    _, src = _build_sunmmio_source_from_stmt(
        stmt,
        params=[src_data, dst_data, cond],
    )
    lines = src.splitlines()
    sync_indices = [i for i, line in enumerate(lines) if "suvm.sync" in line]
    return_index = next(i for i, line in enumerate(lines) if line.strip() == "return")
    assert "scf.while" in src
    assert len(sync_indices) == 2
    assert sync_indices[0] < sync_indices[1] < return_index


def test_static_barrier_reuses_single_init(tmp_path):
    mask = tvm.tir.IntImm("int64", 15)
    barrier_init = tvm.tir.Call("handle", tvm.ir.Op.get("tl.barrier_init"), [mask])
    barrier_wait = tvm.tir.Call("handle", tvm.ir.Op.get("tl.barrier_arrive_and_wait"), [mask])
    stmt = tvm.tir.SeqStmt([tvm.tir.Evaluate(barrier_init), tvm.tir.Evaluate(barrier_wait), tvm.tir.Evaluate(barrier_wait)])
    src = _validate_stmt_codegen(
        stmt,
        tmp_path,
        mlir_filename="static_barrier_reuse_suvm.mlir",
        expected_fragments=("suvm.barrier.init", "suvm.barrier.arrive_and_wait"),
    )
    assert src.count("suvm.barrier.init") == 1
    assert src.count("suvm.barrier.arrive_and_wait") == 2


def test_barrier_state_does_not_leak_between_functions():
    mask = tvm.tir.IntImm("int64", 15)
    initializer = _primfunc_from_stmt(
        tvm.tir.Evaluate(tvm.tir.Call("handle", tvm.ir.Op.get("tl.barrier_init"), [mask])),
        name="a_initializer",
    )
    waiter = _primfunc_from_stmt(
        tvm.tir.Evaluate(tvm.tir.Call("handle", tvm.ir.Op.get("tl.barrier_arrive_and_wait"), [mask])),
        name="z_waiter",
    )
    with pytest.raises(Exception, match="has no corresponding tl.barrier_init"):
        _build_sunmmio_source_from_module(tvm.IRModule({"a_initializer": initializer, "z_waiter": waiter}))


def test_dynamic_barrier_candidates(tmp_path):
    bx = tvm.tir.Var("bx", "int32")
    bx_i64 = tvm.tir.Cast("int64", bx)
    mask = tvm.tir.shift_left(tvm.tir.IntImm("int64", 15), bx_i64 * tvm.tir.IntImm("int64", 4))
    candidates = [15, 240, 3840, 61440]
    barrier_init = tvm.tir.Call(
        "handle",
        tvm.ir.Op.get("tl.barrier_init"),
        [tvm.tir.IntImm("int64", -1)] + [tvm.tir.IntImm("int64", value) for value in candidates],
    )
    barrier_wait = tvm.tir.Call(
        "handle",
        tvm.ir.Op.get("tl.barrier_arrive_and_wait"),
        [mask] + [tvm.tir.IntImm("int64", value) for value in candidates],
    )
    stmt = tvm.tir.SeqStmt(
        [
            tvm.tir.Evaluate(barrier_init),
            tvm.tir.For(bx, 0, 4, tvm.tir.ForKind.SERIAL, tvm.tir.Evaluate(barrier_wait)),
        ]
    )
    src = _validate_stmt_codegen(
        stmt,
        tmp_path,
        mlir_filename="dynamic_barrier_candidates_suvm.mlir",
        expected_fragments=("scf.for", "scf.if", "arith.shli", "arith.cmpi eq"),
    )
    assert src.count("suvm.barrier.init") == len(candidates)
    assert src.count("suvm.barrier.arrive_and_wait") == len(candidates)
    assert "llvm.intr.trap" in src


def test_nested_for_if_while_barrier_is_tokenless(tmp_path):
    i = tvm.tir.Var("i", "int32")
    cond = tvm.tir.LT(i, tvm.tir.IntImm("int32", 1))
    while_cond = tvm.tir.LT(tvm.tir.IntImm("int32", 0), tvm.tir.IntImm("int32", 1))
    mask = tvm.tir.IntImm("int64", 15)
    barrier_init = tvm.tir.Evaluate(tvm.tir.Call("handle", tvm.ir.Op.get("tl.barrier_init"), [mask]))
    barrier_wait = tvm.tir.Evaluate(tvm.tir.Call("handle", tvm.ir.Op.get("tl.barrier_arrive_and_wait"), [mask]))
    loop_body = tvm.tir.IfThenElse(
        cond,
        tvm.tir.While(while_cond, barrier_wait),
        tvm.tir.Evaluate(tvm.tir.IntImm("int32", 0)),
    )
    stmt = tvm.tir.SeqStmt([barrier_init, tvm.tir.For(i, 0, 1, tvm.tir.ForKind.SERIAL, loop_body)])
    _validate_stmt_codegen(
        stmt,
        tmp_path,
        mlir_filename="nested_for_if_while_barrier_suvm.mlir",
        expected_fragments=("scf.for", "scf.if", "scf.while", "suvm.barrier.arrive_and_wait"),
    )


if __name__ == "__main__":
    tilelang.testing.main()
