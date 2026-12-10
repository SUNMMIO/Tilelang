import tilelang
import tilelang.language as T
import tilelang.transform as tl_transform
import tvm_ffi
import pytest

from tilelang import tvm as tvm
from tilelang.engine.phase import LowerAndLegalize, OptimizeForSunmmio, PreLowerSemanticCheck
from tilelang.language.eager.builder import Builder
from tilelang.language.mesh_symbols import _MESH_NCOLS_ATTR, _MESH_NROWS_ATTR
from tilelang.layout import make_zz_layout
from tilelang.utils.language import prim_expr_contains_mesh_symbol
from tilelang.utils.target import determine_target, target_is_sunmmio
from tvm import tir
from tvm.tir.stmt_functor import post_order_visit

tilelang.env.disable_cache()

_MESH_VAR_NAMES = ("mesh_nrows", "mesh_ncols")
_layout_logical_shape = tvm_ffi.get_global_func("tl.CuteLayout_logical_shape")


def _sunmmio_target(nrows=4, ncols=4):
    return determine_target(f"llvm -mcpu=sunmmio-a4e -mattr=device_mesh_nrow_{nrows},device_mesh_ncol_{ncols}", return_object=True)


def _sunmmio_target_with_host(nrows=4, ncols=4):
    return tvm.target.Target(_sunmmio_target(nrows, ncols), tvm.target.Target.canon_target("llvm"))


def _mesh_vars(func):
    assert func.attrs is not None
    assert _MESH_NROWS_ATTR in func.attrs
    assert _MESH_NCOLS_ATTR in func.attrs
    return {
        "mesh_nrows": func.attrs[_MESH_NROWS_ATTR],
        "mesh_ncols": func.attrs[_MESH_NCOLS_ATTR],
    }


def _mesh_var_hits_in_stmt(func, mesh_vars):
    hits = []

    def visit(node):
        if isinstance(node, tir.Var):
            for name, var in mesh_vars.items():
                if node.same_as(var):
                    hits.append(name)

    post_order_visit(func.body, visit)
    return hits


def _mesh_var_hits_in_mod(mod, mesh_vars):
    hits = []
    for func in mod.functions.values():
        if isinstance(func, tir.PrimFunc):
            hits.extend(_mesh_var_hits_in_stmt(func, mesh_vars))
            hits.extend(_mesh_var_hits_in_exprs(_exprs_in_buffer_metadata(func), mesh_vars))
    return hits


def _mesh_var_hits_in_exprs(exprs, mesh_vars):
    hits = []

    def visit(node):
        if isinstance(node, tir.Var):
            for name, var in mesh_vars.items():
                if node.same_as(var):
                    hits.append(name)

    for expr in exprs:
        if isinstance(expr, tir.PrimExpr):
            tir.stmt_functor.post_order_visit(expr, visit)
    return hits


def _exprs_in_buffer_metadata(func):
    exprs = []
    for _, buffer in func.buffer_map.items():
        exprs.extend(buffer.shape)
        exprs.extend(buffer.strides)
        exprs.append(buffer.elem_offset)

    def visit(node):
        if isinstance(node, tir.Block):
            for buffer in node.alloc_buffers:
                exprs.extend(buffer.shape)
                exprs.extend(buffer.strides)
                exprs.append(buffer.elem_offset)
            for region in list(node.reads) + list(node.writes):
                for rng in region.region:
                    exprs.append(rng.min)
                    exprs.append(rng.extent)

    post_order_visit(func.body, visit)
    return exprs


def _thread_extents(func):
    extents = {}

    def visit(node):
        if isinstance(node, tir.AttrStmt) and node.attr_key == "thread_extent":
            extents[node.node.thread_tag] = int(node.value)

    post_order_visit(func.body, visit)
    return extents


def _alloc_shapes(func):
    shapes = []

    def visit(node):
        if isinstance(node, tir.Block):
            for buffer in node.alloc_buffers:
                shapes.append(tuple(int(extent) for extent in buffer.shape))

    post_order_visit(func.body, visit)
    return shapes


def _sunmmio_device_func(mod):
    funcs = [
        func
        for func in mod.functions.values()
        if isinstance(func, tir.PrimFunc)
        and func.attrs is not None
        and func.attrs.get("tir.is_global_func", False)
        and "target" in func.attrs
        and target_is_sunmmio(func.attrs["target"])
    ]
    assert len(funcs) == 1, f"Expected one Sunmmio device function, got {len(funcs)}.\n{mod.script()}"
    return funcs[0]


def _bind_and_resolve(mod, target):
    mod = tvm.tir.transform.BindTarget(target)(mod)
    return tl_transform.ResolveSunmmioMeshSymbols()(mod)


def _lower_and_optimize(mod, target):
    mesh_vars = _mesh_vars(mod["main"])

    with tvm.transform.PassContext(opt_level=3), tvm.target.Target(target):
        PreLowerSemanticCheck(mod)
        lowered = LowerAndLegalize(mod, target)

    assert _mesh_var_hits_in_mod(lowered, mesh_vars) == []
    assert _thread_extents(lowered["main"])["blockIdx.x"] == 16

    with tvm.transform.PassContext(opt_level=3), tvm.target.Target(target):
        optimized = OptimizeForSunmmio(lowered, target)

    device_func = _sunmmio_device_func(optimized)
    assert _mesh_var_hits_in_mod(optimized, mesh_vars) == []
    assert _thread_extents(device_func)["blockIdx.x"] == 16
    return optimized


def _assert_frontend_uses_symbolic_mesh(func):
    mesh_vars = _mesh_vars(func)
    body_hits = _mesh_var_hits_in_stmt(func, mesh_vars)
    assert "mesh_nrows" in body_hits
    assert "mesh_ncols" in body_hits
    metadata_hits = _mesh_var_hits_in_exprs(_exprs_in_buffer_metadata(func), mesh_vars)
    assert "mesh_nrows" in metadata_hits
    assert "mesh_ncols" in metadata_hits


def _symbolic_mesh_gemm_mod():
    M, N, K = 128, 128, 128
    block_M, block_N, block_K = 32, 32, 32
    dtype = "bfloat16"
    accum_dtype = "float32"
    policy = T.placement.full_shard(0, 1)
    a_layout = make_zz_layout((M, K), [0, 1], (32, 32))
    b_layout = make_zz_layout((K, N), [0, 1], (32, 32))
    c_layout = make_zz_layout((M, N), [0, 1], (32, 32))

    with tvm.target.Target(_sunmmio_target_with_host()):

        @T.prim_func
        def main(
            A: T.MeshTensor((M, K), policy, dtype, layout=a_layout),
            B: T.MeshTensor((K, N), policy, dtype, layout=b_layout),
            C: T.MeshTensor((M, N), policy, accum_dtype, layout=c_layout),
        ):
            with T.Kernel() as _cid:
                sharded_M, sharded_K = A.local_shape
                _, sharded_N = B.local_shape

                A_shared = T.alloc_shared((block_M, block_K), dtype)
                A_shared_dist = T.alloc_shared((block_M, block_K * T.ncols()), dtype)
                B_shared = T.alloc_shared((block_K, block_N), dtype)
                B_shared_dist = T.alloc_shared((block_K * T.nrows(), block_N), dtype)
                C_shared = T.alloc_shared((block_M, block_N), accum_dtype)

                for bx in T.serial(T.ceildiv(sharded_M, block_M)):
                    for by in T.serial(T.ceildiv(sharded_N, block_N)):
                        T.clear(C_shared)
                        for k in T.Pipelined(T.ceildiv(sharded_K, block_K), num_stages=1):
                            T.copy(A[bx * block_M, k * block_K], A_shared)
                            T.comm.all_gather(A_shared, A_shared_dist, direction="horizontal", axis=-1)
                            T.copy(B[k * block_K, by * block_N], B_shared)
                            T.comm.all_gather(B_shared, B_shared_dist, direction="vertical", axis=0)
                            T.gemm(A_shared_dist, B_shared_dist, C_shared)
                        T.copy(C_shared, C[bx * block_M, by * block_N])

    return tvm.IRModule({"main": main})


def _symbolic_mesh_all_gather_mod():
    block_M, block_N = 32, 32
    dtype = "bfloat16"

    with tvm.target.Target(_sunmmio_target_with_host()):

        @T.prim_func
        def main(A: T.Tensor((block_M, block_N), dtype)):
            with T.Kernel() as _cid:
                A_shared = T.alloc_shared((block_M, block_N), dtype)
                A_shared_dist = T.alloc_shared((block_M, block_N * T.ncols()), dtype)

                T.copy(A, A_shared)
                T.comm.all_gather(A_shared, A_shared_dist, direction="horizontal", axis=-1)

    return tvm.IRModule({"main": main})


def _symbolic_mesh_gqa_mod():
    batch, heads, seq_len, dim, groups = 2, 4, 32, 32, 2
    block_M, block_N = 32, 32
    head_kv = heads // groups
    dtype = "bfloat16"
    accum_dtype = "bfloat16"
    q_shape = [batch, seq_len, heads, dim]
    kv_shape = [batch, seq_len, head_kv, dim]
    policy = T.placement.full_shard(0, 2)
    q_layout = make_zz_layout(q_shape, [1, 3], (32, 32))
    kv_layout = make_zz_layout(kv_shape, [1, 3], (32, 32))

    with tvm.target.Target(_sunmmio_target_with_host()):

        @T.prim_func
        def main(
            Q: T.MeshTensor(q_shape, policy, dtype, layout=q_layout),
            K: T.MeshTensor(kv_shape, policy, dtype, layout=kv_layout),
            V: T.MeshTensor(kv_shape, policy, dtype, layout=kv_layout),
            Output: T.MeshTensor(q_shape, policy, dtype, layout=q_layout),
        ):
            with T.Kernel() as _cid:
                sharded_batch = Q.local_shape[0]
                sharded_heads = Q.local_shape[2]

                Q_shared = T.alloc_shared((block_M, dim), dtype)
                K_shared = T.alloc_shared((block_N, dim), dtype)
                V_shared = T.alloc_shared((block_N, dim), dtype)
                O_shared = T.alloc_shared((block_M, dim), dtype)
                acc_s = T.alloc_shared((block_M, block_N), accum_dtype)
                acc_s_cast = T.alloc_shared((block_M, block_N), dtype)
                acc_o = T.alloc_shared((block_M, dim), accum_dtype)

                for bz in T.serial(sharded_batch):
                    for by in T.serial(sharded_heads):
                        for bx in T.serial(T.ceildiv(seq_len, block_M)):
                            T.copy(Q[bz, bx * block_M : (bx + 1) * block_M, by, :], Q_shared)
                            T.clear(acc_s)
                            T.clear(acc_o)
                            for k in T.Pipelined(T.ceildiv(seq_len, block_N), num_stages=1):
                                T.copy(K[bz, k * block_N : (k + 1) * block_N, by // groups, :], K_shared)
                                T.gemm(Q_shared, K_shared, acc_s, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)
                                T.copy(acc_s, acc_s_cast)
                                T.copy(V[bz, k * block_N : (k + 1) * block_N, by // groups, :], V_shared)
                                T.gemm(acc_s_cast, V_shared, acc_o, policy=T.GemmWarpPolicy.FullRow)
                            T.copy(acc_o, O_shared)
                            T.copy(O_shared, Output[bz, bx * block_M : (bx + 1) * block_M, by, :])

    return tvm.IRModule({"main": main})


def test_resolve_replaces_mesh_intrinsics_in_body_and_kernel_extent():
    target = _sunmmio_target()

    with tvm.target.Target(target):

        @T.prim_func
        def main():
            with T.Kernel() as cid:
                scratch = T.alloc_shared((T.nrows(), T.ncols(), T.mesh_ncores()), "float32")
                scratch[0, 0, 0] = T.if_then_else(
                    cid < T.mesh_ncores(),
                    T.Cast("float32", T.nrows() + T.ncols() + T.mesh_ncores()),
                    T.float32(0),
                )

        mod = tvm.IRModule({"main": main})

    mesh_vars = _mesh_vars(mod["main"])
    assert set(_mesh_var_hits_in_stmt(mod["main"], mesh_vars)) == set(_MESH_VAR_NAMES)

    mod = _bind_and_resolve(mod, target)
    func = mod["main"]

    assert _mesh_var_hits_in_stmt(func, mesh_vars) == []
    assert _mesh_var_hits_in_exprs(_exprs_in_buffer_metadata(func), mesh_vars) == []
    assert _thread_extents(func)["blockIdx.x"] == 16
    assert (4, 4, 16) in _alloc_shapes(func)
    # The frontend T.Kernel domain must agree with its specialized attribute
    # value; checking AttrStmt.value alone missed the real FFN regression.
    domains = []

    def visit_domain(node):
        if isinstance(node, tir.AttrStmt) and node.attr_key == "thread_extent":
            domains.append(node.node.dom)

    post_order_visit(func.body, visit_domain)
    assert len(domains) == 1
    assert int(domains[0].min) == 0 and int(domains[0].extent) == 16


def test_resolve_updates_default_mesh_tensor_buffer_map_and_layout_metadata():
    target = _sunmmio_target()
    policy = T.placement.full_shard(0, 1)
    layout = make_zz_layout((128, 96), [0, 1], (32, 32))

    with tvm.target.Target(target):

        @T.prim_func
        def main(A: T.MeshTensor((128, 96), policy, "float16", layout=layout)):
            with T.Kernel() as _cid:
                valid_M, valid_N = A.get_local_extent()
                for i in T.serial(valid_M):
                    for j in T.serial(valid_N):
                        A[i, j] = A[i, j]

    mod = tvm.IRModule({"main": main})

    unresolved_buffer = mod["main"].buffer_map[mod["main"].params[0]]
    mesh_vars = _mesh_vars(mod["main"])
    assert _mesh_var_hits_in_exprs(unresolved_buffer.shape, mesh_vars) == ["mesh_nrows", "mesh_ncols"]

    mod = _bind_and_resolve(mod, target)
    func = mod["main"]
    buffer = func.buffer_map[func.params[0]]
    tensor_meta = func.attrs["tensor_meta"]["A"]

    assert _mesh_var_hits_in_exprs(_exprs_in_buffer_metadata(func), mesh_vars) == []
    assert tuple(int(extent) for extent in buffer.shape) == (32, 24)
    assert tuple(int(extent) for extent in _layout_logical_shape(tensor_meta["sharded_layout"])) == (32, 24)


def test_resolve_reports_mesh_vars_without_attrs():
    target = _sunmmio_target()
    mesh_nrows = tir.SizeVar("mesh_nrows", "int32")

    func = tir.PrimFunc([], tir.Evaluate(mesh_nrows)).with_attr("target", target)
    mod = tvm.IRModule({"main": func})

    with pytest.raises(tvm.TVMError, match="missing PrimFunc attributes"):
        tl_transform.ResolveSunmmioMeshSymbols()(mod)


def test_resolve_reports_decl_buffer_mesh_vars_without_attrs():
    target = _sunmmio_target()
    mesh_nrows = tir.SizeVar("mesh_nrows", "int32")
    buffer = tir.decl_buffer((mesh_nrows,), "float32")
    body = tir.DeclBuffer(buffer, tir.Evaluate(0))
    func = tir.PrimFunc([], body).with_attr("target", target)
    mod = tvm.IRModule({"main": func})

    with pytest.raises(tvm.TVMError, match="missing PrimFunc attributes"):
        tl_transform.ResolveSunmmioMeshSymbols()(mod)


def test_mesh_symbol_query_has_no_builder_side_effect():
    builder = Builder()

    with builder.current_context():
        builder._sunmmio_mesh_symbols_used = False
        expr = T.nrows() + 1
        assert builder._sunmmio_mesh_symbols_used

        builder._sunmmio_mesh_symbols_used = False
        assert prim_expr_contains_mesh_symbol(expr)
        assert not builder._sunmmio_mesh_symbols_used


def test_lower_and_optimize_resolve_kernel_default_mesh_ncores():
    target = _sunmmio_target_with_host()

    with tvm.target.Target(target):

        @T.prim_func
        def main():
            with T.Kernel() as cid:
                scratch = T.alloc_shared((1,), "float32")
                scratch[0] = T.if_then_else(
                    cid < T.mesh_ncores(),
                    T.Cast("float32", T.nrows() + T.ncols() + T.mesh_ncores()),
                    T.float32(0),
                )

        mod = tvm.IRModule({"main": main})

    mesh_vars = _mesh_vars(mod["main"])
    assert set(_mesh_var_hits_in_stmt(mod["main"], mesh_vars)) == set(_MESH_VAR_NAMES)

    with tvm.transform.PassContext(opt_level=3), tvm.target.Target(target):
        PreLowerSemanticCheck(mod)
        lowered = LowerAndLegalize(mod, target)

    assert _mesh_var_hits_in_mod(lowered, mesh_vars) == []
    assert _thread_extents(lowered["main"])["blockIdx.x"] == 16

    with tvm.transform.PassContext(opt_level=3), tvm.target.Target(target):
        optimized = OptimizeForSunmmio(lowered, target)

    device_func = _sunmmio_device_func(optimized)
    assert _mesh_var_hits_in_mod(optimized, mesh_vars) == []
    assert _thread_extents(device_func)["blockIdx.x"] == 16


def test_lower_and_optimize_symbolic_mesh_gemm_kernel():
    target = _sunmmio_target_with_host()
    mod = _symbolic_mesh_gemm_mod()

    _assert_frontend_uses_symbolic_mesh(mod["main"])
    optimized = _lower_and_optimize(mod, target)

    device_func = _sunmmio_device_func(optimized)
    script = device_func.script()
    assert "A_shared" in script
    assert "A_shared_dist" in script
    assert "B_shared" in script
    assert "B_shared_dist" in script
    assert "T.broadcast_" in script
    assert "T.mma_sunmmio" in script
    assert "tl.mesh_" not in script
    assert "mesh_nrows" not in script
    assert "mesh_ncols" not in script


def test_lower_and_optimize_symbolic_mesh_all_gather_shape_kernel():
    target = _sunmmio_target_with_host()
    mod = _symbolic_mesh_all_gather_mod()

    mesh_vars = _mesh_vars(mod["main"])
    body_hits = _mesh_var_hits_in_stmt(mod["main"], mesh_vars)
    metadata_hits = _mesh_var_hits_in_exprs(_exprs_in_buffer_metadata(mod["main"]), mesh_vars)
    assert "mesh_nrows" in body_hits
    assert "mesh_ncols" in body_hits
    assert "mesh_ncols" in metadata_hits
    optimized = _lower_and_optimize(mod, target)

    device_func = _sunmmio_device_func(optimized)
    script = device_func.script()
    assert "T.broadcast_" in script
    assert "tl.mesh_" not in script
    assert "mesh_nrows" not in script
    assert "mesh_ncols" not in script


def test_lower_and_optimize_symbolic_mesh_gqa_kernel():
    target = _sunmmio_target_with_host()
    mod = _symbolic_mesh_gqa_mod()

    _assert_frontend_uses_symbolic_mesh(mod["main"])
    optimized = _lower_and_optimize(mod, target)

    device_func = _sunmmio_device_func(optimized)
    script = device_func.script()
    assert "Q_shared" in script
    assert "K_shared" in script
    assert "V_shared" in script
    assert "T.mma_sunmmio" in script
    assert "tl.mesh_" not in script
    assert "mesh_nrows" not in script
    assert "mesh_ncols" not in script


def _iter_domain_func(body, rows, cols, params=()):
    return tir.PrimFunc(list(params), body).with_attr(_MESH_NROWS_ATTR, rows).with_attr(_MESH_NCOLS_ATTR, cols)


@pytest.mark.parametrize("mesh", [(4, 4), (2, 8)])
@pytest.mark.parametrize("names", [("mesh_nrows", "mesh_ncols"), ("rows_binding", "cols_binding")])
def test_resolve_iter_attr_domain_min_extent_by_attribute_identity(mesh, names):
    rows, cols = [tir.SizeVar(name, "int32") for name in names]
    axis = tir.Var("blockIdx.x", "int32")
    span = tvm.ir.Span(tvm.ir.SourceName("iter_domain_fixture"), 1, 1, 1, 8)
    dom = tvm.ir.Range.from_min_extent(rows + 1, rows * cols + 2, span)
    iterator = tir.IterVar(dom, axis, tir.IterVar.ThreadIndex, "blockIdx.x", span)
    body = tir.AttrStmt(iterator, "thread_extent", rows * cols, tir.Evaluate(axis), span)
    original = _iter_domain_func(body, rows, cols)
    result = _bind_and_resolve(tvm.IRModule({"main": original}), _sunmmio_target(*mesh))["main"]
    rewritten = result.body.node

    assert int(rewritten.dom.min) == mesh[0] + 1
    assert int(rewritten.dom.extent) == mesh[0] * mesh[1] + 2
    assert int(result.body.value) == mesh[0] * mesh[1]
    assert rewritten.var.same_as(axis)
    assert result.body.body.value.same_as(axis)
    assert rewritten.iter_type == iterator.iter_type
    assert rewritten.thread_tag == iterator.thread_tag
    assert rewritten.dom.span.same_as(span)
    # AttrStmt's Python wrapper does not expose its inherited Stmt.span, but
    # the native parent-type reflection provides the actual field getter.
    info = tvm_ffi.core._type_cls_to_type_info(type(result.body))
    span_fields = []
    while info is not None:
        span_fields.extend(field for field in info.fields if field.name == "span")
        info = info.parent_type_info
    assert len(span_fields) == 1
    assert span_fields[0].getter(result.body).same_as(span)
    assert _MESH_NROWS_ATTR not in result.attrs and _MESH_NCOLS_ATTR not in result.attrs
    assert len(result.params) == 0
    assert _mesh_var_hits_in_exprs([rewritten.dom.min, rewritten.dom.extent], {"rows": rows, "cols": cols}) == []
    again = tl_transform.ResolveSunmmioMeshSymbols()(tvm.IRModule({"main": result}))["main"]
    assert again.body.same_as(result.body)
    # No in-place mutation of the input IterVar/domain through shared objects.
    assert original.body.node.same_as(iterator)
    assert iterator.dom.same_as(dom)
    assert _mesh_var_hits_in_exprs([dom.min, dom.extent], {"rows": rows, "cols": cols})
    # IterVar.span is not exposed by this vendored Python reflection. Native
    # COW copies it; Range and AttrStmt spans above are separately observable.


def test_resolve_nested_iter_attr_domains_and_non_thread_attribute():
    rows, cols = tir.SizeVar("mesh_nrows", "int32"), tir.SizeVar("mesh_ncols", "int32")
    outer_var, inner_var = tir.Var("outer", "int32"), tir.Var("inner", "int32")
    outer = tir.IterVar(tvm.ir.Range.from_min_extent(rows, cols), outer_var, tir.IterVar.ThreadIndex, "blockIdx.x")
    inner = tir.IterVar(tvm.ir.Range.from_min_extent(cols, rows * cols), inner_var, tir.IterVar.DataPar, "")
    body = tir.AttrStmt(
        outer, "thread_extent", rows * cols, tir.AttrStmt(inner, "test.iter_domain", cols, tir.Evaluate(outer_var + inner_var))
    )
    result = _bind_and_resolve(tvm.IRModule({"main": _iter_domain_func(body, rows, cols)}), _sunmmio_target(2, 8))["main"].body
    assert (int(result.node.dom.min), int(result.node.dom.extent)) == (2, 8)
    assert (int(result.body.node.dom.min), int(result.body.node.dom.extent)) == (8, 16)
    assert result.node.var.same_as(outer_var)
    assert result.body.node.var.same_as(inner_var)
    assert result.body.node.iter_type == tir.IterVar.DataPar
    assert result.body.node.thread_tag == ""
    assert result.body.attr_key == "test.iter_domain"


def test_resolve_iter_domain_does_not_replace_same_name_foreign_vars():
    rows, cols = tir.SizeVar("mesh_nrows", "int32"), tir.SizeVar("mesh_ncols", "int32")
    foreign_rows, foreign_cols = tir.Var("mesh_nrows", "int32"), tir.Var("mesh_ncols", "int32")
    axis = tir.Var("blockIdx.x", "int32")
    iterator = tir.IterVar(
        tvm.ir.Range.from_min_extent(rows + foreign_rows, cols + foreign_cols), axis, tir.IterVar.ThreadIndex, "blockIdx.x"
    )
    body = tir.AttrStmt(iterator, "thread_extent", rows * cols, tir.Evaluate(axis))
    func = _iter_domain_func(body, rows, cols, [foreign_rows, foreign_cols])
    result = _bind_and_resolve(tvm.IRModule({"main": func}), _sunmmio_target(2, 8))["main"]
    assert result.params[0].same_as(foreign_rows) and result.params[1].same_as(foreign_cols)
    assert tvm.ir.structural_equal(result.body.node.dom.min, foreign_rows + 2, map_free_vars=False)
    assert tvm.ir.structural_equal(result.body.node.dom.extent, foreign_cols + 8, map_free_vars=False)
    assert _mesh_var_hits_in_exprs([result.body.node.dom.min, result.body.node.dom.extent], {"rows": rows, "cols": cols}) == []


@pytest.mark.parametrize("defined", [False, True])
def test_resolve_static_or_absent_iter_domain_preserves_iterator_identity(defined):
    rows, cols = tir.SizeVar("mesh_nrows", "int32"), tir.SizeVar("mesh_ncols", "int32")
    axis = tir.Var("blockIdx.x", "int32")
    dom = tvm.ir.Range.from_min_extent(3, 7) if defined else None
    iterator = tir.IterVar(dom, axis, tir.IterVar.ThreadIndex, "blockIdx.x")
    body = tir.AttrStmt(iterator, "thread_extent", rows * cols, tir.Evaluate(axis))
    result = _bind_and_resolve(tvm.IRModule({"main": _iter_domain_func(body, rows, cols)}), _sunmmio_target())["main"].body
    assert result.node.same_as(iterator)
    assert int(result.value) == 16
    assert result.node.var.same_as(axis)
    if defined:
        assert result.node.dom.same_as(dom)
    else:
        assert result.node.dom is None


def test_resolve_unknown_attr_node_is_not_recursively_rewritten():
    rows, cols = tir.SizeVar("mesh_nrows", "int32"), tir.SizeVar("mesh_ncols", "int32")
    opaque_param = tir.Var("opaque", "int32")
    opaque = tvm.ir.make_node("ir.DictAttrs", value=opaque_param, static_extent=7)
    body = tir.AttrStmt(opaque, "test.opaque_metadata", rows * cols, tir.Evaluate(opaque_param))
    func = _iter_domain_func(body, rows, cols, [opaque_param])
    result = _bind_and_resolve(tvm.IRModule({"main": func}), _sunmmio_target())["main"]
    assert result.body.node.same_as(opaque)
    assert result.body.node["value"].same_as(opaque_param)
    assert result.body.attr_key == body.attr_key
    assert int(result.body.value) == 16


@pytest.mark.parametrize("field", ["min", "extent"])
def test_resolve_reports_iter_domain_mesh_symbol_without_attributes(field):
    rows = tir.SizeVar("mesh_nrows", "int32")
    dom = tvm.ir.Range.from_min_extent(rows if field == "min" else 0, rows if field == "extent" else 16)
    iterator = tir.IterVar(dom, tir.Var("blockIdx.x", "int32"), tir.IterVar.ThreadIndex, "blockIdx.x")
    body = tir.AttrStmt(iterator, "thread_extent", 16, tir.Evaluate(0))
    func = tir.PrimFunc([], body).with_attr("target", _sunmmio_target())
    with pytest.raises(tvm.TVMError, match="missing PrimFunc attributes"):
        tl_transform.ResolveSunmmioMeshSymbols()(tvm.IRModule({"main": func}))


@pytest.mark.parametrize("mesh", [(4, 4), (2, 2), (2, 4)])
def test_thread_domain_metadata_resolves_mesh_symbols(mesh):
    nrows = tir.SizeVar("mesh_nrows", "int32")
    ncols = tir.SizeVar("mesh_ncols", "int32")
    axis = tir.IterVar(tvm.ir.Range(0, nrows * ncols), tir.Var("cid", "int32"), tir.IterVar.ThreadIndex, "blockIdx.x")
    body = tir.AttrStmt(axis, "thread_extent", nrows * ncols, tir.Evaluate(axis.var))
    func = tir.PrimFunc([], body).with_attr(_MESH_NROWS_ATTR, nrows).with_attr(_MESH_NCOLS_ATTR, ncols)
    result = _bind_and_resolve(tvm.IRModule({"main": func}), _sunmmio_target(*mesh))["main"]
    assert int(result.body.value) == mesh[0] * mesh[1]
    assert int(result.body.node.dom.extent) == mesh[0] * mesh[1]
    assert tir.analysis.verify_well_formed(result)


def test_mesh_symbols_only_in_thread_metadata_require_binding():
    nrows = tir.SizeVar("mesh_nrows", "int32")
    axis = tir.IterVar(tvm.ir.Range(0, nrows), tir.Var("cid", "int32"), tir.IterVar.ThreadIndex, "blockIdx.x")
    func = tir.PrimFunc([], tir.AttrStmt(axis, "thread_extent", 4, tir.Evaluate(axis.var)))
    with pytest.raises(tvm.error.InternalError, match="missing PrimFunc attributes"):
        _bind_and_resolve(tvm.IRModule({"main": func}), _sunmmio_target())
