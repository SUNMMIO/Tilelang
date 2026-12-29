/*!
 * \file resolve_sunmmio_mesh_symbols.cc
 * \brief Resolve symbolic Sunmmio mesh dimensions from the bound target.
 */

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/ir/transform.h>
#include <tvm/tir/function.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>

#include "../layout/cute_layout.h"
#include "../layout/layout.h"
#include "../op/builtin.h"
#include "../target/sunmmio_utils.h"
#include "../target/utils.h"

namespace tvm {
namespace tl {

using namespace tir;

namespace {

constexpr const char *kMeshNRowsAttr = "tl.sunmmio.mesh_nrows_var";
constexpr const char *kMeshNColsAttr = "tl.sunmmio.mesh_ncols_var";

PrimExpr I32Imm(int64_t value) { return IntImm(DataType::Int(32), value); }

bool IsMeshSymbolVar(const VarNode *op) {
  return op->dtype == DataType::Int(32) &&
         (op->name_hint == "mesh_nrows" || op->name_hint == "mesh_ncols");
}

bool ExprContainsMeshSymbol(const PrimExpr &expr) {
  bool found = false;
  PostOrderVisit(expr, [&found](const ObjectRef &node) {
    if (found) {
      return;
    }
    if (const auto *var = node.as<VarNode>()) {
      found = IsMeshSymbolVar(var);
    }
  });
  return found;
}

bool LayoutContainsMeshSymbol(const Layout &layout) {
  if (auto *cute = layout.as<CuteLayoutNode>()) {
    for (const auto &extent : cute->GetLogicalShape()) {
      if (ExprContainsMeshSymbol(extent)) {
        return true;
      }
    }
    for (const auto &extent : cute->GetModeShape()) {
      if (ExprContainsMeshSymbol(extent)) {
        return true;
      }
    }
    for (const auto &stride : cute->GetModeStride()) {
      if (ExprContainsMeshSymbol(stride)) {
        return true;
      }
    }
  }
  return false;
}

bool ObjectContainsMeshSymbol(const ObjectRef &obj) {
  if (auto iv = obj.as<IterVar>(); iv && iv.value()->dom.defined()) {
    return ExprContainsMeshSymbol(iv.value()->dom->min) ||
           ExprContainsMeshSymbol(iv.value()->dom->extent);
  }
  if (auto expr = obj.as<PrimExpr>()) {
    return ExprContainsMeshSymbol(expr.value());
  }
  if (auto layout = obj.as<Layout>()) {
    return LayoutContainsMeshSymbol(layout.value());
  }
  if (auto arr = obj.as<Array<ObjectRef>>()) {
    for (const auto &item : arr.value()) {
      if (ObjectContainsMeshSymbol(item)) {
        return true;
      }
    }
    return false;
  }
  if (auto map = obj.as<Map<String, ObjectRef>>()) {
    for (const auto &[_, value] : map.value()) {
      if (ObjectContainsMeshSymbol(value)) {
        return true;
      }
    }
  }
  return false;
}

bool AnnotationValueContainsMeshSymbol(const ffi::Any &value) {
  if (auto arr = value.try_cast<Array<PrimExpr>>()) {
    for (const auto &elem : arr.value()) {
      if (ExprContainsMeshSymbol(elem)) {
        return true;
      }
    }
    return false;
  }
  if (auto expr = value.as<PrimExpr>()) {
    return ExprContainsMeshSymbol(expr.value());
  }
  if (auto obj = value.as<ObjectRef>()) {
    return ObjectContainsMeshSymbol(obj.value());
  }
  return false;
}

bool AnnotationsContainMeshSymbol(const Map<String, ffi::Any> &annotations) {
  for (const auto &[_, value] : annotations) {
    if (AnnotationValueContainsMeshSymbol(value)) {
      return true;
    }
  }
  return false;
}

class MeshSymbolDetector : public StmtExprVisitor {
public:
  bool Contains(const Stmt &stmt) {
    VisitStmt(stmt);
    return found_;
  }

  void VisitExpr_(const VarNode *op) final {
    found_ = found_ || IsMeshSymbolVar(op);
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    if (auto node = op->node.as<ObjectRef>())
      found_ = found_ || ObjectContainsMeshSymbol(node.value());
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode *op) final {
    StmtVisitor::VisitStmt_(op);
    found_ = found_ || AnnotationsContainMeshSymbol(op->annotations);
  }

  void VisitStmt_(const DeclBufferNode *op) final {
    StmtVisitor::VisitStmt_(op);
    found_ = found_ || BufferContainsMeshSymbol(op->buffer);
  }

  void VisitStmt_(const BlockNode *op) final {
    StmtVisitor::VisitStmt_(op);
    found_ = found_ || AnnotationsContainMeshSymbol(op->annotations);

    for (const auto &buffer : op->alloc_buffers) {
      if (BufferContainsMeshSymbol(buffer)) {
        found_ = true;
        return;
      }
    }
    for (const auto &region : op->reads) {
      if (BufferRegionContainsMeshSymbol(region)) {
        found_ = true;
        return;
      }
    }
    for (const auto &region : op->writes) {
      if (BufferRegionContainsMeshSymbol(region)) {
        found_ = true;
        return;
      }
    }
    for (const auto &match_buffer : op->match_buffers) {
      if (BufferContainsMeshSymbol(match_buffer->buffer) ||
          BufferRegionContainsMeshSymbol(match_buffer->source)) {
        found_ = true;
        return;
      }
    }
  }

private:
  bool BufferContainsMeshSymbol(const Buffer &buffer) {
    for (const auto &extent : buffer->shape) {
      if (ExprContainsMeshSymbol(extent)) {
        return true;
      }
    }
    for (const auto &stride : buffer->strides) {
      if (ExprContainsMeshSymbol(stride)) {
        return true;
      }
    }
    return ExprContainsMeshSymbol(buffer->elem_offset);
  }

  bool BufferRegionContainsMeshSymbol(const BufferRegion &region) {
    if (BufferContainsMeshSymbol(region->buffer)) {
      return true;
    }
    for (const auto &range : region->region) {
      if (ExprContainsMeshSymbol(range->min) ||
          ExprContainsMeshSymbol(range->extent)) {
        return true;
      }
    }
    return false;
  }

  bool found_ = false;
};

bool PrimFuncContainsMeshSymbol(const PrimFunc &func) {
  MeshSymbolDetector detector;
  if (detector.Contains(func->body)) {
    return true;
  }
  for (const auto &[_, buffer] : func->buffer_map) {
    for (const auto &extent : buffer->shape) {
      if (ExprContainsMeshSymbol(extent)) {
        return true;
      }
    }
    for (const auto &stride : buffer->strides) {
      if (ExprContainsMeshSymbol(stride)) {
        return true;
      }
    }
    if (ExprContainsMeshSymbol(buffer->elem_offset)) {
      return true;
    }
  }
  if (auto tensor_meta = func->GetAttr<Map<String, ObjectRef>>("tensor_meta")) {
    for (const auto &[_, entry_obj] : tensor_meta.value()) {
      if (ObjectContainsMeshSymbol(entry_obj)) {
        return true;
      }
    }
  }
  return false;
}

PrimExpr SubstituteAndSimplify(const PrimExpr &expr,
                               const ffi::Map<Var, PrimExpr> &vmap,
                               arith::Analyzer *analyzer) {
  return analyzer->Simplify(tir::Substitute(expr, vmap));
}

Layout SubstituteLayout(const Layout &layout,
                        const ffi::Map<Var, PrimExpr> &vmap,
                        arith::Analyzer *analyzer) {
  if (auto *cute = layout.as<CuteLayoutNode>()) {
    Array<PrimExpr> logical_shape;
    logical_shape.reserve(cute->GetLogicalShape().size());
    for (const auto &extent : cute->GetLogicalShape()) {
      logical_shape.push_back(SubstituteAndSimplify(extent, vmap, analyzer));
    }

    Array<PrimExpr> mode_shape;
    mode_shape.reserve(cute->GetModeShape().size());
    for (const auto &extent : cute->GetModeShape()) {
      mode_shape.push_back(SubstituteAndSimplify(extent, vmap, analyzer));
    }

    Array<PrimExpr> mode_stride;
    mode_stride.reserve(cute->GetModeStride().size());
    for (const auto &stride : cute->GetModeStride()) {
      mode_stride.push_back(SubstituteAndSimplify(stride, vmap, analyzer));
    }

    return CuteLayout(logical_shape, mode_shape, mode_stride,
                      cute->GetDimLevels());
  }
  return layout;
}

ObjectRef SubstituteObject(const ObjectRef &obj,
                           const ffi::Map<Var, PrimExpr> &vmap,
                           arith::Analyzer *analyzer) {
  if (auto iv = obj.as<IterVar>(); iv && iv.value()->dom.defined()) {
    auto domain = Range::FromMinExtent(
        SubstituteAndSimplify(iv.value()->dom->min, vmap, analyzer),
        SubstituteAndSimplify(iv.value()->dom->extent, vmap, analyzer));
    return IterVar(domain, iv.value()->var, iv.value()->iter_type,
                   iv.value()->thread_tag, iv.value()->span);
  }
  if (auto expr = obj.as<PrimExpr>()) {
    return SubstituteAndSimplify(expr.value(), vmap, analyzer);
  }
  if (auto layout = obj.as<Layout>()) {
    return SubstituteLayout(layout.value(), vmap, analyzer);
  }
  if (auto arr = obj.as<Array<ObjectRef>>()) {
    Array<ObjectRef> result;
    result.reserve(arr.value().size());
    for (const auto &item : arr.value()) {
      result.push_back(SubstituteObject(item, vmap, analyzer));
    }
    return result;
  }
  if (auto map = obj.as<Map<String, ObjectRef>>()) {
    Map<String, ObjectRef> result;
    for (const auto &[key, value] : map.value()) {
      result.Set(key, SubstituteObject(value, vmap, analyzer));
    }
    return result;
  }
  return obj;
}

DictAttrs SubstituteAttrs(DictAttrs attrs, const ffi::Map<Var, PrimExpr> &vmap,
                          arith::Analyzer *analyzer) {
  DictAttrs result = attrs;

  if (auto tensor_meta = attrs.GetAttr<Map<String, ObjectRef>>("tensor_meta")) {
    Map<String, ObjectRef> new_meta;
    for (const auto &[tensor_name, entry_obj] : tensor_meta.value()) {
      new_meta.Set(tensor_name, SubstituteObject(entry_obj, vmap, analyzer));
    }
    result = WithAttr(std::move(result), ffi::String("tensor_meta"),
                      ffi::Any(new_meta));
  }

  result = WithoutAttr(std::move(result), ffi::String(kMeshNRowsAttr));
  result = WithoutAttr(std::move(result), ffi::String(kMeshNColsAttr));
  return result;
}

// Loop/block annotations (e.g. `tile.domain`) can embed mesh symbols but are
// not rewritten by PrimFunc specialization, so substitute PrimExprs inside
// annotation values separately.
ffi::Any SubstituteAnnotationValue(const ffi::Any &value,
                                   const ffi::Map<Var, PrimExpr> &vmap,
                                   arith::Analyzer *analyzer) {
  if (auto arr = value.try_cast<Array<PrimExpr>>()) {
    Array<PrimExpr> result;
    result.reserve(arr->size());
    for (const auto &elem : arr.value()) {
      result.push_back(SubstituteAndSimplify(elem, vmap, analyzer));
    }
    return ffi::Any(result);
  }

  if (auto expr = value.as<PrimExpr>()) {
    return ffi::Any(SubstituteAndSimplify(expr.value(), vmap, analyzer));
  }

  if (auto obj = value.as<ObjectRef>()) {
    return ffi::Any(SubstituteObject(obj.value(), vmap, analyzer));
  }

  return value;
}

Map<String, ffi::Any>
SubstituteAnnotations(const Map<String, ffi::Any> &annotations,
                      const ffi::Map<Var, PrimExpr> &vmap,
                      arith::Analyzer *analyzer) {
  Map<String, ffi::Any> result;
  for (const auto &[key, value] : annotations) {
    // Both maps contain buffer Vars and strings, never mesh symbols.
    if (key == tl::attr::kSunmmioAllocPingPong ||
        key == tl::attr::kSunmmioAllocReuseGroup) {
      result.Set(key, value);
    } else {
      result.Set(key, SubstituteAnnotationValue(value, vmap, analyzer));
    }
  }
  return result;
}

class MeshSymbolAnnotationSubstituter : public StmtExprMutator {
public:
  explicit MeshSymbolAnnotationSubstituter(ffi::Map<Var, PrimExpr> vmap,
                                           arith::Analyzer *analyzer)
      : vmap_(std::move(vmap)), analyzer_(analyzer) {}

  Stmt Substitute(const Stmt &stmt) { return VisitStmt(stmt); }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    AttrStmt attr = Downcast<AttrStmt>(StmtExprMutator::VisitStmt_(op));
    if (auto node = attr->node.as<ObjectRef>())
      attr.CopyOnWrite()->node =
          SubstituteObject(node.value(), vmap_, analyzer_);
    return attr;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    For loop = Downcast<For>(StmtExprMutator::VisitStmt_(op));
    if (!loop->annotations.empty()) {
      loop.CopyOnWrite()->annotations =
          SubstituteAnnotations(loop->annotations, vmap_, analyzer_);
    }
    return loop;
  }

  Stmt VisitStmt_(const BlockNode *op) final {
    Block block = Downcast<Block>(StmtExprMutator::VisitStmt_(op));
    if (!block->annotations.empty()) {
      block.CopyOnWrite()->annotations =
          SubstituteAnnotations(block->annotations, vmap_, analyzer_);
    }
    return block;
  }

private:
  ffi::Map<Var, PrimExpr> vmap_;
  arith::Analyzer *analyzer_;
};

// Each MeshTensor parameter describes a separate per-core DRAM allocation.
// A small contiguous vector shard needs a complete 1 KiB physical carrier,
// even when its global layout was explicitly compact row-major. Apply this
// after mesh specialization, without changing logical shape or valid indices.
PrimFunc PadSmallDramShards(PrimFunc func) {
  auto meta_opt = func->GetAttr<Map<String, ObjectRef>>("tensor_meta");
  if (!meta_opt.defined())
    return func;
  auto tensor_meta = meta_opt.value();
  bool changed = false;
  for (const auto &[param, buffer] : func->buffer_map) {
    const size_t rank = buffer->shape.size();
    const bool column = rank == 2 && is_one(buffer->shape[1]);
    if (buffer.scope() != "global" || (rank != 1 && !column) ||
        sunmmio::IsMXDType(buffer->dtype) || buffer->dtype.bits() % 8 != 0 ||
        !is_zero(buffer->elem_offset) || !tensor_meta.count(buffer->name))
      continue;
    auto entry_opt = tensor_meta[buffer->name].as<Map<String, ObjectRef>>();
    if (!entry_opt.has_value())
      continue;
    auto entry = entry_opt.value();
    auto obj = entry.Get("sharded_layout");
    const auto *layout = obj ? obj.value().as<CuteLayoutNode>() : nullptr;
    if (!layout || layout->GetModeShape().size() != rank ||
        layout->GetDimLevels().size() != rank ||
        layout->GetDimLevels()[0].IntValue() != 1 ||
        !is_one(layout->GetModeStride()[0]))
      continue;
    if (column && (layout->GetDimLevels()[1].IntValue() != 1 ||
                   !is_one(layout->GetModeShape()[1]) ||
                   !is_one(layout->GetModeStride()[1])))
      continue;
    const auto *logical = buffer->shape[0].as<IntImmNode>();
    const auto *covered = layout->GetModeShape()[0].as<IntImmNode>();
    const int64_t carrier_elems = 1024 * 8 / buffer->dtype.bits();
    if (!logical || !covered || logical->value <= 0 ||
        logical->value >= carrier_elems || covered->value >= carrier_elems)
      continue;
    if (column) {
      // A compact [N, 1] is one contiguous vector. Its allocation rounds up
      // once, not once per row. Only widen physical coverage along axis 0.
      entry.Set("sharded_layout",
                CuteLayout(buffer->shape, {I32Imm(carrier_elems), I32Imm(1)},
                           {I32Imm(1), I32Imm(1)}, {Integer(1), Integer(1)}));
    } else {
      entry.Set("sharded_layout", sunmmio::MakeAlignedRowMajor(
                                      buffer->shape, buffer->dtype, 1024));
    }
    if (auto explicit_layout = entry.Get("layout_explicit");
        explicit_layout &&
        !is_zero(Downcast<PrimExpr>(explicit_layout.value()))) {
      LOG(WARNING) << "SunMMIO DRAM shard '" << buffer->name
                   << "': explicit layout adjusted after sharding to "
                      "1024-byte aligned row-major; logical extent "
                   << logical->value << " " << buffer->dtype
                   << " elements is unchanged, physical coverage grows from "
                   << covered->value * buffer->dtype.bits() / 8
                   << " to 1024 bytes. The host allocation must include this "
                      "per-core padding.";
    }
    tensor_meta.Set(buffer->name, entry);
    changed = true;
  }
  if (changed) {
    func = WithAttr(std::move(func), "tensor_meta", tensor_meta);
  }
  return func;
}

PrimFunc ResolvePrimFunc(PrimFunc func) {
  auto target = func->GetAttr<Target>(tvm::attr::kTarget);
  ICHECK(target.defined())
      << "ResolveSunmmioMeshSymbols expects a bound target.";
  ICHECK(TargetIsSunmmio(target.value()))
      << "ResolveSunmmioMeshSymbols only supports Sunmmio targets.";

  auto nrows_var = func->GetAttr<Var>(kMeshNRowsAttr);
  auto ncols_var = func->GetAttr<Var>(kMeshNColsAttr);
  if (!nrows_var.defined() || !ncols_var.defined()) {
    ICHECK(!nrows_var.defined() && !ncols_var.defined())
        << "ResolveSunmmioMeshSymbols found only one Sunmmio mesh symbol "
           "attribute. Both "
        << kMeshNRowsAttr << " and " << kMeshNColsAttr
        << " must be attached when a PrimFunc uses symbolic mesh dimensions.";
    ICHECK(!PrimFuncContainsMeshSymbol(func))
        << "ResolveSunmmioMeshSymbols found symbolic Sunmmio mesh variables "
           "but missing PrimFunc attributes "
        << kMeshNRowsAttr << " and " << kMeshNColsAttr
        << ". Build the PrimFunc through TileLang frontend mesh symbol APIs or "
           "attach both attributes before lowering.";
    return PadSmallDramShards(std::move(func));
  }

  auto mesh = GetSunmmioMeshConfig(target.value());
  PrimExpr nrows = I32Imm(mesh.nrow);
  PrimExpr ncols = I32Imm(mesh.ncol);
  ffi::Map<Var, PrimExpr> vmap = {{nrows_var.value(), nrows},
                                  {ncols_var.value(), ncols}};

  // TVM's public Specialize API expects specialized PrimExpr vars to be
  // PrimFunc params. Mesh vars are frontend-only symbols, so add them
  // temporarily and let Specialize remove them while rewriting standard TIR.
  Array<Var> params = func->params;
  params.push_back(nrows_var.value());
  params.push_back(ncols_var.value());
  func = PrimFunc(params, func->body, func->ret_type, func->buffer_map,
                  func->attrs, func->span);

  ffi::Map<Var, ffi::Variant<Buffer, PrimExpr>> param_map = {
      {nrows_var.value(), nrows},
      {ncols_var.value(), ncols},
  };
  func = Specialize(std::move(func), param_map);

  arith::Analyzer analyzer;
  Stmt body =
      MeshSymbolAnnotationSubstituter(vmap, &analyzer).Substitute(func->body);
  DictAttrs attrs = SubstituteAttrs(func->attrs, vmap, &analyzer);
  return PadSmallDramShards(PrimFunc(func->params, body, func->ret_type,
                                     func->buffer_map, attrs, func->span));
}

} // namespace

namespace transform {

tvm::transform::Pass ResolveSunmmioMeshSymbols() {
  auto pass_func = [=](PrimFunc func, const IRModule &mod,
                       const tvm::transform::PassContext &ctx) {
    return ResolvePrimFunc(std::move(func));
  };
  return tir::transform::CreatePrimFuncPass(pass_func, 0,
                                            "tl.ResolveSunmmioMeshSymbols", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.ResolveSunmmioMeshSymbols",
                        ResolveSunmmioMeshSymbols);
}

} // namespace transform

} // namespace tl
} // namespace tvm
