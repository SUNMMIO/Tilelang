#include "codegen_sunmmio.h"
#include "../../transform/common/mx_view.h"
#include "sunmmio_mlir_builder.h"

#include "../../layout/cute_layout.h"
#include "../../layout/layout.h"
#include "../../op/builtin.h"
#include "../../op/comm.h"
#include "../../op/copy.h"
#include "../../op/region.h"
#include "../../op/utils.h"
#include "../../support/finite_width_integer.h"
#include "../../tileview/tileview_planner_common.h"
#include "../../transform/common/attr.h"
#include "../../transform/common/sunmmio_scalar_tile_reuse.h"
#include "../../transform/dist_transform_utils.h"
#include "../sunmmio_buffer_alias.h"
#include "../sunmmio_utils.h"
#include "arith/ir_visitor_with_analyzer.h"
#include "npuir/Dialect/SUVM/IR/Ops.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ir/type.h>
#include <tvm/node/script_printer.h>
#include <tvm/node/structural_equal.h>
#include <tvm/tir/analysis.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/expr.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt.h>
#include <tvm/tir/stmt_functor.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <limits>
#include <sstream>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include <tvm/runtime/logging.h>

namespace tvm {
namespace codegen {
using namespace tir;

namespace {

class CopyRegionAlignmentVerifier final : public StmtExprVisitor {
private:
  // Analyzer simplification also persists bindings inside Let expressions.
  // Freshen their local definitions for proofs only, leaving codegen TIR
  // intact.
  class ProofExprRenamer final : public ExprMutator {
    std::unordered_map<const VarNode *, Var> vars_;

    PrimExpr VisitExpr_(const VarNode *op) final {
      auto it = vars_.find(op);
      return it == vars_.end() ? ffi::GetRef<Var>(op) : it->second;
    }

    PrimExpr VisitExpr_(const LetNode *op) final {
      PrimExpr value = VisitExpr(op->value);
      ffi::Optional<Var> previous;
      if (auto it = vars_.find(op->var.get()); it != vars_.end())
        previous = it->second;
      Var var = op->var.copy_with_suffix("_alignment");
      vars_[op->var.get()] = var;
      PrimExpr body = VisitExpr(op->body);
      if (previous.defined())
        vars_[op->var.get()] = previous.value();
      else
        vars_.erase(op->var.get());
      return Let(var, value, body);
    }
  };

  // A defined var records a value/range binding; otherwise this is a condition.
  struct Fact {
    ffi::Optional<Var> var;
    PrimExpr value;
    Range range;
    bool is_assume{false};
  };
  std::vector<Fact> facts_;

  struct FactScope {
    explicit FactScope(std::vector<Fact> &facts)
        : facts(facts), depth(facts.size()) {}
    ~FactScope() { facts.resize(depth); }
    std::vector<Fact> &facts;
    size_t depth;
  };

  // Memory reads can change within a scope; only pure facts remain valid.
  bool IsPure(const PrimExpr &expr) const {
    return SideEffect(expr) <= CallEffectKind::kPure;
  }

  void PushBinding(const Var &var, const PrimExpr &value) {
    if (!var.dtype().is_handle() && IsPure(value))
      facts_.push_back({var, ProofExprRenamer()(value), Range()});
  }

  void PushRange(const Var &var, const Range &range) {
    if (range.defined() && IsPure(range->min) && IsPure(range->extent))
      facts_.push_back(
          {var, PrimExpr(),
           Range::FromMinExtent(ProofExprRenamer()(range->min),
                                ProofExprRenamer()(range->extent))});
  }

  void PushCondition(const PrimExpr &condition, bool is_assume = false) {
    if (IsPure(condition))
      facts_.push_back({ffi::Optional<Var>(), ProofExprRenamer()(condition),
                        Range(), is_assume});
  }

  void VisitStmt_(const LetStmtNode *op) final {
    VisitExpr(op->value);
    FactScope scope(facts_);
    PushBinding(op->var, op->value);
    VisitStmt(op->body);
  }

  void VisitExpr_(const LetNode *op) final {
    VisitExpr(op->value);
    FactScope scope(facts_);
    PushBinding(op->var, op->value);
    VisitExpr(op->body);
  }

  void VisitStmt_(const ForNode *op) final {
    VisitExpr(op->min);
    VisitExpr(op->extent);
    if (op->step.has_value())
      VisitExpr(op->step.value());
    FactScope scope(facts_);
    PushRange(op->loop_var, Range::FromMinExtent(op->min, op->extent));
    VisitStmt(op->body);
  }

  void VisitStmt_(const BlockNode *op) final {
    for (const IterVar &iv : op->iter_vars) {
      if (iv->dom.defined()) {
        VisitExpr(iv->dom->min);
        VisitExpr(iv->dom->extent);
      }
    }
    FactScope scope(facts_);
    for (const IterVar &iv : op->iter_vars)
      PushRange(iv->var, iv->dom);
    auto visit_region = [this](const BufferRegion &region) {
      for (const Range &range : region->region) {
        VisitExpr(range->min);
        VisitExpr(range->extent);
      }
    };
    for (const BufferRegion &region : op->reads)
      visit_region(region);
    for (const BufferRegion &region : op->writes)
      visit_region(region);
    for (const MatchBufferRegion &match : op->match_buffers)
      visit_region(match->source);
    if (op->init.defined())
      VisitStmt(op->init.value());
    VisitStmt(op->body);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    VisitExpr(op->condition);
    PrimExpr condition = op->condition;
    if (const auto *call = condition.as<CallNode>();
        call && call->op.same_as(builtin::likely()))
      condition = call->args[0];
    {
      FactScope scope(facts_);
      PushCondition(condition);
      VisitStmt(op->then_case);
    }
    if (op->else_case.defined()) {
      FactScope scope(facts_);
      PushCondition(Not(condition));
      VisitStmt(op->else_case.value());
    }
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    VisitExpr(op->value);
    FactScope scope(facts_);
    if (op->attr_key == tir::attr::tilelang_assume) {
      PrimExpr condition = Downcast<PrimExpr>(op->node);
      VisitExpr(condition);
      PushCondition(condition, /*is_assume=*/true);
    } else if (op->attr_key == tir::attr::thread_extent ||
               op->attr_key == tir::attr::virtual_thread) {
      IterVar iv = Downcast<IterVar>(op->node);
      PushRange(iv->var,
                Range::FromMinExtent(make_zero(op->value.dtype()), op->value));
    }
    VisitStmt(op->body);
  }

  void VisitStmt_(const AssertStmtNode *op) final {
    VisitExpr(op->condition);
    VisitExpr(op->message);
    FactScope scope(facts_);
    PushCondition(op->condition);
    VisitStmt(op->body);
  }

  void VisitExpr_(const CallNode *op) final {
    // Codegen evaluates expression operands eagerly, including Select operands.
    StmtExprVisitor::VisitExpr_(op);
    if (!op->op.same_as(tl::dma_copy()) &&
        !op->op.same_as(tl::sunmmio_layout_transform()))
      return;
    // Analyzer::Bind is persistent. Replay only this copy's lexical path into
    // a fresh analyzer, so sibling scopes and copies cannot retain bindings.
    // Functions without these calls never create an analyzer or bind variables.
    arith::Analyzer analyzer;
    VerifyInContext(op, &analyzer, 0);
  }

  void VerifyInContext(const CallNode *op, arith::Analyzer *analyzer,
                       size_t index) const {
    if (index == facts_.size()) {
      VerifyRegions(op, analyzer);
      return;
    }
    const Fact &fact = facts_[index];
    if (fact.var.defined()) {
      if (fact.range.defined()) {
        if (analyzer->CanProve(fact.range->extent <= 0))
          return;
        analyzer->Bind(fact.var.value(), fact.range);
      } else {
        analyzer->Bind(fact.var.value(), fact.value);
      }
      VerifyInContext(op, analyzer, index + 1);
    } else {
      PrimExpr condition = analyzer->rewrite_simplify(fact.value);
      if (analyzer->CanProve(Not(condition)))
        return;
      With<arith::ConstraintContext> context(analyzer, condition,
                                             fact.is_assume);
      VerifyInContext(op, analyzer, index + 1);
    }
  }

  void VerifyRegions(const CallNode *op, arith::Analyzer *analyzer) const {
    ICHECK_GE(op->args.size(), 2U);
    for (int side : {0, 1}) {
      BufferRegion region = tl::NormalizeToBufferRegion(op->args[side]);
      const char *operand = side == 0 ? "source" : "destination";
      for (size_t dim = 0; dim < region->region.size(); ++dim) {
        const Range &range = region->region[dim];
        const auto *extent = range->extent.as<IntImmNode>();
        ICHECK(extent) << "tl.tileop.region extent must be IntImm";
        ICHECK_GT(extent->value, 0)
            << "Sunmmio copy " << operand << " buffer " << region->buffer->name
            << " has non-positive region extent at dim " << dim;
        PrimExpr min = ProofExprRenamer()(range->min);
        ICHECK(analyzer->CanProveEqual(floormod(min, range->extent), 0))
            << "Sunmmio copy " << operand << " buffer " << region->buffer->name
            << " region min at dim " << dim
            << " must be provably aligned to region extent " << range->extent
            << ", but got min=" << range->min;
      }
    }
  }
};

class DeclBufferCollector final : public tir::StmtExprVisitor {
public:
  std::unordered_map<const tir::VarNode *, tir::Buffer> buffer_data_to_buffer;
  std::unordered_map<const tir::VarNode *, int> reduce_register_temp_roles;
  std::vector<const tir::AllocateNode *> reuse_backings;

private:
  void VisitExpr_(const tir::CallNode *op) final {
    if (op->op.same_as(tl::mx_field_handle()))
      Record(Downcast<tir::Buffer>(op->annotations.at(tl::kMXParent)));
    tir::StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const tir::DeclBufferNode *op) final {
    Record(op->buffer);
    tir::StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const tir::AllocateNode *op) final {
    if (op->annotations.count(tl::attr::kSunmmioAllocReuseGroup)) {
      auto backing = op->annotations.Get(tl::attr::kSunmmioReuseBacking);
      ICHECK(backing && op->annotations.count(tl::attr::kSunmmioReuseGroupId))
          << "Missing storage plan for " << op->buffer_var
          << ". Run ResolveSunmmioReuseGroups before synchronization";
      if (Downcast<Bool>(backing.value())) {
        reuse_backings.push_back(op);
      }
    }
    auto role_attr = op->annotations.Get(tl::attr::kSunmmioReduceRegisterTemp);
    if (role_attr) {
      const auto *role = role_attr.value().as<IntImmNode>();
      ICHECK(role) << tl::attr::kSunmmioReduceRegisterTemp
                   << " Allocate annotation expects an integer role";
      ICHECK(role->value ==
                 static_cast<int>(tl::ReduceRegisterTempRole::kAccumulator) ||
             role->value ==
                 static_cast<int>(tl::ReduceRegisterTempRole::kResult))
          << tl::attr::kSunmmioReduceRegisterTemp << " has unknown role value "
          << role->value;
      reduce_register_temp_roles[op->buffer_var.get()] =
          static_cast<int>(role->value);
    }
    tir::StmtExprVisitor::VisitStmt_(op);
  }

  void Record(const tir::Buffer &buffer) {
    if (!buffer.defined() || !buffer->data.defined()) {
      return;
    }
    const tir::VarNode *data = buffer->data.get();
    auto it = buffer_data_to_buffer.find(data);
    if (it == buffer_data_to_buffer.end()) {
      buffer_data_to_buffer.emplace(data, buffer);
    } else if (!it->second.same_as(buffer) &&
               buffer.scope() != tl::kSunmmioScopeRSRAM) {
      LOG(WARNING) << "Found duplicate DeclBuffer for data var " << data;
    }
  }
};

std::string GetAllocateStorageScope(const tir::Var &buffer_var) {
  if (const auto *ptr = buffer_var->type_annotation.as<PointerTypeNode>()) {
    const std::string &scope = ptr->storage_scope;
    if (scope == "shared.asram" || scope == "shared.wsram" ||
        scope == "shared.rsram") {
      return scope;
    } else {
      LOG(FATAL) << "get Allocate StorageScope error:  " << scope;
    }
  }
  LOG(FATAL) << "SunMMIO SUVM allocate expects PointerType buffer_var";
  TVM_FFI_UNREACHABLE();
}

bool IsSunmmioLocalVarBuffer(const tir::Buffer &buffer) {
  if (!buffer.defined()) {
    return false;
  }
  const std::string scope = buffer.scope();
  return scope == "local.var";
}

bool IsSunmmioRsramScope(const std::string &scope) {
  return scope == tl::kSunmmioScopeRSRAM || scope == "rsram";
}

bool IsSunmmioAsramScope(const std::string &scope) {
  return scope == tl::kSunmmioScopeASRAM || scope == "asram";
}

bool IsSunmmioWsramScope(const std::string &scope) {
  return scope == tl::kSunmmioScopeWSRAM || scope == "wsram";
}

SunMMIOType MakeScalarType(DataType dtype) {
  dtype = CanonicalizeSuvmDType(dtype).with_lanes(1);
  return SunMMIOType{SunMMIOType::Kind::kScalar, dtype, 1, {}};
}

SunMMIOType MakeTileTypeForShape(DataType dtype,
                                 const std::vector<int64_t> &shape,
                                 SunMMIOType::Kind kind) {
  dtype = CanonicalizeSuvmDType(dtype).with_lanes(1);
  SunMMIOType type;
  type.kind = kind;
  type.dtype = dtype;
  type.lanes = 1;
  for (int64_t extent : shape) {
    type.shape.push_back(IntImm(DataType::Int(32), extent));
  }
  return type;
}

std::string PrimExprArrayToString(const ffi::Array<PrimExpr> &exprs) {
  std::ostringstream os;
  os << "[";
  for (size_t i = 0; i < exprs.size(); ++i) {
    if (i != 0) {
      os << ", ";
    }
    os << exprs[i];
  }
  os << "]";
  return os.str();
}

std::string DescribeScalarTileAccess(const tir::Buffer &buffer,
                                     const ffi::Array<PrimExpr> &indices,
                                     DataType dtype,
                                     const ffi::Optional<tl::Layout> &layout) {
  std::ostringstream os;
  os << "buffer=" << buffer->name << ", scope=" << buffer.scope()
     << ", dtype=" << dtype << ", buffer_rank=" << buffer->shape.size()
     << ", indices=" << PrimExprArrayToString(indices)
     << ", logical_shape=" << PrimExprArrayToString(buffer->shape);
  if (layout.defined()) {
    os << ", layout=" << layout.value()->DebugOutput();
  } else {
    os << ", layout=<plain row-major fallback>";
  }
  return os.str();
}

std::optional<int64_t> StaticElementCount(const Array<PrimExpr> &shape) {
  int64_t numel = 1;
  for (const PrimExpr &dim : shape) {
    const auto *extent = dim.as<IntImmNode>();
    if (!extent || extent->value <= 0 ||
        numel > std::numeric_limits<int32_t>::max() / extent->value) {
      return std::nullopt;
    }
    numel *= extent->value;
  }
  return numel;
}

// Only full ODMA0 copies and bounded scalar reads can share the flat device
// description. Track by data Var so a second Buffer view or a raw pointer use
// also vetoes the rewrite.
class FlatScalarAccessCollector : public arith::IRVisitorWithAnalyzer {
public:
  struct Uses {
    Buffer buffer;
    std::vector<const VarNode *> peers;
    const AllocateNode *allocation = nullptr;
    bool scalar_read = false;
    bool unsupported = false;
  };
  std::unordered_map<const VarNode *, Uses> uses;

  FlatScalarAccessCollector(const tl::LayoutMap &local_layouts,
                            const tl::LayoutMap &global_layouts, Target target)
      : local_layouts_(local_layouts), global_layouts_(global_layouts),
        target_(std::move(target)) {}

private:
  using Visitor = arith::IRVisitorWithAnalyzer;

  Uses &Record(const Buffer &buffer) {
    auto &entry = uses[buffer->data.get()];
    entry.unsupported |=
        entry.buffer.defined() && !entry.buffer.same_as(buffer);
    entry.buffer = buffer;
    entry.unsupported |=
        buffer->buffer_type != kDefault || !buffer->axis_separators.empty();
    return entry;
  }

  void VisitOpaqueExpr(const PrimExpr &expr) {
    const bool was_disabled = scalar_disabled_;
    scalar_disabled_ = true;
    VisitExpr(expr);
    scalar_disabled_ = was_disabled;
  }

  void VisitStmt_(const DeclBufferNode *op) final {
    Record(op->buffer);
    Visitor::VisitStmt_(op);
  }

  void VisitStmt_(const AllocateNode *op) final {
    auto &entry = uses[op->buffer_var.get()];
    entry.unsupported |= entry.allocation != nullptr;
    entry.allocation = op;
    Visitor::VisitStmt_(op);
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    if (auto expr = op->node.as<PrimExpr>()) {
      VisitOpaqueExpr(expr.value());
    }
    Visitor::VisitStmt_(op);
  }

  void VisitStmt_(const BlockNode *op) final {
    for (const Buffer &buffer : op->alloc_buffers) {
      Record(buffer).unsupported = true;
    }
    for (const auto &region : op->reads) {
      Record(region->buffer).unsupported = true;
    }
    for (const auto &region : op->writes) {
      Record(region->buffer).unsupported = true;
    }
    for (const auto &match : op->match_buffers) {
      Record(match->buffer).unsupported = true;
      Record(match->source->buffer).unsupported = true;
    }
    Visitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode *op) final {
    const bool was_disabled = scalar_disabled_;
    scalar_disabled_ |= op->annotations.count(tl::attr::kTileDomain) ||
                        op->annotations.count(tl::attr::tile_level_loop);
    Visitor::VisitStmt_(op);
    scalar_disabled_ = was_disabled;
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    Record(op->buffer).unsupported = true;
    Visitor::VisitStmt_(op);
    if (op->predicate.defined()) {
      VisitOpaqueExpr(op->predicate.value());
    }
  }

  void VisitExpr_(const VarNode *op) final {
    if (op->dtype.is_handle()) {
      uses[op].unsupported = true;
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    auto &entry = Record(op->buffer);
    bool supported = !scalar_disabled_ && !op->predicate.defined() &&
                     IsSunmmioRsramScope(op->buffer.scope()) &&
                     op->buffer->shape.size() == 3 && op->indices.size() == 3 &&
                     op->dtype == DataType::BFloat(16);
    for (size_t i = 0; supported && i < op->indices.size(); ++i) {
      const PrimExpr &idx = op->indices[i];
      supported = idx.dtype().is_scalar() &&
                  analyzer_.CanProve(idx >= 0 && idx < op->buffer->shape[i]);
    }
    entry.scalar_read |= supported;
    entry.unsupported |= !supported;
    Visitor::VisitExpr_(op);
    if (op->predicate.defined()) {
      VisitOpaqueExpr(op->predicate.value());
    }
  }

  void VisitExpr_(const CallNode *op) final {
    auto is_plain_region = [](const PrimExpr &expr) {
      const auto *region = expr.as<CallNode>();
      return region && region->op.same_as(tl::RegionOp::Get()) &&
             region->annotations.empty();
    };
    if (op->op.same_as(tl::dma_copy()) && op->args.size() == 4 &&
        is_zero(op->args[2]) && op->annotations.empty() &&
        tl::ParseSunmmioOdmaUnitExpr(op->args[3]) ==
            tl::SunmmioOdmaUnit::kOdma0 &&
        is_plain_region(op->args[0]) && is_plain_region(op->args[1])) {
      auto copy = tl::Copy({op->args[0], op->args[1]}, {});
      auto layout = [&](const Buffer &buffer) {
        const auto &map =
            buffer.scope() == "global" ? global_layouts_ : local_layouts_;
        return map.count(buffer) ? map[buffer] : tl::Layout();
      };
      if (copy->src->dtype == DataType::BFloat(16) &&
          copy->CanUseCompactSunmmioDma(layout(copy->src), layout(copy->dst),
                                        target_, &analyzer_)) {
        Record(copy->src).peers.push_back(copy->dst->data.get());
        Record(copy->dst).peers.push_back(copy->src->data.get());
        return;
      }
    }
    const bool was_disabled = scalar_disabled_;
    scalar_disabled_ |= op->dtype.is_handle();
    // SUVM evaluates both operands of tir.if_then_else before selecting.
    // Prove each read using facts that already hold on entry to the call.
    StmtExprVisitor::VisitExpr_(op);
    scalar_disabled_ = was_disabled;
  }

  const tl::LayoutMap &local_layouts_;
  const tl::LayoutMap &global_layouts_;
  Target target_;
  bool scalar_disabled_ = false;
};

class FlatScalarAccessRewriter : public StmtExprMutator {
public:
  Map<Buffer, Buffer> buffers;

private:
  Stmt VisitStmt_(const DeclBufferNode *op) final {
    if (auto flat = buffers.Get(op->buffer)) {
      return DeclBuffer(flat.value(), VisitStmt(op->body), op->span);
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    if (auto flat = buffers.Get(op->buffer)) {
      PrimExpr index = 0;
      for (size_t i = 0; i < op->indices.size(); ++i) {
        index = index * cast(DataType::Int(32), op->buffer->shape[i]) +
                cast(DataType::Int(32), VisitExpr(op->indices[i]));
      }
      return BufferLoad(flat.value(), {index}, std::nullopt, op->span);
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(tl::dma_copy()) && op->args.size() == 4) {
      auto src = buffers.Get(tl::NormalizeToBufferRegion(op->args[0])->buffer);
      auto dst = buffers.Get(tl::NormalizeToBufferRegion(op->args[1])->buffer);
      if (src || dst) {
        ICHECK(src && dst) << "Both endpoints of a flattened DMA must agree";
        auto region = [](const Buffer &buffer, int access) {
          return tl::MakeRegionExpr(
              buffer, {Range::FromMinExtent(0, buffer->shape[0])}, access);
        };
        return Call(op->dtype, op->op,
                    {region(src.value(), 1), region(dst.value(), 2),
                     op->args[2], op->args[3]},
                    op->annotations, op->span);
      }
    }
    return StmtExprMutator::VisitExpr_(op);
  }
};

PrimFunc FlattenCompactScalarAccess(
    PrimFunc f, tl::LayoutMap &local_layouts, tl::LayoutMap &global_layouts,
    Target target, std::unordered_set<const VarNode *> &flat_scalar_buffers) {
  const auto config = tl::GetSunmmioTileProcessorConfig(target);
  const int64_t block = tl::GetSunmmioRsramAlignmentElems(
      config.rsram_align_bytes, DataType::BFloat(16));
  Map<Buffer, Integer> candidates;
  for (const auto &[buffer, layout] : local_layouts) {
    if (buffer.scope() != tl::kSunmmioScopeRSRAM || buffer->shape.size() != 3 ||
        buffer->dtype != DataType::BFloat(16)) {
      continue;
    }
    auto numel = StaticElementCount(buffer->shape);
    auto plane = StaticElementCount({buffer->shape[1], buffer->shape[2]});
    // Leave the usual planner alone when a plane has an aligned footprint.
    // SUVM alloc aligns the base for its vector users. Requiring a whole
    // number of those blocks also keeps the final read within the allocation.
    if (numel && plane && *plane % block != 0 && *numel % block == 0 &&
        tl::IsSameLayout(layout, tl::sunmmio::MakeRowMajor(buffer->shape))) {
      candidates.Set(buffer, Integer(*numel));
    }
  }
  if (candidates.empty()) {
    return f;
  }

  FlatScalarAccessCollector collector(local_layouts, global_layouts, target);
  for (const auto &[param, buffer] : f->buffer_map) {
    // Keep function buffer maps intact. Device arguments represented by
    // DeclBuffers can be remapped without changing the public ABI.
    collector.uses[buffer->data.get()].unsupported = true;
  }
  collector(f->body);
  std::unordered_set<const VarNode *> params;
  for (const Var &param : f->params) {
    params.insert(param.get());
  }
  FlatScalarAccessRewriter rewriter;
  auto flatten = [&](const Buffer &buffer, int64_t count) {
    Buffer flat = buffer;
    auto *data = flat.CopyOnWrite();
    data->shape = {IntImm(DataType::Int(32), count)};
    data->strides = {};
    rewriter.buffers.Set(buffer, flat);
  };
  for (const auto &[buffer, count] : candidates) {
    const auto *data = buffer->data.get();
    auto use = collector.uses.find(data);
    if (use == collector.uses.end()) {
      continue;
    }
    const auto &entry = use->second;
    const int64_t numel = count.IntValue();
    if (!entry.buffer.same_as(buffer) || !entry.scalar_read ||
        entry.unsupported || !entry.allocation ||
        !entry.allocation->annotations.empty() || entry.peers.empty() ||
        StaticElementCount(entry.allocation->extents) != numel ||
        entry.allocation->dtype != buffer->dtype) {
      continue;
    }
    bool compatible = true;
    bool has_singleton_copy = false;
    for (const auto *peer : entry.peers) {
      const auto &other = collector.uses.at(peer);
      if (other.unsupported || !params.count(peer) || other.allocation ||
          std::any_of(other.peers.begin(), other.peers.end(),
                      [&](const VarNode *user) { return user != data; })) {
        compatible = false;
        break;
      }
      has_singleton_copy |= other.buffer->shape.size() != buffer->shape.size();
    }
    if (!compatible || !has_singleton_copy) {
      continue;
    }
    flatten(buffer, numel);
    flat_scalar_buffers.insert(data);
    for (const auto *peer : entry.peers) {
      flatten(collector.uses.at(peer).buffer, numel);
    }
  }
  if (rewriter.buffers.empty()) {
    return f;
  }

  auto rewrite_layouts = [&](tl::LayoutMap &map) {
    tl::LayoutMap updated;
    for (const auto &[buffer, layout] : map) {
      if (auto flat = rewriter.buffers.Get(buffer)) {
        updated.Set(flat.value(),
                    tl::sunmmio::MakeRowMajor(flat.value()->shape));
      } else {
        updated.Set(buffer, layout);
      }
    }
    map = std::move(updated);
  };
  rewrite_layouts(local_layouts);
  rewrite_layouts(global_layouts);
  f.CopyOnWrite()->body = rewriter(f->body);
  return f;
}

bool SameTypeShape(const SunMMIOType &lhs, const SunMMIOType &rhs) {
  if (lhs.shape.size() != rhs.shape.size()) {
    return false;
  }
  StructuralEqual equal;
  for (size_t i = 0; i < lhs.shape.size(); ++i) {
    if (!equal(lhs.shape[i], rhs.shape[i])) {
      return false;
    }
  }
  return true;
}

DataType ExpectedMXDataDType(DataType mx_dtype) {
  ICHECK(tl::sunmmio::IsMXDType(mx_dtype))
      << "MX pack/unpack expects mxfp8 or mxfp4, got " << mx_dtype;
  if (mx_dtype.bits() == 8) {
    return DataType::Float8E4M3FN();
  }
  if (mx_dtype.bits() == 4) {
    return DataType::Float4E2M1FN();
  }
  LOG(FATAL) << "Unsupported MX dtype " << mx_dtype;
  TVM_FFI_UNREACHABLE();
}

DataType ExpectedMXScaleDType() { return DataType::Float8E8M0FNU(); }

SunMMIOType MakeTileType(DataType dtype, const std::vector<int64_t> &shape) {
  SunMMIOType type;
  type.kind = SunMMIOType::Kind::kTile;
  type.dtype = CanonicalizeSuvmDType(dtype).with_lanes(1);
  type.lanes = 1;
  for (int64_t dim : shape) {
    type.shape.push_back(IntImm(DataType::Int(32), dim));
  }
  return type;
}

SunMMIOType MakeTileViewType(DataType dtype,
                             const std::vector<int64_t> &shape) {
  SunMMIOType type = MakeTileType(dtype, shape);
  type.kind = SunMMIOType::Kind::kTileView;
  return type;
}

std::vector<int64_t> ExtractStaticPrimExprs(const std::vector<PrimExpr> &exprs,
                                            const char *what) {
  std::vector<int64_t> values;
  values.reserve(exprs.size());
  for (const PrimExpr &expr : exprs) {
    const auto *imm = expr.as<IntImmNode>();
    ICHECK(imm) << what << " must be static, got " << expr;
    values.push_back(static_cast<int64_t>(imm->value));
  }
  return values;
}

std::vector<int64_t> ExtractStaticShape(const SunMMIOType &type) {
  return ExtractStaticPrimExprs(type.shape, "SunMMIO type shape");
}

std::vector<int64_t> ExtractPhysicalExtents(const SunMMIOType &type) {
  std::vector<int64_t> shape = ExtractStaticShape(type);
  if (type.layout_hshape.empty()) {
    return shape;
  }
  std::vector<int64_t> hshape =
      ExtractStaticPrimExprs(type.layout_hshape, "SunMMIO layout shape");
  if (type.layout_dim_levels.empty()) {
    return hshape;
  }
  ICHECK_EQ(type.layout_dim_levels.size(), shape.size())
      << "SunMMIO layout dim levels rank mismatch";
  std::vector<int64_t> physical;
  physical.reserve(type.layout_dim_levels.size());
  size_t offset = 0;
  for (uint8_t levels : type.layout_dim_levels) {
    ICHECK_GT(levels, 0);
    ICHECK_LE(offset + levels, hshape.size());
    int64_t prod = 1;
    for (uint8_t i = 0; i < levels; ++i) {
      prod *= hshape[offset + i];
    }
    physical.push_back(prod);
    offset += levels;
  }
  ICHECK_EQ(offset, hshape.size());
  return physical;
}

} // namespace

CodeGenTileLangSunMMIO::CodeGenTileLangSunMMIO() = default;

void CodeGenTileLangSunMMIO::SetTarget(tvm::Target target) { target_ = target; }

void CodeGenTileLangSunMMIO::Init() {
  Clear();
  builder_ = std::make_unique<SuvmSunmmioBuilder>();
  builder_->Init();
  builder_->BeginModule();
  initialized_ = true;
}

void CodeGenTileLangSunMMIO::Clear() {
  if (builder_) {
    builder_->Clear();
  }
  builder_.reset();
  ssa_counter_ = 0;
  var_table_.clear();
  mx_fields_.clear();
  local_var_table_.clear();
  buffer_registry_.clear();
  buffer_data_to_buffer_.clear();
  flat_scalar_buffers_.clear();
  reduce_register_temp_roles_.clear();
  attr_stack_.clear();
  scoped_vars_.clear();
  scoped_local_vars_.clear();
  scoped_buffers_.clear();
  var_scope_markers_.clear();
  local_var_scope_markers_.clear();
  buffer_scope_markers_.clear();
  main_coverage_ = CoverageData{};
  tiles_coverage_ = CoverageData{};
  coverage_domain_ = CoverageDomain::kMain;
  initialized_ = false;
}

SunMMIOValue CodeGenTileLangSunMMIO::EvalExpr(const tvm::PrimExpr &expr) {
  MarkVisitedExprRoot(expr);
  return tir::ExprFunctor<SunMMIOValue(const tvm::PrimExpr &)>::VisitExpr(expr);
}

void CodeGenTileLangSunMMIO::VisitStmtTracked(const tir::Stmt &stmt) {
  EmitDistBatchBegins(stmt.get());
  PrepareDistRebuilds(stmt.get());
  // ForNode selects its coverage domain in VisitStmt_(ForNode*) before it is
  // marked.  All other statements inherit the domain of their lowering path.
  if (stmt.defined() && !stmt.as<tir::ForNode>()) {
    MarkVisitedNodeType(stmt->GetTypeKey());
  }
  tir::StmtVisitor::VisitStmt(stmt);
}

void CodeGenTileLangSunMMIO::MarkVisitedNodeType(const std::string &type_key) {
  CoverageData &coverage = coverage_domain_ == CoverageDomain::kTiles
                               ? tiles_coverage_
                               : main_coverage_;
  coverage.visited_node_types.insert(type_key);
}

void CodeGenTileLangSunMMIO::MarkVisitedCallOpFromExpr(
    const tvm::PrimExpr &expr) {
  const auto *call = expr.as<tir::CallNode>();
  if (!call) {
    return;
  }
  CoverageData &coverage = coverage_domain_ == CoverageDomain::kTiles
                               ? tiles_coverage_
                               : main_coverage_;
  if (const auto *op_node = call->op.as<OpNode>()) {
    coverage.visited_call_ops.insert(op_node->name);
  } else if (const auto *gv = call->op.as<GlobalVarNode>()) {
    coverage.visited_call_ops.insert(std::string("global::") + gv->name_hint);
  } else {
    coverage.visited_call_ops.insert("unknown_call_target");
  }
}

void CodeGenTileLangSunMMIO::MarkVisitedExprRoot(const tvm::PrimExpr &expr) {
  if (!expr.defined()) {
    return;
  }
  MarkVisitedNodeType(expr->GetTypeKey());
  MarkVisitedCallOpFromExpr(expr);
}

void CodeGenTileLangSunMMIO::MarkVisitedExprTree(const tvm::PrimExpr &expr) {
  if (!expr.defined()) {
    return;
  }
  tir::PreOrderVisit(expr, [&](const ObjectRef &obj) {
    if (obj.as<PrimExprNode>()) {
      MarkVisitedExprRoot(Downcast<PrimExpr>(obj));
    }
    return true;
  });
}

tir::BufferRegion
CodeGenTileLangSunMMIO::NormalizeRegionTracked(const tvm::PrimExpr &expr) {
  return tl::NormalizeToBufferRegion(expr,
                                     [this](const PrimExpr &consumed_root) {
                                       MarkVisitedExprRoot(consumed_root);
                                     });
}

bool CodeGenTileLangSunMMIO::TryConsumeSunmmioOdmaUnit(
    const tvm::PrimExpr &expr, SunMMIOCallAttrs *attrs) {
  std::optional<tl::SunmmioOdmaUnit> unit = tl::ParseSunmmioOdmaUnitExpr(expr);
  if (!unit) {
    return false;
  }
  MarkVisitedExprRoot(expr);
  const auto *call = expr.as<tir::CallNode>();
  ICHECK(call);
  MarkVisitedExprRoot(call->args[0]);
  (*attrs)[SunMMIOCallAttrKey::kUnit] =
      std::string(tl::StringifySunmmioOdmaUnit(*unit));
  return true;
}

void CodeGenTileLangSunMMIO::CollectExpectedCoverage(const tir::PrimFunc &f) {
  auto record = [](const ObjectRef &obj, CoverageData *coverage) {
    if (!obj.defined()) {
      return;
    }
    coverage->expected_node_types.insert(obj->GetTypeKey());
    if (const auto *call = obj.as<tir::CallNode>()) {
      if (const auto *op_node = call->op.as<OpNode>()) {
        coverage->expected_call_ops.insert(op_node->name);
      } else if (const auto *gv = call->op.as<GlobalVarNode>()) {
        coverage->expected_call_ops.insert(std::string("global::") +
                                           gv->name_hint);
      } else {
        coverage->expected_call_ops.insert("unknown_call_target");
      }
    }
  };

  std::vector<tir::For> tiles_roots;
  tir::PreOrderVisit(f->body, [&](const ObjectRef &obj) {
    if (const auto *loop = obj.as<tir::ForNode>();
        loop && loop->annotations.count(tl::attr::kTileDomain)) {
      tiles_roots.push_back(ffi::GetRef<tir::For>(loop));
      return false;
    }
    record(obj, &main_coverage_);
    return true;
  });

  for (const tir::For &root : tiles_roots) {
    tir::PreOrderVisit(root, [&](const ObjectRef &obj) {
      record(obj, &tiles_coverage_);
      return true;
    });
  }
}

std::vector<const tir::AllocateNode *>
CodeGenTileLangSunMMIO::CollectDeclBuffers(const tir::Stmt &stmt) {
  DeclBufferCollector collector;
  collector(stmt);
  buffer_data_to_buffer_ = std::move(collector.buffer_data_to_buffer);
  reduce_register_temp_roles_ = std::move(collector.reduce_register_temp_roles);
  return std::move(collector.reuse_backings);
}

bool CodeGenTileLangSunMMIO::IsSunmmioReduceRegisterTempBuffer(
    const tir::Buffer &buffer) const {
  if (!buffer.defined() || !IsSunmmioRsramScope(buffer.scope())) {
    return false;
  }
  return reduce_register_temp_roles_.count(buffer->data.get()) != 0;
}

bool CodeGenTileLangSunMMIO::IsSunmmioReduceLoopCarriedTempBuffer(
    const tir::Buffer &buffer) const {
  if (!IsSunmmioReduceRegisterTempBuffer(buffer)) {
    return false;
  }
  auto it = buffer.defined()
                ? reduce_register_temp_roles_.find(buffer->data.get())
                : reduce_register_temp_roles_.end();
  return it != reduce_register_temp_roles_.end() &&
         it->second ==
             static_cast<int>(tl::ReduceRegisterTempRole::kAccumulator);
}

bool CodeGenTileLangSunMMIO::IsSunmmioReduceLocalTempBuffer(
    const tir::Buffer &buffer) const {
  if (!IsSunmmioReduceRegisterTempBuffer(buffer)) {
    return false;
  }
  auto it = buffer.defined()
                ? reduce_register_temp_roles_.find(buffer->data.get())
                : reduce_register_temp_roles_.end();
  return it != reduce_register_temp_roles_.end() &&
         it->second == static_cast<int>(tl::ReduceRegisterTempRole::kResult);
}

void CodeGenTileLangSunMMIO::WriteCoverageReport() const {
  const char *path = std::getenv("TL_SUNMMIO_CODEGEN_COVERAGE_PATH");
  if (path == nullptr || std::string(path).empty()) {
    return;
  }
  std::ofstream os(path, std::ios::out | std::ios::trunc);
  if (!os.is_open()) {
    LOG(WARNING) << "CodeGenTileLangSunMMIO: failed to open coverage path: "
                 << path;
    return;
  }
  auto write_list = [&os](int indent, const char *key,
                          const std::set<std::string> &values) {
    os << std::string(indent, ' ') << "\"" << key << "\": [";
    bool first = true;
    for (const auto &item : values) {
      if (!first) {
        os << ", ";
      }
      first = false;
      os << "\"" << item << "\"";
    }
    os << "]";
  };
  auto diff = [](const std::set<std::string> &a,
                 const std::set<std::string> &b) {
    std::set<std::string> out;
    std::set_difference(a.begin(), a.end(), b.begin(), b.end(),
                        std::inserter(out, out.begin()));
    return out;
  };
  auto write_domain = [&](const char *name, const CoverageData &coverage) {
    std::set<std::string> missing_nodes =
        diff(coverage.expected_node_types, coverage.visited_node_types);
    std::set<std::string> missing_calls =
        diff(coverage.expected_call_ops, coverage.visited_call_ops);

    os << "  \"" << name << "\": {\n";
    write_list(4, "expected_node_types", coverage.expected_node_types);
    os << ",\n";
    write_list(4, "visited_node_types", coverage.visited_node_types);
    os << ",\n";
    write_list(4, "missing_node_types", missing_nodes);
    os << ",\n";
    write_list(4, "expected_call_ops", coverage.expected_call_ops);
    os << ",\n";
    write_list(4, "visited_call_ops", coverage.visited_call_ops);
    os << ",\n";
    write_list(4, "missing_call_ops", missing_calls);
    os << "\n  }";
  };

  os << "{\n";
  write_domain("main", main_coverage_);
  os << ",\n";
  write_domain("tiles", tiles_coverage_);
  os << "\n}\n";
}

void CodeGenTileLangSunMMIO::CheckCoverageOrFail() const {
  auto diff = [](const std::set<std::string> &a,
                 const std::set<std::string> &b) {
    std::set<std::string> out;
    std::set_difference(a.begin(), a.end(), b.begin(), b.end(),
                        std::inserter(out, out.begin()));
    return out;
  };
  struct MissingCoverage {
    std::set<std::string> node_types;
    std::set<std::string> call_ops;
  };
  auto get_missing = [&](const CoverageData &coverage) {
    return MissingCoverage{
        diff(coverage.expected_node_types, coverage.visited_node_types),
        diff(coverage.expected_call_ops, coverage.visited_call_ops)};
  };
  MissingCoverage main_missing = get_missing(main_coverage_);
  MissingCoverage tiles_missing = get_missing(tiles_coverage_);

  const char *strict_env = std::getenv("TL_SUNMMIO_CODEGEN_COVERAGE_STRICT");
  bool strict = strict_env != nullptr && std::string(strict_env) == "1";

  auto has_missing = [](const MissingCoverage &missing) {
    return !missing.node_types.empty() || !missing.call_ops.empty();
  };
  auto warn_missing = [&](const char *domain, const MissingCoverage &missing) {
    if (has_missing(missing)) {
      LOG(WARNING) << "CodeGenTileLangSunMMIO coverage gaps: domain=" << domain
                   << ", missing_nodes=" << missing.node_types.size()
                   << ", missing_call_ops=" << missing.call_ops.size();
    }
  };
  warn_missing("main", main_missing);
  warn_missing("tiles", tiles_missing);

  if (strict && (has_missing(main_missing) || has_missing(tiles_missing))) {
    std::ostringstream err;
    err << "SunMMIO codegen traversal incomplete.";
    auto append_missing = [&](const char *domain,
                              const MissingCoverage &missing) {
      if (!has_missing(missing)) {
        return;
      }
      err << " Domain " << domain << " missing node types: ";
      for (const auto &s : missing.node_types) {
        err << s << "; ";
      }
      err << "missing call ops: ";
      for (const auto &s : missing.call_ops) {
        err << s << "; ";
      }
    };
    append_missing("main", main_missing);
    append_missing("tiles", tiles_missing);
    LOG(FATAL) << err.str();
  }
}

void CodeGenTileLangSunMMIO::AddFunction(const GlobalVar &gvar,
                                         const tir::PrimFunc &input) {
  if (!initialized_) {
    Init();
  }
  ICHECK(builder_) << "CodeGenTileLangSunMMIO builder is not initialized";
  SunMMIOBuilder::TirLayoutMap layout_map;
  SunMMIOBuilder::TirLayoutMap global_layout_map;
  if (auto opt =
          input->GetAttr<SunMMIOBuilder::TirLayoutMap>(tl::attr::kLayoutMap)) {
    layout_map = opt.value();
  }
  if (auto opt = input->GetAttr<SunMMIOBuilder::TirLayoutMap>(
          tl::attr::kGlobalLayoutMap)) {
    global_layout_map = opt.value();
  }
  flat_scalar_buffers_.clear();
  PrimFunc f = FlattenCompactScalarAccess(input, layout_map, global_layout_map,
                                          target_, flat_scalar_buffers_);
  CopyRegionAlignmentVerifier()(f->body);
  CollectExpectedCoverage(f);
  auto reuse_backings = CollectDeclBuffers(f->body);
  AnalyzeDistFunction(f);
  for (const auto &[handle, info] : tl::CollectMXViews(f->body)) {
    layout_map.Set(info.parent,
                   Downcast<tl::Layout>(
                       info.binding->annotations.at(tl::kMXParentLayout)));
    auto it = buffer_data_to_buffer_.find(handle);
    if (it != buffer_data_to_buffer_.end())
      layout_map.Set(it->second,
                     Downcast<tl::Layout>(
                         info.binding->annotations.at(tl::kMXFieldLayout)));
  }
  builder_->PushLayoutScope(layout_map, global_layout_map);

  EnterScope();
  std::vector<BuilderArg> args;
  std::vector<PendingExternalBuffer> pending_external_buffers;
  int arg_index = 0;
  for (const tir::Var &p : f->params) {
    std::string arg_name = "%arg" + std::to_string(arg_index++);
    auto buffer_it = buffer_data_to_buffer_.find(p.get());
    if (buffer_it != buffer_data_to_buffer_.end()) {
      const tir::Buffer &buffer = buffer_it->second;
      SunMMIOType buf_ty = MapBufferType(buffer);
      args.push_back({arg_name, buf_ty});
      BindVar(p, SunMMIOValue{p.dtype(), arg_name, buf_ty});
      RegisterBuffer(buffer, true, arg_name);
      pending_external_buffers.push_back({buffer, arg_name, buf_ty});
    } else {
      SunMMIOType arg_ty = MapType(p.dtype());
      args.push_back({arg_name, arg_ty});
      BindVar(p, SunMMIOValue{p.dtype(), arg_name, arg_ty});
    }
  }

  const auto signal_counts = f->GetAttr<ffi::Map<ffi::String, Integer>>(
      tl::dist_transform::kDistSignalCountsAttr);
  // A data-only peer write needs the SuComm heap even with zero signals.
  bool uses_dist =
      !dist_destinations_.empty() ||
      (signal_counts &&
       std::any_of(signal_counts.value().begin(), signal_counts.value().end(),
                   [](const auto &count) { return count.second->value > 0; }));
  DataType heap_dtype = DataType::UInt(64);
  SunMMIOValue heap_ctrl{heap_dtype, "%sucomm_heap_ctrl", MapType(heap_dtype)};
  if (uses_dist) {
    args.push_back({heap_ctrl.value, heap_ctrl.type});
    // Global memory signals are a single host-owned group. The planner
    // already assigned each logical signal its index within this group.
    auto count = signal_counts ? signal_counts.value().Get("dram_memory")
                               : Optional<Integer>();
    if (count && count.value()->value > 0) {
      SunMMIOType type;
      type.kind = SunMMIOType::Kind::kDistSignal;
      type.dtype = DataType::Handle();
      type.signal_kind = "memory";
      type.memory_scope = "global";
      type.signal_count = count.value()->value;
      SunMMIOValue pool{type.dtype, "%dram_signals", type};
      args.push_back({pool.value, pool.type});
      dist_signals_.emplace("dram_memory", pool);
    }
  }
  builder_->BeginFunction(gvar->name_hint, args);
  BindDistResources(f);
  if (uses_dist) {
    builder_->DistInit(heap_ctrl);
  }
  BindDistCaptures();
  for (const PendingExternalBuffer &pending : pending_external_buffers) {
    BindExternalBufferLayout(pending);
  }
  // A larger backing panel can be declared later or in a sibling block.
  // Emit each static root at function entry so it dominates all logical views.
  reuse_roots_.clear();
  for (const auto *op : reuse_backings) {
    auto id =
        Downcast<Integer>(op->annotations.at(tl::attr::kSunmmioReuseGroupId))
            .IntValue();
    auto bank =
        Downcast<String>(op->annotations.at(tl::attr::kSunmmioAllocPingPong));
    const auto &buffer = buffer_data_to_buffer_.at(op->buffer_var.get());
    auto storage =
        builder_->Alloc(NewValueName(), MapBufferType(buffer), {},
                        buffer.scope(), buffer->dtype, std::string(bank));
    bool inserted = reuse_roots_.emplace(id, std::move(storage)).second;
    ICHECK(inserted) << "Multiple backing allocations for SRAM reuse group "
                     << id;
  }
  VisitStmtTracked(f->body);
  builder_->EmitReturn();
  builder_->EndFunction();
  ExitScope();
  builder_->PopLayoutScope();
  ClearDistFunctionState();
}

std::string CodeGenTileLangSunMMIO::Finish() {
  if (!initialized_) {
    Init();
  }
  ICHECK(builder_) << "CodeGenTileLangSunMMIO builder is not initialized";
  WriteCoverageReport();
  CheckCoverageOrFail();
  builder_->EndModule();
  std::string out = builder_->Finish();
  initialized_ = false;
  return out;
}

std::string CodeGenTileLangSunMMIO::NewValueName() {
  return "%v" + std::to_string(ssa_counter_++);
}

SunMMIOType CodeGenTileLangSunMMIO::MapType(tvm::DataType dtype) const {
  dtype = CanonicalizeSuvmDType(dtype);
  if (dtype.lanes() > 1) {
    return SunMMIOType{
        SunMMIOType::Kind::kVector, dtype.with_lanes(1), dtype.lanes(), {}};
  }
  if (dtype.is_handle()) {
    return SunMMIOType{SunMMIOType::Kind::kHandle, dtype, 1, {}};
  }
  if (dtype.is_void()) {
    return SunMMIOType{SunMMIOType::Kind::kUnknown, dtype, 1, {}};
  }
  return SunMMIOType{SunMMIOType::Kind::kScalar, dtype, 1, {}};
}

std::string
CodeGenTileLangSunMMIO::MapStorageScope(const std::string &scope) const {
  if (scope.empty()) {
    return "global";
  }
  std::string out = scope;
  std::replace(out.begin(), out.end(), '.', '_');
  return out;
}

SunMMIOType
CodeGenTileLangSunMMIO::MapBufferType(const tir::Buffer &buffer) const {
  std::vector<PrimExpr> shape;
  shape.reserve(buffer->shape.size());
  for (const PrimExpr &dim : buffer->shape) {
    shape.push_back(dim);
  }
  SunMMIOType type;
  type.kind = SunMMIOType::Kind::kMemTensor;
  type.dtype = buffer->dtype.with_lanes(1);
  type.shape = std::move(shape);
  type.memory_scope = buffer.scope();
  type.byte_offset = 0;
  type.peer_writable = dist_destinations_.count(buffer->data.get()) != 0;
  if (builder_) {
    builder_->ApplyLayoutToType(buffer, &type);
  }
  return type;
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::SeqStmtNode *op) {
  auto *outer = std::exchange(enclosing_sequence_, op);
  for (const Stmt &stmt : op->seq) {
    VisitStmtTracked(stmt);
  }
  enclosing_sequence_ = outer;
}

SunMMIOValue CodeGenTileLangSunMMIO::EmitConstIndex(int64_t v) {
  return builder_->ConstantInt(
      NewValueName(), v,
      SunMMIOType{SunMMIOType::Kind::kIndex, DataType::Int(32), 1, {}},
      DataType::Int(32));
}

SunMMIOValue CodeGenTileLangSunMMIO::EnsureIndex(const SunMMIOValue &v) {
  if (v.type.kind == SunMMIOType::Kind::kIndex) {
    return v;
  }
  // index_cast sign-extends narrow integers. Preserve unsigned values before
  // converting to the target's 64-bit index type.
  SunMMIOValue source = v;
  if ((v.dtype.is_uint() || v.dtype.is_bool()) && v.dtype.bits() < 64) {
    source = EmitCast(v, DataType::UInt(64));
  }
  return builder_->Cast(
      NewValueName(), source,
      SunMMIOType{SunMMIOType::Kind::kIndex, DataType::Int(32), 1, {}},
      DataType::Int(32));
}

SunMMIOValue CodeGenTileLangSunMMIO::EnsureType(const SunMMIOValue &v,
                                                const SunMMIOType &target_type,
                                                DataType dtype) {
  if (v.type.kind == target_type.kind && v.type.dtype == target_type.dtype &&
      v.type.lanes == target_type.lanes && SameTypeShape(v.type, target_type)) {
    return v;
  }
  return builder_->Cast(NewValueName(), v, target_type, dtype);
}

ArithmeticFlavor
CodeGenTileLangSunMMIO::GetArithmeticFlavor(DataType dtype) const {
  if (dtype.is_float() || dtype.is_bfloat16()) {
    return ArithmeticFlavor::kFloat;
  }
  if (dtype.is_uint()) {
    return ArithmeticFlavor::kUnsignedInt;
  }
  if (dtype.is_bool()) {
    return ArithmeticFlavor::kBool;
  }
  return ArithmeticFlavor::kSignedInt;
}

CompareDomain CodeGenTileLangSunMMIO::GetCompareDomain(DataType dtype) const {
  if (dtype.is_float() || dtype.is_bfloat16()) {
    return CompareDomain::kFloat;
  }
  if (dtype.is_uint()) {
    return CompareDomain::kUnsignedInt;
  }
  if (dtype.is_bool()) {
    return CompareDomain::kBool;
  }
  return CompareDomain::kSignedInt;
}

SunMMIOValue CodeGenTileLangSunMMIO::BindVar(const tir::Var &var,
                                             const SunMMIOValue &value) {
  var_table_[var.get()] = value;
  scoped_vars_.push_back(var.get());
  return value;
}

const SunMMIOValue &
CodeGenTileLangSunMMIO::LookupVar(const tir::VarNode *var) const {
  ICHECK(var != nullptr);
  auto it = var_table_.find(var);
  if (it != var_table_.end()) {
    return it->second;
  }
  LOG(FATAL) << "CodeGenTileLangSunMMIO: unbound TIR var `" << var->name_hint
             << "` reached SunMMIO codegen without a parameter, loop, let, "
                "allocation, or thread binding";
  TVM_FFI_UNREACHABLE();
}

const SunMMIOValue &
CodeGenTileLangSunMMIO::LookupLocalVar(const tir::VarNode *var) const {
  ICHECK(var != nullptr);
  auto it = local_var_table_.find(var);
  ICHECK(it != local_var_table_.end())
      << "CodeGenTileLangSunMMIO: unknown local.var buffer data "
      << var->name_hint;
  return it->second;
}

SunMMIOValue CodeGenTileLangSunMMIO::MaterializeDynamicLayoutExpr(
    const tvm::PrimExpr &expr) {
  arith::Analyzer analyzer;
  PrimExpr simplified = analyzer.Simplify(expr);
  tir::PostOrderVisit(simplified, [&](const ObjectRef &node) {
    if (!node.defined()) {
      return;
    }
    if (const auto *var = node.as<VarNode>()) {
      ICHECK(var_table_.count(var))
          << "SunMMIO dynamic layout expression depends on unbound runtime "
             "variable "
          << var->name_hint << " in " << simplified;
      return;
    }
    ICHECK(!node.as<BufferLoadNode>() && !node.as<ProducerLoadNode>() &&
           !node.as<CallNode>() && !node.as<RampNode>() &&
           !node.as<BroadcastNode>() && !node.as<ShuffleNode>() &&
           !node.as<LetNode>())
        << "SunMMIO dynamic layout expression must be scalar arithmetic over "
           "runtime parameters, got unsupported node "
        << node->GetTypeKey() << " in " << simplified;
  });
  return EnsureIndex(EvalExpr(simplified));
}

std::vector<SunMMIOValue> CodeGenTileLangSunMMIO::CollectDynamicLayoutValues(
    const std::vector<PrimExpr> &exprs) {
  std::vector<SunMMIOValue> values;
  values.reserve(exprs.size());
  for (const PrimExpr &expr : exprs) {
    arith::Analyzer analyzer;
    PrimExpr simplified = analyzer.Simplify(expr);
    if (simplified.as<IntImmNode>()) {
      continue;
    }
    values.push_back(MaterializeDynamicLayoutExpr(simplified));
  }
  return values;
}

void CodeGenTileLangSunMMIO::BindExternalBufferLayout(
    const PendingExternalBuffer &pending) {
  std::vector<SunMMIOValue> dynamic_shapes =
      CollectDynamicLayoutValues(pending.type.layout_hshape);
  std::vector<SunMMIOValue> dynamic_strides =
      CollectDynamicLayoutValues(pending.type.layout_hstride);
  if (dynamic_shapes.empty() && dynamic_strides.empty()) {
    return;
  }

  SunMMIOValue source{pending.buffer->dtype, pending.handle, pending.type};
  std::string bound_handle = pending.handle + "_layout";
  SunMMIOValue bound = builder_->BindLayout(bound_handle, source,
                                            dynamic_shapes, dynamic_strides);

  var_table_[pending.buffer->data.get()] = bound;
  auto it = buffer_registry_.find(pending.buffer.get());
  ICHECK(it != buffer_registry_.end())
      << "Missing registered external buffer for dynamic layout binding: "
      << pending.buffer->name;
  it->second.handle = bound.value;
  it->second.buffer_type = bound.type;
}

void CodeGenTileLangSunMMIO::RegisterBuffer(const tir::Buffer &buffer,
                                            bool is_external,
                                            const std::string &handle_hint) {
  if (!buffer.defined()) {
    return;
  }
  if (IsSunmmioLocalVarBuffer(buffer)) {
    return;
  }
  if (buffer_registry_.count(buffer.get())) {
    return;
  }
  BufferBinding binding;
  binding.buffer = buffer;
  binding.scope = buffer.scope();
  binding.buffer_type = MapBufferType(buffer);
  binding.is_external = is_external;
  if (IsSunmmioReduceRegisterTempBuffer(buffer)) {
    buffer_registry_[buffer.get()] = std::move(binding);
    scoped_buffers_.push_back(buffer.get());
    return;
  }
  const SunMMIOValue *storage = nullptr;
  if (handle_hint.empty()) {
    storage = &LookupVar(buffer->data.get());
    binding.handle = storage->value;
  } else {
    binding.handle = handle_hint;
    auto it = var_table_.find(buffer->data.get());
    if (it != var_table_.end())
      storage = &it->second;
  }
  if (storage && storage->type.kind == SunMMIOType::Kind::kMemTensor) {
    // The Var identifies storage. Each DeclBuffer has its own coordinates.
    // Reusing a flat memtensor for a matrix silently loses the column index
    // during T.Tiles lowering. Keep the Var and other Buffer bindings intact.
    const auto root = buffer_data_to_buffer_.find(buffer->data.get());
    if (binding.scope == tl::kSunmmioScopeRSRAM &&
        root != buffer_data_to_buffer_.end() && !root->second.same_as(buffer) &&
        (!SameTypeShape(storage->type, binding.buffer_type) ||
         root->second->dtype != buffer->dtype ||
         !StructuralEqual()(root->second->elem_offset, buffer->elem_offset) ||
         !StructuralEqual()(root->second->strides, buffer->strides))) {
      const auto &source = root->second;
      auto source_layout = builder_->LookupLayout(source);
      auto declared_layout = builder_->LookupLayout(buffer);
      ICHECK(source_layout.defined() && declared_layout.defined() &&
             storage->type.memory_scope == binding.scope &&
             storage->type.byte_offset == 0 &&
             !tl::sunmmio::IsMXDType(buffer->dtype) &&
             tl::CanAdaptSunmmioAliasLayout(source, source_layout.value(),
                                            buffer) &&
             tl::IsSameLayout(declared_layout.value(),
                              tl::sunmmio::MakeRowMajor(buffer->shape)))
          << "RSRAM DeclBuffer must be a full dense view or a dense vector "
             "prefix of the same dtype at offset zero: "
          << source->name << " -> " << buffer->name;
      auto view = builder_->ReinterpretAtOrigin(NewValueName(), *storage,
                                                binding.buffer_type);
      binding.handle = view.value;
      binding.buffer_type = view.type;
    } else {
      binding.buffer_type = storage->type;
    }
  }
  buffer_registry_[buffer.get()] = std::move(binding);
  scoped_buffers_.push_back(buffer.get());
}

const BufferBinding &
CodeGenTileLangSunMMIO::LookupBuffer(const tir::Buffer &buffer) const {
  auto it = buffer_registry_.find(buffer.get());
  if (it == buffer_registry_.end()) {
    auto data_it = buffer_data_to_buffer_.find(buffer->data.get());
    ICHECK(data_it != buffer_data_to_buffer_.end())
        << "SunMMIO LookupBuffer: missing buffer registration for name="
        << buffer->name << ", buffer_ptr=" << buffer.get()
        << ", data_name=" << buffer->data->name_hint
        << ", data_ptr=" << buffer->data.get();
    auto fallback_it = buffer_registry_.find(data_it->second.get());
    ICHECK(fallback_it != buffer_registry_.end())
        << "SunMMIO LookupBuffer: fallback buffer for name=" << buffer->name
        << " is not registered; fallback_name=" << data_it->second->name
        << ", fallback_ptr=" << data_it->second.get();
    const auto &fallback = fallback_it->second;
    if (fallback.scope == tl::kSunmmioScopeRSRAM) {
      ICHECK(SameTypeShape(fallback.buffer_type, MapBufferType(buffer)) &&
             fallback.buffer->dtype == buffer->dtype)
          << "Declare rank-changing RSRAM views with T.decl_buffer: "
          << buffer->name;
    }
    return fallback;
  }
  return it->second;
}

void CodeGenTileLangSunMMIO::EmitAlloc(
    const tir::Buffer &buffer, const std::string &scope_hint,
    const ffi::Map<ffi::String, ffi::Any> &annotations) {
  std::vector<SunMMIOValue> dyn_extents;
  for (const PrimExpr &dim : buffer->shape) {
    MarkVisitedExprRoot(dim);
    if (!dim.as<IntImmNode>()) {
      dyn_extents.push_back(EnsureIndex(EvalExpr(dim)));
    }
  }

  SunMMIOType memtensor_type = MapBufferType(buffer);
  if (memtensor_type.memory_scope.empty()) {
    memtensor_type.memory_scope = scope_hint;
  }

  std::optional<std::string> ping_pong;
  auto ping_pong_it = annotations.find(tl::attr::kSunmmioAllocPingPong);
  if (ping_pong_it != annotations.end()) {
    ping_pong =
        static_cast<std::string>(Downcast<ffi::String>((*ping_pong_it).second));
  }

  SunMMIOValue alloc;
  if (auto group = annotations.Get(tl::attr::kSunmmioReuseGroupId)) {
    auto id = Downcast<Integer>(group.value()).IntValue();
    auto root = reuse_roots_.find(id);
    ICHECK(root != reuse_roots_.end())
        << "Missing backing allocation for SRAM reuse group " << id;
    alloc = builder_->ReinterpretAtOrigin(NewValueName(), root->second,
                                          memtensor_type);
  } else {
    alloc = builder_->Alloc(NewValueName(), memtensor_type, dyn_extents,
                            scope_hint, buffer->dtype, std::move(ping_pong));
  }
  BindVar(buffer->data, alloc);

  auto it = buffer_registry_.find(buffer.get());
  if (it != buffer_registry_.end()) {
    it->second.handle = alloc.value;
    it->second.buffer_type = alloc.type;
  }
}

void CodeGenTileLangSunMMIO::EmitLocalVarAlloc(const tir::AllocateNode *op,
                                               const tir::Buffer &buffer) {
  ICHECK(IsSunmmioLocalVarBuffer(buffer));
  ICHECK_EQ(op->ConstantAllocationSize(), 1)
      << "local.var allocation must be scalar-sized";

  PrimExpr init = tir::make_const(op->dtype, 0);
  auto init_it = op->annotations.find(tl::attr::kLocalVarInit);
  if (init_it != op->annotations.end()) {
    PrimExpr user_init = Downcast<PrimExpr>((*init_it).second);
    if (!user_init.dtype().is_void() && user_init.dtype() != op->dtype) {
      user_init = tir::Cast(op->dtype, user_init);
    }
    init = user_init;
  }

  DataType dtype = CanonicalizeSuvmDType(buffer->dtype);
  SunMMIOValue init_value = EnsureType(EvalExpr(init), MapType(dtype), dtype);
  // Distinct local allocations can share a TIR name_hint. Stores rebind this
  // alias, so each allocation needs its own identity for its entire lifetime.
  SunMMIOValue state = builder_->BindValueAlias(NewValueName(), init_value);
  local_var_table_[buffer->data.get()] = state;
  scoped_local_vars_.push_back(buffer->data.get());
}

SunMMIOValue
CodeGenTileLangSunMMIO::EmitLocalVarLoad(const tir::Buffer &buffer,
                                         const ffi::Array<PrimExpr> &indices) {
  ICHECK(IsSunmmioLocalVarBuffer(buffer));
  ICHECK_EQ(indices.size(), 1)
      << "local.var buffer loads must use exactly one scalar index";
  arith::Analyzer analyzer;
  PrimExpr index = analyzer.Simplify(indices[0]);
  const auto *index_imm = index.as<IntImmNode>();
  ICHECK(index_imm && index_imm->value == 0)
      << "local.var buffer loads only support index 0";
  MarkVisitedExprTree(indices[0]);
  // A load is a value at this program point, not the mutable alias itself.
  // Otherwise an immutable TIR Let can silently read a later loop iter_arg.
  return builder_->BindValueAlias(NewValueName(),
                                  LookupLocalVar(buffer->data.get()));
}

void CodeGenTileLangSunMMIO::EmitLocalVarStore(
    const tir::Buffer &buffer, const ffi::Array<PrimExpr> &indices,
    const SunMMIOValue &value) {
  ICHECK(IsSunmmioLocalVarBuffer(buffer));
  ICHECK_EQ(indices.size(), 1)
      << "local.var buffer stores must use exactly one scalar index";
  arith::Analyzer analyzer;
  PrimExpr index = analyzer.Simplify(indices[0]);
  const auto *index_imm = index.as<IntImmNode>();
  ICHECK(index_imm && index_imm->value == 0)
      << "local.var buffer stores only support index 0";
  MarkVisitedExprTree(indices[0]);

  const SunMMIOValue &current = LookupLocalVar(buffer->data.get());
  DataType dtype = CanonicalizeSuvmDType(buffer->dtype);
  SunMMIOValue casted = EnsureType(value, MapType(dtype), dtype);
  SunMMIOValue state = builder_->BindValueAlias(current.value, casted);
  local_var_table_[buffer->data.get()] = state;
}

std::vector<SunMMIOValue> CodeGenTileLangSunMMIO::CollectLocalVarLiveOutValues(
    const tir::Stmt &stmt) const {
  class Collector final : public tir::StmtVisitor {
  public:
    explicit Collector(const std::unordered_map<const tir::VarNode *,
                                                SunMMIOValue> &local_var_table)
        : local_var_table_(local_var_table) {}

    std::vector<SunMMIOValue> values;

  private:
    void VisitStmt_(const tir::BufferStoreNode *op) final {
      if (IsSunmmioLocalVarBuffer(op->buffer)) {
        const tir::VarNode *data = op->buffer->data.get();
        auto it = local_var_table_.find(data);
        if (it != local_var_table_.end() && seen_.insert(data).second) {
          values.push_back(it->second);
        }
      }
      tir::StmtVisitor::VisitStmt_(op);
    }

    const std::unordered_map<const tir::VarNode *, SunMMIOValue>
        &local_var_table_;
    std::unordered_set<const tir::VarNode *> seen_;
  };

  Collector collector(local_var_table_);
  collector(stmt);
  return std::move(collector.values);
}

static void
AppendUniqueLocalVarLiveOutValues(std::vector<SunMMIOValue> *dst,
                                  const std::vector<SunMMIOValue> &src) {
  std::unordered_set<std::string> seen;
  for (const SunMMIOValue &value : *dst) {
    seen.insert(value.value);
  }
  for (const SunMMIOValue &value : src) {
    if (seen.insert(value.value).second) {
      dst->push_back(value);
    }
  }
}

void CodeGenTileLangSunMMIO::EmitFor(const tir::ForNode *op) {
  std::vector<SunMMIOValue> local_live_out_values =
      CollectLocalVarLiveOutValues(op->body);

  DataType dtype = op->loop_var.dtype();
  SunMMIOValue min, upper, step, entry_min, entry_step;
  bool count_from_zero = dtype.bits() == 64;
  bool unit_counter =
      is_zero(op->min) && (!op->step || is_one(op->step.value()));
  bool restore_iv = count_from_zero && !unit_counter;
  if (count_from_zero) {
    PrimExpr raw_step = op->step.value_or(make_const(dtype, 1));
    arith::Analyzer analyzer;
    BindIntegerContext(&analyzer);
    tl::FiniteWidthInteger facts(&analyzer, 1, &dist_let_bindings_);
    auto extent_bound = facts.Analyze(op->extent);
    auto step_bound = facts.Analyze(raw_step);
    ICHECK(step_bound.valid && step_bound.range.lo > 0)
        << "SunMMIO 64-bit For requires a provably positive step";
    using Wide = tl::FiniteWidthInteger::Wide;
    Wide maximum_extent = std::max(Wide(0), extent_bound.range.hi);
    Wide maximum_count = maximum_extent / step_bound.range.lo +
                         (maximum_extent % step_bound.range.lo != 0);
    ICHECK(extent_bound.valid && maximum_count <= (Wide(1) << 63) - 1)
        << "SunMMIO 64-bit For trip count must fit a signed 64-bit index";

    if (unit_counter) {
      // The frontend (or an earlier pass) already supplied a trip count.
      // Validate representability above, then evaluate it exactly once.
      min = EmitConstIndex(0);
      upper = EnsureIndex(EvalExpr(op->extent));
      step = EmitConstIndex(1);
    } else {
      // Capture entry values before BeginFor rebinds mutable locals to
      // iter_args.
      entry_min = builder_->BindValueAlias(
          NewValueName(), EnsureType(EvalExpr(op->min), MapType(dtype), dtype));
      SunMMIOValue extent =
          EnsureType(EvalExpr(op->extent), MapType(dtype), dtype);
      entry_step = builder_->BindValueAlias(
          NewValueName(),
          EnsureType(EvalExpr(raw_step), MapType(dtype), dtype));
      auto zero =
          builder_->ConstantInt(NewValueName(), 0, MapType(dtype), dtype);
      auto flavor = GetArithmeticFlavor(dtype);
      if (dtype.is_int()) {
        extent = builder_->Binary(NewValueName(), BinaryOp::kMax, flavor,
                                  extent, zero, MapType(dtype), dtype);
      }
      // ceil(extent / step), without overflowing extent + step - 1.
      auto quotient =
          builder_->Binary(NewValueName(), BinaryOp::kDiv, flavor, extent,
                           entry_step, MapType(dtype), dtype);
      auto remainder =
          builder_->Binary(NewValueName(), BinaryOp::kMod, flavor, extent,
                           entry_step, MapType(dtype), dtype);
      auto extra = builder_->Compare(NewValueName(), CompareOp::kNE,
                                     GetCompareDomain(dtype), remainder, zero,
                                     MapType(dtype));
      auto count =
          builder_->Binary(NewValueName(), BinaryOp::kAdd, flavor, quotient,
                           EmitCast(extra, dtype), MapType(dtype), dtype);
      min = EmitConstIndex(0);
      upper = EnsureIndex(count);
      step = EmitConstIndex(1);
    }
  } else {
    min = EnsureIndex(EvalExpr(op->min));
    SunMMIOValue extent = EnsureIndex(EvalExpr(op->extent));
    step = op->step.has_value() ? EnsureIndex(EvalExpr(op->step.value()))
                                : EmitConstIndex(1);
    upper = builder_->Binary(
        NewValueName(), BinaryOp::kAdd, ArithmeticFlavor::kIndex, min, extent,
        SunMMIOType{SunMMIOType::Kind::kIndex, DataType::Int(32), 1, {}},
        DataType::Int(32));
  }
  std::string iv = NewValueName();
  AppendDistCaptureLiveOut(op, &local_live_out_values);
  PrepareDistFor(op, &local_live_out_values);
  builder_->BeginFor(iv, min, upper, step, op->annotations,
                     local_live_out_values);
  EnterScope();
  // The scf.for IV is an index; expressions in the body use the TIR dtype.
  SunMMIOValue index_iv{
      DataType::Int(64), iv,
      SunMMIOType{SunMMIOType::Kind::kIndex, DataType::Int(64), 1, {}}};
  SunMMIOValue logical_iv = EnsureType(index_iv, MapType(dtype), dtype);
  if (restore_iv) {
    auto offset = builder_->Binary(NewValueName(), BinaryOp::kMul,
                                   GetArithmeticFlavor(dtype), logical_iv,
                                   entry_step, MapType(dtype), dtype);
    logical_iv = builder_->Binary(NewValueName(), BinaryOp::kAdd,
                                  GetArithmeticFlavor(dtype), entry_min, offset,
                                  MapType(dtype), dtype);
  }
  BindVar(op->loop_var, logical_iv);
  VisitStmtTracked(op->body);
  ExitScope();
  YieldDistFor(op);
  builder_->EndFor();
  FinishDistFor(op);
}

void CodeGenTileLangSunMMIO::EmitIf(const tir::IfThenElseNode *op) {
  SunMMIOValue cond = EnsureType(
      EvalExpr(op->condition),
      SunMMIOType{SunMMIOType::Kind::kScalar, DataType::Bool(), 1, {}},
      DataType::Bool());
  std::vector<SunMMIOValue> local_live_out_values =
      CollectLocalVarLiveOutValues(op->then_case);
  if (op->else_case.defined()) {
    std::vector<SunMMIOValue> else_live_out_values =
        CollectLocalVarLiveOutValues(op->else_case.value());
    AppendUniqueLocalVarLiveOutValues(&local_live_out_values,
                                      else_live_out_values);
  }
  AppendDistCaptureLiveOut(op, &local_live_out_values);
  builder_->BeginIf(cond, local_live_out_values);
  size_t mark = integer_constraints_.size();
  integer_constraints_.push_back(op->condition);
  VisitStmtTracked(op->then_case);
  integer_constraints_.resize(mark);
  if (op->else_case.defined()) {
    builder_->BeginElse();
    integer_constraints_.push_back(Not(op->condition));
    VisitStmtTracked(op->else_case.value());
    integer_constraints_.resize(mark);
  }
  builder_->EndIf();
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::ForNode *op) {
  CoverageDomain saved_domain = coverage_domain_;
  if (op->annotations.count(tl::attr::kTileDomain)) {
    coverage_domain_ = CoverageDomain::kTiles;
  }
  MarkVisitedNodeType(op->GetTypeKey());
  if (TryLowerTilesScope(op) || TryLowerScalarTileReuse(op)) {
    coverage_domain_ = saved_domain;
    return;
  }
  EmitFor(op);
  coverage_domain_ = saved_domain;
}

bool CodeGenTileLangSunMMIO::TryLowerScalarTileReuse(const tir::ForNode *op) {
  if (!op->annotations.count(tl::attr::kScalarTileReuse)) {
    return false;
  }

  Stmt store_stmt = op->body;
  Stmt trailing_sync;
  if (const auto *seq = op->body.as<SeqStmtNode>()) {
    if (seq->seq.size() != 2) {
      return false;
    }
    store_stmt = seq->seq[0];
    trailing_sync = seq->seq[1];
    const auto *eval = trailing_sync.as<EvaluateNode>();
    const auto *call = eval ? eval->value.as<CallNode>() : nullptr;
    if (!call || !call->op.same_as(tl::sunmmio_sync()) ||
        call->args.size() != 1 ||
        !is_const_int(call->args[0],
                      tl::kSunmmioSyncVector | tl::kSunmmioSyncRsram)) {
      return false;
    }
  }
  const auto *store = store_stmt.as<BufferStoreNode>();
  auto update = tl::MatchScalarRowUpdate(op, store);
  if (!update) {
    return false;
  }
  const auto &[source, scale, scale_first, extent] = *update;
  DataType dtype = store->buffer->dtype;

  auto *suvm = dynamic_cast<SuvmSunmmioBuilder *>(builder_.get());
  if (!suvm) {
    return false;
  }
  const BufferBinding &dst = LookupBuffer(store->buffer);
  const BufferBinding &src = LookupBuffer(source->buffer);
  auto get_alloc = [&](const BufferBinding &binding) -> mlir::suvm::AllocOp {
    mlir::Value value = suvm->Context().LookupMLIRValue(binding.handle);
    return value ? value.getDefiningOp<mlir::suvm::AllocOp>() : nullptr;
  };
  auto dst_alloc = get_alloc(dst);
  auto src_alloc = get_alloc(src);
  if (!dst_alloc || !src_alloc || dst_alloc == src_alloc) {
    return false;
  }

  auto config = tl::GetSunmmioTileProcessorConfig(target_);
  auto dst_plan = tl::PlanSunmmioScalarTileAccess(
      store->buffer, store->indices, dtype,
      builder_->LookupLayout(store->buffer), config, nullptr);
  auto src_plan = tl::PlanSunmmioScalarTileAccess(
      source->buffer, source->indices, dtype,
      builder_->LookupLayout(source->buffer), config, nullptr);
  if (!dst_plan || !src_plan ||
      dst_plan->tiled_dims != std::vector<int64_t>{0, 1} ||
      dst_plan->tiled_dims != src_plan->tiled_dims ||
      dst_plan->tile_shape != src_plan->tile_shape) {
    return false;
  }
  const int64_t rows = dst_plan->tile_shape[0];
  const int64_t cols = dst_plan->tile_shape[1];
  if (rows <= 1 || extent % rows != 0 ||
      rows * cols * dtype.bits() != config.register_bits) {
    return false;
  }

  // The scalar planner uses row / rows and row % rows. The exact access
  // indices and zero-based loop above let us use the group and lane IVs.
  MarkVisitedExprTree(op->min);
  MarkVisitedExprTree(op->extent);
  if (op->step.defined()) {
    MarkVisitedExprTree(op->step.value());
  }
  MarkVisitedNodeType(store->GetTypeKey());
  MarkVisitedExprTree(store->value);
  for (const PrimExpr &index : store->indices) {
    MarkVisitedExprTree(index);
  }

  // The group and lane loops supply the row. Split each column using the
  // same fixed-width index semantics as a scalar tile pick or set.
  auto [dst_partitions, dst_lanes] =
      EmitScalarTileIndices({store->indices[1]}, {0}, {cols});
  auto [src_partitions, src_lanes] =
      EmitScalarTileIndices({source->indices[1]}, {0}, {cols});
  const auto scalar_type = MakeScalarType(dtype);
  SunMMIOValue factor;
  if (scale.defined()) {
    factor = EnsureType(EvalExpr(scale), scalar_type, dtype);
  }

  const auto zero = EmitConstIndex(0);
  const auto one = EmitConstIndex(1);
  const auto index_type = zero.type;
  const auto group_bound = EmitConstIndex(extent / rows);
  const auto lane_bound = EmitConstIndex(rows);
  const SunMMIOValue group{zero.dtype, NewValueName(), index_type};
  const SunMMIOValue lane{zero.dtype, NewValueName(), index_type};
  const auto &tile_shape = dst_plan->tile_shape;
  const auto view_type =
      MakeTileTypeForShape(dtype, tile_shape, SunMMIOType::Kind::kTileView);
  const auto tile_type =
      MakeTileTypeForShape(dtype, tile_shape, SunMMIOType::Kind::kTile);

  builder_->BeginFor(group.value, zero, group_bound, one, {}, {});
  auto make_view = [&](const BufferBinding &binding,
                       const SunMMIOValue &partition) {
    SunMMIOValue memtensor{dtype, binding.handle, binding.buffer_type};
    return builder_->GetPartitionedTileView(
        NewValueName(), memtensor, {group, partition}, dst_plan->tiled_dims,
        view_type, dtype);
  };
  auto dst_view = make_view(dst, dst_partitions[0]);
  auto src_view = make_view(src, src_partitions[0]);
  auto dst_tile = builder_->TileLoad(NewValueName(), dst_view, tile_type,
                                     std::nullopt, std::nullopt, dtype);
  auto src_tile = builder_->TileLoad(NewValueName(), src_view, tile_type,
                                     std::nullopt, std::nullopt, dtype);
  builder_->BeginFor(lane.value, zero, lane_bound, one, {}, {dst_tile});
  auto dst_value = builder_->TilePick(NewValueName(), dst_tile,
                                      {lane, dst_lanes[0]}, scalar_type, dtype);
  auto src_value = builder_->TilePick(NewValueName(), src_tile,
                                      {lane, src_lanes[0]}, scalar_type, dtype);
  const auto flavor = GetArithmeticFlavor(dtype);
  if (scale.defined()) {
    src_value =
        builder_->Binary(NewValueName(), BinaryOp::kMul, flavor,
                         scale_first ? factor : src_value,
                         scale_first ? src_value : factor, scalar_type, dtype);
  }
  auto sum = builder_->Binary(NewValueName(), BinaryOp::kAdd, flavor, dst_value,
                              src_value, scalar_type, dtype);
  auto updated = builder_->TileSet(NewValueName(), sum, dst_tile,
                                   {lane, dst_lanes[0]}, tile_type, dtype);
  builder_->BindValueAlias(dst_tile.value, updated);
  builder_->EndFor();
  builder_->TileStore(dst_tile, dst_view, std::nullopt);
  if (trailing_sync.defined()) {
    // Each row used to write RSRAM. Only the group store needs that wait now.
    MarkVisitedNodeType(op->body->GetTypeKey());
    VisitStmtTracked(trailing_sync);
  }
  builder_->EndFor();
  return true;
}

void CodeGenTileLangSunMMIO::EmitWhile(const tir::WhileNode *op) {
  std::vector<SunMMIOValue> local_live_out_values =
      CollectLocalVarLiveOutValues(op->body);
  AppendDistCaptureLiveOut(op, &local_live_out_values);
  builder_->BeginWhile(local_live_out_values);
  SunMMIOValue cond = EnsureType(
      EvalExpr(op->condition),
      SunMMIOType{SunMMIOType::Kind::kScalar, DataType::Bool(), 1, {}},
      DataType::Bool());
  builder_->BeginWhileBody(cond);
  EnterScope();
  VisitStmtTracked(op->body);
  ExitScope();
  builder_->EndWhile();
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::LetStmtNode *op) {
  if (tl::IsMXFieldHandle(op->value)) {
    MarkVisitedExprTree(op->value);
    auto call = Downcast<tir::Call>(op->value);
    auto parent = Downcast<tir::Buffer>(call->annotations.at(tl::kMXParent));
    auto key = parent->data.get();
    bool created = !mx_fields_.count(key);
    if (created) {
      DataType data_dtype = parent->dtype.bits() == 8
                                ? DataType::Float8E4M3FN()
                                : DataType::Float4E2M1FN();
      mx_fields_[key] =
          builder_->MXUnpack(NewValueName(), NewValueName(), LookupVar(key),
                             DataType::Float8E8M0FNU(), data_dtype);
    }
    int field = Downcast<IntImm>(call->args[1])->value;
    SunMMIOValue value =
        field == 0 ? mx_fields_.at(key).second : mx_fields_.at(key).first;
    ICHECK_EQ(
        value.type.byte_offset,
        Downcast<Integer>(call->annotations.at(tl::kMXFieldOffset)).IntValue())
        << "MX field byte offset disagrees with SUVM unpack";
    auto it = buffer_data_to_buffer_.find(op->var.get());
    if (it != buffer_data_to_buffer_.end()) {
      SunMMIOType expected = MapBufferType(it->second);
      ICHECK(expected.dtype == value.type.dtype &&
             expected.layout_dim_levels == value.type.layout_dim_levels);
      auto equal = [](const std::vector<PrimExpr> &a,
                      const std::vector<PrimExpr> &b) {
        if (a.size() != b.size())
          return false;
        arith::Analyzer analyzer;
        for (size_t i = 0; i < a.size(); ++i)
          if (!analyzer.CanProveEqual(a[i], b[i]))
            return false;
        return true;
      };
      ICHECK(equal(expected.shape, value.type.shape) &&
             equal(expected.layout_hshape, value.type.layout_hshape) &&
             equal(expected.layout_hstride, value.type.layout_hstride))
          << "MX field descriptor disagrees with SUVM unpack";
    }
    EnterScope();
    BindVar(op->var, value);
    VisitStmtTracked(op->body);
    ExitScope();
    if (created)
      mx_fields_.erase(key);
    return;
  }
  SunMMIOValue value = EvalExpr(op->value);
  EnterScope();
  BindVar(op->var, value);
  VisitStmtTracked(op->body);
  ExitScope();
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::AttrStmtNode *op) {
  if (op->attr_key == tir::attr::thread_extent) {
    IterVar iv = Downcast<IterVar>(op->node);
    if (iv->thread_tag == "blockIdx.x") {
      EnterScope();
      BindVar(iv->var, builder_->GetCoreId(NewValueName(), iv->var.dtype()));
      // A core ID is local to its mesh. Bound it in this scope so the
      // finite-width proof can rule out wraparound in row * panel_width.
      const auto mesh = tl::GetSunmmioMeshConfig(target_);
      size_t mark = integer_constraints_.size();
      integer_constraints_.push_back(iv->var >= 0);
      integer_constraints_.push_back(iv->var < mesh.nrow * mesh.ncol);
      VisitStmtTracked(op->body);
      integer_constraints_.resize(mark);
      ExitScope();
    } else {
      VisitStmtTracked(op->body);
    }
    return;
  }
  ScopedAttr attr{op->node, op->attr_key, EvalExpr(op->value)};
  attr_stack_.push_back(attr);
  VisitStmtTracked(op->body);
  attr_stack_.pop_back();
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::IfThenElseNode *op) {
  EmitIf(op);
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::WhileNode *op) {
  EmitWhile(op);
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::AllocateNode *op) {
  EnterScope();
  auto buffer_it = buffer_data_to_buffer_.find(op->buffer_var.get());
  if (buffer_it != buffer_data_to_buffer_.end()) {
    const tir::Buffer &buffer = buffer_it->second;
    if (IsSunmmioLocalVarBuffer(buffer)) {
      EmitLocalVarAlloc(op, buffer);
    } else if (IsSunmmioReduceRegisterTempBuffer(buffer)) {
      // TIR materializes reduce intermediates as alloc_buffer so the algorithm
      // can be expressed with BufferLoad/Store.  On SunMMIO these values live
      // in vector-core tile registers and are lowered inside the Tiles scope as
      // SSA tiles, not as rsram memtensors.
    } else {
      std::string scope = GetAllocateStorageScope(op->buffer_var);
      EmitAlloc(buffer_it->second, scope, op->annotations);
    }
  } else {
    LOG(FATAL) << "SunMMIO SUVM allocate cannot find buffer for variable "
               << op->buffer_var->name_hint;
    TVM_FFI_UNREACHABLE();
  }
  VisitStmtTracked(op->body);
  ExitScope();
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::AllocateConstNode *op) {
  UnsupportedStmt(
      op, "AllocateConstNode should be lowered/eliminated before SunMMIO "
          "codegen");
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::DeclBufferNode *op) {
  EnterScope();
  if (!IsSunmmioLocalVarBuffer(op->buffer) &&
      !IsSunmmioReduceRegisterTempBuffer(op->buffer)) {
    auto data_it = var_table_.find(op->buffer->data.get());
    RegisterBuffer(op->buffer, false,
                   data_it != var_table_.end() ? data_it->second.value
                                               : NewValueName());
  }
  VisitStmtTracked(op->body);
  ExitScope();
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::BufferStoreNode *op) {
  if (IsSunmmioLocalVarBuffer(op->buffer)) {
    EmitLocalVarStore(op->buffer, op->indices, EvalExpr(op->value));
    return;
  }
  if (op->predicate.defined()) {
    SunMMIOType bool_ty{SunMMIOType::Kind::kScalar, DataType::Bool(), 1, {}};
    SunMMIOValue cond =
        EnsureType(EvalExpr(op->predicate.value()), bool_ty, DataType::Bool());
    builder_->BeginIf(cond, std::vector<SunMMIOValue>{});
    EmitScalarTileSet(op);
    builder_->EndIf();
    return;
  }
  EmitScalarTileSet(op);
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::BufferRealizeNode *op) {
  UnsupportedStmt(
      op, "BufferRealizeNode should be lowered into a concrete view/alias "
          "representation before SunMMIO codegen");
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::AssertStmtNode *op) {
  // A symbolic mesh step can become a positive constant after lowering.
  // Only a literal true assertion can be elided without runtime support.
  if (is_one(op->condition) && op->message.as<tir::StringImmNode>()) {
    MarkVisitedExprTree(op->condition);
    MarkVisitedExprTree(op->message);
    VisitStmtTracked(op->body);
    return;
  }
  if (!is_dist_kernel_) {
    UnsupportedStmt(
        op, "NPU-IR SUVM kernel input does not support runtime assertions");
  }
  SunMMIOValue cond = EnsureType(
      EvalExpr(op->condition),
      SunMMIOType{SunMMIOType::Kind::kScalar, DataType::Bool(), 1, {}},
      DataType::Bool());
  SunMMIOValue msg = EvalExpr(op->message);
  std::string text = msg.value.empty() ? "\"assertion failed\"" : msg.value;
  builder_->CheckCondition(cond, text);
  integer_constraints_.push_back(op->condition);
  VisitStmtTracked(op->body);
  integer_constraints_.pop_back();
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::EvaluateNode *op) {
  if (const auto *call = op->value.as<tir::CallNode>()) {
    if (call->op.same_as(tir::builtin::ret())) {
      MarkVisitedExprRoot(op->value);
      ICHECK_EQ(call->args.size(), 1) << "tir.ret expects one argument";
      const auto *imm = call->args[0].as<tir::IntImmNode>();
      ICHECK(imm && imm->value == 0)
          << "SunMMIO device kernel only supports T.ret(0)";
      MarkVisitedNodeType(imm->GetTypeKey());
      return;
    }
  }
  (void)EvalExpr(op->value);
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::BlockNode *op) {
  auto traverse_range = [this](const Range &range) {
    (void)EvalExpr(range->min);
    (void)EvalExpr(range->extent);
  };
  auto traverse_buffer_region = [&traverse_range](const BufferRegion &region) {
    for (const Range &r : region->region) {
      traverse_range(r);
    }
  };
  auto traverse_annotation_obj = [this](const ffi::Any &value,
                                        const auto &self_ref) -> void {
    if (auto maybe_expr = value.as<PrimExpr>()) {
      (void)EvalExpr(maybe_expr.value());
      return;
    }
    if (auto maybe_arr_expr = value.as<ffi::Array<PrimExpr>>()) {
      for (const PrimExpr &item : maybe_arr_expr.value()) {
        (void)EvalExpr(item);
      }
      return;
    }
    if (auto maybe_arr_any = value.as<ffi::Array<ffi::Any>>()) {
      for (const ffi::Any &item : maybe_arr_any.value()) {
        self_ref(item, self_ref);
      }
      return;
    }
    if (auto maybe_map_expr = value.as<ffi::Map<ffi::String, PrimExpr>>()) {
      for (const auto &kv : maybe_map_expr.value()) {
        (void)EvalExpr(kv.second);
      }
      return;
    }
    if (auto maybe_map_any = value.as<ffi::Map<ffi::String, ffi::Any>>()) {
      for (const auto &kv : maybe_map_any.value()) {
        self_ref(kv.second, self_ref);
      }
      return;
    }
    if (auto maybe_map_any_any = value.as<ffi::Map<ffi::Any, ffi::Any>>()) {
      for (const auto &kv : maybe_map_any_any.value()) {
        self_ref(kv.first, self_ref);
        self_ref(kv.second, self_ref);
      }
      return;
    }
  };

  EnterScope();
  for (const IterVar &iv : op->iter_vars) {
    if (!var_table_.count(iv->var.get())) {
      LOG(FATAL) << "CodeGenTileLangSunMMIO: unbound block iter var `"
                 << iv->var->name_hint
                 << "` reached SunMMIO codegen without a BlockRealize binding";
      TVM_FFI_UNREACHABLE();
    }
  }
  for (const Buffer &alloc : op->alloc_buffers) {
    RegisterBuffer(alloc, false);
  }
  for (const MatchBufferRegion &match : op->match_buffers) {
    if (match->source.defined()) {
      RegisterBuffer(match->source->buffer, false);
      traverse_buffer_region(match->source);
    }
    if (!buffer_registry_.count(match->buffer.get())) {
      if (match->source.defined() &&
          buffer_registry_.count(match->source->buffer.get())) {
        const BufferBinding &src = LookupBuffer(match->source->buffer);
        RegisterBuffer(match->buffer, false, src.handle);
      } else {
        RegisterBuffer(match->buffer, false, NewValueName());
      }
    }
  }
  for (const BufferRegion &r : op->reads) {
    RegisterBuffer(r->buffer, false);
    traverse_buffer_region(r);
  }
  for (const BufferRegion &r : op->writes) {
    RegisterBuffer(r->buffer, false);
    traverse_buffer_region(r);
  }
  for (const auto &kv : op->annotations) {
    traverse_annotation_obj(kv.second, traverse_annotation_obj);
  }
  if (op->init.defined()) {
    VisitStmtTracked(op->init.value());
  }
  VisitStmtTracked(op->body);
  ExitScope();
}

void CodeGenTileLangSunMMIO::VisitStmt_(const tir::BlockRealizeNode *op) {
  UnsupportedStmt(
      op, "BlockRealizeNode should be eliminated by LowerOpaqueBlock before "
          "SunMMIO codegen");
}

void CodeGenTileLangSunMMIO::VisitStmtDefault_(const Object *op) {
  UnsupportedStmt(op, "No direct MLIR lowering handler implemented.");
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::VarNode *op) {
  return LookupVar(op);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::SizeVarNode *op) {
  return LookupVar(op);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::IntImmNode *op) {
  DataType dtype = CanonicalizeSuvmDType(op->dtype);
  SunMMIOType ty = MapType(dtype);
  return builder_->ConstantInt(NewValueName(), op->value, ty, dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::FloatImmNode *op) {
  std::ostringstream os;
  os << op->value;
  DataType dtype = CanonicalizeSuvmDType(op->dtype);
  SunMMIOType ty = MapType(dtype);
  return builder_->ConstantFloat(NewValueName(), os.str(), ty, dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::StringImmNode *op) {
  DataType dtype = CanonicalizeSuvmDType(op->dtype);
  return SunMMIOValue{dtype, "\"" + static_cast<std::string>(op->value) + "\"",
                      SunMMIOType{SunMMIOType::Kind::kUnknown, dtype, 1, {}}};
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::CastNode *op) {
  return EmitCast(EvalExpr(op->value), op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::CallNode *op) {
  return EmitCall(op);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::AddNode *op) {
  return EmitBinary("add", op->a, op->b, op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::SubNode *op) {
  return EmitBinary("sub", op->a, op->b, op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::MulNode *op) {
  return EmitBinary("mul", op->a, op->b, op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::DivNode *op) {
  return EmitBinary("div", op->a, op->b, op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::ModNode *op) {
  return EmitBinary("mod", op->a, op->b, op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::FloorDivNode *op) {
  return EmitBinary("floordiv", op->a, op->b, op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::FloorModNode *op) {
  return EmitBinary("floormod", op->a, op->b, op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::MinNode *op) {
  return EmitBinary("min", op->a, op->b, op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::MaxNode *op) {
  return EmitBinary("max", op->a, op->b, op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::EQNode *op) {
  return EmitCmp("eq", op->a, op->b);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::NENode *op) {
  return EmitCmp("ne", op->a, op->b);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::LTNode *op) {
  return EmitCmp("lt", op->a, op->b);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::LENode *op) {
  return EmitCmp("le", op->a, op->b);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::GTNode *op) {
  return EmitCmp("gt", op->a, op->b);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::GENode *op) {
  return EmitCmp("ge", op->a, op->b);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::AndNode *op) {
  return EmitBinary("and", op->a, op->b, op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::OrNode *op) {
  return EmitBinary("or", op->a, op->b, op->dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::NotNode *op) {
  SunMMIOType bool_ty{SunMMIOType::Kind::kScalar, DataType::Bool(), 1, {}};
  SunMMIOValue v = EnsureType(EvalExpr(op->a), bool_ty, DataType::Bool());
  SunMMIOValue one =
      builder_->ConstantInt(NewValueName(), 1, bool_ty, DataType::Bool());
  return builder_->Binary(NewValueName(), BinaryOp::kXor,
                          ArithmeticFlavor::kBool, v, one, bool_ty,
                          DataType::Bool());
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::SelectNode *op) {
  SunMMIOType bool_ty{SunMMIOType::Kind::kScalar, DataType::Bool(), 1, {}};
  SunMMIOValue cond =
      EnsureType(EvalExpr(op->condition), bool_ty, DataType::Bool());
  SunMMIOValue tv = EvalExpr(op->true_value);
  SunMMIOValue fv = EvalExpr(op->false_value);
  fv = EnsureType(fv, tv.type, tv.dtype);
  DataType dtype = CanonicalizeSuvmDType(op->dtype);
  return builder_->Select(NewValueName(), cond, tv, fv, tv.type, dtype);
}

SunMMIOValue
CodeGenTileLangSunMMIO::EmitLoad(const tir::Buffer &buffer,
                                 const ffi::Array<PrimExpr> &indices) {
  if (IsSunmmioLocalVarBuffer(buffer)) {
    return EmitLocalVarLoad(buffer, indices);
  }
  const BufferBinding &binding = LookupBuffer(buffer);
  std::vector<SunMMIOValue> idx_vals;
  for (const PrimExpr &idx : indices) {
    idx_vals.push_back(EnsureIndex(EvalExpr(idx)));
  }
  DataType dtype = CanonicalizeSuvmDType(buffer->dtype);
  return builder_->Load(NewValueName(), binding.handle, idx_vals,
                        binding.buffer_type, dtype, MapType(dtype));
}

std::pair<std::vector<SunMMIOValue>, std::vector<SunMMIOValue>>
CodeGenTileLangSunMMIO::EmitScalarTileIndices(
    const ffi::Array<PrimExpr> &indices, const std::vector<int64_t> &dims,
    const std::vector<int64_t> &shape) {
  std::vector<SunMMIOValue> partitions, lanes(dims.size());
  for (size_t dim = 0; dim < indices.size(); ++dim) {
    // Evaluate the original index before widening; a narrowing cast is part of
    // its runtime value. Partition and lane consume this same SSA value.
    auto value = EvalExpr(indices[dim]);
    auto found = std::find(dims.begin(), dims.end(), dim);
    if (found == dims.end()) {
      partitions.push_back(EnsureIndex(value));
      continue;
    }
    size_t axis = found - dims.begin();
    if (auto literal = tl::FiniteWidthInteger::Literal(indices[dim]);
        literal && *literal >= 0 && *literal <= INT64_MAX) {
      partitions.push_back(
          EmitConstIndex(static_cast<int64_t>(*literal / shape[axis])));
      lanes[axis] =
          EmitConstIndex(static_cast<int64_t>(*literal % shape[axis]));
      continue;
    }
    auto dtype = value.dtype.is_uint() ? DataType::UInt(64) : DataType::Int(64);
    value = EmitCast(value, dtype);
    auto width = builder_->ConstantInt(NewValueName(), shape[axis],
                                       MapType(dtype), dtype);
    auto flavor = GetArithmeticFlavor(dtype);
    auto q = builder_->Binary(NewValueName(), BinaryOp::kDiv, flavor, value,
                              width, MapType(dtype), dtype);
    auto r = builder_->Binary(NewValueName(), BinaryOp::kMod, flavor, value,
                              width, MapType(dtype), dtype);
    if (dtype.is_int()) {
      auto zero =
          builder_->ConstantInt(NewValueName(), 0, MapType(dtype), dtype);
      auto negative =
          builder_->Compare(NewValueName(), CompareOp::kLT,
                            CompareDomain::kSignedInt, r, zero, MapType(dtype));
      auto one =
          builder_->ConstantInt(NewValueName(), 1, MapType(dtype), dtype);
      auto adjust = builder_->Select(NewValueName(), negative, one, zero,
                                     MapType(dtype), dtype);
      q = builder_->Binary(NewValueName(), BinaryOp::kSub, flavor, q, adjust,
                           MapType(dtype), dtype);
      auto correction = builder_->Select(NewValueName(), negative, width, zero,
                                         MapType(dtype), dtype);
      r = builder_->Binary(NewValueName(), BinaryOp::kAdd, flavor, r,
                           correction, MapType(dtype), dtype);
    }
    partitions.push_back(EnsureIndex(q));
    lanes[axis] = EnsureIndex(r);
  }
  return {partitions, lanes};
}

SunMMIOValue
CodeGenTileLangSunMMIO::EmitScalarTilePick(const tir::BufferLoadNode *op) {
  const tir::Buffer &buffer = op->buffer;
  const ffi::Array<PrimExpr> &indices = op->indices;
  const std::string scope = buffer.scope();
  DataType dtype = CanonicalizeSuvmDType(buffer->dtype).with_lanes(1);
  auto layout = builder_->LookupLayout(buffer);
  auto describe = [&]() {
    return DescribeScalarTileAccess(buffer, indices, dtype, layout);
  };

  if (op->predicate.defined()) {
    UnsupportedExpr(op,
                    "Sunmmio scalar BufferLoad with predicate is not supported "
                    "yet; use an explicit if_then_else or guard the scalar "
                    "access in control flow before codegen. " +
                        describe());
  }
  if (IsSunmmioAsramScope(scope) || IsSunmmioWsramScope(scope)) {
    UnsupportedExpr(
        op, "Sunmmio scalar BufferLoad cannot read from ASRAM/WSRAM; stage "
            "readable side data through RSRAM first. " +
                describe());
  }
  if (!IsSunmmioRsramScope(scope)) {
    UnsupportedExpr(
        op, "Sunmmio scalar BufferLoad from DRAM/global must be legalized by "
            "staging through RSRAM before codegen. " +
                describe());
  }

  const BufferBinding &binding = LookupBuffer(buffer);
  if (!SupportsSuvmTilePickDType(dtype)) {
    UnsupportedExpr(op, "Sunmmio scalar BufferLoad tile.pick supports only "
                        "i16/ui16/i32/ui32/bf16/f32. " +
                            describe());
  }
  if (indices.empty()) {
    UnsupportedExpr(op, "Sunmmio RSRAM scalar BufferLoad tile.pick currently "
                        "requires a rank >= 1 RSRAM buffer. " +
                            describe());
  }

  const tl::SunmmioTileProcessorConfig tile_processor_config =
      tl::GetSunmmioTileProcessorConfig(target_);
  std::string plan_failure;
  std::optional<tl::SunmmioScalarTileAccessPlan> plan;
  if (flat_scalar_buffers_.count(buffer->data.get())) {
    int64_t block = tl::GetSunmmioRsramAlignmentElems(
        tile_processor_config.rsram_align_bytes, dtype);
    plan = tl::SunmmioScalarTileAccessPlan{{block}, {0}};
  } else {
    plan = tl::PlanSunmmioScalarTileAccess(
        buffer, indices, dtype, layout, tile_processor_config, &plan_failure);
  }
  if (!plan.has_value()) {
    UnsupportedExpr(op, "Sunmmio scalar BufferLoad cannot infer a legal "
                        "tile.pick view: " +
                            plan_failure + ". " + describe());
  }
  for (int dim : plan->tiled_dims) {
    MarkVisitedExprTree(indices[dim]);
  }

  auto [partition_indices, local_indices] =
      EmitScalarTileIndices(indices, plan->tiled_dims, plan->tile_shape);

  SunMMIOValue memtensor{dtype, binding.handle, binding.buffer_type};
  SunMMIOType tile_view_type = MakeTileTypeForShape(
      dtype, plan->tile_shape, SunMMIOType::Kind::kTileView);
  SunMMIOValue tile_view = builder_->GetPartitionedTileView(
      NewValueName(), memtensor, partition_indices, plan->tiled_dims,
      tile_view_type, dtype);
  SunMMIOType tile_type =
      MakeTileTypeForShape(dtype, plan->tile_shape, SunMMIOType::Kind::kTile);
  SunMMIOValue tile = builder_->TileLoad(NewValueName(), tile_view, tile_type,
                                         std::nullopt, std::nullopt, dtype);
  return builder_->TilePick(NewValueName(), tile, local_indices,
                            MakeScalarType(dtype), dtype);
}

void CodeGenTileLangSunMMIO::EmitScalarTileSet(const tir::BufferStoreNode *op) {
  const tir::Buffer &buffer = op->buffer;
  const ffi::Array<PrimExpr> &indices = op->indices;
  const std::string scope = buffer.scope();
  DataType dtype = CanonicalizeSuvmDType(buffer->dtype).with_lanes(1);
  auto layout = builder_->LookupLayout(buffer);
  auto describe = [&]() {
    return DescribeScalarTileAccess(buffer, indices, dtype, layout);
  };

  if (IsSunmmioAsramScope(scope) || IsSunmmioWsramScope(scope)) {
    UnsupportedStmt(op,
                    "Sunmmio scalar BufferStore cannot update ASRAM/WSRAM via "
                    "tile.set because the old tile value must be read first; "
                    "stage mutable scalar side data through RSRAM. " +
                        describe());
  }
  if (!IsSunmmioRsramScope(scope)) {
    UnsupportedStmt(op, "Sunmmio scalar BufferStore to DRAM/global must be "
                        "legalized by staging through RSRAM before codegen. " +
                            describe());
  }

  const BufferBinding &binding = LookupBuffer(buffer);
  if (!SupportsSuvmTilePickDType(dtype)) {
    UnsupportedStmt(op, "Sunmmio scalar BufferStore tile.set supports only "
                        "i16/ui16/i32/ui32/bf16/f32. " +
                            describe());
  }
  if (indices.empty()) {
    UnsupportedStmt(op, "Sunmmio RSRAM scalar BufferStore tile.set requires a "
                        "rank >= 1 RSRAM buffer. " +
                            describe());
  }

  const tl::SunmmioTileProcessorConfig tile_processor_config =
      tl::GetSunmmioTileProcessorConfig(target_);
  std::string plan_failure;
  std::optional<tl::SunmmioScalarTileAccessPlan> plan =
      tl::PlanSunmmioScalarTileAccess(buffer, indices, dtype, layout,
                                      tile_processor_config, &plan_failure);
  if (!plan.has_value()) {
    UnsupportedStmt(op, "Sunmmio scalar BufferStore cannot infer a legal "
                        "tile.set view: " +
                            plan_failure + ". " + describe());
  }
  for (int dim : plan->tiled_dims) {
    MarkVisitedExprTree(indices[dim]);
  }

  auto [partition_indices, local_indices] =
      EmitScalarTileIndices(indices, plan->tiled_dims, plan->tile_shape);

  SunMMIOValue memtensor{dtype, binding.handle, binding.buffer_type};
  SunMMIOType tile_view_type = MakeTileTypeForShape(
      dtype, plan->tile_shape, SunMMIOType::Kind::kTileView);
  SunMMIOValue tile_view = builder_->GetPartitionedTileView(
      NewValueName(), memtensor, partition_indices, plan->tiled_dims,
      tile_view_type, dtype);
  SunMMIOType tile_type =
      MakeTileTypeForShape(dtype, plan->tile_shape, SunMMIOType::Kind::kTile);
  SunMMIOValue old_tile = builder_->TileLoad(
      NewValueName(), tile_view, tile_type, std::nullopt, std::nullopt, dtype);
  SunMMIOValue scalar_value =
      EnsureType(EvalExpr(op->value), MakeScalarType(dtype), dtype);
  SunMMIOValue new_tile = builder_->TileSet(
      NewValueName(), scalar_value, old_tile, local_indices, tile_type, dtype);
  builder_->TileStore(new_tile, tile_view, std::nullopt);
}

void CodeGenTileLangSunMMIO::EmitStore(const tir::Buffer &buffer,
                                       const ffi::Array<PrimExpr> &indices,
                                       const SunMMIOValue &value) {
  if (IsSunmmioLocalVarBuffer(buffer)) {
    EmitLocalVarStore(buffer, indices, value);
    return;
  }
  const BufferBinding &binding = LookupBuffer(buffer);
  std::vector<SunMMIOValue> idx_vals;
  for (const PrimExpr &idx : indices) {
    idx_vals.push_back(EnsureIndex(EvalExpr(idx)));
  }
  DataType dtype = CanonicalizeSuvmDType(buffer->dtype);
  SunMMIOValue casted = EnsureType(value, MapType(dtype), dtype);
  builder_->Store(casted, binding.handle, idx_vals, binding.buffer_type);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::BufferLoadNode *op) {
  if (IsSunmmioLocalVarBuffer(op->buffer)) {
    return EmitLocalVarLoad(op->buffer, op->indices);
  }
  return EmitScalarTilePick(op);
}

SunMMIOValue
CodeGenTileLangSunMMIO::VisitExpr_(const tir::ProducerLoadNode *op) {
  UnsupportedExpr(op, "ProducerLoadNode is not supported.");
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::RampNode *op) {
  DataType vec_dtype = CanonicalizeSuvmDType(op->dtype);
  DataType elem_dtype = vec_dtype.with_lanes(1);
  SunMMIOType elem_ty = MapType(elem_dtype);
  SunMMIOType vec_ty = MapType(vec_dtype);

  SunMMIOValue base = EvalExpr(op->base);
  SunMMIOValue stride = EvalExpr(op->stride);
  base = EnsureType(base, elem_ty, elem_dtype);
  stride = EnsureType(stride, elem_ty, elem_dtype);

  return builder_->Ramp(NewValueName(), base, stride, vec_dtype.lanes(),
                        elem_ty, vec_ty, vec_dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::BroadcastNode *op) {
  SunMMIOValue scalar = EvalExpr(op->value);
  DataType vec_dtype = CanonicalizeSuvmDType(op->dtype);
  DataType scalar_dtype = vec_dtype.with_lanes(1);
  SunMMIOType scalar_ty = MapType(scalar_dtype);
  SunMMIOType vec_ty = MapType(vec_dtype);
  scalar = EnsureType(scalar, scalar_ty, scalar_dtype);

  return builder_->Broadcast(NewValueName(), scalar, vec_dtype.lanes(),
                             scalar_ty, vec_ty, vec_dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::ShuffleNode *op) {
  UnsupportedExpr(op, "ShuffleNode lowering is not implemented yet.");
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExpr_(const tir::LetNode *op) {
  SunMMIOValue value = EvalExpr(op->value);
  EnterScope();
  BindVar(op->var, value);
  SunMMIOValue body = EvalExpr(op->body);
  ExitScope();
  return body;
}

SunMMIOValue CodeGenTileLangSunMMIO::VisitExprDefault_(const Object *op) {
  UnsupportedExpr(op, "Expr node is not supported in SunMMIO direct lowering.");
}

void CodeGenTileLangSunMMIO::EnterScope() {
  var_scope_markers_.push_back(scoped_vars_.size());
  local_var_scope_markers_.push_back(scoped_local_vars_.size());
  buffer_scope_markers_.push_back(scoped_buffers_.size());
}

void CodeGenTileLangSunMMIO::ExitScope() {
  ICHECK(!var_scope_markers_.empty());
  ICHECK(!local_var_scope_markers_.empty());
  ICHECK(!buffer_scope_markers_.empty());

  size_t var_marker = var_scope_markers_.back();
  var_scope_markers_.pop_back();
  while (scoped_vars_.size() > var_marker) {
    const tir::VarNode *var = scoped_vars_.back();
    scoped_vars_.pop_back();
    var_table_.erase(var);
  }

  size_t local_var_marker = local_var_scope_markers_.back();
  local_var_scope_markers_.pop_back();
  while (scoped_local_vars_.size() > local_var_marker) {
    const tir::VarNode *var = scoped_local_vars_.back();
    scoped_local_vars_.pop_back();
    local_var_table_.erase(var);
  }

  size_t buffer_marker = buffer_scope_markers_.back();
  buffer_scope_markers_.pop_back();
  while (scoped_buffers_.size() > buffer_marker) {
    const tir::BufferNode *buffer = scoped_buffers_.back();
    scoped_buffers_.pop_back();
    buffer_registry_.erase(buffer);
  }
}

SunMMIOValue CodeGenTileLangSunMMIO::EmitBinary(const char *op_name,
                                                const tvm::PrimExpr &lhs,
                                                const tvm::PrimExpr &rhs,
                                                tvm::DataType dtype) {
  dtype = CanonicalizeSuvmDType(dtype);
  SunMMIOValue a = EvalExpr(lhs);
  SunMMIOValue b = EvalExpr(rhs);
  SunMMIOType result_type = MapType(dtype);
  a = EnsureType(a, result_type, dtype);
  b = EnsureType(b, result_type, dtype);
  std::string out = NewValueName();
  const std::string op(op_name);
  ICHECK((op != "floordiv" && op != "floormod") || dtype.is_int() ||
         dtype.is_uint())
      << "SunMMIO floor arithmetic requires integer operands";
  if ((op == "floordiv" || op == "floormod") && dtype.is_int()) {
    ICHECK(result_type.kind == SunMMIOType::Kind::kScalar)
        << "SunMMIO signed floor arithmetic requires scalar integers";
  }
  BinaryOp bin_op;
  if (op == "add")
    bin_op = BinaryOp::kAdd;
  else if (op == "sub")
    bin_op = BinaryOp::kSub;
  else if (op == "mul")
    bin_op = BinaryOp::kMul;
  else if (op == "floordiv" && dtype.is_int())
    bin_op = BinaryOp::kFloorDiv;
  else if (op == "floormod" && dtype.is_int())
    bin_op = BinaryOp::kFloorMod;
  else if (op == "div" || op == "floordiv")
    bin_op = BinaryOp::kDiv;
  else if (op == "mod" || op == "floormod")
    bin_op = BinaryOp::kMod;
  else if (op == "min")
    bin_op = BinaryOp::kMin;
  else if (op == "max")
    bin_op = BinaryOp::kMax;
  else if (op == "and")
    bin_op = BinaryOp::kAnd;
  else if (op == "or")
    bin_op = BinaryOp::kOr;
  else if (op == "xor")
    bin_op = BinaryOp::kXor;
  else if (op == "shl")
    bin_op = BinaryOp::kShl;
  else if (op == "shr")
    bin_op = BinaryOp::kShr;
  else
    UnsupportedExpr(lhs.get(), "Unsupported binary op in EmitBinary: " + op);

  return builder_->Binary(out, bin_op, GetArithmeticFlavor(dtype), a, b,
                          result_type, dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::EmitCmp(const char *pred,
                                             const tvm::PrimExpr &lhs,
                                             const tvm::PrimExpr &rhs) {
  SunMMIOValue a = EvalExpr(lhs);
  SunMMIOValue b = EvalExpr(rhs);
  SunMMIOType ty = a.type;
  b = EnsureType(b, ty, a.dtype);
  std::string out = NewValueName();
  CompareOp cmp_op;
  std::string p(pred);
  if (p == "eq")
    cmp_op = CompareOp::kEQ;
  else if (p == "ne")
    cmp_op = CompareOp::kNE;
  else if (p == "lt")
    cmp_op = CompareOp::kLT;
  else if (p == "le")
    cmp_op = CompareOp::kLE;
  else if (p == "gt")
    cmp_op = CompareOp::kGT;
  else if (p == "ge")
    cmp_op = CompareOp::kGE;
  else
    UnsupportedExpr(lhs.get(), "Unsupported compare op in EmitCmp: " + p);
  return builder_->Compare(out, cmp_op, GetCompareDomain(a.dtype), a, b, ty);
}

SunMMIOValue CodeGenTileLangSunMMIO::EmitCast(const SunMMIOValue &v,
                                              tvm::DataType target_dtype) {
  target_dtype = CanonicalizeSuvmDType(target_dtype);
  SunMMIOType dst = MapType(target_dtype);
  if (v.type.kind == dst.kind && v.type.dtype == dst.dtype &&
      v.type.lanes == dst.lanes && SameTypeShape(v.type, dst)) {
    return v;
  }
  return builder_->Cast(NewValueName(), v, dst, target_dtype);
}

SunMMIOValue CodeGenTileLangSunMMIO::EmitMXPackOrUnpack(const tir::CallNode *op,
                                                        bool is_pack) {
  auto normalize_region = [&](const PrimExpr &expr) {
    return NormalizeRegionTracked(expr);
  };
  auto check_full_region = [&](const BufferRegion &region, const char *name) {
    ICHECK_EQ(region->region.size(), region->buffer->shape.size())
        << "tl.mx_pack/unpack " << name
        << " region rank must match buffer rank";
    arith::Analyzer analyzer;
    for (size_t i = 0; i < region->region.size(); ++i) {
      const Range &range = region->region[i];
      bool min_is_zero =
          analyzer.CanProveEqual(range->min, make_zero(range->min.dtype()));
      ICHECK(min_is_zero) << "tl.mx_pack/unpack only supports full regions; "
                          << name << " dim " << i << " has min " << range->min;
      MarkVisitedExprTree(range->min);
      bool extent_matches =
          analyzer.CanProveEqual(range->extent, region->buffer->shape[i]);
      ICHECK(extent_matches)
          << "tl.mx_pack/unpack only supports full regions; " << name << " dim "
          << i << " has extent " << range->extent << " but buffer shape is "
          << region->buffer->shape[i];
      MarkVisitedExprTree(range->extent);
      MarkVisitedExprTree(region->buffer->shape[i]);
    }
  };
  auto check_rank2_static = [&](const Buffer &buffer, const char *name) {
    ICHECK_EQ(buffer->shape.size(), 2U)
        << "tl.mx_pack/unpack expects rank-2 " << name << " buffer";
    for (const PrimExpr &dim : buffer->shape) {
      ICHECK(dim.as<IntImmNode>()) << "tl.mx_pack/unpack expects static "
                                   << name << " shape, got " << dim;
      MarkVisitedExprRoot(dim);
    }
  };
  auto make_index_type = []() {
    return SunMMIOType{SunMMIOType::Kind::kIndex, DataType::Int(32), 1, {}};
  };
  auto make_loop_index = [&](const std::string &name) {
    return SunMMIOValue{DataType::Int(32), name, make_index_type()};
  };
  auto begin_for = [&](const std::string &iv_name, int64_t upper) {
    builder_->BeginFor(iv_name, EmitConstIndex(0), EmitConstIndex(upper),
                       EmitConstIndex(1), ffi::Map<ffi::String, ffi::Any>(),
                       std::vector<SunMMIOValue>{});
  };
  auto make_memtensor_value = [](const BufferBinding &binding, DataType dtype) {
    return SunMMIOValue{CanonicalizeSuvmDType(dtype).with_lanes(1),
                        binding.handle, binding.buffer_type};
  };
  auto get_tile_view = [&](const SunMMIOValue &memtensor, DataType dtype,
                           const std::vector<SunMMIOValue> &indices,
                           const std::vector<int64_t> &tiled_dims,
                           const std::vector<int64_t> &shape) {
    return builder_->GetPartitionedTileView(
        NewValueName(), memtensor, indices, tiled_dims,
        MakeTileViewType(dtype, shape),
        CanonicalizeSuvmDType(dtype).with_lanes(1));
  };
  auto load_tile = [&](const SunMMIOValue &view, DataType dtype,
                       const std::vector<int64_t> &shape) {
    return builder_->TileLoad(NewValueName(), view, MakeTileType(dtype, shape),
                              std::nullopt, std::nullopt,
                              CanonicalizeSuvmDType(dtype).with_lanes(1));
  };
  auto copy_tile = [&](const SunMMIOValue &src, const SunMMIOValue &dst,
                       DataType dtype, const std::vector<SunMMIOValue> &indices,
                       const std::vector<int64_t> &tiled_dims,
                       const std::vector<int64_t> &shape) {
    SunMMIOValue src_view =
        get_tile_view(src, dtype, indices, tiled_dims, shape);
    SunMMIOValue dst_view =
        get_tile_view(dst, dtype, indices, tiled_dims, shape);
    SunMMIOValue tile = load_tile(src_view, dtype, shape);
    builder_->TileStore(tile, dst_view, std::nullopt);
  };
  const auto config = tl::GetSunmmioTileProcessorConfig(target_);
  auto emit_row_field_copy = [&](const SunMMIOValue &src,
                                 const SunMMIOValue &dst, DataType dtype,
                                 bool pack_block_scales = false) {
    std::vector<int64_t> shape = ExtractStaticShape(src.type);
    ICHECK(shape == ExtractStaticShape(dst.type))
        << "MX field source/destination logical shapes must match";
    ICHECK_EQ(shape.size(), 2U);
    ICHECK_GT(shape[0], 0);
    ICHECK_GT(shape[1], 0);
    int64_t access_elems =
        tl::GetSunmmioRsramAlignmentElems(config.rsram_align_bytes, dtype);
    ICHECK_GT(config.rsram_align_bytes, 0);
    int64_t full_tiles = shape[1] / access_elems;
    int64_t tail_elems = shape[1] % access_elems;
    int64_t covered_cols = (full_tiles + (tail_elems != 0)) * access_elems;
    for (const SunMMIOValue *field : {&src, &dst}) {
      auto physical = ExtractPhysicalExtents(field->type);
      auto strides = ExtractStaticPrimExprs(field->type.layout_hstride,
                                            "MX field layout strides");
      ICHECK(field->type.layout_dim_levels == std::vector<uint8_t>({1, 1}) &&
             physical.size() == 2 && strides.size() == 2)
          << "MX field copy requires a flat rank-2 layout";
      ICHECK_GE(physical[0], shape[0]);
      ICHECK_GE(physical[1], covered_cols)
          << "MX field physical width must cover its aligned accesses";
      ICHECK_EQ(physical[1] % access_elems, 0);
      ICHECK_EQ(strides[1], 1) << "MX fields must be contiguous within a row";
      ICHECK_GE(strides[0], physical[1]);
      ICHECK_EQ(strides[0] % access_elems, 0);
      ICHECK_EQ(field->type.byte_offset % config.rsram_align_bytes, 0);
    }

    std::vector<int64_t> access_shape{1, access_elems};
    std::vector<int64_t> tiled_dims{0, 1};
    std::vector<SunMMIOValue> zero_offsets{EmitConstIndex(0),
                                           EmitConstIndex(0)};
    SunMMIOType access_type = MakeTileType(dtype, access_shape);
    std::string row_name = NewValueName();
    begin_for(row_name, shape[0]);
    SunMMIOValue row = make_loop_index(row_name);
    // Complete accesses never read the destination. Each field keeps its own
    // physical row stride and byte offset through its memtensor type.
    if (full_tiles > 0) {
      std::string col_name = NewValueName();
      begin_for(col_name, full_tiles);
      copy_tile(src, dst, dtype, {row, make_loop_index(col_name)}, tiled_dims,
                access_shape);
      builder_->EndFor();
    }
    if (tail_elems != 0) {
      std::vector<SunMMIOValue> indices{row, EmitConstIndex(full_tiles)};
      SunMMIOValue src_view =
          get_tile_view(src, dtype, indices, tiled_dims, access_shape);
      SunMMIOValue source = load_tile(src_view, dtype, access_shape);
      // Full blockwise packing owns the entire scale prefix. Keep its
      // reserved bytes deterministic even when the SRAM allocation previously
      // held payload. E8M0 has no numerical zero, so create raw zero bits.
      std::vector<int64_t> dst_shape = access_shape;
      if (pack_block_scales) {
        ICHECK_EQ(full_tiles, 0);
        ICHECK_EQ(dtype.bits(), 8);
        dst_shape[1] = ExtractPhysicalExtents(dst.type)[1];
      }
      SunMMIOValue dst_view =
          get_tile_view(dst, dtype, indices, tiled_dims, dst_shape);
      SunMMIOType destination_type = MakeTileType(dtype, dst_shape);
      SunMMIOValue previous;
      if (pack_block_scales) {
        DataType word = DataType::Int(32);
        SunMMIOValue zero =
            builder_->ConstantInt(NewValueName(), 0, MapType(word), word);
        SunMMIOValue bits =
            builder_->TileFill(NewValueName(), zero,
                               MakeTileType(word, {1, dst_shape[1] / 4}), word);
        previous = builder_->TileBitcast(NewValueName(), bits, destination_type,
                                         dtype);
      } else {
        previous = load_tile(dst_view, dtype, access_shape);
      }
      SunMMIOValue merged;
      int64_t valid_bits = tail_elems * dtype.bits();
      if (valid_bits % 32 == 0) {
        // This is also the existing blockwise scale path (32 valid FP8
        // elements), and covers all payload tails when K is a multiple of 32.
        SunMMIOValue slice =
            builder_->TileSlice(NewValueName(), source, zero_offsets,
                                MakeTileType(dtype, {1, tail_elems}), dtype);
        merged =
            builder_->TileInsertSlice(NewValueName(), previous, slice,
                                      zero_offsets, destination_type, dtype);
      } else {
        // Low-bit slice lowering requires whole i32 lanes. Preserve the
        // trailing padding bytes by merging the partial lane as raw bits.
        ICHECK_EQ(config.rsram_align_bytes % 4, 0);
        DataType word_dtype = DataType::Int(32);
        SunMMIOType words_type =
            MakeTileType(word_dtype, {1, config.rsram_align_bytes / 4});
        SunMMIOType word_type = MakeTileType(word_dtype, {1, 1});
        SunMMIOValue source_words = builder_->TileBitcast(
            NewValueName(), source, words_type, word_dtype);
        SunMMIOValue previous_words = builder_->TileBitcast(
            NewValueName(), previous, words_type, word_dtype);
        SunMMIOValue merged_words = previous_words;
        int64_t full_words = valid_bits / 32;
        if (full_words > 0) {
          SunMMIOValue prefix = builder_->TileSlice(
              NewValueName(), source_words, zero_offsets,
              MakeTileType(word_dtype, {1, full_words}), word_dtype);
          merged_words =
              builder_->TileInsertSlice(NewValueName(), merged_words, prefix,
                                        zero_offsets, words_type, word_dtype);
        }
        std::vector<SunMMIOValue> word_offsets{EmitConstIndex(0),
                                               EmitConstIndex(full_words)};
        SunMMIOValue source_word = builder_->TileSlice(
            NewValueName(), source_words, word_offsets, word_type, word_dtype);
        SunMMIOValue previous_word =
            builder_->TileSlice(NewValueName(), previous_words, word_offsets,
                                word_type, word_dtype);
        uint32_t mask = (uint32_t{1} << (valid_bits % 32)) - 1;
        SunMMIOType scalar_type{SunMMIOType::Kind::kScalar, word_dtype, 1, {}};
        SunMMIOValue take_mask =
            builder_->ConstantInt(NewValueName(), static_cast<int32_t>(mask),
                                  scalar_type, word_dtype);
        SunMMIOValue keep_mask =
            builder_->ConstantInt(NewValueName(), static_cast<int32_t>(~mask),
                                  scalar_type, word_dtype);
        SunMMIOValue new_bits = builder_->Binary(
            NewValueName(), BinaryOp::kAnd, ArithmeticFlavor::kSignedInt,
            source_word, take_mask, word_type, word_dtype);
        SunMMIOValue old_bits = builder_->Binary(
            NewValueName(), BinaryOp::kAnd, ArithmeticFlavor::kSignedInt,
            previous_word, keep_mask, word_type, word_dtype);
        SunMMIOValue word = builder_->Binary(
            NewValueName(), BinaryOp::kOr, ArithmeticFlavor::kSignedInt,
            new_bits, old_bits, word_type, word_dtype);
        merged_words =
            builder_->TileInsertSlice(NewValueName(), merged_words, word,
                                      word_offsets, words_type, word_dtype);
        merged = builder_->TileBitcast(NewValueName(), merged_words,
                                       access_type, dtype);
      }
      builder_->TileStore(merged, dst_view, std::nullopt);
    }
    builder_->EndFor();
  };
  auto emit_blockwise_data_copy = [&](const SunMMIOValue &src,
                                      const SunMMIOValue &dst, DataType dtype,
                                      bool nz_order) {
    std::vector<int64_t> physical = ExtractPhysicalExtents(src.type);
    ICHECK_EQ(physical.size(), 2U);
    ICHECK_EQ(physical[0] % 32, 0);
    ICHECK_EQ(physical[1] % 32, 0);
    int64_t block_m = physical[0] / 32;
    int64_t block_n = physical[1] / 32;
    std::vector<int64_t> tiled_dims =
        nz_order ? std::vector<int64_t>{1, 0} : std::vector<int64_t>{0, 1};

    std::string bm_name = NewValueName();
    begin_for(bm_name, block_m);
    SunMMIOValue bm = make_loop_index(bm_name);
    std::string bn_name = NewValueName();
    begin_for(bn_name, block_n);
    SunMMIOValue bn = make_loop_index(bn_name);
    copy_tile(src, dst, dtype, {bm, bn}, tiled_dims, {32, 32});
    builder_->EndFor();
    builder_->EndFor();
  };

  ICHECK_EQ(op->args.size(), 3U)
      << (is_pack ? "tl.mx_pack" : "tl.mx_unpack") << " expects 3 args";
  BufferRegion data_region;
  BufferRegion scale_region;
  BufferRegion mx_region;
  if (is_pack) {
    data_region = normalize_region(op->args[0]);
    scale_region = normalize_region(op->args[1]);
    mx_region = normalize_region(op->args[2]);
  } else {
    mx_region = normalize_region(op->args[0]);
    data_region = normalize_region(op->args[1]);
    scale_region = normalize_region(op->args[2]);
  }
  check_full_region(data_region, "data");
  check_full_region(scale_region, "scale");
  check_full_region(mx_region, "mx");
  check_rank2_static(data_region->buffer, "data");
  check_rank2_static(scale_region->buffer, "scale");
  check_rank2_static(mx_region->buffer, "mx");

  const Buffer &data_buffer = data_region->buffer;
  const Buffer &scale_buffer = scale_region->buffer;
  const Buffer &mx_buffer = mx_region->buffer;
  ICHECK(data_buffer.scope() == tl::kSunmmioScopeRSRAM &&
         scale_buffer.scope() == tl::kSunmmioScopeRSRAM &&
         mx_buffer.scope() == tl::kSunmmioScopeRSRAM)
      << "tl.mx_pack/unpack expects data, scale, and mx in shared.rsram";
  ICHECK(data_buffer->dtype == ExpectedMXDataDType(mx_buffer->dtype))
      << "data dtype does not match mx dtype";
  ICHECK(scale_buffer->dtype == ExpectedMXScaleDType())
      << "scale dtype must be float8_e8m0fnu";

  ffi::Optional<tl::Layout> mx_layout_opt = builder_->LookupLayout(mx_buffer);
  ICHECK(mx_layout_opt.defined())
      << "tl.mx_pack/unpack requires a concrete MX layout for mx buffer";
  arith::Analyzer analyzer;
  auto analysis = tl::sunmmio::AnalyzeMXLayout(mx_layout_opt.value(),
                                               mx_buffer->dtype, &analyzer);
  ICHECK(analysis.has_value())
      << "tl.mx_pack/unpack supports only MX row-major, MXZZ, and MXZNZ";
  ICHECK(analysis->kind != tl::sunmmio::MXLayoutKind::kMXNNZ)
      << "tl.mx_pack/unpack does not accept MXNNZ as a user mx buffer layout; "
         "use MXZNZ for RSRAM data staged before WSRAM MXNNZ";

  const BufferBinding &data_binding = LookupBuffer(data_buffer);
  const BufferBinding &scale_binding = LookupBuffer(scale_buffer);
  const BufferBinding &mx_binding = LookupBuffer(mx_buffer);
  SunMMIOValue mx_value = make_memtensor_value(mx_binding, mx_buffer->dtype);
  auto unpacked = builder_->MXUnpack(NewValueName(), NewValueName(), mx_value,
                                     ExpectedMXScaleDType(),
                                     ExpectedMXDataDType(mx_buffer->dtype));
  SunMMIOValue scale_alias = unpacked.first;
  SunMMIOValue data_alias = unpacked.second;
  SunMMIOValue data_value =
      make_memtensor_value(data_binding, data_buffer->dtype);
  SunMMIOValue scale_value =
      make_memtensor_value(scale_binding, scale_buffer->dtype);

  SunMMIOValue data_src = is_pack ? data_value : data_alias;
  SunMMIOValue data_dst = is_pack ? data_alias : data_value;
  SunMMIOValue scale_src = is_pack ? scale_value : scale_alias;
  SunMMIOValue scale_dst = is_pack ? scale_alias : scale_value;

  switch (analysis->kind) {
  case tl::sunmmio::MXLayoutKind::kRowMajor:
    emit_row_field_copy(data_src, data_dst, data_buffer->dtype);
    break;
  case tl::sunmmio::MXLayoutKind::kMXZZ:
  case tl::sunmmio::MXLayoutKind::kMXZNZ:
    emit_blockwise_data_copy(data_src, data_dst, data_buffer->dtype,
                             /*nz_order=*/false);
    break;
  case tl::sunmmio::MXLayoutKind::kMXNNZ:
    LOG(FATAL) << "MXNNZ is an internal WSRAM layout and is not accepted by "
                  "tl.mx_pack/unpack";
    break;
  }
  emit_row_field_copy(scale_src, scale_dst, scale_buffer->dtype,
                      is_pack && analysis->kind !=
                                     tl::sunmmio::MXLayoutKind::kRowMajor);

  return SunMMIOValue{op->dtype, "", MapType(op->dtype)};
}

CodeGenTileLangSunMMIO::CallBucket
CodeGenTileLangSunMMIO::ClassifyCall(const tir::CallNode *op) const {
  if (op->op.as<GlobalVarNode>()) {
    PrimExpr expr = tvm::ffi::GetRef<PrimExpr>(op);
    tir::CallEffectKind effect = SideEffect(expr);
    return effect <= tir::CallEffectKind::kPure ? CallBucket::kExternPure
                                                : CallBucket::kExternSideEffect;
  }
  const auto *op_node = op->op.as<OpNode>();
  if (!op_node) {
    return CallBucket::kUnsupported;
  }
  std::string name = op_node->name;
  if (name == "tl.mma_sunmmio" || name == "tl.dma_copy" ||
      name == "tl.mx_pack" || name == "tl.mx_unpack" ||
      name == "tl.broadcast_" || name.find("sunmmio") != std::string::npos) {
    return CallBucket::kSunMMIOIntrinsic;
  }
  if (name.rfind("tl.", 0) == 0) {
    return CallBucket::kTileLangIntrinsic;
  }
  if (name == "tir.tvm_access_ptr" || name == "tir.address_of" ||
      name.find("alloc") != std::string::npos ||
      name.find("reinterpret") != std::string::npos) {
    return CallBucket::kMemory;
  }
  if (name.find("sync") != std::string::npos ||
      name.find("barrier") != std::string::npos) {
    return CallBucket::kSync;
  }
  if (name.find("shuffle") != std::string::npos ||
      name.find("vector") != std::string::npos) {
    return CallBucket::kVector;
  }
  if (name.find("exp") != std::string::npos ||
      name.find("log") != std::string::npos ||
      name.find("sin") != std::string::npos ||
      name.find("cos") != std::string::npos ||
      name.find("sqrt") != std::string::npos ||
      name.find("pow") != std::string::npos) {
    return CallBucket::kMath;
  }
  if (name.rfind("tir.", 0) == 0) {
    return CallBucket::kBuiltin;
  }
  PrimExpr expr = tvm::ffi::GetRef<PrimExpr>(op);
  tir::CallEffectKind effect = SideEffect(expr);
  return effect <= tir::CallEffectKind::kPure ? CallBucket::kExternPure
                                              : CallBucket::kExternSideEffect;
}

const char *CodeGenTileLangSunMMIO::CallBucketName(CallBucket bucket) const {
  switch (bucket) {
  case CallBucket::kBuiltin:
    return "builtin";
  case CallBucket::kExternPure:
    return "extern_pure";
  case CallBucket::kExternSideEffect:
    return "extern_side_effect";
  case CallBucket::kMath:
    return "math";
  case CallBucket::kMemory:
    return "memory";
  case CallBucket::kSync:
    return "sync";
  case CallBucket::kVector:
    return "vector";
  case CallBucket::kTileLangIntrinsic:
    return "tilelang_intrinsic";
  case CallBucket::kSunMMIOIntrinsic:
    return "sunmmio_intrinsic";
  case CallBucket::kUnsupported:
    return "unsupported";
  }
  return "unsupported";
}

SunMMIOValue CodeGenTileLangSunMMIO::EmitRegionCall(
    const tvm::PrimExpr &region_expr, int64_t byte_offset,
    const char *copy_operand, bool use_layout_covered_shape,
    bool preserve_region_rank, bool allow_rank3, bool exact_device_lib_region) {
  BufferRegion region = NormalizeRegionTracked(region_expr);
  const BufferBinding &binding = LookupBuffer(region->buffer);
  std::vector<int64_t> effective_extents;
  auto read_int_array =
      [&](const char *key) -> std::optional<std::vector<int64_t>> {
    const auto *call = region_expr.as<CallNode>();
    if (!call) {
      return std::nullopt;
    }

    auto value = call->annotations.Get(key);
    if (!value.has_value()) {
      return std::nullopt;
    }

    Array<Integer> array = Downcast<Array<Integer>>(value.value());
    std::vector<int64_t> result;
    for (const Integer &item : array) {
      result.push_back(item.IntValue());
    }
    return result;
  };

  auto planned_dims = read_int_array(tl::attr::kSunmmioRegionTiledDims);
  auto planned_shape = read_int_array(tl::attr::kSunmmioRegionViewShape);

  ICHECK_EQ(planned_dims.has_value(), planned_shape.has_value());
  if (exact_device_lib_region) {
    // Device libraries access every element of the view. Unlike MMA/DMA,
    // they must not silently widen a logical region to its padded layout.
    ICHECK_GE(region->region.size(), 2U);
    planned_dims = std::vector<int64_t>{};
    planned_shape = std::vector<int64_t>{};
    for (size_t dim = 0; dim < region->region.size(); ++dim) {
      const auto *extent = region->region[dim]->extent.as<IntImmNode>();
      ICHECK(extent) << "Device library regions require static extents";
      if (dim + 2 < region->region.size()) {
        ICHECK_EQ(extent->value, 1)
            << "Device library regions require rank-two matrix views";
      } else {
        planned_dims->push_back(dim);
        planned_shape->push_back(extent->value);
      }
    }
    auto layout = builder_->LookupLayout(region->buffer);
    if (layout.defined()) {
      if (auto block = tl::sunmmio::GetZZBlockShape(layout.value())) {
        ICHECK((*planned_shape)[0] % block->height == 0 &&
               (*planned_shape)[1] % block->width == 0)
            << "Device library ZZ tile must be whole " << block->height << "x"
            << block->width
            << " blocks; explicitly pad the operand regions instead of "
               "relying on implicit layout padding";
      }
    }
  }
  if (use_layout_covered_shape) {
    std::vector<int64_t> logical_shape =
        ExtractStaticShape(binding.buffer_type);
    effective_extents = logical_shape;
    if (!binding.buffer_type.layout_hshape.empty() &&
        !binding.buffer_type.layout_dim_levels.empty()) {
      std::vector<int64_t> layout_shape = ExtractStaticPrimExprs(
          binding.buffer_type.layout_hshape, "layout shape");
      ICHECK_EQ(binding.buffer_type.layout_dim_levels.size(),
                logical_shape.size());
      size_t mode = 0;
      for (size_t dim = 0; dim < logical_shape.size(); ++dim) {
        int levels = binding.buffer_type.layout_dim_levels[dim];
        ICHECK_GT(levels, 0);
        int64_t covered_extent = 1;
        for (int level = 0; level < levels; ++level) {
          ICHECK_LT(mode, layout_shape.size());
          covered_extent *= layout_shape[mode++];
        }
        effective_extents[dim] = covered_extent;
      }
      ICHECK_EQ(mode, layout_shape.size());
    }
    ICHECK_EQ(effective_extents.size(), region->region.size());
  }
  std::vector<SunMMIOValue> mins;
  std::vector<int64_t> extents;
  mins.reserve(region->region.size());
  extents.reserve(region->region.size());
  for (size_t dim = 0; dim < region->region.size(); ++dim) {
    const Range &range = region->region[dim];
    const auto *extent_imm = range->extent.as<IntImmNode>();
    ICHECK(extent_imm) << "tl.tileop.region extent must be IntImm";
    int64_t extent = use_layout_covered_shape
                         ? effective_extents[dim]
                         : static_cast<int64_t>(extent_imm->value);
    if (copy_operand) {
      ICHECK_GT(extent, 0) << "Sunmmio copy " << copy_operand << " buffer "
                           << region->buffer->name
                           << " has non-positive region extent at dim "
                           << extents.size();
    }
    MarkVisitedExprRoot(range->extent);
    if (exact_device_lib_region) {
      ICHECK_GT(extent, 0);
      arith::Analyzer analyzer;
      BindIntegerContext(&analyzer);
      ICHECK(analyzer.CanProve(floormod(range->min, Integer(extent)) == 0))
          << "Device library region offset must be a multiple of its extent "
          << "at dimension " << dim << ": offset=" << range->min
          << ", extent=" << extent
          << "; this slice cannot be represented exactly by a partitioned view";
    }
    extents.push_back(extent);
    if (copy_operand) {
      // CopyRegionAlignmentVerifier proves these offsets in their full
      // lexical context before codegen. Use the same canonical quotient for
      // implicitly and explicitly aligned copy expressions.
      arith::Analyzer analyzer;
      PrimExpr index =
          floordiv(range->min, make_const(range->min.dtype(), extent));
      MarkVisitedExprTree(range->min);
      mins.push_back(EvalExpr(analyzer.Simplify(index)));
    } else {
      mins.push_back(EmitRegionPartitionIndex(range->min, extent));
    }
  }
  SunMMIOType ret_ty = MapType(region_expr.dtype());
  std::string result_name = region_expr.dtype().is_void() ? "" : NewValueName();
  return builder_->RegionCall(result_name, binding.handle, mins, extents,
                              region_expr.dtype(), ret_ty, byte_offset,
                              preserve_region_rank, allow_rank3, planned_dims,
                              planned_shape);
}

SunMMIOValue
CodeGenTileLangSunMMIO::EmitSlideBlock(const SunMMIOValue &current,
                                       const std::optional<SunMMIOValue> &next,
                                       int64_t lanes) {
  auto dtype = current.dtype;
  auto shifted =
      builder_->TileSlice(NewValueName(), current, {EmitConstIndex(1)},
                          MakeTileType(dtype, {lanes - 1}), dtype);
  auto result = builder_->TileFill(NewValueName(), EvalExpr(make_zero(dtype)),
                                   current.type, dtype);
  result = builder_->TileInsertSlice(NewValueName(), result, shifted,
                                     {EmitConstIndex(0)}, current.type, dtype);
  if (next) {
    auto head = builder_->TileSlice(NewValueName(), *next, {EmitConstIndex(0)},
                                    MakeTileType(dtype, {1}), dtype);
    result = builder_->TileInsertSlice(NewValueName(), result, head,
                                       {EmitConstIndex(lanes - 1)},
                                       current.type, dtype);
  }
  return result;
}

SunMMIOValue CodeGenTileLangSunMMIO::EmitCall(const tir::CallNode *op) {
  CallBucket bucket = ClassifyCall(op);
  if (bucket == CallBucket::kUnsupported) {
    UnsupportedExpr(op, "Unsupported call target.");
  }
  std::string callee = "unknown";
  if (const auto *op_node = op->op.as<OpNode>()) {
    callee = op_node->name;
  } else if (const auto *gv = op->op.as<GlobalVarNode>()) {
    callee = gv->name_hint;
  }
  std::vector<SunMMIOValue> operands;
  SunMMIOCallAttrs attrs;
  if (op->annotations.count(tl::kSunmmioCloseMcast) != 0) {
    attrs[SunMMIOCallAttrKey::kCloseMcast] = true;
  }
  if (op->op.same_as(tl::sunmmio_tile_integer_cast()) ||
      tl::FiniteWidthInteger::IsIntegerSignReinterpret(op)) {
    return EmitCast(EvalExpr(op->args[0]), op->dtype);
  }
  if (callee == "tir.large_uint_imm") {
    auto value =
        tl::FiniteWidthInteger::Literal(tvm::ffi::GetRef<PrimExpr>(op));
    ICHECK(value && op->dtype == DataType::UInt(64))
        << "Invalid large_uint_imm literal";
    return builder_->ConstantInt(
        NewValueName(), static_cast<int64_t>(static_cast<uint64_t>(*value)),
        MapType(op->dtype), op->dtype);
  } else if (callee.rfind("tl.dist_", 0) == 0) {
    return EmitDistCall(op);
  } else if (callee == "tir.if_then_else") {
    ICHECK_EQ(op->args.size(), 3U) << "tir.if_then_else expects 3 arguments";
    SunMMIOType bool_ty{SunMMIOType::Kind::kScalar, DataType::Bool(), 1, {}};
    SunMMIOValue cond =
        EnsureType(EvalExpr(op->args[0]), bool_ty, DataType::Bool());
    DataType dtype = CanonicalizeSuvmDType(op->dtype);
    SunMMIOValue result{dtype, NewValueName(), MapType(dtype)};
    // Unlike Select, if_then_else must not evaluate the unselected operand.
    builder_->BeginIf(cond, {result});
    builder_->BindValueAlias(
        result.value, EnsureType(EvalExpr(op->args[1]), result.type, dtype));
    builder_->BeginElse();
    builder_->BindValueAlias(
        result.value, EnsureType(EvalExpr(op->args[2]), result.type, dtype));
    builder_->EndIf();
    return result;
  } else if (callee == "tl.sunmmio_slide_region" ||
             callee == "tl.sunmmio_pack_even" ||
             callee == "tl.sunmmio_pack_odd" ||
             callee == "tl.sunmmio_slide_window") {
    auto view = [&](const PrimExpr &arg) {
      auto region = NormalizeRegionTracked(arg);
      auto &binding = LookupBuffer(region->buffer);
      auto dtype = region->buffer->dtype;
      auto dims = region->region.size();
      auto lanes = Downcast<IntImm>(region->region.back()->extent)->value;
      std::vector<SunMMIOValue> indices;
      for (size_t i = 0; i < dims; ++i) {
        auto range = region->region[i];
        MarkVisitedExprTree(range->min);
        MarkVisitedExprTree(range->extent);
        PrimExpr offset = range->min;
        if (i + 1 == dims)
          offset = floordiv(offset, Integer(lanes));
        indices.push_back(EnsureIndex(EvalExpr(offset)));
      }
      return builder_->GetPartitionedTileView(
          NewValueName(), {dtype, binding.handle, binding.buffer_type}, indices,
          {int(dims - 1)}, MakeTileViewType(dtype, {lanes}), dtype);
    };
    auto dst = view(op->args[0]);
    auto dtype = dst.dtype;
    auto lanes = ExtractStaticShape(dst.type).back();
    if (callee == "tl.sunmmio_slide_window") {
      ICHECK_EQ((op->args.size() - 1) % 4, 0U);
      auto type = MakeTileType(dtype, {lanes});
      auto result = builder_->TileFill(NewValueName(),
                                       EvalExpr(make_zero(dtype)), type, dtype);
      for (size_t i = 1; i < op->args.size(); i += 4) {
        auto src = view(op->args[i]);
        auto value = builder_->TileLoad(NewValueName(), src, type, std::nullopt,
                                        std::nullopt, dtype);
        for (size_t j = i + 1; j < i + 4; ++j)
          MarkVisitedExprTree(op->args[j]);
        int64_t begin = Downcast<IntImm>(op->args[i + 1])->value;
        int64_t dest = Downcast<IntImm>(op->args[i + 2])->value;
        int64_t count = Downcast<IntImm>(op->args[i + 3])->value;
        ICHECK(begin >= 0 && dest >= 0 && count > 0 && begin + count <= lanes &&
               dest + count <= lanes);
        if (count == lanes) {
          result = value;
        } else {
          auto part = builder_->TileSlice(NewValueName(), value,
                                          {EmitConstIndex(begin)},
                                          MakeTileType(dtype, {count}), dtype);
          result =
              builder_->TileInsertSlice(NewValueName(), result, part,
                                        {EmitConstIndex(dest)}, type, dtype);
        }
      }
      builder_->TileStore(result, dst, std::nullopt);
      return SunMMIOValue{op->dtype, "", MapType(op->dtype)};
    }
    if (callee == "tl.sunmmio_pack_even" || callee == "tl.sunmmio_pack_odd") {
      auto src = view(op->args[1]);
      auto value = builder_->TileLoad(NewValueName(), src,
                                      MakeTileType(dtype, {2 * lanes}),
                                      std::nullopt, std::nullopt, dtype);
      auto i32 = DataType::Int(32), i16 = DataType::Int(16);
      auto pairs = builder_->TileBitcast(NewValueName(), value,
                                         MakeTileType(i32, {lanes}), i32);
      if (callee == "tl.sunmmio_pack_odd") {
        pairs = builder_->Binary(
            NewValueName(), BinaryOp::kShr, ArithmeticFlavor::kUnsignedInt,
            pairs, EvalExpr(IntImm(i32, 16)), MakeTileType(i32, {lanes}), i32);
      }
      auto packed = builder_->Cast(NewValueName(), pairs,
                                   MakeTileType(i16, {lanes}), i16);
      auto result = builder_->TileBitcast(NewValueName(), packed,
                                          MakeTileType(dtype, {lanes}), dtype);
      builder_->TileStore(result, dst, std::nullopt);
      return SunMMIOValue{op->dtype, "", MapType(op->dtype)};
    }
    auto tile = MakeTileType(dtype, {lanes});
    auto load = [&](int i) {
      return builder_->TileLoad(NewValueName(), view(op->args[i]), tile,
                                std::nullopt, std::nullopt, dtype);
    };
    auto current = load(1);
    std::optional<SunMMIOValue> next;
    if (op->args.size() == 3)
      next = load(2);
    builder_->TileStore(EmitSlideBlock(current, next, lanes), dst,
                        std::nullopt);
    return SunMMIOValue{op->dtype, "", MapType(op->dtype)};
  } else if (callee == "tl.tileop.region") {
    return EmitRegionCall(tvm::ffi::GetRef<PrimExpr>(op));
  } else if (callee == "tl.sunmmio_cumsum") {
    ICHECK_EQ(op->args.size(), 2U);
    BufferRegion source = NormalizeRegionTracked(op->args[0]);
    BufferRegion destination = NormalizeRegionTracked(op->args[1]);
    arith::Analyzer analyzer;
    auto validate = [&](const BufferRegion &region) {
      const Buffer &buffer = region->buffer;
      ICHECK_EQ(buffer.scope(), "shared.rsram");
      ICHECK_EQ(buffer->dtype, DataType::Float(32));
      // Pipeline injection can prepend a version slot to the original row.
      size_t rank = buffer->shape.size();
      ICHECK(rank == 1 || rank == 2);
      ICHECK_EQ(region->region.size(), rank);
      if (rank == 2) {
        ICHECK(analyzer.CanProveEqual(region->region[0]->extent, 1));
        MarkVisitedExprTree(region->region[0]->extent);
        MarkVisitedExprTree(buffer->shape[0]);
      }
      const auto &row = region->region.back();
      const auto *length = buffer->shape.back().as<IntImmNode>();
      ICHECK(length && length->value > 0 && length->value <= 4096 &&
             length->value % 128 == 0);
      ICHECK(analyzer.CanProveEqual(row->min, 0) &&
             analyzer.CanProveEqual(row->extent, buffer->shape.back()));
      ICHECK(buffer->strides.empty() && is_zero(buffer->elem_offset));
      MarkVisitedExprTree(row->min);
      MarkVisitedExprTree(row->extent);
      MarkVisitedExprTree(buffer->shape.back());
      const BufferBinding &binding = LookupBuffer(buffer);
      const auto &type = binding.buffer_type;
      ICHECK_EQ(type.layout_dim_levels.size(), rank);
      const size_t row_modes = type.layout_dim_levels.back();
      ICHECK_GT(row_modes, 0U);
      ICHECK_LE(row_modes, type.layout_hstride.size());
      ICHECK_EQ(type.layout_hshape.size(), type.layout_hstride.size());
      PrimExpr stride = Integer(1);
      for (size_t i = type.layout_hstride.size() - row_modes;
           i < type.layout_hstride.size(); ++i) {
        // Once the inner modes cover the row, outer coordinates stay zero.
        if (analyzer.CanProve(stride >= row->extent))
          break;
        ICHECK(analyzer.CanProveEqual(type.layout_hstride[i], stride) ||
               analyzer.CanProveEqual(type.layout_hshape[i], 1))
            << "Sunmmio cumsum requires a contiguous row";
        stride = stride * type.layout_hshape[i];
      }
      return length->value;
    };
    int64_t length = validate(source);
    ICHECK_EQ(length, validate(destination));
    ICHECK(!source->buffer->data.same_as(destination->buffer->data) ||
           source->buffer.same_as(destination->buffer));
    const DataType dtype = DataType::Float(32);
    const SunMMIOType tile_type = MakeTileType(dtype, {128});
    const SunMMIOType view_type = MakeTileViewType(dtype, {128});
    auto view = [&](const BufferRegion &region, int64_t segment) {
      const BufferBinding &binding = LookupBuffer(region->buffer);
      SunMMIOValue mem{dtype, binding.handle, binding.buffer_type};
      std::vector<SunMMIOValue> indices;
      if (region->region.size() == 2)
        indices.push_back(EvalExpr(region->region[0]->min));
      int64_t row_axis = indices.size();
      indices.push_back(EmitConstIndex(segment));
      return builder_->GetPartitionedTileView(NewValueName(), mem, indices,
                                              {row_axis}, view_type, dtype);
    };
    SunMMIOValue carry = EvalExpr(make_const(dtype, 0.0f));
    SunMMIOValue zero =
        builder_->TileFill(NewValueName(), carry, tile_type, dtype);
    // Bounded static scan. Each segment is loaded once and stored once; all
    // seven stages remain tile SSA. Carry is FP32 and never round-trips SRAM.
    for (int64_t segment = 0; segment < length / 128; ++segment) {
      SunMMIOValue input_view = view(source, segment);
      SunMMIOValue x = builder_->TileLoad(NewValueName(), input_view, tile_type,
                                          std::nullopt, std::nullopt, dtype);
      for (int64_t distance : {1, 2, 4, 8, 16, 32, 64}) {
        SunMMIOValue part =
            builder_->TileSlice(NewValueName(), x, {EmitConstIndex(0)},
                                MakeTileType(dtype, {128 - distance}), dtype);
        SunMMIOValue shifted = builder_->TileInsertSlice(
            NewValueName(), zero, part, {EmitConstIndex(distance)}, tile_type,
            dtype);
        x = builder_->Binary(NewValueName(), BinaryOp::kAdd,
                             GetArithmeticFlavor(dtype), x, shifted, tile_type,
                             dtype);
      }
      SunMMIOValue broadcast =
          builder_->TileFill(NewValueName(), carry, tile_type, dtype);
      SunMMIOValue out = builder_->Binary(NewValueName(), BinaryOp::kAdd,
                                          GetArithmeticFlavor(dtype), x,
                                          broadcast, tile_type, dtype);
      carry = builder_->TilePick(NewValueName(), out, {EmitConstIndex(127)},
                                 MapType(dtype), dtype);
      builder_->TileStore(out, view(destination, segment), std::nullopt);
    }
    return SunMMIOValue{op->dtype, "", MapType(op->dtype)};
  } else if (callee == "tl.device_lib") {
    const auto *name = op->args[0].as<StringImmNode>();
    ICHECK(name);
    MarkVisitedNodeType(name->GetTypeKey());
    callee = "tl.device_lib." + std::string(name->value);
    size_t region_end = name->value == "topk" ? 4 : 3;
    for (size_t i = 1; i < region_end; ++i) {
      if (name->value == "topk") {
        auto region = NormalizeRegionTracked(op->args[i]);
        auto layout = builder_->LookupLayout(region->buffer);
        bool zz = layout.defined() &&
                  tl::sunmmio::GetZZBlockShape(layout.value()).has_value();
        if (!zz) {
          int lanes = tl::GetSunmmioTileProcessorConfig(target_).register_bits /
                      region->buffer->dtype.bits();
          const auto *cols = region->region.back()->extent.as<IntImmNode>();
          ICHECK(cols && cols->value % lanes == 0)
              << "T.topk row-major region width must be vector aligned ("
              << lanes << " elements)";
        }
      }
      operands.push_back(EmitRegionCall(op->args[i], /*byte_offset=*/0,
                                        /*copy_operand=*/nullptr,
                                        /*use_layout_covered_shape=*/false,
                                        /*preserve_region_rank=*/true,
                                        /*allow_rank3=*/false,
                                        /*exact_device_lib_region=*/true));
    }
    if (name->value == "topk") {
      operands.push_back(EvalExpr(op->args[4]));
    }
  } else if (callee == "tl.mx_pack") {
    return EmitMXPackOrUnpack(op, /*is_pack=*/true);
  } else if (callee == "tl.mx_unpack") {
    return EmitMXPackOrUnpack(op, /*is_pack=*/false);
  } else if (callee == "tl.barrier_init" ||
             callee == "tl.barrier_arrive_and_wait") {
    ICHECK_GE(op->args.size(), 1U)
        << callee << " expects participant_mask argument";
    const PrimExpr &mask = op->args[0];
    attrs[SunMMIOCallAttrKey::kBarrierMaskKey] =
        TVMScriptPrinter::Script(mask, std::nullopt);
    if (const auto *imm = mask.as<IntImmNode>()) {
      MarkVisitedNodeType(imm->GetTypeKey());
      int64_t mask_value = static_cast<int64_t>(imm->value);
      if (mask_value >= 0) {
        attrs[SunMMIOCallAttrKey::kParticipantMask] = mask_value;
      }
    } else {
      operands.push_back(EvalExpr(mask));
    }
    std::vector<int64_t> candidate_masks;
    for (size_t i = 1; i < op->args.size(); ++i) {
      const auto *imm = op->args[i].as<IntImmNode>();
      ICHECK(imm) << callee << " candidate masks must be IntImm";
      MarkVisitedNodeType(imm->GetTypeKey());
      int64_t candidate_mask = static_cast<int64_t>(imm->value);
      if (std::find(candidate_masks.begin(), candidate_masks.end(),
                    candidate_mask) == candidate_masks.end()) {
        candidate_masks.push_back(candidate_mask);
      }
    }
    if (!candidate_masks.empty()) {
      attrs[SunMMIOCallAttrKey::kCandidateMasks] = std::move(candidate_masks);
    }
  } else if (callee == "tl.sunmmio_sync") {
    ICHECK_EQ(op->args.size(), 1U)
        << "tl.sunmmio_sync expects one constant unit mask";
    const auto *units = op->args[0].as<IntImmNode>();
    ICHECK(units) << "tl.sunmmio_sync unit mask must be an IntImm";
    ICHECK_GE(units->value, 0)
        << "tl.sunmmio_sync unit mask must be non-negative";
    MarkVisitedNodeType(units->GetTypeKey());
    attrs[SunMMIOCallAttrKey::kSyncUnits] = static_cast<int64_t>(units->value);
    if (op->annotations.count(tl::kSunmmioTileWait))
      attrs[tl::kSunmmioTileWait] = true;
  } else if (callee == "tl.dma_copy") {
    ICHECK_EQ(op->args.size(), 4)
        << "tl.dma_copy expects src region, dst region, src_offset_byte, "
           "and odma_unit";
    auto count_tiled_dims = [](const PrimExpr &region_expr) -> int {
      BufferRegion region = tl::NormalizeToBufferRegion(region_expr);
      int count = 0;
      for (const Range &range : region->region) {
        const auto *extent_imm = range->extent.as<IntImmNode>();
        ICHECK(extent_imm) << "tl.dma_copy region extent must be IntImm";
        if (extent_imm->value != 1) {
          ++count;
        }
      }
      return count;
    };

    int src_tiled_dims = count_tiled_dims(op->args[0]);
    int dst_tiled_dims = count_tiled_dims(op->args[1]);

    const auto *src_offset_imm = op->args[2].as<IntImmNode>();
    ICHECK(src_offset_imm)
        << "tl.dma_copy src_offset_byte must be a constant IntImm";
    int64_t src_offset_byte = static_cast<int64_t>(src_offset_imm->value);
    ICHECK_GE(src_offset_byte, 0)
        << "tl.dma_copy src_offset_byte must be non-negative";
    MarkVisitedNodeType(src_offset_imm->GetTypeKey());

    operands.reserve(2);

    ICHECK(TryConsumeSunmmioOdmaUnit(op->args[3], &attrs))
        << "tl.dma_copy expects fourth argument to be tl.odma_unit";

    operands.push_back(EmitRegionCall(op->args[0], src_offset_byte, "source"));
    operands.push_back(EmitRegionCall(op->args[1], 0, "destination"));
  } else if (callee == "tl.sunmmio_layout_transform") {
    ICHECK_EQ(op->args.size(), 3)
        << "tl.sunmmio_layout_transform expects src region, dst region, and "
           "odma_unit";
    struct LayoutTransformRegionInfo {
      int rank{0};
      int tiled_dims{0};
      bool is_full_region{true};
    };
    auto get_region_info =
        [](const PrimExpr &region_expr) {
          BufferRegion region = tl::NormalizeToBufferRegion(region_expr);
          LayoutTransformRegionInfo info;
          info.rank = static_cast<int>(region->region.size());
          for (size_t dim = 0; dim < region->region.size(); ++dim) {
            const Range &range = region->region[dim];
            const auto *extent_imm = range->extent.as<IntImmNode>();
            ICHECK(extent_imm)
                << "tl.sunmmio_layout_transform region extent must be IntImm";
            if (extent_imm->value != 1) {
              ++info.tiled_dims;
            }
            const auto *min_imm = range->min.as<IntImmNode>();
            const auto *shape_imm = region->buffer->shape[dim].as<IntImmNode>();
            info.is_full_region = info.is_full_region && min_imm &&
                                  min_imm->value == 0 && shape_imm &&
                                  shape_imm->value == extent_imm->value;
          }
          return info;
        };

    LayoutTransformRegionInfo src_info = get_region_info(op->args[0]);
    LayoutTransformRegionInfo dst_info = get_region_info(op->args[1]);
    auto is_singleton_1d_region = [](const LayoutTransformRegionInfo &info) {
      return info.rank == 1 && info.tiled_dims == 0;
    };
    bool is_2d_transform = src_info.tiled_dims == 2 && dst_info.tiled_dims == 2;
    bool is_unit_axis_2d_transform =
        src_info.rank == 2 && dst_info.rank == 2 && src_info.tiled_dims == 1 &&
        dst_info.tiled_dims == 1 && src_info.is_full_region &&
        dst_info.is_full_region;
    bool is_singleton_1d_transform =
        is_singleton_1d_region(src_info) && is_singleton_1d_region(dst_info);
    ICHECK(is_2d_transform || is_unit_axis_2d_transform ||
           is_singleton_1d_transform)
        << "tl.sunmmio_layout_transform expects source and destination "
           "regions to both have exactly 2 tiled dims, to be full rank-2 "
           "unit-axis regions, or to both be rank-1 singleton regions; got "
           "source rank="
        << src_info.rank << ", tiled dims=" << src_info.tiled_dims
        << ", destination rank=" << dst_info.rank
        << ", tiled dims=" << dst_info.tiled_dims;

    operands.reserve(2);
    operands.push_back(
        EmitRegionCall(op->args[0], /*byte_offset=*/0, "source",
                       /*use_layout_covered_shape=*/is_unit_axis_2d_transform,
                       /*preserve_region_rank=*/is_unit_axis_2d_transform));
    operands.push_back(
        EmitRegionCall(op->args[1], /*byte_offset=*/0, "destination",
                       /*use_layout_covered_shape=*/is_unit_axis_2d_transform,
                       /*preserve_region_rank=*/is_unit_axis_2d_transform));

    ICHECK(TryConsumeSunmmioOdmaUnit(op->args[2], &attrs))
        << "tl.sunmmio_layout_transform expects third argument to be "
           "tl.odma_unit";
  } else if (callee == "tl.sunmmio_transpose") {
    ICHECK_EQ(op->args.size(), 3)
        << "tl.sunmmio_transpose expects src region, dst region, and "
           "odma_unit";
    auto validate_region = [](const PrimExpr &region_expr,
                              const char *operand) {
      BufferRegion region = tl::NormalizeToBufferRegion(region_expr);
      ICHECK_EQ(region->region.size(), 2U)
          << "tl.sunmmio_transpose " << operand << " region must be rank-2";
      for (const Range &range : region->region) {
        const auto *extent = range->extent.as<IntImmNode>();
        ICHECK(extent) << "tl.sunmmio_transpose region extents must be IntImm";
        ICHECK_GT(extent->value, 1)
            << "tl.sunmmio_transpose requires two tiled dimensions";
      }
    };
    validate_region(op->args[0], "source");
    validate_region(op->args[1], "destination");

    operands.reserve(2);
    operands.push_back(EmitRegionCall(op->args[0]));
    operands.push_back(EmitRegionCall(op->args[1]));
    ICHECK(TryConsumeSunmmioOdmaUnit(op->args[2], &attrs))
        << "tl.sunmmio_transpose expects third argument to be tl.odma_unit";
  } else if (callee == "tir.bitwise_and" || callee == "tir.bitwise_or" ||
             callee == "tir.bitwise_xor" || callee == "tir.shift_left" ||
             callee == "tir.shift_right") {
    ICHECK_EQ(op->args.size(), 2) << callee << " expects exactly two arguments";
    if (callee == "tir.bitwise_and") {
      return EmitBinary("and", op->args[0], op->args[1], op->dtype);
    }
    if (callee == "tir.bitwise_or") {
      return EmitBinary("or", op->args[0], op->args[1], op->dtype);
    }
    if (callee == "tir.bitwise_xor") {
      return EmitBinary("xor", op->args[0], op->args[1], op->dtype);
    }
    if (callee == "tir.shift_left") {
      return EmitBinary("shl", op->args[0], op->args[1], op->dtype);
    }
    return EmitBinary("shr", op->args[0], op->args[1], op->dtype);
  } else if (callee == "tl.broadcast_") {
    size_t fixed_and_source_args = op->args.size();
    ICHECK(fixed_and_source_args > 0 &&
           TryConsumeSunmmioOdmaUnit(op->args.back(), &attrs))
        << "tl.broadcast_ expects tl.odma_unit as its final argument";
    --fixed_and_source_args;
    ICHECK(fixed_and_source_args ==
               static_cast<size_t>(tl::kBroadcastArgCount) ||
           fixed_and_source_args ==
               static_cast<size_t>(tl::kBroadcastArgCount + 1))
        << "tl.broadcast_ expects src region, dst region, direction, "
           "send/recv/lane masks, barrier peer mask, src_offset_byte, "
           "optional src_core, and odma_unit";

    const auto *direction_imm =
        op->args[tl::kBroadcastArgDirection].as<IntImmNode>();
    ICHECK(direction_imm)
        << "tl.broadcast_ direction must be a constant IntImm";
    int64_t direction = static_cast<int64_t>(direction_imm->value);
    ICHECK(direction == 0 || direction == 1)
        << "tl.broadcast_ MLIR lowering only supports direction 0 or 1, got "
        << direction;
    MarkVisitedNodeType(direction_imm->GetTypeKey());

    int64_t src_offset_byte = 0;
    const auto *src_offset_imm =
        op->args[tl::kBroadcastArgSrcOffsetByte].as<IntImmNode>();
    ICHECK(src_offset_imm)
        << "tl.broadcast_ src_offset_byte must be a constant IntImm";
    src_offset_byte = static_cast<int64_t>(src_offset_imm->value);
    ICHECK_GE(src_offset_byte, 0)
        << "tl.broadcast_ src_offset_byte must be non-negative";
    MarkVisitedNodeType(src_offset_imm->GetTypeKey());

    bool allow_rank3 = false;
    if (auto value = op->annotations.Get(tl::kAttrAllowRank3Multicast)) {
      const auto *allow_rank3_imm = value->as<IntImmNode>();
      ICHECK(allow_rank3_imm)
          << tl::kAttrAllowRank3Multicast << " must be an IntImm";
      allow_rank3 = allow_rank3_imm->value != 0;
    }

    operands.reserve(5);
    operands.push_back(
        EmitRegionCall(op->args[tl::kBroadcastArgSrc], src_offset_byte,
                       /*copy_operand=*/nullptr,
                       /*use_layout_covered_shape=*/false,
                       /*preserve_region_rank=*/false, allow_rank3));
    operands.push_back(
        EmitRegionCall(op->args[tl::kBroadcastArgDst], /*byte_offset=*/0,
                       /*copy_operand=*/nullptr,
                       /*use_layout_covered_shape=*/false,
                       /*preserve_region_rank=*/false, allow_rank3));
    operands.push_back(EvalExpr(op->args[tl::kBroadcastArgSendMask]));
    operands.push_back(EvalExpr(op->args[tl::kBroadcastArgRecvMask]));
    const PrimExpr &lane_mask = op->args[tl::kBroadcastArgLaneMask];
    const auto *lane_mask_imm = lane_mask.as<IntImmNode>();
    bool has_lane_mask = !lane_mask_imm || lane_mask_imm->value != -1;
    attrs[SunMMIOCallAttrKey::kHasLaneMask] = has_lane_mask;
    if (has_lane_mask) {
      operands.push_back(EvalExpr(lane_mask));
    }

    auto barrier_mask = op->annotations.Get(tl::kCommBarrierMaskAttr);
    ICHECK(barrier_mask) << "tl.broadcast_ is missing its planned barrier mask";
    PrimExpr participant_mask = Downcast<PrimExpr>(barrier_mask.value());
    attrs[SunMMIOCallAttrKey::kBarrierMaskKey] =
        TVMScriptPrinter::Script(participant_mask, std::nullopt);
    if (const auto *imm = participant_mask.as<IntImmNode>()) {
      MarkVisitedNodeType(imm->GetTypeKey());
      ICHECK_GE(imm->value, 0);
      attrs[SunMMIOCallAttrKey::kParticipantMask] =
          static_cast<int64_t>(imm->value);
      attrs[SunMMIOCallAttrKey::kHasDynamicParticipantMask] = false;
    } else {
      operands.push_back(EvalExpr(participant_mask));
      attrs[SunMMIOCallAttrKey::kHasDynamicParticipantMask] = true;
    }
    if (auto candidates =
            op->annotations.Get(tl::kCommBarrierCandidateMasksAttr)) {
      std::vector<int64_t> values;
      for (const Integer &candidate :
           Downcast<Array<Integer>>(candidates.value())) {
        values.push_back(candidate.IntValue());
      }
      attrs[SunMMIOCallAttrKey::kCandidateMasks] = std::move(values);
    }
    if (op->annotations.count(tl::kSunmmioBatchBarrier))
      attrs[tl::kSunmmioBatchBarrier] = true;
    attrs[SunMMIOCallAttrKey::kMcastBatchEnd] =
        op->annotations.count(tl::kCommMcastBatchEndAttr) != 0;
    attrs[SunMMIOCallAttrKey::kPutBroadcast] =
        op->annotations.count(tl::kCommPutBroadcastAttr) != 0;
    if (auto deferred = op->annotations.Get(tl::kCommMcastDeferredSyncAttr)) {
      attrs[SunMMIOCallAttrKey::kMcastDeferredSync] =
          Downcast<Integer>(*deferred).IntValue();
    }
    if (auto shared = op->annotations.Get(tl::kCommSharedMcastBarrierAttr)) {
      attrs[SunMMIOCallAttrKey::kSharedMcastBarrier] =
          Downcast<Integer>(*shared).IntValue();
    }

    attrs[SunMMIOCallAttrKey::kDirection] =
        std::string(direction == 0 ? "row" : "col");
  } else if (callee == "tl.mma_sunmmio") {
    bool has_final_out = tl::MmaSunmmioHasFinalOut(op);
    auto parse_bool_arg = [&](const PrimExpr &arg,
                              const char *arg_name) -> bool {
      const auto *imm = arg.as<IntImmNode>();
      ICHECK(imm) << arg_name << " must be a constant bool";
      ICHECK(imm->dtype.is_bool()) << arg_name << " must have bool dtype";
      return imm->value != 0;
    };
    auto parse_byte_offset = [&](const PrimExpr &arg, const char *name) {
      const auto *imm = arg.as<IntImmNode>();
      ICHECK(imm) << "tl.mma_sunmmio " << name << " must be a constant IntImm";
      int64_t offset = static_cast<int64_t>(imm->value);
      ICHECK_GE(offset, 0) << "tl.mma_sunmmio " << name
                           << " must be non-negative";
      MarkVisitedNodeType(imm->GetTypeKey());
      return offset;
    };
    int64_t acc_offset_byte = parse_byte_offset(op->args[6], "acc_offset_byte");

    operands.reserve(4);
    operands.push_back(EmitRegionCall(op->args[0], /*byte_offset=*/0,
                                      /*copy_operand=*/nullptr,
                                      /*use_layout_covered_shape=*/false,
                                      /*preserve_region_rank=*/true));
    operands.push_back(EmitRegionCall(op->args[1], /*byte_offset=*/0,
                                      /*copy_operand=*/nullptr,
                                      /*use_layout_covered_shape=*/false,
                                      /*preserve_region_rank=*/true));
    operands.push_back(EmitRegionCall(op->args[2], acc_offset_byte,
                                      /*copy_operand=*/nullptr,
                                      /*use_layout_covered_shape=*/false,
                                      /*preserve_region_rank=*/true));

    MarkVisitedNodeType(op->args[5]->GetTypeKey());
    arith::Analyzer analyzer;
    PrimExpr accumulate = analyzer.Simplify(tir::Not(op->args[5]));
    SunMMIOType bool_ty{SunMMIOType::Kind::kScalar, DataType::Bool(), 1, {}};
    operands.push_back(
        EnsureType(EvalExpr(accumulate), bool_ty, DataType::Bool()));

    attrs[SunMMIOCallAttrKey::kTransA] =
        parse_bool_arg(op->args[3], "tl.mma_sunmmio transA");
    attrs[SunMMIOCallAttrKey::kTransB] =
        parse_bool_arg(op->args[4], "tl.mma_sunmmio transB");

    if (has_final_out) {
      const PrimExpr &out_region = op->args[tl::kMmaSunmmioArgFinalOut];
      const PrimExpr &write_final_out =
          op->args[tl::kMmaSunmmioArgWriteFinalOut];
      ICHECK(write_final_out.dtype().is_bool() &&
             write_final_out.dtype().is_scalar())
          << "tl.mma_sunmmio write_final_out must have scalar bool dtype";
      int64_t final_out_offset_byte = parse_byte_offset(
          op->args[tl::kMmaSunmmioArgFinalOutOffset], "final_out_offset_byte");
      MarkVisitedExprTree(write_final_out);
      PrimExpr condition = analyzer.Simplify(write_final_out);
      const auto *write_imm = condition.as<IntImmNode>();
      if (write_imm && write_imm->value == 0) {
        MarkVisitedExprTree(out_region);
      } else {
        DataType ret_dtype = CanonicalizeSuvmDType(op->dtype);
        SunMMIOType ret_ty = MapType(ret_dtype);
        auto emit_dispatch = [&](const std::vector<SunMMIOValue> &args) {
          return builder_->Call(op->dtype.is_void() ? "" : NewValueName(),
                                callee, args, attrs, CallBucketName(bucket),
                                ret_dtype, ret_ty);
        };
        auto emit_final_dispatch = [&]() {
          std::vector<SunMMIOValue> final_operands = operands;
          final_operands[2] = EmitRegionCall(out_region, final_out_offset_byte,
                                             /*copy_operand=*/nullptr,
                                             /*use_layout_covered_shape=*/false,
                                             /*preserve_region_rank=*/true);
          const auto *accumulate_imm = accumulate.as<IntImmNode>();
          if (!accumulate_imm || accumulate_imm->value != 0) {
            final_operands.push_back(operands[2]);
          }
          return emit_dispatch(final_operands);
        };
        if (write_imm) {
          return emit_final_dispatch();
        }

        // Keep one MMA visible to the TIR scheduler. The two SUVM branches
        // can use different store tile types and merge their pending TC work.
        SunMMIOValue cond =
            EnsureType(EvalExpr(condition), bool_ty, DataType::Bool());
        builder_->BeginIf(cond, {});
        SunMMIOValue result = emit_final_dispatch();
        builder_->BeginElse();
        emit_dispatch(operands);
        builder_->EndIf();
        return result;
      }
    }

  } else {
    for (int i = 0, e = static_cast<int>(op->args.size()); i < e; ++i) {
      const PrimExpr &arg = op->args[i];
      if (TryConsumeSunmmioOdmaUnit(arg, &attrs)) {
        continue;
      }
      if (const auto *s = arg.as<StringImmNode>()) {
        MarkVisitedNodeType(s->GetTypeKey());
        continue;
      }
      operands.push_back(EvalExpr(arg));
    }
  }
  DataType ret_dtype = CanonicalizeSuvmDType(op->dtype);
  SunMMIOType ret_ty = MapType(ret_dtype);
  std::string result_name = op->dtype.is_void() ? "" : NewValueName();
  return builder_->Call(result_name, callee, operands, attrs,
                        CallBucketName(bucket), ret_dtype, ret_ty);
}

/*!
 * \brief Backend input invariants for generic SunMMIO codegen.
 *
 * This backend is not a generic TIR code generator. It expects the input to
 * have already been lowered into a SunMMIO-oriented form where tiled buffers
 * are accessed through tile-aware paths rather than generic element-wise
 * BufferLoad/BufferStore. Nodes such as BlockRealize, BufferRealize, and
 * DeclBuffer should normally have been eliminated or lowered before reaching
 * this layer. Likewise, generic BufferLoad/BufferStore on tiled buffers are
 * treated as pipeline violations unless intercepted by a dedicated tile-based
 * lowering path earlier in the pipeline.
 *
 * The generic SunMMIO codegen path is expected to handle control flow, scalar
 * and index expressions, loop structure, target intrinsics, and tile-aware
 * operations that have already been normalized into backend-expected forms.
 * Reaching unsupported structural nodes here should fail loudly so pipeline
 * regressions are caught early.
 */

[[noreturn]] void
CodeGenTileLangSunMMIO::UnsupportedStmt(const Object *op,
                                        const std::string &detail) const {
  // Generic SunMMIO codegen intentionally rejects pre-lowered structural forms.
  // Reaching unsupported nodes here indicates a pipeline invariant violation.
  std::ostringstream os;
  os << "CodeGenTileLangSunMMIO unsupported stmt: " << op->GetTypeKey();
  if (!detail.empty()) {
    os << " (" << detail << ")";
  }
  LOG(FATAL) << os.str();
  TVM_FFI_UNREACHABLE();
}

[[noreturn]] void
CodeGenTileLangSunMMIO::UnsupportedExpr(const Object *op,
                                        const std::string &detail) const {
  // Generic SunMMIO codegen intentionally rejects pre-lowered structural forms.
  // Reaching unsupported nodes here indicates a pipeline invariant violation.
  std::ostringstream os;
  os << "CodeGenTileLangSunMMIO unsupported expr: " << op->GetTypeKey();
  if (!detail.empty()) {
    os << " (" << detail << ")";
  }
  LOG(FATAL) << os.str();
  TVM_FFI_UNREACHABLE();
}
} // namespace codegen
} // namespace tvm
