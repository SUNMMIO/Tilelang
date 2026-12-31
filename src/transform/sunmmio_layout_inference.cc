/*!
 * \file transform/sunmmio_layout_inference.cc
 * \brief Standalone layout inference pass for the Sunmmio target.
 *
 * Assigns CuteLayout to every buffer and validates layout consistency
 * across operators. Does NOT rewrite IR — attaches layout_map and
 * global_layout_map as block annotations for downstream LowerTileOp.
 *
 * See docs/design/sunmmio_layout_inference.md for the full design.
 */

#include "sunmmio_layout_inference.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>
#include <tvm/tir/utils.h>

#include <deque>
#include <unordered_set>

#include "../layout/cute_layout.h"
#include "../layout/layout.h"
#include "../op/builtin.h"
#include "../op/comm.h"
#include "../op/copy.h"
#include "../op/operator.h"
#include "../op/region.h"
#include "../op/utils.h"
#include "../target/sunmmio_buffer_alias.h"
#include "../target/sunmmio_utils.h"
#include "../target/utils.h"
#include "common/attr.h"
#include "common/global_layout_utils.h"

namespace tvm {
namespace tl {

using namespace tir;

// ---------------------------------------------------------------------------
// SunmmioLayoutInferencePass — static entry point
// ---------------------------------------------------------------------------

PrimFunc SunmmioLayoutInferencePass::Run(PrimFunc f) {
  SunmmioLayoutInferencePass pass;
  f = NormalizeMXViewBindings(std::move(f));
  pass.mx_views_ = CollectMXViews(f->body);
  for (const auto &[_, info] : pass.mx_views_)
    pass.unresolved_fields_ |= !info.binding->annotations.count(kMXFieldLayout);

  // Extract target
  auto target_opt = f->GetAttr<Target>(tvm::attr::kTarget);
  ICHECK(target_opt.defined()) << "SunmmioLayoutInference: PrimFunc has no "
                                  "target attribute.";
  pass.target_ = target_opt.value();
  ICHECK(TargetIsSunmmio(pass.target_))
      << "SunmmioLayoutInference: target is not Sunmmio: "
      << pass.target_->str();

  // Phase 1: Collect operators, buffers, annotations, aliases
  pass.Collect(f);

  // Phase 2: Pre-seed immutable layouts (DRAM metadata + T.annotate_layout)
  pass.SeedImmutableLayouts(f);

  // Phase 3: kFree — scope-dependent defaults (baseline for all SRAM)
  pass.AssignDefaults();

  // Phase 4: kStrict — seed hard constraints (Gemm overrides defaults)
  pass.SeedStrictLayouts();

  // Phase 5: kCommon — BFS propagation (ops derive and override defaults)
  pass.PropagateBFS();

  pass.PreferCompactSingletonCopyLayouts();

  // Phase 5A: Alias propagation
  pass.PropagateAliases();

  if (pass.unresolved_fields_) {
    Map<Var, Array<PrimExpr>> shapes;
    Map<Var, Layout> layouts;
    Map<Var, Integer> offsets;
    auto infer =
        ffi::Function::GetGlobalRequired("tl.sunmmio.InferMXFieldDescriptors");
    std::unordered_map<const VarNode *, Array<Map<String, ObjectRef>>>
        descriptors;
    for (const auto &[handle, info] : pass.mx_views_) {
      const Buffer &parent = info.parent;
      ICHECK(parent.scope() == kSunmmioScopeRSRAM)
          << "T.mx_view requires its parent allocation in shared.rsram";
      Layout layout = pass.layout_entries_.at(parent).layout;
      auto analysis =
          sunmmio::AnalyzeMXLayout(layout, parent->dtype, &pass.analyzer_);
      ICHECK(analysis && analysis->kind != sunmmio::MXLayoutKind::kMXNNZ)
          << "T.mx_view supports MXZZ, MXZNZ and MX row-major layouts";
      if (!descriptors.count(parent->data.get())) {
        descriptors[parent->data.get()] =
            infer(pass.target_, parent, layout)
                .cast<Array<Map<String, ObjectRef>>>();
      }
      const auto &fields = descriptors.at(parent->data.get());
      shapes.Set(parent->data,
                 Downcast<Array<PrimExpr>>(fields[1].at("shape")));
      Var var = ffi::GetRef<Var>(handle);
      layouts.Set(parent->data, layout);
      layouts.Set(var, Downcast<Layout>(fields[info.field].at("layout")));
      offsets.Set(var, Downcast<Integer>(fields[info.field].at("byte_offset")));
    }
    f = ResolveMXViewShapes(std::move(f), shapes, layouts, offsets);
    return Run(std::move(f));
  }

  // Validate final transfer constraints, including immutable input layouts.
  pass.ValidateMXWeightTransfers();

  // Phase 6: Apply annotations to IR
  f = pass.ApplyToIR(std::move(f));
  if (!pass.mx_views_.empty())
    CheckMXViewResolved(f);
  return f;
}

// ---------------------------------------------------------------------------
// Phase 1: Collect
// ---------------------------------------------------------------------------

namespace {

bool IsCompatibleLayoutForInference(const Layout &lhs, const Layout &rhs,
                                    arith::Analyzer *analyzer) {
  if (IsSameLayout(lhs, rhs, analyzer)) {
    return true;
  }

  const auto *lhs_cute = lhs.as<CuteLayoutNode>();
  const auto *rhs_cute = rhs.as<CuteLayoutNode>();
  if (!lhs_cute || !rhs_cute) {
    return false;
  }

  Array<PrimExpr> lhs_logical_shape = lhs_cute->GetLogicalShape();
  Array<PrimExpr> rhs_logical_shape = rhs_cute->GetLogicalShape();
  Array<PrimExpr> lhs_mode_shape = lhs_cute->GetModeShape();
  Array<PrimExpr> rhs_mode_shape = rhs_cute->GetModeShape();
  Array<PrimExpr> lhs_mode_stride = lhs_cute->GetModeStride();
  Array<PrimExpr> rhs_mode_stride = rhs_cute->GetModeStride();
  Array<Integer> lhs_dim_levels = lhs_cute->GetDimLevels();
  Array<Integer> rhs_dim_levels = rhs_cute->GetDimLevels();

  if (lhs_logical_shape.size() != rhs_logical_shape.size() ||
      lhs_mode_shape.size() != rhs_mode_shape.size() ||
      lhs_mode_stride.size() != rhs_mode_stride.size() ||
      lhs_dim_levels.size() != rhs_dim_levels.size()) {
    return false;
  }
  for (size_t index = 0; index < lhs_logical_shape.size(); ++index) {
    if (!analyzer->CanProveEqual(lhs_logical_shape[index],
                                 rhs_logical_shape[index])) {
      return false;
    }
  }
  for (size_t index = 0; index < lhs_dim_levels.size(); ++index) {
    if (lhs_dim_levels[index].IntValue() != rhs_dim_levels[index].IntValue()) {
      return false;
    }
  }
  for (size_t index = 0; index < lhs_mode_shape.size(); ++index) {
    if (!analyzer->CanProveEqual(lhs_mode_shape[index],
                                 rhs_mode_shape[index])) {
      return false;
    }
    PrimExpr one = make_const(lhs_mode_shape[index].dtype(), 1);
    if (analyzer->CanProveEqual(lhs_mode_shape[index], one)) {
      continue;
    }
    if (!analyzer->CanProveEqual(lhs_mode_stride[index],
                                 rhs_mode_stride[index])) {
      return false;
    }
  }
  return true;
}

/*!
 * \brief IR visitor that collects TileOps, T.Tiles buffers,
 *        annotations, buffer aliases, and LetStmt bindings.
 */
class SunmmioIRCollector : public StmtExprVisitor {
public:
  SunmmioIRCollector(
      std::vector<TileOperator> *op_list,
      std::unordered_map<Buffer, std::vector<int>, ObjectPtrHash,
                         ObjectPtrEqual> *buffer_to_ops,
      std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> *sram_buffers,
      std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> *dram_buffers,
      std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> *tiles_buffers,
      Map<Var, Array<Buffer>> *buffer_data_to_buffers,
      LayoutMap *annotated_layout_map, Map<Var, PrimExpr> *let_var_to_expr)
      : op_list_(op_list), buffer_to_ops_(buffer_to_ops),
        sram_buffers_(sram_buffers), dram_buffers_(dram_buffers),
        tiles_buffers_(tiles_buffers),
        buffer_data_to_buffers_(buffer_data_to_buffers),
        annotated_layout_map_(annotated_layout_map),
        let_var_to_expr_(let_var_to_expr) {}

  void VisitStmt_(const BlockNode *op) final {
    // 1d: Collect allocated buffers for alias tracking (before reading
    // annotations so buffer_data_to_buffers_ is populated)
    for (const auto &buf : op->alloc_buffers) {
      RegisterBuffer(buf);
    }

    // 1c: Read T.annotate_layout from block annotations.
    // The annotation is stored as Map<Var, Layout> keyed by buffer->data.
    if (auto it = op->annotations.find(attr::kLayoutMap);
        it != op->annotations.end()) {
      if (auto lm = (*it).second.as<Map<Var, Layout>>()) {
        for (const auto &[var, layout] : lm.value()) {
          // Resolve Var → Buffer via buffer_data_to_buffers_
          if (buffer_data_to_buffers_->count(var)) {
            for (const auto &buf : (*buffer_data_to_buffers_)[var]) {
              annotated_layout_map_->Set(buf, layout);
            }
          }
        }
      }
    }

    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvaluateNode *op) final {
    if (auto call = op->value.as<Call>()) {
      auto tile_op = ParseOperator(call.value());
      if (tile_op.defined()) {
        int op_idx = static_cast<int>(op_list_->size());
        op_list_->push_back(tile_op);
        // Track all buffers this op accesses via call arg encodings
        // (tvm_access_ptr, tl.region, BufferLoad, etc.).
        // All buffers are allocated in the enclosing Block; the call args
        // are the single source of truth for buffer→op association —
        // consistent with the original layout_inference.cc approach.
        for (const auto &arg : call.value()->args) {
          auto buf = GetBufferFromArg(arg);
          if (buf.defined()) {
            auto &ops = (*buffer_to_ops_)[buf.value()];
            if (ops.empty() || ops.back() != op_idx) {
              ops.push_back(op_idx);
            }
          }
        }
        inside_tileop_ = true;
        StmtExprVisitor::VisitStmt_(op);
        inside_tileop_ = false;
        return;
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const LetStmtNode *op) final {
    let_var_to_expr_->Set(op->var, op->value);
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode *op) final {
    bool was_in_tiles = inside_tiles_loop_;
    inside_tiles_loop_ |= op->annotations.count(attr::tile_level_loop);
    StmtExprVisitor::VisitStmt_(op);
    inside_tiles_loop_ = was_in_tiles;
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    RegisterBuffer(op->buffer);
    if (!inside_tileop_) {
      // 1b: Track direct accesses outside tile operators.
      if (IsSunmmioSramScope(op->buffer.scope())) {
        if (inside_tiles_loop_) {
          tiles_buffers_->insert(op->buffer);
        }
        // Register with sentinel op index -1
        if (buffer_to_ops_->find(op->buffer) == buffer_to_ops_->end()) {
          (*buffer_to_ops_)[op->buffer] = {-1};
        }
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    RegisterBuffer(op->buffer);
    if (!inside_tileop_) {
      if (IsSunmmioSramScope(op->buffer.scope())) {
        if (inside_tiles_loop_) {
          tiles_buffers_->insert(op->buffer);
        }
        if (buffer_to_ops_->find(op->buffer) == buffer_to_ops_->end()) {
          (*buffer_to_ops_)[op->buffer] = {-1};
        }
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  // Collect buffers from PrimFunc::buffer_map
  void CollectFuncBuffers(const PrimFunc &f) {
    for (const auto &[var, buf] : f->buffer_map) {
      RegisterBuffer(buf);
    }
  }

  void CollectBuffer(const Buffer &buffer) { RegisterBuffer(buffer); }

  void VisitStmt_(const DeclBufferNode *op) final {
    RegisterBuffer(op->buffer);
    StmtExprVisitor::VisitStmt_(op);
  }

private:
  /*!
   * \brief Extract a Buffer from a TileOp call argument.
   *
   * Handles tvm_access_ptr, tl.access_ptr, tl.region, and BufferLoad.
   */
  Optional<Buffer> GetBufferFromArg(const PrimExpr &expr) {
    // BufferLoad — direct buffer reference
    if (auto bl = expr.as<BufferLoadNode>()) {
      RegisterBuffer(bl->buffer);
      return bl->buffer;
    }
    auto call = expr.as<CallNode>();
    if (!call)
      return std::nullopt;
    // tvm_access_ptr or tl.access_ptr — extract data Var, look up buffer
    if (call->op.same_as(builtin::tvm_access_ptr())) {
      auto var_opt = call->args[1].as<Var>();
      if (var_opt.has_value()) {
        return LookupBufferByVar(var_opt.value());
      }
      return std::nullopt;
    }
    if (call->op.same_as(tl::access_ptr())) {
      if (!call->args.empty()) {
        if (auto load = call->args[0].as<BufferLoadNode>()) {
          RegisterBuffer(load->buffer);
          return load->buffer;
        }
      }
      return std::nullopt;
    }
    // tl.region — extract buffer from region descriptor
    if (call->op.same_as(RegionOp::Get())) {
      if (!call->args.empty()) {
        if (auto load = call->args[0].as<BufferLoadNode>()) {
          RegisterBuffer(load->buffer);
          return load->buffer;
        }
      }
      return std::nullopt;
    }
    return std::nullopt;
  }

  Optional<Buffer> LookupBufferByVar(const Var &var) {
    if (buffer_data_to_buffers_->count(var)) {
      const auto &buffers = (*buffer_data_to_buffers_)[var];
      if (!buffers.empty()) {
        return buffers[0];
      }
    }
    return std::nullopt;
  }

  void RegisterBuffer(const Buffer &buf) {
    if (all_buffers_.count(buf))
      return;
    all_buffers_.insert(buf);

    // Classify by scope
    if (IsSunmmioSramScope(buf.scope())) {
      sram_buffers_->insert(buf);
    } else if (buf.scope() == "global" || buf.scope().empty()) {
      dram_buffers_->insert(buf);
    }

    // 1d: Build alias groups
    if (buffer_data_to_buffers_->count(buf->data)) {
      auto arr = (*buffer_data_to_buffers_)[buf->data];
      arr.push_back(buf);
      buffer_data_to_buffers_->Set(buf->data, arr);
    } else {
      buffer_data_to_buffers_->Set(buf->data, {buf});
    }
  }

  std::vector<TileOperator> *op_list_;
  std::unordered_map<Buffer, std::vector<int>, ObjectPtrHash, ObjectPtrEqual>
      *buffer_to_ops_;
  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> *sram_buffers_;
  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> *dram_buffers_;
  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> *tiles_buffers_;
  Map<Var, Array<Buffer>> *buffer_data_to_buffers_;
  LayoutMap *annotated_layout_map_;
  Map<Var, PrimExpr> *let_var_to_expr_;

  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> all_buffers_;
  bool inside_tileop_ = false;
  bool inside_tiles_loop_ = false;
};

} // namespace

void SunmmioLayoutInferencePass::Collect(const PrimFunc &f) {
  SunmmioIRCollector collector(&op_list_, &buffer_to_ops_, &sram_buffers_,
                               &dram_buffers_, &tiles_buffers_,
                               &buffer_data_to_buffers_, &annotated_layout_map_,
                               &let_var_to_expr_);
  collector.CollectFuncBuffers(f);
  collector(f->body);
  for (const auto &[_, info] : mx_views_)
    collector.CollectBuffer(info.parent);
  if (unresolved_fields_) {
    for (const Buffer &buffer : sram_buffers_) {
      bool pending = mx_views_.count(buffer->data.get());
      for (const PrimExpr &extent : buffer->shape)
        pending |= HasMXShapePlaceholder(extent);
      if (!pending)
        continue;
      deferred_buffers_.insert(buffer);
      for (int i : buffer_to_ops_[buffer])
        if (i >= 0)
          deferred_ops_.insert(i);
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 2: Pre-seed immutable layouts
// ---------------------------------------------------------------------------

void SunmmioLayoutInferencePass::SeedImmutableLayouts(const PrimFunc &f) {
  if (!unresolved_fields_) {
    for (const auto &[handle, info] : mx_views_) {
      TryAssign(info.parent,
                Downcast<Layout>(info.binding->annotations.at(kMXParentLayout)),
                InferLevel::kStrict, -1, true);
      Var var = ffi::GetRef<Var>(handle);
      if (buffer_data_to_buffers_.count(var))
        for (const Buffer &field : buffer_data_to_buffers_[var])
          TryAssign(
              field,
              Downcast<Layout>(info.binding->annotations.at(kMXFieldLayout)),
              InferLevel::kStrict, -1, true);
    }
  }
  // 2a: DRAM layouts from tensor_meta
  PopulateGlobalBufferLayouts(f, target_, &global_layout_map_);

  for (const auto &buf : dram_buffers_) {
    if (global_layout_map_.count(buf)) {
      TryAssign(buf, global_layout_map_[buf], InferLevel::kStrict, -1,
                /*immutable=*/true);
    } else {
      // No metadata — default to row-major
      auto row_major = sunmmio::IsMXDType(buf->dtype)
                           ? sunmmio::MakeMXRowMajor(buf->shape, buf->dtype)
                           : sunmmio::MakeRowMajor(buf->shape);
      global_layout_map_.Set(buf, row_major);
      TryAssign(buf, row_major, InferLevel::kStrict, -1, /*immutable=*/true);
    }
  }

  // 2b: User-annotated layouts from T.annotate_layout
  for (const auto &[buf, layout] : annotated_layout_map_) {
    ICHECK(!mx_views_.count(buf->data.get()))
        << "MX field layouts are derived from the parent and cannot be "
           "annotated";
    if (global_layout_map_.count(buf)) {
      const Layout &global = global_layout_map_[buf];
      const auto *annotated = layout.as<CuteLayoutNode>();
      if (buf->shape.size() == 1 && !sunmmio::IsMXDType(buf->dtype) &&
          annotated && annotated->GetModeShape().size() == 1 &&
          is_one(annotated->GetModeStride()[0]) &&
          StructuralEqual()(layout->InputShape(), global->InputShape()) &&
          IsSameLayout(global, sunmmio::MakeAlignedRowMajor(
                                   buf->shape, buf->dtype, 1024))) {
        continue;
      }
    }
    TryAssign(buf, layout, InferLevel::kStrict, -1, /*immutable=*/true);
  }
  // A shape-changing RSRAM declaration is a view of the same bytes.
  // Seeding independent defaults would give a flat allocation row-major
  // order and its matrix alias ZZ order, without any layout transform.
  // Reserve dense layouts before seeding operators, so conflicting GEMM or
  // user constraints are diagnosed by the normal immutable-layout checks.
  for (const auto &[var, buffers] : buffer_data_to_buffers_) {
    if (buffers.size() < 2 || buffers[0].scope() != kSunmmioScopeRSRAM)
      continue;
    const Buffer &root = buffers[0];
    // A one-dimensional slice keeps its coordinate system. Leave it to
    // ordinary alias propagation and the consuming operation's range checks.
    // A matrix reshape instead needs a common byte order for every view.
    bool reshape = false;
    for (const auto &buf : buffers) {
      if (root->shape.size() == 1 && buf->shape.size() == 1)
        continue;
      reshape |= !StructuralEqual()(root->shape, buf->shape);
    }
    if (!reshape)
      continue;
    auto backing = sunmmio::MakeRowMajor(root->shape);
    for (const auto &buf : buffers) {
      ICHECK(buf.scope() == kSunmmioScopeRSRAM &&
             !sunmmio::IsMXDType(buf->dtype) &&
             !mx_views_.count(buf->data.get()) &&
             CanAdaptSunmmioAliasLayout(root, backing, buf))
          << "RSRAM DeclBuffer must be a full dense view of the same dtype "
             "at offset zero: "
          << root->name << " -> " << buf->name;
      TryAssign(buf, sunmmio::MakeRowMajor(buf->shape), InferLevel::kStrict, -1,
                /*immutable=*/true);
    }
  }

  if (!unresolved_fields_) {
    for (const TileOperator &op : op_list_) {
      const auto *copy = op.as<CopyNode>();
      if (!copy)
        continue;
      for (const auto &[field, peer] : {std::make_pair(copy->src, copy->dst),
                                        std::make_pair(copy->dst, copy->src)}) {
        auto view = mx_views_.find(field->data.get());
        if (view == mx_views_.end() || mx_views_.count(peer->data.get()) ||
            layout_entries_.count(peer) || peer.scope() != kSunmmioScopeRSRAM)
          continue;
        Layout parent_layout = Downcast<Layout>(
            view->second.binding->annotations.at(kMXParentLayout));
        auto parent = sunmmio::AnalyzeMXLayout(
            parent_layout, view->second.parent->dtype, &analyzer_);
        if (view->second.field == 1 ||
            parent->kind == sunmmio::MXLayoutKind::kRowMajor) {
          TryAssign(
              peer,
              sunmmio::MakeAlignedRowMajor(
                  peer->shape, peer->dtype,
                  GetSunmmioTileProcessorConfig(target_).rsram_align_bytes),
              InferLevel::kCommon, -1);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 3: kFree — scope-dependent defaults (baseline for all SRAM)
// ---------------------------------------------------------------------------

void SunmmioLayoutInferencePass::AssignDefaults() {
  // Assign scope-dependent defaults as a kFree baseline for every SRAM
  // buffer that doesn't already have a layout (from Phase 2 immutables).
  // These can be overridden by kStrict (Phase 4) or kCommon (Phase 5).
  for (const auto &buf : sram_buffers_) {
    if (deferred_buffers_.count(buf))
      continue;
    if (layout_entries_.count(buf))
      continue;

    String scope = buf.scope();
    int rank = static_cast<int>(buf->shape.size());

    if (rank >= 2) {
      Array<Integer> axes{Integer(rank - 2), Integer(rank - 1)};
      if (sunmmio::IsMXDType(buf->dtype)) {
        TryAssign(buf, sunmmio::MakeMXZZ(buf->shape, axes, buf->dtype),
                  InferLevel::kFree, -1);
      } else {
        auto block_shape = GetSunmmioLayoutBlockShape(target_, buf->dtype);
        TryAssign(buf, sunmmio::MakeZZ(buf->shape, axes, block_shape),
                  InferLevel::kFree, -1);
      }
    } else {
      // rank < 2 is only legal for RSRAM; ASRAM/WSRAM require rank-2 tensors.
      ICHECK(scope == kSunmmioScopeRSRAM)
          << "Sunmmio " << scope << " buffer '" << buf->name << "' has rank "
          << rank << "; ASRAM/WSRAM only accept rank-2 tensors.";
      // RSRAM row-major must be alignment-padded so each row is RSRAM-aligned.
      int align_bytes =
          GetSunmmioTileProcessorConfig(target_).rsram_align_bytes;
      TryAssign(
          buf,
          sunmmio::MakeAlignedRowMajor(buf->shape, buf->dtype, align_bytes),
          InferLevel::kFree, -1);
    }
  }

  // Final check: every SRAM buffer must have a layout
  for (const auto &buf : sram_buffers_) {
    if (deferred_buffers_.count(buf))
      continue;
    ICHECK(layout_entries_.count(buf))
        << "SunmmioLayoutInference: Buffer " << buf->name
        << " (scope=" << buf.scope() << ") has no layout after inference.";
  }
}

// ---------------------------------------------------------------------------
// Phase 4: kStrict — seed hard constraints
// ---------------------------------------------------------------------------

void SunmmioLayoutInferencePass::SeedStrictLayouts() {
  for (int i = 0; i < static_cast<int>(op_list_.size()); ++i) {
    if (deferred_ops_.count(i))
      continue;
    auto args = BuildInferArgs();
    auto updates = op_list_[i]->InferLayout(args, InferLevel::kStrict);
    for (const auto &[buf, layout] : updates) {
      TryAssign(buf, layout, InferLevel::kStrict, i);
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 5: kCommon — BFS propagation
// ---------------------------------------------------------------------------

void SunmmioLayoutInferencePass::PropagateBFS() {
  int num_ops = static_cast<int>(op_list_.size());
  std::deque<int> queue;
  std::vector<bool> in_queue(num_ops, false);

  // Seed the queue: any op touching a buffer with a known layout
  for (int i = 0; i < num_ops; ++i) {
    for (const auto &[buf, ops] : buffer_to_ops_) {
      for (int op_idx : ops) {
        if (op_idx == i && layout_entries_.count(buf)) {
          if (!in_queue[i]) {
            queue.push_back(i);
            in_queue[i] = true;
          }
        }
      }
    }
  }

  // Helper: enqueue all ops touching a buffer (except the current one)
  auto enqueue_neighbors = [&](const Buffer &buf, int exclude_op) {
    if (buffer_to_ops_.count(buf)) {
      for (int j : buffer_to_ops_[buf]) {
        if (j >= 0 && j != exclude_op && !in_queue[j]) {
          queue.push_back(j);
          in_queue[j] = true;
        }
      }
    }
  };

  while (!queue.empty()) {
    int op_idx = queue.front();
    queue.pop_front();
    in_queue[op_idx] = false;
    if (deferred_ops_.count(op_idx))
      continue;

    // Generic kCommon via operator InferLayout.
    // Each op returns layout assignments for its operands (or {} if it has
    // nothing to propose). MX weight requirements also propagate through
    // copies; other copies retain their layout-transform lowering policy.
    auto args = BuildInferArgs();
    auto updates = op_list_[op_idx]->InferLayout(args, InferLevel::kCommon);

    for (const auto &[buf, layout] : updates) {
      bool accepted = TryAssign(buf, layout, InferLevel::kCommon, op_idx);
      if (accepted) {
        enqueue_neighbors(buf, op_idx);
      }
    }
  }
}

void SunmmioLayoutInferencePass::PreferCompactSingletonCopyLayouts() {
  for (auto &[buffer, entry] : layout_entries_) {
    if (buffer.scope() != kSunmmioScopeRSRAM ||
        entry.level != InferLevel::kFree || entry.is_immutable ||
        tiles_buffers_.count(buffer) ||
        buffer_data_to_buffers_.at(buffer->data).size() != 1) {
      continue;
    }
    auto use = buffer_to_ops_.find(buffer);
    if (use == buffer_to_ops_.end()) {
      continue;
    }

    Layout compact;
    bool compatible = true;
    bool has_singleton_copy = false;
    for (int i : use->second) {
      if (i < 0) {
        continue; // Scalar accesses follow the buffer layout.
      }
      const auto *copy = op_list_[i].as<CopyNode>();
      if (!copy) {
        compatible = false;
        break;
      }
      const Buffer &peer = copy->src.same_as(buffer) ? copy->dst : copy->src;
      if (peer.scope() != "global" || !global_layout_map_.count(peer)) {
        compatible = false;
        break;
      }
      if (!compact.defined()) {
        compact = sunmmio::MakeRowMajor(buffer->shape);
      }
      const Layout &dram = global_layout_map_[peer];
      const bool to_dram = copy->src.same_as(buffer);
      if (!copy->CanUseCompactSunmmioDma(to_dram ? compact : dram,
                                         to_dram ? dram : compact, target_,
                                         &analyzer_)) {
        compatible = false;
        break;
      }
      has_singleton_copy |= copy->src_range.size() != copy->dst_range.size();
    }
    // Run after kCommon propagation so an actual consumer can establish its
    // layout first. Tile loops and aliases can also depend on the default.
    if (compatible && has_singleton_copy) {
      entry.layout = compact;
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 5A: Alias propagation (after BFS)
// ---------------------------------------------------------------------------

void SunmmioLayoutInferencePass::PropagateAliases() {
  for (const auto &[var, buffers] : buffer_data_to_buffers_) {
    // Find the representative with the highest-level layout in the alias
    // group.  This ensures we propagate from kStrict/kCommon entries
    // (real constraints) rather than kFree defaults.
    Layout rep_layout;
    InferLevel rep_level = InferLevel::kFree;
    for (const auto &buf : buffers) {
      auto it = layout_entries_.find(buf);
      if (it != layout_entries_.end() && it->second.level >= rep_level) {
        rep_layout = it->second.layout;
        rep_level = it->second.level;
      }
    }
    if (!rep_layout.defined())
      continue;

    // Propagate to siblings that only have kFree defaults.
    // Buffers with kCommon or kStrict layouts already have real constraints
    // from ops — don't override them.
    for (const auto &buf : buffers) {
      auto it = layout_entries_.find(buf);
      if (it != layout_entries_.end() && it->second.level > InferLevel::kFree)
        continue;

      // Try dtype-aware layout derivation for shape adaptation.
      auto derived =
          DeriveLayoutLikeForDType(rep_layout, buf->shape, buf->dtype,
                                   Optional<Array<Integer>>(), &analyzer_);
      if (derived.defined()) {
        TryAssign(buf, derived.value(), InferLevel::kCommon, -1);
      } else if (!layout_entries_.count(buf)) {
        // Only warn for buffers with no entry at all (shouldn't happen
        // after Phase 3 defaults, but guard for safety)
        LOG(WARNING)
            << "SunmmioLayoutInference: Cannot derive layout for alias "
            << buf->name << " from representative layout.";
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 5B: Validate final MX weight transfer layouts
// ---------------------------------------------------------------------------

void SunmmioLayoutInferencePass::ValidateMXWeightTransfers() {
  auto args = BuildInferArgs();
  for (const TileOperator &op : op_list_) {
    if (const auto *copy = op.as<CopyNode>()) {
      ValidateSunmmioMXWeightTransferLayout(
          args, BufferRegion(copy->src, copy->src_range),
          BufferRegion(copy->dst, copy->dst_range), "T.copy");
    } else if (const auto *gather = op.as<AllgatherOpNode>()) {
      ValidateSunmmioMXWeightTransferLayout(
          args, NormalizeToBufferRegion(gather->send),
          NormalizeToBufferRegion(gather->recv), "T.comm.all_gather");
    } else if (const auto *broadcast = op.as<BroadcastOpNode>()) {
      ValidateSunmmioMXWeightTransferLayout(
          args, BufferRegion(broadcast->src, broadcast->src_range),
          BufferRegion(broadcast->dst, broadcast->dst_range),
          "T.comm.broadcast");
    } else if (const auto *put = op.as<PutOpNode>()) {
      ValidateSunmmioMXWeightTransferLayout(
          args, BufferRegion(put->src, put->src_range),
          BufferRegion(put->dst, put->dst_range), "T.comm.put");
    }
  }
}

// ---------------------------------------------------------------------------
// Phase 6: Apply to IR
// ---------------------------------------------------------------------------

PrimFunc SunmmioLayoutInferencePass::ApplyToIR(PrimFunc f) {
  // Build SRAM layout_map and DRAM global_layout_map
  LayoutMap layout_map;
  LayoutMap final_global_layout_map;

  for (const auto &[buf, entry] : layout_entries_) {
    if (IsSunmmioSramScope(buf.scope())) {
      layout_map.Set(buf, entry.layout);
    } else if (buf.scope() == "global" || buf.scope().empty()) {
      final_global_layout_map.Set(buf, entry.layout);
    }
  }

  // Also include DRAM buffers from global_layout_map_ that may not be
  // in layout_entries_ (e.g., buffers without any TileOp usage)
  for (const auto &[buf, layout] : global_layout_map_) {
    if (!final_global_layout_map.count(buf)) {
      final_global_layout_map.Set(buf, layout);
    }
  }

  // Attach layout_map and global_layout_map to EVERY block in the IR.
  // This matches LayoutInference behavior: LowerTileOp looks up
  // layout_map from the nearest enclosing block, so inner blocks
  // (e.g., the kernel frame with T.annotate_layout) must also carry
  // the final inferred layouts. Without this, a stale annotate_layout
  // remnant on the inner block would shadow the outer block's map.
  class BlockAnnotator : public StmtExprMutator {
  public:
    BlockAnnotator(const LayoutMap &lm, const LayoutMap &glm)
        : layout_map_(lm), global_layout_map_(glm) {}

    Stmt VisitStmt_(const BlockNode *op) final {
      Block block = Downcast<Block>(StmtExprMutator::VisitStmt_(op));
      auto new_annotations = block->annotations;
      new_annotations.Set(attr::kLayoutMap, layout_map_);
      if (!global_layout_map_.empty()) {
        new_annotations.Set(attr::kGlobalLayoutMap, global_layout_map_);
      }
      if (!new_annotations.same_as(block->annotations)) {
        auto block_ptr = block.CopyOnWrite();
        block_ptr->annotations = new_annotations;
      }
      return block;
    }

  private:
    const LayoutMap &layout_map_;
    const LayoutMap &global_layout_map_;
  };

  BlockAnnotator annotator(layout_map, final_global_layout_map);
  auto new_body = annotator(f->body);
  auto new_func = PrimFunc(f->params, new_body, f->ret_type, f->buffer_map,
                           f->attrs, f->span);
  return new_func;
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

bool SunmmioLayoutInferencePass::TryAssign(const Buffer &buffer,
                                           const Layout &layout,
                                           InferLevel level, int op_idx,
                                           bool immutable) {
  auto it = layout_entries_.find(buffer);
  if (it != layout_entries_.end()) {
    auto &existing = it->second;
    if (existing.is_immutable) {
      // Same layout is fine — silently deduplicate.
      if (IsCompatibleLayoutForInference(existing.layout, layout, &analyzer_)) {
        return false;
      }
      // Different layout proposed for an immutable buffer.
      // At kStrict this is a hard conflict — the immutable source (DRAM
      // metadata or T.annotate_layout) contradicts what the operator
      // requires (e.g., Gemm hardware constraint).
      if (level >= InferLevel::kStrict) {
        ICHECK(false) << "SunmmioLayoutInference: buffer \"" << buffer->name
                      << "\" has immutable layout\n  "
                      << existing.layout->DebugOutput() << "\nbut op " << op_idx
                      << " requires\n  " << layout->DebugOutput();
      }
      // At kCommon/kFree: silently reject.  This typically arises from
      // BFS propagation deriving a layout from a kFree default on the
      // other side — it is not a real constraint.
      return false;
    }
    if (level > existing.level) {
      existing = {layout, level, op_idx, immutable};
      return true;
    }
    if (level == existing.level) {
      if (IsCompatibleLayoutForInference(existing.layout, layout, &analyzer_)) {
        return false; // same layout, no change
      }
      // A reduction can request compact rank-1 output while its whole-buffer
      // DRAM copy requests padded output. Both address every logical element
      // identically. At kCommon, retain the larger physical carrier instead
      // of reporting a permutation conflict or oscillating between proposals.
      // Immutable and kStrict layouts have already been handled above.
      if (level == InferLevel::kCommon &&
          buffer.scope() == kSunmmioScopeRSRAM && buffer->shape.size() == 1) {
        auto covered_extent = [&](const Layout &candidate) -> int64_t {
          const auto *cute = candidate.as<CuteLayoutNode>();
          if (!cute || cute->GetLogicalShape().size() != 1 ||
              cute->GetModeShape().size() != 1 ||
              cute->GetDimLevels().size() != 1 ||
              cute->GetDimLevels()[0].IntValue() != 1 ||
              !is_one(cute->GetModeStride()[0]) ||
              !analyzer_.CanProveEqual(cute->GetLogicalShape()[0],
                                       buffer->shape[0]) ||
              !analyzer_.CanProve(cute->GetModeShape()[0] >= buffer->shape[0]))
            return -1;
          const auto *extent = cute->GetModeShape()[0].as<IntImmNode>();
          return extent ? extent->value : -1;
        };
        int64_t old_extent = covered_extent(existing.layout);
        int64_t new_extent = covered_extent(layout);
        if (old_extent > 0 && new_extent > 0) {
          if (new_extent <= old_extent)
            return false;
          existing = {layout, level, op_idx, immutable};
          return true;
        }
      }
      // Same level, different layout — irreconcilable conflict.
      LOG(FATAL) << "SunmmioLayoutInference: layout conflict on buffer \""
                 << buffer->name << "\" at level " << static_cast<int>(level)
                 << "\n  existing (from op " << existing.source_op_idx
                 << "): " << existing.layout->DebugOutput()
                 << "\n  proposed (from op " << op_idx
                 << "): " << layout->DebugOutput();
      return false;
    }
    return false; // lower level, skip
  } else {
    layout_entries_[buffer] = {layout, level, op_idx, immutable};
    return true;
  }
}

LayoutInferArgs SunmmioLayoutInferencePass::BuildInferArgs() const {
  // Build current SRAM layout map together with each entry's provenance.
  LayoutMap current_layout_map;
  LayoutLevelMap current_layout_levels;
  for (const auto &[buf, entry] : layout_entries_) {
    if (IsSunmmioSramScope(buf.scope())) {
      current_layout_map.Set(buf, entry.layout);
      current_layout_levels.Set(buf, Integer(static_cast<int>(entry.level)));
    }
  }

  return LayoutInferArgs{
      target_,
      Range(Integer(0), Integer(1)), // thread_bounds: 1 thread per core
      current_layout_map,
      const_cast<arith::Analyzer *>(&analyzer_),
      false,              // buffer_oob
      {},                 // buffer_remap
      let_var_to_expr_,   // let var bindings
      global_layout_map_, // DRAM layouts
      current_layout_levels,
  };
}

// ---------------------------------------------------------------------------
// Pass registration
// ---------------------------------------------------------------------------

tvm::transform::Pass SunmmioLayoutInference() {
  using namespace tir::transform;
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    return SunmmioLayoutInferencePass::Run(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.SunmmioLayoutInference", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.SunmmioLayoutInference",
                        SunmmioLayoutInference);
}

} // namespace tl
} // namespace tvm
