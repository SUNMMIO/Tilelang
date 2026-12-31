/*!
 * \file infer_sram_scope.cc
 * \brief Infer shared memory SRAM scope
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/index_map.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>
#include <tvm/tir/utils.h>

#include <algorithm>
#include <deque>
#include <memory>
#include <queue>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../layout/utils.h"
#include "../op/builtin.h"
#include "../op/copy.h"
#include "../op/gemm_py.h"
#include "../op/parallel.h"
#include "../op/region.h"
#include "../op/utils.h"
#include "../target/sunmmio_utils.h"
#include "../target/utils.h"
#include "../tileview/tileview.h"
#include "arith/ir_mutator_with_analyzer.h"
#include "arith/ir_visitor_with_analyzer.h"
#include "common/attr.h"
#include "common/loop_fusion_utils.h"
#include "common/mx_view.h"
#include "common/remap_buffer_rewriter.h"
#include "common/union_find.h"
#include "layout_reducer.h"
#include "loop_partition.h"
#include "loop_vectorize.h"
#include "runtime/thread_storage_scope.h"
#include "tir/transforms/ir_utils.h"
#include "tvm/ffi/container/array.h"
#include "tvm/ir/expr.h"
#include "tvm/node/cast.h"
#include "tvm/runtime/data_type.h"
#include "tvm/runtime/logging.h"
#include "tvm/tir/buffer.h"
#include "tvm/tir/stmt.h"
#include "tvm/tir/var.h"

namespace tvm {
namespace tl {

using namespace tir;

bool IsLocalVarScope(const std::string &scope) { return scope == "local.var"; }

struct BufferSourceInfo {
  Buffer src_buffer;
  Array<Range> src_region;
  Array<Range> dst_region;
};

class InferSramScopePass : public arith::IRMutatorWithAnalyzer {
public:
  /**
   * @brief Infer Sunmmio SRAM scopes and rewrite buffers in three explicit
   * phases.
   *
   * Phase 1 collects scope information from GEMM sites and records which shared
   * buffers still need a default shared.rsram scope.
   * Phase 2 resolves GEMM scope conflicts by inserting compact temporary copies
   * where a buffer's assigned scope does not match the scope required by a
   * specific GEMM operand.
   * Phase 3 applies the finalized remap to block
   * metadata and remaining buffer uses so the whole IR becomes internally
   * consistent.
   */
  static PrimFunc Substitute(PrimFunc f) {
    arith::Analyzer analyzer;

    auto target = f->GetAttr<Target>(tvm::attr::kTarget);
    ICHECK(target.defined())
        << "InferSramScopePass: Require the target attribute";

    // Sunmmio specified pass
    if (!TargetIsSunmmio(target.value()))
      return f;

    InferSramScopePass substituter(&analyzer, target.value());
    auto *fptr = f.CopyOnWrite();

    // An operand or view can precede the GEMM naming it as final_out.
    // Index the allocation without claiming a bank for a dead writeback.
    PostOrderVisit(fptr->body, [&](const ObjectRef &node) {
      const auto *call = node.as<CallNode>();
      if (call && GemmPyHasFinalOut(call)) {
        Buffer out =
            NormalizeToBufferRegion(call->args[kGemmPyArgFinalOut])->buffer;
        if (out.scope() == "shared" || out.scope() == "shared.dyn") {
          substituter.final_outputs_.Set(out->data, out);
        }
      }
    });

    // Phase 1 collects buffer usage info and initial scope decisions from the
    // original IR and removes statically disabled GEMM writebacks.
    substituter.phase_ = Phase::kCollectInfo;
    fptr->body = substituter.VisitStmt(f->body);

    // A gathered panel used in different operand banks needs readable
    // storage. Stage each use from the live panel, including after partial
    // or conditional gathers, instead of replaying a prior copy.
    for (const Buffer &panel : substituter.gather_destinations_) {
      if (substituter.conflicting_operands_.count(panel->data))
        substituter.copy_source_buffers_.insert(panel);
    }
    substituter.PinCopySourcesToRsram();
    substituter.InferUnspecifiedBuffer();

    // Phase 2 inserts GEMM-local compact copies on the original IR. This must
    // happen before the global remap because the compact regions are derived
    // from the original operand coordinates.
    substituter.phase_ = Phase::kResolveConflicts;
    fptr->body = substituter.VisitStmt(f->body);

    fptr->body =
        RemapBufferRewriter::Substitute(fptr->body, substituter.buffer_remap_);

    // Phase 3 rewrites block metadata and any remaining buffer references to
    // match the remapped buffers chosen in phases 1 and 2.
    substituter.phase_ = Phase::kRewriteScope;
    fptr->body = substituter.VisitStmt(f->body);
    return f;
  }

private:
  Stmt VisitStmt(const Stmt &stmt) final {
    // A write in a branch or a possibly empty loop need not reach a later
    // GEMM. A syntactically complete copy alone does not prove that it does.
    if (InInfoCollectionPhase() && !final_outputs_.empty() &&
        !conditional_write_) {
      const auto *block = stmt.as<BlockRealizeNode>();
      if (stmt.as<IfThenElseNode>() || stmt.as<WhileNode>() ||
          stmt.as<ForNode>() || (block && !is_one(block->predicate))) {
        conditional_write_ = true;
        Stmt result = IRMutatorWithAnalyzer::VisitStmt(stmt);
        conditional_write_ = false;
        return result;
      }
    }
    return IRMutatorWithAnalyzer::VisitStmt(stmt);
  }

  Stmt VisitStmt_(const LetStmtNode *op) final {
    if (IsMXFieldHandle(op->value) || HasMXShapePlaceholder(op->value)) {
      // Scope inference revisits the body while replacing allocation handles.
      // Address bindings are not arithmetic facts for its persistent analyzer.
      return StmtExprMutator::VisitStmt_(op);
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  InferSramScopePass(arith::Analyzer *analyzer, Target target)
      : arith::IRMutatorWithAnalyzer(analyzer), target_(std::move(target)) {}

  enum class Phase {
    kCollectInfo,
    kResolveConflicts,
    kRewriteScope,
  };

  class LocalBufferUseCollector : public StmtExprVisitor {
  public:
    /** @brief Collect buffers referenced directly in the current block body. */
    static std::vector<const VarNode *> Collect(const Stmt &stmt) {
      LocalBufferUseCollector collector;
      collector.VisitStmt(stmt);
      return std::move(collector.used_buffer_vars_);
    }

  private:
    void VisitStmt_(const BlockRealizeNode *) final {
      // Nested blocks own their allocations. Their uses are collected when
      // RewriteBlockBuffers processes that block directly.
    }

    void VisitStmt_(const BufferStoreNode *op) final {
      Remember(op->buffer->data.get());
      StmtExprVisitor::VisitStmt_(op);
    }

    void VisitExpr_(const BufferLoadNode *op) final {
      Remember(op->buffer->data.get());
      StmtExprVisitor::VisitExpr_(op);
    }

    void VisitExpr_(const VarNode *op) final { Remember(op); }

    void VisitExpr_(const CallNode *op) final {
      if (op->op.same_as(RegionOp::Get())) {
        BufferRegion region =
            NormalizeToBufferRegion(tvm::ffi::GetRef<Call>(op));
        Remember(region->buffer->data.get());
      }
      StmtExprVisitor::VisitExpr_(op);
    }

    // Allocation order determines the SUVM bank layout. Pointer hashes may
    // test membership, but must not choose the order of staging buffers.
    void Remember(const VarNode *var) {
      if (seen_.insert(var).second)
        used_buffer_vars_.push_back(var);
    }

    std::unordered_set<const VarNode *> seen_;
    std::vector<const VarNode *> used_buffer_vars_;
  };

  bool InInfoCollectionPhase() const { return phase_ == Phase::kCollectInfo; }
  bool InConflictResolutionPhase() const {
    return phase_ == Phase::kResolveConflicts;
  }
  bool InScopeRewritePhase() const { return phase_ == Phase::kRewriteScope; }

  Buffer RemapBuffer(const Buffer &buffer) {
    if (buffer_remap_.count(buffer)) {
      return buffer_remap_[buffer];
    }
    if (var_remap_.count(buffer->data)) {
      return Buffer(var_remap_[buffer->data], buffer->dtype, buffer->shape,
                    buffer->strides, buffer->elem_offset, buffer->name,
                    buffer->data_alignment, buffer->offset_factor,
                    buffer->buffer_type);
    }
    return buffer;
  }

  BufferRegion RemapBufferRegion(const BufferRegion &region) {
    return BufferRegion(RemapBuffer(region->buffer), region->region);
  }

  MatchBufferRegion RemapMatchBufferRegion(const MatchBufferRegion &match) {
    return MatchBufferRegion(RemapBuffer(match->buffer),
                             RemapBufferRegion(match->source));
  }

  void CollectOriginalSharedAllocations(const Block &block) {
    for (const Buffer &buffer : block->alloc_buffers) {
      if ((buffer.scope() == "shared") || (buffer.scope() == "shared.dyn")) {
        buffers_to_infer.insert(buffer);
        original_alloc_data_.insert(buffer->data);
      } else if (IsLocalVarScope(buffer.scope())) {
        // local.var is a scalar pseudo-buffer lowered as SSA in SunMMIO
        // codegen, not an ASRAM/WSRAM/RSRAM allocation.
        continue;
      } else if (!IsSunmmioSramScope(buffer.scope())) {
        // SRAM scopes should already have been validated at the GEMM sites.
        LOG(FATAL) << "Invalid scope " << buffer.scope() << " of " << buffer
                   << " in Sunmmio. On-chip buffers must be allocated in a "
                      "Sunmmio SRAM scope (shared.asram / shared.wsram / "
                      "shared.rsram); '"
                   << buffer.scope() << "' is not supported.";
      }
    }
  }

  void RewriteBlockAnnotations(Block *block_ptr) {
    for (const char *key :
         {attr::kSunmmioAllocPingPong, attr::kSunmmioAllocReuseGroup}) {
      if (auto annotation = (*block_ptr)->annotations.Get(key)) {
        auto map = Downcast<Map<Var, String>>(annotation.value());
        Map<Var, String> new_map;
        for (const auto &[var, value] : map) {
          new_map.Set(var_remap_.count(var) ? var_remap_[var] : var, value);
        }
        (*block_ptr).CopyOnWrite()->annotations.Set(key, new_map);
      }
    }

    if ((*block_ptr)->annotations.count(attr::kLayoutMap)) {
      auto map = (*block_ptr)
                     ->annotations.Get(attr::kLayoutMap)
                     ->as<Map<Var, Layout>>()
                     .value();
      Map<Var, Layout> new_map;
      for (const auto &[var, layout] : map) {
        if (var_remap_.count(var)) {
          new_map.Set(var_remap_[var], layout);
        } else {
          new_map.Set(var, layout);
        }
      }
      (*block_ptr).CopyOnWrite()->annotations.Set(attr::kLayoutMap, new_map);
    }

    if ((*block_ptr)->annotations.count(attr::kTileViewMap)) {
      auto map = (*block_ptr)
                     ->annotations.Get(attr::kTileViewMap)
                     ->as<Map<Var, TileView>>()
                     .value();
      Map<Var, TileView> new_map;
      for (const auto &[var, tileView] : map) {
        if (var_remap_.count(var)) {
          new_map.Set(var_remap_[var], tileView);
        } else {
          new_map.Set(var, tileView);
        }
      }
      (*block_ptr).CopyOnWrite()->annotations.Set(attr::kTileViewMap, new_map);
    }
  }

  void RewriteBlockBuffers(Block *block_ptr) {
    Array<BufferRegion> reads;
    reads.reserve((*block_ptr)->reads.size());
    for (const BufferRegion &region : (*block_ptr)->reads) {
      reads.push_back(RemapBufferRegion(region));
    }

    Array<BufferRegion> writes;
    writes.reserve((*block_ptr)->writes.size());
    for (const BufferRegion &region : (*block_ptr)->writes) {
      writes.push_back(RemapBufferRegion(region));
    }

    Array<MatchBufferRegion> match_buffers;
    match_buffers.reserve((*block_ptr)->match_buffers.size());
    for (const MatchBufferRegion &match : (*block_ptr)->match_buffers) {
      match_buffers.push_back(RemapMatchBufferRegion(match));
    }

    /** @brief Remap block-local allocations and add only block-local
     * temporaries. */
    Array<Buffer> alloc_buffers;
    for (const Buffer &buf : (*block_ptr)->alloc_buffers) {
      if (buffer_remap_.find(buf) != buffer_remap_.end()) {
        alloc_buffers.push_back(buffer_remap_.at(buf));
      } else {
        alloc_buffers.push_back(buf);
      }
    }

    std::unordered_map<const VarNode *, Buffer> remapped_buffers_by_var;
    for (const auto &it : buffer_remap_) {
      // A declared view is a second set of coordinates on the same storage.
      // Only synthesized staging buffers need a new allocation here.
      if (original_alloc_data_.count(it.first->data) ||
          final_outputs_.count(it.first->data)) {
        continue;
      }
      remapped_buffers_by_var[it.second->data.get()] = it.second;
    }

    const auto used_buffer_vars =
        LocalBufferUseCollector::Collect((*block_ptr)->body);
    for (const VarNode *buf_var : used_buffer_vars) {
      auto it = remapped_buffers_by_var.find(buf_var);
      if (it == remapped_buffers_by_var.end()) {
        continue;
      }
      bool exists = std::find(alloc_buffers.begin(), alloc_buffers.end(),
                              it->second) != alloc_buffers.end();
      if (!exists) {
        alloc_buffers.push_back(it->second);
      }
    }

    if (!alloc_buffers.same_as((*block_ptr)->alloc_buffers)) {
      (*block_ptr).CopyOnWrite()->alloc_buffers = alloc_buffers;
    }
    if (!reads.same_as((*block_ptr)->reads)) {
      (*block_ptr).CopyOnWrite()->reads = reads;
    }
    if (!writes.same_as((*block_ptr)->writes)) {
      (*block_ptr).CopyOnWrite()->writes = writes;
    }
    if (!match_buffers.same_as((*block_ptr)->match_buffers)) {
      (*block_ptr).CopyOnWrite()->match_buffers = match_buffers;
    }
  }

  void CollectOperandScope(const BufferRegion &region,
                           const std::string &expected_scope) {
    Buffer buffer = region->buffer;
    gemm_operand_vars_.insert(buffer->data);
    if ((buffer.scope() == "shared") || (buffer.scope() == "shared.dyn")) {
      if (!buffer_remap_.count(buffer)) {
        buffer_remap_.Set(buffer, RemapBufferScope(buffer, expected_scope));
      }
      bool conflict = buffer_remap_[buffer].scope() != expected_scope;
      if (conflict) {
        conflicting_operands_.insert(buffer->data);
      }
      // Changing operand banks must stage from the live value. The recorded
      // copy source can have been overwritten or belong to a later copy.
      // Without a preceding copy to this exact view, the writer may be
      // missing or hidden behind an alias.
      if (auto out = final_outputs_.Get(buffer->data);
          out && (conflict || !buffer.same_as(out.value()) ||
                  !buffer_source_map_.count(buffer))) {
        PinFinalOutputToRsram(buffer);
      }
      return;
    }

    if (buffer.scope() != expected_scope) {
      ICHECK(0) << "Specify invalid scope " << buffer.scope() << " of "
                << buffer << " in GEMM Sunmmio.";
    }
  }

  PrimExpr MakeConflictCopySource(const Buffer &buffer,
                                  const Array<Range> &requested_region,
                                  const std::string &current_scope,
                                  const std::string &expected_scope,
                                  const char *operand_name) {
    if (SupportsSunmmioDirectCopy(target_, current_scope, buffer->dtype,
                                  expected_scope, buffer->dtype)) {
      return MakeRegionExpr(buffer, requested_region, /*access_mask=*/1);
    }

    auto maybe_source_region =
        TryTranslateSourceRegion(buffer, requested_region);
    ICHECK(maybe_source_region.defined())
        << "Cannot resolve source for conflicting " << operand_name
        << " operand " << buffer << ".";
    return MakeRegionExpr(maybe_source_region.value()->buffer,
                          maybe_source_region.value()->region,
                          /*access_mask=*/1);
  }

  void
  ResolveOperandConflict(const BufferRegion &region, const char *operand_name,
                         const char *operand_key,
                         const std::string &expected_scope, Array<Stmt> *seq,
                         std::unordered_map<std::string, PrimExpr> *new_args) {
    Buffer buffer = region->buffer;
    bool inferred_scope =
        buffer.scope() == "shared" || buffer.scope() == "shared.dyn";
    if (!buffer_remap_.count(buffer)) {
      if (inferred_scope)
        return;
      if (buffer.scope() != expected_scope) {
        ICHECK(0) << "Specify invalid scope " << buffer.scope() << " of "
                  << buffer << " in GEMM Sunmmio.";
      }
      return;
    }

    std::string current_scope = buffer_remap_[buffer].scope();
    if (current_scope == expected_scope)
      return;

    auto transfer_region = MakeCompactRegion(region->region);
    auto transfer_buffer =
        MakeCompactBufferLike(buffer, region->region, current_scope);
    PrimExpr src_region = MakeConflictCopySource(
        buffer, region->region, current_scope, expected_scope, operand_name);
    PrimExpr dst_region =
        MakeRegionExpr(transfer_buffer, transfer_region, /*access_mask=*/2);
    Call copy_call =
        Call(DataType::Handle(), Copy::Get(), {src_region, dst_region}, {});
    seq->push_back(Evaluate(copy_call));
    buffer_remap_.Set(transfer_buffer,
                      RemapBufferScope(transfer_buffer, expected_scope));
    new_args->insert(
        {operand_key, MakeRegionExpr(transfer_buffer, transfer_region, 1)});
  }

  Stmt CollectGemmScopes(const EvaluateNode *stmt, const CallNode *call) {
    CollectOperandScope(NormalizeToBufferRegion(call->args[0]),
                        kSunmmioScopeASRAM);
    CollectOperandScope(NormalizeToBufferRegion(call->args[1]),
                        kSunmmioScopeWSRAM);
    BufferRegion c_region = NormalizeToBufferRegion(call->args[2]);
    CollectOperandScope(c_region, kSunmmioScopeRSRAM);
    if (GemmPyHasFinalOut(call)) {
      BufferRegion out_region =
          NormalizeToBufferRegion(call->args[kGemmPyArgFinalOut]);
      // The frontend defers comparisons involving mesh symbols. Check the
      // resolved logical regions before SRAM layouts can pad their extents.
      auto extent = [&](const Range &range) {
        return analyzer_->Simplify(range->extent);
      };
      auto c_shape = c_region->region.Map(extent);
      auto out_shape = out_region->region.Map(extent);
      ICHECK(std::equal(c_shape.begin(), c_shape.end(), out_shape.begin(),
                        out_shape.end(),
                        [&](const PrimExpr &lhs, const PrimExpr &rhs) {
                          return analyzer_->CanProveEqual(lhs, rhs);
                        }))
          << "T.gemm final_out shape must match C: C=" << c_shape
          << ", final_out=" << out_shape;
      if (auto ordinary = FoldDisabledGemmFinalOut(call, analyzer_)) {
        return Evaluate(ordinary.value(), stmt->span);
      }
      CollectOperandScope(out_region, kSunmmioScopeRSRAM);
      const Buffer &buffer = out_region->buffer;
      if (buffer.scope() == "shared" || buffer.scope() == "shared.dyn") {
        PinFinalOutputToRsram(buffer);
      }
    }
    return tvm::ffi::GetRef<Stmt>(stmt);
  }

  Stmt ResolveGemmConflicts(const CallNode *call) {
    auto a_region = NormalizeToBufferRegion(call->args[0]);
    auto b_region = NormalizeToBufferRegion(call->args[1]);
    auto c_region = NormalizeToBufferRegion(call->args[2]);

    Array<Stmt> seq;
    std::unordered_map<std::string, PrimExpr> new_args;

    ResolveOperandConflict(a_region, "A", "A", kSunmmioScopeASRAM, &seq,
                           &new_args);
    ResolveOperandConflict(b_region, "B", "B", kSunmmioScopeWSRAM, &seq,
                           &new_args);
    ResolveOperandConflict(c_region, "C", "C", kSunmmioScopeRSRAM, &seq,
                           &new_args);

    if (seq.empty() || new_args.empty()) {
      return Evaluate(tvm::ffi::GetRef<Call>(call));
    }

    Array<PrimExpr> new_gemm_args = call->args;
    if (new_args.count("A")) {
      new_gemm_args.Set(0, new_args.at("A"));
    }
    if (new_args.count("B")) {
      new_gemm_args.Set(1, new_args.at("B"));
    }
    if (new_args.count("C")) {
      new_gemm_args.Set(2, new_args.at("C"));
    }
    seq.push_back(Evaluate(
        Call(call->dtype, call->op, new_gemm_args, call->annotations)));
    return SeqStmt::Flatten(seq);
  }

  Stmt VisitStmt_(const DeclBufferNode *op) final {
    if (!InConflictResolutionPhase() || !var_remap_.count(op->buffer->data))
      return IRMutatorWithAnalyzer::VisitStmt_(op);
    // BufferLoad already consumes remaps while resolving GEMM conflicts.
    // Bind the declaration before its first use, keeping the view's strides
    // and offset intact for alias validation.
    Buffer view = op->buffer;
    view.CopyOnWrite()->data = var_remap_.at(op->buffer->data);
    buffer_remap_.Set(op->buffer, view);
    return DeclBuffer(view, VisitStmt(op->body), op->span);
  }

  Stmt VisitStmt_(const BlockRealizeNode *op) final {
    BlockRealize block_realize =
        Downcast<BlockRealize>(StmtExprMutator::VisitStmt_(op));
    Block block = block_realize->block;
    if (InInfoCollectionPhase()) {
      // Phase 1 only records which original block allocations still need a
      // default shared.rsram scope if GEMM did not assign them explicitly.
      CollectOriginalSharedAllocations(block);
      return block_realize;
    }

    if (InConflictResolutionPhase()) {
      return block_realize;
    }

    if (buffer_remap_.empty()) {
      return block_realize;
    }

    RewriteBlockAnnotations(&block);
    RewriteBlockBuffers(&block);
    block_realize.CopyOnWrite()->block = block;

    return block_realize;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    if (InInfoCollectionPhase()) {
      if (const auto *call = op->value.as<CallNode>()) {
        if (call->op.same_as(Op::Get("tl.tileop.gemm")) ||
            call->op.same_as(Op::Get("tl.tileop.gemm_py"))) {
          return CollectGemmScopes(op, call);
        }
      }
    }
    if (InConflictResolutionPhase()) {
      if (const auto *call = op->value.as<CallNode>()) {
        if (call->op.same_as(Op::Get("tl.tileop.gemm")) ||
            call->op.same_as(Op::Get("tl.tileop.gemm_py"))) {
          /**
           * @brief Phase 2 only resolves GEMM scope conflicts.
           *
           * The compact copy is inserted here, before the global remap, so the
           * copy source region can still be derived from the original buffer
           * coordinates collected in phase 1.
           */
          return ResolveGemmConflicts(call);
        }
      }
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto load = Downcast<BufferLoad>(IRMutatorWithAnalyzer::VisitExpr_(op));
    if (IsLocalVarScope(load->buffer.scope())) {
      // local.var loads are scalar variable reads, not SRAM reads.
      return load;
    }
    if (InInfoCollectionPhase()) {
      auto buffer = load->buffer;
      if ((buffer.scope() == "shared") || (buffer.scope() == "shared.dyn")) {
        if (final_outputs_.count(buffer->data)) {
          PinFinalOutputToRsram(buffer);
        }
        if (buffer_remap_.count(buffer)) {
          if (buffer_remap_[buffer].scope() != kSunmmioScopeRSRAM) {
            LOG(FATAL) << "Invalid scope " << buffer_remap_[buffer].scope()
                       << " of " << buffer
                       << " in Sunmmio. It is read on-chip but was already "
                          "placed in "
                       << buffer_remap_[buffer].scope()
                       << " (e.g. as a GEMM A/B operand); on-chip reads must "
                          "come from "
                       << kSunmmioScopeRSRAM
                       << ". A buffer cannot be both a GEMM operand and a "
                          "comm/copy/reduce source -- stage it through RSRAM "
                          "first.";
          }
        } else {
          buffers_to_infer.insert(buffer);
        }
      } else if ((buffer.scope() != kSunmmioScopeRSRAM) &&
                 (buffer.scope() != "global")) {
        LOG(FATAL) << "Invalid scope " << buffer.scope() << " of " << buffer
                   << " in Sunmmio. On-chip operands read outside GEMM must be "
                      "in "
                   << kSunmmioScopeRSRAM << " (or global); '" << buffer.scope()
                   << "' is not a valid read scope here (ASRAM/WSRAM are "
                      "GEMM-only operand scopes).";
      }
      return load;
    }
    auto buffer = load->buffer;
    if (buffer_remap_.count(buffer)) {
      return BufferLoad(buffer_remap_[load->buffer], load->indices);
    } else if (var_remap_.count(buffer->data)) {
      return BufferLoad(RemapBuffer(buffer), load->indices);
    }
    auto expr = StmtExprMutator::VisitExpr_(op);
    return expr;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto store = Downcast<BufferStore>(IRMutatorWithAnalyzer::VisitStmt_(op));
    if (IsLocalVarScope(store->buffer.scope())) {
      // local.var stores update scalar SSA state in codegen.
      return store;
    }
    if (InInfoCollectionPhase()) {
      // A plain BufferStore to a shared buffer is a Tile-/Scalar-unit output.
      // Both units operate on RSRAM, so the destination must be RSRAM -- the
      // write-side counterpart of the BufferLoad rule below. The scope is
      // bound eagerly (not deferred to InferUnspecifiedBuffer) so it wins
      // over a later GEMM operand claim: a buffer that is both a Tile-unit
      // output and a GEMM A/B operand is left in RSRAM, and the resulting
      // buffer-vs-GEMM scope mismatch is resolved by a staging copy in
      // Phase 2 (ResolveGemmConflicts).
      auto buffer = store->buffer;
      if ((buffer.scope() == "shared") || (buffer.scope() == "shared.dyn")) {
        if (final_outputs_.count(buffer->data)) {
          PinFinalOutputToRsram(buffer);
        }
        if (buffer_remap_.count(buffer)) {
          // Already bound: RSRAM is consistent; ASRAM/WSRAM means a GEMM
          // operand use was collected first, i.e. the consuming GEMM
          // precedes the Tile-unit write that produces its operand.
          if (buffer_remap_[buffer].scope() != kSunmmioScopeRSRAM) {
            LOG(FATAL)
                << "Invalid scope " << buffer_remap_[buffer].scope() << " of "
                << buffer
                << " in Sunmmio. It is written by a Tile-unit op and "
                   "must be "
                << kSunmmioScopeRSRAM << ", but it was already bound to "
                << buffer_remap_[buffer].scope()
                << " by an earlier GEMM operand use. The Tile-unit write "
                   "that produces a GEMM operand must precede that GEMM.";
          }
        } else {
          buffer_remap_.Set(buffer,
                            RemapBufferScope(buffer, kSunmmioScopeRSRAM));
        }
      }
      return store;
    }
    if (!InScopeRewritePhase()) {
      return store;
    }
    auto buffer = store->buffer;
    if (buffer_remap_.count(buffer)) {
      return BufferStore(buffer_remap_[store->buffer], store->value,
                         store->indices);
    } else if (var_remap_.count(buffer->data)) {
      return BufferStore(RemapBuffer(buffer), store->value, store->indices);
    }
    return store;
  }

  // BF16 ASRAM legalization replays a single writer for the second stripe.
  // A full, unconditional overwrite replaces the previous definition.
  // Otherwise preserve the assembled value in RSRAM.
  bool CanReplayFinalOutputCopy(const CopyNode *copy) const {
    if (conditional_write_) {
      return false;
    }
    const auto &shape = copy->dst->shape;
    return std::equal(copy->dst_range.begin(), copy->dst_range.end(),
                      shape.begin(), shape.end(),
                      [&](const Range &range, const PrimExpr &extent) {
                        return analyzer_->CanProveEqual(range->min, 0) &&
                               analyzer_->CanProveEqual(range->extent, extent);
                      });
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (InInfoCollectionPhase()) {
      if (op->op.same_as(Op::Get("tl.tileop.comm_allgather"))) {
        // The destination is an address descriptor, not an on-chip load.
        // Keep real source reads and descriptor-index reads checked normally.
        VisitExpr(op->args[0]);
        BufferRegion dst = NormalizeToBufferRegion(op->args[1]);
        bool forward_from_dst = Downcast<IntImm>(op->args[2])->value == 2;
        if (forward_from_dst) {
          ICHECK(dst->buffer.scope() != kSunmmioScopeASRAM &&
                 dst->buffer.scope() != kSunmmioScopeWSRAM)
              << "Full-mesh AllGather forwards data from the destination; "
                 "gather into RSRAM before copying to a GEMM operand";
        }
        if (dst->buffer.scope() == "shared" ||
            dst->buffer.scope() == "shared.dyn") {
          gather_destinations_.insert(dst->buffer);
          if (forward_from_dst || final_outputs_.count(dst->buffer->data)) {
            copy_source_buffers_.insert(dst->buffer);
          }
          buffers_to_infer.insert(dst->buffer);
        }
        for (const Range &range : dst->region) {
          VisitExpr(range->min);
          VisitExpr(range->extent);
        }
        for (size_t i = 2; i < op->args.size(); ++i)
          VisitExpr(op->args[i]);
        return tvm::ffi::GetRef<Call>(op);
      }
      auto tile_op = ParseOperator(tvm::ffi::GetRef<Call>(op));
      if (auto *copy = tile_op.as<CopyNode>()) {
        if (copy->dst.defined() && copy->src.defined() &&
            copy->dst.scope() != "global") {
          if (auto out = final_outputs_.Get(copy->dst->data);
              out && (!copy->dst.same_as(out.value()) ||
                      !CanReplayFinalOutputCopy(copy))) {
            PinFinalOutputToRsram(copy->dst);
          }
          buffer_source_map_[copy->dst] =
              BufferSourceInfo{copy->src, copy->src_range, copy->dst_range};
        }
        if (copy->src.defined() && (copy->src.scope() == "shared" ||
                                    copy->src.scope() == "shared.dyn" ||
                                    IsSunmmioSramScope(copy->src.scope()))) {
          copy_source_buffers_.insert(copy->src);
        }
        return tvm::ffi::GetRef<Call>(op);
      }
    }
    auto call = Downcast<Call>(StmtExprMutator::VisitExpr_(op));
    return RewriteMXCopyAnnotations(
        call, [&](const PrimExpr &x) { return VisitExpr(x); });
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    Var var = tvm::ffi::GetRef<Var>(op);
    if (!InScopeRewritePhase()) {
      return std::move(var);
    }
    if (var_remap_.count(var)) {
      auto new_var = var_remap_[var];
      return std::move(new_var);
    }
    return std::move(var);
  }

  Buffer RemapBufferScope(const Buffer &buffer, std::string scope) {
    const auto *ptr_type =
        TVM_TYPE_AS(buffer->data->type_annotation, PointerTypeNode);
    Var new_var;
    if (var_remap_.count(buffer->data)) {
      new_var = var_remap_[buffer->data];
    } else {
      Type new_type = PointerType(ptr_type->element_type, scope);
      new_var = Var(buffer->data->name_hint, new_type);
      var_remap_.Set(buffer->data, new_var);
    }
    return Buffer(new_var, buffer->dtype, buffer->shape, {},
                  buffer->elem_offset, buffer->name, buffer->data_alignment,
                  buffer->offset_factor, buffer->buffer_type);
  }

  void PinFinalOutputToRsram(const Buffer &buffer) {
    const Var &data = buffer->data;
    if (!buffer_remap_.count(buffer)) {
      buffer_remap_.Set(buffer, RemapBufferScope(buffer, kSunmmioScopeRSRAM));
    }
    const Var &mapped = var_remap_.at(data);
    const auto *ptr_type =
        TVM_TYPE_AS(mapped->type_annotation, PointerTypeNode);
    if (ptr_type->storage_scope == kSunmmioScopeRSRAM) {
      return;
    }
    Var rsram(data->name_hint,
              PointerType(ptr_type->element_type, kSunmmioScopeRSRAM));
    // Earlier GEMM operands may already have a bank-specific remap.
    // Give every view of this allocation the same RSRAM pointer.
    var_remap_.Set(data, rsram);

    Array<Buffer> aliases;
    for (const auto &[original, replacement] : buffer_remap_) {
      if (original->data.same_as(data)) {
        aliases.push_back(original);
      }
    }
    for (const Buffer &alias : aliases) {
      Buffer replacement = buffer_remap_.at(alias);
      replacement.CopyOnWrite()->data = rsram;
      buffer_remap_.Set(alias, replacement);
    }
  }

  bool FeedsGemmOperand(const Buffer &buffer) const {
    for (const auto &[dst, info] : buffer_source_map_) {
      if (info.src_buffer->data.same_as(buffer->data) &&
          gemm_operand_vars_.count(dst->data)) {
        return true;
      }
    }
    return false;
  }

  void PinCopySourcesToRsram() {
    for (const Buffer &buffer : copy_source_buffers_) {
      // A copy may read a view even when the writeback was folded.
      if (auto out = final_outputs_.Get(buffer->data)) {
        PinFinalOutputToRsram(out.value());
        if (!buffer_remap_.count(buffer)) {
          Buffer replacement = buffer;
          replacement.CopyOnWrite()->data = var_remap_.at(buffer->data);
          buffer_remap_.Set(buffer, replacement);
        }
        continue;
      }
      if (buffer.scope() == kSunmmioScopeRSRAM)
        continue;
      bool inferred_scope =
          buffer.scope() == "shared" || buffer.scope() == "shared.dyn";
      bool gemm_related =
          gemm_operand_vars_.count(buffer->data) || FeedsGemmOperand(buffer);
      if (!inferred_scope && !gemm_related)
        continue;
      const auto *ptr_type =
          TVM_TYPE_AS(buffer->data->type_annotation, PointerTypeNode);
      Type new_type = PointerType(ptr_type->element_type, kSunmmioScopeRSRAM);
      Var new_var(buffer->data->name_hint, new_type);
      var_remap_.Set(buffer->data, new_var);
      buffer_remap_.Set(buffer,
                        Buffer(new_var, buffer->dtype, buffer->shape, {},
                               buffer->elem_offset, buffer->name,
                               buffer->data_alignment, buffer->offset_factor,
                               buffer->buffer_type));
    }
  }

  void InferUnspecifiedBuffer() {
    for (const auto &buffer : buffers_to_infer) {
      if (!buffer_remap_.count(buffer)) {
        auto remap_buffer = RemapBufferScope(buffer, kSunmmioScopeRSRAM);
        buffer_remap_.Set(buffer, remap_buffer);
      }
    }
  }

  Map<Buffer, Buffer> buffer_remap_;
  Map<Var, Var> var_remap_;
  std::unordered_map<Buffer, BufferSourceInfo, ObjectPtrHash, ObjectPtrEqual>
      buffer_source_map_;
  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual>
      copy_source_buffers_;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> gemm_operand_vars_;
  Map<Var, Buffer> final_outputs_;
  bool conditional_write_ = false;

  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual>
      gather_destinations_;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> conflicting_operands_;
  std::set<Buffer> buffers_to_infer;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> original_alloc_data_;

  Phase phase_ = Phase::kCollectInfo;
  Target target_;

  Optional<BufferRegion>
  TryTranslateSourceRegion(const Buffer &buffer,
                           const Array<Range> &requested_region) {
    auto it = buffer_source_map_.find(buffer);
    if (it == buffer_source_map_.end()) {
      return Optional<BufferRegion>();
    }
    const BufferSourceInfo &info = it->second;
    if (info.dst_region.size() != requested_region.size() ||
        info.src_region.size() != requested_region.size()) {
      return Optional<BufferRegion>();
    }

    Array<Range> translated_region;
    translated_region.reserve(requested_region.size());
    for (size_t i = 0; i < requested_region.size(); ++i) {
      PrimExpr delta = analyzer_->Simplify(requested_region[i]->min -
                                           info.dst_region[i]->min);
      PrimExpr upper = analyzer_->Simplify(delta + requested_region[i]->extent);
      if (!analyzer_->CanProve(delta >= 0) ||
          !analyzer_->CanProve(upper <= info.dst_region[i]->extent)) {
        return Optional<BufferRegion>();
      }
      PrimExpr source_min =
          analyzer_->Simplify(info.src_region[i]->min + delta);
      translated_region.push_back(
          Range::FromMinExtent(source_min, requested_region[i]->extent));
    }
    return BufferRegion(info.src_buffer, translated_region);
  }
};

tvm::transform::Pass InferSramScope() {
  using namespace tir::transform;
  auto pass_func = [=](PrimFunc f, const IRModule &m, const PassContext &ctx) {
    return InferSramScopePass::Substitute(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.InferSramScope", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.InferSramScope", InferSramScope);
}

} // namespace tl
} // namespace tvm
