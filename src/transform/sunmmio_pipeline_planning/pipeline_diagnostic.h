#ifndef TILELANG_TRANSFORM_SUNMMIO_PIPELINE_DIAGNOSTIC_H_
#define TILELANG_TRANSFORM_SUNMMIO_PIPELINE_DIAGNOSTIC_H_

#include "../../op/builtin.h"
#include "../../op/region.h"
#include "../../op/utils.h"
#include "../../target/sunmmio_utils.h"
#include "mx_pipeline.h"

#include <string>
#include <unordered_set>
#include <utility>

#include <tvm/ffi/container/map.h>
#include <tvm/ffi/string.h>
#include <tvm/runtime/logging.h>
#include <tvm/tir/analysis.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/expr.h>
#include <tvm/tir/op_attr_types.h>
#include <tvm/tir/stmt.h>
#include <tvm/tir/stmt_functor.h>

namespace tvm {
namespace tl {

using namespace tir;

constexpr const char *kPipelineRequested = "tl.sunmmio.pipeline.requested";
constexpr const char *kPipelineApplied = "tl.sunmmio.pipeline.applied";
constexpr const char *kPipelineMode = "tl.sunmmio.pipeline.mode";
constexpr const char *kPipelineFallbackStage =
    "tl.sunmmio.pipeline.fallback_stage";
constexpr const char *kPipelineFallbackReason =
    "tl.sunmmio.pipeline.fallback_reason";
constexpr const char *kPipelineFallbackDetail =
    "tl.sunmmio.pipeline.fallback_detail";

struct PipelineDiagnostic {
  bool applied{false};
  std::string mode;
  std::string stage;
  std::string reason;
  std::string detail;
};

inline void SetPipelineAppliedAnnotations(Map<String, Any> *annotations,
                                          const std::string &mode) {
  annotations->Set(kPipelineRequested, Bool(true));
  annotations->Set(kPipelineApplied, Bool(true));
  annotations->Set(kPipelineMode, String(mode));
  annotations->erase(kPipelineFallbackStage);
  annotations->erase(kPipelineFallbackReason);
  annotations->erase(kPipelineFallbackDetail);
}

inline For MakePipelineFallback(const For &loop,
                                const PipelineDiagnostic &diagnostic,
                                bool emit_warning = true) {
  Map<String, Any> annotations = loop->annotations;
  annotations.Set(kPipelineRequested, Bool(true));
  annotations.Set(kPipelineApplied, Bool(diagnostic.applied));
  annotations.Set(kPipelineMode, String(diagnostic.mode));
  annotations.Set(kPipelineFallbackStage, String(diagnostic.stage));
  annotations.Set(kPipelineFallbackReason, String(diagnostic.reason));
  if (!diagnostic.detail.empty()) {
    annotations.Set(kPipelineFallbackDetail, String(diagnostic.detail));
  }
  if (emit_warning) {
    LOG(WARNING) << "[SunmmioPipeline][" << diagnostic.mode
                 << "][Fallback] stage=" << diagnostic.stage
                 << " reason=" << diagnostic.reason
                 << " detail=" << diagnostic.detail
                 << " extent=" << loop->extent;
  }
  For fallback = loop;
  fallback.CopyOnWrite()->annotations = annotations;
  return fallback;
}

inline For MakePipelineFallback(const For &loop, const std::string &mode,
                                const std::string &stage,
                                const std::string &reason,
                                bool emit_warning = true) {
  return MakePipelineFallback(
      loop, PipelineDiagnostic{false, mode, stage, reason, ""}, emit_warning);
}

inline bool IsPipelineScheduleAnnotation(const String &key) {
  static const std::unordered_set<std::string> keys = {
      "num_stages",
      "iterations",
      "ii",
      "makespan",
      "stage_count",
      "steady_state_max_iter_offset",
      "prologue_orders",
      "body_orders",
      "epilogue_orders",
      "dynamic_epilogue_orders",
      "used_buffers",
      "versioned_buffers",
      "bank_peer_buffers",
      "version_axis_buffers",
      "runtime_multiversion_buffers",
      "runtime_banked_buffers",
      "runtime_resident_banked_buffers",
      "runtime_bank_peer_buffers",
      "runtime_bank_start_phases",
      "runtime_bank_read_delta_parities",
      "runtime_bank_writer_phases",
      "runtime_bank_reader_phases",
      "runtime_bank_flip_modes",
      "mx_pipeline_slots",
      "mx_pipeline_initial_fields",
      "mx_pipeline_live_out_regions",
  };
  return keys.count(std::string(key)) != 0;
}

class PipelineAtomicFallbackRewriter : public StmtMutator {
public:
  PipelineAtomicFallbackRewriter(std::string mode, std::string stage,
                                 std::string reason, std::string detail)
      : diagnostic_{false, std::move(mode), std::move(stage), std::move(reason),
                    std::move(detail)} {}

  bool changed() const { return changed_; }

private:
  Stmt VisitStmt_(const ForNode *op) final {
    For loop = Downcast<For>(StmtMutator::VisitStmt_(op));
    if (!op->annotations.count(kPipelineRequested) &&
        !op->annotations.count("prologue_orders") &&
        !op->annotations.count("body_orders")) {
      return loop;
    }
    Map<String, Any> annotations;
    for (const auto &kv : loop->annotations) {
      if (!IsPipelineScheduleAnnotation(kv.first) &&
          kv.first != kPipelineApplied && kv.first != kPipelineFallbackStage &&
          kv.first != kPipelineFallbackReason &&
          kv.first != kPipelineFallbackDetail) {
        annotations.Set(kv.first, kv.second);
      }
    }
    loop.CopyOnWrite()->annotations = annotations;
    changed_ = true;
    return MakePipelineFallback(loop, diagnostic_, false);
  }

  PipelineDiagnostic diagnostic_;
  bool changed_{false};
};

inline PrimFunc
MakePipelineFunctionFallback(const PrimFunc &original,
                             const PipelineDiagnostic &diagnostic) {
  PipelineAtomicFallbackRewriter rewriter(diagnostic.mode, diagnostic.stage,
                                          diagnostic.reason, diagnostic.detail);
  PrimFunc fallback = original;
  auto *fptr = fallback.CopyOnWrite();
  fptr->body = rewriter(original->body);
  LOG(WARNING) << "[SunmmioPipeline][" << diagnostic.mode
               << "][AtomicFallback] stage=" << diagnostic.stage
               << " reason=" << diagnostic.reason
               << " detail=" << diagnostic.detail;
  return fallback;
}

inline bool IsUnscheduledScalarPipeline(const ForNode *loop) {
  auto stage = loop->annotations.Get(kPipelineFallbackStage);
  auto reason = loop->annotations.Get(kPipelineFallbackReason);
  if (!stage || !reason || Downcast<String>(stage.value()) != "planning") {
    return false;
  }
  String value = Downcast<String>(reason.value());
  return value == "unsupported_scalar_store" || value == "scalar_control_flow";
}

// The version-axis and bank rewriters operate on the entire function. Prove
// isolation in the original allocation namespace, before those rewrites.
class ScalarPipelineFallbackIsolation : public StmtExprVisitor {
public:
  static bool Prove(const PrimFunc &func, const Array<Buffer> &remapped) {
    ScalarPipelineFallbackIsolation analysis;
    for (const auto &[_, buffer] : func->buffer_map) {
      analysis.arguments_.insert(buffer->data.get());
    }
    for (const Buffer &buffer : remapped) {
      analysis.remapped_.insert(buffer->data.get());
    }
    analysis.VisitStmt(func->body);
    if (!analysis.found_fallback_ || !analysis.safe_) {
      return false;
    }
    for (const auto *storage : analysis.fallback_accesses_) {
      if (!analysis.allocations_.count(storage) &&
          !analysis.arguments_.count(storage)) {
        return false;
      }
    }
    for (const auto *storage : analysis.remapped_) {
      if (!analysis.allocations_.count(storage) ||
          analysis.fallback_accesses_.count(storage)) {
        return false;
      }
    }
    return true;
  }

private:
  void VisitStmt_(const ForNode *op) final {
    bool fallback = IsUnscheduledScalarPipeline(op);
    auto stages = op->annotations.Get("num_stages");
    bool pipeline = op->annotations.count(kPipelineRequested) ||
                    op->annotations.count("iterations") ||
                    (stages && Downcast<IntImm>(stages.value())->value > 0);
    found_fallback_ |= fallback;
    if (op->annotations.count(kMXPipelineSlots) ||
        (fallback && (in_pipeline_ || scope_reads_remapped_ ||
                      op->kind != ForKind::kSerial)) ||
        (in_fallback_ && pipeline)) {
      safe_ = false;
    }
    if (fallback) {
      for (const auto &[key, _] : op->annotations) {
        if (key != "num_stages" && IsPipelineScheduleAnnotation(key)) {
          safe_ = false;
        }
      }
    }
    bool parent_pipeline = in_pipeline_;
    bool parent_fallback = in_fallback_;
    in_pipeline_ |= pipeline;
    in_fallback_ |= fallback;
    VisitScope(
        [&] {
          VisitExpr(op->min);
          VisitExpr(op->extent);
          if (op->step) {
            VisitExpr(op->step.value());
          }
        },
        [&] { VisitStmt(op->body); });
    in_pipeline_ = parent_pipeline;
    in_fallback_ = parent_fallback;
  }

  void VisitStmt_(const BlockNode *op) final {
    for (const Buffer &buffer : op->alloc_buffers) {
      allocations_.insert(buffer->data.get());
    }
    safe_ &= op->match_buffers.empty();
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const LetStmtNode *op) final {
    safe_ &= !op->var.dtype().is_handle();
    VisitScope([&] { VisitExpr(op->value); }, [&] { VisitStmt(op->body); });
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    VisitScope([&] { VisitExpr(op->condition); },
               [&] {
                 VisitStmt(op->then_case);
                 if (op->else_case) {
                   VisitStmt(op->else_case.value());
                 }
               });
  }

  void VisitStmt_(const WhileNode *op) final {
    VisitScope([&] { VisitExpr(op->condition); }, [&] { VisitStmt(op->body); });
  }

  void VisitStmt_(const BlockRealizeNode *op) final {
    VisitScope(
        [&] {
          for (const PrimExpr &value : op->iter_values) {
            VisitExpr(value);
          }
          VisitExpr(op->predicate);
        },
        [&] { VisitStmt(op->block); });
  }

  template <typename VisitHeader, typename VisitBody>
  void VisitScope(VisitHeader header, VisitBody body) {
    // A rejected loop can inherit a value or condition from outside its own
    // body. A remapped load in an enclosing scope is also a dependency.
    bool parent_reads_remapped = scope_reads_remapped_;
    in_scope_header_ = true;
    header();
    in_scope_header_ = false;
    body();
    scope_reads_remapped_ = parent_reads_remapped;
  }

  void VisitExpr_(const LetNode *op) final {
    safe_ &= !op->var.dtype().is_handle();
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const VarNode *op) final { safe_ &= !op->dtype.is_handle(); }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::address_of()) ||
        op->op.same_as(builtin::tvm_access_ptr()) ||
        op->op.same_as(tl::access_ptr())) {
      safe_ = false;
    }
    if (in_fallback_ && !op->op.same_as(tl::dma_copy()) &&
        !op->op.same_as(RegionOp::Get()) && !op->op.same_as(tl::odma_unit())) {
      static const auto effects =
          Op::GetAttrMap<TCallEffectKind>("TCallEffectKind");
      const auto *callee = op->op.as<OpNode>();
      safe_ &= callee && !op->dtype.is_handle() &&
               effects.count(ffi::GetRef<Op>(callee)) &&
               effects[ffi::GetRef<Op>(callee)]->value <=
                   static_cast<int>(CallEffectKind::kPure);
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    RecordAccess(op->buffer);
    StmtExprVisitor::VisitStmt_(op);
    if (op->predicate) {
      VisitExpr(op->predicate.value());
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    RecordAccess(op->buffer);
    StmtExprVisitor::VisitExpr_(op);
    if (op->predicate) {
      VisitExpr(op->predicate.value());
    }
  }

  void RecordAccess(const Buffer &buffer) {
    const auto *storage = buffer->data.get();
    if (in_scope_header_ && remapped_.count(storage)) {
      scope_reads_remapped_ = true;
    }
    if (in_fallback_) {
      safe_ &= buffer.scope() == kSunmmioScopeRSRAM || IsGlobalBuffer(buffer);
      for (const PrimExpr &extent : buffer->shape) {
        safe_ &= SideEffect(extent) <= CallEffectKind::kPure;
      }
      for (const PrimExpr &stride : buffer->strides) {
        safe_ &= SideEffect(stride) <= CallEffectKind::kPure;
      }
      safe_ &= SideEffect(buffer->elem_offset) <= CallEffectKind::kPure;
      fallback_accesses_.insert(storage);
    }
  }

  std::unordered_set<const VarNode *> arguments_;
  std::unordered_set<const VarNode *> allocations_;
  std::unordered_set<const VarNode *> fallback_accesses_;
  std::unordered_set<const VarNode *> remapped_;
  bool found_fallback_{false};
  bool safe_{true};
  bool in_pipeline_{false};
  bool in_fallback_{false};
  bool in_scope_header_{false};
  bool scope_reads_remapped_{false};
};

class PipelineFallbackValidator : public StmtVisitor {
public:
  static Optional<String> FindDisallowed(const Stmt &body,
                                         bool isolated_scalar_fallbacks) {
    PipelineFallbackValidator validator(isolated_scalar_fallbacks);
    validator(body);
    return validator.reason_;
  }

private:
  explicit PipelineFallbackValidator(bool isolated_scalar_fallbacks)
      : isolated_scalar_fallbacks_(isolated_scalar_fallbacks) {}

  void VisitStmt_(const ForNode *op) final {
    auto reason = op->annotations.Get(kPipelineFallbackReason);
    if (reason && !reason_) {
      String value = Downcast<String>(reason.value());
      if (value != "runtime_short_extent" && value != "single_command" &&
          !(isolated_scalar_fallbacks_ && IsUnscheduledScalarPipeline(op))) {
        reason_ = value;
      }
    }
    StmtVisitor::VisitStmt_(op);
  }

  Optional<String> reason_;
  bool isolated_scalar_fallbacks_;
};

} // namespace tl
} // namespace tvm

#endif // TILELANG_TRANSFORM_SUNMMIO_PIPELINE_DIAGNOSTIC_H_
