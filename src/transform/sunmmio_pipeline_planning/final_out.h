#ifndef TILELANG_TRANSFORM_SUNMMIO_PIPELINE_FINAL_OUT_H_
#define TILELANG_TRANSFORM_SUNMMIO_PIPELINE_FINAL_OUT_H_

#include "../../op/builtin.h"
#include "../../op/utils.h"
#include "../../target/sunmmio_utils.h"

#include <unordered_set>
#include <vector>

#include <tvm/arith/analyzer.h>
#include <tvm/tir/analysis.h>
#include <tvm/tir/stmt_functor.h>

namespace tvm {
namespace tl {

inline std::vector<const tir::CallNode *>
CollectFinalOutMmas(const tir::Stmt &body) {
  std::vector<const tir::CallNode *> mmas;
  tir::PostOrderVisit(body, [&](const ObjectRef &node) {
    const auto *call = node.as<tir::CallNode>();
    if (call && call->op.same_as(mma_sunmmio()) &&
        MmaSunmmioHasFinalOut(call)) {
      mmas.push_back(call);
    }
  });
  return mmas;
}

inline std::unordered_set<const tir::VarNode *>
CollectFinalOutStorage(const std::vector<const tir::CallNode *> &mmas) {
  std::unordered_set<const tir::VarNode *> storage;
  for (const tir::CallNode *mma : mmas) {
    storage.insert(NormalizeToBufferRegion(mma->args[2])->buffer->data.get());
    storage.insert(NormalizeToBufferRegion(mma->args[kMmaSunmmioArgFinalOut])
                       ->buffer->data.get());
  }
  return storage;
}

class FinalOutLoopAccessChecker : public tir::StmtExprVisitor {
public:
  explicit FinalOutLoopAccessChecker(
      const std::unordered_set<const tir::VarNode *> &storage)
      : storage_(storage) {}

  bool HasOtherAccess(const tir::Stmt &body) {
    VisitStmt(body);
    return has_other_access_;
  }

private:
  void VisitExpr_(const tir::CallNode *call) final {
    if (!call->op.same_as(mma_sunmmio()) || !MmaSunmmioHasFinalOut(call)) {
      StmtExprVisitor::VisitExpr_(call);
      return;
    }
    for (size_t i = 0; i < call->args.size(); ++i) {
      if (i == 2 || i == kMmaSunmmioArgFinalOut) {
        tir::BufferRegion region = NormalizeToBufferRegion(call->args[i]);
        for (const Range &range : region->region) {
          VisitExpr(range->min);
          VisitExpr(range->extent);
        }
      } else {
        VisitExpr(call->args[i]);
      }
    }
  }

  void VisitExpr_(const tir::VarNode *var) final {
    has_other_access_ |= storage_.count(var) != 0;
  }

  void VisitExpr_(const tir::BufferLoadNode *load) final {
    has_other_access_ |= storage_.count(load->buffer->data.get()) != 0;
    StmtExprVisitor::VisitExpr_(load);
  }

  void VisitStmt_(const tir::BufferStoreNode *store) final {
    has_other_access_ |= storage_.count(store->buffer->data.get()) != 0;
    StmtExprVisitor::VisitStmt_(store);
  }

  const std::unordered_set<const tir::VarNode *> &storage_;
  bool has_other_access_{false};
};

// The planners model writes as definite within one logical iteration. A
// final-only store uses a fixed RSRAM tile consumed outside the K loop, so
// recording it as a possible write preserves the original dependencies.
inline const char *
CheckFinalOutPipeline(const tir::ForNode *loop, const tir::Stmt &func_body,
                      const std::vector<const tir::CallNode *> &mmas,
                      const std::unordered_set<const tir::VarNode *> &storage) {
  if (mmas.empty()) {
    return nullptr;
  }

  arith::Analyzer analyzer;
  if (loop->step && !tir::is_one(analyzer.Simplify(loop->step.value()))) {
    return "final_out requires a unit-step K loop";
  }
  PrimExpr last_k = loop->min + loop->extent - 1;
  PrimExpr is_last_k = analyzer.Simplify(tir::EQ(loop->loop_var, last_k));
  for (const tir::CallNode *mma : mmas) {
    const PrimExpr &write_final_out = mma->args[kMmaSunmmioArgWriteFinalOut];
    if (tir::SideEffect(write_final_out) > tir::CallEffectKind::kPure ||
        !analyzer.CanProve(
            tir::EQ(analyzer.Simplify(write_final_out), is_last_k))) {
      return "write_final_out must select the last logical K iteration";
    }
    if (tir::SideEffect(mma->args[5]) > tir::CallEffectKind::kPure) {
      return "final_out pipeline requires a scalar clear_accum expression "
             "without memory loads";
    }
    for (size_t arg : {size_t{2}, size_t{kMmaSunmmioArgFinalOut}}) {
      tir::BufferRegion region = NormalizeToBufferRegion(mma->args[arg]);
      for (size_t i = 0; i < region->region.size(); ++i) {
        if (!analyzer.CanProveEqual(region->region[i]->min, 0) ||
            !analyzer.CanProveEqual(region->region[i]->extent,
                                    region->buffer->shape[i])) {
          return "final_out pipeline requires whole accumulator and output "
                 "tiles";
        }
      }
    }
  }

  std::unordered_set<const tir::VarNode *> local_allocations;
  bool has_alias = false;
  tir::PostOrderVisit(func_body, [&](const ObjectRef &node) {
    if (const auto *block = node.as<tir::BlockNode>()) {
      for (const tir::Buffer &buffer : block->alloc_buffers) {
        local_allocations.insert(buffer->data.get());
      }
      for (const tir::MatchBufferRegion &view : block->match_buffers) {
        has_alias |= storage.count(view->source->buffer->data.get()) ||
                     storage.count(view->buffer->data.get());
      }
    } else if (const auto *alloc = node.as<tir::AllocateNode>()) {
      local_allocations.insert(alloc->buffer_var.get());
    }
  });
  for (const tir::VarNode *var : storage) {
    if (!local_allocations.count(var) || has_alias) {
      return "final_out pipeline requires independent local allocations";
    }
  }
  if (FinalOutLoopAccessChecker(storage).HasOtherAccess(loop->body)) {
    return "final_out pipeline requires exclusive GEMM access to the "
           "accumulator and output inside K";
  }
  return nullptr;
}

} // namespace tl
} // namespace tvm

#endif // TILELANG_TRANSFORM_SUNMMIO_PIPELINE_FINAL_OUT_H_
