#ifndef TL_SUNMMIO_PIPELINE_LOOP_BOUNDS_H_
#define TL_SUNMMIO_PIPELINE_LOOP_BOUNDS_H_

#include <tvm/tir/analysis.h>
#include <tvm/tir/stmt.h>

#include <utility>
#include <vector>

namespace tvm {
namespace tl {
// Capture reads of mutable state before executing any part of the schedule.
class PipelineLoopBounds {
public:
  explicit PipelineLoopBounds(tir::For *loop) {
    PrimExpr min = Bind((*loop)->min, "pipeline_min");
    PrimExpr extent = Bind((*loop)->extent, "pipeline_extent");
    if (!bindings_.empty()) {
      auto *node = loop->CopyOnWrite();
      node->min = min;
      node->extent = extent;
    }
  }

  tir::Stmt Wrap(tir::Stmt body) const {
    for (auto it = bindings_.rbegin(); it != bindings_.rend(); ++it) {
      body = tir::LetStmt(it->first, it->second, std::move(body));
    }
    return body;
  }

private:
  PrimExpr Bind(const PrimExpr &value, const char *name) {
    if (tir::SideEffect(value) != tir::CallEffectKind::kReadState) {
      return value;
    }
    tir::Var var(name, value.dtype());
    bindings_.emplace_back(var, value);
    return var;
  }

  std::vector<std::pair<tir::Var, PrimExpr>> bindings_;
};

} // namespace tl
} // namespace tvm
#endif // TL_SUNMMIO_PIPELINE_LOOP_BOUNDS_H_
