#pragma once
#include "../layout/layout.h"
#include "../target/sunmmio_utils.h"
#include <tvm/tir/stmt.h>
#include <unordered_set>
namespace tvm {
namespace tl {
Optional<tir::Stmt>
TryPackLanes(const tir::ForNode *loop, const Map<tir::Buffer, Layout> &layouts,
             const SunmmioTileProcessorConfig &config,
             const std::unordered_set<const tir::BufferNode *> &allocated);
}
} // namespace tvm
