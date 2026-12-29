#ifndef TVM_TL_TRANSFORM_SUNMMIO_PIPELINE_MX_PIPELINE_H_
#define TVM_TL_TRANSFORM_SUNMMIO_PIPELINE_MX_PIPELINE_H_

#include "../common/mx_view.h"

#include <tvm/target/target.h>

#include <array>
#include <vector>

namespace tvm::tl {

inline constexpr const char *kMXPipelineSlots = "mx_pipeline_slots";
inline constexpr const char *kMXPipelineInitialFields =
    "mx_pipeline_initial_fields";
inline constexpr const char *kMXPipelineLiveOutRegions =
    "mx_pipeline_live_out_regions";

// Move address-only bindings into the scope of their owning allocation. This
// makes declarations inside a scheduled loop available in its other windows.
tir::PrimFunc PrepareMXPipelineBindings(tir::PrimFunc func);

class MXPipelineAccesses {
public:
  explicit MXPipelineAccesses(const tir::PrimFunc &func);

  struct Access {
    tir::BufferRegion region;
    bool write;
  };
  std::vector<Access> Collect(const tir::Stmt &stmt) const;
  bool Owns(const tir::Buffer &buffer) const;
  bool IsField(const tir::Buffer &buffer) const;
  bool Touches(const tir::Stmt &stmt) const;
  // Report incomplete MX writes even if a top-level guard would otherwise
  // cause the planner to fall back before buffer versioning.
  void CheckCoverage(const tir::ForNode *loop) const { Analyze(loop); }
  ffi::Array<tir::Buffer> VersionedFields(const tir::ForNode *loop) const;
  void Annotate(const tir::ForNode *loop,
                ffi::Map<ffi::String, ffi::Any> *annotations) const;

private:
  struct Parent {
    tir::Buffer buffer;
    std::array<tir::Buffer, 2> fields;
  };
  struct Lifetime {
    const Parent *parent;
    int initial_fields;
    ffi::Array<tir::BufferRegion> live_out_regions;
  };
  std::vector<tir::BufferRegion> Project(const tir::BufferRegion &region) const;
  std::vector<Lifetime> Analyze(const tir::ForNode *loop) const;

  tir::Stmt body_;
  ffi::Optional<Target> target_;
  MXViewMap views_;
  std::vector<Parent> parents_;
  std::unordered_map<const tir::VarNode *, size_t> parent_index_;
};

// Clone a scheduled command and replace same-shape buffers by storage handle.
tir::Stmt RewritePipelineStorage(
    const tir::Stmt &stmt,
    const std::unordered_map<const tir::VarNode *, tir::Buffer> &buffers);

// Both injectors keep the original parent for slot zero and allocate a
// second, independently described 2-D parent next to its owner.
class MXPipelineSlots {
public:
  explicit MXPipelineSlots(const tir::PrimFunc &func);
  void Allocate(tir::PrimFunc *func) const;
  tir::Stmt Rewrite(const tir::Stmt &stmt, const tir::ForNode *loop,
                    int slot) const;
  tir::Stmt Finish(const tir::Stmt &stmt, const tir::ForNode *loop) const;

private:
  MXViewMap views_;
  Target target_;
  ffi::Map<tir::Buffer, tir::Buffer> parents_;
  std::unordered_map<const tir::VarNode *, tir::Buffer> peers_;
  std::unordered_map<const tir::VarNode *, tir::Buffer> fields_;
};

} // namespace tvm::tl

#endif
