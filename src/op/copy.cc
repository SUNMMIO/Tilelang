/*!
 * \file tl/op/copy.cc
 * \brief Define copy operator for various memory transfer strategies (Normal,
 *        Bulk/TMA, LDSM/STSM) and lowering logic for GPU code generation.
 *
 * implementing memory copy operations that can target CPUs or GPUs with
 * optimization for different instructions like bulk copy, matrix load/store,
 * and Hopper's new TMA (Tensor Memory Accelerator).
 */

#include "copy.h"
#include "../layout/cute_layout.h"
#include "../layout/tcgen05_layout.h"
#include "../target/sunmmio_utils.h"
#include "../target/utils.h"
#include "../transform/common/attr.h"
#include "../transform/common/loop_fusion_utils.h"
#include "../transform/loop_partition.h"
#include "../transform/loop_vectorize.h"
#include "utils.h"

#include "builtin.h"
#include <tvm/tir/builtin.h>
#include <tvm/tir/op.h>
#include <tvm/tir/op_attr_types.h>
#include <tvm/tir/transform.h>

#include <algorithm>
#include <optional>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tir;

namespace {

constexpr int kDramRowAlignBytes = 1024;

struct RsramDmaCopyPlan {
  std::vector<int64_t> src_tiled_dims;
  std::vector<int64_t> dst_tiled_dims;
  std::vector<int64_t> view_shape;
};

using StaticDim = std::pair<int64_t, int64_t>;

std::optional<std::vector<StaticDim>>
CollectStaticNonUnitDims(const Array<Range> &ranges,
                         arith::Analyzer *analyzer) {
  std::vector<StaticDim> result;
  for (int64_t dim = 0; dim < static_cast<int64_t>(ranges.size()); ++dim) {
    PrimExpr extent = analyzer->Simplify(ranges[dim]->extent);
    const auto *imm = extent.as<IntImmNode>();
    if (!imm || imm->value <= 0) {
      return std::nullopt;
    }
    if (imm->value != 1) {
      result.emplace_back(dim, imm->value);
    }
  }
  return result;
}

std::optional<int64_t> GetInnermostStaticStride(const CuteLayoutNode *layout,
                                                int64_t dim,
                                                arith::Analyzer *analyzer) {
  Array<PrimExpr> mode_shapes = layout->GetModeShapeOfDim(dim);
  Array<PrimExpr> mode_strides = layout->GetModeStrideOfDim(dim);
  ICHECK_EQ(mode_shapes.size(), mode_strides.size());

  std::optional<int64_t> result;
  for (size_t i = 0; i < mode_shapes.size(); ++i) {
    PrimExpr shape = analyzer->Simplify(mode_shapes[i]);
    const auto *shape_imm = shape.as<IntImmNode>();
    if (!shape_imm || shape_imm->value <= 0) {
      return std::nullopt;
    }
    if (shape_imm->value == 1) {
      continue;
    }

    PrimExpr stride = analyzer->Simplify(mode_strides[i]);
    const auto *stride_imm = stride.as<IntImmNode>();
    if (!stride_imm || stride_imm->value <= 0) {
      return std::nullopt;
    }
    result = result.has_value() ? std::min(*result, stride_imm->value)
                                : stride_imm->value;
  }
  return result;
}

std::optional<Layout> LookupCopyLayout(const LayoutMap &layout_map,
                                       const Buffer &buffer) {
  if (layout_map.count(buffer)) {
    return layout_map[buffer];
  }
  for (const auto &[candidate, layout] : layout_map) {
    if (candidate->data.same_as(buffer->data)) {
      return layout;
    }
  }
  return std::nullopt;
}

std::optional<RsramDmaCopyPlan>
TryPlanRsramDmaCopy(const Buffer &src, const Array<Range> &src_ranges,
                    const Buffer &dst, const Array<Range> &dst_ranges,
                    const LayoutMap &layout_map, arith::Analyzer *analyzer) {
  if (src.scope() != kSunmmioScopeRSRAM || dst.scope() != kSunmmioScopeRSRAM ||
      src->dtype != dst->dtype || sunmmio::IsMXDType(src->dtype)) {
    return std::nullopt;
  }

  auto src_dims = CollectStaticNonUnitDims(src_ranges, analyzer);
  auto dst_dims = CollectStaticNonUnitDims(dst_ranges, analyzer);
  if (!src_dims || !dst_dims || src_dims->empty() ||
      src_dims->size() != dst_dims->size() || src_dims->size() > 2) {
    return std::nullopt;
  }

  bool axis_positions_differ = false;
  for (size_t i = 0; i < src_dims->size(); ++i) {
    if ((*src_dims)[i].second != (*dst_dims)[i].second) {
      return std::nullopt;
    }
    axis_positions_differ |= (*src_dims)[i].first != (*dst_dims)[i].first;
  }
  if (!axis_positions_differ) {
    return std::nullopt;
  }

  std::optional<Layout> src_layout = LookupCopyLayout(layout_map, src);
  std::optional<Layout> dst_layout = LookupCopyLayout(layout_map, dst);
  if (!src_layout || !dst_layout) {
    return std::nullopt;
  }
  const auto *src_cute = src_layout->as<CuteLayoutNode>();
  const auto *dst_cute = dst_layout->as<CuteLayoutNode>();
  if (!src_cute || !dst_cute) {
    return std::nullopt;
  }

  struct AxisPair {
    int64_t src_dim;
    int64_t dst_dim;
    int64_t extent;
    int64_t src_stride;
    int64_t dst_stride;
  };
  std::vector<AxisPair> axes;
  auto is_tile_aligned = [&](const Array<Range> &ranges, int64_t dim) {
    const Range &range = ranges[dim];
    return analyzer->CanProveEqual(FloorMod(range->min, range->extent), 0);
  };
  for (size_t i = 0; i < src_dims->size(); ++i) {
    int64_t src_dim = (*src_dims)[i].first;
    int64_t dst_dim = (*dst_dims)[i].first;
    auto src_stride = GetInnermostStaticStride(src_cute, src_dim, analyzer);
    auto dst_stride = GetInnermostStaticStride(dst_cute, dst_dim, analyzer);
    if (!src_stride || !dst_stride || !is_tile_aligned(src_ranges, src_dim) ||
        !is_tile_aligned(dst_ranges, dst_dim)) {
      return std::nullopt;
    }
    axes.push_back(
        {src_dim, dst_dim, (*src_dims)[i].second, *src_stride, *dst_stride});
  }

  // Tile-view axes are ordered from the most contiguous physical dimension to
  // the least contiguous one. The destination must preserve that ordering so
  // corresponding tile coordinates describe the same transfer runs.
  std::sort(axes.begin(), axes.end(),
            [](const AxisPair &lhs, const AxisPair &rhs) {
              return lhs.src_stride < rhs.src_stride;
            });
  for (size_t i = 1; i < axes.size(); ++i) {
    if (axes[i - 1].src_stride == axes[i].src_stride ||
        axes[i - 1].dst_stride >= axes[i].dst_stride) {
      return std::nullopt;
    }
  }

  RsramDmaCopyPlan plan;
  for (const AxisPair &axis : axes) {
    plan.src_tiled_dims.push_back(axis.src_dim);
    plan.dst_tiled_dims.push_back(axis.dst_dim);
    plan.view_shape.push_back(axis.extent);
  }
  return plan;
}

Array<Integer> ToIntegerArray(const std::vector<int64_t> &values) {
  Array<Integer> result;
  for (int64_t value : values) {
    result.push_back(Integer(value));
  }
  return result;
}

Map<String, ObjectRef>
MakeRegionPlanAnnotations(const std::vector<int64_t> &tiled_dims,
                          const std::vector<int64_t> &view_shape) {
  Map<String, ObjectRef> annotations;
  annotations.Set(attr::kSunmmioRegionTiledDims, ToIntegerArray(tiled_dims));
  annotations.Set(attr::kSunmmioRegionViewShape, ToIntegerArray(view_shape));
  return annotations;
}

static bool SameLayoutIgnoringSingletonModes(const Layout &lhs,
                                             const Layout &rhs,
                                             arith::Analyzer *analyzer) {
  const auto *lhs_cute = lhs.as<CuteLayoutNode>();
  const auto *rhs_cute = rhs.as<CuteLayoutNode>();
  if (!lhs_cute || !rhs_cute ||
      lhs->InputShape().size() != rhs->InputShape().size()) {
    return false;
  }
  for (size_t dim = 0; dim < lhs->InputShape().size(); ++dim) {
    if (!analyzer->CanProveEqual(lhs->InputShape()[dim],
                                 rhs->InputShape()[dim])) {
      return false;
    }
  }

  Array<Integer> lhs_levels = lhs_cute->GetDimLevels();
  Array<Integer> rhs_levels = rhs_cute->GetDimLevels();
  if (lhs_levels.size() != rhs_levels.size())
    return false;
  Array<PrimExpr> lhs_shapes = lhs_cute->GetModeShape();
  Array<PrimExpr> rhs_shapes = rhs_cute->GetModeShape();
  Array<PrimExpr> lhs_strides = lhs_cute->GetModeStride();
  Array<PrimExpr> rhs_strides = rhs_cute->GetModeStride();
  size_t lhs_offset = 0, rhs_offset = 0;
  for (size_t dim = 0; dim < lhs_levels.size(); ++dim) {
    std::vector<std::pair<PrimExpr, PrimExpr>> lhs_modes;
    std::vector<std::pair<PrimExpr, PrimExpr>> rhs_modes;
    for (int level = 0; level < lhs_levels[dim].IntValue(); ++level) {
      if (!analyzer->CanProveEqual(lhs_shapes[lhs_offset + level], 1))
        lhs_modes.emplace_back(lhs_shapes[lhs_offset + level],
                               lhs_strides[lhs_offset + level]);
    }
    for (int level = 0; level < rhs_levels[dim].IntValue(); ++level) {
      if (!analyzer->CanProveEqual(rhs_shapes[rhs_offset + level], 1))
        rhs_modes.emplace_back(rhs_shapes[rhs_offset + level],
                               rhs_strides[rhs_offset + level]);
    }
    lhs_offset += lhs_levels[dim].IntValue();
    rhs_offset += rhs_levels[dim].IntValue();
    if (lhs_modes.size() != rhs_modes.size())
      return false;
    for (size_t mode = 0; mode < lhs_modes.size(); ++mode) {
      if (!analyzer->CanProveEqual(lhs_modes[mode].first,
                                   rhs_modes[mode].first) ||
          !analyzer->CanProveEqual(lhs_modes[mode].second,
                                   rhs_modes[mode].second)) {
        return false;
      }
    }
  }
  return true;
}

bool IsDramRsramPair(const Buffer &src, const Buffer &dst) {
  return (src.scope() == "global" && dst.scope() == kSunmmioScopeRSRAM) ||
         (src.scope() == kSunmmioScopeRSRAM && dst.scope() == "global");
}

bool CoversWholeBuffer(const Buffer &buffer, const Array<Range> &ranges,
                       arith::Analyzer *analyzer) {
  if (ranges.size() != buffer->shape.size()) {
    return false;
  }
  for (size_t i = 0; i < ranges.size(); ++i) {
    if (!analyzer->CanProveEqual(ranges[i]->min, 0) ||
        !analyzer->CanProveEqual(ranges[i]->extent, buffer->shape[i])) {
      return false;
    }
  }
  return true;
}

bool MatchEffectiveDims(const std::vector<StaticDim> &src,
                        const std::vector<StaticDim> &dst) {
  return src.size() == dst.size() &&
         std::equal(src.begin(), src.end(), dst.begin(),
                    [](const StaticDim &a, const StaticDim &b) {
                      return a.second == b.second;
                    });
}

std::optional<std::pair<int64_t, PrimExpr>>
FindNonCompactStride(const Buffer &buffer, const std::vector<StaticDim> &dims,
                     arith::Analyzer *analyzer) {
  if (buffer->strides.empty()) {
    return std::nullopt;
  }
  // MeshTensor records logical strides separately from the physical layout.
  // A unit-axis stride does not affect the address of any element.
  PrimExpr stride = make_const(buffer->strides.back().dtype(), 1);
  for (auto it = dims.rbegin(); it != dims.rend(); ++it) {
    if (!analyzer->CanProveEqual(buffer->strides[it->first], stride)) {
      return std::make_pair(it->first, stride);
    }
    stride = analyzer->Simplify(stride * buffer->shape[it->first]);
  }
  return std::nullopt;
}

bool IsCompactCopyLayout(const Buffer &buffer, const Layout &layout,
                         arith::Analyzer *analyzer) {
  return layout.defined() &&
         SameLayoutIgnoringSingletonModes(
             layout, sunmmio::MakeRowMajor(buffer->shape), analyzer);
}

} // namespace
// Constructs a Copy operator node from call arguments and annotations.
// args[0]: source region, args[1]: destination region
// annotations: Map containing coalesced_width, disable_tma, eviction_policy,
// etc.
Copy::Copy(Array<PrimExpr> args, Map<String, ObjectRef> annotations) {
  ObjectPtr<CopyNode> node = tvm::ffi::make_object<CopyNode>();
  Array<Range> rgs[2];
  Buffer bf[2];
  for (int i = 0; i < 2; i++) {
    auto region = NormalizeToBufferRegion(args[i]);
    rgs[i] = region->region;
    bf[i] = region->buffer;
  }
  std::tie(node->src, node->dst) = std::tie(bf[0], bf[1]);
  std::tie(node->src_range, node->dst_range) = std::tie(rgs[0], rgs[1]);
  // Copy annotations from the Call node
  node->annotations = annotations;
  data_ = std::move(node);
}

// Creates a shallow clone of this CopyNode.
TileOperator CopyNode::Clone() const {
  auto op = tvm::ffi::make_object<CopyNode>(*this);
  if (par_op_.defined()) {
    op->par_op_ = Downcast<ParallelOp>(par_op_->Clone());
  }
  return Copy(op);
}

// Creates iterator variables for dimensions with extent > 1.
Array<IterVar> CopyNode::MakeIterVars() const {
  // Choose the range set from the lowest-level memory scope between src and
  // dst. Scope levels: global < shared/shared.dyn/shared.tmem < local.fragment
  // (fragment)
  auto scope_level = [](const Buffer &b) -> int {
    String s = b.scope();
    if (s == "local.fragment" || s == "local")
      return 2;
    if (s == "shared" || s == "shared.dyn" || s == "shared.tmem")
      return 1;
    // default to global level for unknown scopes
    return 0;
  };

  int src_level = scope_level(src);
  int dst_level = scope_level(dst);
  bool base_is_src = (src_level >= dst_level);
  const Array<Range> &base_ranges = base_is_src ? src_range : dst_range;

  // Sanity check: when switching away from the original (src_range),
  // ensure the chosen base ranges are not provably smaller than the original
  // per dimension. This guards against generating undersized loop domains.
  // Improved logic: use two pointers to traverse both base_ranges and
  // src_range, skipping dimensions with extent == 1. The number of non-1
  // extents must match.
  arith::Analyzer analyzer;

  size_t base_dim = 0, src_dim = 0;
  while (base_dim < base_ranges.size() && src_dim < src_range.size()) {
    // Skip base extents that are 1
    while (base_dim < base_ranges.size() &&
           is_one(base_ranges[base_dim]->extent)) {
      ++base_dim;
    }
    // Skip src extents that are 1
    while (src_dim < src_range.size() && is_one(src_range[src_dim]->extent)) {
      ++src_dim;
    }
    // Both indices now at non-1, or at end
    if (base_dim < base_ranges.size() && src_dim < src_range.size()) {
      PrimExpr base_ext = base_ranges[base_dim]->extent;
      PrimExpr src_ext = src_range[src_dim]->extent;
      // Only fail if base extent is provably smaller than src extent
      if (analyzer.CanProve(base_ext < src_ext)) {
        std::ostringstream oss;
        oss << "Selected loop range is smaller than original src range at "
               "matched non-1 dimension: "
            << "base(extent=" << base_ext
            << ", scope=" << (base_is_src ? src.scope() : dst.scope())
            << ", min=" << base_ranges[base_dim]->min
            << ", base_dim=" << base_dim << ") < src(extent=" << src_ext
            << ", min=" << src_range[src_dim]->min << ", src_dim=" << src_dim
            << ", scope=" << src.scope() << ") for src=" << src->name
            << ", dst=" << dst->name << "\n";
        oss << "src buffer: " << src->name << ", scope=" << src.scope() << "\n";
        oss << "dst buffer: " << dst->name << ", scope=" << dst.scope() << "\n";
        oss << "base_ranges[" << base_dim
            << "]: min=" << base_ranges[base_dim]->min
            << ", extent=" << base_ext << "\n";
        oss << "src_ranges[" << src_dim << "]: min=" << src_range[src_dim]->min
            << ", extent=" << src_ext << "\n";
        LOG(FATAL) << oss.str();
      }
      ++base_dim;
      ++src_dim;
    }
  }

  // Any remaining unmatched dimensions in either range must all have extent ==
  // 1
  while (base_dim < base_ranges.size()) {
    ICHECK(is_one(base_ranges[base_dim]->extent))
        << "base_ranges has extra non-1 extent at dim " << base_dim;
    ++base_dim;
  }
  while (src_dim < src_range.size()) {
    ICHECK(is_one(src_range[src_dim]->extent))
        << "src_range has extra non-1 extent at dim " << src_dim;
    ++src_dim;
  }

  Array<IterVar> loop_vars;
  size_t idx = 0;
  for (size_t i = 0; i < base_ranges.size(); i++) {
    if (is_one(base_ranges[i]->extent))
      continue;
    Var var = Var(std::string{char('i' + idx)}, base_ranges[i]->extent->dtype);
    idx++;
    loop_vars.push_back(
        {Range(0, base_ranges[i]->extent), var, IterVarType::kDataPar});
  }
  return loop_vars;
}

// Generates index expressions for accessing src (src_dst=0) or dst (src_dst=1)
// buffers.
Array<PrimExpr> CopyNode::MakeIndices(const Array<IterVar> &ivs,
                                      int src_dst) const {
  Array<PrimExpr> indices;
  Array<Range> ranges = src_dst == 0 ? src_range : dst_range;
  size_t idx = 0;
  for (size_t i = 0; i < ranges.size(); i++) {
    if (is_one(ranges[i]->extent))
      indices.push_back(ranges[i]->min);
    else {
      indices.push_back(ranges[i]->min + ivs[idx]->var);
      idx++;
    }
  }
  ICHECK(idx == ivs.size())
      << "idx = " << idx << ", ivs.size() = " << ivs.size()
      << "src name = " << src->name << ", dst name = " << dst->name;
  return indices;
}

// Builds a boundary predicate for memory accesses.
// Returns a conjunction of bounds checks, or empty PrimExpr if all checks pass.
PrimExpr CopyNode::MakePredicate(arith::Analyzer *analyzer,
                                 const Array<IterVar> &ivs,
                                 Array<PrimExpr> extents, int src_dst) const {
  Array<Range> ranges = src_dst == 0 ? src_range : dst_range;

  Array<PrimExpr> cond_list;
  ICHECK(extents.size() == ranges.size()) << extents << " " << ranges;
  size_t idx = 0;
  for (size_t i = 0; i < ranges.size(); i++) {
    if (is_one(ranges[i]->extent))
      continue;
    PrimExpr cond = ranges[i]->min + ivs[idx]->var < extents[i];
    if (!analyzer->CanProve(cond, arith::ProofStrength::kSymbolicBound)) {
      cond_list.push_back(cond);
    }
    cond = ranges[i]->min + ivs[idx]->var >= 0;
    if (!analyzer->CanProve(cond, arith::ProofStrength::kSymbolicBound)) {
      cond_list.push_back(cond);
    }
    idx++;
  }
  if (cond_list.empty())
    return {};
  else {
    PrimExpr cond = cond_list[0];
    for (size_t i = 1; i < cond_list.size(); i++)
      cond = And(cond, cond_list[i]);
    return cond;
  }
}

// Constructs a SIMT-style nested loop that implements the copy.
For CopyNode::MakeSIMTLoop(arith::Analyzer *analyzer) const {
  Array<IterVar> loop_vars = MakeIterVars();
  bool is_scalar = loop_vars.empty();

  for (const auto &iv : loop_vars)
    analyzer->Bind(iv->var, iv->dom);
  ICHECK(loop_vars.size() <= src_range.size())
      << "loop_vars.size() = " << loop_vars.size()
      << ", src_range.size() = " << src_range.size() << ", src = " << src->name
      << ", dst = " << dst->name;

  ICHECK(loop_vars.size() <= dst_range.size())
      << "loop_vars.size() = " << loop_vars.size()
      << ", dst_range.size() = " << dst_range.size() << ", src = " << src->name
      << ", dst = " << dst->name;

  Array<PrimExpr> src_indices = MakeIndices(loop_vars, 0);
  Array<PrimExpr> dst_indices = MakeIndices(loop_vars, 1);

  PrimExpr src_predicate = MakePredicate(analyzer, loop_vars, src->shape, 0);
  PrimExpr dst_predicate = MakePredicate(analyzer, loop_vars, dst->shape, 1);

  PrimExpr value = BufferLoad(src, src_indices);
  if (src->dtype != dst->dtype)
    value = Cast(dst->dtype, value);
  if (src_predicate.defined())
    value = if_then_else(src_predicate, value, make_zero(dst->dtype));

  Stmt body = BufferStore(dst, value, dst_indices);
  if (dst_predicate.defined())
    body = IfThenElse(dst_predicate, body);
  if (is_scalar) {
    return For(Var("i"), 0, 1, ForKind::kSerial, body);
  }

  for (int i = loop_vars.size() - 1; i >= 0; i--) {
    Map<String, ObjectRef> loop_annotations;

    // Only attach the parallel related annotations on the outermost loop (i ==
    // 0)
    if (i == 0) {
      if (annotations.count(tl::attr::kCoalescedWidth)) {
        loop_annotations.Set(
            tl::attr::kCoalescedWidth,
            annotations.Get(tl::attr::kCoalescedWidth).value());
      }
      if (annotations.count(tl::attr::kParallelLoopLayout)) {
        loop_annotations.Set(
            tl::attr::kParallelLoopLayout,
            annotations.Get(tl::attr::kParallelLoopLayout).value());
      }
    }

    body = For(loop_vars[i]->var, 0, loop_vars[i]->dom->extent,
               ForKind::kParallel, body, std::nullopt, loop_annotations);
  }
  return Downcast<For>(body);
}

// Computes a linearized shared-memory layout for TMA transfers.
// Maps [i, j] -> [i // 256, j // 256, i % 256, j % 256]
Layout CopyNode::ComputeLinearLayout(const Buffer &shared_tensor) const {
  Array<PrimExpr> input_size = shared_tensor->shape;
  Array<PrimExpr> forward_vars;
  for (size_t i = 0; i < input_size.size(); i++) {
    forward_vars.push_back(InputPlaceholder(i));
  }
  // [i, j] -> [i // 256, j // 256, i % 256, j % 256]
  Array<PrimExpr> forward_index;
  for (size_t i = 0; i < input_size.size(); i++) {
    forward_index.push_back(FloorDiv(forward_vars[i], 256));
  }
  for (size_t i = 0; i < input_size.size(); i++) {
    forward_index.push_back(FloorMod(forward_vars[i], 256));
  }
  return Layout(input_size, forward_index);
}

// Infers memory layouts for this Copy operation based on target and copy
// instruction.
LayoutMap CopyNode::InferLayout(const LayoutInferArgs &T,
                                InferLevel level) const {
  auto target = T.target;
  using namespace tvm::transform;
  PassContext pass_ctx = PassContext::Current();
  bool disable_tma_lower =
      pass_ctx->GetConfig<Bool>(kDisableTMALower, Bool(false)).value();
  auto copy_inst = GetCopyInst(target, disable_tma_lower || GetDisableTMA(),
                               T.layout_map, T.analyzer, T.buffer_oob);

  // If user annotated a loop layout on T.copy, enforce SIMT (normal) copy.
  // Parallel-loop layout only applies to SIMT-style loops we generate here;
  // other copy instructions (TMA/LDSM/STSM/TMem) are incompatible.
  if (annotations.count(tl::attr::kParallelLoopLayout)) {
    if (copy_inst != CopyInst::kNormal) {
      std::ostringstream oss;
      oss << "T.copy loop layout annotation requires SIMT copy; got "
          << CopyInstToString(copy_inst) << " for src=" << src->name
          << ", dst=" << dst->name
          << ". Remove loop_layout or change copy pattern.";
      LOG(FATAL) << oss.str();
    }
  }

  // Handle tensor memory (tmem) layout inference
  if (copy_inst == CopyInst::kTMemLoad || copy_inst == CopyInst::kTMemStore) {
    // Tensor memory copy
    // TODO (mzw) Add support for tcgen05.st/cp (in conj. with LowerTmemCopy)
    ICHECK(copy_inst == CopyInst::kTMemLoad)
        << "Only support tensor memory copy from shared.tmem to local.fragment "
           "currently";
    LayoutMap results;
    if (!T.layout_map.count(dst) && T.layout_map.count(src)) {
      // Use the default layout (32dp32b) if not specified
      // NOTE (mzw) We will check the layout in LowerTmemCopy(), so don't
      // worry for tmem-incompatible layout
      Layout src_layout = T.layout_map[src];
      Array<IterVar> logical_coords = MakeIterVars();
      Array<PrimExpr> logical_coords_var = {logical_coords[0]->var,
                                            logical_coords[1]->var};
      Array<PrimExpr> phy_indices = src_layout->Forward(logical_coords_var);

      // Tmem physical coord range analysis
      auto analyzer = std::make_shared<arith::Analyzer>();
      for (const auto &iv : logical_coords)
        analyzer->Bind(iv->var, iv->dom);
      arith::ConstIntBound phy_row_bounds =
          analyzer->const_int_bound(phy_indices[0]);
      arith::ConstIntBound phy_col_bounds =
          analyzer->const_int_bound(phy_indices[1]);
      Range row_dom = Range((int)(phy_row_bounds->min_value),
                            (int)(phy_row_bounds->max_value + 1));
      Range col_dom = Range((int)(phy_col_bounds->min_value),
                            (int)(phy_col_bounds->max_value + 1));

      constexpr int WARP_SIZE = 32; // Set to 32 since only sm100 is supported
      constexpr int WARPGROUP_SIZE = 4 * WARP_SIZE;
      ICHECK(is_const_int(T.thread_bounds->extent))
          << "Tensor memory copy requires thread_bounds->extent (num_threads) "
             "to be constant integers";
      int num_threads = *as_const_int(T.thread_bounds->extent);
      ICHECK(num_threads % WARPGROUP_SIZE == 0)
          << "Tensor memory copy requires thread bounds to be aligned to "
             "warpgroups, but found "
          << "thread range = " << T.thread_bounds;

      for (int num_useful_wgs = num_threads / WARPGROUP_SIZE;
           num_useful_wgs >= 1; --num_useful_wgs) {
        int num_useful_threads = num_useful_wgs * WARPGROUP_SIZE;
        Tcgen05Meta meta = getTcgen05Meta_32dp32b();
        auto [is_success, tmem_coord2frag, num_chunks_each_wg] =
            expandTcgen05Layout(
                meta, phy_col_bounds->max_value - phy_col_bounds->min_value + 1,
                num_useful_threads, row_dom, col_dom);
        if (!is_success) {
          continue;
        }
        Fragment logical_coord2frag =
            Fragment(logical_coords, tmem_coord2frag->Forward(phy_indices),
                     tmem_coord2frag->ForwardThread(phy_indices, std::nullopt),
                     make_itervar("rep", 1));
        results.Set(dst, logical_coord2frag->BindThreadRange(T.thread_bounds));
        break;
      }
    }
    return results;
  }

  if (copy_inst == CopyInst::kBulkLoad || copy_inst == CopyInst::kBulkStore ||
      copy_inst == CopyInst::kBulkLoad1D ||
      copy_inst == CopyInst::kBulkStore1D) {
    // if can apply swizzling, we skip layout inference
    // for bulk load/store, we can directly apply the layout of normal copy
    // This must be a global/shared layout, so we can skip the parallel op
    // layout inference (parallel layout inference only annotate the loop layout
    // and the register layout).
    Map<Buffer, Layout> result_map;

    bool is_tma_1d = copy_inst == CopyInst::kBulkLoad1D ||
                     copy_inst == CopyInst::kBulkStore1D;
    bool is_load =
        copy_inst == CopyInst::kBulkLoad || copy_inst == CopyInst::kBulkLoad1D;
    bool is_store = copy_inst == CopyInst::kBulkStore ||
                    copy_inst == CopyInst::kBulkStore1D;
    auto global_tensor = is_load ? src : dst;
    auto shared_tensor = is_load ? dst : src;
    auto shared_range = is_load ? dst_range : src_range;

    if (is_tma_1d && shared_range.size() == 1) {
      // 1D TMA Store with single dimension can not be swizzled
      // But 1D TMA can also have multiple dimensions when the last
      // dimension is continuous.
      return result_map;
    }

    // Collect fragment buffers from indices and mark them as fully replicated
    // For Bulk Load/Store, fragment buffers used as indices should be
    // replicated across all threads
    PrimExpr thread_extent = T.thread_bounds->extent;
    for (const auto &range : src_range) {
      CollectFragmentLayouts(range->min, T.let_var_to_expr, T.layout_map,
                             thread_extent, T.thread_bounds, result_map);
      CollectFragmentLayouts(range->extent, T.let_var_to_expr, T.layout_map,
                             thread_extent, T.thread_bounds, result_map);
    }
    for (const auto &range : dst_range) {
      CollectFragmentLayouts(range->min, T.let_var_to_expr, T.layout_map,
                             thread_extent, T.thread_bounds, result_map);
      CollectFragmentLayouts(range->extent, T.let_var_to_expr, T.layout_map,
                             thread_extent, T.thread_bounds, result_map);
    }

    // check shared layout is non-swizzle
    // skip layout inference if shared layout is already annotated
    if (level == InferLevel::kFree && !T.layout_map.count(shared_tensor)) {
      if (is_store) {
        // For BulkStore, we should perform swizzle if possible.
        // TMA Store is always 1d like, we can directly use the last two
        // dimensions to analysis swizzling.
        int dim = shared_tensor->shape.size();
        const int64_t mat_stride = *as_const_int(shared_tensor->shape[dim - 2]);
        const int64_t mat_continuous =
            *as_const_int(shared_tensor->shape[dim - 1]);
        Layout swizzle_layout = makeGemmABLayoutHopper(
            mat_stride, mat_continuous, mat_continuous,
            shared_tensor->dtype.bits(), /*k_inner=*/true);
        // If makeGemmABLayoutHopper returns a linear layout, fallback to
        // ComputeLinearLayout which handles arbitrary tensor shapes correctly.
        if (StructuralEqual()(swizzle_layout, makeLinearLayout(Array<PrimExpr>{
                                                  Integer(mat_stride),
                                                  Integer(mat_continuous)}))) {
          result_map.Set(shared_tensor, ComputeLinearLayout(shared_tensor));
        } else {
          result_map.Set(shared_tensor, swizzle_layout);
        }
      } else if (level == InferLevel::kFree) {
        // create a new layout map for tma linear layout
        Layout linear_layout = ComputeLinearLayout(shared_tensor);
        result_map.Set(shared_tensor, linear_layout);
      }
    }
    return result_map;
  }

  // Propagate non-transposed MX weight requirements through DMA staging.
  // Other copies retain their existing layout-transform lowering policy.
  //
  // Hard constraint: DRAM → ASRAM/WSRAM requires ZZ-like DRAM layout
  // (ZZ, ZZZ, or ZZN).  DRAM layouts are user-specified and immutable,
  // so an incompatible layout is a hard error.
  if (copy_inst == CopyInst::kSunmmioDMACopy) {
    // Preserve the physical carrier of whole rank-1 DRAM copies. Rebuilding
    // a layout from only logical extents would discard the DRAM padding and
    // introduce a needless layout transform at the RSRAM boundary. kCommon
    // proposals cannot override explicit/strict SRAM layout constraints.
    if (level == InferLevel::kCommon && src->dtype == dst->dtype &&
        src->shape.size() == 1 && dst->shape.size() == 1 &&
        !sunmmio::IsMXDType(src->dtype) &&
        T.analyzer->CanProve(src->shape[0] == dst->shape[0]) &&
        T.analyzer->CanProve(src_range[0]->min == 0) &&
        T.analyzer->CanProve(dst_range[0]->min == 0) &&
        T.analyzer->CanProve(src_range[0]->extent == src->shape[0]) &&
        T.analyzer->CanProve(dst_range[0]->extent == dst->shape[0])) {
      Buffer dram, sram;
      if (src.scope() == "global" && dst.scope() == kSunmmioScopeRSRAM) {
        dram = src;
        sram = dst;
      } else if (dst.scope() == "global" && src.scope() == kSunmmioScopeRSRAM) {
        dram = dst;
        sram = src;
      }
      if (dram.defined() && T.global_layout_map.count(dram)) {
        Layout layout = T.global_layout_map[dram];
        const auto *cute = layout.as<CuteLayoutNode>();
        if (cute && cute->GetModeShape().size() == 1 &&
            cute->GetDimLevels().size() == 1 &&
            cute->GetDimLevels()[0].IntValue() == 1 &&
            is_one(cute->GetModeStride()[0]) &&
            T.analyzer->CanProve(cute->GetModeShape()[0] > dram->shape[0])) {
          return {{sram, layout}};
        }
      }
    }
    // A complete [1, N] DRAM row can also feed an [N] RSRAM vector.
    // Keep the padding but drop the source's singleton dimension.
    if (level == InferLevel::kCommon && src.scope() == "global" &&
        dst.scope() == kSunmmioScopeRSRAM && src->shape.size() == 2 &&
        dst->shape.size() == 1 && src->dtype == dst->dtype &&
        !sunmmio::IsMXDType(src->dtype) && T.global_layout_map.count(src) &&
        T.analyzer->CanProveEqual(src->shape[0], 1) &&
        T.analyzer->CanProveEqual(src->shape[1], dst->shape[0]) &&
        T.analyzer->CanProveEqual(src_range[0]->min, 0) &&
        T.analyzer->CanProveEqual(src_range[0]->extent, 1) &&
        T.analyzer->CanProveEqual(src_range[1]->min, 0) &&
        T.analyzer->CanProveEqual(src_range[1]->extent, src->shape[1]) &&
        T.analyzer->CanProveEqual(dst_range[0]->min, 0) &&
        T.analyzer->CanProveEqual(dst_range[0]->extent, dst->shape[0]) &&
        IsSameLayout(T.global_layout_map[src],
                     sunmmio::MakeAlignedRowMajor(src->shape, src->dtype,
                                                  kDramRowAlignBytes),
                     T.analyzer)) {
      return {{dst, sunmmio::MakeAlignedRowMajor(dst->shape, dst->dtype,
                                                 kDramRowAlignBytes)}};
    }
    auto weight_layouts =
        InferSunmmioMXWeightTransferLayout(T, src, dst, level);
    if (weight_layouts.has_value())
      return *weight_layouts;
    if (src.scope() == "global" && (dst.scope() == kSunmmioScopeASRAM ||
                                    dst.scope() == kSunmmioScopeWSRAM)) {
      if (T.global_layout_map.count(src)) {
        auto dram_layout = T.global_layout_map[src];
        auto *cute = dram_layout.as<CuteLayoutNode>();
        // Only validate user-specified blocked layouts (ZZ, NZ, ZZZ, ZZN).
        // Row-major (default for unspecified DRAM) has no blocked dims and
        // is handled by the dma_copy / layout-transform split — skip the
        // check.
        if (cute) {
          bool has_blocked = false;
          for (auto nl : cute->GetDimLevels()) {
            if (nl.IntValue() > 1) {
              has_blocked = true;
              break;
            }
          }
          if (has_blocked) {
            ICHECK(sunmmio::IsZZLike(dram_layout))
                << "DRAM → " << dst.scope()
                << " copy requires ZZ-like DRAM layout (ZZ, ZZZ, or ZZN), "
                << "but buffer \"" << src->name << "\" has incompatible layout";
          }
        }
      }
    }
    return {};
  }

  // for LDSM/STSM, the layout was deduced from register layout
  // so we can directly apply the layout of normal copy
  // Use parallel op to infer the layout
  if (!par_op_.defined()) {
    arith::Analyzer analyzer;
    par_op_ = ParallelOp((MakeSIMTLoop(&analyzer)));
  }
  auto layout_map = par_op_->InferLayout(T, level);
  return layout_map;
}
// Checks if this copy can be lowered to a Bulk Load (TMA) instruction.
// Requires: TMA support, global->shared scope, matching dtypes.
bool CopyNode::CheckBulkLoad(Target target, arith::Analyzer *analyzer,
                             bool check_last_dim) const {
  // 1. arch must have bulk copy support
  if (!TargetHasBulkCopy(target))
    return false;
  // 2. src and dst must be global and shared
  if (src.scope() != "global" ||
      (dst.scope() != "shared.dyn" && dst.scope() != "shared"))
    return false;
  // 3. check shape.
  // last dim of src * dtype.bits() must be a multiple of 16
  // https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html#group__CUDA__TENSOR__MEMORY_1ga7c7d2aaac9e49294304e755e6f341d7
  // now we check src (gmem) as tma box dim is deduced from src
  if (check_last_dim &&
      analyzer->CanProve(
          FloorMod(src_range[src_range.size() - 1]->extent * src->dtype.bytes(),
                   16) != 0,
          arith::ProofStrength::kSymbolicBound)) {
    LOG(WARNING)
        << "src range must have last dim multiple of 16 for tma bulk load "
        << src->name << " range " << src_range[src_range.size() - 1]->extent
        << " * " << src->dtype.bytes() << " % 16 != 0";
    return false;
  }

  // 4. src and dst must have the same dtype
  if (src->dtype != dst->dtype) {
    LOG(WARNING) << "src and dst must have the same dtype for tma load "
                 << src->name << " vs. " << dst->name << " dtype " << src->dtype
                 << " vs. " << dst->dtype << " will be fallback to normal copy";
    return false;
  }
  return true;
}

bool CopyNode::CheckBulkCopy1D(const Buffer &global_tensor,
                               const Buffer &shared_tensor,
                               const Array<Range> &global_range,
                               const Array<Range> &shared_range,
                               const LayoutMap &layout_map,
                               arith::Analyzer *analyzer) const {

  // Step 1: check shared is contiguous (linear layout is also contiguous)
  bool shared_is_contiguous = true;
  if (layout_map.count(shared_tensor)) {
    // Check if the layout is linear
    Layout existing =
        layout_map.Get(shared_tensor).value().as<Layout>().value();
    Layout linear_layout = makeLinearLayout(shared_tensor->shape);
    shared_is_contiguous = StructuralEqual()(existing, linear_layout);
  }
  // Step 2: check global is contiguous
  bool global_is_contiguous = true;
  bool global_not_full_dim_encounter = false;
  for (int i = global_range.size() - 1; i >= 0; i--) {
    if (!global_not_full_dim_encounter) {
      if (!analyzer->CanProve(global_range[i]->extent ==
                                      global_tensor->shape[i] &&
                                  global_range[i]->min == 0,
                              arith::ProofStrength::kSymbolicBound)) {
        global_not_full_dim_encounter = true;
      }
    } else {
      if (!analyzer->CanProve(global_range[i]->extent == 1,
                              arith::ProofStrength::kSymbolicBound)) {
        global_is_contiguous = false;
        break;
      }
    }
  }

  // Step 3: check element match and no OOB
  PrimExpr shared_elements = 1;
  for (size_t i = 0; i < shared_range.size(); i++) {
    shared_elements *= shared_range[i]->extent;
  }
  PrimExpr global_elements = 1;
  for (size_t i = 0; i < global_range.size(); i++) {
    global_elements *= global_range[i]->extent;
  }
  bool element_match =
      analyzer->CanProveEqual(shared_elements, global_elements);

  return (shared_is_contiguous && global_is_contiguous && element_match);
}

bool CopyNode::CheckBulkLoad1D(Target target, const LayoutMap &layout_map,
                               arith::Analyzer *analyzer) const {
  if (!CheckBulkLoad(target, analyzer, false))
    return false;
  auto global_tensor = src;
  auto shared_tensor = dst;
  auto global_range = src_range;
  auto shared_range = dst_range;
  return CheckBulkCopy1D(global_tensor, shared_tensor, global_range,
                         shared_range, layout_map, analyzer);
}

bool CopyNode::CheckBulkStore1D(Target target, const LayoutMap &layout_map,
                                arith::Analyzer *analyzer) const {
  if (!CheckBulkStore(target, analyzer, false))
    return false;
  auto shared_tensor = src;
  auto global_tensor = dst;
  auto shared_range = src_range;
  auto global_range = dst_range;
  return CheckBulkCopy1D(global_tensor, shared_tensor, global_range,
                         shared_range, layout_map, analyzer);
}

// Checks if this copy can be lowered to a Bulk Store (TMA) instruction.
// Requires: TMA support, shared->global scope, matching dtypes.
bool CopyNode::CheckBulkStore(Target target, arith::Analyzer *analyzer,
                              bool check_last_dim) const {
  // 1. arch must have bulk copy support
  if (!TargetHasBulkCopy(target))
    return false;
  // 2. src and dst must be shared.dyn and local.fragment
  if ((src.scope() != "shared.dyn" && src.scope() != "shared") ||
      dst.scope() != "global")
    return false;
  // 3. check shape.
  // last dim of dst * dtype.bits() must be a multiple of 16
  // https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html#group__CUDA__TENSOR__MEMORY_1ga7c7d2aaac9e49294304e755e6f341d7
  // now we check dst (gmem) as tma box dim is deduced from dst
  if (check_last_dim &&
      analyzer->CanProve(
          FloorMod(dst_range[dst_range.size() - 1]->extent * dst->dtype.bytes(),
                   16) != 0,
          arith::ProofStrength::kSymbolicBound)) {
    LOG(WARNING)
        << "dst range must have last dim multiple of 16 for tma bulk store "
        << dst->name << " range " << dst_range[dst_range.size() - 1]->extent
        << " * " << dst->dtype.bytes() << " % 16 != 0";
    return false;
  }
  // 4. src and dst must have the same dtype
  if (src->dtype != dst->dtype) {
    LOG(WARNING) << "src and dst must have the same dtype for tma store "
                 << src->name << " vs. " << dst->name << " dtype " << src->dtype
                 << " vs. " << dst->dtype << " will be fallback to normal copy";
    return false;
  }
  return true;
}

// Checks if copy can use CUDA's Load Matrix (LDSM) instruction.
// Requires: LDMATRIX support, shared->fragment scope.
bool CopyNode::CheckLDSMCopy(Target target) const {
  return TargetHasLdmatrix(target) &&
         (src.scope() == "shared.dyn" || src.scope() == "shared") &&
         IsFragmentBuffer(dst);
}

// Checks if copy can use CUDA's Store Matrix (STSM) instruction.
// Requires: STMATRIX support, fragment->shared scope.
bool CopyNode::CheckSTSMCopy(Target target) const {
  return TargetHasStmatrix(target) && IsFragmentBuffer(src) &&
         (dst.scope() == "shared.dyn" || dst.scope() == "shared");
}

// Checks if copy can use tensor memory load (tcgen05.ld).
// Requires: tmem support, shared.tmem->fragment scope.
bool CopyNode::CheckTMemLoad(Target target) const {
  return TargetHasTmem(target) && src.scope() == "shared.tmem" &&
         IsFragmentBuffer(dst);
}

// Checks if copy can use tensor memory store (tcgen05.st).
// Requires: tmem support, fragment->shared.tmem scope.
bool CopyNode::CheckTMemStore(Target target) const {
  return TargetHasTmem(target) && IsFragmentBuffer(src) &&
         dst.scope() == "shared.tmem";
}

bool CopyNode::CheckSunmmioRsramStridedDMACopy(
    Target target, const LayoutMap &layout_map,
    arith::Analyzer *analyzer) const {
  // Restrict the initial implementation to RSRAM-to-RSRAM transfers.
  if (src.scope() != kSunmmioScopeRSRAM || dst.scope() != kSunmmioScopeRSRAM) {
    return false;
  }

  // Check the coarse target, scope, and dtype capability first.
  if (!SupportsSunmmioDirectTransfer(
          target, SunmmioTransferMechanism::kLocalDma, src.scope(), src->dtype,
          dst.scope(), dst->dtype)) {
    return false;
  }

  return TryPlanRsramDmaCopy(src, src_range, dst, dst_range, layout_map,
                             analyzer)
      .has_value();
}

bool CopyNode::CheckSunmmioDMACopy(Target target) const {
  return SupportsSunmmioDirectTransfer(
      target, SunmmioTransferMechanism::kLocalDma, src.scope(), src->dtype,
      dst.scope(), dst->dtype);
}

bool CopyNode::CheckSunmmioTileCopy(Target target) const {
  auto have_same_region_shape = [&](const Array<Range> &lhs,
                                    const Array<Range> &rhs) {
    if (lhs.size() != rhs.size()) {
      return false;
    }

    arith::Analyzer analyzer;
    for (size_t i = 0; i < lhs.size(); ++i) {
      if (!analyzer.CanProveEqual(lhs[i]->extent, rhs[i]->extent)) {
        return false;
      }
    }
    return true;
  };

  // shared.rsram -> shared.rsram is lowered via tile loops instead of DMA, so
  // dtype mismatch is allowed and handled by an inserted Cast during lowering.
  // Region views are legal as long as src/dst describe the same logical copy
  // shape. Lowering will materialize a tile.domain scope over that region so
  // LegalizeTilesLoop/TilesLoop can preserve the offsets.
  if (!SupportsSunmmioDirectTransfer(target, SunmmioTransferMechanism::kTile,
                                     src.scope(), src->dtype, dst.scope(),
                                     dst->dtype)) {
    return false;
  }
  if (!have_same_region_shape(src_range, dst_range)) {
    return false;
  }
  return true;
}

// Selects the most specific copy instruction for the given target and buffers.
CopyInst CopyNode::GetCopyInst(Target target, bool disable_tma_lower,
                               const LayoutMap &layout_map,
                               arith::Analyzer *analyzer,
                               bool buffer_oob = false) const {
  ICHECK(!annotations.count("sunmmio_singleton_copy") ||
         TargetIsSunmmio(target))
      << "Whole-buffer singleton DMA copy requires a Sunmmio target.";
  // disable_tma_lower is from pass_configs
  // when tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER is True,
  // we will not use tma for bulk load/store

  // Check tensor memory operations first (highest priority for SM100/Blackwell)
  // 1d tma access can not support out of bound access
  if (!disable_tma_lower && !buffer_oob &&
      CheckBulkLoad1D(target, layout_map, analyzer)) {
    return CopyInst::kBulkLoad1D;
  } else if (!disable_tma_lower && !buffer_oob &&
             CheckBulkStore1D(target, layout_map, analyzer)) {
    return CopyInst::kBulkStore1D;
  } else if (!disable_tma_lower && CheckBulkLoad(target, analyzer)) {
    return CopyInst::kBulkLoad;
  } else if (!disable_tma_lower && CheckBulkStore(target, analyzer)) {
    return CopyInst::kBulkStore;
  } else if (CheckLDSMCopy(target)) {
    return CopyInst::kLDSM;
  } else if (CheckSTSMCopy(target)) {
    return CopyInst::kSTSM;
  } else if (CheckTMemLoad(target)) {
    return CopyInst::kTMemLoad;
  } else if (CheckTMemStore(target)) {
    return CopyInst::kTMemStore;
  } else if (TargetIsSunmmio(target)) {
    // Prefer ODMA for the explicitly planned singleton-axis-remap pattern.
    // Keep ordinary RSRAM-to-RSRAM copies on tile loops so existing cast and
    // region-view behavior remains unchanged.
    bool rsram_to_rsram =
        src.scope() == kSunmmioScopeRSRAM && dst.scope() == kSunmmioScopeRSRAM;

    if (rsram_to_rsram) {
      if (sunmmio::IsMXDType(src->dtype) && CheckSunmmioDMACopy(target))
        return CopyInst::kSunmmioDMACopy;
      if (CheckSunmmioRsramStridedDMACopy(target, layout_map, analyzer)) {
        return CopyInst::kSunmmioDMACopy;
      }
      if (CheckSunmmioTileCopy(target)) {
        return CopyInst::kSunmmioTileCopy;
      }

      LOG(FATAL) << "Unsupported RSRAM-to-RSRAM copy from " << src->name
                 << " to " << dst->name;
    }

    if (CheckSunmmioDMACopy(target)) {
      return CopyInst::kSunmmioDMACopy;
    }

    LOG(FATAL) << "Unsupported copy from " << src.scope() << " to "
               << dst.scope() << " of Sunmmio target.";
  } else {
    return CopyInst::kNormal;
  }
}

// Lowers the copy operation by dispatching to specialized lowering functions.
Stmt CopyNode::Lower(const LowerArgs &T, arith::Analyzer *analyzer) const {
  Target target = T.target;

  using namespace tvm::transform;
  PassContext pass_ctx = PassContext::Current();
  bool disable_tma_lower =
      pass_ctx->GetConfig<Bool>(kDisableTMALower, Bool(false)).value();
  auto copy_inst = GetCopyInst(target, disable_tma_lower || GetDisableTMA(),
                               T.layout_map, analyzer);
  if (copy_inst == CopyInst::kTMemLoad || copy_inst == CopyInst::kTMemStore) {
    auto tmem_copy = LowerTmemCopy(T, analyzer);
    ICHECK(tmem_copy.defined()) << "Failed to lower tensor memory copy";
    return tmem_copy;
  } else if (copy_inst == CopyInst::kBulkLoad1D ||
             copy_inst == CopyInst::kBulkStore1D) {
    auto bulk_copy = LowerBulkCopy1D(T, analyzer, copy_inst);
    ICHECK(bulk_copy.defined()) << "Failed to lower bulk load 1d";
    return bulk_copy;
  } else if (copy_inst == CopyInst::kBulkLoad ||
             copy_inst == CopyInst::kBulkStore) {
    auto bulk_copy = LowerBulkCopy(T, analyzer, copy_inst);
    ICHECK(bulk_copy.defined()) << "Failed to lower bulk load/store";
    return bulk_copy;
  } else if (copy_inst == CopyInst::kLDSM || copy_inst == CopyInst::kSTSM) {
    auto ldsm_copy = LowerLDSMCopy(T, analyzer, copy_inst);
    ICHECK(ldsm_copy.defined()) << "Failed to lower ptx matrix copy";
    return ldsm_copy;
  } else if (copy_inst == CopyInst::kNormal) {
    return LowerNormalCopy(T, analyzer);
  } else if (copy_inst == CopyInst::kSunmmioDMACopy) {
    auto dma_copy = LowerSunmmioDmaCopy(T, analyzer);
    ICHECK(dma_copy.defined()) << "Failed to lower sunmmio dma copy";
    return dma_copy;
  } else if (copy_inst == CopyInst::kSunmmioTileCopy) {
    auto tile_copy = LowerSunmmioTileCopy(T, analyzer);
    ICHECK(tile_copy.defined()) << "Failed to lower sunmmio tile copy";
    return tile_copy;
  } else {
    LOG(FATAL) << "Unsupported copy inst " << static_cast<int>(copy_inst);
  }
}

Stmt CopyNode::LowerSunmmioDmaCopy(const LowerArgs &T,
                                   arith::Analyzer *analyzer) const {
  // A slot axis is fixed, not reshaped into a matrix dimension. Match the
  // effective regions, retaining their original buffer indices for codegen.
  auto effective_shape = [&](const Array<Range> &ranges) {
    Array<PrimExpr> shape;
    for (const Range &range : ranges) {
      if (!analyzer->CanProveEqual(range->extent, 1))
        shape.push_back(range->extent);
    }
    return shape;
  };
  auto src_shape = effective_shape(src_range);
  auto dst_shape = effective_shape(dst_range);
  ICHECK_EQ(src_shape.size(), dst_shape.size())
      << "Sunmmio DMA copy requires matching effective region shapes: "
      << src->name << " " << src_shape << " -> " << dst->name << " "
      << dst_shape;
  for (size_t i = 0; i < src_shape.size(); ++i) {
    ICHECK(analyzer->CanProveEqual(src_shape[i], dst_shape[i]))
        << "Sunmmio DMA copy requires matching effective region shapes: "
        << src->name << " " << src_shape << " -> " << dst->name << " "
        << dst_shape;
  }

  auto validate_mx = [&](const Buffer &buffer, const Array<Range> &ranges) {
    if (!sunmmio::IsMXDType(buffer->dtype))
      return;
    const LayoutMap &map =
        buffer.scope() == "global" ? T.global_layout_map : T.layout_map;
    ICHECK(map.count(buffer))
        << "Sunmmio MX copy requires a layout for buffer " << buffer->name;
    Layout layout = map[buffer];
    const auto *cute = layout.as<CuteLayoutNode>();
    ICHECK(cute && ranges.size() >= 2)
        << "Sunmmio MX copy requires a canonical matrix layout for buffer "
        << buffer->name;
    auto shape = cute->GetLogicalShape();
    if (IsSameLayout(layout, sunmmio::MakeMXRowMajor(shape, buffer->dtype),
                     analyzer)) {
      ICHECK(analyzer->CanProveEqual(ranges.back()->extent, shape.back()))
          << "Sunmmio MX row-major copy must cover the full row of buffer "
          << buffer->name;
      return;
    }
    auto levels = cute->GetDimLevels();
    const size_t rank = ranges.size();
    ICHECK(sunmmio::DeriveMXLayoutLike(layout, shape, buffer->dtype, analyzer)
               .defined() &&
           levels[rank - 2].IntValue() > 1 && levels[rank - 1].IntValue() > 1)
        << "Sunmmio MX blockwise copy requires trailing matrix axes for buffer "
        << buffer->name;
    bool paired_rank3 = src_range.size() == 3 && dst_range.size() == 3;
    for (size_t i = 0; i + 2 < rank; ++i) {
      ICHECK(paired_rank3 || analyzer->CanProveEqual(ranges[i]->extent, 1))
          << "Sunmmio MX copy requires a single matrix slot in buffer "
          << buffer->name << " at batch dimension " << i;
    }
    const auto config = GetSunmmioTileProcessorConfig(T.target);
    for (size_t i = rank - 2; i < rank; ++i) {
      int block = i == rank - 2 ? config.block_height : config.block_width;
      ICHECK(analyzer->CanProveEqual(floormod(ranges[i]->extent, block), 0))
          << "Sunmmio MX blockwise copy requires whole blocks: buffer "
          << buffer->name << ", dimension " << i << ", extent "
          << ranges[i]->extent << " must be a multiple of " << block;
    }
  };
  validate_mx(src, src_range);
  validate_mx(dst, dst_range);

  if (src.scope() == kSunmmioScopeRSRAM && dst.scope() == kSunmmioScopeRSRAM &&
      !sunmmio::IsMXDType(src->dtype)) {
    auto plan = TryPlanRsramDmaCopy(src, src_range, dst, dst_range,
                                    T.layout_map, analyzer);

    ICHECK(plan.has_value())
        << "RSRAM-to-RSRAM copy was selected for DMA but no legal "
           "tile-view plan could be constructed";

    PrimExpr src_region = MakeRegionExpr(
        src, src_range, /*access_mask=*/1,
        MakeRegionPlanAnnotations(plan->src_tiled_dims, plan->view_shape));

    PrimExpr dst_region = MakeRegionExpr(
        dst, dst_range, /*access_mask=*/2,
        MakeRegionPlanAnnotations(plan->dst_tiled_dims, plan->view_shape));

    return Evaluate(Call(DataType::Handle(), dma_copy(),
                         {
                             src_region,
                             dst_region,
                             IntImm(DataType::Int(32), GetSrcOffsetByte()),
                         }));
  }

  if (dst.scope() == kSunmmioScopeWSRAM || dst.scope() == kSunmmioScopeASRAM) {
    auto emit_dma = [&](const Array<Range> &src_view,
                        const Array<Range> &dst_view) {
      return Evaluate(Call(DataType::Handle(), dma_copy(),
                           {MakeRegionExpr(src, src_view, /*access_mask=*/1),
                            MakeRegionExpr(dst, dst_view, /*access_mask=*/2),
                            IntImm(DataType::Int(32), GetSrcOffsetByte())}));
    };

    // Preserve NPU-IR's native rank-3 DMA when both layouts have the same
    // physical mapping. If the bank layout changes the matrix mapping, issue
    // one rank-2 DMA per static batch because that transform cannot be encoded
    // together with a batch stride.
    if (src_range.size() == 3 && dst_range.size() == 3 &&
        !analyzer->CanProveEqual(src_range[0]->extent, 1)) {
      auto layout_of = [&](const Buffer &buffer) {
        const LayoutMap &layouts =
            buffer.scope() == "global" ? T.global_layout_map : T.layout_map;
        return layouts.count(buffer) ? layouts[buffer] : Layout();
      };
      Layout src_layout = layout_of(src);
      Layout dst_layout = layout_of(dst);
      bool leading_indices_are_tile_aligned =
          analyzer->CanProve(
              FloorMod(src_range[0]->min, src_range[0]->extent) == 0) &&
          analyzer->CanProve(
              FloorMod(dst_range[0]->min, dst_range[0]->extent) == 0);
      if (leading_indices_are_tile_aligned && src_layout.defined() &&
          dst_layout.defined() &&
          (IsLayoutMatch(src_layout, dst_layout, analyzer) ||
           SameLayoutIgnoringSingletonModes(src_layout, dst_layout,
                                            analyzer))) {
        return emit_dma(src_range, dst_range);
      }

      const auto *src_batch = src_range[0]->extent.as<IntImmNode>();
      const auto *dst_batch = dst_range[0]->extent.as<IntImmNode>();
      ICHECK(src_batch && dst_batch)
          << "Sunmmio bank copy requires a static batch extent";
      ICHECK_EQ(src_batch->value, dst_batch->value)
          << "Sunmmio bank copy source and destination batch extents must "
             "match";

      Array<Stmt> slices;
      slices.reserve(src_batch->value);
      for (int64_t batch = 0; batch < src_batch->value; ++batch) {
        Array<Range> src_slice = src_range;
        Array<Range> dst_slice = dst_range;
        PrimExpr src_offset = make_const(src_slice[0]->min.dtype(), batch);
        PrimExpr dst_offset = make_const(dst_slice[0]->min.dtype(), batch);
        src_slice.Set(0, Range::FromMinExtent(src_slice[0]->min + src_offset,
                                              Integer(1)));
        dst_slice.Set(0, Range::FromMinExtent(dst_slice[0]->min + dst_offset,
                                              Integer(1)));
        slices.push_back(emit_dma(src_slice, dst_slice));
      }
      return SeqStmt::Flatten(slices);
    }
    return emit_dma(src_range, dst_range);
  }
  return LowerSunmmioDramRsramCopy(T, analyzer);
}

bool CopyNode::CanUseCompactSunmmioDma(const Layout &src_layout,
                                       const Layout &dst_layout, Target target,
                                       arith::Analyzer *analyzer) const {
  if (!IsDramRsramPair(src, dst) || src->dtype != dst->dtype ||
      sunmmio::IsMXDType(src->dtype) || GetSrcOffsetByte() != 0 ||
      !CheckSunmmioDMACopy(target) || src->buffer_type != kDefault ||
      dst->buffer_type != kDefault || !src->axis_separators.empty() ||
      !dst->axis_separators.empty() ||
      !CoversWholeBuffer(src, src_range, analyzer) ||
      !CoversWholeBuffer(dst, dst_range, analyzer) ||
      !analyzer->CanProveEqual(src->elem_offset, 0) ||
      !analyzer->CanProveEqual(dst->elem_offset, 0)) {
    return false;
  }
  auto src_dims = CollectStaticNonUnitDims(src_range, analyzer);
  auto dst_dims = CollectStaticNonUnitDims(dst_range, analyzer);
  return src_dims && dst_dims && !src_dims->empty() && src_dims->size() <= 3 &&
         MatchEffectiveDims(*src_dims, *dst_dims) &&
         (src_range.size() != dst_range.size() || *src_dims == *dst_dims) &&
         !FindNonCompactStride(src, *src_dims, analyzer) &&
         !FindNonCompactStride(dst, *dst_dims, analyzer) &&
         IsCompactCopyLayout(src, src_layout, analyzer) &&
         IsCompactCopyLayout(dst, dst_layout, analyzer);
}

CopyNode::SunmmioSingletonCopyPlan
CopyNode::PlanSunmmioSingletonCopy(const Layout &src_layout,
                                   const Layout &dst_layout, Target target,
                                   arith::Analyzer *analyzer) const {
  using Plan = SunmmioSingletonCopyPlan;
  const bool src_is_dram = src.scope() == "global";
  if (!IsDramRsramPair(src, dst) || src_range.size() == dst_range.size() ||
      src->dtype != dst->dtype || sunmmio::IsMXDType(src->dtype) ||
      !CheckSunmmioDMACopy(target)) {
    return Plan::kNone;
  }
  if (!CoversWholeBuffer(src, src_range, analyzer) ||
      !CoversWholeBuffer(dst, dst_range, analyzer)) {
    return Plan::kNone;
  }

  auto buffer_name = [](const Buffer &buffer) {
    return buffer->name.empty() ? buffer->data->name_hint : buffer->name;
  };
  for (const Buffer &buffer : {src, dst}) {
    ICHECK(analyzer->CanProveEqual(buffer->elem_offset, 0))
        << "Sunmmio whole-buffer singleton DMA copy requires zero elem_offset "
           "for buffer "
        << buffer_name(buffer) << ", got " << buffer->elem_offset;
  }
  auto src_dims = CollectStaticNonUnitDims(src_range, analyzer);
  auto dst_dims = CollectStaticNonUnitDims(dst_range, analyzer);
  ICHECK(src_dims && dst_dims)
      << "Sunmmio singleton DMA copy requires positive static extents: "
      << src->name << " -> " << dst->name;
  ICHECK(MatchEffectiveDims(*src_dims, *dst_dims))
      << "Sunmmio DMA copy requires matching effective region shapes: "
      << src->name << " " << src->shape << " -> " << dst->name << " "
      << dst->shape;
  // The existing DMA path can form a single-element view for all-unit copies.
  if (src_dims->empty() || src_dims->size() > 3) {
    return Plan::kNone;
  }
  auto check_compact_index_strides = [&](const Buffer &buffer,
                                         const std::vector<StaticDim> &dims) {
    if (auto mismatch = FindNonCompactStride(buffer, dims, analyzer)) {
      const auto &[axis, expected] = *mismatch;
      LOG(FATAL)
          << "Sunmmio whole-buffer singleton DMA copy requires compact strides "
             "for buffer "
          << buffer_name(buffer) << " at axis " << axis << ", got "
          << buffer->strides[axis] << ", expected " << expected;
    }
  };
  check_compact_index_strides(src, *src_dims);
  check_compact_index_strides(dst, *dst_dims);
  // The existing DMA emitter applies explicit byte-offset annotations.
  if (GetSrcOffsetByte() != 0 || !src_layout.defined() ||
      !dst_layout.defined()) {
    return Plan::kNone;
  }

  const Buffer &dram = src_is_dram ? src : dst;
  const Buffer &rsram = src_is_dram ? dst : src;
  const Layout &dram_layout = src_is_dram ? src_layout : dst_layout;
  const Layout &rsram_layout = src_is_dram ? dst_layout : src_layout;
  // A full vector and its single-column view have the same live byte
  // sequence even when one allocation has extra trailing coverage. Preserve
  // the declared tile extent. The DMA legalizer owns any aligned widening.
  auto contiguous_vector = [](const Buffer &buffer, const Layout &layout) {
    const auto *cute = layout.as<CuteLayoutNode>();
    const size_t rank = buffer->shape.size();
    if (!cute || (rank != 1 && rank != 2) ||
        cute->GetDimLevels().size() != rank ||
        cute->GetModeShape().size() != rank ||
        !is_one(cute->GetModeStride()[0]))
      return false;
    return rank == 1 ||
           (is_one(buffer->shape[1]) && is_one(cute->GetModeShape()[1]));
  };
  if (src_dims->size() == 1 && contiguous_vector(dram, dram_layout) &&
      contiguous_vector(rsram, rsram_layout))
    return Plan::kDirect;

  if (!IsCompactCopyLayout(dram, dram_layout, analyzer)) {
    return Plan::kNone;
  }
  if (IsCompactCopyLayout(rsram, rsram_layout, analyzer)) {
    return Plan::kDirect;
  }

  // The ODMA layout transform operates on full physical ZZ views. A compact
  // stage for a partial block has no padded elements to transfer.
  size_t rank = rsram->shape.size();
  if ((rank != 2 && rank != 3) || rank != src_dims->size()) {
    return Plan::kNone;
  }
  Layout canonical_zz =
      sunmmio::MakeZZ(rsram->shape, {Integer(rank - 2), Integer(rank - 1)},
                      GetSunmmioLayoutBlockShape(target, rsram->dtype));
  if (!SameLayoutIgnoringSingletonModes(rsram_layout, canonical_zz, analyzer)) {
    return Plan::kNone;
  }
  auto physical_shape = rsram_layout.as<CuteLayoutNode>()->GetCoveredShape();
  for (size_t i = rank - 2; i < rank; ++i) {
    if (!analyzer->CanProveEqual(physical_shape[i], rsram->shape[i])) {
      ICHECK(rsram->dtype.is_bfloat16())
          << "Sunmmio singleton DMA copy with a partial ZZ block requires "
             "BF16 for elementwise conversion: "
          << rsram->name;
      // A scalar tile access to a compact stage must fit within a matrix
      // plane. A plane with too few elements cannot be read or written as a
      // legal vector tile, even if the full batched DMA fits.
      const auto config = GetSunmmioTileProcessorConfig(target);
      int64_t alignment =
          GetSunmmioRsramAlignmentElems(config.rsram_align_bytes, rsram->dtype);
      int64_t rows = (*src_dims)[rank - 2].second;
      int64_t cols = (*src_dims)[rank - 1].second;
      ICHECK_EQ((rows % alignment) * (cols % alignment) % alignment, 0)
          << "Sunmmio singleton DMA copy cannot convert a partial ZZ block "
             "because a compact staging plane does not meet RSRAM vector "
             "alignment: "
          << rsram->name << " has shape " << rsram->shape;
      return Plan::kElementwise;
    }
  }
  return Plan::kStaged;
}

Stmt CopyNode::LowerSunmmioDramRsramCopy(const LowerArgs &T,
                                         arith::Analyzer *analyzer) const {
  PrimExpr src_region = MakeRegionExpr(src, src_range, /*access_mask=*/1);
  PrimExpr dst_region = MakeRegionExpr(dst, dst_range, /*access_mask=*/2);
  PrimExpr src_offset = IntImm(DataType::Int(32), GetSrcOffsetByte());
  auto emit_dma = [&](PrimExpr a, PrimExpr b) {
    return Evaluate(Call(DataType::Handle(), dma_copy(), {a, b, src_offset}));
  };
  auto dma = [&](PrimExpr a, PrimExpr b) -> Stmt {
    BufferRegion src_view = NormalizeToBufferRegion(a);
    BufferRegion dst_view = NormalizeToBufferRegion(b);

    // A rank-3 tile-view index is measured in units of that view's extent. A
    // sub-batch [1:3] therefore cannot be represented as index=1, extent=2
    // (that would address [2:4]). Split unaligned leading views into fixed
    // matrix planes, for which extent=1 preserves the exact batch index.
    if (src_view->region.size() == 3 && dst_view->region.size() == 3 &&
        !analyzer->CanProveEqual(src_view->region[0]->extent, 1) &&
        (!analyzer->CanProve(FloorMod(src_view->region[0]->min,
                                      src_view->region[0]->extent) == 0) ||
         !analyzer->CanProve(FloorMod(dst_view->region[0]->min,
                                      dst_view->region[0]->extent) == 0))) {
      const auto *src_batch = src_view->region[0]->extent.as<IntImmNode>();
      const auto *dst_batch = dst_view->region[0]->extent.as<IntImmNode>();
      ICHECK(src_batch && dst_batch && src_batch->value == dst_batch->value)
          << "Sunmmio sub-batch copy requires equal static batch extents";
      Array<Stmt> slices;
      slices.reserve(src_batch->value);
      for (int64_t batch = 0; batch < src_batch->value; ++batch) {
        Array<Range> src_slice = src_view->region;
        Array<Range> dst_slice = dst_view->region;
        src_slice.Set(
            0, Range::FromMinExtent(src_slice[0]->min + Integer(batch), 1));
        dst_slice.Set(
            0, Range::FromMinExtent(dst_slice[0]->min + Integer(batch), 1));
        slices.push_back(
            emit_dma(MakeRegionExpr(src_view->buffer, src_slice, /*read=*/1),
                     MakeRegionExpr(dst_view->buffer, dst_slice, /*write=*/2)));
      }
      return SeqStmt::Flatten(slices);
    }
    return emit_dma(a, b);
  };
  auto layout_of = [&](const Buffer &b) {
    const LayoutMap &m =
        b.scope() == "global" ? T.global_layout_map : T.layout_map;
    return m.count(b) ? m[b] : Layout();
  };
  Layout src_layout = layout_of(src), dst_layout = layout_of(dst);
  auto singleton_plan =
      PlanSunmmioSingletonCopy(src_layout, dst_layout, T.target, analyzer);
  // FIXME: a DRAM<->RSRAM copy should always have both layouts assigned
  if (!src_layout.defined() || !dst_layout.defined())
    return dma(src_region, dst_region);

  if (singleton_plan == SunmmioSingletonCopyPlan::kDirect) {
    return dma(src_region, dst_region);
  }

  const auto &config = GetSunmmioTileProcessorConfig(T.target);

  struct AlignedRowDmaCarrier {
    bool aligned_1024{false};
    bool valid{false};
    Array<Range> physical_ranges;
    Array<PrimExpr> covered_shape;
    Array<PrimExpr> canonical_logical_shape;
    Array<PrimExpr> canonical_carrier_shape;
    std::string reason;
  };

  auto shape_of_ranges = [](const Array<Range> &ranges) {
    Array<PrimExpr> shape;
    for (const Range &range : ranges)
      shape.push_back(range->extent);
    return shape;
  };
  auto format_shape = [](const Array<PrimExpr> &shape) {
    std::ostringstream os;
    os << "(";
    for (size_t i = 0; i < shape.size(); ++i) {
      if (i)
        os << ", ";
      os << shape[i];
    }
    os << ")";
    return os.str();
  };
  auto remove_leading_singletons = [&](const Array<PrimExpr> &shape) {
    Array<PrimExpr> canonical;
    bool found_non_singleton = false;
    for (const PrimExpr &extent : shape) {
      if (!found_non_singleton && analyzer->CanProveEqual(extent, 1))
        continue;
      found_non_singleton = true;
      canonical.push_back(extent);
    }
    // A one-element row still has a physical padded carrier. Do not turn
    // its logical shape into rank zero while the carrier remains rank one.
    if (canonical.empty() && !shape.empty())
      canonical.push_back(shape.back());
    return canonical;
  };
  auto shape_matches = [&](const Array<PrimExpr> &lhs,
                           const Array<PrimExpr> &rhs) {
    if (lhs.size() != rhs.size())
      return false;
    for (size_t i = 0; i < lhs.size(); ++i) {
      if (!analyzer->CanProveEqual(lhs[i], rhs[i]))
        return false;
    }
    return true;
  };
  auto bit_count_is_aligned = [&](PrimExpr element_count, DataType dtype,
                                  int align_bytes) {
    PrimExpr bit_count =
        element_count *
        make_const(element_count.dtype(), dtype.bits() * dtype.lanes());
    PrimExpr align_bits =
        make_const(bit_count.dtype(), static_cast<int64_t>(align_bytes) * 8);
    return analyzer->CanProveEqual(indexmod(bit_count, align_bits),
                                   make_zero(bit_count.dtype()));
  };
  auto is_aligned_row_major = [&](const Buffer &buffer, const Layout &layout,
                                  int align_bytes) {
    if (!layout.defined() || layout->InputDim() == 0 ||
        sunmmio::IsMXDType(buffer->dtype)) {
      return false;
    }
    Layout expected = sunmmio::MakeAlignedRowMajor(layout->InputShape(),
                                                   buffer->dtype, align_bytes);
    if (IsSameLayout(layout, expected, analyzer))
      return true;

    const auto *actual_cute = layout.as<CuteLayoutNode>();
    const auto *expected_cute = expected.as<CuteLayoutNode>();
    if (!actual_cute || !expected_cute ||
        actual_cute->GetDimLevels().size() !=
            expected_cute->GetDimLevels().size()) {
      return false;
    }
    for (size_t i = 0; i < actual_cute->GetDimLevels().size(); ++i) {
      if (actual_cute->GetDimLevels()[i].IntValue() !=
          expected_cute->GetDimLevels()[i].IntValue()) {
        return false;
      }
    }

    Array<PrimExpr> actual_modes = actual_cute->GetModeShape();
    Array<PrimExpr> expected_modes = expected_cute->GetModeShape();
    Array<PrimExpr> actual_strides = actual_cute->GetModeStride();
    Array<PrimExpr> expected_strides = expected_cute->GetModeStride();
    if (actual_modes.size() != expected_modes.size() ||
        actual_strides.size() != expected_strides.size()) {
      return false;
    }
    for (size_t i = 0; i < actual_modes.size(); ++i) {
      if (!analyzer->CanProveEqual(actual_modes[i], expected_modes[i]))
        return false;
      // Layout inference may choose any stride for a singleton mode; its index
      // is always zero, so that stride has no effect on physical addressing.
      if (!analyzer->CanProveEqual(actual_modes[i], 1) &&
          !analyzer->CanProveEqual(actual_strides[i], expected_strides[i])) {
        return false;
      }
    }
    return true;
  };
  auto analyze_carrier = [&](const Buffer &buffer, const Layout &layout,
                             const Array<Range> &ranges) {
    AlignedRowDmaCarrier carrier;
    carrier.aligned_1024 =
        is_aligned_row_major(buffer, layout, kDramRowAlignBytes);
    if (!carrier.aligned_1024)
      return carrier;
    if (buffer->shape.empty() || ranges.size() != buffer->shape.size() ||
        layout->InputShape().size() != buffer->shape.size()) {
      carrier.reason = "buffer, region, and layout ranks must match";
      return carrier;
    }
    for (size_t i = 0; i < buffer->shape.size(); ++i) {
      if (!analyzer->CanProveEqual(layout->InputShape()[i], buffer->shape[i])) {
        carrier.reason = "layout input shape does not match the buffer shape";
        return carrier;
      }
    }
    const auto *cute = layout.as<CuteLayoutNode>();
    if (!cute) {
      carrier.reason = "layout is not a CuteLayout";
      return carrier;
    }
    carrier.covered_shape = cute->GetCoveredShape();
    if (carrier.covered_shape.size() != buffer->shape.size()) {
      carrier.reason = "covered shape rank does not match the buffer rank";
      return carrier;
    }

    const int innermost = static_cast<int>(ranges.size()) - 1;
    const Range &row = ranges[innermost];
    const PrimExpr zero = make_zero(row->min.dtype());
    const bool is_full_logical_row =
        analyzer->CanProveEqual(row->min, zero) &&
        analyzer->CanProveEqual(row->extent, buffer->shape[innermost]);
    PrimExpr physical_row_extent;
    if (is_full_logical_row) {
      if (analyzer->CanProve(carrier.covered_shape[innermost] <
                             buffer->shape[innermost])) {
        carrier.reason = "covered row is smaller than the logical row";
        return carrier;
      }
      if (!analyzer->CanProve(carrier.covered_shape[innermost] >=
                              buffer->shape[innermost])) {
        carrier.reason =
            "required equality could not be proven for symbolic extents";
        return carrier;
      }
      if (!bit_count_is_aligned(carrier.covered_shape[innermost], buffer->dtype,
                                kDramRowAlignBytes)) {
        carrier.reason = "covered row byte size is not a multiple of 1024";
        return carrier;
      }
      physical_row_extent = carrier.covered_shape[innermost];
    } else {
      for (int i = 0; i < innermost; ++i) {
        if (!analyzer->CanProveEqual(ranges[i]->extent, 1)) {
          carrier.reason =
              "partial-row DMA must select exactly one logical row";
          return carrier;
        }
      }
      if (!analyzer->CanProve(row->min >= zero) ||
          !analyzer->CanProve(row->min + row->extent <=
                              buffer->shape[innermost])) {
        carrier.reason = "partial-row range must be within the logical row";
        return carrier;
      }
      if (!bit_count_is_aligned(row->min, buffer->dtype, kDramRowAlignBytes)) {
        carrier.reason =
            "partial-row start byte offset is not a multiple of 1024";
        return carrier;
      }
      if (!bit_count_is_aligned(row->extent, buffer->dtype,
                                kDramRowAlignBytes)) {
        carrier.reason = "partial-row byte size is not a multiple of 1024";
        return carrier;
      }
      physical_row_extent = row->extent;
    }

    Array<PrimExpr> logical_shape = shape_of_ranges(ranges);
    Array<PrimExpr> physical_shape;
    for (int i = 0; i < innermost; ++i) {
      carrier.physical_ranges.push_back(ranges[i]);
      physical_shape.push_back(ranges[i]->extent);
    }
    carrier.physical_ranges.push_back(
        Range::FromMinExtent(row->min, physical_row_extent));
    physical_shape.push_back(physical_row_extent);
    carrier.canonical_logical_shape = remove_leading_singletons(logical_shape);
    carrier.canonical_carrier_shape = remove_leading_singletons(physical_shape);
    if (carrier.canonical_logical_shape.empty() ||
        carrier.canonical_carrier_shape.empty()) {
      carrier.reason = "effective rank must be between one and three";
      return carrier;
    }
    if (carrier.canonical_logical_shape.size() > 3 ||
        carrier.canonical_carrier_shape.size() > 3) {
      carrier.reason = "effective rank exceeds three";
      return carrier;
    }
    carrier.valid = true;
    return carrier;
  };
  AlignedRowDmaCarrier src_carrier =
      analyze_carrier(src, src_layout, src_range);
  AlignedRowDmaCarrier dst_carrier =
      analyze_carrier(dst, dst_layout, dst_range);
  auto reject_carrier = [&](const std::string &reason) -> Stmt {
    LOG(FATAL) << "Sunmmio aligned-row DMA carrier rejected for "
               << (src.scope() == "global" ? "DRAM->RSRAM" : "RSRAM->DRAM")
               << " copy " << src->name << " -> " << dst->name << ":\n"
               << "  source logical region: "
               << format_shape(shape_of_ranges(src_range)) << "\n"
               << "  destination logical region: "
               << format_shape(shape_of_ranges(dst_range)) << "\n"
               << "  source canonical logical shape: "
               << format_shape(src_carrier.canonical_logical_shape) << "\n"
               << "  destination canonical logical shape: "
               << format_shape(dst_carrier.canonical_logical_shape) << "\n"
               << "  source carrier: "
               << format_shape(src_carrier.canonical_carrier_shape) << "\n"
               << "  destination carrier: "
               << format_shape(dst_carrier.canonical_carrier_shape) << "\n"
               << "  source aligned-row-major(1024): "
               << src_carrier.aligned_1024 << "\n"
               << "  destination aligned-row-major(1024): "
               << dst_carrier.aligned_1024 << "\n"
               << "  reason: " << reason << "\n"
               << "  required: matching 1024-byte aligned row-major full-row "
                  "regions with one to three effective dimensions, or exact "
                  "single-row segments whose byte offset and size are "
                  "multiples of 1024";
    return Stmt();
  };

  if (src_carrier.aligned_1024 && dst_carrier.aligned_1024) {
    if (!src_carrier.valid)
      return reject_carrier("source " + src_carrier.reason);
    if (!dst_carrier.valid)
      return reject_carrier("destination " + dst_carrier.reason);
    if (src->dtype != dst->dtype)
      return reject_carrier("source and destination element dtypes must match");
    if (!shape_matches(src_carrier.canonical_logical_shape,
                       dst_carrier.canonical_logical_shape)) {
      return reject_carrier("canonical logical shapes do not match");
    }
    if (!shape_matches(src_carrier.canonical_carrier_shape,
                       dst_carrier.canonical_carrier_shape)) {
      return reject_carrier("canonical carrier shapes do not match");
    }
    // Region codegen divides each minimum by its tile extent.  Use a
    // common smaller partition when the requested start is not divisible by
    // that extent, or when it does not partition the parent covered shape.
    // Outer axes can be traversed row by row; the innermost DMA block must
    // retain the 1024-byte alignment checked above.
    Array<Range> src_ranges = src_carrier.physical_ranges;
    Array<Range> dst_ranges = dst_carrier.physical_ranges;
    Array<Var> chunk_vars;
    Array<PrimExpr> chunk_counts;
    int rank = src_carrier.canonical_carrier_shape.size();
    int src_leading = src_ranges.size() - rank;
    int dst_leading = dst_ranges.size() - rank;
    for (int axis = 0; axis < rank; ++axis) {
      int src_dim = src_leading + axis;
      int dst_dim = dst_leading + axis;
      PrimExpr extent = src_ranges[src_dim]->extent;
      auto divisible = [&](PrimExpr value) {
        return analyzer->CanProveEqual(indexmod(value, extent), 0);
      };
      if (divisible(src_ranges[src_dim]->min) &&
          divisible(dst_ranges[dst_dim]->min) &&
          divisible(src_carrier.covered_shape[src_dim]) &&
          divisible(dst_carrier.covered_shape[dst_dim])) {
        continue;
      }
      PrimExpr chunk = make_const(
          extent.dtype(), axis == rank - 1
                              ? kDramRowAlignBytes * 8 /
                                    (src->dtype.bits() * src->dtype.lanes())
                              : 1);
      Var index("dma_chunk_" + std::to_string(axis), extent.dtype());
      chunk_vars.push_back(index);
      chunk_counts.push_back(analyzer->Simplify(indexdiv(extent, chunk)));
      src_ranges.Set(src_dim,
                     Range::FromMinExtent(
                         src_ranges[src_dim]->min + index * chunk, chunk));
      dst_ranges.Set(dst_dim,
                     Range::FromMinExtent(
                         dst_ranges[dst_dim]->min + index * chunk, chunk));
    }
    Stmt body = dma(MakeRegionExpr(src, src_ranges, /*access_mask=*/1),
                    MakeRegionExpr(dst, dst_ranges, /*access_mask=*/2));
    for (int i = static_cast<int>(chunk_vars.size()) - 1; i >= 0; --i) {
      body = For(chunk_vars[i], make_zero(chunk_vars[i].dtype()),
                 chunk_counts[i], ForKind::kSerial, body);
    }
    return body;
  }

  if (IsLayoutMatchForDType(src_layout, dst_layout, src->dtype, analyzer) ||
      (!sunmmio::IsMXDType(src->dtype) &&
       SameLayoutIgnoringSingletonModes(src_layout, dst_layout, analyzer))) {
    return dma(src_region, dst_region);
  }

  // Layout doesn't match but we still have the chance to lower if we can
  // perform layout transform
  bool src_is_dram = src.scope() == "global";
  const Buffer &dram = src_is_dram ? src : dst;
  const Buffer &rsram = src_is_dram ? dst : src;
  const Layout &dram_layout = src_is_dram ? src_layout : dst_layout;
  const Layout &rsram_layout = src_is_dram ? dst_layout : src_layout;
  const Array<Range> &rsram_range = src_is_dram ? dst_range : src_range;

  // Stage through an RSRAM buffer shaped like the RSRAM region so the transform
  // leg is rank-matched; the DMA leg carries the DRAM region.
  Array<PrimExpr> stage_shape;
  Array<Range> stage_range = MakeCompactRegion(rsram_range);
  for (const Range &r : stage_range) {
    stage_shape.push_back(r->extent);
  }
  Buffer stage = decl_buffer(stage_shape, dram->dtype,
                             dram->name + "_layout_stage", kSunmmioScopeRSRAM);
  // Staging mirrors the DRAM layout kind (so its dma leg is plain); register it
  // so it isn't taken for the default aligned RSRAM layout.
  Optional<Layout> stage_layout;
  if (singleton_plan != SunmmioSingletonCopyPlan::kNone) {
    // Matching effective axes preserve the compact DRAM order. Deriving by
    // rank alone would align the stage axes with trailing unit DRAM axes.
    stage_layout = sunmmio::MakeRowMajor(stage_shape);
  } else {
    stage_layout =
        DeriveLayoutLikeForDType(dram_layout, stage_shape, dram->dtype,
                                 Optional<Array<Integer>>(), analyzer);
  }
  ICHECK(T.RegisterScratchBuffer && stage_layout.defined())
      << "sunmmio layout transform: cannot build the staging layout.";
  // stage_layout is the DRAM layout re-derived onto the copied region's shape.
  // The whole-buffer IsLayoutMatch above can't see a region match -- a 256x256
  // ZZ buffer never structurally matches a 32x32 RSRAM tile -- but a
  // block-aligned slice of that buffer has the very layout the RSRAM side
  // wants. When the region layouts agree the transform leg would be an
  // identity, so emit a plain DMA and skip the staging buffer entirely.
  if (IsLayoutMatchForDType(stage_layout.value(), rsram_layout, dram->dtype,
                            analyzer) ||
      (!sunmmio::IsMXDType(dram->dtype) &&
       SameLayoutIgnoringSingletonModes(stage_layout.value(), rsram_layout,
                                        analyzer)))
    return dma(src_region, dst_region);

  auto is_mx_row_major_layout = [&](const Layout &layout,
                                    DataType dtype) -> bool {
    return layout.defined() && sunmmio::IsMXDType(dtype) &&
           IsSameLayout(layout,
                        sunmmio::MakeMXRowMajor(layout->InputShape(), dtype),
                        analyzer);
  };
  auto find_mx_axes_with_levels =
      [](const Layout &layout,
         int expected_levels) -> Optional<Array<Integer>> {
    const auto *cute = layout.as<CuteLayoutNode>();
    if (!cute)
      return Optional<Array<Integer>>();
    Array<Integer> axes;
    Array<Integer> dim_levels = cute->GetDimLevels();
    for (int d = 0; d < static_cast<int>(dim_levels.size()); ++d) {
      int levels = dim_levels[d].IntValue();
      if (levels == 1)
        continue;
      if (levels != expected_levels)
        return Optional<Array<Integer>>();
      axes.push_back(Integer(d));
    }
    if (axes.size() != 2)
      return Optional<Array<Integer>>();
    return axes;
  };
  auto is_mxzz_layout = [&](const Layout &layout, DataType dtype) -> bool {
    if (!layout.defined() || !sunmmio::IsMXDType(dtype))
      return false;
    Optional<Array<Integer>> axes =
        find_mx_axes_with_levels(layout, /*expected_levels=*/2);
    return axes.defined() &&
           IsSameLayout(
               layout,
               sunmmio::MakeMXZZ(layout->InputShape(), axes.value(), dtype),
               analyzer);
  };

  if (sunmmio::IsMXDType(dram->dtype)) {
    bool stage_row_major =
        is_mx_row_major_layout(stage_layout.value(), dram->dtype);
    bool stage_mxzz = is_mxzz_layout(stage_layout.value(), dram->dtype);
    bool rsram_row_major = is_mx_row_major_layout(rsram_layout, rsram->dtype);
    bool rsram_mxzz = is_mxzz_layout(rsram_layout, rsram->dtype);
    ICHECK((stage_row_major && rsram_mxzz) || (stage_mxzz && rsram_row_major))
        << "sunmmio layout transform for MX only supports MX row-major <-> "
           "MXZZ; unsupported layout pair for buffer "
        << dram->name << ".";
  }
  T.RegisterScratchBuffer(stage, stage_layout.value());

  // Pad/unpad transforms walk one tile-register row per leading index, so when
  // both sides are row-major and either has rows that are not rsram_align_bytes
  // aligned, the leading dimension (product of all dims but the last) must fit
  // the tile register height. Limitations for Sunmmio A4E
  bool both_row_major = config.rsram_align_bytes > 0;
  bool any_unaligned = false;
  for (const auto &[layout, dtype] :
       {std::pair{stage_layout.value(), stage->dtype},
        std::pair{rsram_layout, rsram->dtype}}) {
    if (!layout.defined() || layout->InputDim() < 1) {
      both_row_major = false;
      break;
    }
    bool mx_row_major =
        sunmmio::IsMXDType(dtype) &&
        IsLayoutMatch(layout,
                      sunmmio::MakeMXRowMajor(layout->InputShape(), dtype),
                      analyzer);
    bool plain =
        !mx_row_major &&
        IsLayoutMatch(layout, sunmmio::MakeRowMajor(layout->InputShape()),
                      analyzer);
    bool padded =
        !plain && !mx_row_major &&
        IsLayoutMatch(layout,
                      sunmmio::MakeAlignedRowMajor(layout->InputShape(), dtype,
                                                   config.rsram_align_bytes),
                      analyzer);
    if (!plain && !padded && !mx_row_major) {
      both_row_major = false;
      break;
    }
    const auto *width = layout->InputShape().back().as<IntImmNode>();
    any_unaligned |=
        plain && width &&
        (width->value * dtype.bits()) %
                (static_cast<int64_t>(config.rsram_align_bytes) * 8) !=
            0;
  }
  if (both_row_major && any_unaligned) {
    int64_t leading = 1;
    for (size_t i = 0; i + 1 < stage_shape.size(); ++i) {
      const auto *extent = stage_shape[i].as<IntImmNode>();
      ICHECK(extent) << "sunmmio layout transform: pad/unpad requires static "
                        "leading extents, but got "
                     << stage_shape[i] << " for buffer " << dram->name << ".";
      leading *= extent->value;
    }
    ICHECK_LE(leading, config.block_height)
        << "sunmmio layout transform: unaligned row-major pad/unpad supports "
           "a leading dimension of at most "
        << config.block_height << ", but got " << leading << " for buffer "
        << dram->name << ".";
  }

  // Split into the DRAM-side plain dma and the RSRAM-side transform; codegen
  // reads each buffer's layout from layout_map. The staging buffer is allocated
  // by RegisterScratchBuffer in the enclosing block, so the two legs can be
  // returned as a flat sequence (no wrapping block) — this keeps them
  // independently visible to the software pipeliner.
  PrimExpr stage_w = MakeRegionExpr(stage, stage_range, /*access_mask=*/2);
  PrimExpr stage_r = MakeRegionExpr(stage, stage_range, /*access_mask=*/1);
  if (singleton_plan == SunmmioSingletonCopyPlan::kElementwise) {
    const Buffer &read_buffer = src_is_dram ? stage : rsram;
    const Buffer &write_buffer = src_is_dram ? rsram : stage;
    Array<PrimExpr> indices;
    for (size_t i = 0; i < stage_shape.size(); ++i) {
      indices.push_back(
          Var("copy_axis_" + std::to_string(i), stage_shape[i].dtype()));
    }
    Stmt local_copy =
        BufferStore(write_buffer, BufferLoad(read_buffer, indices), indices);
    for (size_t i = stage_shape.size(); i > 0; --i) {
      local_copy = For(Downcast<Var>(indices[i - 1]), 0, stage_shape[i - 1],
                       ForKind::kSerial, local_copy);
    }
    if (src_is_dram) {
      return SeqStmt::Flatten(dma(src_region, stage_w), local_copy);
    }
    return SeqStmt::Flatten(local_copy, dma(stage_r, dst_region));
  }
  auto xform = [&](PrimExpr a, PrimExpr b) -> Stmt {
    auto emit = [&](PrimExpr src_view, PrimExpr dst_view) {
      return Evaluate(Call(DataType::Handle(), sunmmio_layout_transform(),
                           {src_view, dst_view}));
    };
    BufferRegion src_view = NormalizeToBufferRegion(a);
    BufferRegion dst_view = NormalizeToBufferRegion(b);
    auto tiled_rank = [&](const BufferRegion &region) {
      int rank = 0;
      for (const Range &range : region->region) {
        if (!analyzer->CanProveEqual(range->extent, 1))
          ++rank;
      }
      return rank;
    };
    // Row-major pad/unpad and higher-rank copies use the generic transform.
    if (both_row_major || src_view->region.size() != 3 ||
        dst_view->region.size() != 3 ||
        (tiled_rank(src_view) <= 2 && tiled_rank(dst_view) <= 2))
      return emit(a, b);

    ICHECK_EQ(src_view->region.size(), 3U)
        << "Sunmmio rank-3 layout transform expects a rank-3 source region";
    ICHECK_EQ(dst_view->region.size(), 3U)
        << "Sunmmio rank-3 layout transform expects a rank-3 destination "
           "region";
    const auto *src_batch = src_view->region[0]->extent.as<IntImmNode>();
    const auto *dst_batch = dst_view->region[0]->extent.as<IntImmNode>();
    ICHECK(src_batch && dst_batch)
        << "Sunmmio rank-3 layout transform requires a static batch extent";
    ICHECK_EQ(src_batch->value, dst_batch->value)
        << "Sunmmio rank-3 layout transform source and destination batch "
           "extents must match";

    // transform_layout_async requires every tiled dimension to cover its
    // complete physical layout extent.  A logical matrix dimension can be
    // smaller than that extent (for example, M=16 in a 32-row ZZ block), while
    // the DMA leg must still copy only the logical tensor region.
    auto physical_ranges = [&](const BufferRegion &region) {
      Layout layout = region->buffer.same_as(stage) ? stage_layout.value()
                                                    : layout_of(region->buffer);
      const auto *cute = layout.as<CuteLayoutNode>();
      ICHECK(cute) << "Sunmmio rank-3 layout transform requires a CuteLayout "
                   << "for buffer " << region->buffer->name;
      Array<PrimExpr> covered_shape = cute->GetCoveredShape();
      ICHECK_EQ(covered_shape.size(), region->region.size())
          << "Sunmmio rank-3 layout transform covered shape rank mismatch for "
          << region->buffer->name;

      Array<Range> ranges = region->region;
      for (size_t i = 1; i < ranges.size(); ++i) {
        ICHECK(analyzer->CanProveEqual(ranges[i]->min,
                                       make_zero(ranges[i]->min.dtype())) &&
               analyzer->CanProveEqual(ranges[i]->extent,
                                       region->buffer->shape[i]))
            << "Sunmmio rank-3 layout transform requires a full logical "
               "matrix region before expanding to its physical carrier for "
            << region->buffer->name;
        ranges.Set(i, Range::FromMinExtent(ranges[i]->min, covered_shape[i]));
      }
      return ranges;
    };
    Array<Range> src_physical = physical_ranges(src_view);
    Array<Range> dst_physical = physical_ranges(dst_view);
    for (size_t i = 1; i < src_physical.size(); ++i) {
      // The generic transform handles padding between different carriers.
      if (!analyzer->CanProveEqual(src_physical[i]->extent,
                                   dst_physical[i]->extent))
        return emit(a, b);
    }

    auto batch_slice = [](Array<Range> ranges, int64_t batch) {
      PrimExpr offset = make_const(ranges[0]->min.dtype(), batch);
      ranges.Set(0, Range::FromMinExtent(ranges[0]->min + offset, 1));
      return ranges;
    };
    Array<Stmt> slices;
    slices.reserve(src_batch->value);
    for (int64_t batch = 0; batch < src_batch->value; ++batch) {
      PrimExpr src_slice =
          MakeRegionExpr(src_view->buffer, batch_slice(src_physical, batch), 1);
      PrimExpr dst_slice =
          MakeRegionExpr(dst_view->buffer, batch_slice(dst_physical, batch), 2);
      slices.push_back(emit(src_slice, dst_slice));
    }
    return SeqStmt::Flatten(slices);
  };
  Stmt leg_a =
      src_is_dram ? dma(src_region, stage_w) : xform(src_region, stage_w);
  Stmt leg_b =
      src_is_dram ? xform(stage_r, dst_region) : dma(stage_r, dst_region);
  return SeqStmt::Flatten(Array<Stmt>{leg_a, leg_b});
}

Stmt CopyNode::LowerSunmmioTileCopy(const LowerArgs &T,
                                    arith::Analyzer *analyzer) const {
  // Lower rsram-to-rsram copies through tile-loop-shaped serial loops so
  // LegalizeTilesLoop/TilesLoop can route them through the tile unit.
  ICHECK_EQ(src_range.size(), dst_range.size())
      << "Sunmmio tile copy requires src and dst to have the same rank.";
  for (size_t i = 0; i < src_range.size(); ++i) {
    ICHECK(analyzer->CanProveEqual(src_range[i]->extent, dst_range[i]->extent))
        << "Sunmmio tile copy requires src and dst region extents to match at "
           "dim "
        << i << ", but got " << src_range[i]->extent << " vs. "
        << dst_range[i]->extent << ".";
  }

  bool keep_unit_axes =
      (src->dtype.is_float8_e8m0fnu() || src->dtype.is_float8_e4m3fn() ||
       src->dtype.is_float4_e2m1fn()) &&
      std::any_of(src_range.begin(), src_range.end(),
                  [](const Range &r) { return is_one(r->extent); });
  Array<IterVar> loop_vars;
  if (keep_unit_axes) {
    // A unit column still needs a padded tile carrier for quantized fields.
    for (size_t i = 0; i < src_range.size(); ++i) {
      Var var("copy_axis" + std::to_string(i), src_range[i]->extent.dtype());
      loop_vars.push_back(IterVar(Range::FromMinExtent(0, src_range[i]->extent),
                                  var, kDataPar));
    }
  } else {
    loop_vars = MakeIterVars();
  }
  for (const IterVar &iv : loop_vars) {
    analyzer->Bind(iv->var, iv->dom);
  }
  Array<PrimExpr> src_indices, dst_indices;
  PrimExpr src_predicate, dst_predicate;
  if (keep_unit_axes) {
    for (size_t i = 0; i < loop_vars.size(); ++i) {
      src_indices.push_back(src_range[i]->min + loop_vars[i]->var);
      dst_indices.push_back(dst_range[i]->min + loop_vars[i]->var);
    }
    auto predicate = [&](const Buffer &buffer, const Array<PrimExpr> &indices) {
      PrimExpr result = const_true();
      for (size_t i = 0; i < indices.size(); ++i) {
        PrimExpr valid = (indices[i] >= 0) && (indices[i] < buffer->shape[i]);
        if (!analyzer->CanProve(valid))
          result = result && valid;
      }
      return is_one(result) ? PrimExpr() : result;
    };
    src_predicate = predicate(src, src_indices);
    dst_predicate = predicate(dst, dst_indices);
  } else {
    src_indices = MakeIndices(loop_vars, 0);
    dst_indices = MakeIndices(loop_vars, 1);
    src_predicate = MakePredicate(analyzer, loop_vars, src->shape, 0);
    dst_predicate = MakePredicate(analyzer, loop_vars, dst->shape, 1);
  }

  PrimExpr value = BufferLoad(src, src_indices);
  if (src->dtype != dst->dtype) {
    value = Cast(dst->dtype, value);
  }
  if (src_predicate.defined()) {
    value = if_then_else(src_predicate, value, make_zero(dst->dtype));
  }

  Stmt body = BufferStore(dst, value, dst_indices);
  if (dst_predicate.defined()) {
    body = IfThenElse(dst_predicate, body);
  }

  Map<String, ObjectRef> tile_annotations;
  Array<PrimExpr> tile_domain;
  tile_domain.reserve(loop_vars.size());
  for (const IterVar &iv : loop_vars) {
    tile_domain.push_back(iv->dom->extent);
  }
  tile_annotations.Set(tl::attr::tile_level_loop, Integer(1));
  tile_annotations.Set(tl::attr::kTileLoopStage,
                       Integer(static_cast<int>(TileLoopStage::kInitial)));
  if (!tile_domain.empty()) {
    tile_annotations.Set(tl::attr::kTileDomain, tile_domain);
  }

  for (int i = static_cast<int>(loop_vars.size()) - 1; i >= 0; --i) {
    Map<String, ObjectRef> loop_annotations = tile_annotations;
    if (i != 0) {
      loop_annotations.erase(tl::attr::kTileDomain);
    }
    body = For(loop_vars[i]->var, 0, loop_vars[i]->dom->extent,
               ForKind::kSerial, body, std::nullopt, loop_annotations);
  }
  return body;
}

// Lowers the copy using standard load/store with loop transformations.
Stmt CopyNode::LowerNormalCopy(const LowerArgs &T,
                               arith::Analyzer *analyzer) const {
  bool is_cpu_target = T.target->GetTargetDeviceType() == kDLCPU;
  auto simt_loop = MakeSIMTLoop(analyzer);
  auto fused_loop = Downcast<For>(ParallelLoopFuser::Fuse(simt_loop));

  For vectorized_thread_loop;
  auto par_op = ParallelOp(fused_loop);

  if (is_cpu_target || IsLocalBuffer(src) || IsLocalBuffer(dst)) {
    if (IsLocalBuffer(src) && !IsLocalBuffer(dst)) {
      LOG(WARNING) << "Copy from local buffer `" << src->name << "` to "
                   << dst.scope() << " buffer `" << dst->name
                   << "` may cause conflicted write.";
    }
    vectorized_thread_loop = VectorizeLoop(fused_loop, T.layout_map);
    return vectorized_thread_loop;
  } else {
    std::vector<InferLevel> levels = {InferLevel::kCommon, InferLevel::kStrict,
                                      InferLevel::kFree};
    for (auto level : levels) {
      par_op->InferLayout({T.target,
                           T.thread_bounds,
                           T.layout_map,
                           analyzer,
                           false,
                           T.buffer_remap,
                           {}},
                          level);
    }
    auto loop_layout = par_op->GetLoopLayout();
    // Use LowerParallelLoop to handle partitioning, vectorization, and
    // predicate
    return LowerParallelLoop(par_op->GetRoot(), loop_layout, T.thread_var,
                             analyzer, T.layout_map,
                             par_op->GetPredicate(T.thread_var));
  }
}

// Lowers copy to LDSM/STSM (warp-level 8x8 matrix) instructions.
// Falls back to LowerNormalCopy if hardware constraints are not met.
Stmt CopyNode::LowerLDSMCopy(const LowerArgs &T, arith::Analyzer *analyzer,
                             CopyInst copy_inst) const {
  ICHECK(copy_inst == CopyInst::kLDSM || copy_inst == CopyInst::kSTSM)
      << "Invalid copy inst " << static_cast<int>(copy_inst);
  bool is_ldmatrix = copy_inst == CopyInst::kLDSM;

  // Check no predicates
  Array<IterVar> loop_vars = MakeIterVars();
  if (loop_vars.size() < 2) {
    // cannot support 1-d case
    return LowerNormalCopy(T, analyzer);
  }
  for (const auto &iv : loop_vars)
    analyzer->Bind(iv->var, iv->dom);
  PrimExpr src_predicate = MakePredicate(analyzer, loop_vars, src->shape, 0);
  PrimExpr dst_predicate = MakePredicate(analyzer, loop_vars, dst->shape, 1);
  if (src_predicate.defined() || dst_predicate.defined()) {
    // stmatrix and ldmatrix can only support no predicate
    return LowerNormalCopy(T, analyzer);
  }

  Buffer shared_tensor = is_ldmatrix ? src : dst;
  Buffer local_tensor = is_ldmatrix ? dst : src;
  Array<Range> local_region = is_ldmatrix ? src_range : dst_range;
  bool is_full_range = true;
  for (size_t i = 0; i < local_region.size(); i++) {
    if (!analyzer->CanProveEqual(local_region[i]->extent,
                                 local_tensor->shape[i])) {
      is_full_range = false;
      break;
    }
  }
  if (!is_full_range) {
    // ldmatrix/stmatrix can only support full range, will be fallback to
    // normal copy
    return LowerNormalCopy(T, analyzer);
  }

  Array<PrimExpr> local_indices = MakeIndices(loop_vars, is_ldmatrix ? 1 : 0);
  Fragment local_layout = Downcast<Fragment>(T.layout_map[local_tensor]);
  Array<PrimExpr> local_indices_transformed =
      local_layout->Forward(local_indices);
  local_tensor = T.buffer_remap[local_tensor];
  // currently only support 1-d case
  if (local_layout->OutputDim() != 1) {
    // TMA ldmatrix/stmatrix cannot support non-1-d layout, will be fallback to
    // normal copy
    return LowerNormalCopy(T, analyzer);
  }

  Array<PrimExpr> shared_indices = MakeIndices(loop_vars, is_ldmatrix ? 0 : 1);
  // Check local_layout follows 8x8 layout
  // LDSM/STSM instructions require 8x8 matrix fragment layout
  // This matches the warp-level matrix multiplication pattern used in tensor
  // cores We check both normal and transposed layouts to support different
  // access patterns
  bool is_transposed;
  IterVar col_var = loop_vars[loop_vars.size() - 1];
  IterVar row_var = loop_vars[loop_vars.size() - 2];
  PrimExpr local_layout_thread_map =
      FloorMod(local_layout->ForwardThread(local_indices, std::nullopt), 32);
  PrimExpr matrix_8x8_thread_map = makeGemmFragment8x8()->ForwardThread(
      {FloorMod(row_var, 8), FloorMod(col_var, 8)}, std::nullopt);
  PrimExpr matrix_8x8_thread_map_trans =
      makeGemmFragment8x8Transposed()->ForwardThread(
          {FloorMod(row_var, 8), FloorMod(col_var, 8)}, std::nullopt);
  PrimExpr local_indices_flattened =
      local_tensor.OffsetOf(local_indices_transformed).back();
  if (analyzer->CanProveEqual(matrix_8x8_thread_map, local_layout_thread_map) &&
      IndicesCanVectorize(local_indices_flattened, col_var->var,
                          col_var->dom->extent, 2, analyzer)) {
    is_transposed = false;
  } else if (analyzer->CanProveEqual(matrix_8x8_thread_map_trans,
                                     local_layout_thread_map) &&
             IndicesCanVectorize(local_indices_flattened, row_var->var,
                                 row_var->dom->extent, 2, analyzer)) {
    is_transposed = true;
  } else {
    // TMA ldmatrix/stmatrix cannot support non-8x8 layout, will be fallback to
    // normal copy
    return LowerNormalCopy(T, analyzer);
  }
  // Check shared_layout is 16 bytes continuous
  // LDSM/STSM instructions require 16-byte aligned data (half-precision floats)
  // This is a hardware constraint for matrix load/store operations
  if (shared_tensor->dtype.bytes() != 2) {
    // TMA ldmatrix/stmatrix cannot support non-16 bytes continuous layout, will
    // be fallback to normal copy
    return LowerNormalCopy(T, analyzer);
  }
  PrimExpr flattened_indice = shared_tensor.OffsetOf(shared_indices).back();
  if (!IndicesCanVectorize(flattened_indice, loop_vars.back()->var,
                           loop_vars.back()->dom->extent, 8, analyzer)) {
    // TMA ldmatrix/stmatrix cannot support non-16 bytes continuous layout, will
    // be fallback to normal copy
    return LowerNormalCopy(T, analyzer);
  }

  // Can only support local_range to be a full range
  for (size_t i = 0; i < dst_range.size(); i++) {
    if (!is_zero(dst_range[i]->min) ||
        !analyzer->CanProveEqual(dst_range[i]->extent, dst->shape[i]))
      // TMA ldmatrix/stmatrix cannot support non-full range, will be fallback
      // to normal copy
      return LowerNormalCopy(T, analyzer);
  }

  // Do the lowering here, try vectorized ldmatrix/stmatrix by 4/2/1
  // now, local_tensor is local instead of shared.
  PrimExpr extent = local_tensor->shape[0];
  int num = 1;
  if (analyzer->CanProveEqual(FloorMod(extent, 8), 0))
    // 16x16 -> full warp, we use x4, for 32 threads in a warp, each thread can
    // hold 4 elements
    num = 4;
  else if (analyzer->CanProveEqual(FloorMod(extent, 4), 0))
    // 8x16 -> half warp, we use x2, for 32 threads in a warp, each thread can
    // hold 2 elements
    num = 2;

  Array<PrimExpr> args;
  const Op &op = is_ldmatrix ? tl::ptx_ldmatrix() : tl::ptx_stmatrix();
  args.push_back(static_cast<int>(is_transposed));
  args.push_back(num);

  // Create shared address with regard to local address
  // if not transpose
  // coords = Inverse(base + 2 * (thread / 8) % num, warp + (thread % 8) * 4))
  // if transpose
  // coords = Inverse(base + 2 * (thread / 8) % num + thread % 2, warp + thread
  // % 8 / 2)
  Var local_iter("i");
  Layout inv = local_layout->Inverse();
  Array<PrimExpr> shared_coords;
  PrimExpr warp = FloorDiv(T.thread_var, 32) * 32;
  if (!is_transposed) {
    auto local_index = analyzer->Simplify(
        local_iter * 2 * num + 2 * FloorMod(FloorDiv(T.thread_var, 8), num));
    auto thread_index =
        analyzer->Simplify(warp + FloorMod(T.thread_var, 8) * 4);
    shared_coords = inv->Forward({local_index, thread_index});
  } else {
    auto local_index = analyzer->Simplify(
        local_iter * 2 * num + 2 * FloorMod(FloorDiv(T.thread_var, 8), num) +
        FloorMod(T.thread_var, 2));
    auto thread_index =
        analyzer->Simplify(warp + FloorDiv(FloorMod(T.thread_var, 8), 2));
    shared_coords = inv->Forward({local_index, thread_index});
  }
  shared_coords.pop_back(); // remove rep
  PrimExpr shared_addr = shared_tensor.access_ptr(
      is_ldmatrix ? 1 : 2, DataType::Handle(), 1,
      shared_tensor.OffsetOf(shared_coords).back(), PrimExpr(2 * num));
  args.push_back(shared_addr);

  if (is_ldmatrix) {
    // Can only support same dtype for ldmatrx
    if (local_tensor->dtype != shared_tensor->dtype) {
      // TMA ldmatrix cannot support different dtype, will be fallback to normal
      // copy
      return LowerNormalCopy(T, analyzer);
    }
    PrimExpr local_addr = local_tensor.access_ptr(
        2, DataType::Handle(), 1, local_iter * 2 * num, PrimExpr(2 * num));
    args.push_back(local_addr);
  } else {
    for (int i = 0; i < num; i++) {
      PrimExpr value0 =
          BufferLoad(local_tensor, {local_iter * 2 * num + 2 * i});
      PrimExpr value1 =
          BufferLoad(local_tensor, {local_iter * 2 * num + 2 * i + 1});
      if (local_tensor->dtype != shared_tensor->dtype) {
        value0 = Cast(shared_tensor->dtype, value0);
        value1 = Cast(shared_tensor->dtype, value1);
      }
      PrimExpr value_packed =
          Call(DataType::Int(32), pack_b16(), {value0, value1});
      args.push_back(value_packed);
    }
  }

  auto body = Evaluate(Call(DataType::Handle(), op, args));
  For for_node =
      For(local_iter, 0, FloorDiv(extent, 2 * num), ForKind::kSerial, body);
  for_node = PragmaUnrollLoop(for_node);
  auto range = T.thread_bounds;
  if (range.defined()) {
    auto thread_var = T.thread_var;
    auto thread_var_with_offset = thread_var - range->min;
    for_node.CopyOnWrite()->body =
        Substitute(for_node->body, {{thread_var, thread_var_with_offset}});
  }
  return for_node;
}

// Lowers tensor memory copy operations (tcgen05.ld/st/cp).
// Currently only tcgen05.ld is fully supported.
Stmt CopyNode::LowerTmemCopy(const LowerArgs &T,
                             arith::Analyzer *analyzer) const {
  if (src.scope() != "shared.tmem" && dst.scope() != "shared.tmem") {
    return Stmt();
  }
  ICHECK(TargetHasTmem(T.target)) << "Target " << T.target->ToDebugString()
                                  << " does not support tensor memory copy";

  // Decide copy type
  bool is_ld = false; // tcgen05.ld (tensor memory -> register)
  bool is_st = false; // tcgen05.st (register -> tensor memory)
  bool is_cp = false; // tcgen05.cp (shared memory -> tensor memory)
  bool src_needs_pack =
      16 == src->dtype.bits(); // if needs .pack::16b when is_ld
  bool dst_needs_unpack =
      16 == dst->dtype.bits(); // if needs .unpack::16b when is_st

  if (src.scope() == "shared.tmem" && IsFragmentBuffer(dst)) {
    is_ld = true;
  } else if (IsFragmentBuffer(src) && dst.scope() == "shared.tmem") {
    is_st = true;
  } else if (src.scope() == "shared.dyn" && dst.scope() == "shared.tmem") {
    is_cp = true;
  } else {
    LOG(FATAL) << "Unsupported tensor memory copy: "
               << "src scope = " << src.scope()
               << ", dst scope = " << dst.scope();
  }
  // Currently tcgen05.cp is not supported
  // TODO (mzw) Support tcgen05.cp
  ICHECK(!is_cp)
      << "Copy from shared memory to tensor memory is not supported yet";
  // Currently tcgen05.st is not supported
  // TODO (mzw) Support tcgen05.st
  ICHECK(!is_st) << "Copy from register to tensor memory is not supported yet";

  // Extract loop variables and ranges
  Array<IterVar> loop_vars = MakeIterVars();
  ICHECK(loop_vars.size() == 2) << "Only support 2D tensor memory copy, got "
                                << loop_vars.size() << " dimensions";
  for (const auto &iv : loop_vars)
    analyzer->Bind(iv->var, iv->dom);
  PrimExpr src_predicate = MakePredicate(analyzer, loop_vars, src->shape, 0);
  PrimExpr dst_predicate = MakePredicate(analyzer, loop_vars, dst->shape, 1);
  ICHECK(!src_predicate.defined() && !dst_predicate.defined())
      << "Tensor memory copy does not support predicates, got " << src_predicate
      << " and " << dst_predicate;
  ICHECK(is_const_int(loop_vars[0]->dom->min) &&
         is_const_int(loop_vars[0]->dom->extent) &&
         is_const_int(loop_vars[1]->dom->min) &&
         is_const_int(loop_vars[1]->dom->extent))
      << "Tensor memory copy requires loop bounds to be constant integers";
  int64_t logical_row_min = *as_const_int(loop_vars[0]->dom->min);
  int64_t logical_row_extent = *as_const_int(loop_vars[0]->dom->extent);
  int64_t logical_col_min = *as_const_int(loop_vars[1]->dom->min);
  int64_t logical_col_extent = *as_const_int(loop_vars[1]->dom->extent);

  // Extract thread bounds
  constexpr int WARP_SIZE = 32; // Set to 32 since only sm100 is supported
  constexpr int WARPGROUP_SIZE = 4 * WARP_SIZE;
  ICHECK(is_const_int(T.thread_bounds->extent))
      << "Tensor memory copy requires thread_bounds->extent (num_threads) to "
         "be constant integers";
  int num_threads = *as_const_int(T.thread_bounds->extent);
  ICHECK(analyzer->CanProveEqual(FloorMod(T.thread_bounds->min, WARPGROUP_SIZE),
                                 0) &&
         num_threads % WARPGROUP_SIZE == 0)
      << "Tensor memory copy requires thread bounds to be aligned to "
         "warpgroups, but found "
      << "thread range = " << T.thread_bounds;

  // TODO (mzw) Buffer remap for shared.dyn when is_cp is true?

  // Retrieve layout
  ICHECK(T.layout_map.count(src))
      << "Source buffer " << src->name << " does not have a layout specified";
  ICHECK(T.layout_map.count(dst)) << "Destination buffer " << dst->name
                                  << " does not have a layout specified";
  Layout src_layout = T.layout_map[src];
  Fragment dst_layout = Downcast<Fragment>(T.layout_map[dst]);

  // Check layout
  Array<PrimExpr> logical_indices = MakeIndices(loop_vars, 0);
  Array<PrimExpr> phy_indices =
      src_layout->Forward(logical_indices); // "phy" for "physical"

  // Analyse the range of tmem_phy_row and tmem_phy_col
  arith::ConstIntBound phy_row_bounds =
      analyzer->const_int_bound(phy_indices[0]);
  arith::ConstIntBound phy_col_bounds =
      analyzer->const_int_bound(phy_indices[1]);
  int tmem_phy_row_min = phy_row_bounds->min_value;
  int tmem_phy_row_max = phy_row_bounds->max_value;
  int tmem_phy_col_min = phy_col_bounds->min_value;
  int tmem_phy_col_max = phy_col_bounds->max_value;
  int tmem_phy_row_extent = tmem_phy_row_max - tmem_phy_row_min + 1;
  int tmem_phy_col_extent = tmem_phy_col_max - tmem_phy_col_min + 1;
  Range row_dom = Range(tmem_phy_row_min, tmem_phy_row_max + 1);
  Range col_dom = Range(tmem_phy_col_min, tmem_phy_col_max + 1);

  bool have_succeeded = false;
  Stmt body;

  auto try_tcgen05_instruction = [&](Tcgen05Meta meta) {
    if (have_succeeded) {
      return;
    }
    if (tmem_phy_row_min != 0 || tmem_phy_row_max != 127) {
      return;
    }
    if (tmem_phy_col_min % meta.width != 0 ||
        (tmem_phy_col_max + 1) % meta.width != 0) {
      return;
    }

    for (int num_useful_wgs = num_threads / WARPGROUP_SIZE; num_useful_wgs >= 1;
         num_useful_wgs--) {
      int num_useful_threads = num_useful_wgs * WARPGROUP_SIZE;
      auto [is_success, target_frag, num_chunks_each_wg] = expandTcgen05Layout(
          meta, tmem_phy_col_extent, num_useful_threads, row_dom, col_dom);
      if (!is_success) {
        continue;
      }

      PrimExpr target_thread =
          target_frag->ForwardThread(phy_indices, std::nullopt);
      PrimExpr dst_thread =
          dst_layout->ForwardThread(logical_indices, std::nullopt);
      if (!analyzer->CanProveEqual(target_thread, dst_thread)) {
        continue;
      }
      PrimExpr target_reg = target_frag->Forward(phy_indices)[0];
      PrimExpr dst_reg = dst_layout->Forward(logical_indices)[0];
      if (!analyzer->CanProveEqual(target_reg, dst_reg)) {
        continue;
      }

      // All checks passed, we can use this instruction
      PrimExpr relative_wg_idx =
          FloorDiv(Sub(T.thread_var, T.thread_bounds->min), WARPGROUP_SIZE);
      PrimExpr col_offset =
          num_useful_threads == WARPGROUP_SIZE
              ? PrimExpr(0)
              : relative_wg_idx * (num_chunks_each_wg * meta.width);
      have_succeeded = true;
      Array<PrimExpr> args;
      const char *bool_str = src_needs_pack ? "true" : "false";
      args.push_back(StringImm(meta.intrinsics_name + "<" +
                               std::to_string(num_chunks_each_wg) + ", " +
                               bool_str + ">"));
      args.push_back(
          BufferLoad(src, {(int)logical_row_min,
                           (int)logical_col_min})); // Will be translated later
                                                    // in lower_shared_tmem pass
      args.push_back(col_offset);
      args.push_back(dst.access_ptr(2, DataType::Handle(), 1, 0,
                                    PrimExpr(tmem_phy_col_extent)));

      Stmt call =
          Evaluate(Call(DataType::Handle(), builtin::call_extern(), args));
      if (num_useful_threads != num_threads) {
        body =
            IfThenElse(T.thread_var < T.thread_bounds->min + num_useful_threads,
                       call, // No-op for unused threads
                       Stmt());
      } else {
        body = call;
      }
      break;
    }
  };

  try_tcgen05_instruction(getTcgen05Meta_32dp32b());
  try_tcgen05_instruction(getTcgen05Meta_32dp64b());
  try_tcgen05_instruction(getTcgen05Meta_32dp128b());
  try_tcgen05_instruction(getTcgen05Meta_32dp256b());

  ICHECK(have_succeeded) << "Failed to find a suitable instruction for "
                            "tcgen05.ld. Check your layout.";

  return body;
}

// Lowers copy to a bulk TMA (Tensor Memory Accelerator) transfer.
// Falls back to LowerNormalCopy if preconditions are not satisfied.
Stmt CopyNode::LowerBulkCopy(const LowerArgs &T, arith::Analyzer *analyzer,
                             CopyInst copy_inst) const {
  ICHECK(copy_inst == CopyInst::kBulkLoad || copy_inst == CopyInst::kBulkStore)
      << "Invalid copy inst " << static_cast<int>(copy_inst);
  bool is_load = copy_inst == CopyInst::kBulkLoad;
  Buffer global_tensor = is_load ? src : dst;
  Buffer shared_tensor = is_load ? dst : src;
  Array<Range> global_range = is_load ? src_range : dst_range;
  Array<Range> shared_range = is_load ? dst_range : src_range;
  // TMA bulk copy cannot support a non-swizzled global layout, will be fallback
  // to normal copy
  if (T.layout_map.count(global_tensor) ||
      T.global_layout_map.count(global_tensor)) {
    LOG(WARNING) << "TMA bulk copy cannot support a non-swizzled global "
                    "layout, fallback to normal copy.";
    return LowerNormalCopy(T, analyzer);
  }

  // linear layout must be computed before remapping
  auto linear_layout = ComputeLinearLayout(shared_tensor);

  Array<PrimExpr> shared_indices;
  for (auto r : shared_range)
    shared_indices.push_back(r->min);
  std::vector<PrimExpr> shared_strides;
  PrimExpr shared_stride = 1;
  for (size_t i = 0; i < shared_tensor->shape.size(); i++) {
    auto s = shared_tensor->shape[shared_tensor->shape.size() - i - 1];
    shared_strides.insert(shared_strides.begin(), shared_stride);
    shared_stride *= s;
  }

  Array<PrimExpr> global_indices;
  for (auto r : global_range) {
    global_indices.push_back(r->min);
  }
  std::vector<PrimExpr> global_strides;
  PrimExpr global_stride = 1;
  for (size_t i = 0; i < global_tensor->shape.size(); i++) {
    auto s = global_tensor->shape[global_tensor->shape.size() - i - 1];
    global_strides.insert(global_strides.begin(), global_stride);
    global_stride *= s;
  }

  ICHECK(shared_strides.size() == shared_indices.size())
      << "shared_strides.size() != shared_indices.size()"
      << shared_strides.size() << " " << shared_indices.size();
  PrimExpr shared_offset = 0;
  for (size_t i = 0; i < shared_indices.size(); i++) {
    shared_offset += shared_indices[i] * shared_strides[i];
  }
  PrimExpr global_offset = 0;
  for (size_t i = 0; i < global_indices.size(); i++) {
    global_offset += global_indices[i] * global_strides[i];
  }

  TMADesc desc;
  // Verify copy rank
  desc.rank = global_tensor->shape.size();
  ICHECK(desc.rank >= 1 && desc.rank <= 5) << desc.rank;

  // Verify datatype
  ICHECK(global_tensor->dtype == shared_tensor->dtype)
      << "Copy between buffer " << global_tensor->name << " and "
      << shared_tensor->name << " with different data type "
      << global_tensor->dtype << " and " << shared_tensor->dtype;

  desc.data_type = to_CUtensorMapDataType(global_tensor->dtype);

  // Global Tensor Shape and Stride
  desc.global_addr = global_tensor->data;
  desc.global_shape = ReverseArray(global_tensor->shape);
  Array<PrimExpr> global_coords =
      ReverseArray(global_range.Map([](Range r) { return r->min; }));
  if (!global_tensor->strides.empty()) {
    desc.global_stride = ReverseArray(global_tensor->strides);
  } else {
    // Create stride from shape
    PrimExpr stride = 1;
    desc.global_stride.reserve(desc.rank);
    for (size_t i = 0; i < desc.rank; i++) {
      desc.global_stride.push_back(stride);
      stride *= desc.global_shape[i];
    }
  }
  // The first stride element should be 1
  ICHECK(is_one(desc.global_stride[0])) << desc.global_stride;
  // Make global stride in bytes
  desc.global_stride = desc.global_stride.Map([&](PrimExpr e) {
    return cast(DataType::Int(64), e) * global_tensor->dtype.bytes();
  });
  for (size_t i{1}; i < desc.global_stride.size(); i++) {
    auto stride = desc.global_stride[i].as<IntImmNode>();
    if (stride != nullptr) {
      // otherwise, the stride is symbolic, we need to check in future with
      // assumptions
      if (stride->value % 16 != 0 || stride->value >= (1ULL << 40)) {
        LOG(WARNING) << "TMA bulk copy cannot support a global stride of "
                     << desc.global_stride[i] << ", fallback to normal copy.";
        return LowerNormalCopy(T, analyzer);
      }
    }
  }

  // Smem Box
  // check smem range and global range is legal
  auto s_range_idx = 0;
  for (size_t i = 0; i < global_range.size(); i++) {
    auto g_range = global_range[i];
    if (is_one(g_range->extent)) {
      continue;
    }
    // skip one range if it is 1
    // in case of global range is [128, 64], while shared range is [1, 128, 64]
    // A_shared[0, :, :].
    while (is_one(shared_range[s_range_idx]->extent) &&
           s_range_idx < shared_range.size()) {
      s_range_idx++;
    }
    if (s_range_idx >= shared_range.size()) {
      LOG(FATAL) << "TMA bulk copy cannot support a global range of "
                 << global_range << ", shared_range " << shared_range;
    }
    auto s_range = shared_range[s_range_idx];
    s_range_idx++;

    ICHECK(StructuralEqual()(g_range->extent, s_range->extent))
        << global_tensor->name << "[" << i << "] is illegal, "
        << global_tensor->name << "[" << i << "] = " << g_range->extent << ", "
        << shared_tensor->name << "[" << s_range_idx
        << "] = " << s_range->extent;
  }
  // TODO(lei): find a much smarter way to deduce smem box dim
  // instead of using global_range
  desc.smem_box =
      ReverseArray(global_range.Map([](Range r) { return r->extent; }));

  desc.smem_stride = Array<PrimExpr>(desc.rank, PrimExpr(1));
  // L2 & OOB
  desc.l2_promotion = static_cast<int>(CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  desc.oob_fill = static_cast<int>(CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);

  // Detect smem layout
  // Shared memory swizzling is crucial for TMA performance
  // It determines how data is arranged in shared memory banks to minimize bank
  // conflicts Different swizzle patterns (32B, 64B, 128B) offer different
  // trade-offs between access efficiency and memory usage
  desc.interleave = static_cast<int>(CU_TENSOR_MAP_INTERLEAVE_NONE);
  Layout shared_layout;
  if (T.layout_map.count(shared_tensor)) {
    shared_layout = T.layout_map.at(shared_tensor);
    ICHECK(T.buffer_remap.count(shared_tensor))
        << "shared_tensor: " << shared_tensor->name
        << " not found in buffer_remap";
    shared_tensor = T.buffer_remap.at(shared_tensor);
  }
  if (!shared_layout.defined()) {
    desc.swizzle = static_cast<int>(CU_TENSOR_MAP_SWIZZLE_NONE);
  } else if (StructuralEqual()(shared_layout, linear_layout)) {
    desc.swizzle = static_cast<int>(CU_TENSOR_MAP_SWIZZLE_NONE);
  } else {
    ICHECK(shared_layout->InputDim() == 2) << "Cannot detect TMA layout.";
    auto stride = as_const_int(shared_layout->InputShape()[0]);
    auto continuous = as_const_int(shared_layout->InputShape()[1]);
    ICHECK(stride != nullptr && continuous != nullptr);
    // We also need to check if the shape satisfies the following doc:
    // https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html#group__CUDA__TENSOR__MEMORY_1ga7c7d2aaac9e49294304e755e6f341d7
    if (StructuralEqual()(shared_layout, makeQuarterBankSwizzleLayout(
                                             *stride, *continuous,
                                             shared_tensor->dtype.bits()))) {
      desc.swizzle = static_cast<int>(CU_TENSOR_MAP_SWIZZLE_32B);
    } else if (StructuralEqual()(
                   shared_layout,
                   makeHalfBankSwizzleLayout(*stride, *continuous,
                                             shared_tensor->dtype.bits()))) {
      desc.swizzle = static_cast<int>(CU_TENSOR_MAP_SWIZZLE_64B);
    } else if (StructuralEqual()(
                   shared_layout,
                   makeFullBankSwizzleLayout(*stride, *continuous,
                                             shared_tensor->dtype.bits()))) {
      desc.swizzle = static_cast<int>(CU_TENSOR_MAP_SWIZZLE_128B);
    } else if (StructuralEqual()(
                   shared_layout,
                   makeGemmABLayoutPadded(*stride, *continuous,
                                          shared_tensor->dtype.bits()))) {
      LOG(WARNING) << "Bulk copy cannot support a padded layout for src: "
                   << src->name << ", dst: " << dst->name
                   << ", fallback to normal copy";
      return LowerNormalCopy(T, analyzer);
    } else {
      LOG(WARNING) << "Came across unsupported swizzle layout for src: "
                   << src->name << ", dst: " << dst->name
                   << ", fallback to normal copy";
      return LowerNormalCopy(T, analyzer);
    }
  }

  auto inner_box_dim = as_const_int(desc.smem_box[0]);
  if (inner_box_dim == nullptr) {
    LOG(WARNING) << "inner_box_dim " << desc.smem_box[0]
                 << " can only be a constant integer for TMA bulk copy, "
                    "fallback to normal copy";
    return LowerNormalCopy(T, analyzer);
  }
  int instruction_dim = *inner_box_dim;
  if (desc.swizzle == static_cast<int>(CU_TENSOR_MAP_SWIZZLE_64B)) {
    instruction_dim = 64 / src->dtype.bytes();
  } else if (desc.swizzle == static_cast<int>(CU_TENSOR_MAP_SWIZZLE_128B)) {
    instruction_dim = 128 / src->dtype.bytes();
  }
  if (instruction_dim > 256) {
    // smem_box dim must be in [0, 256]
    // if is 512, we need to split the copy into two parts
    ICHECK((*inner_box_dim) % 256 == 0)
        << "inner_box_dim: " << *inner_box_dim << " is not divisible by 256";
    instruction_dim = 256;
  }
  ICHECK((*inner_box_dim) % instruction_dim == 0)
      << "inner_box_dim: " << *inner_box_dim
      << " is not divisible by instruction_dim: " << instruction_dim;
  desc.smem_box.Set(0, PrimExpr(instruction_dim));

  int inner_box_dim_ = instruction_dim * shared_tensor->dtype.bytes();

  // Check inner_box_dim_ for each swizzle type in a cleaner way
  struct SwizzleCheck {
    int swizzle;
    int max_dim;
  };
  static const std::vector<SwizzleCheck> swizzle_checks = {
      {static_cast<int>(CU_TENSOR_MAP_SWIZZLE_32B), 32},
      {static_cast<int>(CU_TENSOR_MAP_SWIZZLE_64B), 64},
      {static_cast<int>(CU_TENSOR_MAP_SWIZZLE_128B), 128},
  };
  for (const auto &check : swizzle_checks) {
    if (desc.swizzle == check.swizzle && inner_box_dim_ > check.max_dim) {
      LOG(WARNING) << "TMA bulk copy cannot support a swizzled global layout "
                      "with inner_box_dim_ > "
                   << check.max_dim << ", will be fallback to normal copy";
      return LowerNormalCopy(T, analyzer);
    }
  }

  Call create_descriptor =
      Call(DataType::Handle(), create_tma_descriptor(), desc.EncodeCallArgs());

  Array<PrimExpr> args;
  args.reserve(desc.rank + 4);
  args.push_back(create_descriptor);
  if (is_load)
    args.push_back(0); // mbarrier id placeholder
  auto op = is_load ? tma_load() : tma_store();

  Stmt tma_copy;
  PrimExpr total_elements = 1;
  for (auto e : desc.smem_box)
    total_elements *= e;

  if ((*inner_box_dim) != instruction_dim) {
    Var loop_var("i");
    int loop_extent = (*inner_box_dim) / instruction_dim;

    PrimExpr shared_addr = shared_tensor.access_ptr(
        is_load ? 2 : 1, DataType::Handle(), 1,
        shared_offset + total_elements * loop_var, total_elements);
    args.push_back(shared_addr);
    global_coords.Set(0, global_coords[0] + instruction_dim * loop_var);
    for (auto coord : global_coords)
      args.push_back(coord);
    int need_reduce = 0;
    if (!is_load)
      args.push_back(need_reduce);
    args.push_back(GetEvictionPolicy());
    tma_copy = For(loop_var, 0, loop_extent, ForKind::kUnrolled,
                   Evaluate(Call(DataType::Handle(), op, args)));
  } else {
    PrimExpr shared_addr = shared_tensor.access_ptr(
        is_load ? 2 : 1, DataType::Handle(), 1, shared_offset, total_elements);
    args.push_back(shared_addr);
    for (auto coord : global_coords)
      args.push_back(coord);
    int need_reduce = 0;
    if (!is_load)
      args.push_back(need_reduce);
    args.push_back(GetEvictionPolicy());
    tma_copy = Evaluate(Call(DataType::Handle(), op, args));
  }
  tma_copy = IfThenElse(EQ(T.thread_var, T.thread_bounds->min), tma_copy);

  return tma_copy;
}

Stmt CopyNode::LowerBulkCopy1D(const LowerArgs &T, arith::Analyzer *analyzer,
                               CopyInst copy_inst) const {
  ICHECK(copy_inst == CopyInst::kBulkLoad1D ||
         copy_inst == CopyInst::kBulkStore1D);

  // Add 1D TMA copy when the global and shared memory is contiguous
  // Check if shared_tensor->name is present in T.buffer_var_gemm
  // (Array<PrimExpr>) to avoid use 1D TMA copy for swizzled layout
  bool is_load = copy_inst == CopyInst::kBulkLoad1D;
  auto shared_range = is_load ? dst_range : src_range;
  auto global_range = is_load ? src_range : dst_range;
  auto shared_tensor = is_load ? dst : src;
  auto global_tensor = is_load ? src : dst;

  PrimExpr shared_elements = 1;
  for (size_t i = 0; i < shared_range.size(); i++) {
    shared_elements *= shared_range[i]->extent;
  }

  std::vector<PrimExpr> shared_strides;
  PrimExpr shared_stride = 1;
  for (size_t i = 0; i < shared_tensor->shape.size(); i++) {
    auto s = shared_tensor->shape[shared_tensor->shape.size() - i - 1];
    shared_strides.insert(shared_strides.begin(), shared_stride);
    shared_stride *= s;
  }

  Array<PrimExpr> shared_indices;
  for (auto r : shared_range)
    shared_indices.push_back(r->min);

  Array<PrimExpr> global_indices;
  for (auto r : global_range) {
    global_indices.push_back(r->min);
  }
  std::vector<PrimExpr> global_strides;
  PrimExpr global_stride = 1;
  for (size_t i = 0; i < global_tensor->shape.size(); i++) {
    auto s = global_tensor->shape[global_tensor->shape.size() - i - 1];
    global_strides.insert(global_strides.begin(), global_stride);
    global_stride *= s;
  }

  PrimExpr global_offset = 0;
  for (size_t i = 0; i < global_indices.size(); i++) {
    global_offset += global_indices[i] * global_strides[i];
  }

  PrimExpr shared_offset = 0;
  for (size_t i = 0; i < shared_indices.size(); i++) {
    shared_offset += shared_indices[i] * shared_strides[i];
  }

  PrimExpr elements = analyzer->Simplify(shared_elements);
  PrimExpr shared_addr = shared_tensor.access_ptr(
      is_load ? 2 : 1, DataType::Handle(), 1, shared_offset, elements);
  PrimExpr global_addr = global_tensor.access_ptr(
      is_load ? 1 : 2, DataType::Handle(), 1, global_offset, elements);
  Stmt tma_copy;
  if (is_load) {
    // the zero is a placeholder for mbarrier ids
    tma_copy = Evaluate(
        Call(DataType::Handle(), tma_load(),
             {shared_addr, global_addr, 0,
              elements * shared_tensor->dtype.bytes(), GetEvictionPolicy()}));
  } else {
    int need_reduce = 0;
    tma_copy = Evaluate(
        Call(DataType::Handle(), tma_store(),
             {global_addr, shared_addr, elements * shared_tensor->dtype.bytes(),
              need_reduce, GetEvictionPolicy()}));
  }
  tma_copy = IfThenElse(EQ(T.thread_var, T.thread_bounds->min), tma_copy);
  return tma_copy;
}
// Encodes the TMA descriptor into an array of PrimExpr for
// create_tma_descriptor().
Array<PrimExpr> TMADesc::EncodeCallArgs() const {
  Array<PrimExpr> args;
  args.reserve(rank * 4 + 7);

  args.push_back(data_type);
  args.push_back(static_cast<int>(rank));
  args.push_back(global_addr);
  for (auto e : global_shape)
    args.push_back(e);
  for (auto e : global_stride)
    args.push_back(e);
  for (auto e : smem_box)
    args.push_back(e);
  for (auto e : smem_stride)
    args.push_back(e);
  args.push_back(interleave);
  args.push_back(swizzle);
  args.push_back(l2_promotion);
  args.push_back(oob_fill);

  return args;
}

// Constructs a Conv2DIm2ColOp node from call arguments.
// args: src, dst, nhw_step, c_step, kernel, stride, dilation, padding,
// eviction_policy
Conv2DIm2ColOp::Conv2DIm2ColOp(Array<PrimExpr> args,
                               Map<String, ObjectRef> annotations) {
  ObjectPtr<Conv2DIm2ColOpNode> node =
      tvm::ffi::make_object<Conv2DIm2ColOpNode>();
  node->srcRegion_ = NormalizeToBufferRegion(args[0]);
  node->dstRegion_ = NormalizeToBufferRegion(args[1]);
  node->src_ = node->srcRegion_->buffer;
  node->dst_ = node->dstRegion_->buffer;
  node->nhw_step_ = args[2];
  node->c_step_ = args[3];
  node->kernel_ = args[4].as<IntImm>().value()->value;
  node->stride_ = args[5].as<IntImm>().value()->value;
  node->dilation_ = args[6].as<IntImm>().value()->value;
  node->padding_ = args[7].as<IntImm>().value()->value;
  node->eviction_policy_ = args[8].as<IntImm>().value()->value;
  data_ = std::move(node);
}

// Creates a shallow copy of this Conv2DIm2ColOpNode.
TileOperator Conv2DIm2ColOpNode::Clone() const {
  auto op = tvm::ffi::make_object<Conv2DIm2ColOpNode>(*this);
  return Conv2DIm2ColOp(op);
}

// Lowers Conv2D im2col into a TMA-backed PTX sequence for Hopper.
Stmt Conv2DIm2ColOpNode::Lower(const LowerArgs &T,
                               arith::Analyzer *analyzer) const {
  ICHECK(TargetIsHopper(T.target));
  ICHECK(src_.scope() == "global" &&
         (dst_.scope() == "shared.dyn" || dst_.scope() == "shared"));
  ICHECK(src_->shape.size() == 4);
  ICHECK(dst_->shape.size() == 2);
  ICHECK(src_->dtype == dst_->dtype);
  Layout shared_layout;
  if (T.layout_map.count(dst_)) {
    shared_layout = T.layout_map[dst_];
  }

  TMAIm2ColDesc desc;
  desc.rank = src_->shape.size();
  desc.data_type = to_CUtensorMapDataType(src_->dtype);
  desc.global_addr = src_->data;
  desc.global_shape = ReverseArray(src_->shape);

  if (!src_->strides.empty()) {
    desc.global_stride = ReverseArray(src_->strides);
  } else {
    // Create stride from shape
    PrimExpr stride = 1;
    desc.global_stride.reserve(desc.rank);
    for (size_t i = 0; i < desc.rank; i++) {
      desc.global_stride.push_back(stride);
      stride *= desc.global_shape[i];
    }
  }
  // The first stride element should be 1
  ICHECK(is_one(desc.global_stride[0])) << desc.global_stride;
  // Make global stride in bytes
  desc.global_stride = desc.global_stride.Map([&](PrimExpr e) {
    return cast(DataType::Int(64), e) * src_->dtype.bytes();
  });
  desc.elem_stride = {1, stride_, stride_, 1};
  desc.lower_corner = {-padding_, -padding_};
  desc.upper_corner = {-padding_, -padding_};
  desc.smem_box_pixel = Downcast<IntImm>(dst_->shape[0])->value;
  desc.smem_box_channel = Downcast<IntImm>(dst_->shape[1])->value;
  desc.l2_promotion = static_cast<int>(CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
  desc.oob_fill = static_cast<int>(CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  desc.interleave = static_cast<int>(CU_TENSOR_MAP_INTERLEAVE_NONE);
  if (!shared_layout.defined()) {
    desc.swizzle = static_cast<int>(CU_TENSOR_MAP_SWIZZLE_NONE);
  } else {
    ICHECK(shared_layout->InputDim() == 2) << "Cannot detect TMA layout.";
    auto stride = as_const_int(shared_layout->InputShape()[0]);
    auto continuous = as_const_int(shared_layout->InputShape()[1]);
    ICHECK(stride != nullptr && continuous != nullptr);

    if (StructuralEqual()(shared_layout,
                          makeQuarterBankSwizzleLayout(*stride, *continuous,
                                                       dst_->dtype.bits()))) {
      desc.swizzle = static_cast<int>(CU_TENSOR_MAP_SWIZZLE_32B);
    } else if (StructuralEqual()(shared_layout, makeHalfBankSwizzleLayout(
                                                    *stride, *continuous,
                                                    dst_->dtype.bits()))) {
      desc.swizzle = static_cast<int>(CU_TENSOR_MAP_SWIZZLE_64B);
    } else if (StructuralEqual()(shared_layout, makeFullBankSwizzleLayout(
                                                    *stride, *continuous,
                                                    dst_->dtype.bits()))) {
      desc.swizzle = static_cast<int>(CU_TENSOR_MAP_SWIZZLE_128B);
    } else {
      LOG(FATAL) << "Cannot detect TMA layout.";
    }
  }

  Call create_desc = Call(DataType::Handle(), create_tma_im2col_descriptor(),
                          desc.EncodeCallArgs());

  Array<PrimExpr> global_coords; // c, w, h, n
  Array<PrimExpr> image_offset;  // w, h
  global_coords.reserve(desc.rank);

  ICHECK(analyzer->CanProveEqual(
      FloorMod(desc.global_shape[0], desc.smem_box_channel), 0))
      << "Currently can only support divisible channel case";

  global_coords.push_back(
      FloorMod(c_step_ * desc.smem_box_channel, desc.global_shape[0]));
  image_offset.push_back(
      dilation_ *
      FloorMod(FloorDiv(c_step_ * desc.smem_box_channel, desc.global_shape[0]),
               kernel_));
  image_offset.push_back(dilation_ * FloorDiv(c_step_ * desc.smem_box_channel,
                                              desc.global_shape[0] * kernel_));

  PrimExpr h_dim =
      FloorDiv(src_->shape[1] + 2 * padding_ - (kernel_ - 1) * dilation_ - 1,
               stride_) +
      1;
  PrimExpr w_dim =
      FloorDiv(src_->shape[2] + 2 * padding_ - (kernel_ - 1) * dilation_ - 1,
               stride_) +
      1;
  global_coords.push_back(
      stride_ * FloorMod(nhw_step_ * desc.smem_box_pixel, w_dim) - padding_);
  global_coords.push_back(
      stride_ *
          FloorMod(FloorDiv(nhw_step_ * desc.smem_box_pixel, w_dim), h_dim) -
      padding_);
  global_coords.push_back(
      FloorDiv(nhw_step_ * desc.smem_box_pixel, w_dim * h_dim));

  Array<PrimExpr> args;
  args.reserve(desc.rank * 2 + 2);
  args.push_back(create_desc);
  args.push_back(0); // mbar placeholder
  auto dst_buffer = T.buffer_remap.count(dst_) ? T.buffer_remap[dst_] : dst_;
  auto shared_addr = dst_buffer.access_ptr(2);
  args.push_back(shared_addr);
  for (auto coord : global_coords)
    args.push_back(coord);
  for (auto offset : image_offset)
    args.push_back(offset);
  args.push_back(this->eviction_policy_);
  Stmt tma_copy =
      IfThenElse(EQ(T.thread_var, T.thread_bounds->min),
                 Evaluate(Call(DataType::Handle(), tma_load_im2col(), args)));
  return tma_copy;
}

// Encodes the TMA im2col descriptor for create_tma_im2col_descriptor().
Array<PrimExpr> TMAIm2ColDesc::EncodeCallArgs() const {
  Array<PrimExpr> args;
  args.reserve(rank * 5 + 5);

  args.push_back(data_type);
  args.push_back(static_cast<int>(rank));
  args.push_back(global_addr);
  for (auto e : global_shape)
    args.push_back(e);
  for (auto e : global_stride)
    args.push_back(e);
  for (auto e : elem_stride)
    args.push_back(e);
  for (auto e : lower_corner)
    args.push_back(e);
  for (auto e : upper_corner)
    args.push_back(e);
  args.push_back(smem_box_pixel);
  args.push_back(smem_box_channel);
  args.push_back(interleave);
  args.push_back(swizzle);
  args.push_back(l2_promotion);
  args.push_back(oob_fill);

  return args;
}

void CopyNode::CollectFragmentLayouts(const PrimExpr &expr,
                                      const Map<Var, PrimExpr> &let_var_to_expr,
                                      const LayoutMap &existing_layouts,
                                      PrimExpr thread_extent,
                                      Range thread_bounds,
                                      Map<Buffer, Layout> &result_map) const {
  PostOrderVisit(expr, [&](const ObjectRef &node) {
    if (auto bl = node.as<BufferLoadNode>()) {
      if (IsFragmentBuffer(bl->buffer) && !existing_layouts.count(bl->buffer) &&
          !result_map.count(bl->buffer)) {
        auto f = Fragment::FullyReplicated(bl->buffer->shape, thread_extent);
        result_map.Set(bl->buffer, f->BindThreadRange(thread_bounds));
      }
    } else if (auto var_node = node.as<VarNode>()) {
      auto var = tvm::ffi::GetRef<Var>(var_node);
      if (let_var_to_expr.count(var)) {
        CollectFragmentLayouts(let_var_to_expr[var], let_var_to_expr,
                               existing_layouts, thread_extent, thread_bounds,
                               result_map);
      }
    }
  });
}

// Register the Copy operation with TVM's TIR system
// This makes the copy operation available for use in TVM programs
// - Takes 5 inputs: src_buffer, dst_buffer, coalesced_width, disable_tma,
// eviction_policy
// - Marked as opaque since it has side effects (memory writes)
TIR_REGISTER_TL_TILE_OP(Copy, copy)
    .set_num_inputs(5)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

// Layout inference hook - returns empty map (no layout suggestions).
LayoutMap Conv2DIm2ColOpNode::InferLayout(const LayoutInferArgs &T,
                                          InferLevel level) const {
  return {};
}

// Register the Conv2DIm2Col operation with TVM's TIR system
// This operation performs im2col transformation for 2D convolutions using TMA
// - Takes 9 inputs: src_buffer, dst_buffer, nhw_step, c_step, kernel, stride,
// dilation, padding, eviction_policy
// - Marked as opaque since it has side effects (memory writes)
TIR_REGISTER_TL_TILE_OP(Conv2DIm2ColOp, c2d_im2col)
    .set_num_inputs(9)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_FFI_STATIC_INIT_BLOCK() {
  CopyNode::RegisterReflection();
  Conv2DIm2ColOpNode::RegisterReflection();
}
} // namespace tl
} // namespace tvm
