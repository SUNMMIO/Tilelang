#include "mx_pipeline.h"

#include "../../layout/cute_layout.h"
#include "../../op/region.h"
#include "../../op/utils.h"
#include "../../target/sunmmio_utils.h"
#include "../common/attr.h"
#include <tvm/arith/analyzer.h>
#include <tvm/arith/int_set.h>
#include <tvm/tir/analysis.h>

#include <algorithm>
#include <array>
#include <functional>
#include <unordered_set>

namespace tvm::tl {
using namespace tir;

namespace {

using LayoutMap = ffi::Map<Buffer, Layout>;
using FieldMasks = ffi::Map<Buffer, Integer>;

Buffer CloneBuffer(const Buffer &original) {
  Buffer result = original;
  auto *node = result.CopyOnWrite();
  node->name = original->name + "_mx_slot1";
  node->data = original->data.copy_with_suffix("_mx_slot1");
  return result;
}

Call BindMXField(Call binding, const Buffer &parent, const Var &declaration) {
  auto *node = binding.CopyOnWrite();
  node->args.Set(0, parent->data);
  node->annotations.Set(kMXParent, parent);
  node->annotations.Set(kMXDeclaration, declaration);
  return binding;
}

void AddLayouts(LayoutMap *layouts,
                const std::unordered_map<const VarNode *, Buffer> &peers) {
  LayoutMap original = *layouts;
  for (const auto &[buffer, layout] : original) {
    auto peer = peers.find(buffer->data.get());
    if (peer != peers.end())
      layouts->Set(peer->second, layout);
  }
}

class MXBindingPlacement : public StmtExprMutator {
public:
  MXBindingPlacement(const Stmt &body,
                     std::unordered_set<const VarNode *> roots,
                     std::unordered_map<const VarNode *, Buffer> peers = {})
      : views_(CollectMXViews(body)), roots_(std::move(roots)),
        peers_(std::move(peers)) {
    PostOrderVisit(body, [&](const ObjectRef &obj) {
      const auto *decl = obj.as<DeclBufferNode>();
      if (!decl)
        return;
      auto view = views_.find(decl->buffer->data.get());
      if (view == views_.end())
        return;
      const VarNode *root = view->second.parent->data.get();
      if (!roots_.count(root))
        return;
      fields_[root][view->second.field] = decl->buffer;
    });
  }

private:
  Stmt VisitStmt_(const LetStmtNode *op) final {
    auto view = views_.find(op->var.get());
    if (view != views_.end() && roots_.count(view->second.parent->data.get()))
      return VisitStmt(op->body);
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const DeclBufferNode *op) final {
    auto view = views_.find(op->buffer->data.get());
    if (view != views_.end() && roots_.count(view->second.parent->data.get()))
      return VisitStmt(op->body);
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == "tl.assume") {
      if (auto condition = op->node.as<PrimExpr>();
          condition && is_one(condition.value()))
        return VisitStmt(op->body);
    }
    return StmtExprMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const BlockNode *op) final {
    Block block = Downcast<Block>(StmtExprMutator::VisitStmt_(op));
    auto *node = block.CopyOnWrite();
    if (auto layout_map = node->annotations.Get(attr::kLayoutMap)) {
      LayoutMap layouts = Downcast<LayoutMap>(layout_map.value());
      AddLayouts(&layouts, peers_);
      node->annotations.Set(attr::kLayoutMap, layouts);
    }
    Array<Buffer> allocations = node->alloc_buffers;
    for (const Buffer &owner : op->alloc_buffers) {
      auto fields = fields_.find(owner->data.get());
      if (fields == fields_.end())
        continue;
      auto peer = peers_.find(owner->data.get());
      if (peer != peers_.end()) {
        allocations.push_back(peer->second);
        Var declaration("mx_view_slot1_declaration", DataType::Int(32));
        for (const Buffer &field : fields->second) {
          if (!field.defined())
            continue;
          Buffer new_field = peers_.at(field->data.get());
          const Call &binding = views_.at(field->data.get()).binding;
          node->body = LetStmt(new_field->data,
                               BindMXField(binding, peer->second, declaration),
                               DeclBuffer(new_field, node->body));
        }
      }
      for (const Buffer &field : fields->second) {
        if (!field.defined())
          continue;
        node->body = LetStmt(field->data, views_.at(field->data.get()).binding,
                             DeclBuffer(field, node->body));
      }
    }
    node->alloc_buffers = std::move(allocations);
    return block;
  }

  MXViewMap views_;
  std::unordered_set<const VarNode *> roots_;
  std::unordered_map<const VarNode *, std::array<Buffer, 2>> fields_;
  std::unordered_map<const VarNode *, Buffer> peers_;
};

using Rect = std::array<int64_t, 4>;

std::optional<Rect> AccessBounds(const BufferRegion &region,
                                 const Map<Var, Range> &domains,
                                 const PrimExpr &predicate, bool write) {
  arith::Analyzer analyzer;
  Optional<Array<arith::IntSet>> bounds;
  if (write) {
    // Iter-map bounds only constrain axes in this command. A guard on
    // the pipeline iteration (or another external value) can skip it entirely.
    PrimExpr guard = analyzer.Simplify(predicate);
    if (SideEffect(guard) > CallEffectKind::kPure ||
        UsesVar(guard, [&](const VarNode *var) {
          return !domains.count(ffi::GetRef<Var>(var));
        }))
      return std::nullopt;
    bounds = arith::EstimateRegionLowerBound(region->region, domains, guard,
                                             &analyzer);
  } else {
    bounds = arith::EstimateRegionUpperBound(region->region, domains, predicate,
                                             &analyzer);
  }
  if (!bounds || bounds.value().size() != 2)
    return std::nullopt;
  Rect rect;
  for (int i = 0; i < 2; ++i) {
    if (!bounds.value()[i].HasLowerBound() ||
        !bounds.value()[i].HasUpperBound())
      return std::nullopt;
    auto min = analyzer.Simplify(bounds.value()[i].min());
    auto end = analyzer.Simplify(bounds.value()[i].max() + 1);
    const auto *lo = min.as<IntImmNode>();
    const auto *hi = end.as<IntImmNode>();
    if (!lo || !hi || hi->value <= lo->value)
      return std::nullopt;
    rect[2 * i] = lo->value;
    rect[2 * i + 1] = hi->value;
  }
  return rect;
}

Rect FullRect(const Buffer &buffer) {
  return {0, Downcast<IntImm>(buffer->shape[0])->value, 0,
          Downcast<IntImm>(buffer->shape[1])->value};
}

bool IsEmpty(const Rect &rect) {
  return rect[0] == rect[1] || rect[2] == rect[3];
}

Rect ReadBounds(const BufferRegion &region, const Map<Var, Range> &domains,
                const PrimExpr &predicate) {
  Rect full = FullRect(region->buffer);
  auto bounds = AccessBounds(region, domains, predicate, /*write=*/false);
  if (!bounds)
    return full;
  for (int axis = 0; axis < 2; ++axis) {
    int lo = 2 * axis;
    int hi = lo + 1;
    (*bounds)[lo] = std::clamp((*bounds)[lo], full[lo], full[hi]);
    (*bounds)[hi] = std::clamp((*bounds)[hi], full[lo], full[hi]);
  }
  return *bounds;
}

bool Covers(const Rect &region, const std::vector<Rect> &rects) {
  std::vector<int64_t> rows{region[0], region[1]};
  for (const auto &rect : rects) {
    rows.push_back(std::clamp(rect[0], region[0], region[1]));
    rows.push_back(std::clamp(rect[1], region[0], region[1]));
  }
  std::sort(rows.begin(), rows.end());
  rows.erase(std::unique(rows.begin(), rows.end()), rows.end());
  for (size_t i = 1; i < rows.size(); ++i) {
    std::vector<std::pair<int64_t, int64_t>> columns;
    for (const auto &rect : rects) {
      if (rect[0] <= rows[i - 1] && rows[i] <= rect[1])
        columns.emplace_back(rect[2], rect[3]);
    }
    std::sort(columns.begin(), columns.end());
    int64_t end = region[2];
    for (const auto &[lo, hi] : columns) {
      if (lo > end)
        break;
      end = std::max(end, hi);
    }
    if (end < region[3])
      return false;
  }
  return true;
}

void AddMXZZScaleRegions(const Rect &parent_region, const Layout &layout,
                         bool write, std::vector<Rect> *rectangles) {
  constexpr int64_t kBlock = 32;
  const auto *cute = layout.as<CuteLayoutNode>();
  if (!cute)
    return;
  auto shape = cute->GetCoveredShape();
  const auto *height = shape[0].as<IntImmNode>();
  const auto *width = shape[1].as<IntImmNode>();
  if (!height || !width || width->value % kBlock != 0)
    return;
  const int64_t blocks_per_row = width->value / kBlock;
  const int64_t col_begin =
      (std::max<int64_t>(0, parent_region[2]) + (write ? kBlock - 1 : 0)) /
      kBlock;
  const int64_t col_end = std::min(
      blocks_per_row, (parent_region[3] + (write ? 0 : kBlock - 1)) / kBlock);
  if (col_begin >= col_end)
    return;
  // MXZZ scale rows follow the row-major order of the parent blocks.
  // A write proves coverage only for complete blocks. A read may use the
  // scales of any block that intersects its region.
  const int64_t row_begin =
      (std::max<int64_t>(0, parent_region[0]) + (write ? kBlock - 1 : 0)) /
      kBlock;
  const int64_t row_end =
      std::min(height->value, parent_region[1] + (write ? 0 : kBlock - 1)) /
      kBlock;
  for (int64_t row = row_begin; row < row_end; ++row) {
    int64_t base = row * blocks_per_row;
    rectangles->push_back({base + col_begin, base + col_end, 0, kBlock});
  }
}

std::array<int, 2> MXFieldTileShape(const Buffer &field, const Target &target) {
  const auto config = GetSunmmioTileProcessorConfig(target);
  if (field->dtype.is_float8_e8m0fnu())
    return {1, GetSunmmioRsramAlignmentElems(config.rsram_align_bytes,
                                             field->dtype)};
  return {config.block_height, config.block_width};
}

Rect RoundToMXFieldTiles(Rect rect, const Buffer &field, const Target &target) {
  auto tiles = MXFieldTileShape(field, target);
  Rect full = FullRect(field);
  for (int axis = 0; axis < 2; ++axis) {
    int lo = 2 * axis;
    int hi = lo + 1;
    rect[lo] = rect[lo] / tiles[axis] * tiles[axis];
    rect[hi] = std::min(full[hi], (rect[hi] + tiles[axis] - 1) / tiles[axis] *
                                      tiles[axis]);
  }
  return rect;
}

BufferRegion ToBufferRegion(const Buffer &field, const Rect &rect) {
  return BufferRegion(
      field,
      {Range::FromMinExtent(Integer(rect[0]), Integer(rect[1] - rect[0])),
       Range::FromMinExtent(Integer(rect[2]), Integer(rect[3] - rect[2]))});
}

// Inspect actual operations. A RegionOp's BufferLoad transports the region
// and is not itself a read. Guarded writes contribute only their proven area.
class MXAccessVisitor : public StmtExprVisitor {
public:
  using Callback =
      std::function<void(const BufferRegion &, bool, const Map<Var, Range> &,
                         const Map<Var, Integer> &, const PrimExpr &)>;
  explicit MXAccessVisitor(Callback callback, const ForNode *skip = nullptr,
                           bool only_after_skip = false)
      : callback_(std::move(callback)), skip_(skip),
        only_after_skip_(only_after_skip) {}

private:
  void Record(const BufferRegion &region, bool write,
              const PrimExpr &predicate) {
    if (!only_after_skip_ || past_skipped_loop_)
      callback_(region, write, domains_, interior_axes_, predicate);
  }

  void RevisitRepeatingLoop(const Stmt &stmt, bool already_after) {
    if (only_after_skip_ && !already_after && past_skipped_loop_) {
      // Reads before the target loop can observe its final value on a later
      // iteration of an enclosing loop.
      MXAccessVisitor repeat(callback_, skip_);
      repeat(stmt);
    }
  }

  void VisitStmt_(const ForNode *op) final {
    if (op == skip_) {
      past_skipped_loop_ = true;
      return;
    }
    bool already_after = past_skipped_loop_;
    domains_.Set(op->loop_var, Range::FromMinExtent(op->min, op->extent));
    if (auto axis = op->annotations.Get(attr::tile_interior_axis))
      interior_axes_.Set(op->loop_var, Downcast<Integer>(axis.value()));
    StmtExprVisitor::VisitStmt_(op);
    domains_.erase(op->loop_var);
    interior_axes_.erase(op->loop_var);
    if (only_after_skip_ && !already_after && past_skipped_loop_) {
      arith::Analyzer analyzer;
      if (!analyzer.CanProve(op->extent <= 1))
        RevisitRepeatingLoop(ffi::GetRef<Stmt>(op), already_after);
    }
  }

  void VisitStmt_(const WhileNode *op) final {
    bool already_after = past_skipped_loop_;
    StmtExprVisitor::VisitStmt_(op);
    RevisitRepeatingLoop(ffi::GetRef<Stmt>(op), already_after);
  }

  void VisitStmt_(const LetStmtNode *op) final {
    if (!IsMXFieldHandle(op->value))
      VisitExpr(op->value);
    VisitStmt(op->body);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    VisitExpr(op->condition);
    PrimExpr outer = predicate_;
    bool already_after = past_skipped_loop_;
    predicate_ = outer && op->condition;
    VisitStmt(op->then_case);
    if (op->else_case) {
      bool after_then = past_skipped_loop_;
      past_skipped_loop_ = already_after;
      predicate_ = outer && !op->condition;
      VisitStmt(op->else_case.value());
      past_skipped_loop_ |= after_then;
    }
    predicate_ = outer;
  }

  void VisitStmt_(const BlockRealizeNode *op) final {
    PrimExpr outer = predicate_;
    predicate_ = outer && op->predicate;
    StmtExprVisitor::VisitStmt_(op);
    predicate_ = outer;
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    StmtExprVisitor::VisitStmt_(op);
    Array<Range> ranges;
    for (const PrimExpr &index : op->indices)
      ranges.push_back(Range::FromMinExtent(index, 1));
    PrimExpr guard = predicate_;
    if (op->predicate) {
      VisitExpr(op->predicate.value());
      guard = guard && op->predicate.value();
    }
    Record(BufferRegion(op->buffer, ranges), true, guard);
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    StmtExprVisitor::VisitExpr_(op);
    if (op->predicate)
      VisitExpr(op->predicate.value());
    Array<Range> ranges;
    for (const PrimExpr &index : op->indices)
      ranges.push_back(Range::FromMinExtent(index, 1));
    PrimExpr guard =
        op->predicate ? predicate_ && op->predicate.value() : predicate_;
    Record(BufferRegion(op->buffer, ranges), false, guard);
  }

  void VisitExpr_(const CallNode *op) final {
    if (!op->op.same_as(RegionOp::Get())) {
      StmtExprVisitor::VisitExpr_(op);
      return;
    }
    RegionOp region(op->args);
    BufferRegion access(region->GetBuffer(), region->GetRanges());
    for (const Range &range : access->region) {
      VisitExpr(range->min);
      VisitExpr(range->extent);
    }
    const int mask = region->GetAccessMask();
    if (mask & 1)
      Record(access, false, predicate_);
    if (mask & 2)
      Record(access, true, predicate_);
  }

  Callback callback_;
  const ForNode *skip_;
  bool only_after_skip_;
  bool past_skipped_loop_{false};
  Map<Var, Range> domains_;
  Map<Var, Integer> interior_axes_;
  PrimExpr predicate_{Bool(true)};
};

bool HasPipelinedLoop(const ObjectRef &obj) {
  const auto *loop = obj.as<ForNode>();
  if (!loop)
    return false;
  auto stages = loop->annotations.Get("num_stages");
  return stages && Downcast<IntImm>(stages.value())->value > 0;
}

} // namespace

PrimFunc PrepareMXPipelineBindings(PrimFunc func) {
  auto views = CollectMXViews(func->body);
  if (views.empty())
    return func;
  std::unordered_set<const VarNode *> roots;
  std::unordered_set<const VarNode *> deferred;
  PostOrderVisit(func->body, [&](const ObjectRef &obj) {
    if (!HasPipelinedLoop(obj))
      return;
    const auto *loop = obj.as<ForNode>();
    PostOrderVisit(loop->body, [&](const ObjectRef &node) {
      if (const auto *binding = node.as<LetStmtNode>()) {
        auto view = views.find(binding->var.get());
        if (view != views.end())
          roots.insert(view->second.parent->data.get());
      }
      if (const auto *block = node.as<BlockNode>()) {
        for (const Buffer &allocation : block->alloc_buffers)
          deferred.insert(allocation->data.get());
      }
    });
  });
  for (const auto *root : deferred)
    roots.erase(root);
  MXBindingPlacement place(func->body, std::move(roots));
  func.CopyOnWrite()->body = place(func->body);
  return func;
}

MXPipelineAccesses::MXPipelineAccesses(const PrimFunc &func)
    : body_(func->body), target_(func->GetAttr<Target>(tvm::attr::kTarget)),
      views_(CollectMXViews(body_)) {
  PostOrderVisit(body_, [&](const ObjectRef &obj) {
    const auto *decl = obj.as<DeclBufferNode>();
    if (!decl)
      return;
    auto it = views_.find(decl->buffer->data.get());
    if (it == views_.end())
      return;
    const auto &view = it->second;
    auto [index, inserted] =
        parent_index_.emplace(view.parent->data.get(), parents_.size());
    if (inserted)
      parents_.push_back({view.parent, {}});
    parents_[index->second].fields[view.field] = decl->buffer;
  });
}

std::vector<BufferRegion>
MXPipelineAccesses::Project(const BufferRegion &region) const {
  if (IsField(region->buffer)) {
    auto &view = views_.at(region->buffer->data.get());
    const Parent &parent = parents_[parent_index_.at(view.parent->data.get())];
    return {BufferRegion::FullRegion(parent.fields[view.field])};
  }
  auto index = parent_index_.find(region->buffer->data.get());
  if (index == parent_index_.end())
    return {region};
  std::vector<BufferRegion> projected;
  for (const Buffer &field : parents_[index->second].fields) {
    if (field.defined())
      projected.push_back(BufferRegion::FullRegion(field));
  }
  return projected;
}

bool MXPipelineAccesses::Owns(const Buffer &buffer) const {
  return parent_index_.count(MXStorageRoot(buffer, views_).get()) != 0;
}

std::vector<MXPipelineAccesses::Access>
MXPipelineAccesses::Collect(const Stmt &stmt) const {
  std::vector<Access> result;
  if (parents_.empty())
    return result;
  std::unordered_set<const BufferNode *> reads, writes;
  MXAccessVisitor access([&](const BufferRegion &region, bool write,
                             const Map<Var, Range> &, const Map<Var, Integer> &,
                             const PrimExpr &) {
    if (!Owns(region->buffer))
      return;
    auto &seen = write ? writes : reads;
    for (const BufferRegion &field : Project(region)) {
      if (seen.insert(field->buffer.get()).second)
        result.push_back({field, write});
    }
  });
  access(stmt);
  return result;
}

bool MXPipelineAccesses::IsField(const Buffer &buffer) const {
  return views_.count(buffer->data.get()) != 0;
}

bool MXPipelineAccesses::Touches(const Stmt &stmt) const {
  return !Collect(stmt).empty();
}

std::vector<MXPipelineAccesses::Lifetime>
MXPipelineAccesses::Analyze(const ForNode *loop) const {
  if (parents_.empty())
    return {};
  struct FieldWrite {
    BufferRegion region;
    Map<Var, Range> domains;
    Map<Var, Integer> interior_axes;
    PrimExpr predicate;
  };
  struct State {
    bool read{false};
    bool written{false};
    bool reads_across_commands{false};
    bool read_before_complete{false};
    std::vector<Rect> rectangles;
    std::vector<Rect> pending;
    std::vector<FieldWrite> local_writes;
  };
  struct ParentState {
    std::array<State, 2> fields;
    std::vector<Rect> rectangles;
    std::vector<Rect> pending;
    bool fully_written{false};
  };
  std::vector<ParentState> states(parents_.size());
  auto describe = [&](const Buffer &buffer) -> std::pair<size_t, int> {
    auto view = views_.find(buffer->data.get());
    auto index = parent_index_.find(MXStorageRoot(buffer, views_).get());
    return {index == parent_index_.end() ? parents_.size() : index->second,
            view == views_.end() ? -1 : view->second.field};
  };
  auto scale_parent_layout = [&](const Buffer &scale) {
    const auto &binding = views_.at(scale->data.get()).binding;
    return Downcast<Layout>(binding->annotations.at(kMXParentLayout));
  };
  auto field_reads = [&](const Parent &parent, int role, int field,
                         const Rect &read) -> std::vector<Rect> {
    if (IsEmpty(read))
      return {};
    if (role >= 0 || field == 0)
      return {read};
    if (read != FullRect(parent.buffer)) {
      std::vector<Rect> mapped;
      AddMXZZScaleRegions(read, scale_parent_layout(parent.fields[field]),
                          /*write=*/false, &mapped);
      if (!mapped.empty())
        return mapped;
    }
    return {FullRect(parent.fields[field])};
  };
  MXAccessVisitor analyze([&](const BufferRegion &region, bool write,
                              const Map<Var, Range> &domains,
                              const Map<Var, Integer> &interior_axes,
                              const PrimExpr &predicate) {
    auto [index, role] = describe(region->buffer);
    if (index == parents_.size())
      return;
    const Parent &parent = parents_[index];
    ParentState &parent_state = states[index];
    if (write && role < 0) {
      for (int field = 0; field < 2; ++field) {
        if (parent.fields[field].defined())
          parent_state.fields[field].written = true;
      }
      if (!parent_state.fully_written) {
        if (auto rect = AccessBounds(region, domains, predicate, true))
          parent_state.pending.push_back(*rect);
      }
      return;
    }
    for (int field = 0; field < 2; ++field) {
      if ((role >= 0 && role != field) || !parent.fields[field].defined())
        continue;
      State &state = parent_state.fields[field];
      if (!write) {
        state.read = true;
        // TileLoopFusion may put elementwise production and consumption in
        // consecutive interior loops of one command. Align the interior
        // axes while keeping the enclosing execution tile fixed.
        arith::Analyzer analyzer;
        bool local =
            role >= 0 &&
            std::any_of(
                state.local_writes.begin(), state.local_writes.end(),
                [&](const FieldWrite &old) {
                  if (old.domains.size() != domains.size())
                    return false;
                  Map<Var, PrimExpr> substitutions;
                  for (const auto &[var, _] : old.domains) {
                    if (domains.count(var))
                      continue;
                    auto axis = old.interior_axes.Get(var);
                    if (!axis)
                      return false;
                    for (const auto &[current, number] : interior_axes) {
                      if (axis.value()->value == number->value)
                        substitutions.Set(var, current);
                    }
                    if (!substitutions.count(var))
                      return false;
                  }
                  for (const auto &[var, dom] : old.domains) {
                    Var current =
                        Downcast<Var>(tir::Substitute(var, substitutions));
                    auto other = domains.Get(current);
                    if (!other ||
                        !analyzer.CanProveEqual(
                            tir::Substitute(dom->min, substitutions),
                            other.value()->min) ||
                        !analyzer.CanProveEqual(
                            tir::Substitute(dom->extent, substitutions),
                            other.value()->extent))
                      return false;
                  }
                  for (size_t axis = 0; axis < region->region.size(); ++axis) {
                    const Range &from = old.region->region[axis];
                    const Range &to = region->region[axis];
                    if (!analyzer.CanProveEqual(
                            tir::Substitute(from->min, substitutions),
                            to->min) ||
                        !analyzer.CanProveEqual(
                            tir::Substitute(from->extent, substitutions),
                            to->extent))
                      return false;
                  }
                  PrimExpr guard =
                      tir::Substitute(old.predicate, substitutions);
                  return StructuralEqual()(guard, predicate) ||
                         analyzer.CanProve(!predicate || guard);
                });
        state.reads_across_commands |= !local;
        if (!local && !parent_state.fully_written &&
            !state.read_before_complete) {
          Rect read = ReadBounds(region, domains, predicate);
          for (const Rect &required : field_reads(parent, role, field, read)) {
            if (!Covers(required, state.rectangles)) {
              state.read_before_complete = true;
              break;
            }
          }
        }
        continue;
      }
      state.written = true;
      state.local_writes.push_back({region, domains, interior_axes, predicate});
      if (auto rect = AccessBounds(region, domains, predicate, true))
        state.pending.push_back(*rect);
    }
  });
  Stmt commands = loop->body;
  while (true) {
    if (const auto *block = commands.as<BlockRealizeNode>()) {
      if (!is_one(block->predicate))
        break;
      commands = block->block->body;
    } else if (const auto *binding = commands.as<LetStmtNode>()) {
      analyze(Evaluate(binding->value));
      commands = binding->body;
    } else {
      break;
    }
  }
  const auto *seq = commands.as<SeqStmtNode>();
  for (const Stmt &command : seq ? seq->seq : Array<Stmt>{commands}) {
    analyze(command);
    for (size_t i = 0; i < states.size(); ++i) {
      ParentState &parent_state = states[i];
      // Parent regions use matrix coordinates. Once preceding commands cover
      // the whole parent, both fields are defined in their own coordinates.
      if (!parent_state.pending.empty()) {
        parent_state.rectangles.insert(parent_state.rectangles.end(),
                                       parent_state.pending.begin(),
                                       parent_state.pending.end());
        parent_state.fully_written =
            Covers(FullRect(parents_[i].buffer), parent_state.rectangles);
        if (!parent_state.fully_written) {
          const auto &fields = parents_[i].fields;
          if (fields[0].defined()) {
            auto &payload = parent_state.fields[0].rectangles;
            payload.insert(payload.end(), parent_state.pending.begin(),
                           parent_state.pending.end());
          }
          if (fields[1].defined()) {
            Layout layout = scale_parent_layout(fields[1]);
            for (const Rect &region : parent_state.pending) {
              AddMXZZScaleRegions(region, layout, /*write=*/true,
                                  &parent_state.fields[1].rectangles);
            }
          }
        }
        parent_state.pending.clear();
      }
      for (State &state : parent_state.fields) {
        state.rectangles.insert(state.rectangles.end(), state.pending.begin(),
                                state.pending.end());
        state.pending.clear();
        state.local_writes.clear();
      }
    }
  }

  std::vector<std::array<std::vector<Rect>, 2>> reads_after_loop(
      parents_.size());
  MXAccessVisitor external(
      [&](const BufferRegion &region, bool write,
          const Map<Var, Range> &domains, const Map<Var, Integer> &,
          const PrimExpr &predicate) {
        if (write)
          return;
        auto [index, role] = describe(region->buffer);
        if (index == parents_.size())
          return;
        const Parent &parent = parents_[index];
        Rect read = ReadBounds(region, domains, predicate);
        for (int field = 0; field < 2; ++field) {
          if ((role < 0 || role == field) && parent.fields[field].defined()) {
            auto &regions = reads_after_loop[index][field];
            for (const Rect &required :
                 field_reads(parent, role, field, read)) {
              if (std::find(regions.begin(), regions.end(), required) ==
                  regions.end())
                regions.push_back(required);
            }
          }
        }
      },
      loop, /*only_after_skip=*/true);
  external(body_);

  std::vector<Lifetime> lifetimes;
  for (size_t i = 0; i < parents_.size(); ++i) {
    const Parent &parent = parents_[i];
    const ParentState &parent_state = states[i];
    int initial = 0;
    bool in_flight = false;
    for (int role = 0; role < 2; ++role) {
      const State &state = parent_state.fields[role];
      if (state.written && state.reads_across_commands)
        in_flight = true;
      if (state.read && !state.written)
        initial |= 1 << role;
    }
    if (!in_flight)
      continue;
    Array<BufferRegion> live_out;
    for (int role = 0; role < 2; ++role) {
      const State &state = parent_state.fields[role];
      if (!state.written)
        continue;
      const Buffer &field = parent.fields[role];
      const char *field_name = role == 0 ? "payload" : "scale";
      ICHECK(!state.read_before_complete)
          << "MX view pipeline for '" << parent.buffer->name
          << "' cannot prove complete " << field_name
          << " writes before a read. Use T.serial if coverage is conditional.";
      std::vector<Rect> copy_regions;
      for (const Rect &read : reads_after_loop[i][role]) {
        // The copy must preserve other lanes in its native RSRAM tiles.
        Rect copy = RoundToMXFieldTiles(read, field, target_.value());
        ICHECK(parent_state.fully_written || Covers(copy, state.rectangles))
            << "MX view pipeline for '" << parent.buffer->name
            << "' cannot prove complete " << field_name
            << " writes for the tiles read after loop exit. Use T.serial if "
               "coverage is conditional.";
        if (std::find(copy_regions.begin(), copy_regions.end(), copy) ==
            copy_regions.end())
          copy_regions.push_back(copy);
      }
      if (Covers(FullRect(field), copy_regions)) {
        live_out.push_back(BufferRegion::FullRegion(field));
      } else {
        for (const Rect &copy : copy_regions)
          live_out.push_back(ToBufferRegion(field, copy));
      }
    }
    lifetimes.push_back({&parent, initial, live_out});
  }
  return lifetimes;
}

Array<Buffer> MXPipelineAccesses::VersionedFields(const ForNode *loop) const {
  Array<Buffer> fields;
  for (const Lifetime &lifetime : Analyze(loop)) {
    for (const Buffer &field : lifetime.parent->fields) {
      if (field.defined())
        fields.push_back(field);
    }
  }
  return fields;
}

void MXPipelineAccesses::Annotate(const ForNode *loop,
                                  Map<String, Any> *annotations) const {
  Array<Buffer> parents;
  FieldMasks initial;
  Array<BufferRegion> live_out;
  for (const Lifetime &lifetime : Analyze(loop)) {
    const Buffer &parent = lifetime.parent->buffer;
    parents.push_back(parent);
    if (lifetime.initial_fields)
      initial.Set(parent, lifetime.initial_fields);
    for (const BufferRegion &region : lifetime.live_out_regions)
      live_out.push_back(region);
  }
  if (parents.empty() && !Touches(loop->body))
    return;
  annotations->Set(kMXPipelineSlots, parents);
  annotations->Set(kMXPipelineInitialFields, initial);
  annotations->Set(kMXPipelineLiveOutRegions, live_out);
}

namespace {

class PipelineStorageRewriter : public StmtExprMutator {
public:
  explicit PipelineStorageRewriter(
      const std::unordered_map<const VarNode *, Buffer> &map)
      : map_(map) {}

private:
  Buffer Remap(const Buffer &buffer) const {
    auto it = map_.find(buffer->data.get());
    return it == map_.end() ? buffer : it->second;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    Var variable = op->loop_var.copy_with_suffix("");
    variables_.Set(op->loop_var, variable);
    For loop = Downcast<For>(StmtExprMutator::VisitStmt_(op));
    variables_.erase(op->loop_var);
    loop.CopyOnWrite()->loop_var = variable;
    return loop;
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    auto var = variables_.Get(ffi::GetRef<Var>(op));
    if (var)
      return var.value();
    auto it = map_.find(op);
    return it == map_.end() ? ffi::GetRef<Var>(op) : it->second->data;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto load = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    auto *node = load.CopyOnWrite();
    node->buffer = Remap(node->buffer);
    if (node->predicate)
      node->predicate = VisitExpr(node->predicate.value());
    return load;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto store = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    auto *node = store.CopyOnWrite();
    node->buffer = Remap(node->buffer);
    if (node->predicate)
      node->predicate = VisitExpr(node->predicate.value());
    return store;
  }

  Stmt VisitStmt_(const BlockNode *op) final {
    auto block = Downcast<Block>(StmtExprMutator::VisitStmt_(op));
    auto *node = block.CopyOnWrite();
    auto remap_region = [&](const BufferRegion &region) {
      auto buffer = Remap(region->buffer);
      return buffer.same_as(region->buffer)
                 ? region
                 : BufferRegion(buffer, region->region);
    };
    node->reads.MutateByApply(remap_region);
    node->writes.MutateByApply(remap_region);
    return block;
  }

  const std::unordered_map<const VarNode *, Buffer> &map_;
  Map<Var, Var> variables_;
};

// This is the same execution/interior loop representation produced for a
// two-dimensional T.Tiles copy. Use the field's native tile carrier and mask
// the logical tail, including scale rows narrower than the E8M0 carrier.
Stmt CopyMXField(const Buffer &src, const Buffer &dst,
                 const Array<Range> &region, const Target &target) {
  auto [rows, cols] = MXFieldTileShape(src, target);
  Var row_tile("mx_copy_row_tile", DataType::Int(32));
  Var col_tile("mx_copy_col_tile", DataType::Int(32));
  Var row_lane("mx_copy_row_lane", DataType::Int(32));
  Var col_lane("mx_copy_col_lane", DataType::Int(32));
  PrimExpr row = row_tile * rows + row_lane;
  PrimExpr col = col_tile * cols + col_lane;
  Array<PrimExpr> indices{region[0]->min + row, region[1]->min + col};
  PrimExpr valid = (row < region[0]->extent) && (col < region[1]->extent);
  auto h = Downcast<IntImm>(region[0]->extent)->value;
  auto w = Downcast<IntImm>(region[1]->extent)->value;
  Optional<PrimExpr> predicate =
      h % rows == 0 && w % cols == 0 ? Optional<PrimExpr>() : valid;
  Stmt body =
      BufferStore(dst, BufferLoad(src, indices, predicate), indices, predicate);
  body = For(col_lane, 0, cols, ForKind::kVectorized, body, {},
             {{attr::tile_interior, Integer(1)},
              {attr::tile_interior_axis, Integer(1)}});
  body = For(row_lane, 0, rows, ForKind::kSerial, body, {},
             {{attr::tile_interior, Integer(1)},
              {attr::tile_interior_axis, Integer(0)}});
  body = For(col_tile, 0, Integer((w + cols - 1) / cols), ForKind::kSerial,
             body, {}, {{attr::tile_execution_axis, Integer(1)}});
  return For(row_tile, 0, Integer((h + rows - 1) / rows), ForKind::kSerial,
             body, {},
             {{attr::kTileDomain,
               Array<PrimExpr>{region[0]->extent, region[1]->extent}},
              {attr::tile_tile_size, Array<Integer>{rows, cols}},
              {attr::tile_execution_domain_axes, Array<Integer>{0, 1}},
              {attr::tile_scope_entry, Integer(1)},
              {attr::tile_execution_axis, Integer(0)}});
}

} // namespace

Stmt RewritePipelineStorage(
    const Stmt &stmt,
    const std::unordered_map<const VarNode *, Buffer> &buffers) {
  return PipelineStorageRewriter(buffers)(stmt);
}

MXPipelineSlots::MXPipelineSlots(const PrimFunc &func)
    : views_(CollectMXViews(func->body)) {
  if (views_.empty())
    return;
  PostOrderVisit(func->body, [&](const ObjectRef &obj) {
    if (const auto *loop = obj.as<ForNode>()) {
      if (auto slots = loop->annotations.Get(kMXPipelineSlots)) {
        for (const Buffer &parent : Downcast<Array<Buffer>>(slots.value())) {
          if (!parents_.count(parent)) {
            Buffer peer = CloneBuffer(parent);
            parents_.Set(parent, peer);
            peers_.emplace(parent->data.get(), peer);
          }
        }
      }
    }
  });
  if (parents_.empty())
    return;
  target_ = func->GetAttr<Target>(tvm::attr::kTarget).value();
  PostOrderVisit(func->body, [&](const ObjectRef &obj) {
    if (const auto *decl = obj.as<DeclBufferNode>()) {
      auto view = views_.find(decl->buffer->data.get());
      if (view != views_.end() &&
          peers_.count(view->second.parent->data.get())) {
        fields_.emplace(decl->buffer->data.get(), decl->buffer);
        peers_.emplace(decl->buffer->data.get(), CloneBuffer(decl->buffer));
      }
    }
  });
}

void MXPipelineSlots::Allocate(PrimFunc *func) const {
  if (parents_.empty())
    return;
  std::unordered_set<const VarNode *> roots;
  for (const auto &[parent, _] : parents_)
    roots.insert(parent->data.get());
  MXBindingPlacement place((*func)->body, std::move(roots), peers_);
  (*func).CopyOnWrite()->body = place((*func)->body);
  if (auto original_layouts = (*func)->GetAttr<LayoutMap>(attr::kLayoutMap)) {
    LayoutMap layouts = original_layouts.value();
    AddLayouts(&layouts, peers_);
    *func = WithAttr(std::move(*func), attr::kLayoutMap, layouts);
  }
}

Stmt MXPipelineSlots::Rewrite(const Stmt &stmt, const ForNode *loop,
                              int slot) const {
  auto allocation = loop->annotations.Get(kMXPipelineSlots);
  if (!allocation)
    return stmt;
  std::unordered_map<const VarNode *, Buffer> mapping;
  auto parents =
      slot == 1 ? Downcast<Array<Buffer>>(allocation.value()) : Array<Buffer>();
  for (const Buffer &parent : parents) {
    mapping.emplace(parent->data.get(), peers_.at(parent->data.get()));
    for (const auto &[var, view] : views_) {
      if (view.parent->data.same_as(parent->data) && peers_.count(var))
        mapping.emplace(var, peers_.at(var));
    }
  }
  return RewritePipelineStorage(stmt, mapping);
}

Stmt MXPipelineSlots::Finish(const Stmt &stmt, const ForNode *loop) const {
  Array<Stmt> result;
  if (auto masks = loop->annotations.Get(kMXPipelineInitialFields)) {
    for (const auto &[parent, fields] : Downcast<FieldMasks>(masks.value())) {
      for (const auto &[var, view] : views_) {
        if (!view.parent->data.same_as(parent->data) ||
            !(fields->value & (1 << view.field)) || !peers_.count(var))
          continue;
        Buffer peer = peers_.at(var);
        const Buffer &original = fields_.at(var);
        result.push_back(CopyMXField(original, peer,
                                     BufferRegion::FullRegion(original)->region,
                                     target_));
      }
    }
  }
  result.push_back(stmt);
  if (auto regions = loop->annotations.Get(kMXPipelineLiveOutRegions)) {
    Array<Stmt> copies;
    for (const BufferRegion &region :
         Downcast<Array<BufferRegion>>(regions.value())) {
      const auto *var = region->buffer->data.get();
      copies.push_back(CopyMXField(peers_.at(var), fields_.at(var),
                                   region->region, target_));
    }
    if (!copies.empty()) {
      PrimExpr even_nonempty =
          (loop->extent > 0) && (floormod(loop->extent, Integer(2)) == 0);
      result.push_back(IfThenElse(even_nonempty, SeqStmt::Flatten(copies)));
    }
  }
  return SeqStmt::Flatten(result);
}

} // namespace tvm::tl
