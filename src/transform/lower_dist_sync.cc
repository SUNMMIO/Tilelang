/*!
 * \file tl/transform/lower_dist_sync.cc
 * \brief Materialize Rank submit synchronization and signal-state updates.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/node/structural_hash.h>
#include <tvm/tir/analysis.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/transform.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../layout/cute_layout.h"
#include "../op/builtin.h"
#include "../op/comm.h"
#include "../op/utils.h"
#include "../target/sunmmio_access_range.h"
#include "../target/sunmmio_cross_iteration_analysis.h"
#include "../tileview/tileview_planner_common.h"
#include "common/sunmmio_call_access.h"
#include "dist_transform_utils.h"

namespace tvm {
namespace tl {

using namespace tir;
using namespace tir::transform;
using namespace dist_transform;

namespace {

using BufferRegions = std::vector<BufferRegion>;

bool SameBufferRegion(const BufferRegion &lhs, const BufferRegion &rhs) {
  return StructuralEqual()(lhs, rhs);
}

void AddUniqueRegion(BufferRegions *regions, const BufferRegion &region) {
  for (const BufferRegion &existing : *regions) {
    if (SameBufferRegion(existing, region)) {
      return;
    }
  }
  regions->push_back(region);
}

BufferRegions CallWriteRegions(const CallNode *call) {
  BufferRegions writes;
  auto add = [&](size_t index) {
    ICHECK_LT(index, call->args.size());
    AddUniqueRegion(&writes, NormalizeToBufferRegion(call->args[index]));
  };
  if (call->op.same_as(dma_copy()) ||
      call->op.same_as(sunmmio_layout_transform()) ||
      call->op.same_as(sunmmio_transpose())) {
    add(1);
  } else if (call->op.same_as(mma_sunmmio())) {
    // LegalizeSunmmioGemm retains the complete output region on both
    // stripes. Protect that region, including the second stripe, as a unit.
    VisitSunmmioMmaWrites(call,
                          [&](size_t index, const PrimExpr &) { add(index); });
  } else if (call->op.same_as(device_lib())) {
    VisitSunmmioDeviceLibWrites(call, add);
  } else if (call->op.same_as(broadcast_())) {
    add(kBroadcastArgDst);
  } else {
    VisitSunmmioTileOperands(call, [&](size_t index, bool write) {
      if (write)
        add(index);
    });
  }
  return writes;
}

// Only specialize serial unit-step loops with a representable IV domain.
std::optional<int64_t> StaticSerialTripCount(const ForNode *loop) {
  if (!loop || loop->kind != ForKind::kSerial || loop->thread_binding ||
      (loop->step && !is_one(loop->step.value())))
    return std::nullopt;
  const auto *start = loop->min.as<IntImmNode>();
  const auto *count = loop->extent.as<IntImmNode>();
  auto dtype = loop->loop_var.dtype();
  if (!start || !count || count->value < 0 || start->dtype != dtype ||
      count->dtype != dtype)
    return std::nullopt;
  auto limit = FiniteWidthInteger::Literal(tvm::max_value(dtype));
  auto end = FiniteWidthInteger::Wide(start->value) + count->value;
  if (!limit || end > *limit || end > INT64_MAX)
    return std::nullopt;
  return count->value;
}

// Partition only the analysis, never the generated loop. All phases share
// the original statement identities so wait requests accumulate at each site.
struct LoopPhase {
  int64_t count;
  std::unordered_map<const IfThenElseNode *, bool> guards;
  const ForNode *loop{nullptr};
  int64_t last_offset{0};
};

struct SourceState {
  // Bits identify dimensions whose symbolic address still holds at the
  // current program point. Other dimensions retain their numeric envelope.
  uint64_t current{UINT64_MAX};
  // Each possible origin differs from the current iteration at one loop.
  // An empty set means a same-iteration source cannot be ruled out.
  std::unordered_set<const ForNode *> earlier;
  // Saturate after one backedge. Merging a fresh send with an older one
  // must never make the older send appear fresh again.
  enum class Age { Current, Previous, Unknown };
  Age age{Age::Current};

  bool operator==(const SourceState &rhs) const {
    return current == rhs.current && earlier == rhs.earlier && age == rhs.age;
  }
};

using Sources = std::unordered_map<const CallNode *, SourceState>;

Sources JoinSources(Sources lhs, const Sources &rhs) {
  for (const auto &[call, state] : rhs) {
    auto [it, fresh] = lhs.emplace(call, state);
    if (!fresh) {
      it->second.current &= state.current;
      it->second.age = std::max(it->second.age, state.age);
      if (state.earlier.empty())
        it->second.earlier.clear();
      else if (!it->second.earlier.empty())
        it->second.earlier.insert(state.earlier.begin(), state.earlier.end());
    }
  }
  return lhs;
}

class PhysicalWrites : public StmtExprVisitor {
public:
  PhysicalWrites(const PrimFunc &func, const SunmmioTileProcessorConfig &config)
      : config_(config) {
    PostOrderVisit(func->body, [&](const ObjectRef &node) {
      if (const auto *c = node.as<CallNode>(); c && c->op.same_as(dist_put_()))
        payload_.insert(
            NormalizeToBufferRegion(c->args[0])->buffer->data.get());
    });
    if (payload_.empty())
      return;
    // Logical separation implies physical separation only for a common
    // injective view. Unannotated compact TIR is row-major.
    std::unordered_map<const VarNode *, const LayoutNode *> by_data;
    for (auto key : {attr::kLayoutMap, attr::kGlobalLayoutMap}) {
      if (auto map = func->GetAttr<Map<Buffer, Layout>>(key)) {
        for (const auto &[buffer, layout] : map.value()) {
          auto *data = buffer->data.get();
          if (!payload_.count(data))
            continue;
          layouts_.Set(buffer, layout);
          auto [it, fresh] = by_data.emplace(data, layout.get());
          if ((fresh && !HasInjectiveSunmmioLayout(layout)) ||
              (!fresh && it->second != layout.get()))
            may_alias_.insert(data);
        }
      }
    }
    for (const auto &param : func->params) {
      escaped_.insert(param.get());
      binding_depth_[param.get()] = 0;
    }
    if (auto index = func->GetAttr<Integer>("tl.dist.rank_id_param_index")) {
      if (auto world = func->GetAttr<Integer>(kDistWorldSizeAttr)) {
        const auto &rank = func->params[index.value()->value];
        auto range = Range::FromMinExtent(0, world.value());
        invariants_.Set(rank, range);
        context_.analyzer.Bind(rank, range);
      }
    }
    // Only substitute a private, non-escaping scalar with a single store.
    // Its initialization must also dominate the use (see VisitStmt below).
    PostOrderVisit(func->body, [&](const ObjectRef &node) {
      // A block-local override need not apply at both access sites.
      if (const auto *block = node.as<BlockNode>()) {
        for (auto key : {attr::kLayoutMap, attr::kGlobalLayoutMap})
          if (auto map = block->annotations.Get(key))
            for (const auto &entry : Downcast<Map<Buffer, Layout>>(map.value()))
              may_alias_.insert(entry.first->data.get());
      }
      if (const auto *s = node.as<BufferStoreNode>())
        ++store_count_[s->buffer->data.get()];
      if (const auto *v = node.as<VarNode>(); v && v->dtype.is_handle())
        escaped_.insert(v);
      if (const auto *c = node.as<CallNode>()) {
        for (const auto &w : CallWriteRegions(c))
          escaped_.insert(w->buffer->data.get());
        if (c->op.same_as(dist_put_()))
          escaped_.insert(
              NormalizeToBufferRegion(c->args[1])->buffer->data.get());
        if (!c->op.same_as(builtin::address_of()))
          return;
        if (const auto *l = c->args[0].as<BufferLoadNode>())
          escaped_.insert(l->buffer->data.get());
      }
    });
    VisitStmt(func->body);
  }

  const BufferRegions &Leaf(const StmtNode *node) const {
    static const BufferRegions empty;
    auto it = leaves_.find(node);
    return it == leaves_.end() ? empty : it->second;
  }
  const BufferRegions &Loop(const Stmt &body) {
    const auto insertion = loops_.try_emplace(body.get());
    const auto it = insertion.first;
    if (insertion.second) {
      // Preserve dimensions invariant throughout this loop; a leaf that
      // indexes by this loop (or a nested loop) uses its numeric envelope.
      std::unordered_set<BufferRegion, StructuralHash, StructuralEqual> seen;
      PostOrderVisit(body, [&](const ObjectRef &node) {
        if (auto *stmt = node.as<StmtNode>())
          for (const auto &w : Leaf(stmt)) {
            Region region = w->region;
            auto exact = exact_writes_.find(w.get());
            if (exact != exact_writes_.end()) {
              for (size_t i = 0; i < region.size(); ++i)
                if (!VariesIn(body.get(), exact->second[i]))
                  region.Set(i, exact->second[i]);
            }
            BufferRegion summary(w->buffer, region);
            // Distinct inner indices can have the same numeric envelope.
            // Keep their formulas only for cross-iteration proofs; ordinary
            // overlap checks must still cover the entire inner loop.
            if (exact != exact_writes_.end() &&
                !StructuralEqual()(region, exact->second)) {
              Region original = exact->second;
              exact_writes_.emplace(summary.get(), original);
            } else if (!seen.insert(summary).second) {
              continue;
            }
            it->second.push_back(summary);
          }
      });
    }
    return it->second;
  }
  bool Uses(const Sources &sources, const Var &data) const {
    for (const auto &[call, state] : sources)
      if (reads_.at(call)->buffer->data.same_as(data))
        return true;
    return false;
  }
  void CrossBackedge(const StmtNode *loop, Sources *sources) const {
    for (auto &[call, state] : *sources) {
      auto found = exact_reads_.find(call);
      if (found == exact_reads_.end())
        continue;
      for (size_t i = 0; i < found->second.size(); ++i)
        if (VariesIn(loop, found->second[i]))
          state.current &= ~(uint64_t{1} << i);
    }
  }
  bool Overlaps(const Sources &sources, const BufferRegions &writes,
                const LoopPhase *phase, bool at_leaf = false) const {
    for (const auto &[call, state] : sources) {
      const auto &src = reads_.at(call);
      for (const auto &w : writes) {
        if (!src->buffer->data.same_as(w->buffer->data))
          continue;
        // Gate all three proofs, including the numeric envelope below.
        if (may_alias_.count(src->buffer->data.get()) ||
            !HasCompactSunmmioStrides(src->buffer) ||
            !StructuralEqual()(src->buffer, w->buffer))
          return true;
        if (!RegionsMayOverlap(src->region, w->region))
          continue;
        auto exact = exact_reads_.find(call);
        if (exact == exact_reads_.end())
          return true;
        auto formula = exact_writes_.find(w.get());
        const Region &original =
            formula != exact_writes_.end() ? formula->second : w->region;
        const Region &write = at_leaf ? original : w->region;
        if (state.current) {
          Region read = src->region;
          for (size_t i = 0; i < read.size(); ++i)
            if (state.current & (uint64_t{1} << i))
              read.Set(i, exact->second[i]);
          if (!RegionsMayOverlap(read, write))
            continue;
        }
        // The original index is only meaningful under separate bindings
        // for the earlier send and the current write.
        if (state.earlier.empty())
          return true;
        for (const auto *loop : state.earlier) {
          auto outer = outer_bounds_.find(loop);
          if (outer == outer_bounds_.end())
            return true;
          IterationDomain domain{*loop, outer->second};
          domain.bounds = index_bounds_;
          if (state.age == SourceState::Age::Previous)
            domain.max_distance = 1;
          else if (phase && phase->loop == loop)
            domain.max_distance = phase->last_offset;
          if (!CanProveDisjointAcrossIterations(
                  BufferRegion(src->buffer, exact->second),
                  BufferRegion(w->buffer, original), domain))
            return true;
        }
      }
    }
    return false;
  }

private:
  class IndexSnapshots : public ExprMutator {
  public:
    std::unordered_map<const VarNode *, Var> values;
    PrimExpr VisitExpr_(const BufferLoadNode *load) final {
      auto it = values.find(load->buffer->data.get());
      if (it != values.end() && load->buffer.scope() == "local.var" &&
          load->indices.size() == 1 && is_zero(load->indices[0]) &&
          it->second.dtype() == load->dtype)
        return it->second;
      return ExprMutator::VisitExpr_(load);
    }
  } snapshots_;
  BufferRegion Envelope(const BufferRegion &r, Region *current = nullptr) {
    Region bounds;
    auto shape = r->buffer->shape;
    for (auto &kv : layouts_)
      if (kv.first.same_as(r->buffer) ||
          (!layouts_.count(r->buffer) &&
           kv.first->data.same_as(r->buffer->data))) {
        if (!StructuralEqual()(kv.first, r->buffer))
          may_alias_.insert(r->buffer->data.get());
        else if (auto *layout = kv.second.as<CuteLayoutNode>())
          shape = layout->GetCoveredShape();
        break;
      }
    if (shape.size() != r->region.size()) {
      may_alias_.insert(r->buffer->data.get());
      return r;
    }
    FiniteWidthInteger facts(&context_.analyzer, 1, &context_.definitions);
    for (size_t i = 0; i < r->region.size(); ++i) {
      auto range =
          AnalyzeSunmmioAccessRange(&facts, snapshots_(r->region[i]->min),
                                    r->region[i]->extent, shape[i]);
      bounds.push_back(range.envelope);
      if (current && r->region.size() <= 64)
        current->push_back(range.current);
    }
    return BufferRegion(r->buffer, bounds);
  }
  // Envelope has already expanded pure Let bindings and modeled mutable
  // reads. A loop can change this exact range only if it can rebind one of
  // its symbols. Treat unrecognized (opaque) symbols conservatively.
  bool VariesIn(const StmtNode *body, const Range &range) const {
    auto it = varying_.find(body);
    return it != varying_.end() && it->second.count(range.get());
  }
  void TrackDependencies(const Region &exact) {
    for (const Range &range : exact) {
      size_t depth = 0;
      auto visit = [&](const ObjectRef &node) {
        if (auto *v = node.as<VarNode>()) {
          // Retain bounds only for IVs used in a physical access. The
          // enclosing loop determines which of these are also invariant.
          auto var = Downcast<Var>(node);
          if (invariants_.count(var) && !index_bounds_.count(var))
            index_bounds_.Set(var, context_.analyzer.const_int_bound(var));
          auto it = binding_depth_.find(v);
          depth =
              std::max(depth, it == binding_depth_.end() ? loop_stack_.size()
                                                         : it->second);
        }
      };
      PostOrderVisit(range->min, visit);
      PostOrderVisit(range->extent, visit);
      for (size_t i = 0; i < depth; ++i)
        varying_[loop_stack_[i]].insert(range.get());
    }
  }
  void RecordWrite(const StmtNode *stmt, const BufferRegion &region,
                   const Region &exact) {
    leaves_[stmt].push_back(region);
    TrackDependencies(exact);
    if (!exact.empty())
      exact_writes_.emplace(region.get(), exact);
  }
  void VisitStmt_(const EvaluateNode *op) final {
    if (const auto *call = op->value.as<CallNode>()) {
      if (call->op.same_as(dist_put_())) {
        Region exact;
        reads_.emplace(
            call, Envelope(NormalizeToBufferRegion(call->args[0]), &exact));
        TrackDependencies(exact);
        if (!exact.empty())
          exact_reads_.emplace(call, exact);
      }
      for (const auto &region : CallWriteRegions(call)) {
        if (!payload_.count(region->buffer->data.get()))
          continue;
        Region exact;
        // dma_copy writes the destination view in its descriptor. Other
        // intrinsics retain their conservative destination envelope.
        auto envelope =
            Envelope(region, call->op.same_as(dma_copy()) ? &exact : nullptr);
        RecordWrite(op, envelope, exact);
      }
    }
  }
  void VisitStmt_(const LetStmtNode *op) final {
    binding_depth_[op->var.get()] = loop_stack_.size();
    if (const auto *call = op->value.as<CallNode>();
        call && call->op.same_as(dist_wait_any_()) && call->args.size() == 6 &&
        op->var.dtype() == DataType::Int(32)) {
      // EmitDistWaitAny returns the selected logical member, never the
      // signal base or the search sentinel. Only bind the SSA result.
      auto count = FiniteWidthInteger::Literal(call->args[2]);
      if (count && *count > 0 && *count <= INT32_MAX) {
        arith::ConstIntBound bound(0, static_cast<int64_t>(*count) - 1);
        context_.analyzer.const_int_bound.Update(op->var, bound);
        index_bounds_.Set(op->var, bound);
      }
    } else if (SideEffect(op->value) <= CallEffectKind::kPure) {
      context_.definitions[op->var.get()] = op->value;
    }
    VisitStmt(op->body);
    context_.definitions.erase(op->var.get());
    binding_depth_.erase(op->var.get());
  }
  void VisitStmt_(const ForNode *op) final {
    context_.Enter(op);
    auto count = StaticSerialTripCount(op);
    // Only enclosing serial IVs stay fixed throughout this loop. Never
    // bind an inner IV as an invariant of an outer iteration.
    if (count && *count > 0) {
      outer_bounds_.emplace(op, invariants_);
      invariants_.Set(op->loop_var, Range::FromMinExtent(op->min, op->extent));
    }
    loop_stack_.push_back(op->body.get());
    binding_depth_[op->loop_var.get()] = loop_stack_.size();
    VisitNested(op->body);
    binding_depth_.erase(op->loop_var.get());
    loop_stack_.pop_back();
    if (count && *count > 0)
      invariants_ = outer_bounds_.at(op);
    context_.Leave(op);
  }
  void VisitNested(const Stmt &body) {
    ++depth_;
    VisitStmt(body);
    --depth_;
  }
  void VisitStmt_(const IfThenElseNode *op) final {
    VisitNested(op->then_case);
    if (op->else_case)
      VisitNested(op->else_case.value());
  }
  void VisitStmt_(const WhileNode *op) final {
    loop_stack_.push_back(op->body.get());
    VisitNested(op->body);
    loop_stack_.pop_back();
  }
  void VisitStmt_(const BufferStoreNode *op) final {
    auto data = op->buffer->data.get();
    if (!depth_ && op->buffer.scope() == "local.var" &&
        store_count_[data] == 1 && !escaped_.count(data) &&
        op->indices.size() == 1 && is_zero(op->indices[0])) {
      Var snapshot("local_snapshot", op->buffer->dtype);
      snapshots_.values.emplace(data, snapshot);
      binding_depth_[snapshot.get()] = 0;
    }
    if (!payload_.count(data))
      return;
    auto logical = context_.LogicalShape(op->indices);
    Region exact;
    Array<PrimExpr> indices;
    for (const auto &index : op->indices)
      indices.push_back(snapshots_(index));
    auto region = GetSunmmioScalarTileAccessRegion(
        op->buffer, indices, layouts_, config_, &context_.analyzer,
        &context_.definitions, logical, &exact);
    RecordWrite(op, BufferRegion(op->buffer, region), exact);
  }
  Map<Buffer, Layout> layouts_;
  const SunmmioTileProcessorConfig &config_;
  int depth_{0};
  SunmmioAccessContext context_;
  Map<Var, Range> invariants_;
  Map<Var, arith::ConstIntBound> index_bounds_;
  std::unordered_map<const ForNode *, Map<Var, Range>> outer_bounds_;
  std::unordered_set<const VarNode *> payload_, escaped_, may_alias_;
  std::unordered_map<const VarNode *, int> store_count_;
  std::unordered_map<const StmtNode *, BufferRegions> leaves_, loops_;
  std::unordered_map<const CallNode *, BufferRegion> reads_;
  std::unordered_map<const CallNode *, Region> exact_reads_;
  std::unordered_map<const BufferRegionNode *, Region> exact_writes_;
  std::vector<const StmtNode *> loop_stack_;
  std::unordered_map<const VarNode *, size_t> binding_depth_;
  std::unordered_map<const StmtNode *, std::unordered_set<const RangeNode *>>
      varying_;
};

// Lower bound only: a region may split into more tasks in NPU-IR. The A4E
// SuComm task pool (sucomm/device.h) has 512 slots, one held by batch_begin.
class StaticBatchCapacity final : public StmtVisitor {
public:
  static void Check(const Stmt &stmt) {
    StaticBatchCapacity counts;
    counts(stmt);
    ICHECK_LE(counts.peak_, kMaxTasks)
        << "T.dist batch requires at least " << counts.peak_
        << " transfer/signal tasks, exceeding the SuComm limit of " << kMaxTasks
        << " per core. Reduce the number of tasks between submissions.";
  }

private:
  static constexpr int64_t kMaxTasks = 512 - 1;

  void Append(int64_t tasks) {
    // Defer the diagnostic until mutually exclusive paths have been merged.
    pending_ = std::min(pending_ + tasks, kMaxTasks + 1);
    peak_ = std::max(peak_, pending_);
  }

  void Submit() {
    if (prefix_ < 0)
      prefix_ = pending_;
    pending_ = 0;
  }

  void VisitStmt_(const EvaluateNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (!call)
      return;
    if (call->op.same_as(dist_put_()))
      Append(DistPutHasSignal(call) ? 2 : 1);
    else if (call->op.same_as(dist_signal_put_()))
      Append(1);
    else if (call->op.same_as(dist_submit_()))
      Submit();
    else if (call->op.same_as(builtin::ret()) ||
             call->op.same_as(builtin::break_loop()) ||
             call->op.same_as(builtin::continue_loop()))
      stopped_ = true;
  }

  void VisitStmt(const Stmt &stmt) final {
    if (!stopped_)
      StmtVisitor::VisitStmt(stmt);
  }

  void Guarded(const PrimExpr &condition, const Stmt &then_case,
               const Optional<Stmt> &else_case = std::nullopt) {
    if (const auto *value = as_const_int(condition)) {
      if (*value)
        VisitStmt(then_case);
      else if (else_case)
        VisitStmt(else_case.value());
      return;
    }

    // Both arms start with the same queue. A missing else leaves it unchanged.
    StaticBatchCapacity other = *this;
    VisitStmt(then_case);
    if (else_case)
      other.VisitStmt(else_case.value());

    // An arm that already overflowed cannot make the continuation safe
    // by submitting its queue. Only the other arm can still succeed.
    if (peak_ > kMaxTasks) {
      *this = other;
      return;
    }
    if (other.peak_ > kMaxTasks)
      return;

    // A path without a submit contributes its entire queue to the first
    // batch. Keep the final queue separate so we never add across a submit.
    if (prefix_ >= 0 || other.prefix_ >= 0)
      prefix_ = std::min(prefix_ < 0 ? pending_ : prefix_,
                         other.prefix_ < 0 ? other.pending_ : other.prefix_);
    pending_ = std::min(pending_, other.pending_);
    peak_ = std::min(peak_, other.peak_);
    stopped_ |= other.stopped_;
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    Guarded(op->condition, op->then_case, op->else_case);
  }

  void VisitStmt_(const BlockRealizeNode *op) final {
    Guarded(op->predicate, op->block);
  }

  // Unknown loops may run zero times. Only a possible submit or exit matters.
  void OptionalLoop(const Stmt &stmt) {
    StaticBatchCapacity body;
    body(stmt);
    if (body.prefix_ >= 0)
      Submit();
    stopped_ |= body.stopped_;
  }

  void VisitStmt_(const WhileNode *op) final { OptionalLoop(op->body); }

  void VisitStmt_(const ForNode *op) final {
    const auto *extent = as_const_int(op->extent);
    if (extent && *extent <= 0)
      return;
    const auto *step = op->step ? as_const_int(op->step.value()) : nullptr;
    if (!extent || (op->step && (!step || *step <= 0)) ||
        (op->kind != ForKind::kSerial && op->kind != ForKind::kUnrolled)) {
      OptionalLoop(op->body);
      return;
    }
    int64_t trips = (*extent - 1) / (step ? *step : 1) + 1;
    StaticBatchCapacity body;
    body(op->body);
    peak_ = std::max(peak_, body.peak_);
    if (body.stopped_) {
      stopped_ = true;
      return;
    }
    if (body.prefix_ < 0) {
      // Saturate before multiplying, including for nested int64 loops.
      Append(body.pending_ * std::min(trips, kMaxTasks + 1));
      return;
    }
    Append(body.prefix_);
    Submit();
    if (trips > 1) {
      // The last partial batch carries into the next iteration.
      Append(body.pending_ + body.prefix_);
      Submit();
    }
    Append(body.pending_);
  }

  int64_t pending_{0};
  int64_t prefix_{-1}; // Tasks before the first submit, or no submit yet.
  int64_t peak_{0};    // Guaranteed maximum, saturated at the first overflow.
  bool stopped_{false};
};

std::vector<LoopPhase> SenderLoopPhases(const ForNode *loop, int64_t trips) {
  const auto *seq = loop->body.as<SeqStmtNode>();
  if (!seq && !loop->body.as<IfThenElseNode>())
    return {};

  const int64_t first = loop->min.as<IntImmNode>()->value;
  const int64_t last = first + trips - 1;
  auto decide = [&](const PrimExpr &condition, int64_t lo,
                    int64_t hi) -> std::optional<bool> {
    arith::Analyzer analyzer;
    analyzer.const_int_bound.Update(loop->loop_var,
                                    arith::ConstIntBound(lo, hi));
    auto result = FiniteWidthInteger(&analyzer).Analyze(condition);
    if (!result.valid || result.range.lo != result.range.hi)
      return std::nullopt;
    return result.range.lo != 0;
  };

  LoopPhase head{1, {}}, middle{trips - 2, {}}, tail{1, {}};
  for (const Stmt &stmt : seq ? seq->seq : Array<Stmt>{loop->body}) {
    const auto *branch = stmt.as<IfThenElseNode>();
    if (!branch || SideEffect(branch->condition) > CallEffectKind::kPure ||
        !UsesVar(branch->condition, [&](const VarNode *var) {
          return var == loop->loop_var.get();
        }))
      continue;
    bool changes_batch = false;
    PostOrderVisit(stmt, [&](const ObjectRef &node) {
      if (const auto *call = node.as<CallNode>())
        changes_batch |= call->op.same_as(dist_submit_()) ||
                         call->op.same_as(dist_wait_send());
    });
    if (!changes_batch)
      continue;
    // Both arms must be visited. Prove the entire interior range, not
    // just its endpoints. For two trips the empty middle merges with head.
    auto at_first = decide(branch->condition, first, first);
    auto at_last = decide(branch->condition, last, last);
    if (!at_first || !at_last || *at_first == *at_last)
      continue;
    auto between =
        trips == 2 ? at_first : decide(branch->condition, first + 1, last - 1);
    if (!between)
      continue;
    head.guards.emplace(branch, *at_first);
    middle.guards.emplace(branch, *between);
    tail.guards.emplace(branch, *at_last);
  }
  if (head.guards.empty())
    return {};

  // A jump can bypass a boundary branch or exit before the final phase.
  bool jumps = false;
  PostOrderVisit(loop->body, [&](const ObjectRef &node) {
    if (const auto *call = node.as<CallNode>())
      jumps |= call->op.same_as(builtin::break_loop()) ||
               call->op.same_as(builtin::continue_loop()) ||
               call->op.same_as(builtin::ret());
  });
  if (jumps)
    return {};

  if (head.guards == middle.guards)
    head.count += middle.count;
  else if (tail.guards == middle.guards)
    tail.count += middle.count;
  else
    return {head, middle, tail};
  return {head, tail};
}

// Track the implicit per-core send queue across structured control flow.
class DistQueueValidator : public StmtVisitor {
public:
  struct Result {
    std::unordered_set<const EvaluateNode *> returns_needing_wait;
    std::unordered_set<const AttrStmtNode *> core_exits_needing_wait;
    std::unordered_set<const EvaluateNode *> evaluates_needing_wait;
    std::unordered_set<const BufferStoreNode *> stores_needing_wait;
    std::unordered_set<const AllocateNode *> allocations_needing_wait;
    std::unordered_set<const ForNode *> for_loops_needing_wait;
    std::unordered_set<const WhileNode *> while_loops_needing_wait;
    std::unordered_set<const EvaluateNode *> empty_submits;
  };

  static Result Validate(const PrimFunc &func) {
    DistQueueValidator validator(func);
    validator(func->body);
    if (validator.falls_through_) {
      validator.CheckSubmitted(/*before_return=*/false);
      ICHECK(!validator.channel_in_flight_)
          << "Cannot insert T.dist sender completion without a blockIdx.x core";
    }
    return Result{std::move(validator.returns_needing_wait_),
                  std::move(validator.core_exits_needing_wait_),
                  std::move(validator.evaluates_needing_wait_),
                  std::move(validator.stores_needing_wait_),
                  std::move(validator.allocations_needing_wait_),
                  std::move(validator.for_loops_needing_wait_),
                  std::move(validator.while_loops_needing_wait_),
                  std::move(validator.empty_submits_)};
  }

private:
  explicit DistQueueValidator(const PrimFunc &func)
      : config_(GetSunmmioTileProcessorConfig(
            func->GetAttr<Target>(tvm::attr::kTarget))),
        writes_(func, config_) {}

  SunmmioTileProcessorConfig config_;
  PhysicalWrites writes_;
  // Empty batches do not drain the previous send. Track whether every
  // reaching path enqueued a descriptor, including signal-only batches.
  enum class Queue { kEmpty, kNonempty, kMaybeEmpty };

  struct State {
    Queue queue;
    bool strict_batch_open;
    bool channel_in_flight;
    bool falls_through;
    Sources queued_sources;
    Sources inflight_sources;
    // A for loop can consume its input batch and yield an empty handle.
    // Preserve its explicit consumer without treating it as a pending send.
    bool carried_handle{false};
  };

  struct LoopExits {
    State breaks{Queue::kEmpty, false, false, false};
    State continues{Queue::kEmpty, false, false, false};
  };

  State GetState() const {
    return State{queue_,         strict_batch_open_, channel_in_flight_,
                 falls_through_, queued_sources_,    inflight_sources_,
                 carried_handle_};
  }

  void SetState(const State &state) {
    queue_ = state.queue;
    carried_handle_ = state.carried_handle;
    strict_batch_open_ = state.strict_batch_open;
    channel_in_flight_ = state.channel_in_flight;
    falls_through_ = state.falls_through;
    queued_sources_ = state.queued_sources;
    inflight_sources_ = state.inflight_sources;
  }

  static State Join(const State &lhs, const State &rhs) {
    if (!lhs.falls_through) {
      return rhs;
    }
    if (!rhs.falls_through) {
      return lhs;
    }
    ICHECK_EQ(lhs.strict_batch_open, rhs.strict_batch_open);
    return State{lhs.queue == rhs.queue ? lhs.queue : Queue::kMaybeEmpty,
                 lhs.strict_batch_open,
                 lhs.channel_in_flight || rhs.channel_in_flight,
                 true,
                 JoinSources(lhs.queued_sources, rhs.queued_sources),
                 JoinSources(lhs.inflight_sources, rhs.inflight_sources),
                 lhs.carried_handle || rhs.carried_handle};
  }

  static bool SameLoopState(const State &lhs, const State &rhs) {
    return lhs.queue == rhs.queue && lhs.carried_handle == rhs.carried_handle &&
           lhs.channel_in_flight == rhs.channel_in_flight &&
           lhs.queued_sources == rhs.queued_sources &&
           lhs.inflight_sources == rhs.inflight_sources;
  }

  void CheckSubmitted(bool before_return) const {
    ICHECK(!strict_batch_open_)
        << "T.dist submit=True batch is missing its submit boundary"
        << (before_return ? " before return" : "");
    ICHECK(queue_ == Queue::kEmpty)
        << "T.dist send queue is not submitted"
        << (before_return ? " before return" : "")
        << "; call T.dist.submit() or use submit=True";
  }

  bool HandleWrites(const BufferRegions &writes, const char *description) {
    if (writes.empty()) {
      return false;
    }
    ICHECK(!writes_.Overlaps(queued_sources_, writes, phase_, /*at_leaf=*/true))
        << "T.dist source is modified before its queued batch is submitted ("
        << description << ")";
    bool needs_wait =
        writes_.Overlaps(inflight_sources_, writes, phase_, /*at_leaf=*/true);
    if (needs_wait) {
      // dist_wait_send completes the whole local send channel, not just the
      // conflicting region.
      inflight_sources_.clear();
      channel_in_flight_ = false;
    }
    return needs_wait;
  }

  bool UsesAllocationLeavingCurrentLoop(const Sources &regions) const {
    ICHECK(!loop_allocation_depths_.empty());
    size_t first_exiting_allocation = loop_allocation_depths_.back();
    for (size_t i = first_exiting_allocation; i < active_allocations_.size();
         ++i) {
      if (writes_.Uses(regions, active_allocations_[i])) {
        return true;
      }
    }
    return false;
  }

  State VisitBranch(const Stmt &stmt, const State &incoming) {
    SetState(incoming);
    VisitStmt(stmt);
    ICHECK(!falls_through_ || strict_batch_open_ == incoming.strict_batch_open)
        << "T.dist submit=True must begin and submit within the same control-"
           "flow branch";
    return GetState();
  }

  void VisitStmt_(const SeqStmtNode *op) final {
    for (const Stmt &stmt : op->seq) {
      if (!falls_through_) {
        break;
      }
      VisitStmt(stmt);
    }
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    const auto *thread = op->node.as<IterVarNode>();
    bool compute_core = op->attr_key == tir::attr::thread_extent && thread &&
                        thread->thread_tag == "blockIdx.x";
    if (!compute_core) {
      StmtVisitor::VisitStmt_(op);
      return;
    }
    ++core_depth_;
    StmtVisitor::VisitStmt_(op);
    --core_depth_;
    if (falls_through_) {
      CheckSubmitted(/*before_return=*/false);
      if (channel_in_flight_) {
        core_exits_needing_wait_.insert(op);
        // The planned wait completes this core's outstanding sends before
        // control leaves its scope (including an outer function return).
        channel_in_flight_ = false;
        inflight_sources_.clear();
      }
    }
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    VisitExpr(op->condition);
    if (phase_) {
      auto guard = phase_->guards.find(op);
      if (guard != phase_->guards.end()) {
        if (guard->second)
          VisitBranch(op->then_case, GetState());
        else if (op->else_case)
          VisitBranch(op->else_case.value(), GetState());
        return;
      }
    }
    State incoming = GetState();
    State then_state = VisitBranch(op->then_case, incoming);
    State else_state = incoming;
    if (op->else_case) {
      else_state = VisitBranch(op->else_case.value(), incoming);
    }
    SetState(Join(then_state, else_state));
  }

  void VisitLoop(const Stmt &body, const ForNode *loop = nullptr) {
    auto widen = [&](State state) {
      writes_.CrossBackedge(body.get(), &state.queued_sources);
      writes_.CrossBackedge(body.get(), &state.inflight_sources);
      return state;
    };
    const auto trips = StaticSerialTripCount(loop);
    // Bound the cost to a single partitioned level, even for nested loops.
    const LoopPhase *outer = phase_;
    std::vector<LoopPhase> phases;
    if (!outer && trips && *trips > 1) {
      phases = SenderLoopPhases(loop, *trips);
      // Earlier iterations may precede this phase. Measure the largest
      // possible distance from the loop minimum, not the phase start.
      int64_t end = 0;
      for (auto &part : phases) {
        end += part.count;
        part.loop = loop;
        part.last_offset = end - 1;
      }
    }
    size_t phase = 0;
    State incoming = GetState();
    State entry = incoming;
    loop_exits_.emplace_back();
    loop_allocation_depths_.push_back(active_allocations_.size());
    while (true) {
      if (!phases.empty())
        phase_ = &phases[phase];
      loop_exits_.back() = LoopExits{};
      State body_state = VisitBranch(body, entry);
      // Continue reaches the next iteration; break only reaches the loop exit.
      State backedge = Join(body_state, loop_exits_.back().continues);
      // A backedge separates all sends made inside this loop from the
      // next iteration, even if some paths skipped submit. A site already
      // present on entry may also represent a previous invocation.
      // A delayed submit must preserve the age of the address at enqueue.
      for (auto &[site, src] : backedge.queued_sources)
        src.age = SourceState::Age::Unknown;
      if (loop) {
        for (auto &[site, src] : backedge.inflight_sources) {
          if (incoming.queued_sources.count(site))
            continue;
          auto prior = incoming.inflight_sources.find(site);
          if (prior != incoming.inflight_sources.end()) {
            // The same put may have reached the header from an outer
            // iteration or from this loop. Both must be proven disjoint.
            if (prior->second.earlier.empty() || !src.earlier.empty())
              continue;
            src.earlier = prior->second.earlier;
            src.earlier.insert(loop);
            src.age = SourceState::Age::Unknown;
            continue;
          }
          src.earlier = {loop};
          src.age = src.age == SourceState::Age::Current
                        ? SourceState::Age::Previous
                        : SourceState::Age::Unknown;
        }
      }
      // Keep all loop-entry possibilities. Otherwise a newly required wait
      // can clear an older send and cause oscillation on the next visit.
      State exhausted = widen(std::move(backedge));
      State next = Join(entry, exhausted);
      bool single = phases.empty() ? trips == 1 : phases[phase].count == 1;
      if (single || SameLoopState(next, entry)) {
        if (phase + 1 < phases.size()) {
          // Only paths completing this phase can enter the next one.
          entry = std::move(exhausted);
          ++phase;
          continue;
        }
        // The header includes the state before the first iteration. It can
        // reach the exit directly only if the loop may execute zero times.
        SetState(
            Join(trips ? exhausted : next, widen(loop_exits_.back().breaks)));
        if (loop && incoming.queue != Queue::kEmpty && queue_ == Queue::kEmpty)
          carried_handle_ = true;
        for (auto &[site, src] : inflight_sources_)
          if (src.earlier.count(loop))
            src.earlier.clear();
        break;
      }
      entry = next;
    }
    phase_ = outer;
    loop_allocation_depths_.pop_back();
    loop_exits_.pop_back();
  }

  void VisitStmt_(const ForNode *op) final {
    if (!inflight_sources_.empty() &&
        writes_.Overlaps(inflight_sources_, writes_.Loop(op->body), phase_)) {
      for_loops_needing_wait_.insert(op);
      inflight_sources_.clear();
      channel_in_flight_ = false;
    }
    VisitExpr(op->min);
    VisitExpr(op->extent);
    VisitLoop(op->body, op);
  }

  void VisitStmt_(const WhileNode *op) final {
    if (!inflight_sources_.empty() &&
        writes_.Overlaps(inflight_sources_, writes_.Loop(op->body), phase_)) {
      while_loops_needing_wait_.insert(op);
      inflight_sources_.clear();
      channel_in_flight_ = false;
    }
    VisitExpr(op->condition);
    VisitLoop(op->body);
  }

  void VisitStmt_(const AllocateNode *op) final {
    for (const PrimExpr &extent : op->extents) {
      VisitExpr(extent);
    }
    VisitExpr(op->condition);
    active_allocations_.push_back(op->buffer_var);
    VisitStmt(op->body);
    active_allocations_.pop_back();
    if (!falls_through_) {
      return;
    }
    if (writes_.Uses(queued_sources_, op->buffer_var)) {
      CheckSubmitted(/*before_return=*/false);
    }
    if (writes_.Uses(inflight_sources_, op->buffer_var)) {
      allocations_needing_wait_.insert(op);
      inflight_sources_.clear();
      channel_in_flight_ = false;
    }
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    if (HandleWrites(writes_.Leaf(op), "buffer store")) {
      stores_needing_wait_.insert(op);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvaluateNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (!call) {
      StmtVisitor::VisitStmt_(op);
      return;
    }
    if (call->op.same_as(builtin::ret())) {
      CheckSubmitted(/*before_return=*/true);
      if (channel_in_flight_) {
        ICHECK_GT(core_depth_, 0) << "Cannot insert T.dist sender completion "
                                     "without a blockIdx.x core";
        returns_needing_wait_.insert(op);
      }
      // Record exits independently; later waits and loop backedges only
      // describe paths that continue executing.
      falls_through_ = false;
      return;
    }
    if (call->op.same_as(builtin::break_loop()) ||
        call->op.same_as(builtin::continue_loop())) {
      bool is_break = call->op.same_as(builtin::break_loop());
      ICHECK(!loop_exits_.empty())
          << "T.dist queue analysis: loop jump outside a loop";
      ICHECK(!strict_batch_open_)
          << "T.dist submit=True batch is missing its submit boundary before "
          << (is_break ? "break" : "continue");
      ICHECK(!UsesAllocationLeavingCurrentLoop(queued_sources_))
          << "T.dist source is released by "
          << (is_break ? "break" : "continue")
          << " before its queued batch is submitted";
      if (UsesAllocationLeavingCurrentLoop(inflight_sources_)) {
        evaluates_needing_wait_.insert(op);
        inflight_sources_.clear();
        channel_in_flight_ = false;
      }
      State &exit =
          is_break ? loop_exits_.back().breaks : loop_exits_.back().continues;
      exit = Join(exit, GetState());
      falls_through_ = false;
      return;
    }
    if (call->op.same_as(dist_batch_begin_())) {
      ICHECK(queue_ == Queue::kEmpty)
          << "T.dist operation with submit=True requires an empty send queue; "
             "call T.dist.submit() before it";
      ICHECK(!strict_batch_open_) << "Nested T.dist submit=True batch";
      strict_batch_open_ = true;
      return;
    }
    if (call->op.same_as(dist_put_())) {
      CheckDistPutArgs(call);
      queued_sources_.try_emplace(call);
      queue_ = Queue::kNonempty;
      return;
    }
    if (call->op.same_as(dist_signal_put_())) {
      queue_ = Queue::kNonempty;
      return;
    }
    if (call->op.same_as(dist_submit_())) {
      strict_batch_open_ = false;
      // A later visit via a loop backedge can still make this site live.
      if (queue_ != Queue::kEmpty || carried_handle_) {
        retained_submits_.insert(op);
        empty_submits_.erase(op);
      } else if (!retained_submits_.count(op)) {
        empty_submits_.insert(op);
      }
      carried_handle_ = false;
      if (queue_ == Queue::kEmpty)
        return;
      // At most one batch is in flight. A nonempty submit replaces it;
      // an empty submit leaves it unchanged. Keep both possible source
      // sets until a conflicting write or a drain resolves the ambiguity.
      if (queue_ == Queue::kNonempty)
        inflight_sources_ = std::move(queued_sources_);
      else
        inflight_sources_ =
            JoinSources(std::move(inflight_sources_), queued_sources_);
      queued_sources_.clear();
      queue_ = Queue::kEmpty;
      channel_in_flight_ = true;
      return;
    }
    if (call->op.same_as(dist_wait_send())) {
      inflight_sources_.clear();
      channel_in_flight_ = false;
      return;
    }
    if (HandleWrites(writes_.Leaf(op), "asynchronous destination")) {
      evaluates_needing_wait_.insert(op);
    }
    StmtVisitor::VisitStmt_(op);
  }

  const LoopPhase *phase_{nullptr};
  Queue queue_{Queue::kEmpty};
  bool carried_handle_{false};
  bool strict_batch_open_{false};
  bool channel_in_flight_{false};
  bool falls_through_{true};
  Sources queued_sources_;
  Sources inflight_sources_;
  std::vector<LoopExits> loop_exits_;
  std::vector<size_t> loop_allocation_depths_;
  std::vector<Var> active_allocations_;
  int core_depth_{0};
  std::unordered_set<const EvaluateNode *> returns_needing_wait_;
  std::unordered_set<const AttrStmtNode *> core_exits_needing_wait_;
  std::unordered_set<const EvaluateNode *> evaluates_needing_wait_;
  std::unordered_set<const BufferStoreNode *> stores_needing_wait_;
  std::unordered_set<const AllocateNode *> allocations_needing_wait_;
  std::unordered_set<const ForNode *> for_loops_needing_wait_;
  std::unordered_set<const WhileNode *> while_loops_needing_wait_;
  std::unordered_set<const EvaluateNode *> empty_submits_;
  std::unordered_set<const EvaluateNode *> retained_submits_;
};

// Materialize the sender waits selected by the queue and source-lifetime
// analysis before signal-state lowering rebuilds the tree.
class InjectDistSenderWait : public StmtExprMutator {
public:
  static PrimFunc Run(PrimFunc func, const DistQueueValidator::Result &queue) {
    InjectDistSenderWait injector(queue);
    Stmt body = injector(func->body);
    func.CopyOnWrite()->body = std::move(body);
    return func;
  }

private:
  explicit InjectDistSenderWait(const DistQueueValidator::Result &queue)
      : queue_(queue) {}

  Stmt WaitSend() const {
    return Evaluate(Call(DataType::Handle(), dist_wait_send(), {}));
  }

  Stmt AppendCoreWait(const Stmt &stmt) const {
    if (const auto *alloc = stmt.as<AllocateNode>()) {
      return Allocate(alloc->buffer_var, alloc->dtype, alloc->extents,
                      alloc->condition, AppendCoreWait(alloc->body),
                      alloc->annotations, alloc->span);
    }
    if (const auto *decl = stmt.as<DeclBufferNode>()) {
      return DeclBuffer(decl->buffer, AppendCoreWait(decl->body), decl->span);
    }
    if (const auto *let = stmt.as<LetStmtNode>()) {
      return LetStmt(let->var, let->value, AppendCoreWait(let->body),
                     let->span);
    }
    if (const auto *realize = stmt.as<BlockRealizeNode>()) {
      Block block = realize->block;
      block.CopyOnWrite()->body = AppendCoreWait(block->body);
      return BlockRealize(realize->iter_values, realize->predicate, block,
                          realize->span);
    }
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      Array<Stmt> statements = seq->seq;
      statements.Set(statements.size() - 1, AppendCoreWait(statements.back()));
      return SeqStmt::Flatten(statements);
    }
    return SeqStmt::Flatten(Array<Stmt>{stmt, WaitSend()});
  }

  Stmt VisitStmt_(const BlockRealizeNode *op) final {
    Array<PrimExpr> iter_values;
    iter_values.reserve(op->iter_values.size());
    for (const PrimExpr &value : op->iter_values) {
      iter_values.push_back(VisitExpr(value));
    }
    PrimExpr predicate = VisitExpr(op->predicate);
    Block block = op->block;
    BlockNode *writer = block.CopyOnWrite();
    if (writer->init.defined()) {
      writer->init = VisitStmt(writer->init.value());
    }
    writer->body = VisitStmt(writer->body);
    return BlockRealize(iter_values, predicate, block, op->span);
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    Stmt body = VisitStmt(op->body);
    if (queue_.core_exits_needing_wait.count(op)) {
      body = AppendCoreWait(body);
    }
    return AttrStmt(op->node, op->attr_key, op->value, body, op->span);
  }

  Stmt VisitStmt_(const AllocateNode *op) final {
    Stmt body = VisitStmt(op->body);
    if (queue_.allocations_needing_wait.count(op)) {
      body = AppendCoreWait(body);
    }
    return Allocate(op->buffer_var, op->dtype, op->extents, op->condition, body,
                    op->annotations, op->span);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    Stmt store = StmtExprMutator::VisitStmt_(op);
    if (!queue_.stores_needing_wait.count(op)) {
      return store;
    }
    return SeqStmt::Flatten(Array<Stmt>{WaitSend(), std::move(store)});
  }

  Stmt VisitStmt_(const ForNode *op) final {
    Stmt loop = For(op->loop_var, VisitExpr(op->min), VisitExpr(op->extent),
                    op->kind, VisitStmt(op->body), op->thread_binding,
                    op->annotations, op->step, op->span);
    if (!queue_.for_loops_needing_wait.count(op)) {
      return loop;
    }
    return SeqStmt::Flatten(Array<Stmt>{WaitSend(), std::move(loop)});
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    Stmt loop = While(VisitExpr(op->condition), VisitStmt(op->body), op->span);
    if (!queue_.while_loops_needing_wait.count(op)) {
      return loop;
    }
    return SeqStmt::Flatten(Array<Stmt>{WaitSend(), std::move(loop)});
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    Stmt evaluate = StmtExprMutator::VisitStmt_(op);
    if (queue_.returns_needing_wait.count(op) ||
        queue_.evaluates_needing_wait.count(op)) {
      return SeqStmt::Flatten(Array<Stmt>{WaitSend(), std::move(evaluate)});
    }
    return evaluate;
  }

  const DistQueueValidator::Result &queue_;
};

// The emitting visitor registers the original growth sites. Only their integer
// dependencies are summarized; payload code is never symbolically executed.
// State contains numeric intervals/snapshots, not accumulated TIR expressions.
class ExpectedFinalBounds {
public:
  explicit ExpectedFinalBounds(const PrimFunc &func, bool memory_proof = false)
      : source_(func->body),
        enabled_(func->attrs.defined() &&
                 func->attrs->dict.count(kDistSignalCountsAttr)),
        memory_proof_(memory_proof) {
    if (auto index = func->GetAttr<Integer>("tl.dist.rank_id_param_index")) {
      auto world = func->GetAttr<Integer>(kDistWorldSizeAttr);
      if (world)
        analyzer_.Bind(func->params[index.value()->value],
                       Range::FromMinExtent(0, world.value()));
    }
  }

  void Register(const CallNode *call, const BufferLoad &target,
                const PrimExpr &delta, bool checked_value) {
    if (!enabled_)
      return; // Isolated internal materialization tests have no signal plan.
    auto annotation = call->annotations.Get(kDistExpectedSignalKindAttr);
    ICHECK(annotation) << "Missing expected signal kind in LowerDistSync";
    const auto &kind = RequireDistSignalKindInfo(
        Downcast<PrimExpr>(annotation.value()), "expected signal kind");
    // A checked VALUE update traps before narrowing. Keep the signed-delta
    // proof, but do not enumerate the loop just to bound its iteration count.
    bool flag =
        kind.update_mode != DistSignalUpdateMode::kMemory && !checked_value;
    if (is_zero(delta))
      return;
    if (!flag &&
        (delta.dtype().is_uint() ||
         (SideEffect(delta) == CallEffectKind::kPure && Eval(delta).lo >= 0)))
      return; // MEMORY overflow is analyzed separately from non-negativity.
    updates_[call].push_back({target, delta, flag, {}});
    Collect(delta);
    if (flag) {
      Add(target->buffer);
      counters_.insert(target->buffer->data.get());
      for (const PrimExpr &index : target->indices)
        Collect(index);
    }
  }

  // A read-only probe needs the same signed-delta proof as a wait, but
  // it must never contribute to flag growth or consume a memory guard.
  void RegisterProbe(const CallNode *call) {
    const PrimExpr &delta = call->args[3];
    if (delta.dtype().is_uint() ||
        (SideEffect(delta) == CallEffectKind::kPure && Eval(delta).lo >= 0))
      return;
    probes_.insert(call);
    Collect(delta);
  }

  void RegisterGuard(const CallNode *call, const BufferLoad &target,
                     const PrimExpr &delta, const Stmt &guard) {
    if (!enabled_)
      return;
    const auto *data = target->buffer->data.get();
    Add(target->buffer);
    if (!memory_.count(data))
      return;
    counters_.insert(data);
    auto &updates = updates_[call];
    // Explicit unrolling can reuse a Call node across several statements.
    // Summarize each member once per visit and share its proof with every copy.
    for (Update &update : updates) {
      if (update.target->buffer.same_as(target->buffer) &&
          StructuralEqual()(update.target->indices, target->indices)) {
        update.guards.push_back(guard.get());
        return;
      }
    }
    updates.push_back({target, delta, false, {guard.get()}});
    Collect(delta);
    for (const PrimExpr &index : target->indices)
      Collect(index);
  }

  std::unordered_set<const StmtNode *> ProveMemoryGuards() {
    try {
      Check();
    } catch (const ProofBudgetExceeded &) {
      return {};
    }
    for (const StmtNode *guard : unproven_guards_)
      proven_guards_.erase(guard);
    return std::move(proven_guards_);
  }

  void Check() {
    if (updates_.empty() && probes_.empty())
      return;
    // Build a dependency slice once. Conditions are included only when they
    // control a relevant write/update, unlike a scan of all integer payload.
    PostOrderVisit(source_, [&](const ObjectRef &node) {
      if (const auto *let = node.as<LetStmtNode>())
        lets_.emplace(let->var.get(), let->value);
      if (const auto *call = node.as<CallNode>();
          call && call->op.same_as(dist_put_()))
        remote_.insert(
            NormalizeToBufferRegion(call->args[1])->buffer->data.get());
    });
    size_t old_size;
    do {
      old_size = memory_.size() + needed_vars_.size();
      for (const auto &[var, expr] : lets_)
        if (needed_vars_.count(var))
          Collect(expr);
      PostOrderVisit(source_, [&](const ObjectRef &node) {
        if (const auto *store = node.as<BufferStoreNode>();
            store && memory_.count(store->buffer->data.get())) {
          Collect(store->value);
          for (const PrimExpr &index : store->indices)
            Collect(index);
        }
      });
      relevant_.clear();
      Mark(source_);
    } while (old_size != memory_.size() + needed_vars_.size());
    // Build once; loops apply this small effect summary using numeric facts.
    // The ordinary emitter has already produced the runtime code once.
    Build(source_)();
    ICHECK(nonnegative_)
        << "T.dist cannot prove expected delta is non-negative";
    for (const auto &[data, upper] : peaks_)
      ICHECK(upper <= 255)
          << "T.dist cannot prove cumulative expected is in [0, 255] for "
          << memory_.at(data).buffer->name << ": final upper bound " << upper;
  }

private:
  static constexpr int64_t kInf = arith::ConstIntBound::kPosInf;
  static constexpr int64_t kNegInf = arith::ConstIntBound::kNegInf;
  static constexpr int64_t kMemoryLimit = UINT32_MAX;
  static constexpr size_t kWorkLimit = 1 << 20;
  struct ProofBudgetExceeded {};
  struct Bounds {
    int64_t lo, hi;
  };
  struct Cell {
    Bounds range;
    PrimExpr snapshot;
  };
  struct Memory {
    Buffer buffer;
    std::vector<Cell> cells;
    std::vector<std::pair<PrimExpr, PrimExpr>> reads;
  };
  struct Update {
    BufferLoad target;
    PrimExpr delta;
    bool flag;
    std::vector<const StmtNode *> guards;
  };
  using State = std::unordered_map<const VarNode *, Memory>;
  using Effect = std::function<void()>;

  void Work(size_t count = 1) {
    work_ += count;
    if (memory_proof_ && work_ > kWorkLimit)
      throw ProofBudgetExceeded{};
    ICHECK(work_ <= kWorkLimit) << "T.dist cannot prove cumulative expected "
                                   "within final-bound analysis budget";
  }
  Cell Snapshot(Bounds range, DataType dtype) {
    if (range.lo == range.hi && range.lo != kInf && range.lo != kNegInf)
      return {range, make_const(dtype, range.lo)};
    Var value("dist_bound", dtype);
    analyzer_.const_int_bound.Update(value,
                                     arith::ConstIntBound(range.lo, range.hi));
    return {range, value};
  }
  Cell Unknown(DataType dtype) {
    Var value("dist_unknown", dtype);
    auto b = analyzer_.const_int_bound(value);
    return {{b->min_value, b->max_value}, value};
  }
  void Add(const Buffer &buffer) {
    if (memory_.count(buffer->data.get()) ||
        !(buffer->dtype.is_int() || buffer->dtype.is_uint()))
      return;
    int64_t count = 1;
    for (const PrimExpr &dim : buffer->shape) {
      const auto *value = dim.as<IntImmNode>();
      if (!value || value->value <= 0 || value->value > 4096 / count)
        return;
      count *= value->value;
    }
    Memory entry{buffer, {}, {}};
    for (int64_t i = 0; i < count; ++i)
      entry.cells.push_back(Unknown(buffer->dtype));
    memory_.emplace(buffer->data.get(), std::move(entry));
  }
  void Collect(const PrimExpr &expr) {
    PostOrderVisit(expr, [&](const ObjectRef &node) {
      if (const auto *load = node.as<BufferLoadNode>())
        Add(load->buffer);
      if (const auto *var = node.as<VarNode>())
        needed_vars_.insert(var);
    });
  }
  std::vector<const VarNode *> LocalWrites(const CallNode *call) {
    std::vector<const VarNode *> result;
    auto add = [&](const VarNode *data) {
      if (memory_.count(data) && !counters_.count(data))
        result.push_back(data);
    };
    if (call->op.same_as(dist_completion_init_())) {
      add(NormalizeToBufferRegion(call->args[1])->buffer->data.get());
      add(NormalizeToBufferRegion(call->args[2])->buffer->data.get());
      add(Downcast<BufferLoad>(call->args[3])->buffer->data.get());
    } else if (IsDistWaitAnyLeaf(call)) {
      add(NormalizeToBufferRegion(call->args[4])->buffer->data.get());
      add(Downcast<BufferLoad>(call->args[5])->buffer->data.get());
    } else if (!IsLeafDistOp(call)) {
      for (const PrimExpr &arg : call->args) {
        if (const auto *region = arg.as<CallNode>();
            region && region->op.same_as(RegionOp::Get())) {
          RegionOp view(region->args);
          if (view->GetAccessMask() & 2)
            add(view->GetBuffer()->data.get());
        } else if (const auto *var = arg.as<VarNode>();
                   var && var->dtype.is_handle() &&
                   SideEffect(ffi::GetRef<PrimExpr>(call)) >
                       CallEffectKind::kReadState)
          add(var);
      }
    }
    return result;
  }
  bool Writes(const CallNode *call) { return !LocalWrites(call).empty(); }
  void Invalidate(const CallNode *call) {
    for (const auto *data : LocalWrites(call))
      Reset(data);
    // Public Completion progress maintains a non-negative logical count.
    if (call->op.same_as(dist_completion_init_())) {
      auto buffer = Downcast<BufferLoad>(call->args[3])->buffer;
      auto count = NormalizeToBufferRegion(call->args[0])->region[0]->extent;
      Reset(buffer->data.get(),
            Bounds{0, RequireIntImm(count, "completion count")});
    } else if (IsDistWaitAnyLeaf(call)) {
      auto buffer = Downcast<BufferLoad>(call->args[5])->buffer;
      Reset(buffer->data.get(),
            Bounds{0, RequireIntImm(call->args[2], "completion count")});
    }
  }
  bool Mark(const Stmt &stmt) {
    bool found = false;
    if (const auto *seq = stmt.as<SeqStmtNode>()) {
      for (const Stmt &s : seq->seq)
        found |= Mark(s);
    } else if (const auto *op = stmt.as<IfThenElseNode>()) {
      found = Mark(op->then_case);
      if (op->else_case)
        found |= Mark(op->else_case.value());
      if (found)
        Collect(op->condition);
    } else if (const auto *op = stmt.as<ForNode>()) {
      found = Mark(op->body);
      if (found) {
        Collect(op->min);
        Collect(op->extent);
      }
    } else if (const auto *op = stmt.as<WhileNode>()) {
      found = Mark(op->body);
      if (found)
        Collect(op->condition);
    } else if (const auto *op = stmt.as<LetStmtNode>()) {
      found = Mark(op->body) || needed_vars_.count(op->var.get()) ||
              probes_.count(op->value.as<CallNode>());
      if (needed_vars_.count(op->var.get()))
        Collect(op->value);
    } else if (const auto *op = stmt.as<AttrStmtNode>())
      found = Mark(op->body);
    else if (const auto *op = stmt.as<AllocateNode>())
      found = Mark(op->body);
    else if (const auto *op = stmt.as<DeclBufferNode>())
      found = Mark(op->body);
    else if (const auto *op = stmt.as<AssertStmtNode>())
      found = Mark(op->body);
    else if (const auto *op = stmt.as<BlockRealizeNode>())
      found = Mark(op->block);
    else if (const auto *op = stmt.as<BlockNode>()) {
      found = Mark(op->body);
      if (op->init)
        found |= Mark(op->init.value());
    } else if (const auto *op = stmt.as<BufferStoreNode>())
      found = memory_.count(op->buffer->data.get());
    else if (const auto *op = stmt.as<EvaluateNode>()) {
      if (const auto *call = op->value.as<CallNode>())
        found = updates_.count(call) || probes_.count(call) || Writes(call);
    } else
      found = memory_proof_;
    if (found)
      relevant_.insert(stmt.get());
    return found;
  }
  class Resolver : public ExprMutator {
  public:
    explicit Resolver(ExpectedFinalBounds *owner, bool condition = false)
        : owner_(owner), integers_(&owner->analyzer_), condition_(condition) {}
    PrimExpr VisitExpr(const PrimExpr &expr) final {
      owner_->Work();
      PrimExpr value = ExprMutator::VisitExpr(expr);
      if (!(value.dtype().is_int() || value.dtype().is_uint() ||
            value.dtype().is_bool()))
        return value;
      if (!condition_ && !owner_->memory_proof_)
        return integers_.Normalize(value);
      auto model = integers_.Analyze(value);
      // A failed optional proof leaves the device guard in place. Mandatory
      // FLAGREG and non-negativity checks still require a valid model.
      return model.valid ? model.expr : Var("dist_condition", value.dtype());
    }
    PrimExpr VisitExpr_(const VarNode *op) final {
      auto it = owner_->bindings_.find(op);
      return it == owner_->bindings_.end() ? ffi::GetRef<PrimExpr>(op)
                                           : it->second;
    }
    PrimExpr VisitExpr_(const BufferLoadNode *op) final {
      Array<PrimExpr> indices;
      for (const PrimExpr &index : op->indices)
        indices.push_back(VisitExpr(index));
      return owner_->Read(op->buffer, indices);
    }
    PrimExpr VisitExpr_(const CallNode *op) final {
      if (op->op.same_as(builtin::if_then_else())) {
        PrimExpr condition = owner_->analyzer_.Simplify(VisitExpr(op->args[0]));
        if (is_one(condition))
          return VisitExpr(op->args[1]);
        if (is_zero(condition))
          return VisitExpr(op->args[2]);
        return Select(condition, VisitExpr(op->args[1]),
                      VisitExpr(op->args[2]));
      }
      return ExprMutator::VisitExpr_(op);
    }

  private:
    ExpectedFinalBounds *owner_;
    FiniteWidthInteger integers_;
    bool condition_;
  };
  PrimExpr Resolve(const PrimExpr &expr) {
    Work();
    return Resolver(this)(expr);
  }
  Bounds Eval(const PrimExpr &expr) {
    if (expr.dtype().is_uint() && expr.dtype().bits() == 64) {
      if (const auto *imm = expr.as<IntImmNode>(); imm && imm->value >= 0)
        return {imm->value, imm->value};
      if (const auto *call = expr.as<CallNode>();
          call && call->op.same_as(builtin::large_uint_imm()))
        return {0, kInf};
    }
    auto bound = analyzer_.const_int_bound(Resolve(expr));
    return {bound->min_value, bound->max_value};
  }
  PrimExpr Index(const Buffer &buffer, const Array<PrimExpr> &indices) {
    if (!buffer->strides.empty() || !is_zero(buffer->elem_offset))
      return Var("dist_index", DataType::Int(64));
    PrimExpr value = make_zero(DataType::Int(64));
    for (size_t i = 0; i < indices.size(); ++i)
      value = value * Cast(DataType::Int(64), buffer->shape[i]) +
              Cast(DataType::Int(64), indices[i]);
    return analyzer_.Simplify(Resolve(value));
  }
  bool SameView(const Memory &entry, const Buffer &buffer) {
    return entry.buffer->dtype == buffer->dtype &&
           StructuralEqual()(entry.buffer->shape, buffer->shape) &&
           StructuralEqual()(entry.buffer->strides, buffer->strides) &&
           StructuralEqual()(entry.buffer->elem_offset, buffer->elem_offset);
  }
  PrimExpr Read(const Buffer &buffer, const Array<PrimExpr> &indices) {
    auto found = memory_.find(buffer->data.get());
    if (found == memory_.end() || remote_.count(buffer->data.get()) ||
        !SameView(found->second, buffer))
      return Unknown(buffer->dtype).snapshot;
    auto &entry = found->second;
    PrimExpr index = Index(buffer, indices);
    if (const auto *i = index.as<IntImmNode>()) {
      if (i->value >= 0 && static_cast<size_t>(i->value) < entry.cells.size())
        return entry.cells[i->value].snapshot;
      return Unknown(buffer->dtype).snapshot;
    }
    for (const auto &[saved, value] : entry.reads)
      if (StructuralEqual()(saved, index))
        return value;
    Bounds range{kInf, kNegInf};
    for (const Cell &cell : entry.cells) {
      range.lo = std::min(range.lo, cell.range.lo);
      range.hi = std::max(range.hi, cell.range.hi);
    }
    PrimExpr value = Snapshot(range, buffer->dtype).snapshot;
    entry.reads.emplace_back(index, value);
    return value;
  }
  void Reset(const VarNode *data, const std::optional<Bounds> &range = {}) {
    auto found = memory_.find(data);
    if (found == memory_.end())
      return;
    auto &entry = found->second;
    entry.reads.clear();
    for (Cell &cell : entry.cells)
      cell = range ? Snapshot(*range, entry.buffer->dtype)
                   : Unknown(entry.buffer->dtype);
  }
  void Write(const Buffer &buffer, const Array<PrimExpr> &indices,
             Bounds value) {
    auto found = memory_.find(buffer->data.get());
    if (found == memory_.end())
      return;
    if (!SameView(found->second, buffer)) {
      Reset(buffer->data.get());
      return;
    }
    auto &entry = found->second;
    entry.reads.clear();
    PrimExpr index = Index(buffer, indices);
    if (const auto *i = index.as<IntImmNode>()) {
      if (i->value >= 0 && static_cast<size_t>(i->value) < entry.cells.size())
        entry.cells[i->value] = Snapshot(value, buffer->dtype);
    } else {
      Work(entry.cells.size());
      for (Cell &cell : entry.cells)
        cell = Snapshot({std::min(cell.range.lo, value.lo),
                         std::max(cell.range.hi, value.hi)},
                        buffer->dtype);
    }
  }
  void Grow(const Update &update) {
    Bounds delta = Eval(update.delta);
    if (!update.guards.empty()) {
      GrowMemory(update, delta);
      return;
    }
    nonnegative_ &= delta.lo >= 0;
    if (!update.flag)
      return;
    auto &entry = memory_.at(update.target->buffer->data.get());
    PrimExpr index = Index(update.target->buffer, update.target->indices);
    auto grow = [&](Cell &cell) {
      int64_t upper = cell.range.hi;
      upper = upper > 255 || delta.hi > 255 || delta.hi < 0
                  ? 256
                  : std::min<int64_t>(256, upper + delta.hi);
      // Only mathematical counter bounds are saturated; runtime storage/casts
      // and auxiliary integer values are unchanged.
      cell = Snapshot({0, upper}, entry.buffer->dtype);
      auto data = update.target->buffer->data.get();
      peaks_[data] = std::max(peaks_[data], upper);
    };
    entry.reads.clear();
    if (const auto *i = index.as<IntImmNode>()) {
      if (i->value >= 0 && static_cast<size_t>(i->value) < entry.cells.size())
        grow(entry.cells[i->value]);
    } else
      for (Cell &cell : entry.cells)
        grow(cell);
  }

  static int64_t MemoryGrowth(int64_t current, int64_t delta, int64_t count) {
    delta = std::max<int64_t>(0, delta);
    if (delta > 0 && count > (kMemoryLimit - current) / delta)
      return kMemoryLimit + 1;
    return current + count * delta;
  }

  Cell CheckedMemoryState(Bounds range, const Buffer &buffer) {
    if (definite_)
      ICHECK_LE(range.lo, kMemoryLimit)
          << "T.dist MEMORY cumulative expected exceeds " << kMemoryLimit
          << " for " << buffer->name;
    // A retained guard guarantees the stored value on the continuing path.
    return Snapshot({range.lo <= kMemoryLimit ? range.lo : 0,
                     std::min(range.hi, kMemoryLimit)},
                    buffer->dtype);
  }

  void GrowMemory(const Update &update, Bounds delta) {
    auto &entry = memory_.at(update.target->buffer->data.get());
    PrimExpr index = Index(update.target->buffer, update.target->indices);
    auto grow = [&](Cell &cell, bool exact) {
      int64_t upper = MemoryGrowth(cell.range.hi, delta.hi, 1);
      auto &guards = upper > kMemoryLimit ? unproven_guards_ : proven_guards_;
      guards.insert(update.guards.begin(), update.guards.end());
      int64_t lower =
          exact ? MemoryGrowth(cell.range.lo, delta.lo, 1) : cell.range.lo;
      cell = CheckedMemoryState({lower, upper}, entry.buffer);
    };
    entry.reads.clear();
    if (const auto *i = index.as<IntImmNode>()) {
      if (i->value >= 0 && static_cast<size_t>(i->value) < entry.cells.size())
        grow(entry.cells[i->value], true);
      else
        unproven_guards_.insert(update.guards.begin(), update.guards.end());
    } else {
      Work(entry.cells.size());
      for (Cell &cell : entry.cells)
        grow(cell, false);
    }
  }

  void ForgetLoop(const Stmt &body) {
    PostOrderVisit(body, [&](const ObjectRef &node) {
      if (const auto *store = node.as<BufferStoreNode>())
        Reset(store->buffer->data.get());
      if (const auto *alloc = node.as<AllocateNode>())
        Reset(alloc->buffer_var.get());
      if (const auto *call = node.as<CallNode>()) {
        if (auto it = updates_.find(call); it != updates_.end()) {
          for (const Update &update : it->second) {
            unproven_guards_.insert(update.guards.begin(), update.guards.end());
            Reset(update.target->buffer->data.get());
          }
        }
        for (const auto *data : LocalWrites(call))
          Reset(data);
      }
    });
  }

  void SummarizeMemoryLoop(const ForNode *loop, const Effect &body,
                           int64_t min_count, int64_t max_count) {
    State incoming = memory_;
    for (const auto *data : counters_)
      Reset(data, Bounds{0, 0});
    bool definite = definite_;
    definite_ &= min_count > 0;
    body();
    definite_ = definite;
    State increments = std::move(memory_);
    memory_ = std::move(incoming);
    std::unordered_set<const VarNode *> unproven;
    for (const auto *data : counters_) {
      auto &entry = memory_.at(data);
      entry.reads.clear();
      for (size_t i = 0; i < entry.cells.size(); ++i) {
        auto &cell = entry.cells[i];
        Bounds delta = increments.at(data).cells[i].range;
        Bounds range{MemoryGrowth(cell.range.lo, delta.lo, min_count),
                     MemoryGrowth(cell.range.hi, delta.hi, max_count)};
        if (range.hi > kMemoryLimit)
          unproven.insert(data);
        cell = CheckedMemoryState(range, entry.buffer);
      }
    }
    if (!unproven.empty())
      PostOrderVisit(loop->body, [&](const ObjectRef &node) {
        if (const auto *call = node.as<CallNode>()) {
          if (auto it = updates_.find(call); it != updates_.end())
            for (const auto &u : it->second)
              if (unproven.count(u.target->buffer->data.get()))
                unproven_guards_.insert(u.guards.begin(), u.guards.end());
        }
      });
  }
  void Join(const State &other) {
    for (auto &[data, entry] : memory_) {
      entry.reads.clear();
      const auto &cells = other.at(data).cells;
      Work(cells.size());
      for (size_t i = 0; i < cells.size(); ++i) {
        if (entry.cells[i].snapshot.same_as(cells[i].snapshot) &&
            entry.cells[i].range.hi == cells[i].range.hi)
          continue;
        Bounds range{std::min(entry.cells[i].range.lo, cells[i].range.lo),
                     std::max(entry.cells[i].range.hi, cells[i].range.hi)};
        entry.cells[i] = Snapshot(range, entry.buffer->dtype);
      }
    }
  }
  void Branch(const PrimExpr &expr, const Effect &yes, const Effect &no) {
    PrimExpr condition = analyzer_.Simplify(Resolver(this, true)(expr));
    if (is_one(condition)) {
      yes();
      return;
    }
    if (is_zero(condition)) {
      no();
      return;
    }
    State incoming = memory_;
    bool definite = definite_;
    definite_ = false;
    {
      With<arith::ConstraintContext> constraint(&analyzer_, condition);
      yes();
    }
    State left = std::move(memory_);
    memory_ = std::move(incoming);
    {
      With<arith::ConstraintContext> constraint(&analyzer_, Not(condition));
      no();
    }
    Join(left);
    definite_ = definite;
  }
  bool InvariantGrowth(const ForNode *loop) {
    bool invariant = true;
    auto inspect = [&](const PrimExpr &expr) {
      PostOrderVisit(expr, [&](const ObjectRef &node) {
        if (node.get() == loop->loop_var.get())
          invariant = false;
        if (const auto *load = node.as<BufferLoadNode>();
            load && counters_.count(load->buffer->data.get()))
          invariant = false;
      });
    };
    PostOrderVisit(loop->body, [&](const ObjectRef &node) {
      if (const auto *store = node.as<BufferStoreNode>();
          store && memory_.count(store->buffer->data.get()))
        invariant = false;
      else if (const auto *alloc = node.as<AllocateNode>();
               memory_proof_ && alloc && memory_.count(alloc->buffer_var.get()))
        invariant = false;
      else if (const auto *call = node.as<CallNode>()) {
        if (Writes(call))
          invariant = false;
        if (probes_.count(call))
          inspect(call->args[3]);
        auto it = updates_.find(call);
        if (it != updates_.end())
          for (const Update &u : it->second) {
            inspect(u.delta);
            for (const PrimExpr &index : u.target->indices)
              inspect(index);
          }
      } else if (const auto *branch = node.as<IfThenElseNode>();
                 branch && relevant_.count(branch))
        inspect(branch->condition);
      else if (const auto *nested = node.as<ForNode>();
               nested && relevant_.count(nested)) {
        inspect(nested->min);
        inspect(nested->extent);
        if (nested->step)
          inspect(nested->step.value());
      } else if (const auto *nested = node.as<WhileNode>();
                 nested && relevant_.count(nested))
        inspect(nested->condition);
      else if (const auto *let = node.as<LetStmtNode>();
               let && needed_vars_.count(let->var.get()))
        inspect(let->value);
    });
    return invariant;
  }
  Effect Build(const Stmt &stmt) {
    if (!relevant_.count(stmt.get()))
      return [] {};
    if (const auto *op = stmt.as<SeqStmtNode>()) {
      std::vector<Effect> effects;
      for (const Stmt &s : op->seq)
        if (relevant_.count(s.get()))
          effects.push_back(Build(s));
      return [this, effects] {
        for (const auto &f : effects) {
          Work();
          f();
        }
      };
    }
    if (const auto *op = stmt.as<IfThenElseNode>()) {
      auto yes = Build(op->then_case),
           no = op->else_case ? Build(op->else_case.value()) : Effect([] {});
      return [this, op, yes, no] {
        Work();
        Branch(op->condition, yes, no);
      };
    }
    if (const auto *op = stmt.as<ForNode>()) {
      auto body = Build(op->body);
      return [this, op, body] {
        // scf.for evaluates its bounds once on entry. Keep the resolved
        // expression and its constraints when the body changes that storage.
        PrimExpr entry_min = Resolve(op->min);
        PrimExpr entry_extent = Resolve(op->extent);
        PrimExpr entry_step =
            Resolve(op->step.value_or(make_const(op->min.dtype(), 1)));
        Bounds min = Eval(entry_min), extent = Eval(entry_extent);
        Bounds step = Eval(entry_step);
        bool bounded = step.lo == step.hi && step.lo > 0 && extent.hi != kInf;
        if (memory_proof_ && !bounded) {
          ForgetLoop(op->body);
          return;
        }
        ICHECK(bounded)
            << "T.dist cannot prove cumulative expected for loop bounds";
        int64_t count = extent.hi > 0 ? (extent.hi - 1) / step.lo + 1 : 0;
        if (count > 4096 && InvariantGrowth(op)) {
          if (memory_proof_) {
            int64_t lower_count =
                extent.lo > 0 ? (extent.lo - 1) / step.lo + 1 : 0;
            SummarizeMemoryLoop(op, body, lower_count, count);
            return;
          }
          State incoming = memory_;
          auto peaks = peaks_;
          for (const auto *data : counters_)
            for (Cell &cell : memory_.at(data).cells)
              cell = Snapshot({0, 0}, memory_.at(data).buffer->dtype);
          body();
          State increments = std::move(memory_);
          memory_ = std::move(incoming);
          peaks_ = std::move(peaks);
          for (const auto *data : counters_) {
            auto &cells = memory_.at(data).cells;
            for (size_t i = 0; i < cells.size(); ++i) {
              auto amount = increments.at(data).cells[i].range.hi;
              auto previous = cells[i].range.hi;
              int64_t upper =
                  previous > 255 || amount > 255 ||
                          (amount > 0 && count > (255 - previous) / amount)
                      ? 256
                      : previous + count * amount;
              cells[i] = Snapshot({0, upper}, memory_.at(data).buffer->dtype);
              peaks_[data] = std::max(peaks_[data], upper);
            }
          }
          return;
        }
        if (memory_proof_ && count > 0) {
          Bounds iv = Unknown(op->loop_var.dtype()).range;
          int64_t last_offset = (count - 1) * step.lo;
          if (count > 4096 || min.lo == kNegInf || min.lo < iv.lo ||
              min.hi == kInf || min.hi > iv.hi - last_offset) {
            ForgetLoop(op->body);
            return;
          }
        }
        ICHECK(count <= 4096)
            << "T.dist cannot prove cumulative expected for loop extent "
            << op->extent;
        auto saved = bindings_;
        for (int64_t i = 0; i < count; ++i) {
          Work();
          bindings_[op->loop_var.get()] =
              Snapshot({min.lo == kNegInf ? kNegInf : min.lo + i * step.lo,
                        min.hi == kInf ? kInf : min.hi + i * step.lo},
                       op->loop_var.dtype())
                  .snapshot;
          Branch(make_const(entry_extent.dtype(), i * step.lo) < entry_extent,
                 body, [] {});
        }
        bindings_ = std::move(saved);
      };
    }
    if (const auto *op = stmt.as<WhileNode>()) {
      bool grows = false, checks_probe = false;
      std::unordered_set<const VarNode *> writes;
      PostOrderVisit(op->body, [&](const ObjectRef &node) {
        if (const auto *call = node.as<CallNode>()) {
          grows |= updates_.count(call) != 0;
          checks_probe |= probes_.count(call) != 0;
          for (const auto *data : LocalWrites(call))
            writes.insert(data);
        }
        if (const auto *store = node.as<BufferStoreNode>())
          writes.insert(store->buffer->data.get());
      });
      if (grows) {
        auto body = Build(op->body);
        return [this, op, body] {
          // A scalar induction variable may make every condition decidable.
          // Reuse the numeric body summary, with a fixed iteration budget.
          for (size_t count = 0;; ++count) {
            Work();
            PrimExpr condition = analyzer_.Simplify(Resolve(op->condition));
            if (is_zero(condition))
              return;
            if (memory_proof_ && (!is_one(condition) || count == 4096)) {
              ForgetLoop(op->body);
              return;
            }
            ICHECK(is_one(condition) && count < 4096)
                << "T.dist cannot prove cumulative expected for a "
                   "data-dependent while";
            body();
          }
        };
      }
      // A read-only probe or completion consumer does not grow expected.
      // For unknown iteration counts, check signed deltas once with arbitrary
      // loop-carried values. No fact about an iteration survives the loop.
      auto check = checks_probe ? Build(op->body) : Effect{};
      return [this, writes, check] {
        for (const auto *data : writes)
          Reset(data);
        if (check) {
          check();
          for (const auto *data : writes)
            Reset(data);
        }
      };
    }
    if (const auto *op = stmt.as<LetStmtNode>()) {
      auto body = Build(op->body);
      return [this, op, body] {
        CheckProbe(op->value.as<CallNode>());
        auto saved = bindings_;
        if (needed_vars_.count(op->var.get()))
          bindings_[op->var.get()] =
              Snapshot(Eval(op->value), op->var.dtype()).snapshot;
        body();
        bindings_ = std::move(saved);
      };
    }
    if (const auto *op = stmt.as<BufferStoreNode>())
      return [this, op] {
        Work();
        Write(op->buffer, op->indices, Eval(op->value));
      };
    if (const auto *op = stmt.as<AllocateNode>()) {
      auto body = Build(op->body);
      return [this, op, body] {
        auto init = op->annotations.Get(tl::attr::kLocalVarInit);
        Reset(
            op->buffer_var.get(),
            init ? std::optional<Bounds>(Eval(Downcast<PrimExpr>(init.value())))
                 : std::nullopt);
        body();
      };
    }
    if (const auto *op = stmt.as<AttrStmtNode>()) {
      auto body = Build(op->body);
      return [this, op, body] {
        if (op->attr_key == tir::attr::thread_extent) {
          auto iv = Downcast<IterVar>(op->node);
          analyzer_.Bind(iv->var, Range::FromMinExtent(0, op->value), true);
        }
        body();
      };
    }
    if (const auto *op = stmt.as<DeclBufferNode>())
      return Build(op->body);
    if (const auto *op = stmt.as<AssertStmtNode>())
      return Build(op->body);
    if (const auto *op = stmt.as<BlockRealizeNode>())
      return Build(op->block);
    if (const auto *op = stmt.as<BlockNode>()) {
      auto body = Build(op->body);
      return [this, op, body] {
        if (memory_proof_ && op->init)
          ForgetLoop(op->init.value());
        if (auto init = op->annotations.Get(tl::attr::kLocalVarInit)) {
          for (const auto &[data, value] :
               Downcast<Map<Var, PrimExpr>>(init.value()))
            Reset(data.get(), Eval(value));
        }
        body();
      };
    }
    const auto *eval = stmt.as<EvaluateNode>();
    if (memory_proof_ && !eval)
      return [this, stmt] { ForgetLoop(stmt); };
    ICHECK(eval) << "Unsupported expected growth summary statement "
                 << stmt->GetTypeKey();
    const auto *call = eval->value.as<CallNode>();
    ICHECK(call);
    return [this, call] {
      Work();
      CheckProbe(call);
      auto it = updates_.find(call);
      if (it != updates_.end())
        for (const Update &u : it->second)
          Grow(u);
      Invalidate(call);
    };
  }

  void CheckProbe(const CallNode *call) {
    if (probes_.count(call)) {
      ICHECK_GE(Eval(call->args[3]).lo, 0)
          << "T.dist.test_signal cannot prove expected_delta is non-negative";
    }
  }

  Stmt source_;
  bool enabled_, memory_proof_, nonnegative_{true}, definite_{true};
  size_t work_{0};
  arith::Analyzer analyzer_;
  State memory_;
  std::unordered_set<const CallNode *> probes_;
  std::unordered_map<const CallNode *, std::vector<Update>> updates_;
  std::unordered_map<const VarNode *, PrimExpr> lets_, bindings_;
  std::unordered_set<const VarNode *> needed_vars_, counters_, remote_;
  std::unordered_set<const StmtNode *> relevant_;
  std::unordered_map<const VarNode *, int64_t> peaks_;
  std::unordered_set<const StmtNode *> proven_guards_, unproven_guards_;
};

class InjectDistSignalAdvance : public StmtExprMutator {
public:
  explicit InjectDistSignalAdvance(
      const PrimFunc &func,
      std::unordered_set<const EvaluateNode *> empty_submits)
      : empty_submits_(std::move(empty_submits)), bounds_(func),
        memory_bounds_(func, /*memory_proof=*/true),
        checked_value_(func->GetAttr<Bool>("tl.dist.checked_flagreg_value")
                           .value_or(Bool(false))) {}

  static PrimFunc
  Run(PrimFunc func,
      std::unordered_set<const EvaluateNode *> empty_submits = {}) {
    InjectDistSignalAdvance injector(func, std::move(empty_submits));
    Stmt body = injector(func->body);
    injector.bounds_.Check();
    auto proven = injector.memory_bounds_.ProveMemoryGuards();
    if (!proven.empty()) {
      class RemoveProvenGuards : public StmtExprMutator {
      public:
        explicit RemoveProvenGuards(
            const std::unordered_set<const StmtNode *> &proven)
            : proven_(proven) {}

      private:
        Stmt VisitStmt_(const EvaluateNode *op) final {
          if (proven_.count(op))
            return Evaluate(0);
          return StmtExprMutator::VisitStmt_(op);
        }
        const std::unordered_set<const StmtNode *> &proven_;
      };
      body = RemoveProvenGuards(proven)(body);
    }
    if (!body.same_as(func->body)) {
      func.CopyOnWrite()->body = std::move(body);
    }
    return func;
  }

private:
  // VALUE has one writer per endpoint. Check its software generation before
  // emitting an 8-bit assignment. INC has no corresponding sender counter.
  Stmt AdvanceGeneration(const DistSignalKindInfo &kind,
                         const BufferLoad &generation) const {
    auto dtype = generation.dtype();
    PrimExpr next = Cast(dtype, generation + make_const(dtype, 1));
    Stmt advance = BufferStore(generation->buffer, next, generation->indices);
    if (!checked_value_ || kind.update_mode != DistSignalUpdateMode::kValue)
      return advance;
    Stmt guard = Evaluate(Call(DataType::Handle(), dist_check_expected(),
                               {generation < make_const(dtype, 255)}));
    return SeqStmt::Flatten(Array<Stmt>{guard, advance});
  }

  Stmt VisitStmt_(const EvaluateNode *evaluate_node) final {
    const auto *call = evaluate_node->value.as<CallNode>();
    if (!call) {
      return StmtExprMutator::VisitStmt_(evaluate_node);
    }
    if (call->op.same_as(dist_batch_begin_())) {
      ICHECK(call->args.empty());
      return Evaluate(0);
    }
    if (call->op.same_as(dist_submit_())) {
      ICHECK(call->args.empty());
      if (empty_submits_.count(evaluate_node)) {
        return Evaluate(0);
      }
      return tvm::ffi::GetRef<Stmt>(evaluate_node);
    }
    if (call->op.same_as(dist_put_())) {
      if (!DistPutHasSignal(call))
        return tvm::ffi::GetRef<Stmt>(evaluate_node);
      const DistSignalKindInfo &kind =
          RequireDistSignalKindInfo(call->args[3], "signal kind");
      if (kind.update_mode == DistSignalUpdateMode::kIncrement) {
        return tvm::ffi::GetRef<Stmt>(evaluate_node);
      }
      BufferLoad generation = RequireLocalState(call->args[5], "generation");
      Stmt advance = AdvanceGeneration(kind, generation);
      Array<PrimExpr> args = call->args;
      if (generation.dtype() != kind.state_dtype) {
        args.Set(5, Cast(kind.state_dtype, generation));
      }
      Stmt send = Evaluate(
          Call(call->dtype, call->op, args, call->annotations, call->span));
      return SeqStmt::Flatten(Array<Stmt>{advance, send});
    }
    if (call->op.same_as(dist_signal_put_())) {
      ICHECK_EQ(call->args.size(), 4U);
      const DistSignalKindInfo &kind =
          RequireDistSignalKindInfo(call->args[1], "signal kind");
      if (kind.update_mode == DistSignalUpdateMode::kIncrement) {
        return tvm::ffi::GetRef<Stmt>(evaluate_node);
      }
      BufferLoad generation = RequireLocalState(call->args[3], "generation");
      Stmt advance = AdvanceGeneration(kind, generation);
      Array<PrimExpr> args = call->args;
      if (generation.dtype() != kind.state_dtype) {
        args.Set(3, Cast(kind.state_dtype, generation));
      }
      Stmt send = Evaluate(
          Call(call->dtype, call->op, args, call->annotations, call->span));
      return SeqStmt::Flatten(Array<Stmt>{advance, send});
    }
    if (call->op.same_as(dist_test_signal_())) {
      bounds_.RegisterProbe(call);
      return tvm::ffi::GetRef<Stmt>(evaluate_node);
    }
    if (call->op.same_as(dist_wait_signal_())) {
      const auto &kind =
          RequireDistSignalKindInfo(call->args[0], "signal kind");
      Array<PrimExpr> args = call->args;
      if (args[2].dtype() != kind.state_dtype) {
        args.Set(2, Cast(kind.state_dtype, args[2]));
      }
      return Evaluate(
          Call(call->dtype, call->op, args, call->annotations, call->span));
    }
    if (call->op.same_as(dist_expect_())) {
      ICHECK_EQ(call->args.size(), 2U);
      BufferLoad expected = RequireLocalState(call->args[0], "expected");
      return UpdateExpected(call, expected, call->args[1], const_true(),
                            [&](const PrimExpr &next) {
                              return BufferStore(expected->buffer, next,
                                                 expected->indices);
                            });
    }
    if (call->op.same_as(dist_completion_init_())) {
      return InitializeCompletion(call);
    }
    if (IsDistWaitAnyLeaf(call)) {
      Var index("dist_wait_any_index", DataType::Int(32));
      return LetStmt(index, evaluate_node->value,
                     ConsumeWaitAny(call, index, Evaluate(0)));
    }
    return StmtExprMutator::VisitStmt_(evaluate_node);
  }

  Stmt VisitStmt_(const LetStmtNode *let_node) final {
    const auto *call = let_node->value.as<CallNode>();
    if (call && call->op.same_as(dist_test_signal_()))
      bounds_.RegisterProbe(call);
    if (!call || !IsDistWaitAnyLeaf(call)) {
      return StmtExprMutator::VisitStmt_(let_node);
    }
    ICHECK_EQ(call->args.size(), 6U);
    Stmt body = VisitStmt(let_node->body);
    return LetStmt(let_node->var, let_node->value,
                   ConsumeWaitAny(call, let_node->var, body), let_node->span);
  }

  Stmt ConsumeWaitAny(const CallNode *call, const PrimExpr &index, Stmt body) {
    ICHECK_EQ(call->args.size(), 6U);
    BufferRegion pending = NormalizeToBufferRegion(call->args[4]);
    BufferLoad pending_count =
        RequireLocalState(call->args[5], "pending count");
    PrimExpr pending_index = pending->region[0]->min + index;
    Stmt consume = SeqStmt::Flatten(Array<Stmt>{
        BufferStore(pending->buffer, make_zero(pending->buffer->dtype),
                    {pending_index}),
        BufferStore(pending_count->buffer,
                    pending_count - make_const(pending_count->dtype, 1),
                    pending_count->indices),
    });
    // A miss leaves the completion intact. The caller still runs with -1.
    if (call->op.same_as(dist_try_wait_any_()))
      consume = IfThenElse(index >= 0, consume);
    return SeqStmt::Flatten(consume, body);
  }

  template <typename Store>
  Stmt UpdateExpected(const CallNode *call, const BufferLoad &current,
                      const PrimExpr &delta, const PrimExpr &advance,
                      Store store) {
    bool checked_value = false;
    if (checked_value_) {
      auto attr = call->annotations.Get(kDistExpectedSignalKindAttr);
      ICHECK(attr) << "Missing expected signal kind in LowerDistSync";
      checked_value =
          RequireDistSignalKindInfo(Downcast<PrimExpr>(attr.value()),
                                    "expected signal kind")
              .update_mode == DistSignalUpdateMode::kValue;
    }
    if (!is_zero(advance))
      bounds_.Register(call, current,
                       is_one(advance)
                           ? delta
                           : Select(advance, delta, make_zero(delta.dtype())),
                       checked_value);
    DataType dtype = current.dtype();
    auto next = [&](const PrimExpr &value) {
      PrimExpr typed_delta = CastDistStorage(dtype, value);
      return Cast(dtype,
                  current + (is_one(advance) ? typed_delta
                                             : Select(advance, typed_delta,
                                                      make_zero(dtype))));
    };
    if ((!checked_value && dtype != DataType::UInt(32)) || is_zero(delta) ||
        is_zero(advance))
      return store(next(delta));

    const uint32_t limit = checked_value ? 255 : UINT32_MAX;
    auto literal = FiniteWidthInteger::Literal(delta);
    if (literal && is_one(advance))
      ICHECK(*literal <= limit)
          << (checked_value
                  ? "T.dist FLAGREG cumulative expected exceeds 255"
                  : "T.dist MEMORY cumulative expected exceeds 4294967295");

    // Check the original delta against the remaining headroom. A widened sum
    // could still overflow if the delta is an arbitrary uint64 value.
    PrimExpr remaining = make_const(dtype, limit) - current;
    auto checked_store = [&](const PrimExpr &value) {
      PrimExpr fits = Cast(DataType::UInt(64), value) <=
                      Cast(DataType::UInt(64), remaining);
      Stmt guard = Evaluate(
          Call(DataType::Handle(), dist_check_expected(), {!advance || fits}));
      if (!checked_value)
        memory_bounds_.RegisterGuard(
            call, current, Select(advance, delta, make_zero(delta.dtype())),
            guard);
      return SeqStmt::Flatten(Array<Stmt>{guard, store(next(value))});
    };
    if (literal || delta.as<VarNode>())
      return checked_store(delta);
    Var checked_delta("signal_delta", delta.dtype());
    return LetStmt(checked_delta, delta, checked_store(checked_delta));
  }

  Stmt InitializeCompletion(const CallNode *call) {
    ICHECK_GE(call->args.size(), 6U);
    BufferRegion signal_expect = NormalizeToBufferRegion(call->args[0]);
    BufferRegion completion_expect = NormalizeToBufferRegion(call->args[1]);
    BufferRegion pending = NormalizeToBufferRegion(call->args[2]);
    BufferLoad pending_count =
        RequireLocalState(call->args[3], "pending count");
    PrimExpr advance_expected = call->args[4];
    ICHECK(advance_expected.dtype().is_bool());

    ICHECK_EQ(signal_expect->region.size(), 1U);
    ICHECK_EQ(completion_expect->region.size(), 1U);
    ICHECK_EQ(pending->region.size(), 1U);
    const auto *count_imm = signal_expect->region[0]->extent.as<IntImmNode>();
    ICHECK(count_imm);
    int64_t endpoint_count = count_imm->value;
    ICHECK_EQ(call->args.size(), static_cast<size_t>(5 + endpoint_count));
    const auto *completion_count =
        completion_expect->region[0]->extent.as<IntImmNode>();
    const auto *pending_extent = pending->region[0]->extent.as<IntImmNode>();
    ICHECK(completion_count && pending_extent);
    ICHECK_EQ(completion_count->value, endpoint_count);
    ICHECK_EQ(pending_extent->value, endpoint_count);

    Array<Stmt> statements;
    PrimExpr total = IntImm(DataType::Int(32), 0);
    for (int64_t index = 0; index < endpoint_count; ++index) {
      PrimExpr delta = call->args[5 + index];
      ICHECK(delta.dtype().is_int() || delta.dtype().is_uint());
      // Pending membership is based on the logical delta, independently of
      // the signal storage representation.
      PrimExpr active = delta > make_zero(delta.dtype());
      PrimExpr signal_index =
          signal_expect->region[0]->min + IntImm(DataType::Int(32), index);
      PrimExpr completion_index =
          completion_expect->region[0]->min + IntImm(DataType::Int(32), index);
      PrimExpr pending_index =
          pending->region[0]->min + IntImm(DataType::Int(32), index);
      BufferLoad current(signal_expect->buffer, {signal_index});
      statements.push_back(UpdateExpected(
          call, current, delta, advance_expected, [&](const PrimExpr &next) {
            return SeqStmt({
                BufferStore(completion_expect->buffer, next,
                            {completion_index}),
                BufferStore(signal_expect->buffer, next, {signal_index}),
            });
          }));
      statements.push_back(BufferStore(pending->buffer,
                                       Cast(pending->buffer->dtype, active),
                                       {pending_index}));
      total = total + Cast(DataType::Int(32), active);
    }
    statements.push_back(
        BufferStore(pending_count->buffer, total, pending_count->indices));
    return SeqStmt::Flatten(statements);
  }

  BufferLoad RequireLocalState(const PrimExpr &expr, const char *name) {
    const auto *load = expr.as<BufferLoadNode>();
    ICHECK(load) << "T.dist " << name << " state must be a BufferLoad, got "
                 << expr;
    ICHECK((load->dtype.is_int() || load->dtype.is_uint()) &&
           (load->dtype.bits() == 8 || load->dtype.bits() == 32 ||
            load->dtype.bits() == 64))
        << "T.dist " << name
        << " state must use an 8-, 32-, or 64-bit integer dtype";
    return tvm::ffi::GetRef<BufferLoad>(load);
  }

  std::unordered_set<const EvaluateNode *> empty_submits_;
  ExpectedFinalBounds bounds_;
  ExpectedFinalBounds memory_bounds_;
  const bool checked_value_;
};

// Explicit unrolling can reuse a whole Evaluate subtree. Queue analysis,
// expected-value accounting and batch emission key their results by CallNode,
// so each static occurrence of a dist operation needs its own identity.
// Keep the arguments (in particular signal and buffer identities) shared.
class DistCallNormalizer final : public StmtExprMutator {
  Stmt VisitStmt_(const ForNode *op) final {
    // Drop unreachable appends along with their other effects before
    // deciding which submit sites are empty.
    if (is_zero(op->extent) && StaticSerialTripCount(op) == 0)
      return Evaluate(0);
    return StmtExprMutator::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    PrimExpr expr = StmtExprMutator::VisitExpr_(op);
    if (IsDistWaitAnyLeaf(op)) {
      // Restore the counter load for state analysis and ConsumeWaitAny.
      // Rebuilding the call also gives each unrolled occurrence its own
      // identity.
      const auto *call = expr.as<CallNode>();
      ICHECK_EQ(call->args.size(), 6U);
      if (const auto *addr = call->args[5].as<CallNode>()) {
        ICHECK(addr->op.same_as(builtin::address_of()));
        ICHECK_EQ(addr->args.size(), 1U);
        ICHECK(addr->args[0].as<BufferLoadNode>());
        auto args = call->args;
        args.Set(5, addr->args[0]);
        return Call(call->dtype, call->op, args, call->annotations, call->span);
      }
      ICHECK(call->args[5].as<BufferLoadNode>());
    }
    if (IsLeafDistOp(op) && !seen_.insert(op).second && expr.get() == op) {
      return Call(op->dtype, op->op, op->args, op->annotations, op->span);
    }
    return expr;
  }

  std::unordered_set<const CallNode *> seen_;
};

PrimFunc Run(PrimFunc func) {
  if (!IsMultiRank(func)) {
    return func;
  }
  DistOpDetector detector(/*high_level=*/false);
  if (!detector.Detect(func->body)) {
    return func;
  }
  func.CopyOnWrite()->body = DistCallNormalizer()(func->body);
  StaticBatchCapacity::Check(func->body);
  DistQueueValidator::Result queue = DistQueueValidator::Validate(func);
  // Inject at the recorded nodes before signal lowering rebuilds the tree.
  if (!queue.returns_needing_wait.empty() ||
      !queue.core_exits_needing_wait.empty() ||
      !queue.evaluates_needing_wait.empty() ||
      !queue.stores_needing_wait.empty() ||
      !queue.allocations_needing_wait.empty() ||
      !queue.for_loops_needing_wait.empty() ||
      !queue.while_loops_needing_wait.empty()) {
    func = InjectDistSenderWait::Run(std::move(func), queue);
  }
  func = InjectDistSignalAdvance::Run(std::move(func),
                                      std::move(queue.empty_submits));
  return func;
}

} // namespace

tvm::transform::Pass LowerDistSync() {
  auto pass_func = [](PrimFunc func, const IRModule &,
                      const tvm::transform::PassContext &) {
    return Run(std::move(func));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.LowerDistSync", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.LowerDistSync", LowerDistSync);
}

} // namespace tl
} // namespace tvm
