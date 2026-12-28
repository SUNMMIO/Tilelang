/*!
 * \file resolve_sunmmio_reuse_groups.cc
 * \brief Plan explicitly shared, zero-offset A/W storage after bank selection.
 */
#include <npuir/SDK/DeviceQuery.h>

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>

#include <map>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include "../layout/cute_layout.h"
#include "../op/builtin.h"
#include "../op/comm.h"
#include "../op/utils.h"
#include "../target/sunmmio_utils.h"

namespace tvm::tl {
namespace {
using namespace tir;

struct Group {
  String name;
  String bank;
  const VarNode *backing{nullptr};
  int64_t bytes{0};
};

struct Member {
  int group;
  Array<PrimExpr> shape;
};
using Members = std::unordered_map<const VarNode *, Member>;

// Use the physical layout span (including padding), not the logical tensor
// volume. A compact allocation without a layout uses its declared extents.
int64_t StorageBytes(const AllocateNode *op, const Layout &layout,
                     int64_t capacity) {
  auto extent = [&](const PrimExpr &expr) {
    auto n = as_const_int(expr);
    ICHECK(n && *n > 0) << "reuse_group requires static positive extents for "
                        << op->buffer_var;
    return *n;
  };
  ICHECK(op->dtype == DataType::BFloat(16))
      << "reuse_group requires BF16 for " << op->buffer_var;
  int64_t bytes = op->dtype.bytes();
  for (auto dim : op->extents) {
    int64_t n = extent(dim);
    ICHECK_LE(n, capacity / bytes)
        << "reuse_group panel " << op->buffer_var << " exceeds bank capacity "
        << capacity << " bytes";
    bytes *= n;
  }
  if (layout.defined()) {
    const auto *cute = layout.as<CuteLayoutNode>();
    ICHECK(cute) << "reuse_group requires a SunMMIO layout for "
                 << op->buffer_var;
    auto elements = extent(cute->GetStorageSize());
    ICHECK_LE(elements, capacity / op->dtype.bytes())
        << "reuse_group layout of " << op->buffer_var
        << " exceeds bank capacity " << capacity << " bytes";
    ICHECK_GE(elements * op->dtype.bytes(), bytes)
        << "reuse_group layout cannot cover " << op->buffer_var;
    bytes = elements * op->dtype.bytes();
  }
  return bytes;
}

// A unit wait protects in-flight accesses but cannot resurrect overwritten
// contents. Only a proven complete write can change a group's current owner.
class CheckOwnership : public StmtExprVisitor {
public:
  CheckOwnership(const Members &members, const std::vector<Group> &groups,
                 SunmmioMeshConfig mesh)
      : members_(members), groups_(groups), owners_(groups.size()),
        mesh_(mesh) {}

private:
  using State = std::vector<const VarNode *>;
  const Members &members_;
  const std::vector<Group> &groups_;
  State owners_;
  SunmmioMeshConfig mesh_;
  Var core_;
  arith::Analyzer analyzer_;

  // Each core of an all-gather writes a different slice. Prove coverage
  // symbolically along the collective axis, including the participant masks.
  bool FullGather(const CallNode *call, const BufferRegion &dst) {
    if (!core_.defined() || call->args.size() != kBroadcastArgCount + 1 ||
        !ParseSunmmioOdmaUnitExpr(call->args.back())) {
      return false;
    }
    auto direction = as_const_int(call->args[kBroadcastArgDirection]);
    if (!direction || (*direction != 0 && *direction != 1))
      return false;
    bool row = *direction == 0;
    int count = row ? mesh_.ncol : mesh_.nrow;
    int64_t mask =
        count == 64 ? -1 : static_cast<int64_t>((uint64_t{1} << count) - 1);
    for (int i : {kBroadcastArgSendMask, kBroadcastArgRecvMask,
                  kBroadcastArgBarrierPeerMask}) {
      if (!is_const_int(call->args[i], mask))
        return false;
    }
    if (!is_const_int(call->args[kBroadcastArgLaneMask], -1))
      return false;
    PrimExpr lane =
        row ? floormod(core_, mesh_.ncol) : floordiv(core_, mesh_.ncol);
    int slices = 0;
    for (size_t i = 0; i < dst->region.size(); ++i) {
      const auto &r = dst->region[i];
      const PrimExpr &size = dst->buffer->shape[i];
      if (is_zero(r->min) && analyzer_.CanProveEqual(r->extent, size))
        continue;
      if (!analyzer_.CanProveEqual(r->extent * count, size) ||
          !analyzer_.CanProveEqual(r->min, lane * r->extent))
        return false;
      ++slices;
    }
    // A singleton collective writes the entire destination without slicing.
    return count == 1 ? slices == 0 : slices == 1;
  }

  static bool IsPanel(const BufferRegion &dst, const Member &member) {
    // A full write through an offset or smaller view does not define the
    // complete panel. Keep such views out of zero-offset reuse.
    return is_zero(dst->buffer->elem_offset) &&
           dst->region.size() == member.shape.size() &&
           StructuralEqual()(member.shape, dst->buffer->shape);
  }

  bool FullWrite(const CallNode *call, const BufferRegion &dst,
                 const Member &member) {
    if (!IsPanel(dst, member))
      return false;
    if (call->op.same_as(broadcast_()))
      return FullGather(call, dst);
    for (size_t i = 0; i < dst->region.size(); ++i) {
      const auto &r = dst->region[i];
      if (!is_zero(r->min) ||
          !analyzer_.CanProveEqual(r->extent, dst->buffer->shape[i]))
        return false;
    }
    return true;
  }

  void VisitTransferInputs(const CallNode *call, const BufferRegion &dst) {
    VisitExpr(call->args[0]);
    for (const auto &range : dst->region) {
      VisitExpr(range->min);
      VisitExpr(range->extent);
    }
    for (size_t i = 2; i < call->args.size(); ++i)
      VisitExpr(call->args[i]);
  }

  // A layout-changing batched copy lowers to consecutive whole matrices.
  // Only accept the exact sequence [0, batch) in one straight-line region.
  // Neither owner is readable during the handoff.
  void VisitStmt_(const SeqStmtNode *seq) final {
    for (size_t i = 0; i < seq->seq.size(); ++i) {
      auto dma = [&](size_t index) -> const CallNode * {
        const auto *eval = seq->seq[index].as<EvaluateNode>();
        const auto *call = eval ? eval->value.as<CallNode>() : nullptr;
        return call && call->op.same_as(dma_copy()) ? call : nullptr;
      };
      const auto *first = dma(i);
      if (!first) {
        VisitStmt(seq->seq[i]);
        continue;
      }
      auto dst = NormalizeToBufferRegion(first->args[1]);
      const auto *var = dst->buffer->data.get();
      auto it = members_.find(var);
      if (it == members_.end() || owners_[it->second.group] == var ||
          it->second.shape.size() != 3 || !IsPanel(dst, it->second) ||
          !is_one(dst->region[0]->extent)) {
        VisitStmt(seq->seq[i]);
        continue;
      }
      const auto &member = it->second;
      size_t batch = *as_const_int(member.shape[0]);
      auto &owner = owners_[member.group];
      owner = nullptr;
      for (size_t b = 0; b < batch; ++b) {
        const auto *call = i + b < seq->seq.size() ? dma(i + b) : nullptr;
        ICHECK(call) << "reuse_group needs a full write before switching to "
                     << var->name_hint;
        auto slice = NormalizeToBufferRegion(call->args[1]);
        ICHECK(
            slice->buffer.same_as(dst->buffer) &&
            is_const_int(slice->region[0]->min, b) &&
            is_one(slice->region[0]->extent) &&
            is_zero(slice->region[1]->min) && is_zero(slice->region[2]->min) &&
            analyzer_.CanProveEqual(slice->region[1]->extent,
                                    member.shape[1]) &&
            analyzer_.CanProveEqual(slice->region[2]->extent, member.shape[2]))
            << "reuse_group needs a full write before switching to "
            << var->name_hint;
        VisitTransferInputs(call, slice);
      }
      owner = var;
      i += batch - 1;
    }
  }

  void VisitExpr_(const CallNode *call) final {
    if (call->op.same_as(dma_copy()) || call->op.same_as(broadcast_()) ||
        call->op.same_as(sunmmio_layout_transform()) ||
        call->op.same_as(sunmmio_transpose())) {
      auto dst = NormalizeToBufferRegion(call->args[1]);
      const VarNode *var = dst->buffer->data.get();
      auto it = members_.find(var);
      if (it != members_.end()) {
        VisitTransferInputs(call, dst);
        int id = it->second.group;
        ICHECK(owners_[id] == var || FullWrite(call, dst, it->second))
            << "reuse_group '" << groups_[id].name << "' bank "
            << groups_[id].bank << " needs a full write before switching to "
            << var->name_hint;
        owners_[id] = var;
        return;
      }
    }
    StmtExprVisitor::VisitExpr_(call);
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    const auto *var = op->buffer->data.get();
    auto it = members_.find(var);
    if (it != members_.end()) {
      int id = it->second.group;
      ICHECK(owners_[id] == var)
          << "reuse_group '" << groups_[id].name << "' bank "
          << groups_[id].bank << " read of " << var->name_hint
          << " without a full refill; current owner: "
          << (owners_[id] ? owners_[id]->name_hint : String("unknown"));
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const VarNode *op) final {
    ICHECK(!members_.count(op))
        << "reuse_group cannot track an escaping pointer: " << op->name_hint;
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    ICHECK(!members_.count(op->buffer->data.get()))
        << "reuse_group does not support scalar writes to " << op->buffer->name;
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    Var previous = core_;
    if (op->attr_key == tir::attr::thread_extent) {
      auto iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "blockIdx.x" &&
          is_const_int(op->value, mesh_.nrow * mesh_.ncol))
        core_ = iv->var;
    }
    StmtExprVisitor::VisitStmt_(op);
    core_ = previous;
  }

  static State Join(State a, const State &b) {
    for (size_t i = 0; i < a.size(); ++i)
      if (a[i] != b[i])
        a[i] = nullptr;
    return a;
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    VisitExpr(op->condition);
    State entry = owners_;
    VisitStmt(op->then_case);
    State yes = std::exchange(owners_, entry);
    if (op->else_case)
      VisitStmt(op->else_case.value());
    owners_ = Join(yes, owners_);
  }

  void VisitStmt_(const ForNode *op) final {
    VisitExpr(op->min);
    VisitExpr(op->extent);
    if (op->step)
      VisitExpr(op->step.value());
    if (is_zero(op->extent))
      return;
    State entry = owners_;
    VisitStmt(op->body);
    if (is_one(op->extent))
      return;
    // The only transfers are identity, a full definition, or unknown. A
    // second visit with the joined entry detects reads of a previous owner.
    if (entry != owners_) {
      owners_ = Join(entry, owners_);
      VisitStmt(op->body);
    }
    if (!analyzer_.CanProve(op->extent > 0))
      owners_ = Join(entry, owners_);
  }

  void VisitStmt_(const WhileNode *op) final {
    State entry = owners_;
    VisitExpr(op->condition);
    VisitStmt(op->body);
    owners_ = Join(entry, owners_);
    VisitExpr(op->condition);
    VisitStmt(op->body);
    owners_ = Join(entry, owners_);
  }
};

class ReusePlanner : public StmtExprMutator {
public:
  PrimFunc Resolve(PrimFunc f) {
    std::vector<const AllocateNode *> allocations;
    PreOrderVisit(f->body, [&](const ObjectRef &node) {
      if (const auto *op = node.as<AllocateNode>()) {
        if (op->annotations.count(attr::kSunmmioAllocReuseGroup))
          allocations.push_back(op);
      }
      return node.as<StmtNode>() != nullptr;
    });
    if (allocations.empty())
      return f;
    std::unordered_map<const VarNode *, Layout> layouts;
    if (auto map = f->GetAttr<Map<Buffer, Layout>>(attr::kLayoutMap)) {
      for (const auto &[buffer, layout] : map.value()) {
        layouts[buffer->data.get()] = layout;
      }
    }
    auto device = npuir::sdk::DeviceQuery::forName("a4e").value();
    // Declaration order breaks ties, independent of hash table iteration.
    std::map<std::tuple<String, String, String>, int> keys;
    for (const AllocateNode *op : allocations) {
      auto name =
          Downcast<String>(op->annotations.at(attr::kSunmmioAllocReuseGroup));
      auto bank = op->annotations.Get(attr::kSunmmioAllocPingPong);
      auto *ptr = op->buffer_var->type_annotation.as<PointerTypeNode>();
      ICHECK(ptr && (ptr->storage_scope == kSunmmioScopeASRAM ||
                     ptr->storage_scope == kSunmmioScopeWSRAM))
          << "reuse_group requires shared.asram or shared.wsram";
      auto scope = ptr->storage_scope;
      ICHECK(bank && !name.empty())
          << "reuse_group requires a name and explicit bank";
      String phase = Downcast<String>(bank.value());
      ICHECK(phase == "ping" || phase == "pong") << "invalid reuse_group bank";
      const VarNode *var = op->buffer_var.get();
      auto [pos, added] =
          keys.emplace(std::make_tuple(scope, phase, name), groups_.size());
      if (added)
        groups_.push_back({name, phase});
      int id = pos->second;
      const bool unique = members_.emplace(var, Member{id, op->extents}).second;
      ICHECK(unique) << "reuse_group requires a unique allocation for "
                     << var->name_hint;
      Group &group = groups_[id];
      int64_t bytes = StorageBytes(op, layouts[var],
                                   scope == kSunmmioScopeASRAM
                                       ? device.getAsramSizeBytes()
                                       : device.getWsramSizeBytes());
      if (bytes > group.bytes) {
        group.backing = var;
        group.bytes = bytes;
      }
    }
    auto mesh = GetSunmmioMeshConfig(f->GetAttr<Target>(tvm::attr::kTarget));
    CheckOwnership check(members_, groups_, mesh);
    check(f->body);
    f.CopyOnWrite()->body = VisitStmt(f->body);
    return WithAttr(std::move(f), attr::kSunmmioReuseGroupCount,
                    Integer(groups_.size()));
  }

private:
  Stmt VisitStmt_(const AllocateNode *op) final {
    auto alloc = Downcast<Allocate>(StmtExprMutator::VisitStmt_(op));
    auto it = members_.find(op->buffer_var.get());
    if (it == members_.end())
      return alloc;
    const Group &group = groups_[it->second.group];
    auto &annotations = alloc.CopyOnWrite()->annotations;
    annotations.Set(attr::kSunmmioReuseGroupId, Integer(it->second.group));
    annotations.Set(attr::kSunmmioReuseBytes, Integer(group.bytes));
    annotations.Set(attr::kSunmmioReuseBacking,
                    Bool(op->buffer_var.get() == group.backing));
    return alloc;
  }

  Members members_;
  std::vector<Group> groups_;
};
} // namespace

tvm::transform::Pass ResolveSunmmioReuseGroups() {
  return tir::transform::CreatePrimFuncPass(
      [](tir::PrimFunc f, const IRModule &, tvm::transform::PassContext) {
        return ReusePlanner().Resolve(std::move(f));
      },
      0, "tl.ResolveSunmmioReuseGroups", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef().def("tl.transform.ResolveSunmmioReuseGroups",
                                   ResolveSunmmioReuseGroups);
}
} // namespace tvm::tl
