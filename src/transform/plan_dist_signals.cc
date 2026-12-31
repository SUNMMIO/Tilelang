/*!
 * \file tl/transform/plan_dist_signals.cc
 * \brief Plan and validate Rank-level communication signal resources.
 */

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/transform.h>

#include <algorithm>
#include <array>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../op/utils.h"
#include "../support/finite_width_integer.h"
#include "dist_transform_utils.h"

namespace tvm {
namespace tl {

using namespace tir;
using namespace tir::transform;
using namespace dist_transform;

namespace {

// Check placement independently of signal resource collection. Even a loop
// containing only submit/wait operations must respect the pipeline boundary.
void ValidateDistPlacement(const PrimFunc &func) {
  class Validator : public StmtExprVisitor {
  private:
    // Dynamic signal indices are sampled and checked once per statement.
    // A probe in a while condition or lazy operand could run zero or many
    // times, so it must be the entire RHS of a LetStmt or Evaluate.
    void VisitStmt(const Stmt &stmt) final {
      const auto *parent = probe_site_;
      probe_site_ = nullptr;
      if (const auto *let = stmt.as<LetStmtNode>())
        probe_site_ = let->value.as<CallNode>();
      else if (const auto *eval = stmt.as<EvaluateNode>())
        probe_site_ = eval->value.as<CallNode>();
      StmtExprVisitor::VisitStmt(stmt);
      probe_site_ = parent;
    }

    void VisitStmt_(const ForNode *op) final {
      auto stages = op->annotations.Get("num_stages");
      bool pipelined = false;
      if (stages) {
        const auto *count = stages.value().as<IntImmNode>();
        ICHECK(count)
            << "T.Pipelined num_stages must be a compile-time integer";
        pipelined = count->value > 0;
      }
      pipeline_depth_ += pipelined;
      StmtExprVisitor::VisitStmt_(op);
      pipeline_depth_ -= pipelined;
    }

    void VisitExpr_(const CallNode *call) final {
      if (call->op.same_as(dist_test_signal())) {
        ICHECK(call == probe_site_)
            << "Assign T.dist.test_signal to a separate variable before use; "
               "inline probes are not supported";
        ICHECK_EQ(call->args.size(), 2U);
        auto dtype = call->args[1].dtype();
        ICHECK(call->dtype == DataType::Bool() && dtype.lanes() == 1 &&
               (dtype.is_int() || dtype.is_uint()) &&
               (dtype.bits() == 8 || dtype.bits() == 16 || dtype.bits() == 32))
            << "T.dist.test_signal requires a boolean result and a scalar "
               "8-, 16- or 32-bit integer expected_delta";
      }
      ICHECK(pipeline_depth_ == 0 ||
             (!IsHighDistOp(call) && !IsLeafDistOp(call)))
          << "T.dist operations are not supported inside "
             "T.Pipelined(num_stages > 0); move communication, submit and "
             "waits outside the pipelined loop. Found "
          << call->op;
      StmtExprVisitor::VisitExpr_(call);
    }

    const CallNode *probe_site_{nullptr};
    int pipeline_depth_{0};
  };
  Validator()(func->body);
}

void ValidateSignalArgs(const CallNode *call, size_t kind_arg,
                        size_t index_arg) {
  const DistSignalKindInfo &kind =
      RequireDistSignalKindInfo(call->args[kind_arg], "signal kind");
  int64_t index = RequireIntImm(call->args[index_arg], "signal index");
  ICHECK_GE(index, 0);
  if (kind.capacity >= 0) {
    ICHECK_LT(index, kind.capacity)
        << kind.name << " signal index must be in [0, " << kind.capacity
        << "), got " << index;
  }
}

void ValidateStaticRegion(const BufferRegion &region, const char *op_name,
                          const char *operand_name, bool allow_dram) {
  bool valid_scope = region->buffer.scope() == kSunmmioScopeRSRAM ||
                     (allow_dram && IsDramScope(region->buffer.scope()));
  ICHECK(valid_scope)
      << op_name << " " << operand_name << " must use shared.rsram"
      << (allow_dram ? " or global/DRAM" : "") << ", got "
      << region->buffer.scope()
      << (allow_dram
              ? ""
              : "; use T.copy to move the array to RSRAM before passing it");
  for (const Range &range : region->region) {
    ICHECK(range->extent.as<IntImmNode>())
        << op_name << " " << operand_name
        << " region must have static extents, got " << region;
  }
}

void ValidateStaticTransfer(const BufferRegion &src, const BufferRegion &dst,
                            const char *op_name) {
  ValidateStaticRegion(src, op_name, "source", /*allow_dram=*/true);
  ValidateStaticRegion(dst, op_name, "destination", /*allow_dram=*/true);
}

int64_t StaticElementCount(const BufferRegion &region) {
  int64_t count = 1;
  for (const Range &range : region->region) {
    count *= range->extent.as<IntImmNode>()->value;
  }
  return count;
}

const char *DestinationScopeName(DistSignalScope scope) {
  switch (scope) {
  case DistSignalScope::kSram:
    return "shared.rsram";
  case DistSignalScope::kDram:
    return "global/DRAM";
  }
  return "unknown";
}

DistSignalScope ClassifyDestinationScope(const BufferRegion &region,
                                         const char *op_name) {
  const ffi::String &scope = region->buffer.scope();
  if (scope == kSunmmioScopeRSRAM) {
    return DistSignalScope::kSram;
  }
  if (IsDramScope(scope)) {
    return DistSignalScope::kDram;
  }
  ICHECK(false) << op_name
                << " destination must use shared.rsram or global/DRAM, got "
                << scope;
  return DistSignalScope::kSram;
}

struct DistSignalRecord {
  Var var;
  std::string requested_kind;
  std::string requested_expect;
  int64_t logical_id;
  std::optional<DistSignalScope> destination_scope;
  bool has_payload_use{false};
  bool has_signal_only_use{false};
  bool requires_increment{false};
  int64_t generation_cost{1};
  bool has_plain_wait{false};
  bool has_manual_expect{false};
  bool has_protocol_expect{false};
  bool has_auto_completion{false};
  bool used{false};
  std::string resolved_expect;
  const DistSignalKindInfo *resolved_kind{nullptr};
  int64_t resolved_index{-1};
};

struct DistSignalGroupRecord {
  Var var;
  std::string requested_kind;
  std::string requested_expect;
  int64_t logical_id;
  int64_t count;
  std::optional<DistSignalScope> destination_scope;
  bool has_payload_use{false};
  bool has_signal_only_use{false};
  bool requires_increment{false};
  int64_t generation_cost{1};
  bool has_plain_wait{false};
  bool has_manual_expect{false};
  bool has_protocol_expect{false};
  bool has_auto_completion{false};
  bool used{false};
  std::string resolved_expect;
  const DistSignalKindInfo *resolved_kind{nullptr};
  int64_t resolved_base{-1};
};

class DistSignalUseCollector : public StmtExprVisitor {
public:
  void Collect(const Stmt &stmt) { VisitStmt(stmt); }

  std::vector<DistSignalRecord> &Records() { return records_; }
  std::vector<DistSignalGroupRecord> &Groups() { return groups_; }

private:
  void VisitStmt_(const LetStmtNode *let_node) final {
    const auto *call = let_node->value.as<CallNode>();
    if (call && call->op.same_as(dist_signal_group_decl())) {
      ICHECK_EQ(call->args.size(), 4U);
      std::string requested_kind =
          RequireStringImm(call->args[0], "requested signal-group kind");
      std::string requested_expect =
          RequireStringImm(call->args[3], "requested signal-group expect mode");
      int64_t logical_id =
          RequireIntImm(call->args[1], "logical signal-group id");
      int64_t count = RequireIntImm(call->args[2], "signal-group count");
      ICHECK(requested_kind == kAutoSignalKind ||
             FindDistSignalKindInfo(requested_kind))
          << "Unsupported requested T.dist signal-group kind "
          << requested_kind;
      ICHECK_GE(logical_id, 0);
      ICHECK_GT(count, 0);
      ICHECK(requested_expect == "infer" || requested_expect == "auto" ||
             requested_expect == "manual")
          << "Unsupported T.dist signal-group expect mode " << requested_expect;
      ICHECK(!logical_ids_.count(logical_id))
          << "Duplicate logical T.dist signal id " << logical_id;
      size_t group_index = groups_.size();
      groups_.push_back(DistSignalGroupRecord{
          let_node->var, requested_kind, requested_expect, logical_id, count});
      logical_ids_.emplace(logical_id, group_index);
      active_groups_.emplace(let_node->var.get(), group_index);
      VisitStmt(let_node->body);
      active_groups_.erase(let_node->var.get());
      return;
    }
    if (!call || !call->op.same_as(dist_signal_decl())) {
      StmtExprVisitor::VisitStmt_(let_node);
      return;
    }
    ICHECK_EQ(call->args.size(), 3U);
    std::string requested_kind =
        RequireStringImm(call->args[0], "requested signal kind");
    std::string requested_expect =
        RequireStringImm(call->args[2], "requested signal expect mode");
    int64_t logical_id = RequireIntImm(call->args[1], "logical signal id");
    ICHECK(requested_kind == kAutoSignalKind ||
           FindDistSignalKindInfo(requested_kind))
        << "Unsupported requested T.dist signal kind " << requested_kind;
    ICHECK_GE(logical_id, 0);
    ICHECK(requested_expect == "infer" || requested_expect == "auto" ||
           requested_expect == "manual")
        << "Unsupported T.dist signal expect mode " << requested_expect;
    ICHECK(!logical_ids_.count(logical_id))
        << "Duplicate logical T.dist signal id " << logical_id;

    size_t record_index = records_.size();
    records_.push_back(DistSignalRecord{let_node->var, requested_kind,
                                        requested_expect, logical_id});
    logical_ids_.emplace(logical_id, record_index);
    active_.emplace(let_node->var.get(), record_index);
    VisitStmt(let_node->body);
    active_.erase(let_node->var.get());
  }

  void VisitExpr_(const CallNode *call) final {
    if (call->op.same_as(DistPutOp::Get())) {
      ICHECK_EQ(call->args.size(), 6U);
      const auto *route = call->args[4].as<CallNode>();
      if (route && route->op.same_as(dist_local_row_route())) {
        ICHECK(call->annotations.count(kDistCompilerRegionAttr));
        ICHECK_EQ(route->args.size(), 2U);
        ICHECK(route->args[0].dtype().is_bool() &&
               route->args[1].dtype().is_bool());
      } else if (!IsDistNoSignal(call->args[4])) {
        RegisterUse(call->args[4], NormalizeToBufferRegion(call->args[1]),
                    "T.dist.put");
      }
    } else if (call->op.same_as(dist_wait_signal())) {
      ICHECK_EQ(call->args.size(), 1U);
      RegisterSignalWait(call->args[0], "T.dist.wait_signal");
    } else if (call->op.same_as(dist_wait_signal_delta()) ||
               call->op.same_as(dist_test_signal())) {
      ICHECK_EQ(call->args.size(), 2U);
      RegisterSignalExpectedWait(call->args[0], call->args[1],
                                 call->op.same_as(dist_test_signal()));
    } else if (call->op.same_as(dist_rank_routed_put())) {
      ICHECK_EQ(call->args.size(), 6U);
      RegisterUse(call->args[4], NormalizeToBufferRegion(call->args[1]),
                  "T.dist.routed_put");
    } else if (call->op.same_as(dist_routed_put())) {
      ICHECK_EQ(call->args.size(), 5U);
      RegisterUse(call->args[3], NormalizeToBufferRegion(call->args[1]),
                  "T.dist.routed_put");
    } else if (call->op.same_as(dist_wait_all())) {
      ICHECK_EQ(call->args.size(), 1U);
      RegisterGroupWait(call->args[0], "T.dist.wait_all");
    } else if (call->op.same_as(dist_wait_signals())) {
      ICHECK_EQ(call->args.size(), 2U);
      RegisterGroupExpectedWait(call->args[0], call->args[1]);
    } else if (call->op.same_as(dist_completion())) {
      ICHECK(call->args.size() == 2U || call->args.size() == 3U);
      std::string mode =
          RequireStringImm(call->args.back(), "completion expect mode");
      if (mode == "manual") {
        ICHECK_EQ(call->args.size(), 3U);
        RegisterGroupExpectedWait(call->args[0], call->args[1]);
      } else if (mode == "rank" || mode == "row") {
        ICHECK_EQ(call->args.size(), 3U);
        RegisterProtocolExpect(call->args[0], "T.dist.all_to_allv");
      } else {
        ICHECK_EQ(call->args.size(), 2U);
        ICHECK(mode == "auto" || mode == "all_gather" ||
               mode == "all_to_all_rank" || mode == "all_to_all_row")
            << "Unsupported T.dist completion mode " << mode;
        RegisterAutoCompletion(call->args[0]);
      }
    } else if (call->op.same_as(dist_signal_put())) {
      ICHECK_EQ(call->args.size(), 3U);
      RegisterSignalOnlyPut(call->args[0], "T.dist.put_signal");
    } else if (call->op.same_as(dist_expect())) {
      ICHECK_EQ(call->args.size(), 2U);
      RegisterProtocolExpect(call->args[0], "T.dist protocol expect");
    }
    StmtExprVisitor::VisitExpr_(call);
  }

  void RegisterUse(const PrimExpr &signal, const BufferRegion &destination,
                   const char *op_name) {
    if (const auto *ref = signal.as<CallNode>()) {
      if (ref->op.same_as(dist_signal_route())) {
        ICHECK_EQ(ref->args.size(), 2U);
        ICHECK(ref->args[1].dtype().is_bool());
        RegisterUse(ref->args[0], destination, op_name);
        return;
      }
      ICHECK(ref->op.same_as(dist_signal_ref()) ||
             ref->op.same_as(dist_signal_group_route()))
          << op_name << " expected a signal or signal-group reference, got "
          << signal;
      if (ref->op.same_as(dist_signal_ref())) {
        ICHECK_EQ(ref->args.size(), 2U);
        ICHECK(ref->args[1].dtype().is_int());
        const auto *group_var = ref->args[0].as<VarNode>();
        ICHECK(group_var);
        auto group = active_groups_.find(group_var);
        ICHECK(group != active_groups_.end());
        if (const auto *index = ref->args[1].as<IntImmNode>()) {
          ICHECK_GE(index->value, 0);
          ICHECK_LT(index->value, groups_[group->second].count);
        }
      } else {
        ICHECK_EQ(ref->args.size(), 4U);
        ICHECK(ref->args[1].dtype().is_int());
        ICHECK(ref->args[2].dtype().is_int());
        ICHECK(ref->args[3].dtype().is_bool());
      }
      RegisterGroupUse(ref->args[0], destination, op_name);
      return;
    }
    const auto *var = signal.as<VarNode>();
    ICHECK(var) << op_name << " expected a signal Var, got " << signal;
    auto it = active_.find(var);
    ICHECK(it != active_.end())
        << op_name << " cannot find the corresponding T.dist.signal for "
        << signal;
    DistSignalRecord &record = records_[it->second];
    DistSignalScope scope = ClassifyDestinationScope(destination, op_name);
    if (record.destination_scope && record.destination_scope.value() != scope) {
      ICHECK(false) << "T.dist.signal " << record.var
                    << " is used with inconsistent destination scopes: "
                    << DestinationScopeName(record.destination_scope.value())
                    << " and " << DestinationScopeName(scope);
    }
    record.destination_scope = scope;
    record.has_payload_use = true;
    record.used = true;
  }

  void RegisterGroupUse(const PrimExpr &group, const BufferRegion &destination,
                        const char *op_name) {
    const auto *group_var = group.as<VarNode>();
    ICHECK(group_var) << op_name << " expected a SignalList handle, got "
                      << group;
    auto active = active_groups_.find(group_var);
    ICHECK(active != active_groups_.end())
        << op_name << " cannot find the corresponding T.dist.signals for "
        << group;
    DistSignalGroupRecord &record = groups_[active->second];
    DistSignalScope scope = ClassifyDestinationScope(destination, op_name);
    if (record.destination_scope && record.destination_scope.value() != scope) {
      ICHECK(false) << "T.dist.signals " << record.var
                    << " is used with inconsistent destination scopes";
    }
    record.destination_scope = scope;
    record.has_payload_use = true;
    record.used = true;
  }

  void RegisterSignalOnlyPut(const PrimExpr &signal, const char *op_name) {
    if (const auto *ref = signal.as<CallNode>()) {
      ICHECK(ref->op.same_as(dist_signal_ref()))
          << op_name << " requires a single signal or SignalList member";
      ICHECK_EQ(ref->args.size(), 2U);
      int64_t index = RequireIntImm(ref->args[1], "signal-group index");
      const auto *group_var = ref->args[0].as<VarNode>();
      ICHECK(group_var);
      auto active = active_groups_.find(group_var);
      ICHECK(active != active_groups_.end());
      DistSignalGroupRecord &record = groups_[active->second];
      ICHECK_GE(index, 0);
      ICHECK_LT(index, record.count);
      record.has_signal_only_use = true;
      record.used = true;
      return;
    }

    const auto *var = signal.as<VarNode>();
    ICHECK(var) << op_name << " expected a signal Var";
    auto active = active_.find(var);
    ICHECK(active != active_.end())
        << op_name << " cannot find the corresponding T.dist.signal";
    DistSignalRecord &record = records_[active->second];
    record.has_signal_only_use = true;
    record.used = true;
  }

  void RegisterSignalWait(const PrimExpr &signal, const char *op_name) {
    if (const auto *ref = signal.as<CallNode>()) {
      ICHECK(ref->op.same_as(dist_signal_ref()))
          << op_name << " requires a single signal or SignalList member";
      ICHECK_EQ(ref->args.size(), 2U);
      ICHECK(ref->args[1].dtype().is_int());
      const auto *group_var = ref->args[0].as<VarNode>();
      ICHECK(group_var);
      auto active = active_groups_.find(group_var);
      ICHECK(active != active_groups_.end());
      DistSignalGroupRecord &record = groups_[active->second];
      if (const auto *index = ref->args[1].as<IntImmNode>()) {
        ICHECK_GE(index->value, 0);
        ICHECK_LT(index->value, record.count);
      }
      record.has_plain_wait = true;
      record.used = true;
      return;
    }
    const auto *var = signal.as<VarNode>();
    ICHECK(var) << op_name << " expected a signal Var";
    auto active = active_.find(var);
    ICHECK(active != active_.end())
        << op_name << " cannot find the corresponding T.dist.signal";
    records_[active->second].has_plain_wait = true;
    records_[active->second].used = true;
  }

  void RegisterGroupWait(const PrimExpr &group, const char *op_name) {
    const auto *group_var = group.as<VarNode>();
    ICHECK(group_var) << op_name << " expected a SignalList handle";
    auto active = active_groups_.find(group_var);
    ICHECK(active != active_groups_.end())
        << op_name << " cannot find the corresponding T.dist.signals";
    groups_[active->second].has_plain_wait = true;
    groups_[active->second].used = true;
  }

  void RegisterSignalExpectedWait(const PrimExpr &signal,
                                  const PrimExpr &expected_delta, bool probe) {
    auto mark_manual = [probe](auto &record) {
      ICHECK(!probe || record.requested_expect == "manual")
          << "T.dist.test_signal requires expect='manual'";
      record.has_manual_expect = true;
      record.used = true;
    };
    ICHECK(expected_delta.dtype().is_int() || expected_delta.dtype().is_uint())
        << "T.dist.wait_signal expected_delta must have integer dtype";
    if (const auto *ref = signal.as<CallNode>()) {
      ICHECK(ref->op.same_as(dist_signal_ref()))
          << "T.dist.wait_signal expected a SignalList member";
      ICHECK_EQ(ref->args.size(), 2U);
      ICHECK(ref->args[1].dtype().is_int());
      const auto *group_var = ref->args[0].as<VarNode>();
      ICHECK(group_var);
      auto active = active_groups_.find(group_var);
      ICHECK(active != active_groups_.end());
      DistSignalGroupRecord &record = groups_[active->second];
      if (const auto *index = ref->args[1].as<IntImmNode>()) {
        ICHECK_GE(index->value, 0);
        ICHECK_LT(index->value, record.count);
      }
      mark_manual(record);
      return;
    }
    const auto *var = signal.as<VarNode>();
    ICHECK(var) << "T.dist.wait_signal expected a signal handle";
    auto active = active_.find(var);
    ICHECK(active != active_.end());
    mark_manual(records_[active->second]);
  }

  void RegisterGroupExpectedWait(const PrimExpr &group,
                                 const PrimExpr &expected_deltas) {
    const auto *group_var = group.as<VarNode>();
    ICHECK(group_var) << "T.dist.wait_signals expected a SignalList handle";
    auto active = active_groups_.find(group_var);
    ICHECK(active != active_groups_.end())
        << "T.dist.wait_signals cannot find the corresponding T.dist.signals";
    DistSignalGroupRecord &record = groups_[active->second];
    BufferRegion deltas = NormalizeToBufferRegion(expected_deltas);
    ICHECK(
        (deltas->buffer->dtype.is_int() || deltas->buffer->dtype.is_uint()) &&
        deltas->buffer->dtype.bits() == 32)
        << "T.dist.wait_signals expected_deltas must use int32 or uint32";
    ICHECK_EQ(deltas->region.size(), 1U)
        << "T.dist.wait_signals expected_deltas must be one-dimensional";
    ICHECK_EQ(
        RequireIntImm(deltas->region[0]->extent, "expected_deltas extent"),
        record.count)
        << "T.dist.wait_signals expected_deltas extent must equal the "
           "SignalList count";
    record.used = true;
    record.has_manual_expect = true;
  }

  void RegisterAutoCompletion(const PrimExpr &group) {
    const auto *group_var = group.as<VarNode>();
    ICHECK(group_var) << "T.dist.completion expected a SignalList handle";
    auto active = active_groups_.find(group_var);
    ICHECK(active != active_groups_.end())
        << "T.dist.completion cannot find the corresponding T.dist.signals";
    DistSignalGroupRecord &record = groups_[active->second];
    record.has_auto_completion = true;
    record.used = true;
  }

  void RegisterProtocolExpect(const PrimExpr &signal, const char *op_name) {
    if (const auto *ref = signal.as<CallNode>()) {
      ICHECK(ref->op.same_as(dist_signal_ref()))
          << op_name << " expected a signal or static SignalList member";
      const auto *group_var = ref->args[0].as<VarNode>();
      ICHECK(group_var);
      auto active = active_groups_.find(group_var);
      ICHECK(active != active_groups_.end());
      groups_[active->second].has_protocol_expect = true;
      groups_[active->second].used = true;
      return;
    }
    const auto *var = signal.as<VarNode>();
    ICHECK(var) << op_name << " expected a signal handle";
    if (auto active = active_.find(var); active != active_.end()) {
      records_[active->second].has_protocol_expect = true;
      records_[active->second].used = true;
      return;
    }
    auto group = active_groups_.find(var);
    ICHECK(group != active_groups_.end())
        << op_name << " cannot find the corresponding signal declaration";
    groups_[group->second].has_protocol_expect = true;
    groups_[group->second].used = true;
  }

  std::vector<DistSignalRecord> records_;
  std::vector<DistSignalGroupRecord> groups_;
  std::unordered_map<const VarNode *, size_t> active_;
  std::unordered_map<const VarNode *, size_t> active_groups_;
  std::unordered_map<int64_t, size_t> logical_ids_;
};

struct SignalTopologyKey {
  const VarNode *owner;
  int64_t member;

  bool operator==(const SignalTopologyKey &other) const {
    return owner == other.owner && member == other.member;
  }
};

struct SignalTopologyKeyHash {
  size_t operator()(const SignalTopologyKey &key) const {
    return std::hash<const VarNode *>()(key.owner) ^
           (std::hash<int64_t>()(key.member) << 1);
  }
};

struct SignalTopologyInfo {
  std::map<int64_t, std::set<int64_t>> receiver_senders;
  std::map<int64_t, std::set<int64_t>> sender_destinations;
};

class ExprVarUseDetector : public ExprVisitor {
public:
  explicit ExprVarUseDetector(const VarNode *target) : target_(target) {}

  bool Detect(const PrimExpr &expr) {
    VisitExpr(expr);
    return found_;
  }

private:
  void VisitExpr_(const VarNode *op) final { found_ |= op == target_; }

  const VarNode *target_;
  bool found_{false};
};

bool IsTopologySend(const CallNode *call) {
  return call->op.same_as(DistPutOp::Get()) ||
         call->op.same_as(dist_signal_put()) ||
         call->op.same_as(dist_rank_routed_put()) ||
         call->op.same_as(dist_routed_put());
}

class DistLoopDependencyDetector : public StmtExprVisitor {
public:
  DistLoopDependencyDetector(const VarNode *loop_var, bool static_bounds,
                             std::function<bool(const CallNode *)> fixed_peer)
      : loop_var_(loop_var), static_bounds_(static_bounds),
        fixed_peer_(std::move(fixed_peer)) {}

  bool Detect(const Stmt &stmt) {
    VisitStmt(stmt);
    return found_;
  }

private:
  void VisitStmt_(const IfThenElseNode *op) final {
    if (static_bounds_ && ExprVarUseDetector(loop_var_).Detect(
                              Substitute(op->condition, let_bindings_))) {
      PostOrderVisit(ffi::GetRef<Stmt>(op), [&](const ObjectRef &n) {
        auto *c = n.as<CallNode>();
        found_ |= c && IsTopologySend(c) &&
                  !(c->op.same_as(DistPutOp::Get()) && fixed_peer_(c));
      });
    }
    if (!found_)
      StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const LetStmtNode *op) final {
    Map<Var, PrimExpr> old_bindings = let_bindings_;
    let_bindings_.Set(op->var, Substitute(op->value, let_bindings_));
    VisitStmt(op->body);
    let_bindings_ = std::move(old_bindings);
  }

  void VisitExpr_(const CallNode *call) final {
    if (call->op.same_as(dist_signal_put()))
      found_ |= ExprVarUseDetector(loop_var_).Detect(
          Substitute(call->args[1], let_bindings_));
    if (call->op.same_as(dist_routed_put()) ||
        call->op.same_as(dist_rank_routed_put()))
      found_ |= ExprVarUseDetector(loop_var_).Detect(
          Substitute(call->args[2], let_bindings_));
    if (call->op.same_as(DistPutOp::Get())) {
      ICHECK_EQ(call->args.size(), 6U);
      found_ |= ExprVarUseDetector(loop_var_).Detect(
          Substitute(call->args[2], let_bindings_));
      found_ |= ExprVarUseDetector(loop_var_).Detect(
          Substitute(call->args[3], let_bindings_));
    }
    if (call->op.same_as(dist_signal_group_route())) {
      ICHECK_EQ(call->args.size(), 4U);
      PrimExpr member = Substitute(call->args[1], let_bindings_);
      found_ |= ExprVarUseDetector(loop_var_).Detect(member);
      if (found_) {
        return;
      }
    }
    if (call->op.same_as(dist_signal_ref())) {
      ICHECK_EQ(call->args.size(), 2U);
      PrimExpr member = Substitute(call->args[1], let_bindings_);
      found_ |= ExprVarUseDetector(loop_var_).Detect(member);
      if (found_) {
        return;
      }
    }
    StmtExprVisitor::VisitExpr_(call);
  }

  const VarNode *loop_var_;
  bool static_bounds_;
  std::function<bool(const CallNode *)> fixed_peer_;
  bool found_{false};
  Map<Var, PrimExpr> let_bindings_;
};

// Same-row puts need just two locality bits. For a potential cross-row
// transfer, group identical row tables under rank/IV guards. Payloads and
// sender-local dynamic predicates stay at their original evaluation sites.
struct OrdinaryPutPlan {
  using Row = std::tuple<int64_t, int64_t, bool>; // origin, destination, local
  using Table = std::vector<Row>;
  int locality{0};
  bool crosses_rows{false};
  std::map<Table, std::vector<PrimExpr>> cases;

  Call Annotate(const Call &call) const {
    auto attrs = call->annotations;
    attrs.Set(kDistPutLocality, Integer(locality));
    if (crosses_rows) {
      Array<Array<ObjectRef>> encoded;
      for (const auto &[rows, guards] : cases) {
        if (rows.empty())
          continue;
        PrimExpr guard = const_true();
        if (cases.size() > 1) {
          guard = const_false();
          for (const auto &instance : guards)
            guard = Or(guard, instance);
        }
        Array<Array<Integer>> entries;
        for (const auto &[src, dst, local] : rows) {
          entries.push_back({Integer(src), Integer(dst), Integer(local)});
        }
        encoded.push_back({guard, entries});
      }
      attrs.Set(kDistPutRowCases, encoded);
    }
    return Call(call->dtype, call->op, call->args, attrs, call->span);
  }
};

class DistSignalTopologyAnalyzer : public DistRouteMutatorBase {
public:
  std::unordered_map<const CallNode *, OrdinaryPutPlan> put_plans;

  DistSignalTopologyAnalyzer(arith::Analyzer *analyzer, Target target,
                             int64_t world_size, Var rank_id,
                             const std::vector<DistSignalRecord> &records,
                             const std::vector<DistSignalGroupRecord> &groups)
      : DistRouteMutatorBase(analyzer, std::move(target), world_size,
                             std::move(rank_id)) {
    for (size_t index = 0; index < records.size(); ++index) {
      single_indices_.emplace(records[index].var.get(), index);
      if (records[index].resolved_expect == "auto") {
        auto_signals_.insert(records[index].var.get());
      }
    }
    for (size_t index = 0; index < groups.size(); ++index) {
      group_indices_.emplace(groups[index].var.get(), index);
      group_counts_.emplace(groups[index].var.get(), groups[index].count);
      if (groups[index].resolved_expect == "auto") {
        auto_signals_.insert(groups[index].var.get());
      }
    }
  }

  void Analyze(const Stmt &stmt, std::vector<DistSignalRecord> *records,
               std::vector<DistSignalGroupRecord> *groups) {
    VisitStmt(stmt);
    int64_t endpoint_count = world_size_ * mesh_nrows_;
    for (DistSignalRecord &record : *records) {
      const SignalTopologyInfo *info = FindTopology({record.var.get(), -1});
      if (!info) {
        continue;
      }
      record.requires_increment = RequiresIncrement(*info);
      record.generation_cost = GenerationCost(*info, endpoint_count);
    }
    for (DistSignalGroupRecord &group : *groups) {
      int64_t total_cost = 0;
      for (int64_t member = 0; member < group.count; ++member) {
        const SignalTopologyInfo *info =
            FindTopology({group.var.get(), member});
        if (!info) {
          total_cost += 1;
          continue;
        }
        group.requires_increment |= RequiresIncrement(*info);
        total_cost += GenerationCost(*info, endpoint_count);
      }
      group.generation_cost = std::max<int64_t>(total_cost, 1);
    }
  }

private:
  // Kernel arguments and buffer contents are local to each endpoint. Without
  // a uniformity contract, only constants and proven-uniform enclosing loop
  // variables may determine an automatic expectation loop's bounds.
  class UniformLoopExpr : public ExprVisitor {
  public:
    explicit UniformLoopExpr(const std::unordered_set<const VarNode *> &vars)
        : vars_(vars) {}

    bool Check(const PrimExpr &expr) {
      VisitExpr(expr);
      return uniform_;
    }

  private:
    void VisitExpr_(const VarNode *op) final {
      uniform_ &= vars_.count(op) != 0;
    }
    void VisitExpr_(const BufferLoadNode *) final { uniform_ = false; }
    void VisitExpr_(const CallNode *) final { uniform_ = false; }

    const std::unordered_set<const VarNode *> &vars_;
    bool uniform_{true};
  };

  bool HasLoopExit(const Stmt &body) const {
    bool found = false;
    PostOrderVisit(body, [&](const ObjectRef &node) {
      if (const auto *call = node.as<CallNode>()) {
        found |= call->op.same_as(tir::builtin::ret()) ||
                 call->op.same_as(tir::builtin::break_loop()) ||
                 call->op.same_as(tir::builtin::continue_loop());
      }
    });
    return found;
  }

  struct ResolvedSignal {
    SignalTopologyKey key;
    PrimExpr active;
    bool allows_sender_dynamic{false};
  };

  const SignalTopologyInfo *FindTopology(const SignalTopologyKey &key) const {
    auto it = topology_.find(key);
    return it == topology_.end() ? nullptr : &it->second;
  }

  bool RequiresIncrement(const SignalTopologyInfo &info) const {
    for (const auto &[_, senders] : info.receiver_senders) {
      if (senders.size() > 1U) {
        return true;
      }
    }
    return false;
  }

  int64_t GenerationCost(const SignalTopologyInfo &info,
                         int64_t endpoint_count) const {
    for (const auto &[_, destinations] : info.sender_destinations) {
      if (destinations.size() > 1U) {
        return endpoint_count;
      }
    }
    return 1;
  }

  ResolvedSignal ResolveSignal(const PrimExpr &signal,
                               const Map<Var, PrimExpr> &substitution) {
    if (const auto *var = signal.as<VarNode>()) {
      ICHECK(single_indices_.count(var))
          << "Cannot find T.dist.signal declaration for " << signal;
      return {{var, -1}, const_true(), false};
    }
    const auto *ref = signal.as<CallNode>();
    ICHECK(ref) << "Expected a T.dist signal reference, got " << signal;
    if (ref->op.same_as(dist_signal_route())) {
      ICHECK_EQ(ref->args.size(), 2U);
      ResolvedSignal resolved = ResolveSignal(ref->args[0], substitution);
      resolved.active = analyzer_->Simplify(
          And(resolved.active, Substitute(ref->args[1], substitution)));
      resolved.allows_sender_dynamic = true;
      return resolved;
    }
    ICHECK(ref->op.same_as(dist_signal_ref()) ||
           ref->op.same_as(dist_signal_group_route()))
        << "Expected a T.dist signal reference, got " << signal;
    const auto *owner = ref->args[0].as<VarNode>();
    ICHECK(owner && group_indices_.count(owner));
    PrimExpr member_expr = ResolveExpr(ref->args[1], substitution);
    int64_t member = RequireIntImm(member_expr, "signal-group member");
    ICHECK_GE(member, 0);
    ICHECK_LT(member, group_counts_.at(owner));
    PrimExpr active = const_true();
    bool allows_sender_dynamic = false;
    if (ref->op.same_as(dist_signal_group_route())) {
      ICHECK_EQ(ref->args.size(), 4U);
      active = ResolveExpr(ref->args[3], substitution);
      allows_sender_dynamic = true;
    } else {
      ICHECK_EQ(ref->args.size(), 2U);
    }
    return {{owner, member}, active, allows_sender_dynamic};
  }

  // Z3 creates fresh names and range constraints for each query involving a
  // buffer read. Bound their lifetime to one statically enumerated send, while
  // preserving the thread bounds and assumptions in the enclosing analyzer.
  struct SendScope {
    explicit SendScope(arith::Analyzer *&slot)
        : slot(slot), outer(slot), local(outer->Clone()) {
      slot = local.get();
    }
    ~SendScope() { slot = outer; }
    arith::Analyzer *&slot;
    arith::Analyzer *outer;
    std::unique_ptr<arith::Analyzer> local;
  };

  struct SendGuard {
    PrimExpr predicate;
    bool per_source;
  };

  bool DependsOnBufferLoad(const PrimExpr &expr) const {
    if (RouteExprBufferLoadDetector().Detect(expr))
      return true;
    return UsesVar(expr, [&](const VarNode *v) {
      auto it = snapshot_reads_buffer_.find(v);
      return it != snapshot_reads_buffer_.end() && it->second;
    });
  }

  bool IsUniformAcrossRows(const PrimExpr &predicate, const Var &core) {
    // Each row may observe a different value even when a query or load has
    // no explicit core argument.
    if (UsesVar(predicate, [&](const VarNode *v) {
          return snapshot_reads_buffer_.count(v) != 0;
        }))
      return false;
    return IsRowInvariantPredicate(predicate, core);
  }

  SendGuard PrepareGuard(const PrimExpr &guard, const Var &current_core) {
    // Only reuse the proof when source substitution is a no-op. This says
    // nothing about whether different senders read the same runtime value.
    if (UsesVar(guard, [&](const VarNode *v) {
          return v == current_core.get() || v == rank_id_.get();
        }))
      return {guard, true};
    return {ParticipatingSource(guard, {}).value_or(const_false()), false};
  }

  void RecordSend(const PrimExpr &signal, const PrimExpr &dst_rank_expr,
                  const PrimExpr &dst_row_expr, const Var &current_core,
                  int64_t src_rank, int64_t src_row, const SendGuard &guard,
                  bool signal_only = false, OrdinaryPutPlan *plan = nullptr,
                  OrdinaryPutPlan::Table *rows = nullptr) {
    Map<Var, PrimExpr> substitution =
        MakeSourceSubstitution(current_core, src_row, src_rank);
    PrimExpr predicate = guard.predicate;
    if (is_zero(predicate))
      return;
    if (guard.per_source) {
      auto participation = ParticipatingSource(predicate, substitution);
      if (!participation)
        return;
      predicate = participation.value();
    }

    PrimExpr dst_rank = ResolveExpr(dst_rank_expr, substitution);
    PrimExpr dst_row = ResolveExpr(dst_row_expr, substitution);
    const bool data_only = IsDistNoSignal(signal);
    const char *name = data_only ? "T.dist.put_data" : "T.dist signal topology";
    ICHECK(!DependsOnBufferLoad(dst_rank) && !DependsOnBufferLoad(dst_row))
        << name << " destination cannot depend on BufferLoad";
    ValidateResolvedEndpoint(dst_rank, dst_row, name);
    int64_t dst_rank_value = RequireIntImm(
        dst_rank, data_only ? "T.dist.put_data dst_rank" : "signal dst_rank");
    int64_t dst_row_value = RequireIntImm(
        dst_row, data_only ? "T.dist.put_data dst_row" : "signal dst_row");
    if (plan) {
      bool local = dst_rank_value == src_rank;
      plan->locality |= local ? kPutLocal : kPutRemote;
      plan->crosses_rows |= dst_row_value != src_row;
      if (rows)
        rows->emplace_back(src_row, dst_row_value, local);
    }
    if (dst_rank_value == src_rank) {
      ICHECK(!signal_only)
          << "T.dist.put_signal only supports a remote peer Rank; source Rank "
          << src_rank << " targets itself";
      if (dst_row_value != src_row) {
        // Local row masks gate data, not participation. Still prove all
        // enclosing branches and loop bounds uniform across the line.
        PrimExpr control = predicate_;
        if (const auto *ref = signal.as<CallNode>()) {
          if (ref->op.same_as(dist_signal_route()))
            control = And(control, ref->args[1]);
          if (ref->op.same_as(dist_signal_group_route()))
            control = And(control, ref->args[3]);
        }
        auto at_rank = Substitute(Substitute(control, let_bindings_),
                                  {{rank_id_, I32(src_rank)}});
        ICHECK(!unproven_loop_depth_ &&
               IsUniformAcrossRows(at_rank, current_core))
            << "local cross-row barrier requires loop bounds and active "
               "condition uniform across rows; use a row-uniform condition or "
               "separate slots";
      }
      return;
    }
    if (data_only) {
      if (dst_row_value != src_row) {
        // The staging multicast has a column-wide barrier. Expand aliases
        // before checking participation, but keep the row symbolic.
        auto at_rank = Substitute(Substitute(predicate_, let_bindings_),
                                  {{rank_id_, I32(src_rank)}});
        ICHECK(IsUniformAcrossRows(at_rank, current_core))
            << "Cross-row T.dist.put_data requires a condition uniform across "
               "rows in each column";
      }
      return;
    }
    ResolvedSignal resolved = ResolveSignal(signal, substitution);
    // The enclosing guard was already checked. Only a nontrivial signal
    // mask can exclude additional senders.
    if (!is_one(resolved.active)) {
      predicate = analyzer_->Simplify(And(predicate, resolved.active));
    }
    if (!resolved.allows_sender_dynamic) {
      ICHECK(!DependsOnBufferLoad(ResolveExpr(predicate_, substitution)) &&
             !DependsOnBufferLoad(predicate))
          << "T.dist signal update condition depends on sender-local "
             "BufferLoad; the receiver cannot derive its expected value";
    }
    if (!is_one(resolved.active) && analyzer_->CanProve(Not(predicate)))
      return;

    ICHECK(unproven_loop_depth_ == 0 ||
           !auto_signals_.count(resolved.key.owner))
        << "T.dist expect='auto' cannot prove matching send/receive loop "
           "iterations; use expect='manual' and provide receiver expected "
           "deltas (or protocol recv_counts). Runtime/local bounds, While, "
           "and loops with early exits are not inferred";

    int64_t sender = src_rank * mesh_nrows_ + src_row;
    int64_t receiver = dst_rank_value * mesh_nrows_ + dst_row_value;
    SignalTopologyInfo &info = topology_[resolved.key];
    // Two columns have different physical receiver resources, even when
    // they use the same logical kind and member. Test participation at the
    // actual column before recording either endpoint.
    bool varies_by_column =
        ExprVarUseDetector(current_core.get()).Detect(predicate);
    for (int col = 0; col < mesh_ncols_; ++col) {
      if (varies_by_column &&
          !ParticipatingSource(
              predicate, {{current_core, I32(src_row * mesh_ncols_ + col)}}))
        continue;
      auto from = sender * mesh_ncols_ + col, to = receiver * mesh_ncols_ + col;
      info.receiver_senders[to].insert(from);
      info.sender_destinations[from].insert(to);
    }
  }

  void AnalyzePut(const CallNode *call, const PrimExpr &predicate) {
    ICHECK_EQ(call->args.size(), 6U);
    Var current_core = Downcast<Var>(call->args[5]);
    auto &plan = put_plans[call];
    auto guard = PrepareGuard(predicate, current_core);
    // Keep empty row cases for inactive iterations of a cross-row put.
    bool needs_table =
        !StructuralEqual()(call->args[3], CurrentRow(current_core));
    for (int64_t src_rank = 0; src_rank < world_size_; ++src_rank) {
      OrdinaryPutPlan::Table rows;
      for (int64_t src_row = 0; src_row < mesh_nrows_; ++src_row) {
        RecordSend(call->args[4], call->args[2], call->args[3], current_core,
                   src_rank, src_row, guard, false, &plan,
                   needs_table ? &rows : nullptr);
      }
      if (needs_table)
        plan.cases[rows].push_back(
            And(rank_id_ == I32(src_rank), instance_guard_));
    }
  }

  void AnalyzeSignalPut(const CallNode *call, const PrimExpr &predicate) {
    ICHECK_EQ(call->args.size(), 3U);
    Var current_core = Downcast<Var>(call->args[2]);
    auto guard = PrepareGuard(predicate, current_core);
    for (int64_t src_rank = 0; src_rank < world_size_; ++src_rank) {
      for (int64_t src_row = 0; src_row < mesh_nrows_; ++src_row) {
        RecordSend(call->args[0], call->args[1], I32(src_row), current_core,
                   src_rank, src_row, guard, true);
      }
    }
  }

  void AnalyzeRoutedPut(const CallNode *call, const PrimExpr &guard,
                        bool has_src_rank) {
    ICHECK_EQ(call->args.size(), has_src_rank ? 6U : 5U);
    size_t signal_arg = has_src_rank ? 4U : 3U;
    size_t core_arg = has_src_rank ? 5U : 4U;
    Var current_core = Downcast<Var>(call->args[core_arg]);
    std::vector<NormalRouteEntry> routes = ParseNormalRouteTable(call->args[2]);
    for (int64_t src_rank = 0; src_rank < world_size_; ++src_rank) {
      Map<Var, PrimExpr> rank_binding{{rank_id_, I32(src_rank)}};
      if (has_src_rank &&
          analyzer_->CanProve(ResolveExpr(call->args[3], rank_binding) !=
                              I32(src_rank)))
        continue;
      auto rank_guard = Substitute(guard, rank_binding);
      if (analyzer_->CanProve(Not(rank_guard)))
        continue;
      ICHECK(IsUniformAcrossRows(rank_guard, current_core))
          << "T.dist.routed_put must be guarded by a condition that is uniform "
             "across rows. Move source-row selection into the route table";
      PrimExpr active = guard;
      if (has_src_rank) {
        active = And(guard,
                     I32(src_rank) == Substitute(call->args[3], let_bindings_));
      }
      for (const NormalRouteEntry &route : routes) {
        RecordSend(call->args[signal_arg], route.dst_rank, route.dst_row,
                   current_core, src_rank, route.origin_src_row,
                   {active, true});
      }
    }
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    PrimExpr old_predicate = predicate_;
    predicate_ = analyzer_->Simplify(And(old_predicate, op->condition));
    VisitStmt(op->then_case);
    if (op->else_case) {
      predicate_ = analyzer_->Simplify(And(old_predicate, Not(op->condition)));
      VisitStmt(op->else_case.value());
    }
    predicate_ = old_predicate;
    return tvm::ffi::GetRef<Stmt>(op);
  }

  // A runtime guard cannot change the route of a fixed, same-row data
  // transfer. Require a legal peer even without the guard: otherwise only
  // enumeration can distinguish invalid endpoints from unreachable ones.
  bool HasFixedDataPeer(const CallNode *call) {
    if (!IsDistNoSignal(call->args[4]) ||
        !StructuralEqual()(call->args[3], CurrentRow(call->args[5])))
      return false;
    for (int64_t rank = 0; rank < world_size_; ++rank) {
      PrimExpr dst = ResolveExpr(call->args[2], {{rank_id_, I32(rank)}});
      const auto *peer = dst.as<IntImmNode>();
      if (!peer || peer->value < 0 || peer->value >= world_size_ ||
          peer->value == rank)
        return false;
    }
    return true;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    PrimExpr min_expr = analyzer_->Simplify(Substitute(op->min, let_bindings_));
    PrimExpr extent_expr =
        analyzer_->Simplify(Substitute(op->extent, let_bindings_));
    bool uniform = UniformLoopExpr(uniform_loop_vars_).Check(min_expr) &&
                   UniformLoopExpr(uniform_loop_vars_).Check(extent_expr) &&
                   !HasLoopExit(op->body);
    unproven_loop_depth_ += !uniform;
    if (uniform) {
      uniform_loop_vars_.insert(op->loop_var.get());
    }
    const auto *extent_imm = extent_expr.as<IntImmNode>();
    DistLoopDependencyDetector dependencies(
        op->loop_var.get(), min_expr.as<IntImmNode>() && extent_imm,
        [&](const CallNode *call) {
          return extent_imm && extent_imm->value > 0 && HasFixedDataPeer(call);
        });
    if (!dependencies.Detect(op->body)) {
      VisitStmt(op->body);
    } else {
      ICHECK(!op->step || is_one(op->step.value()))
          << "static dist endpoint enumeration requires unit For.step";
      int64_t min = RequireIntImm(min_expr, "dynamic signal-index loop min");
      int64_t extent =
          RequireIntImm(extent_expr, "dynamic signal-index loop extent");
      ICHECK_GE(extent, 0);
      Map<Var, PrimExpr> old_bindings = let_bindings_;
      PrimExpr outer_guard = instance_guard_;
      for (int64_t offset = 0; offset < extent; ++offset) {
        let_bindings_.Set(op->loop_var,
                          IntImm(op->loop_var.dtype(), min + offset));
        instance_guard_ =
            And(outer_guard, op->loop_var == let_bindings_.at(op->loop_var));
        VisitStmt(op->body);
        let_bindings_ = old_bindings;
      }
      instance_guard_ = outer_guard;
    }
    uniform_loop_vars_.erase(op->loop_var.get());
    unproven_loop_depth_ -= !uniform;
    return tvm::ffi::GetRef<Stmt>(op);
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    ++unproven_loop_depth_;
    VisitStmt(op->body);
    --unproven_loop_depth_;
    return tvm::ffi::GetRef<Stmt>(op);
  }

  Stmt VisitStmt_(const LetStmtNode *op) final {
    // Separate loads or queries can return different values. Keep each SSA
    // snapshot for proofs, tracking its origin for routing legality checks.
    PrimExpr value = Substitute(op->value, let_bindings_);
    if (!op->var.dtype().is_handle() &&
        SideEffect(value) > CallEffectKind::kPure) {
      snapshot_reads_buffer_.emplace(op->var.get(), DependsOnBufferLoad(value));
      VisitStmt(op->body);
      snapshot_reads_buffer_.erase(op->var.get());
      return tvm::ffi::GetRef<Stmt>(op);
    }
    Map<Var, PrimExpr> old_bindings = let_bindings_;
    let_bindings_.Set(op->var, analyzer_->Simplify(value));
    VisitStmt(op->body);
    let_bindings_ = std::move(old_bindings);
    return tvm::ffi::GetRef<Stmt>(op);
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (!call || !IsTopologySend(call))
      return tvm::ffi::GetRef<Stmt>(op);

    auto guard = Substitute(predicate_, let_bindings_);
    std::optional<SendScope> scope;
    if (RouteExprBufferLoadDetector().Detect(guard))
      scope.emplace(analyzer_);
    if (call->op.same_as(DistPutOp::Get())) {
      AnalyzePut(call, guard);
    } else if (call->op.same_as(dist_signal_put())) {
      AnalyzeSignalPut(call, guard);
    } else {
      AnalyzeRoutedPut(call, guard, call->op.same_as(dist_rank_routed_put()));
    }
    return tvm::ffi::GetRef<Stmt>(op);
  }

  std::unordered_map<const VarNode *, size_t> single_indices_;
  std::unordered_map<const VarNode *, size_t> group_indices_;
  std::unordered_map<const VarNode *, int64_t> group_counts_;
  std::unordered_set<const VarNode *> auto_signals_;
  std::unordered_map<const VarNode *, bool> snapshot_reads_buffer_;
  std::unordered_set<const VarNode *> uniform_loop_vars_;
  int unproven_loop_depth_{0};
  std::unordered_map<SignalTopologyKey, SignalTopologyInfo,
                     SignalTopologyKeyHash>
      topology_;
  PrimExpr instance_guard_{const_true()};
  PrimExpr predicate_{const_true()};
  Map<Var, PrimExpr> let_bindings_;

  PrimExpr ResolveExpr(const PrimExpr &expr,
                       const Map<Var, PrimExpr> &source_substitution) {
    return analyzer_->Simplify(
        Substitute(Substitute(expr, let_bindings_), source_substitution));
  }
};

class DistSignalPlanRewriter : public StmtExprMutator {
public:
  explicit DistSignalPlanRewriter(
      const std::unordered_map<const VarNode *, DistSignalRecord> &plans,
      const std::unordered_map<const VarNode *, DistSignalGroupRecord>
          &group_plans,
      const std::unordered_map<const CallNode *, OrdinaryPutPlan> &put_plans)
      : plans_(plans), group_plans_(group_plans), put_plans_(put_plans) {}

private:
  const std::unordered_map<const CallNode *, OrdinaryPutPlan> &put_plans_;
  PrimExpr VisitExpr_(const CallNode *op) final {
    if (!op->op.same_as(DistPutOp::Get()))
      return StmtExprMutator::VisitExpr_(op);
    auto plan = put_plans_.find(op);
    // A statically empty loop may contain a site never visited by topology.
    const OrdinaryPutPlan empty;
    return (plan == put_plans_.end() ? empty : plan->second)
        .Annotate(ffi::GetRef<Call>(op));
  }

  Stmt VisitStmt_(const LetStmtNode *let_node) final {
    const auto *call = let_node->value.as<CallNode>();
    if (call && call->op.same_as(dist_signal_group_decl())) {
      auto it = group_plans_.find(let_node->var.get());
      ICHECK(it != group_plans_.end());
      Stmt body = VisitStmt(let_node->body);
      const DistSignalGroupRecord &plan = it->second;
      if (!plan.used) {
        return body;
      }
      Array<PrimExpr> args{
          StringImm(plan.resolved_kind->name),
          IntImm(DataType::Int(32), plan.resolved_base),
          IntImm(DataType::Int(32), plan.count),
          StringImm(plan.resolved_expect),
      };
      PrimExpr value = Call(call->dtype, dist_signal_group(), args,
                            call->annotations, call->span);
      return LetStmt(let_node->var, value, body, let_node->span);
    }
    if (!call || !call->op.same_as(dist_signal_decl())) {
      return StmtExprMutator::VisitStmt_(let_node);
    }
    auto it = plans_.find(let_node->var.get());
    ICHECK(it != plans_.end());
    Stmt body = VisitStmt(let_node->body);
    const DistSignalRecord &plan = it->second;
    if (!plan.used) {
      return body;
    }
    Array<PrimExpr> args{
        StringImm(plan.resolved_kind->name),
        IntImm(DataType::Int(32), plan.resolved_index),
        StringImm(plan.resolved_expect),
    };
    PrimExpr value =
        Call(call->dtype, dist_signal(), args, call->annotations, call->span);
    return LetStmt(let_node->var, value, body, let_node->span);
  }

  const std::unordered_map<const VarNode *, DistSignalRecord> &plans_;
  const std::unordered_map<const VarNode *, DistSignalGroupRecord>
      &group_plans_;
};

PrimFunc PlanSignalResources(PrimFunc func) {
  if (func->GetAttr<Map<ffi::String, Integer>>(kDistSignalCountsAttr)) {
    return func;
  }
  if (!IsMultiRank(func)) {
    return func;
  }

  DistSignalUseCollector collector;
  collector.Collect(func->body);
  std::vector<DistSignalRecord> &records = collector.Records();
  std::vector<DistSignalGroupRecord> &groups = collector.Groups();
  // Even with no declarations, topology analysis plans local and remote
  // routes for put_data. Signal counts then remain zero.

  auto legalize_expect = [](auto *record, const char *resource_name) {
    ICHECK(!(record->has_manual_expect && record->has_protocol_expect))
        << resource_name
        << " mixes user-provided expected_deltas with protocol-managed "
           "expectation";
    bool has_external_expect =
        record->has_manual_expect || record->has_protocol_expect;
    ICHECK(
        !(record->has_auto_completion && record->requested_expect == "manual"))
        << resource_name
        << " uses an auto-managed completion with expect='manual'";
    if (record->requested_expect == "infer") {
      record->resolved_expect = has_external_expect ? "manual" : "auto";
    } else {
      record->resolved_expect = record->requested_expect;
    }
    ICHECK(!(record->resolved_expect == "auto" && has_external_expect))
        << resource_name
        << " explicitly requests expect='auto' but its expectation is "
           "provided by a wait or communication protocol";
    ICHECK(!(record->resolved_expect == "manual" && record->has_plain_wait &&
             !record->has_protocol_expect))
        << resource_name
        << " uses expect='manual' with wait_signal/wait_all but provides no "
           "expected delta";
  };
  for (DistSignalRecord &record : records) {
    legalize_expect(&record, "T.dist.signal");
  }
  for (DistSignalGroupRecord &group : groups) {
    legalize_expect(&group, "T.dist.signals");
  }

  auto context = GetDistPassContext(func);
  ICHECK(context);
  arith::Analyzer topology_arith;
  DistSignalTopologyAnalyzer topology(&topology_arith, context.value().target,
                                      context.value().world_size,
                                      context.value().rank_id, records, groups);
  topology.Analyze(func->body, &records, &groups);

  std::array<int64_t, static_cast<size_t>(DistSignalKind::kCount)> counts{};
  auto allocate = [&](DistSignalRecord &record, const DistSignalKindInfo &kind,
                      bool inferred) {
    ICHECK(record.used);
    ICHECK(record.destination_scope);
    ICHECK(kind.scope == record.destination_scope.value())
        << "T.dist.signal " << record.var << " explicitly requests "
        << kind.name << " but its destination scope is "
        << DestinationScopeName(record.destination_scope.value());
    size_t kind_index = DistSignalKindIndex(kind.kind);
    if (kind.capacity >= 0 && counts[kind_index] >= kind.capacity) {
      ICHECK(false) << kind.name << " signal capacity exceeded: maximum is "
                    << kind.capacity
                    << (inferred ? "; this multi-sender signal requires INC "
                                   "and cannot spill to VALUE or MEMORY"
                                 : "");
    }
    record.resolved_kind = &kind;
    record.resolved_index = counts[kind_index]++;
  };

  auto allocate_group = [&](DistSignalGroupRecord &group,
                            const DistSignalKindInfo &kind, bool inferred) {
    ICHECK(group.used);
    ICHECK(group.destination_scope);
    ICHECK(kind.scope == group.destination_scope.value())
        << "T.dist.signals " << group.var << " explicitly requests "
        << kind.name << " but its destination scope is "
        << DestinationScopeName(group.destination_scope.value());
    size_t kind_index = DistSignalKindIndex(kind.kind);
    int64_t group_size = group.count;
    if (kind.capacity >= 0 && counts[kind_index] + group_size > kind.capacity) {
      ICHECK(false) << kind.name
                    << " contiguous signal-group capacity exceeded: needs "
                    << group_size << " entries at base " << counts[kind_index]
                    << ", maximum capacity is " << kind.capacity
                    << (inferred ? "; this multi-sender group requires INC "
                                   "and cannot spill to VALUE or MEMORY"
                                 : "");
    }
    group.resolved_kind = &kind;
    group.resolved_base = counts[kind_index];
    counts[kind_index] += group_size;
  };

  struct Candidate {
    bool is_group;
    size_t index;
    int64_t logical_id;
    int64_t weight;
    int64_t generation_cost;
    bool mandatory_increment;
  };

  std::vector<Candidate> candidates;
  for (size_t index = 0; index < records.size(); ++index) {
    if (records[index].used) {
      candidates.push_back(Candidate{false, index, records[index].logical_id, 1,
                                     records[index].generation_cost,
                                     records[index].requires_increment});
    }
  }
  for (size_t index = 0; index < groups.size(); ++index) {
    if (groups[index].used) {
      candidates.push_back(Candidate{
          true, index, groups[index].logical_id, groups[index].count,
          groups[index].generation_cost, groups[index].requires_increment});
    }
  }
  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate &lhs, const Candidate &rhs) {
              return lhs.logical_id < rhs.logical_id;
            });

  auto requested_kind = [&](const Candidate &candidate) -> const std::string & {
    return candidate.is_group ? groups[candidate.index].requested_kind
                              : records[candidate.index].requested_kind;
  };
  auto candidate_scope =
      [&](const Candidate &candidate) -> std::optional<DistSignalScope> {
    return candidate.is_group ? groups[candidate.index].destination_scope
                              : records[candidate.index].destination_scope;
  };
  auto set_candidate_scope = [&](const Candidate &candidate,
                                 DistSignalScope scope) {
    if (candidate.is_group) {
      groups[candidate.index].destination_scope = scope;
    } else {
      records[candidate.index].destination_scope = scope;
    }
  };
  auto kind_for =
      [&](DistSignalScope scope,
          DistSignalUpdateMode update_mode) -> const DistSignalKindInfo & {
    DistSignalKind kind;
    if (update_mode == DistSignalUpdateMode::kIncrement) {
      kind = scope == DistSignalScope::kSram ? DistSignalKind::kSramFlagregInc
                                             : DistSignalKind::kDramFlagregInc;
    } else if (update_mode == DistSignalUpdateMode::kValue) {
      kind = scope == DistSignalScope::kSram
                 ? DistSignalKind::kSramFlagregValue
                 : DistSignalKind::kDramFlagregValue;
    } else {
      kind = scope == DistSignalScope::kSram ? DistSignalKind::kSramMemory
                                             : DistSignalKind::kDramMemory;
    }
    return DistSignalKindInfos()[DistSignalKindIndex(kind)];
  };
  auto fits = [&](const Candidate &candidate, const DistSignalKindInfo &kind) {
    return kind.capacity < 0 ||
           counts[DistSignalKindIndex(kind.kind)] + candidate.weight <=
               kind.capacity;
  };
  auto assign_candidate = [&](const Candidate &candidate,
                              const DistSignalKindInfo &kind, bool inferred) {
    if (candidate.mandatory_increment) {
      ICHECK(kind.update_mode == DistSignalUpdateMode::kIncrement)
          << "T.dist signal " << candidate.logical_id
          << " has multiple physical senders and requires an INC flagreg, got "
          << kind.name;
    }
    if (!candidate_scope(candidate)) {
      set_candidate_scope(candidate, kind.scope);
    }
    if (candidate.is_group) {
      allocate_group(groups[candidate.index], kind, inferred);
    } else {
      allocate(records[candidate.index], kind, inferred);
    }
  };
  auto choose_flexible_scope =
      [&](const Candidate &candidate,
          DistSignalUpdateMode update_mode) -> std::optional<DistSignalScope> {
    const DistSignalKindInfo &sram =
        kind_for(DistSignalScope::kSram, update_mode);
    const DistSignalKindInfo &dram =
        kind_for(DistSignalScope::kDram, update_mode);
    bool sram_fits = fits(candidate, sram);
    bool dram_fits = fits(candidate, dram);
    if (!sram_fits && !dram_fits) {
      return std::nullopt;
    }
    if (sram_fits && !dram_fits) {
      return DistSignalScope::kSram;
    }
    if (!sram_fits && dram_fits) {
      return DistSignalScope::kDram;
    }
    int64_t sram_remaining =
        sram.capacity < 0
            ? std::numeric_limits<int64_t>::max()
            : sram.capacity - counts[DistSignalKindIndex(sram.kind)];
    int64_t dram_remaining =
        dram.capacity < 0
            ? std::numeric_limits<int64_t>::max()
            : dram.capacity - counts[DistSignalKindIndex(dram.kind)];
    return dram_remaining > sram_remaining ? DistSignalScope::kDram
                                           : DistSignalScope::kSram;
  };

  for (const Candidate &candidate : candidates) {
    if (requested_kind(candidate) == kAutoSignalKind) {
      continue;
    }
    const DistSignalKindInfo *kind =
        FindDistSignalKindInfo(requested_kind(candidate));
    ICHECK(kind);
    assign_candidate(candidate, *kind, /*inferred=*/false);
  }

  for (const Candidate &candidate : candidates) {
    if (requested_kind(candidate) != kAutoSignalKind ||
        !candidate.mandatory_increment || !candidate_scope(candidate)) {
      continue;
    }
    const DistSignalKindInfo &kind = kind_for(
        candidate_scope(candidate).value(), DistSignalUpdateMode::kIncrement);
    assign_candidate(candidate, kind, /*inferred=*/true);
  }
  for (const Candidate &candidate : candidates) {
    if (requested_kind(candidate) != kAutoSignalKind ||
        !candidate.mandatory_increment || candidate_scope(candidate)) {
      continue;
    }
    std::optional<DistSignalScope> scope =
        choose_flexible_scope(candidate, DistSignalUpdateMode::kIncrement);
    ICHECK(scope) << "No INC flagreg capacity remains for mandatory multi-"
                     "sender T.dist signal "
                  << candidate.logical_id;
    assign_candidate(candidate,
                     kind_for(scope.value(), DistSignalUpdateMode::kIncrement),
                     /*inferred=*/true);
  }

  std::vector<Candidate> flexible;
  for (const Candidate &candidate : candidates) {
    if (requested_kind(candidate) == kAutoSignalKind &&
        !candidate.mandatory_increment) {
      flexible.push_back(candidate);
    }
  }
  std::sort(flexible.begin(), flexible.end(),
            [&](const Candidate &lhs, const Candidate &rhs) {
              bool lhs_fixed = candidate_scope(lhs).has_value();
              bool rhs_fixed = candidate_scope(rhs).has_value();
              if (lhs_fixed != rhs_fixed) {
                return lhs_fixed > rhs_fixed;
              }
              int64_t lhs_score = lhs.generation_cost * rhs.weight;
              int64_t rhs_score = rhs.generation_cost * lhs.weight;
              if (lhs_score != rhs_score) {
                return lhs_score > rhs_score;
              }
              return lhs.logical_id < rhs.logical_id;
            });

  std::vector<Candidate> spilled;
  for (const Candidate &candidate : flexible) {
    std::optional<DistSignalScope> scope = candidate_scope(candidate);
    if (scope) {
      const DistSignalKindInfo &kind =
          kind_for(scope.value(), DistSignalUpdateMode::kIncrement);
      if (fits(candidate, kind)) {
        assign_candidate(candidate, kind, /*inferred=*/true);
        continue;
      }
    } else {
      scope =
          choose_flexible_scope(candidate, DistSignalUpdateMode::kIncrement);
      if (scope) {
        assign_candidate(
            candidate,
            kind_for(scope.value(), DistSignalUpdateMode::kIncrement),
            /*inferred=*/true);
        continue;
      }
    }
    spilled.push_back(candidate);
  }

  for (const Candidate &candidate : spilled) {
    std::optional<DistSignalScope> scope = candidate_scope(candidate);
    if (!scope) {
      scope = choose_flexible_scope(candidate, DistSignalUpdateMode::kValue);
    }
    if (scope) {
      const DistSignalKindInfo &value =
          kind_for(scope.value(), DistSignalUpdateMode::kValue);
      if (fits(candidate, value)) {
        assign_candidate(candidate, value, /*inferred=*/true);
        continue;
      }
    }
    DistSignalScope memory_scope =
        candidate_scope(candidate).value_or(DistSignalScope::kSram);
    assign_candidate(candidate,
                     kind_for(memory_scope, DistSignalUpdateMode::kMemory),
                     /*inferred=*/true);
  }

  std::unordered_map<const VarNode *, DistSignalRecord> plans;
  for (const DistSignalRecord &record : records) {
    plans.emplace(record.var.get(), record);
  }
  std::unordered_map<const VarNode *, DistSignalGroupRecord> group_plans;
  for (const DistSignalGroupRecord &group : groups) {
    group_plans.emplace(group.var.get(), group);
  }
  Stmt body = DistSignalPlanRewriter(plans, group_plans,
                                     topology.put_plans)(func->body);
  if (!body.same_as(func->body)) {
    func.CopyOnWrite()->body = std::move(body);
  }
  Map<ffi::String, Integer> signal_counts;
  for (const DistSignalKindInfo &info : DistSignalKindInfos()) {
    signal_counts.Set(info.name,
                      Integer(counts[DistSignalKindIndex(info.kind)]));
  }
  func = WithAttr(std::move(func), kDistSignalCountsAttr, signal_counts);
  return func;
}

// Validate each logical member at its use site, where loop/branch facts are
// available. Unknown wait indices are guarded when the state is materialized.
class DistSignalIndexBoundsPlanner : public arith::IRMutatorWithAnalyzer {
public:
  static PrimFunc Rewrite(PrimFunc func) {
    auto context = GetDistPassContext(func);
    ICHECK(context);
    arith::Analyzer analyzer;
    DistSignalIndexBoundsPlanner planner(&analyzer);
    Var rank = context.value().rank_id;
    Range ranks = Range::FromMinExtent(
        make_zero(rank.dtype()),
        make_const(rank.dtype(), context.value().world_size));
    analyzer.Bind(rank, ranks);
    planner.domains_.push_back({rank, ranks});
    Stmt body = planner.VisitStmt(func->body);
    if (!body.same_as(func->body)) {
      func.CopyOnWrite()->body = std::move(body);
    }
    return func;
  }

private:
  explicit DistSignalIndexBoundsPlanner(arith::Analyzer *analyzer)
      : arith::IRMutatorWithAnalyzer(analyzer) {}

  struct Domain {
    Var var;
    Range range;
  };

  PrimExpr Resolve(const PrimExpr &expr,
                   const Map<Var, PrimExpr> &values = {}) {
    FiniteWidthInteger::Definitions definitions;
    for (const auto &[var, value] : bindings_)
      definitions.emplace(var.get(), value);
    for (const auto &[var, value] : values)
      definitions[var.get()] = value;
    FiniteWidthInteger integers(analyzer_, 1, &definitions);
    auto value = integers.Analyze(expr);
    // Failure to model a condition is not a proof that the program is invalid.
    // Keep both paths possible without changing the original TIR expression.
    return value.valid ? analyzer_->Simplify(value.expr)
                       : Var("dist_unknown", expr.dtype());
  }

  // Find a concrete invalid Rank/loop instance. An interval merely crossing
  // the bound is not a counterexample; unknown runtime values need an assert.
  bool HasInvalidInstance(const PrimExpr &index, const PrimExpr &valid) {
    std::unordered_set<const VarNode *> needed;
    auto collect = [&](auto &&self, const PrimExpr &expr) -> void {
      PostOrderVisit(expr, [&](const ObjectRef &node) {
        if (const auto *var = node.as<VarNode>()) {
          if (needed.insert(var).second) {
            if (auto value = bindings_.Get(ffi::GetRef<Var>(var)))
              self(self, value.value());
          }
        }
      });
    };
    collect(collect, index);
    collect(collect, path_);
    std::vector<Domain> relevant;
    for (auto it = domains_.rbegin(); it != domains_.rend(); ++it) {
      if (needed.count(it->var.get())) {
        relevant.push_back(*it);
        collect(collect, it->range->min);
        collect(collect, it->range->extent);
      }
    }
    std::reverse(relevant.begin(), relevant.end());
    // Bound compile-time enumeration; exhausting it leaves a runtime check.
    int budget = 4096;
    Map<Var, PrimExpr> values;
    auto enumerate = [&](auto &&self, size_t depth) -> bool {
      if (--budget < 0) {
        return false;
      }
      PrimExpr active = Resolve(path_, values);
      if (is_zero(active)) {
        return false;
      }
      PrimExpr check = Resolve(valid, values);
      if (is_one(active) && is_zero(check)) {
        return true;
      }
      if (is_one(check) || depth == relevant.size()) {
        return false;
      }
      const Domain &domain = relevant[depth];
      PrimExpr min = Resolve(domain.range->min, values);
      PrimExpr extent = Resolve(domain.range->extent, values);
      const auto *start = min.as<IntImmNode>();
      const auto *count = extent.as<IntImmNode>();
      if (!start || !count) {
        return self(self, depth + 1);
      }
      Map<Var, PrimExpr> previous = values;
      for (int64_t offset = 0; offset < count->value && budget > 0; ++offset) {
        values.Set(domain.var,
                   make_const(domain.var.dtype(), start->value + offset));
        if (self(self, depth + 1)) {
          return true;
        }
      }
      values = std::move(previous);
      return false;
    };
    return enumerate(enumerate, 0);
  }

  Stmt VisitStmt_(const LetStmtNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (call && call->op.same_as(dist_signal_group())) {
      groups_.emplace(op->var.get(),
                      RequireIntImm(call->args[2], "signal-group count"));
      Stmt body = VisitStmt(op->body);
      groups_.erase(op->var.get());
      return LetStmt(op->var, op->value, body, op->span);
    }
    PrimExpr value = VisitExpr(op->value);
    Map<Var, PrimExpr> previous = bindings_;
    if ((op->var.dtype().is_int() || op->var.dtype().is_uint() ||
         op->var.dtype().is_bool()) &&
        SideEffect(value) <= CallEffectKind::kPure) {
      // Preserve the real expression for concrete Rank/loop enumeration.
      // Bind only its finite-width model to the mathematical analyzer.
      PrimExpr model = Resolve(value);
      bindings_.Set(op->var, value);
      analyzer_->Bind(op->var, model);
    }
    Stmt body = VisitStmt(op->body);
    bindings_ = std::move(previous);
    return LetStmt(op->var, value, body, op->span);
  }

  PrimExpr VisitExpr_(const LetNode *op) final {
    PrimExpr value = VisitExpr(op->value);
    Map<Var, PrimExpr> previous = bindings_;
    if ((op->var.dtype().is_int() || op->var.dtype().is_uint() ||
         op->var.dtype().is_bool()) &&
        SideEffect(value) <= CallEffectKind::kPure) {
      PrimExpr model = Resolve(value);
      bindings_.Set(op->var, value);
      analyzer_->Bind(op->var, model);
    }
    PrimExpr body = VisitExpr(op->body);
    bindings_ = std::move(previous);
    return Let(op->var, value, body, op->span);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    PrimExpr min = Resolve(op->min);
    PrimExpr extent = Resolve(op->extent);
    if (analyzer_->CanProve(extent <= 0)) {
      return tvm::ffi::GetRef<Stmt>(op);
    }
    Range domain = Range::FromMinExtent(min, extent);
    domains_.push_back(
        {op->loop_var, Range::FromMinExtent(op->min, op->extent)});
    analyzer_->Bind(op->loop_var, domain);
    With<arith::ConstraintContext> context(analyzer_, extent > 0);
    Stmt body = StmtExprMutator::VisitStmt_(op);
    domains_.pop_back();
    return body;
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    const auto *thread = op->node.as<IterVarNode>();
    if (op->attr_key == tir::attr::tilelang_assume) {
      With<arith::ConstraintContext> context(
          analyzer_, Resolve(Downcast<PrimExpr>(op->node)), true);
      return StmtExprMutator::VisitStmt_(op);
    }
    bool extent = thread && op->attr_key == tir::attr::thread_extent;
    if (extent) {
      domains_.push_back(
          {thread->var, Range::FromMinExtent(make_zero(thread->var.dtype()),
                                             Resolve(op->value))});
    }
    Stmt result = arith::IRMutatorWithAnalyzer::VisitStmt_(op);
    if (extent) {
      domains_.pop_back();
    }
    return result;
  }

  Stmt VisitStmt_(const AssertStmtNode *op) final {
    With<arith::ConstraintContext> context(analyzer_, Resolve(op->condition));
    return StmtExprMutator::VisitStmt_(op);
  }

  PrimExpr VisitExpr_(const SelectNode *op) final {
    // Select evaluates both values; neither can use the other branch's facts.
    return StmtExprMutator::VisitExpr_(op);
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    PrimExpr previous = path_;
    PrimExpr condition = Resolve(op->condition);
    Stmt then_case;
    Optional<Stmt> else_case;
    {
      path_ = And(previous, op->condition);
      With<arith::ConstraintContext> ctx(analyzer_, condition);
      then_case = VisitStmt(op->then_case);
    }
    if (op->else_case) {
      path_ = And(previous, Not(op->condition));
      With<arith::ConstraintContext> ctx(analyzer_, Not(condition));
      else_case = VisitStmt(op->else_case.value());
    }
    path_ = previous;
    return IfThenElse(op->condition, then_case, else_case, op->span);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::if_then_else())) {
      PrimExpr condition = VisitExpr(op->args[0]);
      PrimExpr model = Resolve(condition);
      PrimExpr previous = path_, yes, no;
      {
        path_ = And(previous, condition);
        With<arith::ConstraintContext> context(analyzer_, model);
        yes = VisitExpr(op->args[1]);
      }
      {
        path_ = And(previous, Not(condition));
        With<arith::ConstraintContext> context(analyzer_, Not(model));
        no = VisitExpr(op->args[2]);
      }
      path_ = previous;
      return Call(op->dtype, op->op, {condition, yes, no}, op->annotations,
                  op->span);
    }
    PrimExpr rewritten = arith::IRMutatorWithAnalyzer::VisitExpr_(op);
    const auto *call = rewritten.as<CallNode>();
    if (!call->op.same_as(dist_signal_ref())) {
      return rewritten;
    }
    auto group = groups_.find(call->args[0].as<VarNode>());
    ICHECK(group != groups_.end());
    PrimExpr index = call->args[1];
    ICHECK(index.dtype().is_int() && index.dtype().lanes() == 1)
        << "T.dist SignalList index must be a scalar integer";
    // Widen before comparing: count may not fit a narrow signed index dtype.
    PrimExpr wide = Cast(DataType::Int(64), index);
    PrimExpr raw_valid = And(wide >= make_zero(DataType::Int(64)),
                             wide < IntImm(DataType::Int(64), group->second));
    PrimExpr valid = Resolve(raw_valid);
    bool proven = false;
    if (SideEffect(index) > CallEffectKind::kPure) {
      // A buffer tested by an outer branch may have been written since then.
      // Use only context-free arithmetic facts (e.g. load % count) for it.
      arith::Analyzer stable;
      FiniteWidthInteger integers(&stable);
      auto value = integers.Analyze(raw_valid);
      proven = value.valid && stable.CanProve(value.expr);
    } else if (!analyzer_->CanProve(Not(Resolve(path_)))) {
      proven = analyzer_->CanProve(valid);
      ICHECK(proven || (!analyzer_->CanProve(Not(valid)) &&
                        !HasInvalidInstance(index, raw_valid)))
          << "T.dist SignalList index " << call->args[1]
          << " is out of range [0, " << group->second
          << ") for a reachable Rank/loop instance";
    }
    auto annotations = call->annotations;
    annotations.Set(kDistSignalIndexInBoundsAttr, Bool(proven));
    return Call(call->dtype, call->op, call->args, annotations, call->span);
  }

  Map<Var, PrimExpr> bindings_;
  PrimExpr path_{const_true()};
  std::vector<Domain> domains_;
  std::unordered_map<const VarNode *, int64_t> groups_;
};

class DistCommunicationValidator : public StmtExprVisitor {
public:
  void Validate(const PrimFunc &func) {
    auto world_size = func->GetAttr<Integer>(kDistWorldSizeAttr);
    int64_t world_size_value = world_size ? world_size.value()->value : 1;
    ICHECK_GT(world_size_value, 1)
        << "T.dist communication op appears in a single-Rank kernel: "
           "world_size=1 disables Rank communication";
    if (auto signal_counts =
            func->GetAttr<Map<ffi::String, Integer>>(kDistSignalCountsAttr)) {
      ICHECK_EQ(signal_counts.value().size(), DistSignalKindInfos().size());
      for (const DistSignalKindInfo &info : DistSignalKindInfos()) {
        Optional<Integer> count = signal_counts.value().Get(info.name);
        ICHECK(count) << "Missing T.dist signal count for " << info.name;
        ICHECK_GE(count.value()->value, 0);
        if (info.capacity >= 0) {
          ICHECK_LE(count.value()->value, info.capacity);
        }
      }
    }
    VisitStmt(func->body);
  }

private:
  void VisitExpr_(const CallNode *call) final {
    if (call->op.same_as(dist_signal_decl())) {
      ICHECK(false) << "tl.dist_signal_decl must be resolved by "
                       "PlanDistSignals before validation";
    } else if (call->op.same_as(dist_signal_group_decl())) {
      ICHECK(false) << "tl.dist_signal_group_decl must be resolved by "
                       "PlanDistSignals before validation";
    } else if (call->op.same_as(dist_signal())) {
      ICHECK_EQ(call->args.size(), 3U);
      ValidateSignalArgs(call, 0, 1);
      std::string expect =
          RequireStringImm(call->args[2], "resolved signal expect mode");
      ICHECK(expect == "auto" || expect == "manual");
      ICHECK(call->dtype.is_handle());
    } else if (call->op.same_as(dist_signal_group())) {
      ICHECK_EQ(call->args.size(), 4U);
      const DistSignalKindInfo &kind =
          RequireDistSignalKindInfo(call->args[0], "signal-group kind");
      int64_t base = RequireIntImm(call->args[1], "signal-group base index");
      int64_t count = RequireIntImm(call->args[2], "signal-group count");
      ICHECK_GE(base, 0);
      ICHECK_GT(count, 0);
      if (kind.capacity >= 0) {
        ICHECK_LE(base + count, kind.capacity);
      }
      std::string expect =
          RequireStringImm(call->args[3], "resolved signal-group expect mode");
      ICHECK(expect == "auto" || expect == "manual");
    } else if (call->op.same_as(dist_signal_ref())) {
      ICHECK_EQ(call->args.size(), 2U);
      ICHECK(call->args[0].dtype().is_handle());
      ICHECK(call->args[1].dtype().is_int());
    } else if (call->op.same_as(dist_signal_route())) {
      ICHECK_EQ(call->args.size(), 2U);
      ICHECK(call->args[0].dtype().is_handle());
      ICHECK(call->args[1].dtype().is_bool());
    } else if (call->op.same_as(dist_signal_group_route())) {
      ICHECK_EQ(call->args.size(), 4U);
      ICHECK(call->args[0].dtype().is_handle());
      ICHECK(call->args[1].dtype().is_int());
      ICHECK(call->args[2].dtype().is_int());
      ICHECK(call->args[3].dtype().is_bool());
    } else if (call->op.same_as(dist_signal_put())) {
      ICHECK_EQ(call->args.size(), 3U);
      ICHECK(call->args[0].dtype().is_handle());
      ICHECK(call->args[1].dtype().is_int());
      ICHECK(call->args[2].dtype().is_int());
    } else if (call->op.same_as(DistPutOp::Get())) {
      ValidatePut(call);
    } else if (call->op.same_as(dist_wait_signal())) {
      ValidateWaitSignal(call);
    } else if (call->op.same_as(dist_wait_signal_delta()) ||
               call->op.same_as(dist_test_signal())) {
      ICHECK_EQ(call->args.size(), 2U);
      ICHECK(call->args[0].dtype().is_handle());
      ICHECK(call->args[1].dtype().is_int() || call->args[1].dtype().is_uint());
    } else if (call->op.same_as(dist_rank_routed_put())) {
      ValidateRankRoutedPut(call);
    } else if (call->op.same_as(dist_routed_put())) {
      ValidateRoutedPut(call);
    } else if (call->op.same_as(dist_wait_all())) {
      ValidateWaitAll(call);
    } else if (call->op.same_as(dist_wait_signals())) {
      ICHECK_EQ(call->args.size(), 2U);
      ICHECK(call->args[0].dtype().is_handle());
      ValidateStaticRegion(NormalizeToBufferRegion(call->args[1]),
                           "T.dist.wait_signals", "expected_deltas",
                           /*allow_dram=*/false);
    } else if (call->op.same_as(dist_wait_send())) {
      ICHECK_EQ(call->args.size(), 0);
    } else if (call->op.same_as(dist_completion())) {
      ICHECK(call->args.size() == 2U || call->args.size() == 3U);
      ICHECK(call->args[0].dtype().is_handle());
      std::string mode =
          RequireStringImm(call->args.back(), "completion expect mode");
      ICHECK(mode == "auto" || mode == "manual" || mode == "all_gather" ||
             mode == "all_to_all_rank" || mode == "all_to_all_row" ||
             mode == "rank" || mode == "row")
          << "Unsupported T.dist completion mode " << mode;
      if (call->args.size() == 3U) {
        ValidateStaticRegion(
            NormalizeToBufferRegion(call->args[1]), "T.dist.completion",
            mode == "manual" ? "expected_deltas" : "recv_counts",
            /*allow_dram=*/false);
      }
    } else if (call->op.same_as(dist_completion_has_pending()) ||
               IsDistWaitAny(call) ||
               call->op.same_as(dist_wait_completion_all())) {
      ICHECK_EQ(call->args.size(), 1U);
      ICHECK(call->args[0].dtype().is_handle());
    }
    StmtExprVisitor::VisitExpr_(call);
  }

  void ValidatePut(const CallNode *call) {
    ICHECK_EQ(call->args.size(), 6);
    BufferRegion src = NormalizeToBufferRegion(call->args[0]);
    BufferRegion dst = NormalizeToBufferRegion(call->args[1]);
    const char *name = DistPutName(call->args[4]);
    ValidateStaticTransfer(src, dst, name);
    ICHECK(src->buffer->dtype == dst->buffer->dtype)
        << name << " source and destination dtypes must match";
    ICHECK_EQ(StaticElementCount(src), StaticElementCount(dst))
        << name
        << " source and destination regions must contain the same "
           "number of elements";
    ICHECK(call->args[2].dtype().is_int())
        << name << " dst_rank must have integer dtype";
    ICHECK(call->args[3].dtype().is_int())
        << name << " dst_row must have integer dtype";
    ICHECK(call->args[4].dtype().is_handle())
        << name << " signal must be a signal handle";
    ICHECK(call->args[5].dtype().is_int())
        << name << " current_core must have integer dtype";
  }

  void ValidateWaitAll(const CallNode *call) {
    ICHECK_EQ(call->args.size(), 1U)
        << "T.dist.wait_all requires one SignalList";
    ICHECK(call->args[0].dtype().is_handle())
        << "T.dist.wait_all argument must be a SignalList handle";
  }

  void ValidateWaitSignal(const CallNode *call) {
    ICHECK_EQ(call->args.size(), 1);
    ICHECK(call->args[0].dtype().is_handle())
        << "T.dist.wait_signal signal must be a signal handle";
  }

  void ValidateRoutedPut(const CallNode *call) {
    ICHECK_EQ(call->args.size(), 5U);
    BufferRegion src = NormalizeToBufferRegion(call->args[0]);
    BufferRegion dst = NormalizeToBufferRegion(call->args[1]);
    ValidateStaticTransfer(src, dst, "T.dist.routed_put");
    ICHECK(src->buffer->dtype == dst->buffer->dtype);
    ICHECK_EQ(StaticElementCount(src), StaticElementCount(dst));
    ICHECK(call->args[3].dtype().is_handle());
    ICHECK(call->args[4].dtype().is_int());
    std::vector<NormalRouteEntry> routes = ParseNormalRouteTable(call->args[2]);
    ICHECK(!routes.empty()) << "T.dist.routed_put route table cannot be empty";
  }

  void ValidateRankRoutedPut(const CallNode *call) {
    ICHECK_EQ(call->args.size(), 6U);
    BufferRegion src = NormalizeToBufferRegion(call->args[0]);
    BufferRegion dst = NormalizeToBufferRegion(call->args[1]);
    ValidateStaticTransfer(src, dst, "T.dist.routed_put");
    ICHECK(src->buffer->dtype == dst->buffer->dtype);
    ICHECK_EQ(StaticElementCount(src), StaticElementCount(dst));
    ICHECK(call->args[3].dtype().is_int())
        << "T.dist.routed_put src_rank must have integer dtype";
    ICHECK(call->args[4].dtype().is_handle());
    ICHECK(call->args[5].dtype().is_int());
    std::vector<NormalRouteEntry> routes = ParseNormalRouteTable(call->args[2]);
    ICHECK(!routes.empty()) << "T.dist.routed_put route table cannot be empty";
  }
};

// Only completions used for per-member progress own their SignalList. Other
// collectives may accumulate on the same group before a final group wait.
class DistCompletionReuseValidator : public StmtVisitor {
public:
  void Validate(const PrimFunc &func) {
    progress_uses_ = ProgressUseCollector().Collect(func->body);
    VisitStmt(func->body);
  }

private:
  // A null completion means control flow joined two different owners: neither
  // can be proven to release the group on every path.
  using ActiveGroups = std::unordered_map<const VarNode *, const VarNode *>;

  class ProgressUseCollector : public StmtExprVisitor {
  public:
    std::unordered_set<const VarNode *> Collect(const Stmt &body) {
      VisitStmt(body);
      return std::move(progress_uses_);
    }

  private:
    void VisitExpr_(const CallNode *call) final {
      if (IsDistWaitAny(call) ||
          call->op.same_as(dist_completion_has_pending())) {
        ICHECK_EQ(call->args.size(), 1U);
        const auto *completion = call->args[0].as<VarNode>();
        ICHECK(completion) << "T.dist completion progress requires a "
                              "completion handle";
        progress_uses_.insert(completion);
      }
      StmtExprVisitor::VisitExpr_(call);
    }

    std::unordered_set<const VarNode *> progress_uses_;
  };

  class WaitAnyLoopBody : public StmtVisitor {
  public:
    explicit WaitAnyLoopBody(const VarNode *completion)
        : completion_(completion) {}

    bool Drains(const Stmt &body) {
      VisitStmt(body);
      return simple_ && wait_count_ == 1;
    }

  private:
    void ObserveWait(const CallNode *call) {
      if (!IsDistWaitAny(call))
        return;
      // Only a blocking wait is guaranteed to consume exactly one member.
      ++wait_count_;
      simple_ &= call->op.same_as(dist_wait_any()) && call->args.size() == 1 &&
                 call->args[0].as<VarNode>() == completion_;
    }

    void VisitStmt_(const LetStmtNode *op) final {
      if (const auto *call = op->value.as<CallNode>())
        ObserveWait(call);
      StmtVisitor::VisitStmt_(op);
    }

    void VisitStmt_(const EvaluateNode *op) final {
      if (const auto *call = op->value.as<CallNode>()) {
        ObserveWait(call);
        simple_ &= !call->op.same_as(dist_wait_completion_all()) &&
                   !call->op.same_as(tir::builtin::break_loop()) &&
                   !call->op.same_as(tir::builtin::continue_loop()) &&
                   !call->op.same_as(tir::builtin::ret());
      }
    }

    void VisitStmt_(const IfThenElseNode *) final { simple_ = false; }
    void VisitStmt_(const ForNode *) final { simple_ = false; }
    void VisitStmt_(const WhileNode *) final { simple_ = false; }

    const VarNode *completion_;
    int wait_count_{0};
    bool simple_{true};
  };

  void VisitStmt_(const LetStmtNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (!call || !call->op.same_as(dist_completion())) {
      StmtVisitor::VisitStmt_(op);
      return;
    }
    ICHECK(!call->args.empty());
    const auto *group = call->args[0].as<VarNode>();
    ICHECK(group) << "T.dist completion requires a SignalList handle";
    ICHECK(!active_groups_.count(group))
        << "T.dist SignalList previous completion must be drained before "
           "creating another completion; use T.dist.wait_all(completion) "
           "or while T.dist.has_pending(completion): "
           "T.dist.wait_any(completion)";
    if (progress_uses_.count(op->var.get())) {
      active_groups_.emplace(group, op->var.get());
    }
    completion_groups_.emplace(op->var.get(), group);
    VisitStmt(op->body);
    completion_groups_.erase(op->var.get());
  }

  void VisitStmt_(const EvaluateNode *op) final {
    if (const auto *call = op->value.as<CallNode>()) {
      if (call->op.same_as(dist_wait_completion_all())) {
        ICHECK_EQ(call->args.size(), 1U);
        const auto *completion = call->args[0].as<VarNode>();
        auto owner = completion_groups_.find(completion);
        if (owner != completion_groups_.end()) {
          auto active = active_groups_.find(owner->second);
          if (active != active_groups_.end() && active->second == completion) {
            active_groups_.erase(active);
          }
        }
      }
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    ActiveGroups incoming = active_groups_;
    VisitStmt(op->then_case);
    ActiveGroups merged = active_groups_;
    active_groups_ = incoming;
    if (op->else_case) {
      VisitStmt(op->else_case.value());
    }
    for (const auto &[group, completion] : active_groups_) {
      auto [it, inserted] = merged.emplace(group, completion);
      if (!inserted && it->second != completion) {
        it->second = nullptr;
      }
    }
    active_groups_ = std::move(merged);
  }

  void VisitStmt_(const ForNode *op) final {
    ActiveGroups incoming = active_groups_;
    VisitStmt(op->body);
    CheckLoopBody(incoming);
    for (const auto &[group, completion] : incoming) {
      auto [it, inserted] = active_groups_.emplace(group, completion);
      if (!inserted && it->second != completion) {
        it->second = nullptr;
      }
    }
  }

  void VisitStmt_(const WhileNode *op) final {
    const auto *condition = op->condition.as<CallNode>();
    const VarNode *drained_group = nullptr;
    if (condition && condition->op.same_as(dist_completion_has_pending()) &&
        condition->args.size() == 1U) {
      const auto *completion = condition->args[0].as<VarNode>();
      auto owner = completion_groups_.find(completion);
      auto active = owner == completion_groups_.end()
                        ? active_groups_.end()
                        : active_groups_.find(owner->second);
      if (active != active_groups_.end() && active->second == completion &&
          WaitAnyLoopBody(completion).Drains(op->body)) {
        drained_group = owner->second;
      }
    }
    ActiveGroups incoming = active_groups_;
    VisitStmt(op->body);
    CheckLoopBody(incoming);
    for (const auto &[group, completion] : incoming) {
      auto [it, inserted] = active_groups_.emplace(group, completion);
      if (!inserted && it->second != completion) {
        it->second = nullptr;
      }
    }
    if (drained_group) {
      auto active = active_groups_.find(drained_group);
      if (active != active_groups_.end() &&
          active->second == condition->args[0].as<VarNode>()) {
        active_groups_.erase(active);
      }
    }
  }

  void CheckLoopBody(const ActiveGroups &incoming) const {
    for (const auto &[group, completion] : active_groups_) {
      auto before = incoming.find(group);
      ICHECK(before != incoming.end() && before->second == completion)
          << "T.dist SignalList completion created inside a loop must be "
             "drained in that iteration before the next one";
    }
  }

  ActiveGroups active_groups_;
  std::unordered_set<const VarNode *> progress_uses_;
  std::unordered_map<const VarNode *, const VarNode *> completion_groups_;
};

PrimFunc Run(PrimFunc func) {
  ValidateDistPlacement(func);
  DistOpDetector detector(/*high_level=*/true);
  if (!detector.Detect(func->body)) {
    return func;
  }
  auto target = func->GetAttr<Target>(tvm::attr::kTarget);
  ICHECK(target && TargetIsSunmmio(target.value()))
      << "T.dist operations only support the SunMMIO target";
  func = PlanSignalResources(std::move(func));
  DistCommunicationValidator().Validate(func);
  func = DistSignalIndexBoundsPlanner::Rewrite(std::move(func));
  DistCompletionReuseValidator().Validate(func);
  return func;
}

} // namespace

tvm::transform::Pass PlanDistSignals() {
  auto pass_func = [](PrimFunc func, const IRModule &,
                      const tvm::transform::PassContext &) {
    return Run(std::move(func));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.PlanDistSignals", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.PlanDistSignals", PlanDistSignals);
}

} // namespace tl
} // namespace tvm
