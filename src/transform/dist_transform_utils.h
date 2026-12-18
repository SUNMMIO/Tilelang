/*!
 * \file tl/transform/dist_transform_utils.h
 * \brief Shared utilities for Rank-level communication passes.
 */

#ifndef TVM_TL_TRANSFORM_DIST_TRANSFORM_UTILS_H_
#define TVM_TL_TRANSFORM_DIST_TRANSFORM_UTILS_H_

#include <tvm/arith/int_set.h>
#include <tvm/target/target.h>
#include <tvm/tir/stmt_functor.h>

#include <array>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "../op/dist_comm.h"
#include "../target/sunmmio_utils.h"
#include "../target/utils.h"
#include "arith/ir_mutator_with_analyzer.h"

namespace tvm {
namespace tl {
namespace dist_transform {

using namespace tir;

// PlanDistSignals owns endpoint admission. Ordinary puts carry its locality
// and, only when forwarding between rows, the participating source routes.
inline constexpr const char *kDistPutLocality = "tl.dist.put_locality";
inline constexpr const char *kDistPutRowCases = "tl.dist.put_row_cases";
inline constexpr const char *kDistRemoteRows = "tl.dist.remote_rows";
enum PutLocality { kPutLocal = 1, kPutRemote = 2 };

inline constexpr const char *kDistWorldSizeAttr = "tl.dist.world_size";
inline constexpr const char *kDistSignalCountsAttr = "tl.dist.signal_counts";
inline constexpr const char *kDistCompilerRegionAttr =
    "tl.dist.compiler_generated_region";
inline constexpr const char *kDistSignalIndexInBoundsAttr =
    "tl.dist.signal_index_in_bounds";
inline constexpr const char *kDistGatherFanoutAttr = "tl.dist.gather_fanout";
inline constexpr const char *kDistExpectedSignalKindAttr =
    "tl.dist.expected_signal_kind";
inline constexpr const char *kAutoSignalKind = "auto";
inline constexpr int kIncrementFlagregCount = 8;
inline constexpr int kValueFlagregCount = 32;

enum class DistSignalScope { kSram, kDram };
enum class DistSignalUpdateMode { kIncrement, kValue, kMemory };
enum class DistSignalKind {
  kSramFlagregInc,
  kDramFlagregInc,
  kSramFlagregValue,
  kDramFlagregValue,
  kSramMemory,
  kDramMemory,
  kCount,
};

struct DistSignalKindInfo {
  DistSignalKind kind;
  const char *name;
  DistSignalScope scope;
  DistSignalUpdateMode update_mode;
  int capacity;
  // Signal interface type; software storage can use a narrower type.
  DataType state_dtype;
  bool allow_multi_sender;
};

// Convert a validated logical delta to its finite-width software storage type.
PrimExpr CastDistStorage(DataType dtype, const PrimExpr &value);

inline DataType DistSoftwareStateDType(const DistSignalKindInfo &kind) {
  return kind.update_mode == DistSignalUpdateMode::kMemory ? DataType::UInt(32)
                                                           : kind.state_dtype;
}

inline const std::array<DistSignalKindInfo,
                        static_cast<size_t>(DistSignalKind::kCount)> &
DistSignalKindInfos() {
  static const std::array<DistSignalKindInfo,
                          static_cast<size_t>(DistSignalKind::kCount)>
      infos{{
          // SUVM signal values: increment/assign are 8-bit, memory is 64-bit.
          {DistSignalKind::kSramFlagregInc, "sram_flagreg_inc",
           DistSignalScope::kSram, DistSignalUpdateMode::kIncrement,
           kIncrementFlagregCount, DataType::UInt(8), true},
          {DistSignalKind::kDramFlagregInc, "dram_flagreg_inc",
           DistSignalScope::kDram, DistSignalUpdateMode::kIncrement,
           kIncrementFlagregCount, DataType::UInt(8), true},
          {DistSignalKind::kSramFlagregValue, "sram_flagreg_value",
           DistSignalScope::kSram, DistSignalUpdateMode::kValue,
           kValueFlagregCount, DataType::UInt(8), false},
          {DistSignalKind::kDramFlagregValue, "dram_flagreg_value",
           DistSignalScope::kDram, DistSignalUpdateMode::kValue,
           kValueFlagregCount, DataType::UInt(8), false},
          {DistSignalKind::kSramMemory, "sram_memory", DistSignalScope::kSram,
           DistSignalUpdateMode::kMemory, -1, DataType::UInt(64), false},
          {DistSignalKind::kDramMemory, "dram_memory", DistSignalScope::kDram,
           DistSignalUpdateMode::kMemory, -1, DataType::UInt(64), false},
      }};
  return infos;
}

inline const DistSignalKindInfo *
FindDistSignalKindInfo(const std::string &name) {
  for (const DistSignalKindInfo &info : DistSignalKindInfos()) {
    if (name == info.name) {
      return &info;
    }
  }
  return nullptr;
}

inline std::string RequireStringImm(const PrimExpr &expr, const char *name) {
  const auto *imm = expr.as<StringImmNode>();
  ICHECK(imm) << name << " must be a compile-time string, got " << expr;
  return imm->value;
}

inline const DistSignalKindInfo &RequireDistSignalKindInfo(const PrimExpr &expr,
                                                           const char *name) {
  std::string kind_name = RequireStringImm(expr, name);
  const DistSignalKindInfo *info = FindDistSignalKindInfo(kind_name);
  ICHECK(info) << "Unsupported T.dist signal kind " << kind_name;
  return *info;
}

inline size_t DistSignalKindIndex(DistSignalKind kind) {
  return static_cast<size_t>(kind);
}

// Both operations can consume a member. Only wait_any guarantees progress.
inline bool IsDistWaitAny(const CallNode *call) {
  return call->op.same_as(dist_wait_any()) ||
         call->op.same_as(dist_try_wait_any());
}

inline bool IsDistWaitAnyLeaf(const CallNode *call) {
  return call->op.same_as(dist_wait_any_()) ||
         call->op.same_as(dist_try_wait_any_());
}

inline bool IsHighDistOp(const CallNode *call) {
  return call->op.same_as(dist_signal_decl()) ||
         call->op.same_as(dist_signal()) ||
         call->op.same_as(dist_signal_group_decl()) ||
         call->op.same_as(dist_signal_group()) ||
         call->op.same_as(dist_signal_ref()) ||
         call->op.same_as(dist_signal_route()) ||
         call->op.same_as(dist_signal_group_route()) ||
         call->op.same_as(dist_barrier()) ||
         call->op.same_as(dist_barrier_arrive()) ||
         call->op.same_as(dist_batch_begin()) ||
         call->op.same_as(dist_submit()) ||
         call->op.same_as(dist_signal_put()) ||
         call->op.same_as(dist_test_signal()) ||
         call->op.same_as(dist_wait_signal()) ||
         call->op.same_as(dist_wait_signal_delta()) ||
         call->op.same_as(DistPutOp::Get()) ||
         call->op.same_as(DistPeerPutOp::Get()) ||
         call->op.same_as(DistRoutedPeerPutOp::Get()) ||
         call->op.same_as(dist_wait_all()) ||
         call->op.same_as(dist_wait_send()) ||
         call->op.same_as(dist_completion()) ||
         call->op.same_as(dist_completion_has_pending()) ||
         IsDistWaitAny(call) || call->op.same_as(dist_wait_completion_all()) ||
         call->op.same_as(dist_expect()) ||
         call->op.same_as(dist_rank_routed_put()) ||
         call->op.same_as(dist_routed_put()) ||
         call->op.same_as(dist_wait_signals());
}

inline bool IsLeafDistOp(const CallNode *call) {
  return call->op.same_as(dist_put_()) ||
         call->op.same_as(dist_signal_put_()) ||
         call->op.same_as(dist_batch_begin_()) ||
         call->op.same_as(dist_submit_()) ||
         call->op.same_as(dist_test_signal_()) ||
         call->op.same_as(dist_wait_signal_()) || IsDistWaitAnyLeaf(call) ||
         call->op.same_as(dist_completion_init_()) ||
         call->op.same_as(dist_wait_send()) || call->op.same_as(dist_expect_());
}

class DistOpDetector : public StmtExprVisitor {
public:
  explicit DistOpDetector(bool high_level) : high_level_(high_level) {}

  bool Detect(const Stmt &stmt) {
    VisitStmt(stmt);
    return found_;
  }

private:
  void VisitExpr_(const CallNode *call) final {
    if ((high_level_ && IsHighDistOp(call)) ||
        (!high_level_ && IsLeafDistOp(call))) {
      found_ = true;
      return;
    }
    StmtExprVisitor::VisitExpr_(call);
  }

  bool high_level_{false};
  bool found_{false};
};

inline int64_t RequireIntImm(const PrimExpr &expr, const char *name) {
  const auto *imm = expr.as<IntImmNode>();
  ICHECK(imm) << name << " must be a compile-time integer, got " << expr;
  return imm->value;
}

inline bool IsDramScope(const ffi::String &scope) {
  return scope.empty() || scope == "global";
}

inline bool RegionsMayOverlap(const Region &lhs, const Region &rhs) {
  if (lhs.size() != rhs.size()) {
    return true;
  }
  for (size_t i = 0; i < lhs.size(); ++i) {
    arith::IntSet lhs_set = arith::IntSet::FromRange(lhs[i]);
    arith::IntSet rhs_set = arith::IntSet::FromRange(rhs[i]);
    if (arith::Intersect({lhs_set, rhs_set}).IsNothing()) {
      return false;
    }
  }
  return true;
}

inline bool BufferRegionsMayOverlap(const Buffer &lhs_buffer,
                                    const Region &lhs_region,
                                    const Buffer &rhs_buffer,
                                    const Region &rhs_region) {
  if (!lhs_buffer->data.same_as(rhs_buffer->data)) {
    return false;
  }
  if (lhs_buffer.same_as(rhs_buffer) ||
      StructuralEqual()(lhs_buffer, rhs_buffer)) {
    return RegionsMayOverlap(lhs_region, rhs_region);
  }
  // Different views of the same storage may have unrelated shapes, strides,
  // or element offsets. Keep the alias conservative until physical ranges can
  // be proven disjoint.
  return true;
}

// Regions describe addresses evaluated when an operation was issued. Once a
// write changes memory used by an index, its old BufferLoad expression cannot
// be interpreted using the new value. Forget only the affected dimensions;
// immutable indices and disjoint index-storage writes retain their precision.
template <typename Overlaps>
inline Region WidenRegionForIndexWrites(const Buffer &buffer,
                                        const Region &region,
                                        const std::vector<BufferRegion> &writes,
                                        Overlaps overlaps) {
  if (writes.empty()) {
    return region;
  }
  Region widened;
  for (size_t dim = 0; dim < region.size(); ++dim) {
    const Range &range = region[dim];
    bool changed = false;
    auto check = [&](const ObjectRef &node) {
      const auto *load = node.as<BufferLoadNode>();
      if (!load || changed) {
        return;
      }
      Region read;
      for (const PrimExpr &index : load->indices) {
        read.push_back(Range::FromMinExtent(index, 1));
      }
      for (const BufferRegion &write : writes) {
        if (overlaps(load->buffer, read, write->buffer, write->region)) {
          changed = true;
          break;
        }
      }
    };
    PostOrderVisit(range->min, check);
    PostOrderVisit(range->extent, check);
    widened.push_back(changed
                          ? Range::FromMinExtent(make_zero(range->min.dtype()),
                                                 buffer->shape[dim])
                          : range);
  }
  return widened;
}

inline bool IsMultiRank(const PrimFunc &func) {
  auto world_size = func->GetAttr<Integer>(kDistWorldSizeAttr);
  return world_size && world_size.value()->value > 1;
}

class RouteExprBufferLoadDetector : public ExprVisitor {
public:
  bool Detect(const PrimExpr &expr) {
    VisitExpr(expr);
    return found_;
  }

private:
  void VisitExpr_(const BufferLoadNode *op) final {
    found_ = true;
    ExprVisitor::VisitExpr_(op);
  }

  bool found_{false};
};

struct NormalRouteEntry {
  int64_t origin_src_row;
  PrimExpr dst_rank;
  PrimExpr dst_row;
};

struct PeerRouteEntry {
  PrimExpr peer_row;
  PrimExpr dst_rank;
};

inline std::vector<NormalRouteEntry>
ParseNormalRouteTable(const PrimExpr &expr) {
  const auto *table = expr.as<CallNode>();
  ICHECK(table && table->op.same_as(dist_route_table()))
      << "Expected a T.dist route table, got " << expr;
  std::vector<NormalRouteEntry> routes;
  for (const PrimExpr &entry_expr : table->args) {
    const auto *entry = entry_expr.as<CallNode>();
    ICHECK(entry && entry->op.same_as(dist_route()));
    ICHECK_EQ(entry->args.size(), 3U);
    routes.push_back(NormalRouteEntry{
        RequireIntImm(entry->args[0], "route origin source row"),
        entry->args[1], entry->args[2]});
  }
  return routes;
}

inline std::vector<PeerRouteEntry> ParsePeerRouteTable(const PrimExpr &expr) {
  const auto *table = expr.as<CallNode>();
  ICHECK(table && table->op.same_as(dist_peer_route_table()))
      << "Expected a T.dist peer route table, got " << expr;
  std::vector<PeerRouteEntry> routes;
  for (const PrimExpr &entry_expr : table->args) {
    const auto *entry = entry_expr.as<CallNode>();
    ICHECK(entry && entry->op.same_as(dist_peer_route()));
    ICHECK_EQ(entry->args.size(), 2U);
    routes.push_back(PeerRouteEntry{entry->args[0], entry->args[1]});
  }
  return routes;
}

struct DistPassContext {
  Target target;
  int64_t world_size;
  Var rank_id;
};

inline Optional<DistPassContext> GetDistPassContext(const PrimFunc &func) {
  auto world_size = func->GetAttr<Integer>(kDistWorldSizeAttr);
  if (!world_size || world_size.value()->value <= 1) {
    return std::nullopt;
  }
  auto target = func->GetAttr<Target>(tvm::attr::kTarget);
  ICHECK(target && TargetIsSunmmio(target.value()));
  auto rank_index = func->GetAttr<Integer>("tl.dist.rank_id_param_index");
  ICHECK(rank_index) << "T.dist passes require a T.dist.RankId parameter";
  int64_t index = rank_index.value()->value;
  ICHECK_GE(index, 0);
  ICHECK_LT(index, static_cast<int64_t>(func->params.size()));
  return DistPassContext{target.value(), world_size.value()->value,
                         func->params[index]};
}

// A kernel may use T.dist.world_size() without declaring a RankId. Only
// the annotated parameter has the launch-time range [0, world_size).
inline void BindRankIdAccessBounds(const PrimFunc &func,
                                   arith::Analyzer *analyzer) {
  if (!func->GetAttr<Integer>("tl.dist.rank_id_param_index"))
    return;
  auto target = func->GetAttr<Target>(tvm::attr::kTarget);
  if (!target || !TargetIsSunmmio(target.value()))
    return;
  if (auto context = GetDistPassContext(func)) {
    const auto &rank = context.value().rank_id;
    // Only feed constant bounds to access proofs. A full Analyzer::Bind
    // also substitutes interval endpoints into unrelated let expressions,
    // which cannot represent wrapping arithmetic such as uint8(0) - rank.
    auto range = Range::FromMinExtent(
        make_zero(rank.dtype()),
        make_const(rank.dtype(), context.value().world_size));
    analyzer->const_int_bound.Bind(rank, range);
  }
}

class DistRouteMutatorBase : public arith::IRMutatorWithAnalyzer {
public:
  DistRouteMutatorBase(arith::Analyzer *analyzer, Target target,
                       int64_t world_size, Var rank_id)
      : arith::IRMutatorWithAnalyzer(analyzer), target_(std::move(target)),
        world_size_(world_size), rank_id_(std::move(rank_id)) {
    auto mesh = GetSunmmioMeshConfig(target_);
    mesh_nrows_ = mesh.nrow;
    mesh_ncols_ = mesh.ncol;
  }

protected:
  PrimExpr I32(int64_t value) const { return IntImm(DataType::Int(32), value); }

  PrimExpr CurrentRow(const PrimExpr &current_core) {
    return analyzer_->Simplify(floordiv(current_core, I32(mesh_ncols_)));
  }

  PrimExpr CurrentCol(const PrimExpr &current_core) {
    return analyzer_->Simplify(floormod(current_core, I32(mesh_ncols_)));
  }

  Map<Var, PrimExpr>
  MakeSourceSubstitution(const Var &current_core, int64_t src_row,
                         std::optional<int64_t> src_rank = std::nullopt) {
    PrimExpr source_core =
        I32(src_row * mesh_ncols_) + CurrentCol(current_core);
    Map<Var, PrimExpr> substitution{{current_core, source_core}};
    if (src_rank) {
      substitution.Set(rank_id_, I32(src_rank.value()));
    }
    return substitution;
  }

  PrimExpr RewriteForSource(const PrimExpr &expr, const Var &current_core,
                            int64_t src_row,
                            std::optional<int64_t> src_rank = std::nullopt) {
    return analyzer_->Simplify(Substitute(
        expr, MakeSourceSubstitution(current_core, src_row, src_rank)));
  }

  // Only statically inactive sources are excluded. A runtime condition
  // can still issue a descriptor, so its physical endpoint must be legal.
  Optional<PrimExpr> ParticipatingSource(const PrimExpr &predicate,
                                         const Map<Var, PrimExpr> &source) {
    auto active = analyzer_->Simplify(Substitute(predicate, source));
    return analyzer_->CanProve(Not(active)) ? Optional<PrimExpr>()
                                            : Optional<PrimExpr>(active);
  }

  void ValidateRouteExpression(const PrimExpr &expr, const char *name,
                               const char *op_name = "T.dist.routed_put") {
    ICHECK(!RouteExprBufferLoadDetector().Detect(expr))
        << op_name << " " << name
        << " cannot depend on BufferLoad in automatic row routing";
  }

  void ValidateResolvedEndpoint(const PrimExpr &dst_rank,
                                const PrimExpr &dst_row,
                                const char *op_name = "T.dist.put") {
    ICHECK(analyzer_->CanProve(dst_rank >= I32(0)) &&
           analyzer_->CanProve(dst_rank < I32(world_size_)))
        << op_name << " cannot prove dst_rank is in [0, " << world_size_
        << "): " << dst_rank;
    ICHECK(analyzer_->CanProve(dst_row >= I32(0)) &&
           analyzer_->CanProve(dst_row < I32(mesh_nrows_)))
        << op_name << " cannot prove dst_row is in [0, " << mesh_nrows_
        << "): " << dst_row;
  }

  bool IsRowInvariantPredicate(const PrimExpr &predicate,
                               const Var &current_core) {
    if (RouteExprBufferLoadDetector().Detect(predicate)) {
      return false;
    }
    PrimExpr baseline = RewriteForSource(predicate, current_core, 0);
    for (int64_t row = 1; row < mesh_nrows_; ++row) {
      PrimExpr candidate = RewriteForSource(predicate, current_core, row);
      if (!analyzer_->CanProve(baseline == candidate)) {
        return false;
      }
    }
    return true;
  }

  Target target_;
  int64_t world_size_;
  Var rank_id_;
  int mesh_nrows_{1};
  int mesh_ncols_{1};
};

} // namespace dist_transform
} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_DIST_TRANSFORM_UTILS_H_
