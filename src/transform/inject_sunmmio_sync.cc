/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership. The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*!
 * \file inject_sunmmio_sync.cc
 * \brief Inject hardware-unit synchronization and collective launch/completion
 * barriers.
 */

#include <tvm/arith/analyzer.h>
#include <tvm/arith/pattern.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/target/target.h>
#include <tvm/tir/analysis.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/expr.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

#include "../op/builtin.h"
#include "../op/comm.h"
#include "../op/utils.h"
#include "../target/sunmmio_utils.h"
#include "common/attr.h"
#include "common/mx_view.h"
#include "common/sunmmio_lowered_alias.h"
#include "common/sunmmio_physical_region.h"

namespace tvm {
namespace tl {

using namespace tir;
using namespace tir::transform;

namespace {

PrimExpr I64Imm(int64_t value) { return IntImm(DataType::Int(64), value); }

PrimExpr AsI64(PrimExpr value) {
  if (const auto *imm = value.as<IntImmNode>()) {
    return I64Imm(imm->value);
  }
  if (value.dtype() == DataType::Int(64)) {
    return value;
  }
  return Cast(DataType::Int(64), value);
}

PrimExpr CoreBitMask(PrimExpr core_id) {
  if (const auto *imm = core_id.as<IntImmNode>()) {
    ICHECK_GE(imm->value, 0);
    ICHECK_LT(imm->value, 64)
        << "barrier mask currently supports core ids in [0, 64)";
    return I64Imm(static_cast<int64_t>(uint64_t{1} << imm->value));
  }
  return I64Imm(1) << AsI64(core_id);
}

bool SamePrimExpr(const PrimExpr &lhs, const PrimExpr &rhs) {
  return StructuralEqual()(lhs, rhs);
}

struct BarrierMaskInfo {
  PrimExpr expr;
  std::vector<int64_t> candidates;
};

void AddUniqueInt64(std::vector<int64_t> *values, int64_t value) {
  if (std::find(values->begin(), values->end(), value) == values->end()) {
    values->push_back(value);
  }
}

uint64_t UnsignedMask(int64_t value) { return static_cast<uint64_t>(value); }

std::optional<int64_t> FloorDivInt64(int64_t lhs, int64_t rhs) {
  if (rhs == 0) {
    return std::nullopt;
  }
  int64_t quotient = lhs / rhs;
  int64_t remainder = lhs % rhs;
  if (remainder != 0 && ((remainder > 0) != (rhs > 0))) {
    --quotient;
  }
  return quotient;
}

std::optional<int64_t> EvalInt64(PrimExpr expr, arith::Analyzer *analyzer) {
  if (analyzer) {
    expr = analyzer->Simplify(expr);
  }
  if (const auto *imm = expr.as<IntImmNode>()) {
    return static_cast<int64_t>(imm->value);
  }
  if (const auto *op = expr.as<CastNode>()) {
    return EvalInt64(op->value, analyzer);
  }

  auto eval_binary = [&](const PrimExpr &a, const PrimExpr &b,
                         auto fn) -> std::optional<int64_t> {
    std::optional<int64_t> lhs = EvalInt64(a, analyzer);
    std::optional<int64_t> rhs = EvalInt64(b, analyzer);
    if (!lhs || !rhs) {
      return std::nullopt;
    }
    return fn(*lhs, *rhs);
  };

  if (const auto *op = expr.as<AddNode>()) {
    return eval_binary(op->a, op->b,
                       [](int64_t a, int64_t b) { return a + b; });
  }
  if (const auto *op = expr.as<SubNode>()) {
    return eval_binary(op->a, op->b,
                       [](int64_t a, int64_t b) { return a - b; });
  }
  if (const auto *op = expr.as<MulNode>()) {
    return eval_binary(op->a, op->b,
                       [](int64_t a, int64_t b) { return a * b; });
  }
  if (const auto *op = expr.as<DivNode>()) {
    return eval_binary(op->a, op->b, [](int64_t a, int64_t b) {
      return b == 0 ? std::optional<int64_t>() : std::optional<int64_t>(a / b);
    });
  }
  if (const auto *op = expr.as<ModNode>()) {
    return eval_binary(op->a, op->b, [](int64_t a, int64_t b) {
      return b == 0 ? std::optional<int64_t>() : std::optional<int64_t>(a % b);
    });
  }
  if (const auto *op = expr.as<FloorDivNode>()) {
    return eval_binary(
        op->a, op->b, [](int64_t a, int64_t b) { return FloorDivInt64(a, b); });
  }
  if (const auto *op = expr.as<FloorModNode>()) {
    return eval_binary(op->a, op->b, [](int64_t a, int64_t b) {
      std::optional<int64_t> div = FloorDivInt64(a, b);
      return div ? std::optional<int64_t>(a - *div * b)
                 : std::optional<int64_t>();
    });
  }
  if (const auto *op = expr.as<EQNode>()) {
    return eval_binary(op->a, op->b,
                       [](int64_t a, int64_t b) { return a == b ? 1 : 0; });
  }
  if (const auto *op = expr.as<NENode>()) {
    return eval_binary(op->a, op->b,
                       [](int64_t a, int64_t b) { return a != b ? 1 : 0; });
  }
  if (const auto *op = expr.as<LTNode>()) {
    return eval_binary(op->a, op->b,
                       [](int64_t a, int64_t b) { return a < b ? 1 : 0; });
  }
  if (const auto *op = expr.as<LENode>()) {
    return eval_binary(op->a, op->b,
                       [](int64_t a, int64_t b) { return a <= b ? 1 : 0; });
  }
  if (const auto *op = expr.as<GTNode>()) {
    return eval_binary(op->a, op->b,
                       [](int64_t a, int64_t b) { return a > b ? 1 : 0; });
  }
  if (const auto *op = expr.as<GENode>()) {
    return eval_binary(op->a, op->b,
                       [](int64_t a, int64_t b) { return a >= b ? 1 : 0; });
  }
  if (const auto *op = expr.as<SelectNode>()) {
    std::optional<int64_t> cond = EvalInt64(op->condition, analyzer);
    return cond ? EvalInt64(*cond != 0 ? op->true_value : op->false_value,
                            analyzer)
                : std::optional<int64_t>();
  }
  if (const auto *call = expr.as<CallNode>()) {
    const auto *op = call->op.as<OpNode>();
    if (!op || call->args.size() != 2) {
      return std::nullopt;
    }
    if (op->name == "tir.bitwise_or") {
      return eval_binary(
          call->args[0], call->args[1], [](int64_t a, int64_t b) {
            return static_cast<int64_t>(UnsignedMask(a) | UnsignedMask(b));
          });
    }
    if (op->name == "tir.bitwise_and") {
      return eval_binary(
          call->args[0], call->args[1], [](int64_t a, int64_t b) {
            return static_cast<int64_t>(UnsignedMask(a) & UnsignedMask(b));
          });
    }
    if (op->name == "tir.bitwise_xor") {
      return eval_binary(
          call->args[0], call->args[1], [](int64_t a, int64_t b) {
            return static_cast<int64_t>(UnsignedMask(a) ^ UnsignedMask(b));
          });
    }
    if (op->name == "tir.shift_left") {
      return eval_binary(call->args[0], call->args[1],
                         [](int64_t a, int64_t b) {
                           if (b < 0 || b >= 64) {
                             return std::optional<int64_t>();
                           }
                           return std::optional<int64_t>(
                               static_cast<int64_t>(UnsignedMask(a) << b));
                         });
    }
  }
  return std::nullopt;
}

int CountMaskBits(uint64_t mask) {
  return static_cast<int>(__builtin_popcountll(mask));
}

bool IsMaskWithinMesh(uint64_t mask, int total_cores) {
  if (total_cores == 64) {
    return true;
  }
  return (mask & ~((uint64_t{1} << total_cores) - 1)) == 0;
}

bool MaskAlignedWithDirection(uint64_t mask, int direction, int mesh_nrow,
                              int mesh_ncol) {
  int total_cores = mesh_nrow * mesh_ncol;
  if (mask == 0 || !IsMaskWithinMesh(mask, total_cores)) {
    return false;
  }
  int min_participants =
      direction == 0 ? std::min(mesh_ncol, 2) : std::min(mesh_nrow, 2);
  if (CountMaskBits(mask) < min_participants) {
    return false;
  }

  int ref_row = -1;
  int ref_col = -1;
  for (int core = 0; core < total_cores; ++core) {
    if ((mask & (uint64_t{1} << core)) == 0) {
      continue;
    }
    int row = core / mesh_ncol;
    int col = core % mesh_ncol;
    if (ref_row < 0) {
      ref_row = row;
      ref_col = col;
    } else if ((direction == 0 && row != ref_row) ||
               (direction == 1 && col != ref_col)) {
      return false;
    }
  }
  return true;
}

class VarCollector : public ExprVisitor {
public:
  void VisitExpr_(const VarNode *op) final {
    Var var = ffi::GetRef<Var>(op);
    for (const Var &existing : vars) {
      if (existing.same_as(var)) {
        return;
      }
    }
    vars.push_back(var);
  }

  std::vector<Var> vars;
};

bool ExprUsesAnyVar(const PrimExpr &expr, const std::vector<Var> &vars) {
  VarCollector collector;
  collector(expr);
  for (const Var &used : collector.vars) {
    for (const Var &candidate : vars) {
      if (used.same_as(candidate)) {
        return true;
      }
    }
  }
  return false;
}

using CandidateDomains =
    std::unordered_map<const VarNode *, std::vector<int64_t>>;

std::optional<std::vector<int64_t>>
EnumerateMaskCandidates(PrimExpr expr, int direction, int mesh_nrow,
                        int mesh_ncol, const CandidateDomains &domains,
                        arith::Analyzer *analyzer) {
  VarCollector collector;
  collector(expr);
  if (collector.vars.empty()) {
    std::optional<int64_t> value = EvalInt64(expr, analyzer);
    if (value && MaskAlignedWithDirection(UnsignedMask(*value), direction,
                                          mesh_nrow, mesh_ncol)) {
      return std::vector<int64_t>{*value};
    }
    return std::nullopt;
  }

  size_t num_cases = 1;
  for (const Var &var : collector.vars) {
    auto domain = domains.find(var.get());
    if (domain == domains.end() || domain->second.empty() ||
        num_cases > 4096U / domain->second.size()) {
      return std::nullopt;
    }
    num_cases *= domain->second.size();
  }

  std::vector<int64_t> candidates;
  for (size_t case_id = 0; case_id < num_cases; ++case_id) {
    Map<Var, PrimExpr> var_map;
    size_t case_value = case_id;
    for (const Var &var : collector.vars) {
      const std::vector<int64_t> &domain = domains.at(var.get());
      int64_t value = domain[case_value % domain.size()];
      case_value /= domain.size();
      var_map.Set(var, IntImm(var.dtype(), value));
    }
    PrimExpr candidate_expr = Substitute(expr, var_map);
    if (analyzer) {
      candidate_expr = analyzer->Simplify(candidate_expr);
    }
    std::optional<int64_t> value = EvalInt64(candidate_expr, analyzer);
    if (!value) {
      return std::nullopt;
    }
    if (!MaskAlignedWithDirection(UnsignedMask(*value), direction, mesh_nrow,
                                  mesh_ncol)) {
      return std::nullopt;
    }
    AddUniqueInt64(&candidates, *value);
  }
  return candidates;
}

Array<PrimExpr> MakeBarrierArgs(const BarrierMaskInfo &info) {
  Array<PrimExpr> args;
  args.push_back(info.expr);
  for (int64_t mask : info.candidates) {
    args.push_back(I64Imm(mask));
  }
  return args;
}

Array<PrimExpr> MakeBarrierInitArgs(const BarrierMaskInfo &info) {
  if (info.candidates.empty()) {
    return MakeBarrierArgs(info);
  }
  Array<PrimExpr> args;
  args.push_back(I64Imm(-1));
  for (int64_t mask : info.candidates) {
    args.push_back(I64Imm(mask));
  }
  return args;
}

BarrierMaskInfo BarrierMaskInfoFromArgs(const Array<PrimExpr> &args) {
  ICHECK_GE(args.size(), 1U) << "barrier call requires participant_mask";
  BarrierMaskInfo info;
  info.expr = args[0];
  for (size_t i = 1; i < args.size(); ++i) {
    const auto *imm = args[i].as<IntImmNode>();
    ICHECK(imm) << "barrier candidate masks must be IntImm";
    AddUniqueInt64(&info.candidates, static_cast<int64_t>(imm->value));
  }
  return info;
}

BarrierMaskInfo BarrierMaskInfoFromBroadcast(const CallNode *call) {
  auto mask = call->annotations.Get(kCommBarrierMaskAttr);
  ICHECK(mask) << "tl.broadcast_ is missing its planned barrier mask";
  BarrierMaskInfo info;
  info.expr = Downcast<PrimExpr>(*mask);
  if (auto candidates = call->annotations.Get(kCommBarrierCandidateMasksAttr)) {
    for (const Integer &candidate : Downcast<Array<Integer>>(*candidates)) {
      AddUniqueInt64(&info.candidates, candidate.IntValue());
    }
  }
  return info;
}

bool SameBarrierMaskInfo(const BarrierMaskInfo &lhs,
                         const BarrierMaskInfo &rhs) {
  return SamePrimExpr(lhs.expr, rhs.expr) && lhs.candidates == rhs.candidates;
}

void AddUniqueBarrierMaskInfo(std::vector<BarrierMaskInfo> *values,
                              const BarrierMaskInfo &value) {
  for (const BarrierMaskInfo &existing : *values) {
    if (SameBarrierMaskInfo(existing, value)) {
      return;
    }
  }
  values->push_back(value);
}

bool BroadcastCallHasSrcCore(const CallNode *call) {
  ICHECK_GE(call->args.size(), static_cast<size_t>(kBroadcastArgCount))
      << "broadcast_() call is missing its fixed argument prefix";
  size_t fixed_and_source_args = call->args.size();
  if (ParseSunmmioOdmaUnitExpr(call->args.back())) {
    --fixed_and_source_args;
  }
  ICHECK(fixed_and_source_args == static_cast<size_t>(kBroadcastArgCount) ||
         fixed_and_source_args == static_cast<size_t>(kBroadcastArgCount + 1))
      << "broadcast_() expects fixed args plus optional src_core";
  return fixed_and_source_args == static_cast<size_t>(kBroadcastArgCount + 1);
}

PrimExpr GetBroadcastSrcCore(const CallNode *call) {
  ICHECK(BroadcastCallHasSrcCore(call))
      << "broadcast_() call does not carry optional src_core";
  size_t index = call->args.size() - 1;
  if (ParseSunmmioOdmaUnitExpr(call->args.back())) {
    --index;
  }
  return call->args[index];
}

class UnsafeLoopDomainExprDetector : public ExprVisitor {
public:
  bool HasUnsafeExpr() const { return has_unsafe_expr_; }

  void VisitExpr_(const VarNode *op) final {
    if (op->dtype.is_handle()) {
      has_unsafe_expr_ = true;
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final { has_unsafe_expr_ = true; }

  void VisitExpr_(const CallNode *op) final {
    if (op->dtype.is_handle()) {
      has_unsafe_expr_ = true;
      return;
    }
    ExprVisitor::VisitExpr_(op);
  }

private:
  bool has_unsafe_expr_{false};
};

bool CanUseLoopDomainForRegionCover(const PrimExpr &expr) {
  if (!expr.defined() || expr.dtype().is_handle()) {
    return false;
  }
  UnsafeLoopDomainExprDetector detector;
  detector(expr);
  return !detector.HasUnsafeExpr();
}

Region CoverRegionWithLoopDomain(const Region &region, const Var &loop_var,
                                 const Range &loop_domain) {
  ffi::Map<Var, arith::IntSet> domains;
  domains.Set(loop_var, arith::IntSet::FromRange(loop_domain));
  ffi::Array<arith::IntSet> relaxed = arith::EvalSet(region, domains);
  ICHECK_EQ(relaxed.size(), region.size());

  Region covered;
  covered.reserve(relaxed.size());
  arith::Analyzer analyzer;
  for (const arith::IntSet &set : relaxed) {
    PrimExpr min = analyzer.Simplify(set.min());
    PrimExpr extent = analyzer.Simplify(set.max() - min + 1);
    covered.push_back(Range::FromMinExtent(min, extent));
  }
  return covered;
}

bool IsRsramBuffer(const Buffer &buffer) {
  return buffer.scope() == kSunmmioScopeRSRAM || buffer.scope() == "local";
}

class BufferLoadCollector : public ExprVisitor {
public:
  void VisitExpr_(const BufferLoadNode *op) final {
    if (IsRsramBuffer(op->buffer)) {
      Region region;
      for (const PrimExpr &index : op->indices) {
        region.push_back(Range::FromMinExtent(index, 1));
      }
      loads.emplace_back(op->buffer, std::move(region));
    }
    ExprVisitor::VisitExpr_(op);
  }

  std::vector<std::pair<Buffer, Region>> loads;
};

enum class AccessProducerKind {
  kAsync,
  kTileLoad,
  kTileStore,
};

struct UnitAccess {
  Buffer buffer;
  Region region;
  bool write{false};
  AccessProducerKind producer_kind{AccessProducerKind::kAsync};
  SunmmioSyncUnits units{kSunmmioSyncNone};
  SunmmioSyncUnits resource_units{kSunmmioSyncNone};
  PrimExpr extra_byte_offset;
  const CallNode *shift_identity{nullptr};
  bool whole_storage{false};
};

bool SameUnitAccess(const UnitAccess &lhs, const UnitAccess &rhs) {
  bool same_buffer = lhs.buffer.same_as(rhs.buffer) ||
                     (lhs.buffer->data.same_as(rhs.buffer->data) &&
                      StructuralEqual()(lhs.buffer, rhs.buffer));
  return same_buffer && StructuralEqual()(lhs.region, rhs.region) &&
         lhs.write == rhs.write && lhs.producer_kind == rhs.producer_kind &&
         lhs.units == rhs.units && lhs.resource_units == rhs.resource_units &&
         lhs.whole_storage == rhs.whole_storage &&
         ((!lhs.extra_byte_offset.defined() &&
           !rhs.extra_byte_offset.defined()) ||
          (lhs.extra_byte_offset.defined() && rhs.extra_byte_offset.defined() &&
           StructuralEqual()(lhs.extra_byte_offset, rhs.extra_byte_offset))) &&
         lhs.shift_identity == rhs.shift_identity;
}

void AppendUniqueAccess(std::vector<UnitAccess> *accesses,
                        const UnitAccess &access) {
  if (std::none_of(accesses->begin(), accesses->end(),
                   [&](const UnitAccess &existing) {
                     return SameUnitAccess(existing, access);
                   })) {
    accesses->push_back(access);
  }
}

bool AccessRegionsMayOverlap(const UnitAccess &lhs, const UnitAccess &rhs,
                             const MXViewMap &views,
                             arith::Analyzer *analyzer) {
  if (!MXStorageRoot(lhs.buffer, views)
           .same_as(MXStorageRoot(rhs.buffer, views))) {
    return false;
  }
  if (SunmmioLoweredShiftIdentitiesDiffer(lhs.shift_identity,
                                          rhs.shift_identity)) {
    return true;
  }

  auto left = views.find(lhs.buffer->data.get());
  auto right = views.find(rhs.buffer->data.get());
  if (left != views.end() || right != views.end()) {
    if (left == views.end() || right == views.end())
      return true;
    if (lhs.whole_storage || rhs.whole_storage) {
      return lhs.write || rhs.write;
    }
    auto normalize_field = [&](const UnitAccess &access,
                               const MXViewInfo &info) {
      if (!info.binding->annotations.count(kMXFieldLayout) ||
          !info.binding->annotations.count(kMXFieldOffset)) {
        return std::optional<SunmmioPhysicalRegion>();
      }
      const ffi::Any &offset_value =
          info.binding->annotations.at(kMXFieldOffset);
      int64_t field_offset = 0;
      if (auto offset = offset_value.as<Integer>()) {
        field_offset = offset.value().IntValue();
      } else if (const auto *offset = offset_value.as<IntImmNode>()) {
        field_offset = offset->value;
      } else {
        return std::optional<SunmmioPhysicalRegion>();
      }
      return NormalizeSunmmioLayoutPhysicalRegion(
          BufferRegion(access.buffer, access.region),
          Downcast<Layout>(info.binding->annotations.at(kMXFieldLayout)),
          info.parent->data, field_offset, access.extra_byte_offset, analyzer);
    };
    std::optional<SunmmioPhysicalRegion> left_physical =
        normalize_field(lhs, left->second);
    std::optional<SunmmioPhysicalRegion> right_physical =
        normalize_field(rhs, right->second);
    if (left_physical && right_physical) {
      return !CanProveSunmmioPhysicalRegionsDisjoint(*left_physical,
                                                     *right_physical, analyzer);
    }
    bool no_extra_offsets =
        (!lhs.extra_byte_offset.defined() ||
         analyzer->CanProveEqual(lhs.extra_byte_offset, 0)) &&
        (!rhs.extra_byte_offset.defined() ||
         analyzer->CanProveEqual(rhs.extra_byte_offset, 0));
    if (left->second.field != right->second.field && no_extra_offsets)
      return false;
    return true;
  }
  if (!lhs.buffer->data.same_as(rhs.buffer->data)) {
    return false;
  }
  if (lhs.whole_storage || rhs.whole_storage) {
    return lhs.write || rhs.write;
  }
  if (((lhs.units | rhs.units) & (kSunmmioSyncHlink | kSunmmioSyncVlink)) &&
      lhs.buffer.scope() == kSunmmioScopeRSRAM) {
    // NPU-IR treats RSRAM views of the same allocation with different
    // shifts as aliases when verifying multicast completion.
    PrimExpr left_shift =
        lhs.extra_byte_offset.defined() ? lhs.extra_byte_offset : PrimExpr(0);
    PrimExpr right_shift =
        rhs.extra_byte_offset.defined() ? rhs.extra_byte_offset : PrimExpr(0);
    if (!analyzer->CanProveEqual(left_shift, right_shift)) {
      return lhs.write || rhs.write;
    }
  }

  BufferRegion left_region(lhs.buffer, lhs.region);
  BufferRegion right_region(rhs.buffer, rhs.region);
  std::optional<SunmmioPhysicalRegion> left_physical =
      NormalizeSunmmioPhysicalRegion(left_region, lhs.extra_byte_offset,
                                     analyzer);
  std::optional<SunmmioPhysicalRegion> right_physical =
      NormalizeSunmmioPhysicalRegion(right_region, rhs.extra_byte_offset,
                                     analyzer);
  if (left_physical && right_physical &&
      CanProveSunmmioPhysicalRegionsDisjoint(*left_physical, *right_physical,
                                             analyzer)) {
    return false;
  }
  return true;
}

bool NeedsUnitSync(const UnitAccess &producer, const UnitAccess &consumer) {
  if (producer.producer_kind == AccessProducerKind::kAsync) {
    return true;
  }
  if (consumer.producer_kind != AccessProducerKind::kAsync) {
    return false;
  }
  if (producer.producer_kind == AccessProducerKind::kTileStore) {
    return true;
  }
  return producer.producer_kind == AccessProducerKind::kTileLoad &&
         consumer.write;
}

bool HasStaticSerialBounds(const ForNode *loop) {
  PrimExpr step_expr =
      loop->step.value_or(make_const(loop->loop_var.dtype(), 1));
  const auto *step = step_expr.as<IntImmNode>();
  return loop->kind == ForKind::kSerial && !loop->thread_binding.defined() &&
         loop->min.as<IntImmNode>() && loop->extent.as<IntImmNode>() && step &&
         step->value > 0;
}

bool IsStaticSerialLoop(const ForNode *loop) {
  return loop->annotations.empty() && HasStaticSerialBounds(loop);
}

bool IsUniformScope(const Stmt &stmt, bool allow_deferred_sync = false) {
  const auto *loop = stmt.as<ForNode>();
  const auto *block = stmt.as<BlockRealizeNode>();
  const auto *alloc = stmt.as<AllocateNode>();
  const auto *realize = stmt.as<BufferRealizeNode>();
  bool uniform_loop = !loop || IsStaticSerialLoop(loop) ||
                      (allow_deferred_sync && loop->annotations.size() == 1 &&
                       loop->annotations.count(kSunmmioLoopDeferredSync) &&
                       HasStaticSerialBounds(loop));
  return !stmt.as<IfThenElseNode>() && !stmt.as<WhileNode>() &&
         !stmt.as<AssertStmtNode>() && uniform_loop &&
         (!block || is_one(block->predicate)) &&
         (!alloc || is_one(alloc->condition)) &&
         (!realize || is_one(realize->condition));
}

const CallNode *GetEvaluateCall(const Stmt &stmt) {
  const auto *evaluate = stmt.as<EvaluateNode>();
  return evaluate ? evaluate->value.as<CallNode>() : nullptr;
}

const CallNode *GetBroadcast(const Stmt &stmt) {
  const auto *call = GetEvaluateCall(stmt);
  return call && call->op.same_as(broadcast_()) ? call : nullptr;
}

class InjectUnitSyncRewriter : public StmtMutator {
public:
  explicit InjectUnitSyncRewriter(arith::Analyzer *analyzer)
      : analyzer_(analyzer) {}

  Stmt operator()(Stmt body) {
    views_ = CollectMXViews(body);
    Stmt rewritten = VisitStmt(body);
    SunmmioSyncUnits pending_links = PendingUnits() & kLinkUnits;
    CompleteUnits(pending_links);
    return AppendSync(std::move(rewritten), pending_links);
  }

private:
  struct ControlFlowSummary {
    std::vector<UnitAccess> accesses;
    std::vector<UnitAccess> exit_state;
    SunmmioSyncUnits forced_units{kSunmmioSyncNone};
  };

  MXViewMap views_;
  arith::Analyzer *analyzer_;
  ControlFlowSummary *active_summary_{nullptr};
  static constexpr SunmmioSyncUnits kTileMemoryUnits =
      kSunmmioSyncVector | kSunmmioSyncRsram;
  static constexpr SunmmioSyncUnits kLinkUnits =
      kSunmmioSyncHlink | kSunmmioSyncVlink;
  static constexpr SunmmioSyncUnits kOdmaUnits =
      kSunmmioSyncOdma0 | kSunmmioSyncOdma1;
  static constexpr SunmmioSyncUnits kLocalTransferAndComputeUnits =
      kOdmaUnits | kSunmmioSyncTc;
  static constexpr SunmmioSyncUnits kAllUnits =
      kLocalTransferAndComputeUnits | kLinkUnits | kTileMemoryUnits;

  struct LoopOperation {
    Stmt stmt;
    std::vector<UnitAccess> accesses;
    SunmmioSyncUnits units;
    SunmmioSyncUnits resources;
    PrimExpr participants;
    Array<Integer> candidate_masks;
  };

  bool uniform_loop_scope_{true};
  bool straight_line_scope_{true};
  SunmmioSyncUnits loop_entry_launches_{kSunmmioSyncNone};

  static SunmmioSyncUnits UnitsInState(const std::vector<UnitAccess> &state) {
    SunmmioSyncUnits units = kSunmmioSyncNone;
    for (const UnitAccess &access : state) {
      units |= access.units;
    }
    return units;
  }

  static std::vector<UnitAccess>
  MergeStates(const std::vector<UnitAccess> &lhs,
              const std::vector<UnitAccess> &rhs) {
    std::vector<UnitAccess> merged = lhs;
    for (const UnitAccess &access : rhs) {
      AppendUniqueAccess(&merged, access);
    }
    return merged;
  }

  void ObserveAccesses(const std::vector<UnitAccess> &accesses) {
    if (!active_summary_) {
      return;
    }
    for (const UnitAccess &access : accesses) {
      AppendUniqueAccess(&active_summary_->accesses, access);
    }
  }

  ControlFlowSummary AnalyzeControlFlowBody(const Stmt &body) {
    std::vector<UnitAccess> saved_pending = std::move(pending_);
    ControlFlowSummary *saved_summary = active_summary_;

    pending_.clear();
    ControlFlowSummary summary;
    active_summary_ = &summary;
    VisitStmt(body);
    summary.exit_state = pending_;

    pending_ = std::move(saved_pending);
    active_summary_ = saved_summary;
    return summary;
  }

  SunmmioSyncUnits
  RequiredSyncAgainst(const std::vector<UnitAccess> &producers,
                      const std::vector<UnitAccess> &consumers) const {
    SunmmioSyncUnits required = kSunmmioSyncNone;
    for (const UnitAccess &consumer : consumers) {
      for (const UnitAccess &producer : producers) {
        // A broadcast keeps the sending ODMA's configuration live until its
        // link completes. Another transfer on that ODMA can overwrite it even
        // when the buffer regions are disjoint.
        bool reuses_mcast_odma = (producer.units & kLinkUnits) != 0 &&
                                 (producer.resource_units &
                                  consumer.resource_units & kOdmaUnits) != 0;
        // Disjoint operands still use the same TensorCore execution resource.
        bool reuses_tc =
            (producer.units & consumer.units & kSunmmioSyncTc) != 0;
        if (reuses_mcast_odma || reuses_tc ||
            (AccessRegionsMayOverlap(producer, consumer, views_, analyzer_) &&
             NeedsUnitSync(producer, consumer))) {
          required |= producer.units;
        }
      }
    }
    return required;
  }

  bool AccessesShareStorage(const UnitAccess &lhs,
                            const UnitAccess &rhs) const {
    auto left = views_.find(lhs.buffer->data.get());
    auto right = views_.find(rhs.buffer->data.get());
    if (left != views_.end() || right != views_.end()) {
      if (!MXStorageRoot(lhs.buffer, views_)
               .same_as(MXStorageRoot(rhs.buffer, views_))) {
        return false;
      }
      return left == views_.end() || right == views_.end() ||
             left->second.field == right->second.field;
    }
    return lhs.buffer->data.same_as(rhs.buffer->data);
  }

  static PrimExpr LoopStep(const ForNode *loop) {
    if (!loop->step.defined() || is_zero(loop->step.value())) {
      return make_const(loop->loop_var.dtype(), 1);
    }
    return loop->step.value();
  }

  bool HasAtMostOneIteration(const ForNode *loop) const {
    return analyzer_ && analyzer_->CanProve(loop->extent <= 1);
  }

  bool CanCoverLoop(const ForNode *loop) const {
    PrimExpr step_expr = LoopStep(loop);
    const auto *step = step_expr.as<IntImmNode>();
    bool supported_kind = loop->kind == ForKind::kSerial ||
                          loop->kind == ForKind::kParallel ||
                          loop->kind == ForKind::kVectorized;
    return supported_kind && !loop->thread_binding.defined() && step &&
           step->value > 0 && loop->annotations.empty() &&
           CanUseLoopDomainForRegionCover(loop->min) &&
           CanUseLoopDomainForRegionCover(loop->extent);
  }

  bool PairwiseDisjointAcrossIterations(const UnitAccess &access,
                                        const ForNode *loop) const {
    if (HasAtMostOneIteration(loop)) {
      return true;
    }
    PrimExpr step_expr = LoopStep(loop);
    const auto *step = step_expr.as<IntImmNode>();
    if (!step || step->value <= 0) {
      return false;
    }
    for (const Range &range : access.region) {
      Array<PrimExpr> linear =
          arith::DetectLinearEquation(range->min, {loop->loop_var});
      if (linear.size() != 2) {
        continue;
      }
      const auto *coefficient = linear[0].as<IntImmNode>();
      PrimExpr simplified_extent =
          analyzer_ ? analyzer_->Simplify(range->extent) : range->extent;
      const auto *extent = simplified_extent.as<IntImmNode>();
      if (!coefficient || !extent || extent->value <= 0) {
        continue;
      }
      __int128 distance = static_cast<__int128>(coefficient->value) *
                          static_cast<__int128>(step->value);
      if (distance < 0) {
        distance = -distance;
      }
      if (distance >= extent->value) {
        return true;
      }
    }
    return false;
  }

  bool CanAccumulateAcrossLoop(const UnitAccess &pending,
                               const std::vector<UnitAccess> &body_accesses,
                               const ForNode *loop) const {
    // The ordinary loop path only accumulates disjoint tile-memory accesses.
    // DMA, TC and link operations need a verified prologue and backedge plan.
    if (pending.whole_storage || pending.units != kTileMemoryUnits ||
        pending.producer_kind == AccessProducerKind::kAsync) {
      return false;
    }
    if (!CanCoverLoop(loop)) {
      return false;
    }
    if (!PairwiseDisjointAcrossIterations(pending, loop)) {
      return false;
    }
    for (const UnitAccess &current : body_accesses) {
      if (!AccessesShareStorage(pending, current) ||
          !NeedsUnitSync(pending, current)) {
        continue;
      }
      bool same_buffer = pending.buffer.same_as(current.buffer) ||
                         (pending.buffer->data.same_as(current.buffer->data) &&
                          StructuralEqual()(pending.buffer, current.buffer));
      if (current.whole_storage || !same_buffer ||
          !StructuralEqual()(pending.region, current.region)) {
        return false;
      }
    }
    return true;
  }

  UnitAccess CoverAccessOverLoop(const UnitAccess &access,
                                 const ForNode *loop) const {
    UnitAccess covered = access;
    covered.region = CoverRegionWithLoopDomain(
        access.region, loop->loop_var,
        Range::FromMinExtent(loop->min, loop->extent));
    return covered;
  }

  std::vector<UnitAccess>
  CoverStateOverLoop(const std::vector<UnitAccess> &state,
                     const ForNode *loop) const {
    std::vector<UnitAccess> covered;
    covered.reserve(state.size());
    for (const UnitAccess &access : state) {
      AppendUniqueAccess(&covered, CoverAccessOverLoop(access, loop));
    }
    return covered;
  }

  static Stmt MakeSync(SunmmioSyncUnits units, bool close_mcast = false) {
    ICHECK_NE(units, kSunmmioSyncNone);
    Call call(DataType::Handle(), sunmmio_sync(),
              {IntImm(DataType::Int(32), units)});
    if (close_mcast) {
      call.CopyOnWrite()->annotations.Set(kSunmmioCloseMcast, Integer(1));
    }
    return Evaluate(call);
  }

  static Stmt PrependSync(Stmt stmt, SunmmioSyncUnits units) {
    if (units == kSunmmioSyncNone) {
      return stmt;
    }
    return SeqStmt::Flatten(Array<Stmt>{MakeSync(units), std::move(stmt)});
  }

  static Stmt AppendSync(Stmt stmt, SunmmioSyncUnits units) {
    if (units == kSunmmioSyncNone) {
      return stmt;
    }
    return SeqStmt::Flatten(Array<Stmt>{std::move(stmt), MakeSync(units)});
  }

  static UnitAccess
  MakeRegionAccess(const BufferRegion &region, bool write,
                   AccessProducerKind kind, SunmmioSyncUnits units,
                   PrimExpr extra_byte_offset = PrimExpr(),
                   SunmmioSyncUnits resource_units = kSunmmioSyncNone,
                   const CallNode *shift_identity = nullptr) {
    return {region->buffer,
            region->region,
            write,
            kind,
            units,
            resource_units == kSunmmioSyncNone ? units : resource_units,
            std::move(extra_byte_offset),
            shift_identity};
  }

  static SunmmioSyncUnits OdmaUnits(const CallNode *call) {
    std::optional<SunmmioOdmaUnit> unit = GetSunmmioOdmaUnit(call);
    if (!unit) {
      // ResolveSunmmioUnit runs before this pass in the production pipeline.
      // Standalone pass use remains conservative when the marker is absent.
      return kOdmaUnits;
    }
    return *unit == SunmmioOdmaUnit::kOdma0 ? kSunmmioSyncOdma0
                                            : kSunmmioSyncOdma1;
  }

  static bool GetAsyncAccesses(const CallNode *call,
                               std::vector<UnitAccess> *accesses,
                               std::vector<UnitAccess> *argument_loads,
                               bool *completed_inline) {
    *completed_inline = false;
    if (call->op.same_as(dma_copy()) ||
        call->op.same_as(sunmmio_layout_transform()) ||
        call->op.same_as(sunmmio_transpose())) {
      ICHECK_GE(call->args.size(), 2U);
      CollectRegionArgumentLoads(call, {0, 1}, argument_loads);
      SunmmioSyncUnits units = OdmaUnits(call);
      PrimExpr source_offset;
      if (call->op.same_as(dma_copy())) {
        ICHECK_GE(call->args.size(), 3U);
        source_offset = call->args[2];
      }
      accesses->push_back(MakeRegionAccess(
          NormalizeToBufferRegion(call->args[0]), false,
          AccessProducerKind::kAsync, units, source_offset, kSunmmioSyncNone,
          SunmmioLoweredShiftIdentity(call, source_offset)));
      accesses->push_back(
          MakeRegionAccess(NormalizeToBufferRegion(call->args[1]), true,
                           AccessProducerKind::kAsync, units));
      return true;
    }
    if (call->op.same_as(device_lib())) {
      bool topk = call->args[0].as<StringImmNode>()->value == "topk";
      for (size_t i = 1; i < (topk ? 4U : 3U); ++i) {
        CollectRegionArgumentLoads(call, {i}, argument_loads);
        auto region = NormalizeToBufferRegion(call->args[i]);
        if (i == 1)
          accesses->push_back(MakeRegionAccess(
              region, false, AccessProducerKind::kAsync, kTileMemoryUnits));
        if (i > 1 || topk)
          accesses->push_back(MakeRegionAccess(
              region, true, AccessProducerKind::kAsync, kTileMemoryUnits));
      }
      return true;
    }
    if (call->op.same_as(mma_sunmmio())) {
      bool has_final_out = MmaSunmmioHasFinalOut(call);
      if (has_final_out) {
        CollectRegionArgumentLoads(call, {0, 1, 2, kMmaSunmmioArgFinalOut},
                                   argument_loads);
      } else {
        CollectRegionArgumentLoads(call, {0, 1, 2}, argument_loads);
      }
      const PrimExpr &acc_offset = call->args[6];
      for (int index : {0, 1, 2}) {
        accesses->push_back(
            MakeRegionAccess(NormalizeToBufferRegion(call->args[index]), false,
                             AccessProducerKind::kAsync, kSunmmioSyncTc,
                             index == 2 ? acc_offset : PrimExpr()));
      }
      if (!has_final_out || !is_one(call->args[kMmaSunmmioArgWriteFinalOut])) {
        accesses->push_back(MakeRegionAccess(
            NormalizeToBufferRegion(call->args[2]), true,
            AccessProducerKind::kAsync, kSunmmioSyncTc, acc_offset));
      }
      if (has_final_out && !is_zero(call->args[kMmaSunmmioArgWriteFinalOut])) {
        accesses->push_back(MakeRegionAccess(
            NormalizeToBufferRegion(call->args[kMmaSunmmioArgFinalOut]), true,
            AccessProducerKind::kAsync, kSunmmioSyncTc,
            call->args[kMmaSunmmioArgFinalOutOffset]));
      }
      return true;
    }
    if (call->op.same_as(broadcast_())) {
      ICHECK_GE(call->args.size(), static_cast<size_t>(kBroadcastArgCount));
      CollectRegionArgumentLoads(call,
                                 {static_cast<size_t>(kBroadcastArgSrc),
                                  static_cast<size_t>(kBroadcastArgDst)},
                                 argument_loads);
      for (size_t i = kBroadcastArgDirection; i < call->args.size(); ++i) {
        CollectTileLoads(call->args[i], argument_loads);
      }
      if (auto mask = call->annotations.Get(kCommBarrierMaskAttr)) {
        CollectTileLoads(Downcast<PrimExpr>(*mask), argument_loads);
      }
      const auto *direction =
          call->args[kBroadcastArgDirection].as<IntImmNode>();
      ICHECK(direction && (direction->value == 0 || direction->value == 1))
          << "tl.broadcast_ requires a constant row/column direction";
      SunmmioSyncUnits units =
          direction->value == 0 ? kSunmmioSyncHlink : kSunmmioSyncVlink;
      SunmmioSyncUnits sending_odma = OdmaUnits(call);
      accesses->push_back(MakeRegionAccess(
          NormalizeToBufferRegion(call->args[kBroadcastArgSrc]), false,
          AccessProducerKind::kAsync, units,
          call->args[kBroadcastArgSrcOffsetByte], sending_odma,
          SunmmioLoweredShiftIdentity(call,
                                      call->args[kBroadcastArgSrcOffsetByte])));
      accesses->push_back(MakeRegionAccess(
          NormalizeToBufferRegion(call->args[kBroadcastArgDst]), true,
          AccessProducerKind::kAsync, units, PrimExpr(), sending_odma));
      *completed_inline = call->annotations.count(kCommPutBroadcastAttr) != 0;
      return true;
    }
    return false;
  }

  static bool GetTileCompoundAccesses(const CallNode *call,
                                      std::vector<UnitAccess> *accesses,
                                      std::vector<UnitAccess> *argument_loads) {
    if (call->op.same_as(sunmmio_cumsum())) {
      ICHECK_EQ(call->args.size(), 2U);
      CollectRegionArgumentLoads(call, {0, 1}, argument_loads);
      for (size_t i = 0; i < 2; ++i) {
        BufferRegion region = NormalizeToBufferRegion(call->args[i]);
        // SUVM cannot prove disjointness of dynamic slots such as i % 2 and
        // (i + 1) % 2. Track their common allocation for completion waits.
        if (region->region.size() == 2 && !as_const_int(region->region[0]->min))
          region = BufferRegion::FullRegion(region->buffer);
        bool write = i == 1;
        accesses->push_back(
            MakeRegionAccess(region, write,
                             write ? AccessProducerKind::kTileStore
                                   : AccessProducerKind::kTileLoad,
                             kTileMemoryUnits));
      }
      return true;
    }
    if (call->op.same_as(sunmmio_slide_window())) {
      ICHECK_EQ((call->args.size() - 1) % 4, 0U);
      for (size_t i = 0; i < call->args.size(); i = i == 0 ? 1 : i + 4) {
        CollectRegionArgumentLoads(call, {i}, argument_loads);
        accesses->push_back(
            MakeRegionAccess(NormalizeToBufferRegion(call->args[i]), i == 0,
                             i == 0 ? AccessProducerKind::kTileStore
                                    : AccessProducerKind::kTileLoad,
                             kTileMemoryUnits));
      }
      return true;
    }
    if (call->op.same_as(sunmmio_slide_region()) ||
        call->op.same_as(sunmmio_pack_even()) ||
        call->op.same_as(sunmmio_pack_odd())) {
      if (call->args.size() == 3)
        CollectRegionArgumentLoads(call, {0, 1, 2}, argument_loads);
      else
        CollectRegionArgumentLoads(call, {0, 1}, argument_loads);
      for (size_t i = 0; i < call->args.size(); ++i)
        accesses->push_back(
            MakeRegionAccess(NormalizeToBufferRegion(call->args[i]), i == 0,
                             i == 0 ? AccessProducerKind::kTileStore
                                    : AccessProducerKind::kTileLoad,
                             kTileMemoryUnits));
      return true;
    }
    bool is_pack = call->op.same_as(mx_pack());
    bool is_unpack = call->op.same_as(mx_unpack());
    if (!is_pack && !is_unpack) {
      return false;
    }

    ICHECK_EQ(call->args.size(), 3U);
    CollectRegionArgumentLoads(call, {0, 1, 2}, argument_loads);
    // MX lowering expands to tile loads followed by tile stores. Preserve those
    // access kinds so a later tokenless async operation drains vector/RSRAM.
    for (size_t i = 0; i < call->args.size(); ++i) {
      bool write = is_pack ? i == 2 : i != 0;
      accesses->push_back(
          MakeRegionAccess(NormalizeToBufferRegion(call->args[i]), write,
                           write ? AccessProducerKind::kTileStore
                                 : AccessProducerKind::kTileLoad,
                           kTileMemoryUnits));
    }
    return true;
  }

  static void CollectTileLoads(const PrimExpr &expr,
                               std::vector<UnitAccess> *accesses) {
    BufferLoadCollector collector;
    collector(expr);
    for (const auto &[buffer, region] : collector.loads) {
      accesses->push_back({buffer, region, false, AccessProducerKind::kTileLoad,
                           kTileMemoryUnits});
    }
  }

  static void
  CollectRegionArgumentLoads(const CallNode *call,
                             std::initializer_list<size_t> region_args,
                             std::vector<UnitAccess> *accesses) {
    for (size_t i = 0; i < call->args.size(); ++i) {
      if (std::find(region_args.begin(), region_args.end(), i) ==
          region_args.end()) {
        CollectTileLoads(call->args[i], accesses);
        continue;
      }
      BufferRegion region = NormalizeToBufferRegion(call->args[i]);
      for (const Range &range : region->region) {
        CollectTileLoads(range->min, accesses);
        CollectTileLoads(range->extent, accesses);
      }
    }
  }

  static void CollectRangeLoads(const Region &region,
                                std::vector<UnitAccess> *accesses) {
    for (const Range &range : region) {
      CollectTileLoads(range->min, accesses);
      CollectTileLoads(range->extent, accesses);
    }
  }

  void CompleteUnits(SunmmioSyncUnits completed) {
    pending_.erase(std::remove_if(pending_.begin(), pending_.end(),
                                  [&](const UnitAccess &access) {
                                    return (completed & access.units) ==
                                           access.units;
                                  }),
                   pending_.end());
  }

  void RecordAccesses(const std::vector<UnitAccess> &accesses) {
    pending_.insert(pending_.end(), accesses.begin(), accesses.end());
  }

  bool SameStorageOrMayAlias(const UnitAccess &lhs,
                             const UnitAccess &rhs) const {
    return MXStorageRoot(lhs.buffer, views_)
               .same_as(MXStorageRoot(rhs.buffer, views_)) ||
           (!IsSunmmioSramScope(lhs.buffer.scope()) &&
            !IsSunmmioSramScope(rhs.buffer.scope()));
  }

  SunmmioSyncUnits BroadcastWaits(const std::vector<UnitAccess> &state,
                                  const std::vector<UnitAccess> &accesses,
                                  SunmmioSyncUnits link,
                                  SunmmioSyncUnits sending_odma,
                                  bool can_defer_local) const {
    SunmmioSyncUnits waits = kSunmmioSyncNone;
    for (const UnitAccess &pending : state) {
      if ((pending.units & kLinkUnits) != 0) {
        waits |= pending.units & link;
        continue;
      }
      if (!can_defer_local ||
          (pending.units & ~kLocalTransferAndComputeUnits) != 0 ||
          (pending.resource_units & sending_odma) != 0) {
        waits |= pending.units;
        continue;
      }
      for (const UnitAccess &access : accesses) {
        // Different ranks may see different slices of a shared buffer. Use
        // storage roots for multicast hazards. External buffers can alias.
        if ((pending.write || access.write) &&
            SameStorageOrMayAlias(pending, access)) {
          waits |= pending.units;
          break;
        }
      }
    }
    return waits;
  }

  static Stmt WithMcastDeferredSync(const Stmt &stmt, SunmmioSyncUnits units) {
    const auto *evaluate = stmt.as<EvaluateNode>();
    Call marked = Downcast<Call>(evaluate->value);
    if (units == kSunmmioSyncNone &&
        !marked->annotations.count(kCommMcastDeferredSyncAttr)) {
      return stmt;
    }
    auto *node = marked.CopyOnWrite();
    if (units != kSunmmioSyncNone) {
      node->annotations.Set(kCommMcastDeferredSyncAttr, Integer(units));
    } else {
      node->annotations.erase(kCommMcastDeferredSyncAttr);
    }
    return Evaluate(std::move(marked), evaluate->span);
  }

  SunmmioSyncUnits ProcessAccesses(const std::vector<UnitAccess> &accesses,
                                   bool completed_inline = false) {
    ObserveAccesses(accesses);
    SunmmioSyncUnits required = RequiredSyncAgainst(pending_, accesses);
    CompleteUnits(required);
    if (!completed_inline) {
      RecordAccesses(accesses);
    }
    return required;
  }

  SunmmioSyncUnits
  SynchronizeBeforeLoads(const std::vector<UnitAccess> &accesses) {
    ObserveAccesses(accesses);
    SunmmioSyncUnits required = RequiredSyncAgainst(pending_, accesses);
    CompleteUnits(required);
    return required;
  }

  SunmmioSyncUnits DrainPending() {
    SunmmioSyncUnits units = PendingUnits();
    CompleteUnits(units);
    return units;
  }

  SunmmioSyncUnits PendingUnits() const {
    SunmmioSyncUnits units = kSunmmioSyncNone;
    for (const UnitAccess &access : pending_) {
      units |= access.units;
    }
    return units;
  }

  SunmmioSyncUnits PendingUnitsForAllocation(const Var &buffer_var) const {
    SunmmioSyncUnits units = kSunmmioSyncNone;
    for (const UnitAccess &access : pending_) {
      if (access.producer_kind == AccessProducerKind::kAsync &&
          MXStorageRoot(access.buffer, views_).same_as(buffer_var)) {
        units |= access.units;
      }
    }
    return units;
  }

  void ForgetAllocation(const Var &buffer_var) {
    pending_.erase(
        std::remove_if(
            pending_.begin(), pending_.end(),
            [&](const UnitAccess &access) {
              return MXStorageRoot(access.buffer, views_).same_as(buffer_var);
            }),
        pending_.end());
  }

  Stmt VisitStmt(const Stmt &stmt) final {
    bool uniform = IsUniformScope(stmt);
    bool saved =
        std::exchange(uniform_loop_scope_, uniform_loop_scope_ && uniform);
    const auto *loop = stmt.as<ForNode>();
    bool saved_straight_line =
        std::exchange(straight_line_scope_,
                      straight_line_scope_ && uniform &&
                          (!loop || loop->extent.as<IntImmNode>()->value > 0));
    Stmt result = StmtMutator::VisitStmt(stmt);
    straight_line_scope_ = saved_straight_line;
    uniform_loop_scope_ = saved;
    return result;
  }

  static std::optional<LoopOperation> GetLoopOperation(const Stmt &stmt) {
    const auto *call = GetEvaluateCall(stmt);
    if (!call) {
      return std::nullopt;
    }
    if (call->op.same_as(sunmmio_sync())) {
      const auto *units =
          call->args.size() == 1 ? call->args[0].as<IntImmNode>() : nullptr;
      if (units && units->value > 0 &&
          (static_cast<SunmmioSyncUnits>(units->value) & ~kAllUnits) == 0) {
        return LoopOperation{stmt,
                             {},
                             static_cast<SunmmioSyncUnits>(units->value),
                             kSunmmioSyncNone,
                             PrimExpr(),
                             {}};
      }
      return std::nullopt;
    }
    bool broadcast = call->op.same_as(broadcast_());
    if (!broadcast && !call->op.same_as(dma_copy()) &&
        !call->op.same_as(mma_sunmmio()) &&
        !call->op.same_as(sunmmio_transpose()) &&
        !call->op.same_as(sunmmio_layout_transform())) {
      return std::nullopt;
    }
    if (!call->op.same_as(mma_sunmmio()) && !GetSunmmioOdmaUnit(call)) {
      return std::nullopt;
    }
    PrimExpr participants;
    Array<Integer> candidate_masks;
    if (broadcast) {
      auto mask = call->annotations.Get(kCommBarrierMaskAttr);
      if (!mask) {
        return std::nullopt;
      }
      participants = Downcast<PrimExpr>(*mask);
      if (auto candidates =
              call->annotations.Get(kCommBarrierCandidateMasksAttr)) {
        candidate_masks = Downcast<Array<Integer>>(*candidates);
      }
    }
    std::vector<UnitAccess> accesses, argument_loads;
    bool completed_inline = false;
    if (!GetAsyncAccesses(call, &accesses, &argument_loads,
                          &completed_inline) ||
        !argument_loads.empty() || completed_inline) {
      return std::nullopt;
    }
    SunmmioSyncUnits units = accesses.front().units;
    SunmmioSyncUnits resources = accesses.front().resource_units;
    return LoopOperation{stmt,      std::move(accesses), units,
                         resources, participants,        candidate_masks};
  }

  static SunmmioSyncUnits LoopUnits(const std::vector<LoopOperation> &pending) {
    SunmmioSyncUnits units = kSunmmioSyncNone;
    for (const LoopOperation &operation : pending) {
      units |= operation.units;
    }
    return units;
  }

  // Find concrete local operations since the last possible implicit drain.
  // A plain unit sync only completes the units named in its mask.
  static SunmmioSyncUnits LocalLaunchesAtEnd(const Array<Stmt> &sequence) {
    SunmmioSyncUnits live = kSunmmioSyncNone;
    SunmmioSyncUnits completed = kSunmmioSyncNone;
    for (size_t i = sequence.size(); i > 0; --i) {
      const Stmt &stmt = sequence[i - 1];
      const auto *call = GetEvaluateCall(stmt);
      if (!call || call->annotations.count(kSunmmioCloseMcast)) {
        break;
      }
      auto operation = GetLoopOperation(stmt);
      if (!operation || operation->participants.defined()) {
        break;
      }
      if (operation->accesses.empty()) {
        completed |= operation->units;
      } else {
        live |= operation->units & ~completed;
      }
    }
    return live & kLocalTransferAndComputeUnits;
  }

  // Require a straight-line prologue that actually issued each pending
  // operation. A may-pending access from a branch is not a launch witness.
  std::vector<LoopOperation> GetLoopEntry(const Array<Stmt> &prefix) const {
    std::vector<LoopOperation> entry;
    size_t matched = 0;
    SunmmioSyncUnits units = kSunmmioSyncNone;
    SunmmioSyncUnits resources = kSunmmioSyncNone;
    for (size_t i = prefix.size(); i > 0 && matched < pending_.size(); --i) {
      auto operation = GetLoopOperation(prefix[i - 1]);
      if (!operation || operation->accesses.empty() ||
          (units & operation->units) != 0 ||
          (resources & operation->resources) != 0) {
        return {};
      }
      for (const UnitAccess &access : operation->accesses) {
        if (std::none_of(pending_.begin(), pending_.end(),
                         [&](const UnitAccess &other) {
                           return SameUnitAccess(access, other);
                         })) {
          return {};
        }
      }
      matched += operation->accesses.size();
      units |= operation->units;
      resources |= operation->resources;
      entry.push_back(std::move(*operation));
    }
    if (matched != pending_.size()) {
      return {};
    }
    std::reverse(entry.begin(), entry.end());
    // Codegen can submit two links together only from adjacent configs.
    if ((units & kLinkUnits) == kLinkUnits &&
        std::adjacent_find(entry.begin(), entry.end(),
                           [](const LoopOperation &a, const LoopOperation &b) {
                             return a.participants.defined() &&
                                    b.participants.defined();
                           }) == entry.end()) {
      return {};
    }
    return entry;
  }

  struct LoopBodyPlan {
    Array<Stmt> body;
    std::vector<LoopOperation> pending;
  };

  std::optional<LoopBodyPlan>
  PlanLoopBody(const std::vector<LoopOperation> &operations,
               std::vector<LoopOperation> pending,
               SunmmioSyncUnits carry) const {
    Array<Stmt> body;
    auto wait = [&](SunmmioSyncUnits units) {
      bool close_mcast = (units & kLinkUnits) != 0;
      if (close_mcast) {
        // The associated post-barrier has the existing all-pending drain.
        units |= LoopUnits(pending);
      }
      if (units != kSunmmioSyncNone) {
        body.push_back(MakeSync(units, close_mcast));
        pending.erase(std::remove_if(pending.begin(), pending.end(),
                                     [&](const LoopOperation &operation) {
                                       return (units & operation.units) ==
                                              operation.units;
                                     }),
                      pending.end());
      }
    };
    const LoopOperation *previous = nullptr;
    for (size_t i = 0; i < operations.size(); ++i) {
      const LoopOperation &operation = operations[i];
      if (operation.accesses.empty()) {
        if ((operation.units & kLinkUnits) != 0 &&
            (operation.units & ~LoopUnits(pending)) != 0) {
          return std::nullopt;
        }
        wait(operation.units);
        previous = nullptr;
        continue;
      }
      bool broadcast = operation.participants.defined();
      // The first configuration of an existing batch still drains local work.
      bool defer_local = broadcast &&
                         (carry & kLocalTransferAndComputeUnits) != 0 &&
                         (i + 1 == operations.size() ||
                          !operations[i + 1].participants.defined());
      SunmmioSyncUnits required = kSunmmioSyncNone;
      for (const LoopOperation &older : pending) {
        required |= RequiredSyncAgainst(older.accesses, operation.accesses);
        if ((older.units & operation.units & carry) != 0) {
          required |= older.units;
        }
        // Adjacent, independent HLink/VLink configs are prepared before either
        // launch. Other multicast pre-barriers complete link work first.
        bool adjacent_other_link = previous && older.participants.defined() &&
                                   older.stmt.same_as(previous->stmt) &&
                                   older.units != operation.units;
        if (broadcast && !adjacent_other_link) {
          if (defer_local && (older.units & kLocalTransferAndComputeUnits)) {
            required |=
                BroadcastWaits(older.accesses, operation.accesses,
                               operation.units, operation.resources, true);
          } else {
            required |= older.units;
          }
        }
      }
      wait(required);
      body.push_back(
          defer_local ? WithMcastDeferredSync(operation.stmt,
                                              LoopUnits(pending) &
                                                  kLocalTransferAndComputeUnits)
                      : operation.stmt);
      pending.push_back(operation);
      previous = &operation;
    }
    wait(LoopUnits(pending) & ~carry);
    return LoopBodyPlan{std::move(body), std::move(pending)};
  }

  static bool SameLoopProtocol(const std::vector<LoopOperation> &entry,
                               const std::vector<LoopOperation> &tail) {
    if (entry.size() != tail.size()) {
      return false;
    }
    return std::all_of(
        entry.begin(), entry.end(), [&](const LoopOperation &op) {
          return std::count_if(
                     tail.begin(), tail.end(), [&](const LoopOperation &other) {
                       return op.units == other.units &&
                              op.resources == other.resources &&
                              SamePrimExpr(op.participants,
                                           other.participants) &&
                              StructuralEqual()(op.candidate_masks,
                                                other.candidate_masks);
                     }) == 1;
        });
  }

  Stmt TryPlanCarriedLoop(const ForNode *loop, Array<Stmt> &prefix) {
    if (!uniform_loop_scope_ || pending_.empty() || !IsStaticSerialLoop(loop) ||
        loop->extent.as<IntImmNode>()->value <=
            LoopStep(loop).as<IntImmNode>()->value) {
      return Stmt();
    }
    auto entry = GetLoopEntry(prefix);
    if (entry.empty()) {
      return Stmt();
    }
    const auto *seq = loop->body.as<SeqStmtNode>();
    Array<Stmt> statements = seq ? seq->seq : Array<Stmt>{loop->body};
    std::vector<LoopOperation> operations;
    for (const Stmt &stmt : statements) {
      auto operation = GetLoopOperation(stmt);
      if (!operation) {
        return Stmt();
      }
      operations.push_back(std::move(*operation));
    }
    SunmmioSyncUnits carry = LoopUnits(entry);
    size_t prologue_start = prefix.size() - entry.size();
    auto first = PlanLoopBody(operations, entry, carry);
    if (!first || !SameLoopProtocol(entry, first->pending)) {
      return Stmt();
    }

    // At each point the first and later iterations have the same live units.
    // Check both sets of addresses, shifting the backedge producer to i-step.
    Map<Var, PrimExpr> previous_iv{
        {loop->loop_var, loop->loop_var - LoopStep(loop)}};
    auto uses_iv = [&](const PrimExpr &expr) {
      return expr.defined() && UsesVar(expr, [&](const VarNode *var) {
               return var == loop->loop_var.get();
             });
    };
    for (LoopOperation operation : first->pending) {
      if (uses_iv(operation.participants)) {
        return Stmt();
      }
      for (UnitAccess &access : operation.accesses) {
        if (uses_iv(access.buffer->elem_offset) ||
            std::any_of(access.buffer->shape.begin(),
                        access.buffer->shape.end(), uses_iv) ||
            std::any_of(access.buffer->strides.begin(),
                        access.buffer->strides.end(), uses_iv)) {
          return Stmt();
        }
        Region shifted;
        for (const Range &range : access.region) {
          shifted.push_back(
              Range::FromMinExtent(Substitute(range->min, previous_iv),
                                   Substitute(range->extent, previous_iv)));
        }
        access.region = std::move(shifted);
        if (access.extra_byte_offset.defined()) {
          access.extra_byte_offset =
              Substitute(access.extra_byte_offset, previous_iv);
        }
      }
      entry.push_back(std::move(operation));
    }
    auto plan = PlanLoopBody(operations, std::move(entry), carry);
    if (!plan || plan->pending.size() != first->pending.size() ||
        !std::equal(plan->pending.begin(), plan->pending.end(),
                    first->pending.begin(),
                    [](const LoopOperation &a, const LoopOperation &b) {
                      return a.stmt.same_as(b.stmt);
                    })) {
      return Stmt();
    }
    for (const LoopOperation &operation : operations) {
      ObserveAccesses(operation.accesses);
    }
    if (active_summary_) {
      active_summary_->forced_units |= carry;
      if (std::any_of(operations.begin(), operations.end(),
                      [](const LoopOperation &op) {
                        return op.participants.defined();
                      })) {
        active_summary_->forced_units |= kAllUnits;
      }
    }
    if ((carry & kLinkUnits) == 0) {
      // A link sync earlier in the sequence may have completed the transfer
      // while leaving its post-barrier to codegen. Close it before issuing the
      // prologue so it cannot drain the new work at BeginFor.
      const auto *op = prefix[prologue_start].as<EvaluateNode>();
      Call launch = Downcast<Call>(op->value);
      launch.CopyOnWrite()->annotations.Set(kSunmmioCloseMcast, Integer(1));
      prefix.Set(prologue_start, Evaluate(launch, op->span));
    }
    pending_.clear();
    auto annotations = loop->annotations;
    annotations.Set(kSunmmioLoopCarriedSync, IntImm(DataType::Int(32), carry));
    Stmt steady = For(loop->loop_var, loop->min, loop->extent, loop->kind,
                      SeqStmt::Flatten(plan->body), loop->thread_binding,
                      annotations, loop->step, loop->span);
    return SeqStmt::Flatten(
        Array<Stmt>{steady, MakeSync(carry, (carry & kLinkUnits) != 0)});
  }

  Stmt VisitStmt_(const SeqStmtNode *op) final {
    Stmt flat = SeqStmt::Flatten(ffi::GetRef<Stmt>(op));
    const auto *seq = flat.as<SeqStmtNode>();
    if (!seq) {
      return VisitStmt(flat);
    }
    Array<Stmt> sequence;
    for (size_t i = 0; i < seq->size(); ++i) {
      Stmt stmt = (*seq)[i];
      Stmt rewritten;
      const auto *loop = stmt.as<ForNode>();
      if (loop) {
        rewritten = TryPlanCarriedLoop(loop, sequence);
      }
      if (!rewritten.defined()) {
        // Keep existing launch batches and loop prologues intact. A wait for
        // a later sender must not split a batch between its configurations.
        bool before_batch_or_loop =
            GetBroadcast(stmt) && i + 1 < seq->size() &&
            (GetBroadcast((*seq)[i + 1]) || (*seq)[i + 1].as<ForNode>());
        bool saved =
            std::exchange(straight_line_scope_,
                          straight_line_scope_ && !before_batch_or_loop);
        auto saved_launches = std::exchange(loop_entry_launches_,
                                            loop && uniform_loop_scope_ &&
                                                    IsStaticSerialLoop(loop)
                                                ? LocalLaunchesAtEnd(sequence)
                                                : kSunmmioSyncNone);
        rewritten = VisitStmt(stmt);
        loop_entry_launches_ = saved_launches;
        straight_line_scope_ = saved;
      }
      if (const auto *nested = rewritten.as<SeqStmtNode>()) {
        for (const Stmt &child : nested->seq) {
          sequence.push_back(child);
        }
      } else {
        sequence.push_back(rewritten);
      }
    }
    return SeqStmt::Flatten(sequence);
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (call && call->op.same_as(sunmmio_sync())) {
      ICHECK_EQ(call->args.size(), 1U);
      const auto *units = call->args[0].as<IntImmNode>();
      ICHECK(units) << "tl.sunmmio_sync expects a constant unit mask";
      if (active_summary_) {
        active_summary_->forced_units |=
            static_cast<SunmmioSyncUnits>(units->value);
      }
      CompleteUnits(static_cast<SunmmioSyncUnits>(units->value));
      return StmtMutator::VisitStmt_(op);
    }

    if (call && call->op.same_as(barrier_arrive_and_wait())) {
      if (active_summary_) {
        active_summary_->forced_units |= kAllUnits;
      }
      SunmmioSyncUnits completed = DrainPending();
      return PrependSync(StmtMutator::VisitStmt_(op), completed);
    }

    std::vector<UnitAccess> accesses;
    std::vector<UnitAccess> argument_loads;
    bool completed_inline = false;
    if (call &&
        GetAsyncAccesses(call, &accesses, &argument_loads, &completed_inline)) {
      SunmmioSyncUnits required = SynchronizeBeforeLoads(argument_loads);
      bool broadcast = call->op.same_as(broadcast_());
      SunmmioSyncUnits deferred_units = kSunmmioSyncNone;
      if (broadcast && active_summary_) {
        active_summary_->forced_units |= kAllUnits;
      }
      if (broadcast && completed_inline) {
        required |= DrainPending();
      } else if (broadcast) {
        const auto *direction =
            call->args[kBroadcastArgDirection].as<IntImmNode>();
        ICHECK(direction);
        SunmmioSyncUnits link =
            direction->value == 0 ? kSunmmioSyncHlink : kSunmmioSyncVlink;
        bool can_defer_local = straight_line_scope_ && GetSunmmioOdmaUnit(call);
        required |= BroadcastWaits(pending_, accesses, link, OdmaUnits(call),
                                   can_defer_local);
        if (can_defer_local) {
          deferred_units = PendingUnits() & kLocalTransferAndComputeUnits;
        }
        CompleteUnits(required);
      }
      if (call->op.same_as(device_lib())) {
        if (active_summary_) {
          active_summary_->forced_units |= kTileMemoryUnits;
        }
        // The library owns the vector unit for this call, including accesses
        // to caller buffers that do not overlap its operands.
        SunmmioSyncUnits units = PendingUnits() & kTileMemoryUnits;
        required |= units;
        CompleteUnits(units);
      }
      required |= ProcessAccesses(accesses, completed_inline);
      // Argument expressions are evaluated before the async submission. Keep
      // their memory accesses pending for later statements without introducing
      // a same-statement dependency that could only be synchronized too early.
      RecordAccesses(argument_loads);
      Stmt rewritten = StmtMutator::VisitStmt_(op);
      deferred_units &= ~required;
      if (broadcast) {
        rewritten = WithMcastDeferredSync(rewritten, deferred_units);
      }
      return PrependSync(std::move(rewritten), required);
    }

    if (call && GetTileCompoundAccesses(call, &accesses, &argument_loads)) {
      SunmmioSyncUnits required = SynchronizeBeforeLoads(argument_loads);
      required |= ProcessAccesses(accesses);
      RecordAccesses(argument_loads);
      return PrependSync(StmtMutator::VisitStmt_(op), required);
    }

    CollectTileLoads(op->value, &accesses);
    SunmmioSyncUnits required = ProcessAccesses(accesses);
    return PrependSync(StmtMutator::VisitStmt_(op), required);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    std::vector<UnitAccess> accesses;
    for (const PrimExpr &index : op->indices) {
      CollectTileLoads(index, &accesses);
    }
    CollectTileLoads(op->value, &accesses);
    if (op->predicate.defined()) {
      CollectTileLoads(op->predicate.value(), &accesses);
    }
    bool scalar_rsram = !in_tiles_ &&
                        op->buffer.scope() == kSunmmioScopeRSRAM &&
                        op->buffer->dtype.is_scalar();
    if (scalar_rsram) {
      for (UnitAccess &access : accesses) {
        access.whole_storage = true;
      }
      // Replacing one lane requires loading the old destination tile first.
      accesses.push_back({op->buffer,
                          {},
                          false,
                          AccessProducerKind::kTileLoad,
                          kTileMemoryUnits,
                          kSunmmioSyncNone,
                          {},
                          nullptr,
                          true});
    }
    if (IsRsramBuffer(op->buffer)) {
      Region region;
      if (!scalar_rsram) {
        for (const PrimExpr &index : op->indices) {
          region.push_back(Range::FromMinExtent(index, 1));
        }
      }
      accesses.push_back({op->buffer,
                          std::move(region),
                          true,
                          AccessProducerKind::kTileStore,
                          kTileMemoryUnits,
                          kSunmmioSyncNone,
                          {},
                          nullptr,
                          scalar_rsram});
    }
    SunmmioSyncUnits required = ProcessAccesses(accesses);
    return PrependSync(StmtMutator::VisitStmt_(op), required);
  }

  Stmt VisitStmt_(const LetStmtNode *op) final {
    std::vector<UnitAccess> accesses;
    CollectTileLoads(op->value, &accesses);
    SunmmioSyncUnits required = ProcessAccesses(accesses);
    return PrependSync(StmtMutator::VisitStmt_(op), required);
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == attr::kSunmmioCarrierAccess) {
      auto entry = DrainPending();
      Stmt body = VisitStmt(op->body);
      return PrependSync(AppendSync(std::move(body), DrainPending()), entry);
    }
    std::vector<UnitAccess> accesses;
    CollectTileLoads(op->value, &accesses);
    SunmmioSyncUnits required = ProcessAccesses(accesses);
    return PrependSync(StmtMutator::VisitStmt_(op), required);
  }

  Stmt VisitStmt_(const AssertStmtNode *op) final {
    std::vector<UnitAccess> accesses;
    CollectTileLoads(op->condition, &accesses);
    SunmmioSyncUnits required = ProcessAccesses(accesses);
    return PrependSync(StmtMutator::VisitStmt_(op), required);
  }

  Stmt VisitStmt_(const AllocateNode *op) final {
    std::vector<UnitAccess> accesses;
    for (const PrimExpr &extent : op->extents) {
      CollectTileLoads(extent, &accesses);
    }
    CollectTileLoads(op->condition, &accesses);
    SunmmioSyncUnits required = ProcessAccesses(accesses);
    Stmt body = VisitStmt(op->body);
    SunmmioSyncUnits lifetime_units = PendingUnitsForAllocation(op->buffer_var);
    CompleteUnits(lifetime_units);
    ForgetAllocation(op->buffer_var);
    body = AppendSync(std::move(body), lifetime_units);
    Stmt rewritten = Allocate(op->buffer_var, op->dtype, op->extents,
                              op->condition, body, op->annotations, op->span);
    return PrependSync(std::move(rewritten), required);
  }

  Stmt VisitStmt_(const BufferRealizeNode *op) final {
    std::vector<UnitAccess> accesses;
    CollectRangeLoads(op->bounds, &accesses);
    CollectTileLoads(op->condition, &accesses);
    SunmmioSyncUnits required = ProcessAccesses(accesses);
    return PrependSync(StmtMutator::VisitStmt_(op), required);
  }

  Stmt VisitStmt_(const BlockRealizeNode *op) final {
    std::vector<UnitAccess> accesses;
    for (const PrimExpr &value : op->iter_values) {
      CollectTileLoads(value, &accesses);
    }
    CollectTileLoads(op->predicate, &accesses);
    SunmmioSyncUnits required = ProcessAccesses(accesses);
    return PrependSync(StmtMutator::VisitStmt_(op), required);
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    ControlFlowSummary then_summary = AnalyzeControlFlowBody(op->then_case);
    ControlFlowSummary else_summary;
    if (op->else_case.defined()) {
      else_summary = AnalyzeControlFlowBody(op->else_case.value());
    }
    std::vector<UnitAccess> branch_accesses =
        MergeStates(then_summary.accesses, else_summary.accesses);
    SunmmioSyncUnits branch_forced =
        then_summary.forced_units | else_summary.forced_units;

    std::vector<UnitAccess> condition_loads;
    CollectTileLoads(op->condition, &condition_loads);
    SunmmioSyncUnits prefix = ProcessAccesses(condition_loads);
    prefix |= RequiredSyncAgainst(pending_, branch_accesses) & kLinkUnits;
    SunmmioSyncUnits branch_link_units =
        UnitsInState(branch_accesses) & kLinkUnits;
    prefix |=
        (PendingUnits() & kLinkUnits) & (branch_forced | branch_link_units);
    CompleteUnits(prefix);

    std::vector<UnitAccess> branch_entry = pending_;
    SunmmioSyncUnits entry_links = UnitsInState(branch_entry) & kLinkUnits;

    pending_ = branch_entry;
    Stmt then_case = VisitStmt(op->then_case);
    SunmmioSyncUnits then_links = (PendingUnits() & kLinkUnits) & ~entry_links;
    CompleteUnits(then_links);
    then_case = AppendSync(std::move(then_case), then_links);
    ICHECK_EQ(PendingUnits() & entry_links, entry_links)
        << "if-then path changed an incoming multicast epoch";
    std::vector<UnitAccess> then_exit = pending_;

    Stmt else_case;
    std::vector<UnitAccess> else_exit = branch_entry;
    if (op->else_case.defined()) {
      pending_ = branch_entry;
      else_case = VisitStmt(op->else_case.value());
      SunmmioSyncUnits else_links =
          (PendingUnits() & kLinkUnits) & ~entry_links;
      CompleteUnits(else_links);
      else_case = AppendSync(std::move(else_case), else_links);
      ICHECK_EQ(PendingUnits() & entry_links, entry_links)
          << "if-else path changed an incoming multicast epoch";
      else_exit = pending_;
    }
    pending_ = MergeStates(then_exit, else_exit);
    Stmt rewritten = IfThenElse(op->condition, then_case, else_case, op->span);
    return PrependSync(std::move(rewritten), prefix);
  }

  SunmmioSyncUnits
  WaitsBeforeLoopTransfer(const LoopOperation &operation,
                          const std::vector<UnitAccess> &state) const {
    if (operation.participants.defined()) {
      return BroadcastWaits(state, operation.accesses, operation.units,
                            operation.resources, true) |
             RequiredSyncAgainst(state, operation.accesses);
    }
    SunmmioSyncUnits required = kSunmmioSyncNone;
    for (const UnitAccess &pending : state) {
      if (pending.resource_units & operation.resources) {
        required |= pending.units;
        continue;
      }
      for (const UnitAccess &access : operation.accesses) {
        // Backedge addresses belong to a different iteration. A comparison
        // with the same induction variable can miss an overlap.
        if (NeedsUnitSync(pending, access) &&
            SameStorageOrMayAlias(pending, access)) {
          required |= pending.units;
          break;
        }
      }
    }
    return required;
  }

  SunmmioSyncUnits
  DelayLoopWaits(Stmt *body, SunmmioSyncUnits candidates,
                 const std::vector<UnitAccess> &incoming) const {
    const auto *seq = body->as<SeqStmtNode>();
    if (!seq || !candidates) {
      return kSunmmioSyncNone;
    }
    SunmmioSyncUnits remaining = candidates;
    SunmmioSyncUnits delayed = kSunmmioSyncNone;
    Array<Stmt> statements;
    for (size_t i = 0; i < seq->size(); ++i) {
      Stmt stmt = (*seq)[i];
      if (!remaining) {
        statements.push_back(stmt);
        continue;
      }
      const auto *call = GetEvaluateCall(stmt);
      auto operation = GetLoopOperation(stmt);
      bool can_step =
          operation && call && !call->annotations.count(kSunmmioCloseMcast);
      bool broadcast = can_step && operation->participants.defined();
      bool starts_batch =
          broadcast && i + 1 < seq->size() && GetBroadcast((*seq)[i + 1]);
      bool transfer = can_step && !starts_batch &&
                      (broadcast || call->op.same_as(dma_copy()));
      bool sync = can_step && operation->accesses.empty();
      SunmmioSyncUnits required = remaining;
      if (transfer) {
        required &= WaitsBeforeLoopTransfer(*operation, incoming) |
                    WaitsBeforeLoopTransfer(*operation, pending_);
      } else if (sync) {
        required &= operation->units;
      }
      remaining &= ~required;
      if (transfer) {
        delayed |= remaining;
        if (broadcast && remaining) {
          auto deferred = call->annotations.Get(kCommMcastDeferredSyncAttr);
          SunmmioSyncUnits local = deferred
                                       ? Downcast<Integer>(*deferred).IntValue()
                                       : kSunmmioSyncNone;
          stmt = WithMcastDeferredSync(stmt, local | remaining);
        }
      }
      statements.push_back(PrependSync(
          std::move(stmt), sync ? kSunmmioSyncNone : required & delayed));
    }
    if (delayed) {
      *body = AppendSync(SeqStmt::Flatten(statements), remaining & delayed);
    }
    return delayed;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    auto entry_launches = std::exchange(loop_entry_launches_, kSunmmioSyncNone);
    std::vector<UnitAccess> header_loads;
    CollectTileLoads(op->min, &header_loads);
    CollectTileLoads(op->extent, &header_loads);
    if (op->step.has_value()) {
      CollectTileLoads(op->step.value(), &header_loads);
    }
    if (!header_loads.empty() || !op->annotations.empty() ||
        op->thread_binding.defined()) {
      SunmmioSyncUnits prefix = DrainPending();
      pending_.clear();
      RecordAccesses(header_loads);
      SunmmioSyncUnits header_units = PendingUnits();
      bool parent_in_tiles = in_tiles_;
      in_tiles_ |= op->annotations.count(tl::attr::tile_scope_entry) != 0;
      Stmt body = VisitStmt(op->body);
      in_tiles_ = parent_in_tiles;
      body = AppendSync(std::move(body), DrainPending());
      pending_.clear();
      Stmt loop = For(op->loop_var, op->min, op->extent, op->kind, body,
                      op->thread_binding, op->annotations, op->step, op->span);
      loop = AppendSync(std::move(loop), header_units);
      return PrependSync(std::move(loop), prefix);
    }

    if (is_zero(op->extent)) {
      std::vector<UnitAccess> entry_state = pending_;
      pending_.clear();
      Stmt body = VisitStmt(op->body);
      pending_ = std::move(entry_state);
      return For(op->loop_var, op->min, op->extent, op->kind, body,
                 op->thread_binding, op->annotations, op->step, op->span);
    }

    std::vector<UnitAccess> incoming;
    if (entry_launches) {
      incoming = pending_;
    }
    ControlFlowSummary summary = AnalyzeControlFlowBody(op->body);
    SunmmioSyncUnits prefix = RequiredSyncAgainst(pending_, summary.accesses);
    SunmmioSyncUnits body_link_units =
        UnitsInState(summary.accesses) & kLinkUnits;
    prefix |= PendingUnits() & (summary.forced_units | body_link_units);
    CompleteUnits(prefix);
    std::vector<UnitAccess> entry_state = pending_;

    pending_ = entry_state;
    Stmt body = VisitStmt(op->body);

    SunmmioSyncUnits backedge_units = kSunmmioSyncNone;
    SunmmioSyncUnits body_exit_units = UnitsInState(summary.exit_state);
    if (!HasAtMostOneIteration(op)) {
      backedge_units |= summary.forced_units & body_exit_units;
      for (const UnitAccess &access : summary.exit_state) {
        if ((access.units & kLinkUnits) != 0 ||
            !CanAccumulateAcrossLoop(access, summary.accesses, op)) {
          backedge_units |= access.units;
        }
      }
    }
    SunmmioSyncUnits delayed = kSunmmioSyncNone;
    if (entry_launches && uniform_loop_scope_ && IsStaticSerialLoop(op) &&
        !HasAtMostOneIteration(op)) {
      if (const auto *seq = body.as<SeqStmtNode>()) {
        auto common_wait = prefix & backedge_units & PendingUnits() &
                           entry_launches & LocalLaunchesAtEnd(seq->seq);
        delayed = DelayLoopWaits(&body, common_wait, incoming);
      }
    }
    body = AppendSync(std::move(body), backedge_units & ~delayed);
    CompleteUnits(backedge_units & ~delayed);

    std::vector<UnitAccess> executed_state = pending_;
    if (CanCoverLoop(op)) {
      executed_state = CoverStateOverLoop(executed_state, op);
    }
    bool executes = analyzer_ && analyzer_->CanProve(op->extent > 0);
    pending_ = executes ? std::move(executed_state)
                        : MergeStates(entry_state, executed_state);

    auto annotations = op->annotations;
    if (delayed) {
      annotations.Set(kSunmmioLoopDeferredSync, Integer(delayed));
    }
    Stmt loop = For(op->loop_var, op->min, op->extent, op->kind, body,
                    op->thread_binding, annotations, op->step, op->span);
    return PrependSync(std::move(loop), prefix & ~delayed);
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    std::vector<UnitAccess> condition_loads;
    CollectTileLoads(op->condition, &condition_loads);
    if (!condition_loads.empty()) {
      SunmmioSyncUnits prefix = DrainPending();
      pending_.clear();
      RecordAccesses(condition_loads);
      SunmmioSyncUnits condition_units = PendingUnits();
      Stmt body = VisitStmt(op->body);
      body = AppendSync(std::move(body), DrainPending());
      pending_.clear();
      Stmt loop = While(op->condition, body, op->span);
      loop = AppendSync(std::move(loop), condition_units);
      return PrependSync(std::move(loop), prefix);
    }

    if (is_zero(op->condition)) {
      return ffi::GetRef<Stmt>(op);
    }

    ControlFlowSummary summary = AnalyzeControlFlowBody(op->body);
    SunmmioSyncUnits prefix = RequiredSyncAgainst(pending_, summary.accesses);
    SunmmioSyncUnits body_link_units =
        UnitsInState(summary.accesses) & kLinkUnits;
    prefix |= PendingUnits() & (summary.forced_units | body_link_units);
    CompleteUnits(prefix);
    std::vector<UnitAccess> entry_state = pending_;

    pending_ = entry_state;
    Stmt body = VisitStmt(op->body);
    SunmmioSyncUnits backedge_units = UnitsInState(summary.exit_state);
    body = AppendSync(std::move(body), backedge_units);
    CompleteUnits(backedge_units);
    std::vector<UnitAccess> executed_state = pending_;
    pending_ = MergeStates(entry_state, executed_state);

    Stmt loop = While(op->condition, body, op->span);
    return PrependSync(std::move(loop), prefix);
  }

  std::vector<UnitAccess> pending_;
  bool in_tiles_{false};
};

class PlanMulticastBarriersRewriter : public StmtMutator {
public:
  PlanMulticastBarriersRewriter(const Stmt &before_sync,
                                arith::Analyzer *analyzer)
      : analyzer_(analyzer) {
    PostOrderVisit(before_sync, [&](const ObjectRef &node) {
      const auto *call = node.as<CallNode>();
      if (call && call->op.same_as(sunmmio_sync())) {
        explicit_syncs_.insert(ffi::GetRef<Call>(call));
      }
    });
  }

private:
  static SunmmioSyncUnits Link(const CallNode *broadcast) {
    const auto *direction =
        broadcast->args[kBroadcastArgDirection].as<IntImmNode>();
    ICHECK(direction && (direction->value == 0 || direction->value == 1));
    return direction->value == 0 ? kSunmmioSyncHlink : kSunmmioSyncVlink;
  }

  static Stmt SetBatchEnd(const Stmt &stmt, bool is_end) {
    const auto *evaluate = stmt.as<EvaluateNode>();
    ICHECK(evaluate);
    Call call = Downcast<Call>(evaluate->value);
    auto *node = call.CopyOnWrite();
    if (is_end) {
      node->annotations.Set(kCommMcastBatchEndAttr, Integer(1));
      node->annotations.erase(kCommSharedMcastBarrierAttr);
    } else {
      node->annotations.erase(kCommMcastBatchEndAttr);
    }
    return Evaluate(std::move(call), evaluate->span);
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    Stmt stmt = StmtMutator::VisitStmt_(op);
    return GetBroadcast(stmt) ? SetBatchEnd(stmt, true) : stmt;
  }

  Stmt VisitStmt(const Stmt &stmt) final {
    bool saved = std::exchange(
        uniform_scope_,
        uniform_scope_ && IsUniformScope(stmt, /*allow_deferred_sync=*/true));
    Stmt rewritten = StmtMutator::VisitStmt(stmt);
    uniform_scope_ = saved;
    return rewritten;
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key != tir::attr::thread_extent ||
        Downcast<IterVar>(op->node)->thread_tag != "blockIdx.x") {
      return StmtMutator::VisitStmt_(op);
    }
    Var old_core_id = std::exchange(core_id_, Downcast<IterVar>(op->node)->var);
    const auto *extent = op->value.as<IntImmNode>();
    int old_core_count = std::exchange(
        core_count_, extent && extent->value > 0 && extent->value <= 64
                         ? static_cast<int>(extent->value)
                         : 0);
    Stmt rewritten = StmtMutator::VisitStmt_(op);
    core_id_ = old_core_id;
    core_count_ = old_core_count;
    return rewritten;
  }

  bool HasFixedBarrierGroups(const BarrierMaskInfo &info) const {
    if (core_count_ == 0) {
      return false;
    }
    if (const auto *mask = info.expr.as<IntImmNode>()) {
      return mask->value != 0 &&
             IsMaskWithinMesh(UnsignedMask(mask->value), core_count_);
    }
    // Resolve a fixed partition of the active cores, such as one barrier per
    // physical row. Each core must select the same group as all its peers.
    uint64_t covered = 0;
    for (int64_t candidate : info.candidates) {
      uint64_t mask = UnsignedMask(candidate);
      if ((covered & mask) != 0 || !IsMaskWithinMesh(mask, core_count_)) {
        return false;
      }
      covered |= mask;
    }
    for (int core = 0; core < core_count_; ++core) {
      Map<Var, PrimExpr> replacement{
          {core_id_, IntImm(core_id_.dtype(), core)}};
      std::optional<int64_t> mask =
          EvalInt64(Substitute(info.expr, replacement), analyzer_);
      if (!mask || (UnsignedMask(*mask) & (uint64_t{1} << core)) == 0 ||
          std::find(info.candidates.begin(), info.candidates.end(), *mask) ==
              info.candidates.end()) {
        return false;
      }
    }
    return true;
  }

  void PlanSharedBarrier(Array<Stmt> *sequence, size_t index) const {
    const auto *next = GetBroadcast((*sequence)[index]);
    const auto *wait = GetEvaluateCall((*sequence)[index - 1]);
    const auto *previous = GetBroadcast((*sequence)[index - 2]);
    if (!next || !previous || !wait || !wait->op.same_as(sunmmio_sync()) ||
        next->annotations.count(kCommPutBroadcastAttr) ||
        previous->annotations.count(kCommPutBroadcastAttr) ||
        wait->annotations.count(kSunmmioCloseMcast) ||
        explicit_syncs_.count(ffi::GetRef<Call>(wait)) ||
        next->annotations.count(kSunmmioCloseMcast)) {
      return;
    }
    SunmmioSyncUnits link = Link(next);
    const auto *wait_mask = wait->args[0].as<IntImmNode>();
    if (!wait_mask || wait_mask->value != link) {
      return;
    }

    // A single broadcast or a batch with one broadcast per link precedes the
    // wait. The other link has already launched when the matching wait runs.
    const auto *other =
        index >= 3 ? GetBroadcast((*sequence)[index - 3]) : nullptr;
    if (other && (other->annotations.count(kCommPutBroadcastAttr) ||
                  (index >= 4 && GetBroadcast((*sequence)[index - 4])))) {
      return;
    }
    if (other && Link(previous) != link) {
      std::swap(previous, other);
    }
    auto sending_odma = GetSunmmioOdmaUnit(next);
    if (Link(previous) != link || !sending_odma ||
        GetSunmmioOdmaUnit(previous) != sending_odma ||
        !next->args[kBroadcastArgLaneMask].as<IntImmNode>() ||
        !SamePrimExpr(previous->args[kBroadcastArgLaneMask],
                      next->args[kBroadcastArgLaneMask])) {
      return;
    }
    BarrierMaskInfo participants = BarrierMaskInfoFromBroadcast(next);
    if (!SameBarrierMaskInfo(BarrierMaskInfoFromBroadcast(previous),
                             participants) ||
        !HasFixedBarrierGroups(participants)) {
      return;
    }
    SunmmioSyncUnits other_link = kSunmmioSyncNone;
    if (other) {
      other_link = Link(other);
      auto other_odma = GetSunmmioOdmaUnit(other);
      if (other_link == link || !other_odma || other_odma == sending_odma ||
          !other->args[kBroadcastArgLaneMask].as<IntImmNode>() ||
          !HasFixedBarrierGroups(BarrierMaskInfoFromBroadcast(other))) {
        return;
      }
    }
    const auto *evaluate = (*sequence)[index].as<EvaluateNode>();
    Call call = ffi::GetRef<Call>(next);
    call.CopyOnWrite()->annotations.Set(kCommSharedMcastBarrierAttr,
                                        Integer(other_link));
    sequence->Set(index, Evaluate(call, evaluate->span));
  }

  Stmt VisitStmt_(const SeqStmtNode *op) final {
    Array<Stmt> sequence;
    for (const Stmt &stmt : op->seq) {
      Stmt rewritten = VisitStmt(stmt);
      if (const auto *nested = rewritten.as<SeqStmtNode>()) {
        for (const Stmt &child : nested->seq) {
          sequence.push_back(child);
        }
      } else {
        sequence.push_back(rewritten);
      }
    }
    for (size_t i = 0; i + 1 < sequence.size(); ++i) {
      const auto *current = GetBroadcast(sequence[i]);
      const auto *next = GetBroadcast(sequence[i + 1]);
      if (current && next &&
          !current->annotations.count(kCommPutBroadcastAttr) &&
          !next->annotations.count(kCommPutBroadcastAttr)) {
        sequence.Set(i, SetBatchEnd(sequence[i], false));
      }
    }
    if (uniform_scope_) {
      for (size_t i = 2; i < sequence.size(); ++i) {
        PlanSharedBarrier(&sequence, i);
      }
    }
    return SeqStmt::Flatten(sequence);
  }

  arith::Analyzer *analyzer_;
  std::unordered_set<Call, ObjectPtrHash, ObjectPtrEqual> explicit_syncs_;
  bool uniform_scope_{true};
  Var core_id_;
  int core_count_{0};
};

class InjectBroadcastBarriersRewriter : public StmtMutator {
public:
  InjectBroadcastBarriersRewriter(const Target &target,
                                  arith::Analyzer *analyzer)
      : analyzer_(analyzer) {
    SunmmioMeshConfig mesh = GetSunmmioMeshConfig(target);
    mesh_nrow_ = mesh.nrow;
    mesh_ncol_ = mesh.ncol;
    ICHECK_LE(mesh_nrow_ * mesh_ncol_, 64)
        << "tl.broadcast_ barrier mask supports at most 64 cores";
  }

private:
  PrimExpr ResolveCandidateExpr(const PrimExpr &expr) const {
    return let_bindings_.empty() ? expr : Substitute(expr, let_bindings_);
  }

  std::vector<int64_t> ConstantForDomain(const ForNode *op) const {
    PrimExpr min = ResolveCandidateExpr(op->min);
    PrimExpr extent = ResolveCandidateExpr(op->extent);
    PrimExpr step = op->step.defined() ? ResolveCandidateExpr(op->step.value())
                                       : make_const(op->loop_var.dtype(), 1);
    if (analyzer_) {
      min = analyzer_->Simplify(min);
      extent = analyzer_->Simplify(extent);
      step = analyzer_->Simplify(step);
    }
    const auto *min_imm = min.as<IntImmNode>();
    const auto *extent_imm = extent.as<IntImmNode>();
    const auto *step_imm = step.as<IntImmNode>();
    if (!min_imm || !extent_imm || !step_imm || extent_imm->value < 0 ||
        step_imm->value <= 0) {
      return {};
    }
    std::vector<int64_t> values;
    for (int64_t offset = 0; offset < extent_imm->value;
         offset += step_imm->value) {
      values.push_back(min_imm->value + offset);
    }
    return values;
  }

  PrimExpr LocalMaskBitSet(PrimExpr local_mask, int local_index) const {
    PrimExpr bit = I64Imm(static_cast<int64_t>(uint64_t{1} << local_index));
    return (AsI64(local_mask) & bit) != I64Imm(0);
  }

  std::optional<int64_t>
  TryExpandBroadcastLocalMaskImm(const PrimExpr &local_mask, int direction,
                                 const PrimExpr &src_core) const {
    std::optional<int64_t> local_value = EvalInt64(local_mask, analyzer_);
    std::optional<int64_t> src_value = EvalInt64(src_core, analyzer_);
    if (!local_value || !src_value) {
      return std::nullopt;
    }

    int total_cores = mesh_nrow_ * mesh_ncol_;
    ICHECK_GE(*src_value, 0);
    ICHECK_LT(*src_value, total_cores);
    int src_row = static_cast<int>(*src_value) / mesh_ncol_;
    int src_col = static_cast<int>(*src_value) % mesh_ncol_;
    int axis_len = direction == 0 ? mesh_ncol_ : mesh_nrow_;
    uint64_t valid_local_mask =
        axis_len == 64 ? ~uint64_t{0} : ((uint64_t{1} << axis_len) - 1);
    uint64_t local = UnsignedMask(*local_value);
    ICHECK_EQ(local & ~valid_local_mask, 0U)
        << "tl.broadcast_ direction-local mask has bits outside the active "
           "mesh axis";

    uint64_t global = 0;
    if (direction == 0) {
      for (int col = 0; col < mesh_ncol_; ++col) {
        if ((local & (uint64_t{1} << col)) != 0) {
          global |= uint64_t{1} << (src_row * mesh_ncol_ + col);
        }
      }
    } else {
      for (int row = 0; row < mesh_nrow_; ++row) {
        if ((local & (uint64_t{1} << row)) != 0) {
          global |= uint64_t{1} << (row * mesh_ncol_ + src_col);
        }
      }
    }
    return static_cast<int64_t>(global);
  }

  PrimExpr ExpandBroadcastLocalMask(const PrimExpr &local_mask, int direction,
                                    const PrimExpr &src_core) const {
    if (std::optional<int64_t> imm =
            TryExpandBroadcastLocalMaskImm(local_mask, direction, src_core)) {
      return I64Imm(*imm);
    }

    PrimExpr src_core_i64 = AsI64(src_core);
    PrimExpr ncol = I64Imm(mesh_ncol_);
    PrimExpr src_row = floordiv(src_core_i64, ncol);
    PrimExpr src_col = floormod(src_core_i64, ncol);
    PrimExpr global_mask = I64Imm(0);
    if (direction == 0) {
      for (int col = 0; col < mesh_ncol_; ++col) {
        PrimExpr bit = CoreBitMask(src_row * ncol + I64Imm(col));
        global_mask = Select(LocalMaskBitSet(local_mask, col),
                             AsI64(global_mask) | AsI64(bit), global_mask);
      }
    } else {
      ICHECK_EQ(direction, 1)
          << "tl.broadcast_ local mask expansion only supports direction 0/1";
      for (int row = 0; row < mesh_nrow_; ++row) {
        PrimExpr bit = CoreBitMask(I64Imm(row * mesh_ncol_) + src_col);
        global_mask = Select(LocalMaskBitSet(local_mask, row),
                             AsI64(global_mask) | AsI64(bit), global_mask);
      }
    }
    return analyzer_ ? analyzer_->Simplify(global_mask) : global_mask;
  }

  PrimExpr GetBroadcastBarrierSrcCore(const CallNode *call) const {
    if (BroadcastCallHasSrcCore(call)) {
      return GetBroadcastSrcCore(call);
    }
    ICHECK(current_kernel_core_id_.defined())
        << "tl.broadcast_ without optional src_core requires an enclosing "
           "blockIdx.x binding";
    return current_kernel_core_id_;
  }

  bool CanUseEntryDynamicBarrier(const PrimExpr &expr, int direction) const {
    if (!current_kernel_core_id_.defined() ||
        current_kernel_core_extent_ <= 0) {
      return false;
    }

    VarCollector collector;
    collector(expr);
    if (collector.vars.empty()) {
      return false;
    }
    for (const Var &var : collector.vars) {
      if (!var.same_as(current_kernel_core_id_)) {
        return false;
      }
    }

    int active_cores = current_kernel_core_extent_;
    uint64_t active_mask =
        active_cores == 64 ? ~uint64_t{0} : (uint64_t{1} << active_cores) - 1;
    std::optional<uint64_t> shared_mask;
    for (int core = 0; core < active_cores; ++core) {
      Map<Var, PrimExpr> replacements;
      replacements.Set(current_kernel_core_id_,
                       IntImm(current_kernel_core_id_.dtype(), core));
      PrimExpr value = Substitute(expr, replacements);
      std::optional<int64_t> evaluated = EvalInt64(value, analyzer_);
      if (!evaluated) {
        return false;
      }
      uint64_t mask = UnsignedMask(*evaluated);
      if (mask == 0 || (mask & ~active_mask) != 0 ||
          !MaskAlignedWithDirection(mask, direction, mesh_nrow_, mesh_ncol_)) {
        return false;
      }
      if (shared_mask && mask != *shared_mask) {
        return false;
      }
      shared_mask = mask;
    }
    // One hardware barrier ID has one global participant mask. Disjoint core
    // groups still need distinct IDs because their owners initialize in
    // parallel in the same SPMD kernel.
    return shared_mask.has_value();
  }

  BarrierMaskInfo GetBroadcastBarrierMask(const CallNode *call) const {
    const auto *direction_imm =
        call->args[kBroadcastArgDirection].as<IntImmNode>();
    ICHECK(direction_imm &&
           (direction_imm->value == 0 || direction_imm->value == 1))
        << "tl.broadcast_ barrier mask expansion only supports row or column "
           "broadcasts";
    int direction = static_cast<int>(direction_imm->value);
    if (auto validated_mask = call->annotations.Get(kCommBarrierMaskAttr)) {
      BarrierMaskInfo info;
      info.expr = AsI64(Downcast<PrimExpr>(validated_mask.value()));
      if (analyzer_) {
        info.expr = analyzer_->Simplify(info.expr);
      }
      if (const auto *imm = info.expr.as<IntImmNode>()) {
        ICHECK(MaskAlignedWithDirection(UnsignedMask(imm->value), direction,
                                        mesh_nrow_, mesh_ncol_))
            << "Validated tl.broadcast_ barrier mask is incompatible with "
               "its communication direction";
      } else if (!CanUseEntryDynamicBarrier(info.expr, direction)) {
        std::optional<std::vector<int64_t>> candidates =
            EnumerateMaskCandidates(ResolveCandidateExpr(info.expr), direction,
                                    mesh_nrow_, mesh_ncol_, candidate_domains_,
                                    analyzer_);
        ICHECK(candidates && !candidates->empty())
            << "Could not prove a complete static candidate set for validated "
               "tl.broadcast_ barrier mask";
        info.candidates = std::move(*candidates);
      }
      return info;
    }
    PrimExpr src_core = GetBroadcastBarrierSrcCore(call);
    PrimExpr write_mask = ExpandBroadcastLocalMask(
        call->args[kBroadcastArgBarrierPeerMask], direction, src_core);

    BarrierMaskInfo info;
    info.expr = AsI64(CoreBitMask(src_core)) | AsI64(write_mask);
    if (analyzer_) {
      info.expr = analyzer_->Simplify(info.expr);
    }
    if (!info.expr.as<IntImmNode>() &&
        !CanUseEntryDynamicBarrier(info.expr, direction)) {
      std::optional<std::vector<int64_t>> candidates = EnumerateMaskCandidates(
          ResolveCandidateExpr(info.expr), direction, mesh_nrow_, mesh_ncol_,
          candidate_domains_, analyzer_);
      ICHECK(candidates && !candidates->empty())
          << "Could not prove a complete static candidate set for dynamic "
             "tl.broadcast_ barrier mask";
      info.candidates = std::move(*candidates);
    }
    return info;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (!call || !call->op.same_as(broadcast_())) {
      return StmtMutator::VisitStmt_(op);
    }
    BarrierMaskInfo participant_mask = GetBroadcastBarrierMask(call);
    Call rewritten = ffi::GetRef<Call>(call);
    auto *node = rewritten.CopyOnWrite();
    node->annotations.Set(kCommBarrierMaskAttr, participant_mask.expr);
    if (!participant_mask.candidates.empty()) {
      Array<Integer> candidates;
      for (int64_t mask : participant_mask.candidates) {
        candidates.push_back(Integer(mask));
      }
      node->annotations.Set(kCommBarrierCandidateMasksAttr, candidates);
    } else {
      node->annotations.erase(kCommBarrierCandidateMasksAttr);
    }
    return Evaluate(std::move(rewritten), op->span);
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    Var old_kernel_core_id = current_kernel_core_id_;
    int old_kernel_core_extent = current_kernel_core_extent_;
    if (op->attr_key == tir::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      if (iv->thread_tag == "blockIdx.x") {
        current_kernel_core_id_ = iv->var;
        const auto *extent = op->value.as<IntImmNode>();
        int max_cores = mesh_nrow_ * mesh_ncol_;
        current_kernel_core_extent_ =
            extent && extent->value > 0 && extent->value <= max_cores
                ? static_cast<int>(extent->value)
                : -1;
        if (current_kernel_core_extent_ > 0) {
          std::vector<int64_t> values;
          values.reserve(current_kernel_core_extent_);
          for (int core = 0; core < current_kernel_core_extent_; ++core) {
            values.push_back(core);
          }
          candidate_domains_[iv->var.get()] = std::move(values);
        }
      }
    }
    Stmt stmt = StmtMutator::VisitStmt_(op);
    if (op->attr_key == tir::attr::thread_extent) {
      IterVar iv = Downcast<IterVar>(op->node);
      candidate_domains_.erase(iv->var.get());
    }
    current_kernel_core_id_ = old_kernel_core_id;
    current_kernel_core_extent_ = old_kernel_core_extent;
    return stmt;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    std::vector<int64_t> domain = ConstantForDomain(op);
    if (!domain.empty()) {
      candidate_domains_[op->loop_var.get()] = std::move(domain);
    }
    Stmt stmt = StmtMutator::VisitStmt_(op);
    candidate_domains_.erase(op->loop_var.get());
    return stmt;
  }

  Stmt VisitStmt_(const LetStmtNode *op) final {
    if (op->var.dtype().is_handle()) {
      return StmtMutator::VisitStmt_(op);
    }
    PrimExpr resolved = ResolveCandidateExpr(op->value);
    let_bindings_.Set(op->var, resolved);
    Stmt stmt = StmtMutator::VisitStmt_(op);
    let_bindings_.erase(op->var);
    return stmt;
  }

  int mesh_nrow_{0};
  int mesh_ncol_{0};
  arith::Analyzer *analyzer_;
  Var current_kernel_core_id_;
  int current_kernel_core_extent_{-1};
  CandidateDomains candidate_domains_;
  Map<Var, PrimExpr> let_bindings_;
};

class InitReusableBarriersRewriter : public StmtMutator {
public:
  Stmt operator()(Stmt body) {
    Stmt rewritten = VisitStmt(body);
    return HasThreadExtent(rewritten) ? rewritten
                                      : PrependBarrierInits(rewritten, {});
  }

private:
  class ThreadExtentFinder : public StmtVisitor {
  public:
    void VisitStmt_(const AttrStmtNode *op) final {
      if (op->attr_key == tir::attr::thread_extent) {
        found = true;
        return;
      }
      StmtVisitor::VisitStmt_(op);
    }

    bool found{false};
  };

  class BarrierMaskCollector : public StmtExprVisitor {
  public:
    explicit BarrierMaskCollector(std::vector<Var> scoped_vars)
        : scoped_vars_(std::move(scoped_vars)) {}

    void VisitStmt_(const ForNode *op) final {
      scoped_vars_.push_back(op->loop_var);
      StmtExprVisitor::VisitStmt_(op);
      scoped_vars_.pop_back();
    }

    void VisitStmt_(const LetStmtNode *op) final {
      scoped_vars_.push_back(op->var);
      StmtExprVisitor::VisitStmt_(op);
      scoped_vars_.pop_back();
    }

    void VisitStmt_(const EvaluateNode *op) final {
      if (const auto *call = op->value.as<CallNode>()) {
        if (call->op.same_as(barrier_arrive_and_wait()) &&
            !call->args.empty()) {
          BarrierMaskInfo info = BarrierMaskInfoFromArgs(call->args);
          ICHECK(!info.candidates.empty() ||
                 !ExprUsesAnyVar(info.expr, scoped_vars_))
              << "dynamic barrier mask depends on a local control-flow "
                 "variable and cannot be initialized in the enclosing entry "
                 "block required by suvm.barrier.init";
          AddUniqueBarrierMaskInfo(&masks, info);
        }
        if (call->op.same_as(broadcast_())) {
          BarrierMaskInfo info = BarrierMaskInfoFromBroadcast(call);
          ICHECK(!info.candidates.empty() ||
                 !ExprUsesAnyVar(info.expr, scoped_vars_))
              << "dynamic multicast barrier mask depends on a local "
                 "control-flow variable and cannot be initialized in the "
                 "enclosing entry block required by suvm.barrier.init";
          AddUniqueBarrierMaskInfo(&masks, info);
        }
      }
      StmtExprVisitor::VisitStmt_(op);
    }

    std::vector<BarrierMaskInfo> masks;

  private:
    std::vector<Var> scoped_vars_;
  };

  static bool HasThreadExtent(const Stmt &body) {
    ThreadExtentFinder finder;
    finder(body);
    return finder.found;
  }

  static Stmt PrependBarrierInits(const Stmt &body,
                                  const std::vector<Var> &scoped_vars) {
    BarrierMaskCollector collector(scoped_vars);
    collector(body);
    if (collector.masks.empty()) {
      return body;
    }

    std::unordered_set<int64_t> static_masks;
    size_t dynamic_barriers = 0;
    for (const BarrierMaskInfo &mask : collector.masks) {
      if (!mask.candidates.empty()) {
        static_masks.insert(mask.candidates.begin(), mask.candidates.end());
      } else if (const auto *imm = mask.expr.as<IntImmNode>()) {
        static_masks.insert(imm->value);
      } else {
        ++dynamic_barriers;
      }
    }
    constexpr size_t kA4EUsableBarrierIds = 14;
    size_t required_barriers = static_masks.size() + dynamic_barriers;
    ICHECK_LE(required_barriers, kA4EUsableBarrierIds)
        << "SunMMIO A4E function requires " << required_barriers
        << " unique barriers, but only " << kA4EUsableBarrierIds
        << " compiler-managed barrier IDs are available";

    Array<Stmt> stmts;
    for (const BarrierMaskInfo &mask : collector.masks) {
      stmts.push_back(Evaluate(
          Call(DataType::Handle(), barrier_init(), MakeBarrierInitArgs(mask))));
    }
    if (const auto *seq = body.as<SeqStmtNode>()) {
      for (const Stmt &stmt : seq->seq) {
        stmts.push_back(stmt);
      }
    } else {
      stmts.push_back(body);
    }
    return SeqStmt::Flatten(stmts);
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key != tir::attr::thread_extent) {
      return StmtMutator::VisitStmt_(op);
    }
    Stmt body = StmtMutator::VisitStmt(op->body);
    if (HasThreadExtent(body)) {
      return AttrStmt(op->node, op->attr_key, op->value, body, op->span);
    }
    return AttrStmt(op->node, op->attr_key, op->value,
                    PrependBarrierInits(body, scoped_vars_), op->span);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    scoped_vars_.push_back(op->loop_var);
    Stmt body = StmtMutator::VisitStmt(op->body);
    scoped_vars_.pop_back();
    if (body.same_as(op->body)) {
      return ffi::GetRef<Stmt>(op);
    }
    return For(op->loop_var, op->min, op->extent, op->kind, body,
               op->thread_binding, op->annotations, op->step, op->span);
  }

  Stmt VisitStmt_(const LetStmtNode *op) final {
    scoped_vars_.push_back(op->var);
    Stmt body = StmtMutator::VisitStmt(op->body);
    scoped_vars_.pop_back();
    if (body.same_as(op->body)) {
      return ffi::GetRef<Stmt>(op);
    }
    return LetStmt(op->var, op->value, body, op->span);
  }

  std::vector<Var> scoped_vars_;
};

PrimFunc RewriteSunmmioSync(PrimFunc func, arith::Analyzer *analyzer) {
  Target target = func->GetAttr<Target>(tvm::attr::kTarget).value();
  InjectBroadcastBarriersRewriter inject_barriers(target, analyzer);
  func.CopyOnWrite()->body = inject_barriers(func->body);
  PlanMulticastBarriersRewriter plan_mcast_barriers(func->body, analyzer);
  InjectUnitSyncRewriter inject_unit_sync(analyzer);
  func.CopyOnWrite()->body = inject_unit_sync(func->body);
  func.CopyOnWrite()->body = plan_mcast_barriers(func->body);
  InitReusableBarriersRewriter init_barriers;
  func.CopyOnWrite()->body = init_barriers(func->body);
  return func;
}

} // namespace

tvm::transform::Pass InjectSunmmioSync() {
  auto pass_func = [](PrimFunc func, const IRModule &,
                      const PassContext &) -> PrimFunc {
    if (!func->HasNonzeroAttr(tir::attr::kIsGlobalFunc)) {
      return func;
    }
    arith::Analyzer analyzer;
    return RewriteSunmmioSync(std::move(func), &analyzer);
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.InjectSunmmioSync", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.InjectSunmmioSync", InjectSunmmioSync);
}

} // namespace tl
} // namespace tvm
