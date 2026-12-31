#include "sunmmio_mlir_context.h"

#include "../../layout/cute_layout.h"
#include "../sunmmio_utils.h"
#include "mlir/Pass/AnalysisManager.h"

#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "npuir/Dialect/SUVM/IR/Interfaces.h"
#include "npuir/Dialect/SUVM/IR/Ops.h"
#include <tvm/tir/expr.h>
#include <tvm/tir/op.h>

#include <functional>
#include <limits>

namespace tvm {
namespace codegen {

SunmmioMlirContext::SunmmioMlirContext() : builder(&mlir_ctx) {}

SunmmioMlirContext::SyncUnitMask
SunmmioMlirContext::MapSyncUnits(int64_t mask) {
  constexpr tl::SunmmioSyncUnits kKnownUnits =
      tl::kSunmmioSyncOdma0 | tl::kSunmmioSyncOdma1 | tl::kSunmmioSyncTc |
      tl::kSunmmioSyncHlink | tl::kSunmmioSyncVlink | tl::kSunmmioSyncVector |
      tl::kSunmmioSyncRsram;
  ICHECK_GE(mask, 0) << "Sunmmio sync unit mask must be non-negative";
  ICHECK_EQ(static_cast<tl::SunmmioSyncUnits>(mask) & ~kKnownUnits, 0U)
      << "Sunmmio sync unit mask contains unsupported bits: " << mask;

  SunmmioMlirContext::SyncUnitMask units = SunmmioMlirContext::kNoSyncUnits;
  auto add = [&](tl::SunmmioSyncUnits bit, mlir::suvm::SyncUnits unit) {
    if ((static_cast<tl::SunmmioSyncUnits>(mask) & bit) != 0) {
      units |= SunmmioMlirContext::ToSyncUnitMask(unit);
    }
  };
  add(tl::kSunmmioSyncOdma0, mlir::suvm::SyncUnits::odma0);
  add(tl::kSunmmioSyncOdma1, mlir::suvm::SyncUnits::odma1);
  add(tl::kSunmmioSyncTc, mlir::suvm::SyncUnits::tc);
  add(tl::kSunmmioSyncHlink, mlir::suvm::SyncUnits::hlink);
  add(tl::kSunmmioSyncVlink, mlir::suvm::SyncUnits::vlink);
  add(tl::kSunmmioSyncVector, mlir::suvm::SyncUnits::vector);
  add(tl::kSunmmioSyncRsram, mlir::suvm::SyncUnits::rsram);
  return units;
}

SunmmioMlirContext::PendingSyncState
SunmmioMlirContext::MergePendingSyncStates(const PendingSyncState &lhs,
                                           const PendingSyncState &rhs) {
  PendingSyncState merged = lhs;
  for (const auto &[op, units] : rhs.operations) {
    merged.operations[op] |= units;
  }
  return merged;
}

void SunmmioMlirContext::AddPendingSyncOperation(mlir::Operation *op,
                                                 SyncUnitMask units) {
  ICHECK(op) << "Cannot record a null pending synchronization operation";
  pending_sync_state.operations[op] |= units;
}

SunmmioMlirContext::SyncUnitMask SunmmioMlirContext::PendingSyncUnits() const {
  SyncUnitMask units = kNoSyncUnits;
  for (const auto &entry : pending_sync_state.operations) {
    units |= entry.second;
  }
  return units;
}

void SunmmioMlirContext::CompletePendingSyncUnits(SyncUnitMask units) {
  for (auto it = pending_sync_state.operations.begin();
       it != pending_sync_state.operations.end();) {
    if ((units & it->second) == it->second) {
      it = pending_sync_state.operations.erase(it);
    } else {
      ++it;
    }
  }
  auto mark_link_complete = [&](mlir::suvm::SyncUnits link,
                                std::optional<PendingMcastEpoch> *epoch) {
    SyncUnitMask link_mask = ToSyncUnitMask(link);
    if ((units & link_mask) != 0 && epoch->has_value()) {
      ICHECK_EQ(epoch->value().link, link_mask);
      epoch->value().link_complete = true;
    }
  };
  mark_link_complete(mlir::suvm::SyncUnits::hlink, &pending_hlink_epoch);
  mark_link_complete(mlir::suvm::SyncUnits::vlink, &pending_vlink_epoch);
}

SunmmioMlirContext::SyncUnitMask
SunmmioMlirContext::PreparedMcastLinks() const {
  SyncUnitMask links = kNoSyncUnits;
  for (const PreparedMcastEpoch &prepared : prepared_mcast_epochs) {
    links |= prepared.epoch.link;
  }
  return links;
}

SunmmioMlirContext::SyncUnitMask
SunmmioMlirContext::PreparedMcastOdmas() const {
  SyncUnitMask odmas = kNoSyncUnits;
  for (const PreparedMcastEpoch &prepared : prepared_mcast_epochs) {
    odmas |= prepared.epoch.sending_odma;
  }
  return odmas;
}

void SunmmioMlirContext::AddPreparedMcast(mlir::Value config,
                                          PendingMcastEpoch epoch) {
  ICHECK(config) << "cannot prepare a multicast without a config handle";
  ICHECK_EQ((PreparedMcastLinks() & epoch.link), 0U)
      << "cannot prepare two multicasts for the same link";
  ICHECK_EQ((PreparedMcastOdmas() & epoch.sending_odma), 0U)
      << "cannot prepare two multicasts for the same sending ODMA";
  prepared_mcast_epochs.push_back({config, std::move(epoch)});
}

void SunmmioMlirContext::SubmitPreparedMcasts(mlir::Location loc) {
  // AddPreparedMcast enforces distinct links and ODMA units. Flushes,
  // including singleton batches, must rendezvous before the first submit.
  mlir::Value start;
  for (const auto &prepared : prepared_mcast_epochs) {
    const auto &epoch = prepared.epoch;
    if (!epoch.batch_barrier)
      continue;
    ICHECK(epoch.participant_mask && epoch.candidate_masks.empty());
    auto it = barrier_by_mask.find(epoch.barrier_key);
    ICHECK(it != barrier_by_mask.end() && it->second);
    ICHECK(!start || start == it->second);
    start = it->second;
  }
  if (start)
    mlir::suvm::BarrierArriveAndWaitOp::create(builder, loc, start);
  for (PreparedMcastEpoch &prepared : prepared_mcast_epochs) {
    auto submit =
        mlir::suvm::MulticastSubmitOp::create(builder, loc, prepared.config);
    auto config =
        prepared.config.getDefiningOp<mlir::suvm::MulticastConfigOp>();
    ICHECK(config && llvm::succeeded(config.verify()))
        << "tl.broadcast_ generated an invalid SUVM config";
    mlir::ModuleAnalysisManager analyses(
        config->getParentWithTrait<mlir::OpTrait::IsIsolatedFromAbove>(),
        nullptr);
    ICHECK(llvm::succeeded(config.verifyWithDeviceArch(
        mlir::suvm::symbolizeDeviceArch("a4e").value(), analyses)))
        << "tl.broadcast_ violates A4E multicast data-path constraints";
    ICHECK(llvm::succeeded(submit.verify()))
        << "prepared multicast generated an invalid submit";
    AddPendingSyncOperation(submit.getOperation(), prepared.epoch.link);
    std::optional<PendingMcastEpoch> *pending =
        prepared.epoch.link == ToSyncUnitMask(mlir::suvm::SyncUnits::hlink)
            ? &pending_hlink_epoch
            : &pending_vlink_epoch;
    ICHECK(!pending->has_value())
        << "cannot submit a prepared multicast while its link is in flight";
    *pending = std::move(prepared.epoch);
  }
  prepared_mcast_epochs.clear();
}

void SunmmioMlirContext::CloseCompletedMcastEpochs(SyncUnitMask links,
                                                   mlir::Location loc) {
  auto emit_epoch_barrier = [&](const PendingMcastEpoch &epoch) {
    ICHECK(epoch.link_complete)
        << "cannot close a multicast epoch before its link sync";
    if (epoch.candidate_masks.empty()) {
      auto barrier_it = barrier_by_mask.find(epoch.barrier_key);
      ICHECK(barrier_it != barrier_by_mask.end() && barrier_it->second)
          << "completed multicast epoch has no planned barrier";
      (void)mlir::suvm::BarrierArriveAndWaitOp::create(builder, loc,
                                                       barrier_it->second);
      return;
    }

    ICHECK(epoch.dynamic_mask)
        << "candidate multicast barrier has no dynamic mask";
    std::function<void(size_t)> emit_case = [&](size_t index) {
      ICHECK_LT(index, epoch.candidate_masks.size());
      int64_t candidate = epoch.candidate_masks[index];
      mlir::Value candidate_value =
          mlir::arith::ConstantIntOp::create(builder, loc, candidate, 64)
              .getResult();
      mlir::Value matches = mlir::arith::CmpIOp::create(
          builder, loc, mlir::arith::CmpIPredicate::eq, epoch.dynamic_mask,
          candidate_value);
      auto if_op = mlir::scf::IfOp::create(builder, loc, matches,
                                           /*withElseRegion=*/true);

      mlir::Block &then_block = if_op.getThenRegion().front();
      builder.setInsertionPointToStart(&then_block);
      auto barrier_it = static_barrier_by_mask.find(candidate);
      ICHECK(barrier_it != static_barrier_by_mask.end() && barrier_it->second)
          << "completed multicast candidate has no static barrier";
      (void)mlir::suvm::BarrierArriveAndWaitOp::create(builder, loc,
                                                       barrier_it->second);

      mlir::Block &else_block = if_op.getElseRegion().front();
      builder.setInsertionPointToStart(&else_block);
      if (index + 1 < epoch.candidate_masks.size()) {
        emit_case(index + 1);
      } else {
        mlir::LLVM::Trap::create(builder, loc);
      }
      builder.setInsertionPointAfter(if_op);
    };
    emit_case(0);
  };

  // Combine only simultaneous closures. Never wait for an extra link
  // or move a completion past the next configuration.
  if (pending_hlink_epoch && pending_vlink_epoch &&
      pending_hlink_epoch->batch_barrier &&
      pending_vlink_epoch->batch_barrier &&
      (links & pending_hlink_epoch->link) &&
      (links & pending_vlink_epoch->link) &&
      pending_hlink_epoch->barrier_key == pending_vlink_epoch->barrier_key) {
    ICHECK(pending_hlink_epoch->link_complete &&
           pending_vlink_epoch->link_complete);
    emit_epoch_barrier(*pending_hlink_epoch);
    pending_hlink_epoch.reset();
    pending_vlink_epoch.reset();
    return;
  }
  auto close = [&](mlir::suvm::SyncUnits link,
                   std::optional<PendingMcastEpoch> *epoch) {
    if ((links & ToSyncUnitMask(link)) == 0 || !epoch->has_value()) {
      return;
    }
    ICHECK(epoch->value().link_complete)
        << "multicast protocol boundary reached before link completion";
    emit_epoch_barrier(epoch->value());
    epoch->reset();
  };
  close(mlir::suvm::SyncUnits::hlink, &pending_hlink_epoch);
  close(mlir::suvm::SyncUnits::vlink, &pending_vlink_epoch);
}

SunmmioMlirContext::SyncUnitMask
SunmmioMlirContext::CompletedMcastLinks() const {
  SyncUnitMask completed = kNoSyncUnits;
  for (const auto *epoch : {&pending_hlink_epoch, &pending_vlink_epoch}) {
    if (epoch->has_value() && epoch->value().link_complete) {
      completed |= epoch->value().link;
    }
  }
  return completed;
}

void SunmmioMlirContext::CloseCompletedMcastsBeforeBoundary(
    mlir::Location loc, bool close_drained_links, SyncUnitMask deferred_units) {
  SubmitPreparedMcasts(loc);
  SyncUnitMask completed = CompletedMcastLinks();
  if (completed == kNoSyncUnits) {
    return;
  }
  SyncUnitMask pending = PendingSyncUnits() & ~deferred_units;
  if (pending != kNoSyncUnits) {
    mlir::suvm::SyncOp::create(
        builder, loc,
        mlir::suvm::SyncUnitsAttr::get(&mlir_ctx, ToSyncUnits(pending)));
    CompletePendingSyncUnits(pending);
  }
  CloseCompletedMcastEpochs(
      close_drained_links ? completed | pending : completed, loc);
}

void SunmmioMlirContext::CompleteConsumedTileLoads(mlir::Operation *consumer) {
  if (!consumer || !mlir::isa<mlir::suvm::TileCompute>(consumer)) {
    return;
  }
  // A direct TileCompute data dependency completes the corresponding tile load.
  // Shape-only operations do not implement this interface and remain pending.
  for (mlir::Value operand : consumer->getOperands()) {
    auto load = operand.getDefiningOp<mlir::suvm::TileLoadOp>();
    if (load && operand == load.getResult()) {
      pending_sync_state.operations.erase(load.getOperation());
    }
  }
}

namespace {

bool IsGlobalScope(const tir::Buffer &buffer) {
  return buffer.scope().empty() || buffer.scope() == "global";
}

// A declared buffer and its backing buffer share a data variable. Adapt the
// inherited layout only for a full, contiguous alias at the same origin.
bool CanAdaptDataAliasLayout(const tir::Buffer &source,
                             const tl::Layout &layout,
                             const tir::Buffer &view) {
  if (source->dtype != view->dtype || view->shape.empty())
    return false;

  arith::Analyzer analyzer;
  const auto source_shape = layout->InputShape();
  if (source_shape.empty() ||
      !tl::IsSameLayout(layout, tl::sunmmio::MakeRowMajor(source_shape),
                        &analyzer) ||
      !analyzer.CanProveEqual(source->elem_offset, 0) ||
      !analyzer.CanProveEqual(view->elem_offset, 0))
    return false;

  const DataType i64 = DataType::Int(64);
  // A metadata-free DRAM buffer can inherit a row-major layout even when
  // its explicit TIR strides include padding. Singleton axes never advance.
  if (!source->strides.empty()) {
    PrimExpr expected_stride = tir::make_const(i64, 1);
    for (size_t i = source->shape.size(); i > 0; --i) {
      const PrimExpr &extent = source->shape[i - 1];
      if (!analyzer.CanProveEqual(tir::Cast(i64, source->strides[i - 1]),
                                  expected_stride) &&
          !analyzer.CanProveEqual(extent, 1))
        return false;
      expected_stride = expected_stride * tir::Cast(i64, extent);
    }
  }

  PrimExpr view_size = tir::make_const(i64, 1);
  for (size_t i = view->shape.size(); i > 0; --i) {
    if (!view->strides.empty() &&
        !analyzer.CanProveEqual(tir::Cast(i64, view->strides[i - 1]),
                                view_size) &&
        !analyzer.CanProveEqual(view->shape[i - 1], 1))
      return false;
    view_size = view_size * tir::Cast(i64, view->shape[i - 1]);
  }
  PrimExpr source_size = tir::make_const(i64, 1);
  for (const PrimExpr &extent : source_shape)
    source_size = source_size * tir::Cast(i64, extent);
  return analyzer.CanProveEqual(source_size, view_size);
}

ffi::Optional<tl::Layout>
LookupLayoutInMap(const SunmmioMlirContext::TirLayoutMap &layout_map,
                  const tir::Buffer &buffer) {
  if (layout_map.count(buffer)) {
    return layout_map[buffer];
  }
  ffi::Optional<tl::Layout> data_match;
  for (const auto &[candidate, layout] : layout_map) {
    if (!candidate->data.same_as(buffer->data))
      continue;
    if (!IsGlobalScope(buffer))
      return layout;
    if (layout->InputDim() == buffer->shape.size()) {
      if (!data_match.defined())
        data_match = layout;
      continue;
    }
    // The map can list a same-rank alias before its backing buffer. Every
    // rank-changing match must be compatible with the declared view.
    if (!CanAdaptDataAliasLayout(candidate, layout, buffer))
      return layout;
    data_match = tl::sunmmio::MakeRowMajor(buffer->shape);
  }
  if (data_match.defined())
    return data_match;
  ffi::Optional<tl::Layout> name_match;
  int name_match_count = 0;
  for (const auto &kv : layout_map) {
    const tir::Buffer &candidate = kv.first;
    if (candidate->name == buffer->name) {
      name_match = kv.second;
      ++name_match_count;
    }
  }
  ICHECK_LE(name_match_count, 1)
      << "SunMMIO layout lookup found multiple buffers named `" << buffer->name
      << "`; use data-var or exact buffer mapping to disambiguate";
  if (name_match.defined()) {
    return name_match;
  }
  return ffi::Optional<tl::Layout>();
}

} // namespace

void SunmmioMlirContext::ClearLayoutScopes() {
  layout_map_stack.clear();
  global_layout_map_stack.clear();
}

void SunmmioMlirContext::PushLayoutScope(
    const TirLayoutMap &layout_map, const TirLayoutMap &global_layout_map) {
  layout_map_stack.push_back(layout_map);
  global_layout_map_stack.push_back(global_layout_map);
}

void SunmmioMlirContext::PopLayoutScope() {
  ICHECK(!layout_map_stack.empty());
  ICHECK(!global_layout_map_stack.empty());
  layout_map_stack.pop_back();
  global_layout_map_stack.pop_back();
}

ffi::Optional<tl::Layout>
SunmmioMlirContext::LookupLayout(const tir::Buffer &buffer) const {
  auto lookup_stack =
      [&](const std::vector<TirLayoutMap> &stack) -> ffi::Optional<tl::Layout> {
    for (auto it = stack.rbegin(); it != stack.rend(); ++it) {
      auto layout = LookupLayoutInMap(*it, buffer);
      if (layout.defined()) {
        return layout;
      }
    }
    return ffi::Optional<tl::Layout>();
  };

  if (IsGlobalScope(buffer)) {
    auto global_layout = lookup_stack(global_layout_map_stack);
    if (global_layout.defined()) {
      return global_layout;
    }
    return lookup_stack(layout_map_stack);
  }

  auto local_layout = lookup_stack(layout_map_stack);
  if (local_layout.defined()) {
    return local_layout;
  }
  return lookup_stack(global_layout_map_stack);
}

void SunmmioMlirContext::ApplyLayoutToType(const tir::Buffer &buffer,
                                           SunMMIOType *type) const {
  auto layout_opt = LookupLayout(buffer);
  if (!layout_opt.defined()) {
    return;
  }

  const tl::Layout &layout = layout_opt.value();
  const auto *cute = layout.as<tl::CuteLayoutNode>();
  ICHECK(cute) << "SunMMIO SUVM codegen expects CuteLayout for buffer "
               << buffer->name << ", got " << layout->DebugOutput();

  arith::Analyzer analyzer;
  type->layout_hshape.clear();
  type->layout_hstride.clear();
  type->layout_dim_levels.clear();

  for (const PrimExpr &dim : cute->GetModeShape()) {
    type->layout_hshape.push_back(analyzer.Simplify(dim));
  }
  for (const PrimExpr &stride : cute->GetModeStride()) {
    type->layout_hstride.push_back(analyzer.Simplify(stride));
  }
  for (const Integer &level : cute->GetDimLevels()) {
    int64_t value = level.IntValue();
    ICHECK_GT(value, 0) << "SunMMIO SUVM layout dim level must be > 0";
    ICHECK_LE(value, static_cast<int64_t>(std::numeric_limits<uint8_t>::max()))
        << "SunMMIO SUVM layout dim level does not fit uint8_t: " << value;
    type->layout_dim_levels.push_back(static_cast<uint8_t>(value));
  }
}

void SunmmioMlirContext::Clear() {
  ClearFunctionState();
  ClearLayoutScopes();
  module = nullptr;
}

} // namespace codegen
} // namespace tvm
