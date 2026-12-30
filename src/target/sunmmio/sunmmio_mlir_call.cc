#include "sunmmio_mlir_call.h"

#include "../../layout/cute_layout.h"
#include "../sunmmio_utils.h"
#include "sunmmio_mlir_function.h"
#include "sunmmio_mlir_type.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Verifier.h"
#include "npuir/Dialect/SUVM/IR/Attributes.h"
#include "npuir/Dialect/SUVM/IR/Dialect.h"
#include "npuir/Dialect/SUVM/IR/Ops.h"
#include "npuir/Dialect/SUVM/IR/Types.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/runtime/logging.h>

#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <vector>

namespace tvm {
namespace codegen {

namespace {

std::string MapMemoryScopeName(mlir::suvm::MemorySpace space) {
  using mlir::suvm::symbolizeMemorySpace;
  if (space == symbolizeMemorySpace("global").value()) {
    return "global";
  }
  if (space == symbolizeMemorySpace("asram").value()) {
    return "shared.asram";
  }
  if (space == symbolizeMemorySpace("wsram").value()) {
    return "shared.wsram";
  }
  if (space == symbolizeMemorySpace("rsram").value()) {
    return "shared.rsram";
  }
  LOG(FATAL) << "Unsupported SUVM memory space";
  TVM_FFI_UNREACHABLE();
}

template <typename OpType> void VerifyAsyncOp(OpType op, const char *callee) {
  ICHECK(llvm::succeeded(op.verify()))
      << callee << " generated an invalid SUVM operation";
}

SunMMIOType ConvertMemTensorType(mlir::suvm::MemTensorType memtensor_type,
                                 DataType dtype) {
  SunMMIOType type;
  type.kind = SunMMIOType::Kind::kMemTensor;
  type.dtype = dtype.with_lanes(1);
  type.lanes = 1;
  for (int64_t dim : memtensor_type.getShape()) {
    ICHECK(!mlir::ShapedType::isDynamic(dim))
        << "MX unpack alias memtensor must have static shape";
    type.shape.push_back(IntImm(DataType::Int(32), dim));
  }

  mlir::suvm::LayoutAttr layout = memtensor_type.getLayout();
  for (int64_t dim : layout.getFlattenedHShape()) {
    ICHECK(!mlir::ShapedType::isDynamic(dim))
        << "MX unpack alias layout shape must be static";
    type.layout_hshape.push_back(IntImm(DataType::Int(32), dim));
  }
  for (int64_t stride : layout.getFlattenedHStride()) {
    ICHECK(!mlir::ShapedType::isDynamic(stride))
        << "MX unpack alias layout stride must be static";
    type.layout_hstride.push_back(IntImm(DataType::Int(32), stride));
  }
  for (uint8_t level : layout.getDimLevels()) {
    type.layout_dim_levels.push_back(level);
  }
  type.memory_scope =
      MapMemoryScopeName(memtensor_type.getMemorySpace().getValue());
  type.byte_offset = memtensor_type.getByteOffset();
  type.peer_writable = memtensor_type.getPeerWritable();
  return type;
}

} // namespace

SunmmioMlirCall::SunmmioMlirCall(SunmmioMlirContext &ctx) : ctx_(ctx) {}

SunMMIOValue SunmmioMlirCall::RegionCall(
    const std::string &result_name, const std::string &buffer_handle,
    const std::vector<SunMMIOValue> &mins, const std::vector<int64_t> &extents,
    DataType ret_dtype, const SunMMIOType &ret_type, int64_t byte_offset,
    bool preserve_region_rank, bool allow_rank3,
    const std::optional<std::vector<int64_t>> &planned_tiled_dims,
    const std::optional<std::vector<int64_t>> &planned_view_shape) {
  SunmmioMlirType type(ctx_);

  mlir::Value source = ctx_.LookupMLIRValue(buffer_handle);
  ICHECK(source) << "Missing MLIR source buffer for tl.tileop.region `"
                 << buffer_handle << "`";

  auto memtensor_ty =
      mlir::dyn_cast<mlir::suvm::MemTensorType>(source.getType());
  ICHECK(memtensor_ty)
      << "tl.tileop.region expects source buffer to be a suvm.memtensor";

  mlir::Value source_for_view = source;
  if (byte_offset != 0) {
    ICHECK_GE(byte_offset, 0)
        << "tl.tileop.region byte_offset must be non-negative";
    int64_t shifted_offset = memtensor_ty.getByteOffset() + byte_offset;
    auto shifted_ty = mlir::suvm::MemTensorType::get(
        memtensor_ty.getShape(), memtensor_ty.getElementType(),
        memtensor_ty.getLayout(), memtensor_ty.getMemorySpace(), shifted_offset,
        memtensor_ty.getPeerWritable());
    auto shift_op = mlir::suvm::ShiftMemTensorOp::create(
        ctx_.builder, type.MakeDebugLoc("shift_memtensor"), shifted_ty, source,
        static_cast<uint64_t>(byte_offset));
    source_for_view = shift_op.getResult();
  }

  mlir::SmallVector<mlir::Value, 4> indices;
  indices.reserve(mins.size());
  for (int64_t i = 0; i < static_cast<int64_t>(mins.size()); ++i) {
    const auto &min = mins[i];
    mlir::Value index = ctx_.LookupMLIRValue(min.value);
    ICHECK(index) << "Missing MLIR min value in tl.tileop.region for `"
                  << min.value << "`";
    index = type.EnsureIndex(index);
    indices.push_back(index);
  }

  mlir::SmallVector<int64_t, 4> shape;
  mlir::SmallVector<int64_t, 4> tiled_dims;

  if (planned_tiled_dims.has_value()) {
    ICHECK(planned_view_shape.has_value());
    ICHECK_EQ(planned_tiled_dims->size(), planned_view_shape->size());
    ICHECK(!planned_tiled_dims->empty() && planned_tiled_dims->size() <= 2)
        << "Planned tl.tileop.region expects one or two tiled dimensions";

    std::vector<int64_t> seen_dims;
    for (size_t i = 0; i < planned_tiled_dims->size(); ++i) {
      int64_t dim = (*planned_tiled_dims)[i];
      int64_t extent = (*planned_view_shape)[i];
      ICHECK_GE(dim, 0);
      ICHECK_LT(dim, static_cast<int64_t>(extents.size()));
      ICHECK_GT(extent, 0);
      ICHECK(std::find(seen_dims.begin(), seen_dims.end(), dim) ==
             seen_dims.end())
          << "Planned tl.tileop.region contains duplicate tiled dim " << dim;
      seen_dims.push_back(dim);
      ICHECK_EQ(extents[dim], extent)
          << "Planned tl.tileop.region view extent " << extent
          << " does not match region extent " << extents[dim] << " at dim "
          << dim;
      shape.push_back(extent);
      tiled_dims.push_back(dim);
    }
  } else {
    ICHECK(!planned_view_shape.has_value());
    shape.reserve(extents.size());
    bool preserve_exact_rank = preserve_region_rank && extents.size() <= 3;
    bool collapse_single_matrix_view = preserve_exact_rank &&
                                       extents.size() == 3 && extents[0] == 1 &&
                                       memtensor_ty.getShape()[0] != 1;
    for (int64_t i = 0; i < static_cast<int64_t>(extents.size()); ++i) {
      bool preserve_dim =
          preserve_exact_rank && !(collapse_single_matrix_view && i == 0);
      if (preserve_dim || extents[i] != 1) {
        int64_t view_extent = extents[i];
        if (preserve_dim && extents[i] == memtensor_ty.getShape()[i]) {
          // MMA must cover each tiled layout dimension completely, including
          // any padded carrier allocated for the logical buffer shape.
          view_extent = memtensor_ty.getLayout().getDimSize(i);
          ICHECK_GE(view_extent, extents[i])
              << "tl.mma_sunmmio layout extent cannot be smaller than its "
                 "logical buffer extent";
        }
        shape.push_back(view_extent);
        tiled_dims.push_back(i);
      }
    }
    if (shape.empty()) {
      ICHECK(!extents.empty())
          << "tl.tileop.region expects at least one region dimension";
      shape.push_back(1);
      tiled_dims.push_back(0);
    }
  }
  ICHECK(shape.size() == 1 || shape.size() == 2 ||
         (allow_rank3 && shape.size() == 3))
      << "tl.tileop.region expects one or two tiled dimensions, or three for "
         "operations that support rank-3 views, but got "
      << shape.size();

  mlir::Type elem_ty = memtensor_ty.getElementType();
  mlir::Type tile_view_ty =
      mlir::suvm::TileViewType::get(&ctx_.mlir_ctx, shape, elem_ty);
  auto tiled_dims_attr = ctx_.builder.getDenseI64ArrayAttr(tiled_dims);

  auto view_op = mlir::suvm::GetPartitionedTileViewOp::create(
      ctx_.builder, type.MakeDebugLoc("region"), tile_view_ty, source_for_view,
      indices, tiled_dims_attr);
  ctx_.BindMLIRValue(result_name, view_op->getResult(0));
  return SunMMIOValue{ret_dtype, result_name, ret_type};
}

std::pair<SunMMIOValue, SunMMIOValue>
SunmmioMlirCall::MXUnpack(const std::string &scale_name,
                          const std::string &data_name, const SunMMIOValue &mx,
                          DataType scale_dtype, DataType data_dtype) {
  ICHECK(!scale_name.empty() && !data_name.empty())
      << "MXUnpack expects named scale/data alias results";
  SunmmioMlirType type(ctx_);

  mlir::Value mx_value = ctx_.LookupMLIRValue(mx.value);
  ICHECK(mx_value) << "Missing MLIR MX memtensor for `" << mx.value << "`";
  auto mx_type = mlir::dyn_cast<mlir::suvm::MemTensorType>(mx_value.getType());
  ICHECK(mx_type) << "MXUnpack expects source to be a suvm.memtensor";

  mlir::Location loc = type.MakeDebugLoc("mx_unpack");
  mlir::SmallVector<mlir::Type, 2> result_types;
  mlir::LogicalResult inferred = mlir::suvm::UnpackOp::inferReturnTypes(
      &ctx_.mlir_ctx, loc, mlir::ValueRange{mx_value}, mlir::DictionaryAttr(),
      mlir::PropertyRef(), mlir::RegionRange(), result_types);
  ICHECK(mlir::succeeded(inferred))
      << "Failed to infer suvm.unpack result types from MX memtensor";
  ICHECK_EQ(result_types.size(), 2U)
      << "suvm.unpack must infer scale and data result types";

  mlir::OperationState st(loc, "suvm.unpack");
  st.addOperands(mx_value);
  st.addTypes(result_types);
  mlir::Operation *unpack_op = ctx_.builder.create(st);
  ICHECK(unpack_op && unpack_op->getNumResults() == 2)
      << "suvm.unpack lowering expected two results";

  mlir::Value scale_value = unpack_op->getResult(0);
  mlir::Value data_value = unpack_op->getResult(1);
  auto scale_type =
      mlir::dyn_cast<mlir::suvm::MemTensorType>(scale_value.getType());
  auto data_type =
      mlir::dyn_cast<mlir::suvm::MemTensorType>(data_value.getType());
  ICHECK(scale_type && data_type) << "suvm.unpack results must be memtensors";
  ICHECK(scale_type.getElementType() == type.MapElementType(scale_dtype))
      << "suvm.unpack scale dtype does not match expected TileLang dtype";
  ICHECK(data_type.getElementType() == type.MapElementType(data_dtype))
      << "suvm.unpack data dtype does not match expected TileLang dtype";

  ctx_.BindMLIRValue(scale_name, scale_value);
  ctx_.BindMLIRValue(data_name, data_value);
  return {SunMMIOValue{scale_dtype, scale_name,
                       ConvertMemTensorType(scale_type, scale_dtype)},
          SunMMIOValue{data_dtype, data_name,
                       ConvertMemTensorType(data_type, data_dtype)}};
}

SunMMIOValue SunmmioMlirCall::Call(const std::string &result_name,
                                   const std::string &callee,
                                   const std::vector<SunMMIOValue> &operands,
                                   const SunMMIOCallAttrs &attrs,
                                   const std::string &category,
                                   DataType ret_dtype,
                                   const SunMMIOType &ret_type) {
  SunmmioMlirType type(ctx_);
  if (callee != "tl.broadcast_") {
    ctx_.SubmitPreparedMcasts(type.MakeDebugLoc("broadcast_submit"));
  }
  auto get_int_attr = [&](const char *key) -> std::optional<int64_t> {
    auto it = attrs.find(key);
    if (it == attrs.end()) {
      return std::nullopt;
    }
    const int64_t *value = std::get_if<int64_t>(&it->second);
    ICHECK(value) << "SunMMIO call attr `" << key << "` must be int64_t";
    return *value;
  };
  auto get_bool_attr = [&](const char *key) -> std::optional<bool> {
    auto it = attrs.find(key);
    if (it == attrs.end()) {
      return std::nullopt;
    }
    const bool *value = std::get_if<bool>(&it->second);
    ICHECK(value) << "SunMMIO call attr `" << key << "` must be bool";
    return *value;
  };
  bool close_mcast =
      get_bool_attr(SunMMIOCallAttrKey::kCloseMcast).value_or(false);
  if (close_mcast && callee != "tl.sunmmio_sync") {
    ctx_.CloseCompletedMcastsBeforeBoundary(
        type.MakeDebugLoc("multicast_post_barrier"),
        /*close_drained_links=*/true);
  }
  auto get_string_attr = [&](const char *key) -> std::optional<std::string> {
    auto it = attrs.find(key);
    if (it == attrs.end()) {
      return std::nullopt;
    }
    const std::string *value = std::get_if<std::string>(&it->second);
    ICHECK(value) << "SunMMIO call attr `" << key << "` must be string";
    return *value;
  };
  auto get_int_vector_attr = [&](const char *key) -> std::vector<int64_t> {
    auto it = attrs.find(key);
    if (it == attrs.end()) {
      return {};
    }
    const std::vector<int64_t> *value =
        std::get_if<std::vector<int64_t>>(&it->second);
    ICHECK(value) << "SunMMIO call attr `" << key
                  << "` must be vector<int64_t>";
    std::vector<int64_t> masks;
    for (int64_t mask : *value) {
      if (std::find(masks.begin(), masks.end(), mask) == masks.end()) {
        masks.push_back(mask);
      }
    }
    return masks;
  };
  auto parse_participant_mask = [&]() -> int64_t {
    return get_int_attr(SunMMIOCallAttrKey::kParticipantMask).value_or(-1);
  };
  auto parse_candidate_masks = [&]() -> std::vector<int64_t> {
    return get_int_vector_attr(SunMMIOCallAttrKey::kCandidateMasks);
  };
  auto parse_barrier_mask_key = [&]() -> std::string {
    std::optional<std::string> key =
        get_string_attr(SunMMIOCallAttrKey::kBarrierMaskKey);
    ICHECK(key.has_value()) << "barrier call requires barrier_mask_key attr";
    return *key;
  };
  auto ensure_i64 = [&](mlir::Value value,
                        const char *arg_name) -> mlir::Value {
    ICHECK(value) << arg_name << " is missing";
    mlir::Type ty = value.getType();
    mlir::Type i64_ty = ctx_.builder.getI64Type();
    if (ty == i64_ty) {
      return value;
    }
    if (ty.isIndex()) {
      return mlir::arith::IndexCastOp::create(ctx_.builder, type.Loc(), i64_ty,
                                              value)
          .getResult();
    }
    auto int_ty = mlir::dyn_cast<mlir::IntegerType>(ty);
    ICHECK(int_ty) << arg_name << " must be an integer or index value";
    unsigned width = int_ty.getWidth();
    ICHECK_NE(width, 64U) << arg_name << " has unsupported integer type";
    if (width < 64) {
      return mlir::arith::ExtUIOp::create(ctx_.builder, type.Loc(), i64_ty,
                                          value)
          .getResult();
    }
    return mlir::arith::TruncIOp::create(ctx_.builder, type.Loc(), i64_ty,
                                         value)
        .getResult();
  };
  auto require_bool_attr = [&](const char *key, const char *arg_name) -> bool {
    std::optional<bool> value = get_bool_attr(key);
    if (value.has_value()) {
      return *value;
    }
    LOG(FATAL) << arg_name << " is missing from attrs";
    TVM_FFI_UNREACHABLE();
  };
  auto require_odma_unit = [&]() -> mlir::suvm::Unit {
    std::optional<std::string> unit =
        get_string_attr(SunMMIOCallAttrKey::kUnit);
    ICHECK(unit.has_value()) << callee << " requires a resolved ODMA unit";
    if (*unit == "odma0") {
      return mlir::suvm::Unit::Odma0;
    }
    if (*unit == "odma1") {
      return mlir::suvm::Unit::Odma1;
    }
    LOG(FATAL) << callee << " has unsupported ODMA unit " << *unit;
    TVM_FFI_UNREACHABLE();
  };
  auto ensure_static_barrier_for_mask = [&](int64_t mask) -> mlir::Value {
    ICHECK_GE(mask, 0) << "barrier participant_mask must be non-negative";
    auto it = ctx_.static_barrier_by_mask.find(mask);
    if (it != ctx_.static_barrier_by_mask.end() && it->second) {
      return it->second;
    }
    mlir::IntegerAttr mask_attr = ctx_.builder.getI64IntegerAttr(mask);
    auto barrier_op = mlir::suvm::BarrierInitOp::create(
        ctx_.builder, type.MakeDebugLoc("barrier_init"), mlir::Value{},
        mask_attr, mlir::IntegerAttr{});
    ctx_.static_barrier_by_mask[mask] = barrier_op.getBarrier();
    return barrier_op.getBarrier();
  };
  auto lookup_static_barrier_for_mask = [&](int64_t mask) -> mlir::Value {
    auto it = ctx_.static_barrier_by_mask.find(mask);
    ICHECK(it != ctx_.static_barrier_by_mask.end() && it->second)
        << "tl.barrier_arrive_and_wait candidate_mask=" << mask
        << " has no corresponding tl.barrier_init.";
    return it->second;
  };
  auto ensure_dynamic_barrier_for_mask =
      [&](mlir::Value mask, const std::string &key) -> mlir::Value {
    mask = ensure_i64(mask, "tl.barrier_init mask");
    auto it = ctx_.barrier_by_mask.find(key);
    if (it != ctx_.barrier_by_mask.end() && it->second) {
      return it->second;
    }
    auto barrier_op = mlir::suvm::BarrierInitOp::create(
        ctx_.builder, type.MakeDebugLoc("barrier_init"), mask,
        mlir::IntegerAttr{}, mlir::IntegerAttr{});
    ctx_.barrier_by_mask[key] = barrier_op.getBarrier();
    return barrier_op.getBarrier();
  };
  auto emit_raw_barrier_arrive_and_wait = [&](mlir::Value barrier) {
    (void)mlir::suvm::BarrierArriveAndWaitOp::create(
        ctx_.builder, type.MakeDebugLoc("barrier_arrive_and_wait"), barrier);
  };
  auto emit_raw_candidate_barrier_wait =
      [&](mlir::Value dynamic_mask, const std::vector<int64_t> &candidates) {
        ICHECK(dynamic_mask) << "dynamic barrier mask is missing";
        ICHECK(!candidates.empty())
            << "dynamic barrier wait requires static candidate masks";
        dynamic_mask =
            ensure_i64(dynamic_mask, "tl.barrier_arrive_and_wait mask");

        std::function<void(size_t)> emit_case = [&](size_t index) {
          ICHECK_LT(index, candidates.size());
          int64_t candidate = candidates[index];
          mlir::Value cst = mlir::arith::ConstantIntOp::create(
                                ctx_.builder, type.Loc(), candidate, 64)
                                .getResult();
          mlir::Value is_match = mlir::arith::CmpIOp::create(
              ctx_.builder, type.Loc(), mlir::arith::CmpIPredicate::eq,
              dynamic_mask, cst);
          auto if_op =
              mlir::scf::IfOp::create(ctx_.builder, type.Loc(), is_match,
                                      /*withElseRegion=*/true);

          mlir::Block &then_block = if_op.getThenRegion().front();
          ctx_.builder.setInsertionPointToStart(&then_block);
          emit_raw_barrier_arrive_and_wait(
              lookup_static_barrier_for_mask(candidate));

          mlir::Block &else_block = if_op.getElseRegion().front();
          ctx_.builder.setInsertionPointToStart(&else_block);
          if (index + 1 < candidates.size()) {
            emit_case(index + 1);
          } else {
            mlir::LLVM::Trap::create(ctx_.builder, type.Loc());
          }

          ctx_.builder.setInsertionPointAfter(if_op);
        };

        emit_case(0);
      };
  auto emit_raw_planned_barrier_wait =
      [&](const std::string &barrier_key,
          const std::optional<int64_t> &participant_mask,
          const std::vector<int64_t> &candidates, mlir::Value dynamic_mask) {
        if (!candidates.empty()) {
          emit_raw_candidate_barrier_wait(dynamic_mask, candidates);
          return;
        }
        auto barrier_it = ctx_.barrier_by_mask.find(barrier_key);
        ICHECK(barrier_it != ctx_.barrier_by_mask.end() && barrier_it->second)
            << "planned multicast barrier participant_mask="
            << (participant_mask ? std::to_string(*participant_mask)
                                 : barrier_key)
            << " has no corresponding tl.barrier_init.";
        emit_raw_barrier_arrive_and_wait(barrier_it->second);
      };

  const auto link_units =
      SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::hlink) |
      SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::vlink);
  const auto tile_units =
      SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::vector) |
      SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::rsram);
  auto emit_sync = [&](SunmmioMlirContext::SyncUnitMask requested_units) {
    SunmmioMlirContext::SyncUnitMask units_mask =
        requested_units & ctx_.PendingSyncUnits();
    if (units_mask == SunmmioMlirContext::kNoSyncUnits) {
      return;
    }
    // The TIR marker only identifies a candidate. A device library call can
    // leave the same units pending on just one incoming path. SUVM can repair
    // waits for ordinary tile accesses, but needs that completion explicitly.
    bool delegated = callee == "tl.sunmmio_sync" && !close_mcast &&
                     get_bool_attr(tl::kSunmmioTileWait).value_or(false) &&
                     units_mask == tile_units;
    if (delegated) {
      for (const auto &[operation, pending] :
           ctx_.pending_sync_state.operations) {
        if ((pending & units_mask) &&
            !mlir::isa<mlir::suvm::TileLoadOp, mlir::suvm::TileStoreOp>(
                operation)) {
          delegated = false;
          break;
        }
      }
    }
    if (!delegated) {
      const auto units = SunmmioMlirContext::ToSyncUnits(units_mask);
      mlir::suvm::SyncOp::create(
          ctx_.builder, type.MakeDebugLoc("sunmmio_sync"),
          mlir::suvm::SyncUnitsAttr::get(&ctx_.mlir_ctx, units));
    }
    ctx_.CompletePendingSyncUnits(units_mask);
  };

  auto drain_pending_before_barrier =
      [&](SunmmioMlirContext::SyncUnitMask shared_link =
              SunmmioMlirContext::kNoSyncUnits,
          SunmmioMlirContext::SyncUnitMask deferred_units =
              SunmmioMlirContext::kNoSyncUnits) {
        emit_sync(ctx_.PendingSyncUnits() & ~deferred_units);
        ctx_.CloseCompletedMcastEpochs(
            link_units & ~shared_link,
            type.MakeDebugLoc("multicast_post_barrier"));
        ICHECK_EQ(ctx_.PendingSyncUnits() & ~deferred_units,
                  SunmmioMlirContext::kNoSyncUnits)
            << "barrier reached with pending asynchronous operations";
      };

  auto odma_sync_unit = [&](mlir::suvm::Unit unit) {
    ICHECK(unit == mlir::suvm::Unit::Odma0 || unit == mlir::suvm::Unit::Odma1);
    return SunmmioMlirContext::ToSyncUnitMask(
        unit == mlir::suvm::Unit::Odma0 ? mlir::suvm::SyncUnits::odma0
                                        : mlir::suvm::SyncUnits::odma1);
  };

  auto complete_mcast_using_odma =
      [&](SunmmioMlirContext::SyncUnitMask sending_odma) {
        SunmmioMlirContext::SyncUnitMask links =
            SunmmioMlirContext::kNoSyncUnits;
        for (const auto *epoch :
             {&ctx_.pending_hlink_epoch, &ctx_.pending_vlink_epoch}) {
          if (epoch->has_value() &&
              (epoch->value().sending_odma & sending_odma) != 0) {
            links |= epoch->value().link;
          }
        }
        emit_sync(links);
        ctx_.CloseCompletedMcastEpochs(
            links, type.MakeDebugLoc("multicast_post_barrier"));
      };

  if (callee == "tl.barrier_init") {
    std::string barrier_key = parse_barrier_mask_key();
    int64_t participant_mask = parse_participant_mask();
    std::vector<int64_t> candidates = parse_candidate_masks();
    mlir::Value result_barrier;
    if (participant_mask >= 0) {
      result_barrier = ensure_static_barrier_for_mask(participant_mask);
      ctx_.barrier_by_mask[barrier_key] = result_barrier;
    } else if (!candidates.empty()) {
      for (int64_t mask : candidates) {
        (void)ensure_static_barrier_for_mask(mask);
      }
    } else {
      ICHECK_EQ(operands.size(), 1U)
          << "tl.barrier_init dynamic mask expects one mask operand";
      mlir::Value dynamic_mask = ctx_.LookupMLIRValue(operands[0].value);
      if (!dynamic_mask) {
        dynamic_mask =
            type.ResolveValue(operands[0], ctx_.builder.getI64Type());
      }
      result_barrier =
          ensure_dynamic_barrier_for_mask(dynamic_mask, barrier_key);
    }
    if (!result_name.empty() && result_barrier) {
      ctx_.BindMLIRValue(result_name, result_barrier);
    }
    return SunMMIOValue{ret_dtype, result_name, ret_type};
  } else if (callee == "tl.barrier_arrive_and_wait") {
    std::string barrier_key = parse_barrier_mask_key();
    std::optional<int64_t> participant_mask =
        get_int_attr(SunMMIOCallAttrKey::kParticipantMask);
    std::vector<int64_t> candidates = parse_candidate_masks();
    if (!candidates.empty()) {
      ICHECK_EQ(operands.size(), 1U)
          << "tl.barrier_arrive_and_wait candidate fallback expects one mask "
             "operand";
      mlir::Value dynamic_mask = ctx_.LookupMLIRValue(operands[0].value);
      if (!dynamic_mask) {
        dynamic_mask =
            type.ResolveValue(operands[0], ctx_.builder.getI64Type());
      }
      drain_pending_before_barrier();
      emit_raw_candidate_barrier_wait(dynamic_mask, candidates);
    } else {
      auto barrier_it = ctx_.barrier_by_mask.find(barrier_key);
      ICHECK(barrier_it != ctx_.barrier_by_mask.end() && barrier_it->second)
          << "tl.barrier_arrive_and_wait participant_mask="
          << (participant_mask ? std::to_string(*participant_mask)
                               : barrier_key)
          << " has no corresponding tl.barrier_init.";
      drain_pending_before_barrier();
      emit_raw_barrier_arrive_and_wait(barrier_it->second);
    }
    return SunMMIOValue{ret_dtype, result_name, ret_type};
  } else if (callee == "tl.sunmmio_sync") {
    int64_t mask = get_int_attr(SunMMIOCallAttrKey::kSyncUnits).value_or(0);
    SunmmioMlirContext::SyncUnitMask units_mask =
        SunmmioMlirContext::MapSyncUnits(mask);
    ICHECK_NE(units_mask, SunmmioMlirContext::kNoSyncUnits)
        << "tl.sunmmio_sync requires at least one hardware unit";
    if (close_mcast) {
      ICHECK_EQ(ctx_.PendingSyncUnits(), units_mask)
          << "planned multicast completion does not match pending operations";
      drain_pending_before_barrier();
    } else {
      emit_sync(units_mask);
    }
    return SunMMIOValue{ret_dtype, result_name, ret_type};
  } else if (callee.rfind("tl.device_lib.", 0) == 0) {
    // Check the actual emitted view shapes, after layout/rank adaptation.
    // topk's implementation loops over input rows and ignores output rows.
    auto input_type = mlir::cast<mlir::suvm::TileViewType>(
        ctx_.LookupValue(operands[0], "device_lib_input").getType());
    bool topk = callee == "tl.device_lib.topk";
    for (size_t i = 1; i < (topk ? 3U : 2U); ++i) {
      auto output_type = mlir::cast<mlir::suvm::TileViewType>(
          ctx_.LookupValue(operands[i], "device_lib_output").getType());
      ICHECK_EQ(input_type.getShape()[0], output_type.getShape()[0])
          << "Device library input/output view row counts must match";
      if (!topk)
        ICHECK(input_type.getShape() == output_type.getShape())
            << "Device library unary input/output view shapes must match";
    }
    mlir::OperationState state(type.MakeDebugLoc("device_lib"),
                               "suvm.device_lib." + callee.substr(14));
    for (const auto &operand : operands)
      state.addOperands(ctx_.LookupValue(operand, "device_lib_operand"));
    auto *operation = ctx_.builder.create(state);
    ICHECK(mlir::succeeded(mlir::verify(operation)))
        << "Invalid device library call: " << callee;
    ctx_.AddPendingSyncOperation(
        operation,
        SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::vector) |
            SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::rsram));
    return SunMMIOValue{ret_dtype, result_name, ret_type};
  } else if (callee == "tl.dma_copy") {
    ICHECK_GE(operands.size(), 2)
        << "tl.dma_copy expects src and dst tile views";

    mlir::Value src = ctx_.LookupMLIRValue(operands[0].value);
    ICHECK(src) << "Missing MLIR source tile view for tl.dma_copy `"
                << operands[0].value << "`";
    auto src_ty = mlir::dyn_cast<mlir::suvm::TileViewType>(src.getType());
    ICHECK(src_ty) << "tl.dma_copy expects source to be a suvm.tile_view";

    mlir::Value dst = ctx_.LookupMLIRValue(operands[1].value);
    ICHECK(dst) << "Missing MLIR destination tile view for tl.dma_copy `"
                << operands[1].value << "`";
    auto dst_ty = mlir::dyn_cast<mlir::suvm::TileViewType>(dst.getType());
    ICHECK(dst_ty) << "tl.dma_copy expects destination to be a suvm.tile_view";

    mlir::suvm::Unit unit = require_odma_unit();
    complete_mcast_using_odma(odma_sync_unit(unit));
    auto copy_op = mlir::suvm::CopyAsyncOp::create(
        ctx_.builder, type.MakeDebugLoc("dma_copy"), src, dst, unit);
    VerifyAsyncOp(copy_op, "tl.dma_copy");
    ctx_.AddPendingSyncOperation(
        copy_op.getOperation(), SunmmioMlirContext::ToSyncUnitMask(
                                    copy_op.getUnit() == mlir::suvm::Unit::Odma0
                                        ? mlir::suvm::SyncUnits::odma0
                                        : mlir::suvm::SyncUnits::odma1));

    return SunMMIOValue{ret_dtype, result_name, ret_type};
  } else if (callee == "tl.sunmmio_layout_transform") {
    ICHECK_GE(operands.size(), 2)
        << "tl.sunmmio_layout_transform expects src and dst tile views";

    mlir::Value src = ctx_.LookupMLIRValue(operands[0].value);
    ICHECK(src)
        << "Missing MLIR source tile view for tl.sunmmio_layout_transform `"
        << operands[0].value << "`";
    auto src_ty = mlir::dyn_cast<mlir::suvm::TileViewType>(src.getType());
    ICHECK(src_ty)
        << "tl.sunmmio_layout_transform expects source to be a suvm.tile_view";

    mlir::Value dst = ctx_.LookupMLIRValue(operands[1].value);
    ICHECK(dst) << "Missing MLIR destination tile view for "
                   "tl.sunmmio_layout_transform `"
                << operands[1].value << "`";
    auto dst_ty = mlir::dyn_cast<mlir::suvm::TileViewType>(dst.getType());
    ICHECK(dst_ty) << "tl.sunmmio_layout_transform expects destination to be a "
                      "suvm.tile_view";

    mlir::suvm::Unit unit = require_odma_unit();
    complete_mcast_using_odma(odma_sync_unit(unit));
    auto transform_op = mlir::suvm::TransformAsyncOp::create(
        ctx_.builder, type.MakeDebugLoc("sunmmio_layout_transform"), src, dst,
        mlir::suvm::PadModeAttr{}, unit);
    VerifyAsyncOp(transform_op, "tl.sunmmio_layout_transform");
    ctx_.AddPendingSyncOperation(
        transform_op.getOperation(),
        SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::odma1));

    return SunMMIOValue{ret_dtype, result_name, ret_type};
  } else if (callee == "tl.sunmmio_transpose") {
    ICHECK_GE(operands.size(), 2)
        << "tl.sunmmio_transpose expects src and dst tile views";

    mlir::Value src = ctx_.LookupMLIRValue(operands[0].value);
    ICHECK(src) << "Missing MLIR source tile view for tl.sunmmio_transpose `"
                << operands[0].value << "`";
    auto src_ty = mlir::dyn_cast<mlir::suvm::TileViewType>(src.getType());
    ICHECK(src_ty)
        << "tl.sunmmio_transpose expects source to be a suvm.tile_view";

    mlir::Value dst = ctx_.LookupMLIRValue(operands[1].value);
    ICHECK(dst)
        << "Missing MLIR destination tile view for tl.sunmmio_transpose `"
        << operands[1].value << "`";
    auto dst_ty = mlir::dyn_cast<mlir::suvm::TileViewType>(dst.getType());
    ICHECK(dst_ty)
        << "tl.sunmmio_transpose expects destination to be a suvm.tile_view";

    mlir::suvm::Unit unit = require_odma_unit();
    complete_mcast_using_odma(odma_sync_unit(unit));
    auto transpose_op = mlir::suvm::TransposeAsyncOp::create(
        ctx_.builder, type.MakeDebugLoc("sunmmio_transpose"), src, dst, unit);
    VerifyAsyncOp(transpose_op, "tl.sunmmio_transpose");
    ctx_.AddPendingSyncOperation(
        transpose_op.getOperation(),
        SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::odma1));

    return SunMMIOValue{ret_dtype, result_name, ret_type};
  } else if (callee == "tl.broadcast_") {
    bool has_lane_mask =
        get_bool_attr(SunMMIOCallAttrKey::kHasLaneMask).value_or(false);
    bool has_dynamic_participant =
        get_bool_attr(SunMMIOCallAttrKey::kHasDynamicParticipantMask)
            .value_or(false);
    size_t expected_operands = 4U + static_cast<size_t>(has_lane_mask) +
                               static_cast<size_t>(has_dynamic_participant);
    ICHECK_EQ(operands.size(), expected_operands)
        << "tl.broadcast_ has inconsistent lane/participant-mask operands";

    mlir::Value src = ctx_.LookupMLIRValue(operands[0].value);
    ICHECK(src) << "Missing MLIR source tile view for tl.broadcast_ `"
                << operands[0].value << "`";
    auto src_ty = mlir::dyn_cast<mlir::suvm::TileViewType>(src.getType());
    ICHECK(src_ty) << "tl.broadcast_ expects source to be a suvm.tile_view";

    mlir::Value dst = ctx_.LookupMLIRValue(operands[1].value);
    ICHECK(dst) << "Missing MLIR destination tile view for tl.broadcast_ `"
                << operands[1].value << "`";
    auto dst_ty = mlir::dyn_cast<mlir::suvm::TileViewType>(dst.getType());
    ICHECK(dst_ty)
        << "tl.broadcast_ expects destination to be a suvm.tile_view";

    mlir::Value send_mask = ctx_.LookupMLIRValue(operands[2].value);
    if (!send_mask) {
      send_mask = type.ResolveValue(operands[2], ctx_.builder.getI64Type());
    }
    send_mask = ensure_i64(send_mask, "tl.broadcast_ send_mask");

    mlir::Value recv_mask = ctx_.LookupMLIRValue(operands[3].value);
    if (!recv_mask) {
      recv_mask = type.ResolveValue(operands[3], ctx_.builder.getI64Type());
    }
    recv_mask = ensure_i64(recv_mask, "tl.broadcast_ recv_mask");

    mlir::Value lane_mask;
    size_t next_operand = 4;
    if (has_lane_mask) {
      lane_mask = ctx_.LookupMLIRValue(operands[next_operand].value);
      if (!lane_mask) {
        lane_mask = type.ResolveValue(operands[next_operand],
                                      ctx_.builder.getI64Type());
      }
      lane_mask = ensure_i64(lane_mask, "tl.broadcast_ lane_mask");
      ++next_operand;
    }

    mlir::Value dynamic_participant_mask;
    if (has_dynamic_participant) {
      dynamic_participant_mask =
          ctx_.LookupMLIRValue(operands[next_operand].value);
      if (!dynamic_participant_mask) {
        dynamic_participant_mask = type.ResolveValue(operands[next_operand],
                                                     ctx_.builder.getI64Type());
      }
      dynamic_participant_mask = ensure_i64(dynamic_participant_mask,
                                            "tl.broadcast_ participant_mask");
    }

    std::string direction_name =
        get_string_attr(SunMMIOCallAttrKey::kDirection).value_or("");
    ICHECK(direction_name == "row" || direction_name == "col")
        << "tl.broadcast_ direction must be encoded as row or col";
    auto direction = direction_name == "row" ? mlir::suvm::McastDirection::row
                                             : mlir::suvm::McastDirection::col;

    std::string barrier_key = parse_barrier_mask_key();
    std::optional<int64_t> participant_mask =
        get_int_attr(SunMMIOCallAttrKey::kParticipantMask);
    std::vector<int64_t> candidates = parse_candidate_masks();

    mlir::suvm::Unit sending_unit = require_odma_unit();
    SunmmioMlirContext::SyncUnitMask sending_odma =
        odma_sync_unit(sending_unit);
    mlir::suvm::SyncUnits link = direction == mlir::suvm::McastDirection::row
                                     ? mlir::suvm::SyncUnits::hlink
                                     : mlir::suvm::SyncUnits::vlink;
    SunmmioMlirContext::SyncUnitMask link_mask =
        SunmmioMlirContext::ToSyncUnitMask(link);
    auto direction_attr =
        mlir::suvm::McastDirectionAttr::get(&ctx_.mlir_ctx, direction);
    auto unit_attr = mlir::suvm::UnitAttr::get(&ctx_.mlir_ctx, sending_unit);
    auto create_config = [&](mlir::UnitAttr pinned) {
      return mlir::suvm::MulticastConfigOp::create(
          ctx_.builder, type.MakeDebugLoc("broadcast_config"), src, dst,
          send_mask, recv_mask, lane_mask, direction_attr, unit_attr, pinned);
    };

    if (get_bool_attr(SunMMIOCallAttrKey::kPutBroadcast).value_or(false)) {
      ctx_.SubmitPreparedMcasts(type.MakeDebugLoc("broadcast_submit"));
      drain_pending_before_barrier();
      mlir::scf::IfOp if_op;
      if (participant_mask) {
        auto loc = type.Loc();
        auto core = mlir::suvm::GetCoreIdOp::create(ctx_.builder, loc,
                                                    ctx_.builder.getI64Type());
        auto one = mlir::arith::ConstantIntOp::create(ctx_.builder, loc, 1, 64);
        auto core_bit =
            mlir::arith::ShLIOp::create(ctx_.builder, loc, one, core);
        auto mask = mlir::arith::ConstantIntOp::create(ctx_.builder, loc,
                                                       *participant_mask, 64);
        auto member_bit =
            mlir::arith::AndIOp::create(ctx_.builder, loc, core_bit, mask);
        auto member = mlir::arith::CmpIOp::create(
            ctx_.builder, loc, mlir::arith::CmpIPredicate::eq, member_bit,
            core_bit);
        if_op = mlir::scf::IfOp::create(ctx_.builder, loc, member,
                                        /*withElseRegion=*/false);
        ctx_.builder.setInsertionPointToStart(&if_op.getThenRegion().front());
      }
      emit_raw_planned_barrier_wait(barrier_key, participant_mask, candidates,
                                    dynamic_participant_mask);
      auto config_op = create_config(ctx_.builder.getUnitAttr());
      emit_raw_planned_barrier_wait(barrier_key, participant_mask, candidates,
                                    dynamic_participant_mask);
      ctx_.AddPreparedMcast(config_op.getConfig(),
                            {link_mask, sending_odma, false, barrier_key,
                             participant_mask, candidates,
                             dynamic_participant_mask});
      ctx_.SubmitPreparedMcasts(type.MakeDebugLoc("broadcast_submit"));
      emit_sync(link_mask);
      ctx_.CloseCompletedMcastEpochs(
          link_mask, type.MakeDebugLoc("multicast_post_barrier"));
      if (if_op) {
        ctx_.builder.setInsertionPointAfter(if_op);
      }
      return SunMMIOValue{ret_dtype, result_name, ret_type};
    }

    if ((ctx_.PreparedMcastLinks() & link_mask) != 0 ||
        (ctx_.PreparedMcastOdmas() & sending_odma) != 0) {
      SunmmioMlirContext::SyncUnitMask prepared_links =
          ctx_.PreparedMcastLinks();
      ctx_.SubmitPreparedMcasts(type.MakeDebugLoc("broadcast_submit"));
      emit_sync(prepared_links);
      ctx_.CloseCompletedMcastEpochs(
          prepared_links, type.MakeDebugLoc("multicast_post_barrier"));
    }
    bool uses_hlink = direction == mlir::suvm::McastDirection::row;
    auto &previous =
        uses_hlink ? ctx_.pending_hlink_epoch : ctx_.pending_vlink_epoch;
    const auto &other =
        uses_hlink ? ctx_.pending_vlink_epoch : ctx_.pending_hlink_epoch;
    auto planned_other_link =
        get_int_attr(SunMMIOCallAttrKey::kSharedMcastBarrier);
    bool share_barrier =
        planned_other_link && ctx_.prepared_mcast_epochs.empty() && previous &&
        previous->link_complete && previous->sending_odma == sending_odma &&
        previous->barrier_key == barrier_key &&
        previous->participant_mask == participant_mask &&
        previous->candidate_masks == candidates &&
        (!other ||
         (!other->link_complete && other->sending_odma != sending_odma)) &&
        SunmmioMlirContext::MapSyncUnits(*planned_other_link) ==
            (other ? other->link : SunmmioMlirContext::kNoSyncUnits);
    if (!share_barrier) {
      complete_mcast_using_odma(sending_odma);
    }
    emit_sync(sending_odma);
    auto config_op = create_config(mlir::UnitAttr{});
    // The previous transfer has released its configuration slot. Its peers
    // will rendezvous at the new pre-barrier after configuring this transfer.
    // Keep only the local work that TIR proved independent of this broadcast.
    int64_t deferred =
        get_int_attr(SunMMIOCallAttrKey::kMcastDeferredSync).value_or(0);
    constexpr int64_t local_units =
        tl::kSunmmioSyncOdma0 | tl::kSunmmioSyncOdma1 | tl::kSunmmioSyncTc;
    ICHECK_EQ(deferred & ~local_units, 0)
        << "only local TC and ODMA waits can be deferred past a multicast";
    drain_pending_before_barrier(
        share_barrier ? link_mask : SunmmioMlirContext::kNoSyncUnits,
        SunmmioMlirContext::MapSyncUnits(deferred));
    // A barrier that also closes a previous round must stay in place.
    bool batch = get_bool_attr(tl::kSunmmioBatchBarrier).value_or(false) &&
                 !share_barrier;
    if (!batch)
      emit_raw_planned_barrier_wait(barrier_key, participant_mask, candidates,
                                    dynamic_participant_mask);
    if (share_barrier) {
      previous.reset();
    }
    SunmmioMlirContext::PendingMcastEpoch epoch{link_mask,
                                                sending_odma,
                                                false,
                                                barrier_key,
                                                participant_mask,
                                                candidates,
                                                dynamic_participant_mask};
    epoch.batch_barrier = batch;
    ctx_.AddPreparedMcast(config_op.getConfig(), std::move(epoch));
    if (get_bool_attr(SunMMIOCallAttrKey::kMcastBatchEnd).value_or(true)) {
      ctx_.SubmitPreparedMcasts(type.MakeDebugLoc("broadcast_submit"));
    }

    return SunMMIOValue{ret_dtype, result_name, ret_type};
  } else if (callee == "tl.mma_sunmmio") {
    ICHECK(operands.size() == 4 || operands.size() == 5)
        << "tl.mma_sunmmio expects activation, weight, store, accumulate, "
           "and an optional separate accumulator load";

    mlir::Value a = ctx_.LookupMLIRValue(operands[0].value);
    ICHECK(a) << "Missing MLIR activation tile view for tl.mma_sunmmio `"
              << operands[0].value << "`";
    auto a_ty = mlir::dyn_cast<mlir::suvm::TileViewType>(a.getType());
    ICHECK(a_ty) << "tl.mma_sunmmio expects activation to be a suvm.tile_view";

    mlir::Value w = ctx_.LookupMLIRValue(operands[1].value);
    ICHECK(w) << "Missing MLIR weight tile view for tl.mma_sunmmio `"
              << operands[1].value << "`";
    auto w_ty = mlir::dyn_cast<mlir::suvm::TileViewType>(w.getType());
    ICHECK(w_ty) << "tl.mma_sunmmio expects weight to be a suvm.tile_view";

    mlir::Value store = ctx_.LookupMLIRValue(operands[2].value);
    ICHECK(store) << "Missing MLIR store tile view for tl.mma_sunmmio `"
                  << operands[2].value << "`";
    ICHECK(mlir::isa<mlir::suvm::TileViewType>(store.getType()))
        << "tl.mma_sunmmio expects the store to be a suvm.tile_view";

    mlir::Value load = store;
    if (operands.size() == 5) {
      load = ctx_.LookupMLIRValue(operands[4].value);
      ICHECK(load) << "Missing MLIR accumulator load tile view for "
                      "tl.mma_sunmmio `"
                   << operands[4].value << "`";
      ICHECK(mlir::isa<mlir::suvm::TileViewType>(load.getType()))
          << "tl.mma_sunmmio expects the accumulator load to be a "
             "suvm.tile_view";
    }

    mlir::Value accumulate = ctx_.LookupMLIRValue(operands[3].value);
    ICHECK(accumulate)
        << "Missing MLIR accumulate condition for tl.mma_sunmmio `"
        << operands[3].value << "`";
    accumulate = type.EnsureI1(accumulate);

    bool trans_a =
        require_bool_attr(SunMMIOCallAttrKey::kTransA, "tl.mma_sunmmio transA");
    ICHECK(!trans_a)
        << "tl.mma_sunmmio lowering to suvm.tc.mma does not support transA";
    bool trans_b =
        require_bool_attr(SunMMIOCallAttrKey::kTransB, "tl.mma_sunmmio transB");
    mlir::UnitAttr trans_attr =
        trans_b ? ctx_.builder.getUnitAttr() : mlir::UnitAttr();
    auto mma_op = mlir::suvm::TcMmaOp::create(
        ctx_.builder, type.MakeDebugLoc("mma_sunmmio"), store, a, w, load,
        accumulate, trans_attr);
    VerifyAsyncOp(mma_op, "tl.mma_sunmmio");
    ctx_.AddPendingSyncOperation(
        mma_op.getOperation(),
        SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::tc));

    return SunMMIOValue{ret_dtype, result_name, ret_type};
  } else if (callee == "tir.ret") {
    ICHECK_EQ(operands.size(), 1) << "tir.ret expects one operand";

    const SunMMIOValue &ret = operands[0];
    bool is_zero = ret.value == "0";
    if (!is_zero) {
      mlir::Value ret_value = ctx_.LookupMLIRValue(ret.value);
      if (ret_value) {
        if (auto const_op =
                ret_value.getDefiningOp<mlir::arith::ConstantOp>()) {
          if (auto int_attr =
                  mlir::dyn_cast<mlir::IntegerAttr>(const_op.getValue())) {
            is_zero = int_attr.getInt() == 0;
          }
        }
      }
    }

    ICHECK(is_zero) << "SunMMIO device kernel only supports T.ret(0); got "
                    << ret.value;
    return SunMMIOValue{
        DataType::Void(), "",
        SunMMIOType{SunMMIOType::Kind::kUnknown, DataType::Void(), 1, {}}};
  } else {
    LOG(FATAL) << "Unsupported SunMMIO call lowering for `" << callee
               << "` (category=" << category << ", operands=" << operands.size()
               << ")";
    TVM_FFI_UNREACHABLE();
  }
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def(
      "tl.sunmmio.InferMXFieldDescriptors",
      [](Target target, tir::Buffer parent, tl::Layout layout) {
        // Query the dialect's type inference in an isolated, non-executable
        // module.
        (void)tl::GetSunmmioTileProcessorConfig(target);
        SunmmioMlirContext ctx;
        SunmmioMlirFunction function(ctx);
        function.BeginModule();
        SunMMIOType type;
        type.kind = SunMMIOType::Kind::kMemTensor;
        type.dtype = parent->dtype;
        type.shape.assign(parent->shape.begin(), parent->shape.end());
        type.memory_scope = "shared.rsram";
        const auto *cute = layout.as<tl::CuteLayoutNode>();
        ICHECK(cute) << "MX view requires a concrete CuteLayout";
        auto hs = cute->GetModeShape();
        auto st = cute->GetModeStride();
        arith::Analyzer analyzer;
        for (const auto &values : {hs, st}) {
          for (const PrimExpr &value : values) {
            ICHECK(analyzer.Simplify(value).as<IntImmNode>())
                << "MX view requires a fully static parent layout";
          }
        }
        type.layout_hshape.assign(hs.begin(), hs.end());
        type.layout_hstride.assign(st.begin(), st.end());
        for (auto level : cute->GetDimLevels())
          type.layout_dim_levels.push_back(level.IntValue());
        SunmmioMlirType types(ctx);
        mlir::OperationState state(types.Loc(), "suvm.alloc");
        state.addTypes(types.MapType(type));
        mlir::Value source = ctx.builder.create(state)->getResult(0);
        mlir::SmallVector<mlir::Type, 2> results;
        ICHECK(mlir::succeeded(mlir::suvm::UnpackOp::inferReturnTypes(
            &ctx.mlir_ctx, types.Loc(), mlir::ValueRange{source},
            mlir::DictionaryAttr(), mlir::PropertyRef(), mlir::RegionRange(),
            results)))
            << "Cannot infer MX view fields from the parent layout";
        ffi::Array<ffi::Map<ffi::String, ObjectRef>> descriptors;
        for (int index : {1, 0}) {
          auto field = mlir::cast<mlir::suvm::MemTensorType>(results[index]);
          auto ints = [](llvm::ArrayRef<int64_t> values) {
            ffi::Array<PrimExpr> out;
            for (int64_t v : values)
              out.push_back(IntImm(DataType::Int(32), v));
            return out;
          };
          auto shape = ints(field.getShape());
          auto fl = field.getLayout();
          ffi::Array<Integer> levels;
          for (auto level : fl.getDimLevels())
            levels.push_back(Integer(level));
          tl::CuteLayout field_layout(shape, ints(fl.getFlattenedHShape()),
                                      ints(fl.getFlattenedHStride()), levels);
          descriptors.push_back(
              {{"shape", shape},
               {"layout", field_layout},
               {"byte_offset", Integer(field.getByteOffset())}});
        }
        return descriptors;
      });
}

} // namespace codegen
} // namespace tvm
