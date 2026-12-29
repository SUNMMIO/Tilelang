#include "sunmmio_mlir_tile_op.h"
#include "npuir/Dialect/SUVM/IR/Dialect.h"
#include "npuir/SDK/DeviceQuery.h"
#include "sunmmio_mlir_expr.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "npuir/Dialect/SUVM/IR/Ops.h"
#include "tvm/runtime/logging.h"

namespace tvm {
namespace codegen {

namespace {

mlir::Location MapMlirLoc(SunmmioMlirContext &ctx) {
  return SunmmioMlirType(ctx).Loc();
}

mlir::Type MapMlirType(SunmmioMlirContext &ctx, const SunMMIOType &type) {
  return SunmmioMlirType(ctx).MapType(type);
}

void BindRequiredResult(SunmmioMlirContext &ctx, const std::string &result_name,
                        mlir::Value value, llvm::StringRef op_name) {
  ICHECK(!result_name.empty()) << op_name.str() << " expects a named result";
  ctx.CompleteConsumedTileLoads(value.getDefiningOp());
  ctx.BindMLIRValue(result_name, value);
}

mlir::Value GetTileCastOp(SunmmioMlirContext &ctx, mlir::Value src_value,
                          DataType src_dtype, const SunMMIOType &dst_type) {
  mlir::Location loc = MapMlirLoc(ctx);
  mlir::Type dst_mlir_type = MapMlirType(ctx, dst_type);
  auto tile_type = mlir::dyn_cast<mlir::suvm::TileType>(dst_mlir_type);
  ICHECK(tile_type) << "Expected SUVM tile type for tile.cast result";
  auto src_tile_type = mlir::cast<mlir::suvm::TileType>(src_value.getType());
  // Signless storage does not carry the numeric source signedness. Use
  // the expression type for the two supported unsigned float conversions.
  if ((src_dtype == DataType::UInt(32) && tile_type.getElementType().isF32()) ||
      (src_dtype == DataType::UInt(16) &&
       tile_type.getElementType().isBF16())) {
    auto unsigned_type = mlir::suvm::TileType::get(
        src_tile_type.getShape(),
        mlir::IntegerType::get(&ctx.mlir_ctx, src_dtype.bits(),
                               mlir::IntegerType::Unsigned));
    src_value = mlir::suvm::TileBitCastOp::create(ctx.builder, loc,
                                                  unsigned_type, src_value)
                    .getResult();
  }
  if (src_tile_type.getElementType().isF32() &&
      tile_type.getElementType().isInteger(32)) {
    // TIR floating-to-integer casts truncate toward zero.
    auto truncated = mlir::suvm::TileTruncOp::create(
        ctx.builder, loc, src_tile_type, src_value, mlir::Value(),
        mlir::Value());
    ctx.CompleteConsumedTileLoads(truncated.getOperation());
    src_value = truncated.getResult();
    if (dst_type.dtype.is_uint()) {
      // Select unsigned conversion while keeping signless storage types.
      auto unsigned_type = mlir::suvm::TileType::get(
          tile_type.getShape(),
          mlir::IntegerType::get(&ctx.mlir_ctx, 32,
                                 mlir::IntegerType::Unsigned));
      auto converted = mlir::suvm::TileCastOp::create(ctx.builder, loc,
                                                      unsigned_type, src_value);
      return mlir::suvm::TileBitCastOp::create(ctx.builder, loc, tile_type,
                                               converted.getResult())
          .getResult();
    }
  }
  return mlir::suvm::TileCastOp::create(ctx.builder, loc, tile_type, src_value)
      .getResult();
}

llvm::SmallVector<int64_t, 4> StaticShapeVector(const SunMMIOType &type,
                                                llvm::StringRef op_name) {
  llvm::SmallVector<int64_t, 4> shape;
  shape.reserve(type.shape.size());
  for (const PrimExpr &dim : type.shape) {
    const auto *imm = dim.as<IntImmNode>();
    ICHECK(imm) << op_name.str() << " expects static tile shape";
    shape.push_back(static_cast<int64_t>(imm->value));
  }
  return shape;
}

struct MixedIndexList {
  llvm::SmallVector<mlir::Value, 4> dynamic_values;
  llvm::SmallVector<int64_t, 4> static_values;
};

MixedIndexList BuildMixedIndexList(SunmmioMlirContext &ctx,
                                   llvm::ArrayRef<SunMMIOValue> values) {
  MixedIndexList result;
  result.static_values.reserve(values.size());
  SunmmioMlirType type(ctx);
  for (const SunMMIOValue &value : values) {
    mlir::Value mlir_value =
        value.value.empty() ? mlir::Value() : ctx.LookupMLIRValue(value.value);
    if (!mlir_value) {
      mlir_value = type.ResolveValue(value, ctx.builder.getIndexType());
    }
    mlir_value = type.EnsureIndex(mlir_value);
    if (auto cst = mlir::getConstantIntValue(mlir_value)) {
      result.static_values.push_back(*cst);
    } else {
      result.static_values.push_back(mlir::ShapedType::kDynamic);
      result.dynamic_values.push_back(mlir_value);
    }
  }
  return result;
}

mlir::suvm::VCmpFPredicate GetTileCmpFloatPredicate(CompareOp op) {
  switch (op) {
  case CompareOp::kEQ:
    return mlir::suvm::VCmpFPredicate::eq;
  case CompareOp::kNE:
    return mlir::suvm::VCmpFPredicate::ne;
  case CompareOp::kLT:
    return mlir::suvm::VCmpFPredicate::lt;
  case CompareOp::kLE:
    return mlir::suvm::VCmpFPredicate::le;
  case CompareOp::kGT:
    return mlir::suvm::VCmpFPredicate::gt;
  case CompareOp::kGE:
    return mlir::suvm::VCmpFPredicate::ge;
  }
  LOG(FATAL) << "Unsupported tile float compare op";
  throw;
}

mlir::suvm::VCmpIPredicate GetTileCmpIntegerPredicate(CompareOp op,
                                                      CompareDomain domain) {
  if (op == CompareOp::kEQ) {
    return mlir::suvm::VCmpIPredicate::eq;
  }
  if (op == CompareOp::kNE) {
    return mlir::suvm::VCmpIPredicate::ne;
  }
  if (domain == CompareDomain::kUnsignedInt) {
    switch (op) {
    case CompareOp::kLT:
      return mlir::suvm::VCmpIPredicate::ult;
    case CompareOp::kLE:
      return mlir::suvm::VCmpIPredicate::ule;
    case CompareOp::kGT:
      return mlir::suvm::VCmpIPredicate::ugt;
    case CompareOp::kGE:
      return mlir::suvm::VCmpIPredicate::uge;
    default:
      break;
    }
  }
  switch (op) {
  case CompareOp::kLT:
    return mlir::suvm::VCmpIPredicate::slt;
  case CompareOp::kLE:
    return mlir::suvm::VCmpIPredicate::sle;
  case CompareOp::kGT:
    return mlir::suvm::VCmpIPredicate::sgt;
  case CompareOp::kGE:
    return mlir::suvm::VCmpIPredicate::sge;
  default:
    break;
  }
  LOG(FATAL) << "Unsupported tile integer compare op";
  throw;
}

} // namespace

SunmmioMlirTileOp::SunmmioMlirTileOp(SunmmioMlirContext &ctx)
    : ctx_(ctx), type_(ctx) {}

SunMMIOValue SunmmioMlirTileOp::GetPartitionedTileView(
    const std::string &result_name, const SunMMIOValue &memtensor,
    const std::vector<SunMMIOValue> &indices,
    const std::vector<int64_t> &tiled_dims, const SunMMIOType &view_type,
    DataType dtype) {
  bool can_emit_real_view = view_type.shape.size() == tiled_dims.size() &&
                            view_type.shape.size() <= 2 &&
                            memtensor.type.shape.size() >= tiled_dims.size();
  if (!can_emit_real_view) {
    LOG(FATAL) << "Unsupported SunMMIO tile_view rank adaptation: view_rank="
               << view_type.shape.size() << ", tiled_dims=" << tiled_dims.size()
               << ", memtensor_rank=" << memtensor.type.shape.size();
    TVM_FFI_UNREACHABLE();
  }

  mlir::Type result_type = MapMlirType(ctx_, view_type);
  mlir::Value memtensor_value =
      ctx_.LookupValue(memtensor, "missing_memtensor");
  mlir::OperationState st(MapMlirLoc(ctx_), "suvm.get_partitioned_tile_view");
  st.addOperands(memtensor_value);
  SunmmioMlirType type(ctx_);
  for (const SunMMIOValue &idx : indices) {
    mlir::Value idx_value =
        type.EnsureIndex(type.ResolveValue(idx, ctx_.builder.getIndexType()));
    st.addOperands(idx_value);
  }
  st.addAttribute("tiled_dims", ctx_.builder.getDenseI64ArrayAttr(tiled_dims));
  st.addTypes(result_type);
  mlir::Value view_value = ctx_.builder.create(st)->getResult(0);
  BindRequiredResult(ctx_, result_name, view_value,
                     "suvm.get_partitioned_tile_view");
  return SunMMIOValue{dtype, result_name, view_type};
}

SunMMIOValue SunmmioMlirTileOp::TileLoad(
    const std::string &result_name, const SunMMIOValue &tile_view,
    const SunMMIOType &tile_type, const std::optional<SunMMIOValue> &mask,
    const std::optional<SunMMIOValue> &maskedoff, DataType dtype) {
  mlir::Type result_type = MapMlirType(ctx_, tile_type);
  ICHECK(tile_type.shape.size() == 1 || tile_type.shape.size() == 2)
      << "suvm.tile.load supports rank-1 or rank-2 tiles";
  mlir::Value base = ctx_.LookupValue(tile_view, "missing_tile_view");
  mlir::Value mask_value;
  mlir::Value maskedoff_value;
  if (mask.has_value()) {
    mask_value = ctx_.LookupValue(mask.value(), "missing_tile_mask");
  }
  if (maskedoff.has_value()) {
    maskedoff_value =
        ctx_.LookupValue(maskedoff.value(), "missing_tile_maskedoff");
  }
  // A scalar used by an if/loop is loaded before BeginIf/BeginFor can
  // emit the multicast post-barrier. Rendezvous before reading the tile,
  // but leave in-flight transfers and unsubmitted batches alone.
  auto completed = ctx_.CompletedMcastLinks();
  if (completed != SunmmioMlirContext::kNoSyncUnits) {
    ctx_.CloseCompletedMcastEpochs(
        completed,
        SunmmioMlirType(ctx_).MakeDebugLoc("multicast_post_barrier"));
  }
  auto load_op = mlir::suvm::TileLoadOp::create(ctx_.builder, MapMlirLoc(ctx_),
                                                result_type, base, mask_value,
                                                maskedoff_value);
  mlir::Value tile_value = load_op.getResult();
  ctx_.AddPendingSyncOperation(
      load_op.getOperation(),
      SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::vector) |
          SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::rsram));
  BindRequiredResult(ctx_, result_name, tile_value, "suvm.tile.load");
  return SunMMIOValue{dtype, result_name, tile_type};
}

SunMMIOValue SunmmioMlirTileOp::TileFill(const std::string &result_name,
                                         const SunMMIOValue &scalar,
                                         const SunMMIOType &tile_type,
                                         DataType dtype) {
  mlir::Type result_type = MapMlirType(ctx_, tile_type);
  mlir::Value tile_value;
  mlir::Value scalar_value =
      ctx_.LookupValue(scalar, "missing_tile_fill_scalar");
  mlir::OperationState st(MapMlirLoc(ctx_), "suvm.tile.fill");
  st.addOperands(scalar_value);
  st.addTypes(result_type);
  tile_value = ctx_.builder.create(st)->getResult(0);
  BindRequiredResult(ctx_, result_name, tile_value, "suvm.tile.fill");
  return SunMMIOValue{dtype, result_name, tile_type};
}

SunMMIOValue SunmmioMlirTileOp::TileRange(const std::string &result_name,
                                          const SunMMIOType &tile_type,
                                          DataType dtype) {
  ICHECK_EQ(tile_type.shape.size(), 1U)
      << "suvm.tile.range expects a rank-1 tile result";
  ICHECK(CanonicalizeSuvmDType(dtype).is_int() ||
         CanonicalizeSuvmDType(dtype).is_uint())
      << "suvm.tile.range expects an integer tile element type";
  mlir::Value tile_value =
      mlir::suvm::TileRangeOp::create(ctx_.builder, MapMlirLoc(ctx_),
                                      MapMlirType(ctx_, tile_type))
          .getResult();
  BindRequiredResult(ctx_, result_name, tile_value, "suvm.tile.range");
  return SunMMIOValue{CanonicalizeSuvmDType(dtype).with_lanes(1), result_name,
                      tile_type};
}

SunMMIOValue SunmmioMlirTileOp::Cast(const std::string &result_name,
                                     const SunMMIOValue &v,
                                     const SunMMIOType &dst_type,
                                     DataType dst_dtype) {
  mlir::Value src_value = ctx_.LookupValue(v, "missing_tile_cast_src");
  mlir::Value cast_value = GetTileCastOp(ctx_, src_value, v.dtype, dst_type);
  BindRequiredResult(ctx_, result_name, cast_value, "suvm.tile.cast");
  return SunMMIOValue{dst_dtype, result_name, dst_type};
}

SunMMIOValue SunmmioMlirTileOp::TileBitcast(const std::string &result_name,
                                            const SunMMIOValue &value,
                                            const SunMMIOType &result_type,
                                            DataType dtype) {
  mlir::Value input = ctx_.LookupValue(value, "missing_tile_bitcast_src");
  mlir::Value result =
      mlir::suvm::TileBitCastOp::create(ctx_.builder, MapMlirLoc(ctx_),
                                        MapMlirType(ctx_, result_type), input)
          .getResult();
  BindRequiredResult(ctx_, result_name, result, "suvm.tile.bitcast");
  return SunMMIOValue{dtype, result_name, result_type};
}

SunMMIOValue SunmmioMlirTileOp::Binary(const std::string &result_name,
                                       BinaryOp op, ArithmeticFlavor flavor,
                                       const SunMMIOValue &a,
                                       const SunMMIOValue &b,
                                       const SunMMIOType &result_type,
                                       DataType dtype) {
  mlir::Value lhs = ctx_.LookupValue(a, "missing_tile_binary_lhs");
  mlir::Value rhs = ctx_.LookupValue(b, "missing_tile_binary_rhs");
  mlir::Location loc = MapMlirLoc(ctx_);
  mlir::Type result_mlir_type = MapMlirType(ctx_, result_type);
  auto tile_type = mlir::dyn_cast<mlir::suvm::TileType>(result_mlir_type);
  ICHECK(tile_type) << "Expected SUVM tile type for tile binary result";

  mlir::Value binary_value;
  switch (op) {
  case BinaryOp::kAdd:
    if (flavor == ArithmeticFlavor::kFloat) {
      binary_value =
          mlir::suvm::TileAddFOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
              .getResult();
    } else {
      binary_value =
          mlir::suvm::TileAddIOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
              .getResult();
    }
    break;
  case BinaryOp::kSub:
    if (flavor == ArithmeticFlavor::kFloat) {
      binary_value =
          mlir::suvm::TileSubFOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
              .getResult();
    } else {
      binary_value =
          mlir::suvm::TileSubIOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
              .getResult();
    }
    break;
  case BinaryOp::kMul:
    ICHECK(flavor == ArithmeticFlavor::kFloat)
        << "SUVM tile integer multiply is not currently available";
    binary_value =
        mlir::suvm::TileMulFOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
            .getResult();
    break;
  case BinaryOp::kDiv:
  case BinaryOp::kFloorDiv:
    ICHECK(flavor == ArithmeticFlavor::kFloat)
        << "SUVM tile integer division is not currently available";
    binary_value =
        mlir::suvm::TileDivFOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
            .getResult();
    break;
  case BinaryOp::kMod:
  case BinaryOp::kFloorMod:
    ICHECK(flavor == ArithmeticFlavor::kFloat)
        << "SUVM tile remainder is only available for floating-point tiles";
    binary_value =
        mlir::suvm::TileRemFOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
            .getResult();
    break;
  case BinaryOp::kMin:
    ICHECK(flavor == ArithmeticFlavor::kFloat)
        << "SUVM tile min currently supports floating-point tiles only";
    binary_value =
        mlir::suvm::TileMinFOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
            .getResult();
    break;
  case BinaryOp::kMax:
    ICHECK(flavor == ArithmeticFlavor::kFloat)
        << "SUVM tile max currently supports floating-point tiles only";
    binary_value =
        mlir::suvm::TileMaxFOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
            .getResult();
    break;
  case BinaryOp::kAnd:
    ICHECK(flavor != ArithmeticFlavor::kFloat)
        << "SUVM tile.andi expects integer-like tiles";
    binary_value =
        mlir::suvm::TileAndIOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
            .getResult();
    break;
  case BinaryOp::kOr:
    ICHECK(flavor != ArithmeticFlavor::kFloat)
        << "SUVM tile.ori expects integer-like tiles";
    binary_value =
        mlir::suvm::TileOrIOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
            .getResult();
    break;
  case BinaryOp::kXor:
    ICHECK(flavor != ArithmeticFlavor::kFloat)
        << "SUVM tile.xori expects integer-like tiles";
    binary_value =
        mlir::suvm::TileXorIOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
            .getResult();
    break;
  case BinaryOp::kShl:
    ICHECK(flavor != ArithmeticFlavor::kFloat)
        << "SUVM tile.shlli expects integer-like tiles";
    binary_value =
        mlir::suvm::TileShllIOp::create(ctx_.builder, loc, tile_type, lhs, rhs)
            .getResult();
    break;
  case BinaryOp::kShr:
    ICHECK(flavor != ArithmeticFlavor::kFloat)
        << "SUVM tile shift-right expects integer-like tiles";
    if (flavor == ArithmeticFlavor::kUnsignedInt) {
      binary_value = mlir::suvm::TileShrlIOp::create(ctx_.builder, loc,
                                                     tile_type, lhs, rhs)
                         .getResult();
    } else {
      binary_value = mlir::suvm::TileShraIOp::create(ctx_.builder, loc,
                                                     tile_type, lhs, rhs)
                         .getResult();
    }
    break;
  default:
    LOG(FATAL) << "Unsupported clean v4 tile binary op";
  }
  BindRequiredResult(ctx_, result_name, binary_value, "suvm.tile.binary");
  return SunMMIOValue{dtype, result_name, result_type};
}

SunMMIOValue SunmmioMlirTileOp::Unary(const std::string &result_name,
                                      TileUnaryOp op, const SunMMIOValue &data,
                                      const SunMMIOType &result_type,
                                      DataType dtype) {
  mlir::Value input = ctx_.LookupValue(data, "missing_tile_unary_data");
  mlir::Location loc = MapMlirLoc(ctx_);
  mlir::Type result_mlir_type = MapMlirType(ctx_, result_type);
  auto tile_type = mlir::dyn_cast<mlir::suvm::TileType>(result_mlir_type);
  ICHECK(tile_type) << "Expected SUVM tile type for tile unary result";

  mlir::Value unary_value;
  switch (op) {
  case TileUnaryOp::kAbs:
    unary_value =
        mlir::suvm::TileAbsOp::create(ctx_.builder, loc, result_mlir_type,
                                      input, mlir::Value(), mlir::Value())
            .getResult();
    break;
  case TileUnaryOp::kCeil:
    unary_value =
        mlir::suvm::TileCeilOp::create(ctx_.builder, loc, result_mlir_type,
                                       input, mlir::Value(), mlir::Value())
            .getResult();
    break;
  case TileUnaryOp::kExp:
    unary_value =
        mlir::suvm::TileExpOp::create(ctx_.builder, loc, result_mlir_type,
                                      input, mlir::Value(), mlir::Value())
            .getResult();
    break;
  case TileUnaryOp::kFloor:
    unary_value =
        mlir::suvm::TileFloorOp::create(ctx_.builder, loc, result_mlir_type,
                                        input, mlir::Value(), mlir::Value())
            .getResult();
    break;
  case TileUnaryOp::kLn:
    unary_value =
        mlir::suvm::TileLnOp::create(ctx_.builder, loc, result_mlir_type, input,
                                     mlir::Value(), mlir::Value())
            .getResult();
    break;
  case TileUnaryOp::kNeg:
    unary_value =
        mlir::suvm::TileNegOp::create(ctx_.builder, loc, result_mlir_type,
                                      input, mlir::Value(), mlir::Value())
            .getResult();
    break;
  case TileUnaryOp::kRecip:
    unary_value =
        mlir::suvm::TileRecipOp::create(ctx_.builder, loc, result_mlir_type,
                                        input, mlir::Value(), mlir::Value())
            .getResult();
    break;
  case TileUnaryOp::kRound:
    unary_value =
        mlir::suvm::TileRoundOp::create(ctx_.builder, loc, result_mlir_type,
                                        input, mlir::Value(), mlir::Value())
            .getResult();
    break;
  case TileUnaryOp::kRsqrt:
    unary_value =
        mlir::suvm::TileRsqrtOp::create(ctx_.builder, loc, result_mlir_type,
                                        input, mlir::Value(), mlir::Value())
            .getResult();
    break;
  case TileUnaryOp::kTrunc:
    unary_value =
        mlir::suvm::TileTruncOp::create(ctx_.builder, loc, result_mlir_type,
                                        input, mlir::Value(), mlir::Value())
            .getResult();
    break;
  default:
    LOG(FATAL) << "Unsupported clean v4 tile unary op";
  }

  BindRequiredResult(ctx_, result_name, unary_value, "suvm.tile.unary");
  return SunMMIOValue{dtype, result_name, result_type};
}

SunMMIOValue SunmmioMlirTileOp::Compare(const std::string &result_name,
                                        CompareOp op, CompareDomain domain,
                                        const SunMMIOValue &a,
                                        const SunMMIOValue &b,
                                        const SunMMIOType &operand_type) {
  mlir::Value lhs = ctx_.LookupValue(a, "missing_tile_compare_lhs");
  mlir::Value rhs = ctx_.LookupValue(b, "missing_tile_compare_rhs");
  mlir::Location loc = MapMlirLoc(ctx_);

  SunMMIOType result_type{SunMMIOType::Kind::kTile, DataType::Bool(), 1,
                          operand_type.shape};
  mlir::Type result_mlir_type = MapMlirType(ctx_, result_type);
  auto tile_type = mlir::dyn_cast<mlir::suvm::TileType>(result_mlir_type);
  ICHECK(tile_type) << "Expected SUVM tile type for tile compare result";

  mlir::Value compare_value;
  if (domain == CompareDomain::kFloat) {
    compare_value =
        mlir::suvm::TileCmpFOp::create(ctx_.builder, loc, tile_type,
                                       GetTileCmpFloatPredicate(op), lhs, rhs)
            .getResult();
  } else {
    compare_value = mlir::suvm::TileCmpIOp::create(
                        ctx_.builder, loc, tile_type,
                        GetTileCmpIntegerPredicate(op, domain), lhs, rhs)
                        .getResult();
  }

  BindRequiredResult(ctx_, result_name, compare_value, "suvm.tile.compare");
  return SunMMIOValue{DataType::Bool(), result_name, result_type};
}

SunMMIOValue SunmmioMlirTileOp::TileUnsqueeze(const std::string &result_name,
                                              const SunMMIOValue &tile,
                                              const SunMMIOType &tile_type,
                                              int64_t axis, DataType dtype) {
  mlir::Type result_type = MapMlirType(ctx_, tile_type);
  mlir::Value input = ctx_.LookupValue(tile, "missing_tile_unsqueeze_src");
  mlir::OperationState st(MapMlirLoc(ctx_), "suvm.tile.unsqueeze");
  st.addOperands(input);
  st.addAttribute("axes", ctx_.builder.getDenseI64ArrayAttr({axis}));
  st.addTypes(result_type);
  mlir::Value tile_value = ctx_.builder.create(st)->getResult(0);
  BindRequiredResult(ctx_, result_name, tile_value, "suvm.tile.unsqueeze");
  return SunMMIOValue{dtype, result_name, tile_type};
}

SunMMIOValue SunmmioMlirTileOp::TileBroadcast(const std::string &result_name,
                                              const SunMMIOValue &tile,
                                              const SunMMIOType &tile_type,
                                              DataType dtype) {
  mlir::Type result_type = MapMlirType(ctx_, tile_type);
  mlir::Value input = ctx_.LookupValue(tile, "missing_tile_broadcast_src");
  mlir::Value tile_value =
      mlir::suvm::TileBroadcastOp::create(ctx_.builder, MapMlirLoc(ctx_),
                                          result_type, input)
          .getResult();
  BindRequiredResult(ctx_, result_name, tile_value, "suvm.tile.broadcast");
  return SunMMIOValue{dtype, result_name, tile_type};
}

SunMMIOValue
SunmmioMlirTileOp::TileSlice(const std::string &result_name,
                             const SunMMIOValue &tile,
                             const std::vector<SunMMIOValue> &offsets,
                             const SunMMIOType &tile_type, DataType dtype) {
  mlir::Type result_type = MapMlirType(ctx_, tile_type);
  mlir::Value input = ctx_.LookupValue(tile, "missing_tile_slice_src");
  MixedIndexList mixed_offsets = BuildMixedIndexList(ctx_, offsets);
  llvm::SmallVector<int64_t, 4> static_sizes =
      StaticShapeVector(tile_type, "tile.extract_slice");
  mlir::Value tile_value =
      mlir::suvm::TileExtractSliceOp::create(
          ctx_.builder, MapMlirLoc(ctx_), result_type, input,
          mixed_offsets.dynamic_values, mlir::ValueRange{},
          ctx_.builder.getDenseI64ArrayAttr(mixed_offsets.static_values),
          ctx_.builder.getDenseI64ArrayAttr(static_sizes))
          .getResult();
  BindRequiredResult(ctx_, result_name, tile_value, "suvm.tile.extract_slice");
  return SunMMIOValue{dtype, result_name, tile_type};
}

SunMMIOValue SunmmioMlirTileOp::TileInsertSlice(
    const std::string &result_name, const SunMMIOValue &base,
    const SunMMIOValue &slice, const std::vector<SunMMIOValue> &offsets,
    const SunMMIOType &result_type, DataType dtype) {
  mlir::Type result_mlir_type = MapMlirType(ctx_, result_type);
  mlir::Value base_value =
      ctx_.LookupValue(base, "missing_tile_insert_slice_base");
  mlir::Value slice_value =
      ctx_.LookupValue(slice, "missing_tile_insert_slice_slice");
  MixedIndexList mixed_offsets = BuildMixedIndexList(ctx_, offsets);
  llvm::SmallVector<int64_t, 4> static_sizes =
      StaticShapeVector(slice.type, "tile.insert_slice");
  mlir::Value tile_value =
      mlir::suvm::TileInsertSliceOp::create(
          ctx_.builder, MapMlirLoc(ctx_), result_mlir_type, slice_value,
          base_value, mixed_offsets.dynamic_values, mlir::ValueRange{},
          ctx_.builder.getDenseI64ArrayAttr(mixed_offsets.static_values),
          ctx_.builder.getDenseI64ArrayAttr(static_sizes))
          .getResult();
  BindRequiredResult(ctx_, result_name, tile_value, "suvm.tile.insert_slice");
  return SunMMIOValue{dtype, result_name, result_type};
}

SunMMIOValue SunmmioMlirTileOp::TileAxisMask(const std::string &result_name,
                                             int64_t axis,
                                             const SunMMIOValue &valid_extent,
                                             const SunMMIOType &tile_type,
                                             DataType index_dtype) {
  auto make_tile_type = [&](DataType dtype,
                            std::initializer_list<int64_t> shape) {
    SunMMIOType type;
    type.kind = SunMMIOType::Kind::kTile;
    type.dtype = dtype;
    type.lanes = 1;
    for (int64_t dim : shape) {
      type.shape.push_back(IntImm(DataType::Int(32), dim));
    }
    return type;
  };

  auto extract_static_dim = [&](size_t axis) -> int64_t {
    ICHECK_LT(axis, tile_type.shape.size());
    const auto *imm = tile_type.shape[axis].as<IntImmNode>();
    ICHECK(imm) << "TileRectMask expects static tile dimensions";
    return static_cast<int64_t>(imm->value);
  };

  DataType range_dtype = CanonicalizeSuvmDType(index_dtype).with_lanes(1);
  ICHECK(range_dtype.is_int() &&
         (range_dtype.bits() == 16 || range_dtype.bits() == 32))
      << "TileAxisMask index dtype must be i16 or i32";
  SunMMIOType range_scalar_type{SunMMIOType::Kind::kScalar, range_dtype, 1, {}};
  mlir::Type range_scalar_mlir_type = MapMlirType(ctx_, range_scalar_type);

  auto to_index_scalar = [&](const SunMMIOValue &value,
                             llvm::StringRef debug_tag) -> mlir::Value {
    mlir::Value raw = type_.ResolveValue(value, ctx_.builder.getIndexType());
    if (raw.getType() == range_scalar_mlir_type) {
      return raw;
    }
    if (raw.getType().isIndex()) {
      return mlir::arith::IndexCastOp::create(
          ctx_.builder, SunmmioMlirType(ctx_).MakeDebugLoc(debug_tag.str()),
          range_scalar_mlir_type, raw);
    }
    if (auto int_ty = mlir::dyn_cast<mlir::IntegerType>(raw.getType())) {
      unsigned src_bits = int_ty.getWidth();
      unsigned dst_bits = static_cast<unsigned>(range_dtype.bits());
      if (src_bits == dst_bits) {
        return raw;
      }
      if (src_bits > dst_bits) {
        return mlir::arith::TruncIOp::create(
            ctx_.builder, SunmmioMlirType(ctx_).MakeDebugLoc(debug_tag.str()),
            range_scalar_mlir_type, raw);
      }
      // TileAxisMask extents count valid, zero-based lanes.  Preserve that
      // unsigned interpretation when a narrow extent is widened.
      return mlir::arith::ExtUIOp::create(
          ctx_.builder, SunmmioMlirType(ctx_).MakeDebugLoc(debug_tag.str()),
          range_scalar_mlir_type, raw);
    }
    LOG(FATAL) << "TileAxisMask expects integer/index valid extent input";
    TVM_FFI_UNREACHABLE();
    return mlir::Value();
  };

  ICHECK(tile_type.shape.size() == 1 || tile_type.shape.size() == 2)
      << "TileAxisMask expects a rank-1 or rank-2 tile";
  if (tile_type.shape.size() == 1) {
    ICHECK_EQ(axis, 0) << "Rank-1 TileAxisMask expects axis 0";
    int64_t dim = extract_static_dim(0);
    SunMMIOType range_type = make_tile_type(range_dtype, {dim});
    SunMMIOType mask_type = make_tile_type(DataType::Bool(), {dim});

    mlir::Value range =
        mlir::suvm::TileRangeOp::create(ctx_.builder, MapMlirLoc(ctx_),
                                        MapMlirType(ctx_, range_type))
            .getResult();
    mlir::Value valid_extent_value =
        to_index_scalar(valid_extent, "tail_mask_lanes");
    mlir::Value mask_value =
        mlir::suvm::TileCmpIOp::create(
            ctx_.builder, MapMlirLoc(ctx_), MapMlirType(ctx_, mask_type),
            mlir::suvm::VCmpIPredicate::ult, range, valid_extent_value)
            .getResult();
    BindRequiredResult(ctx_, result_name, mask_value, "suvm.tile.axis_mask");
    return SunMMIOValue{DataType::Bool(), result_name, tile_type};
  }

  int64_t rows_dim = extract_static_dim(0);
  int64_t cols_dim = extract_static_dim(1);
  ICHECK(axis == 0 || axis == 1) << "TileAxisMask expects axis 0 or 1";

  int64_t range_dim = axis == 0 ? rows_dim : cols_dim;
  SunMMIOType range_type = make_tile_type(range_dtype, {range_dim});
  SunMMIOType range_2d_type = axis == 0
                                  ? make_tile_type(range_dtype, {rows_dim, 1})
                                  : make_tile_type(range_dtype, {1, cols_dim});
  SunMMIOType range_full_type =
      make_tile_type(range_dtype, {rows_dim, cols_dim});
  SunMMIOType mask_full_type =
      make_tile_type(DataType::Bool(), {rows_dim, cols_dim});

  mlir::Value range =
      mlir::suvm::TileRangeOp::create(ctx_.builder, MapMlirLoc(ctx_),
                                      MapMlirType(ctx_, range_type))
          .getResult();

  int64_t unsqueeze_axis = axis == 0 ? 1 : 0;
  mlir::OperationState unsqueeze_st(MapMlirLoc(ctx_), "suvm.tile.unsqueeze");
  unsqueeze_st.addOperands(range);
  unsqueeze_st.addAttribute(
      "axes", ctx_.builder.getDenseI64ArrayAttr({unsqueeze_axis}));
  unsqueeze_st.addTypes(MapMlirType(ctx_, range_2d_type));
  mlir::Value range_2d = ctx_.builder.create(unsqueeze_st)->getResult(0);

  mlir::Value valid_extent_value = to_index_scalar(
      valid_extent, axis == 0 ? "tail_mask_rows" : "tail_mask_cols");

  mlir::Value range_full = mlir::suvm::TileBroadcastOp::create(
                               ctx_.builder, MapMlirLoc(ctx_),
                               MapMlirType(ctx_, range_full_type), range_2d)
                               .getResult();

  mlir::Value mask_value =
      mlir::suvm::TileCmpIOp::create(
          ctx_.builder, MapMlirLoc(ctx_), MapMlirType(ctx_, mask_full_type),
          mlir::suvm::VCmpIPredicate::ult, range_full, valid_extent_value)
          .getResult();
  BindRequiredResult(ctx_, result_name, mask_value, "suvm.tile.axis_mask");
  return SunMMIOValue{DataType::Bool(), result_name, tile_type};
}

SunMMIOValue SunmmioMlirTileOp::TileMaskAnd(const std::string &result_name,
                                            const SunMMIOValue &lhs,
                                            const SunMMIOValue &rhs,
                                            const SunMMIOType &tile_type) {
  mlir::Type result_type = MapMlirType(ctx_, tile_type);
  mlir::Value lhs_value = ctx_.LookupValue(lhs, "missing_tile_mask_lhs");
  mlir::Value rhs_value = ctx_.LookupValue(rhs, "missing_tile_mask_rhs");
  mlir::Value mask_value =
      mlir::suvm::TileAndIOp::create(ctx_.builder, MapMlirLoc(ctx_),
                                     result_type, lhs_value, rhs_value)
          .getResult();
  BindRequiredResult(ctx_, result_name, mask_value, "suvm.tile.mask_and");
  return SunMMIOValue{DataType::Bool(), result_name, tile_type};
}

SunMMIOValue SunmmioMlirTileOp::TileRectMask(const std::string &result_name,
                                             const SunMMIOValue &valid_rows,
                                             const SunMMIOValue &valid_cols,
                                             const SunMMIOType &tile_type,
                                             DataType index_dtype) {
  ICHECK(!result_name.empty()) << "TileRectMask expects a result handle";
  SunMMIOValue row_mask =
      TileAxisMask(result_name + "_row", 0, valid_rows, tile_type, index_dtype);
  SunMMIOValue col_mask =
      TileAxisMask(result_name + "_col", 1, valid_cols, tile_type, index_dtype);
  return TileMaskAnd(result_name, row_mask, col_mask, tile_type);
}

SunMMIOValue SunmmioMlirTileOp::TileSelect(const std::string &result_name,
                                           const SunMMIOValue &mask,
                                           const SunMMIOValue &true_value,
                                           const SunMMIOValue &false_value,
                                           const SunMMIOType &result_type,
                                           DataType dtype) {
  mlir::Type result_mlir_type = MapMlirType(ctx_, result_type);
  mlir::Value mask_value = ctx_.LookupValue(mask, "missing_tile_select_mask");
  mlir::Value true_mlir_value =
      ctx_.LookupValue(true_value, "missing_tile_select_true");
  mlir::Value false_mlir_value =
      ctx_.LookupValue(false_value, "missing_tile_select_false");
  if (!mlir::isa<mlir::suvm::TileType>(mask_value.getType())) {
    ICHECK(!dtype.is_bool()) << "Mask tiles cannot be yielded from scf.if";
    SunmmioMlirType type(ctx_);
    auto loc = type.Loc();
    auto if_op = mlir::scf::IfOp::create(
        ctx_.builder, loc, mlir::TypeRange{result_mlir_type},
        type.EnsureI1(mask_value), /*withElseRegion=*/true);
    {
      mlir::OpBuilder::InsertionGuard guard(ctx_.builder);
      ctx_.builder.setInsertionPointToStart(if_op.thenBlock());
      mlir::scf::YieldOp::create(ctx_.builder, loc, true_mlir_value);
      ctx_.builder.setInsertionPointToStart(if_op.elseBlock());
      mlir::scf::YieldOp::create(ctx_.builder, loc, false_mlir_value);
    }
    BindRequiredResult(ctx_, result_name, if_op.getResult(0), "scf.if");
    return SunMMIOValue{dtype, result_name, result_type};
  }
  if (dtype.is_float8_e4m3fn() || dtype.is_float8_e8m0fnu() ||
      dtype.is_float4_e2m1fn()) {
    // Pack integer lane masks into storage-word masks without converting
    // payloads.
    SunmmioMlirExpr expr(ctx_);
    int serial = 0;
    auto name = [&]() {
      return result_name + "_bits_" + std::to_string(serial++);
    };
    auto scalar = [&](int64_t value, bool index = false) {
      SunMMIOType type{index ? SunMMIOType::Kind::kIndex
                             : SunMMIOType::Kind::kScalar,
                       DataType::Int(32),
                       1,
                       {}};
      return expr.ConstantInt(name(), value, type, DataType::Int(32));
    };
    auto reshape = [&](const SunMMIOValue &value, const SunMMIOType &type,
                       const std::string &output) {
      mlir::OperationState st(MapMlirLoc(ctx_), "suvm.tile.reshape");
      st.addOperands(ctx_.LookupValue(value, "quantized_select_reshape"));
      st.addTypes(MapMlirType(ctx_, type));
      auto result = ctx_.builder.create(st)->getResult(0);
      BindRequiredResult(ctx_, output, result, "quantized select reshape");
      return SunMMIOValue{type.dtype, output, type};
    };
    auto integer_type = result_type;
    integer_type.dtype = DataType::Int(32);
    auto ones = TileFill(name(), scalar((1 << dtype.bits()) - 1), integer_type,
                         DataType::Int(32));
    auto zeros = TileFill(name(), scalar(0), integer_type, DataType::Int(32));
    auto flags =
        TileSelect(name(), mask, ones, zeros, integer_type, DataType::Int(32));
    int64_t count = 1;
    for (int64_t extent : StaticShapeVector(result_type, "quantized select"))
      count *= extent;
    int64_t elements_per_word = 32 / dtype.bits();
    ICHECK_EQ(count % elements_per_word, 0)
        << "Quantized tile select requires complete i32 storage words";
    integer_type.shape = {IntImm(DataType::Int(32), count)};
    flags = reshape(flags, integer_type, name());
    auto word_type = integer_type;
    word_type.shape = {IntImm(DataType::Int(32), count / elements_per_word)};
    auto packed = TileFill(name(), scalar(0), word_type, DataType::Int(32));
    auto arch = mlir::suvm::SUVMDialect::getModuleDeviceArch(*ctx_.module);
    // Keep unsigned narrowing within a native half-register so splitting never
    // needs to synthesize an unsigned scalar padding constant.
    int64_t chunk_elements =
        npuir::sdk::DeviceQuery(arch).getVectorRegBits() / (2 * 32);
    for (int64_t start = 0; start < count; start += chunk_elements) {
      auto chunk_type = integer_type;
      chunk_type.shape = {
          IntImm(DataType::Int(32), std::min(chunk_elements, count - start))};
      auto chunk = TileSlice(name(), flags, {scalar(start, true)}, chunk_type,
                             DataType::Int(32));
      for (int valid_bits = dtype.bits(); valid_bits < 32; valid_bits *= 2) {
        auto narrow_type = chunk_type;
        narrow_type.dtype = DataType::UInt(16);
        auto narrow_name = name();
        auto unsigned_element = mlir::IntegerType::get(
            &ctx_.mlir_ctx, 16, mlir::IntegerType::Unsigned);
        auto unsigned_tile = mlir::suvm::TileType::get(
            &ctx_.mlir_ctx, StaticShapeVector(narrow_type, "quantized mask"),
            unsigned_element);
        auto narrow_value = mlir::suvm::TileCastOp::create(
                                ctx_.builder, MapMlirLoc(ctx_), unsigned_tile,
                                ctx_.LookupValue(chunk, "quantized_mask"))
                                .getResult();
        BindRequiredResult(ctx_, narrow_name, narrow_value,
                           "quantized mask narrowing");
        SunMMIOValue narrow{DataType::UInt(16), narrow_name, narrow_type};
        auto extent = Downcast<IntImm>(chunk_type.shape.back())->value;
        ICHECK_EQ(extent % 2, 0);
        chunk_type.shape.back() = IntImm(DataType::Int(32), extent / 2);
        chunk = TileBitcast(name(), narrow, chunk_type, DataType::Int(32));
        if (valid_bits < 16) {
          auto shifted = Binary(
              name(), BinaryOp::kShr, ArithmeticFlavor::kUnsignedInt, chunk,
              scalar(16 - valid_bits), chunk_type, DataType::Int(32));
          chunk = Binary(name(), BinaryOp::kOr, ArithmeticFlavor::kSignedInt,
                         chunk, shifted, chunk_type, DataType::Int(32));
          chunk = Binary(name(), BinaryOp::kAnd, ArithmeticFlavor::kSignedInt,
                         chunk, scalar((1 << (valid_bits * 2)) - 1), chunk_type,
                         DataType::Int(32));
        }
      }
      packed = TileInsertSlice(name(), packed, chunk,
                               {scalar(start / elements_per_word, true)},
                               word_type, DataType::Int(32));
    }
    auto flat_type = result_type;
    flat_type.shape = {IntImm(DataType::Int(32), count)};
    auto take = TileBitcast(name(), reshape(true_value, flat_type, name()),
                            word_type, DataType::Int(32));
    auto keep = TileBitcast(name(), reshape(false_value, flat_type, name()),
                            word_type, DataType::Int(32));
    take = Binary(name(), BinaryOp::kAnd, ArithmeticFlavor::kSignedInt, take,
                  packed, word_type, DataType::Int(32));
    auto inverse = Binary(name(), BinaryOp::kXor, ArithmeticFlavor::kSignedInt,
                          packed, scalar(-1), word_type, DataType::Int(32));
    keep = Binary(name(), BinaryOp::kAnd, ArithmeticFlavor::kSignedInt, keep,
                  inverse, word_type, DataType::Int(32));
    auto merged = Binary(name(), BinaryOp::kOr, ArithmeticFlavor::kSignedInt,
                         take, keep, word_type, DataType::Int(32));
    auto value = TileBitcast(name(), merged, flat_type, dtype);
    return reshape(value, result_type, result_name);
  }
  mlir::Value select_value =
      mlir::suvm::TileSelectOp::create(ctx_.builder, MapMlirLoc(ctx_),
                                       result_mlir_type, mask_value,
                                       true_mlir_value, false_mlir_value)
          .getResult();
  BindRequiredResult(ctx_, result_name, select_value, "suvm.tile.select");
  return SunMMIOValue{dtype, result_name, result_type};
}

SunMMIOValue SunmmioMlirTileOp::TileReduce(const std::string &result_name,
                                           const std::string &predicate,
                                           const SunMMIOValue &data,
                                           const SunMMIOType &result_type,
                                           int64_t axis, DataType dtype) {
  mlir::Value input = ctx_.LookupValue(data, "missing_tile_reduce_data");
  mlir::Type result_mlir_type = MapMlirType(ctx_, result_type);
  auto tile_type = mlir::dyn_cast<mlir::suvm::TileType>(result_mlir_type);
  ICHECK(tile_type) << "Expected SUVM tile type for tile.reduce result";

  mlir::suvm::ReducePredicate reduce_predicate;
  if (predicate == "sum") {
    reduce_predicate = mlir::suvm::ReducePredicate::sum;
  } else if (predicate == "min") {
    reduce_predicate = mlir::suvm::ReducePredicate::min;
  } else if (predicate == "max") {
    reduce_predicate = mlir::suvm::ReducePredicate::max;
  } else {
    LOG(FATAL) << "Unsupported suvm.tile.reduce predicate: " << predicate;
  }

  mlir::Value reduce_value =
      mlir::suvm::TileReduceOp::create(ctx_.builder, MapMlirLoc(ctx_),
                                       result_mlir_type, reduce_predicate,
                                       input, static_cast<uint64_t>(axis))
          .getResult();
  BindRequiredResult(ctx_, result_name, reduce_value, "suvm.tile.reduce");
  return SunMMIOValue{dtype, result_name, result_type};
}

SunMMIOValue SunmmioMlirTileOp::TileSqueeze(const std::string &result_name,
                                            const SunMMIOValue &tile,
                                            const SunMMIOType &tile_type,
                                            int64_t axis, DataType dtype) {
  mlir::Type result_type = MapMlirType(ctx_, tile_type);
  mlir::Value input = ctx_.LookupValue(tile, "missing_tile_squeeze_src");
  mlir::OperationState st(MapMlirLoc(ctx_), "suvm.tile.squeeze");
  st.addOperands(input);
  st.addAttribute("axes", ctx_.builder.getDenseI64ArrayAttr({axis}));
  st.addTypes(result_type);
  mlir::Value tile_value = ctx_.builder.create(st)->getResult(0);
  BindRequiredResult(ctx_, result_name, tile_value, "suvm.tile.squeeze");
  return SunMMIOValue{dtype, result_name, tile_type};
}

SunMMIOValue
SunmmioMlirTileOp::TilePick(const std::string &result_name,
                            const SunMMIOValue &tile,
                            const std::vector<SunMMIOValue> &indices,
                            const SunMMIOType &result_type, DataType dtype) {
  mlir::Type result_mlir_type = MapMlirType(ctx_, result_type);
  mlir::Value input = ctx_.LookupValue(tile, "missing_tile_pick_src");
  MixedIndexList mixed_indices = BuildMixedIndexList(ctx_, indices);
  mlir::Value scalar_value =
      mlir::suvm::TilePickOp::create(
          ctx_.builder, MapMlirLoc(ctx_), result_mlir_type, input,
          mixed_indices.dynamic_values,
          ctx_.builder.getDenseI64ArrayAttr(mixed_indices.static_values))
          .getResult();
  BindRequiredResult(ctx_, result_name, scalar_value, "suvm.tile.pick");
  return SunMMIOValue{dtype, result_name, result_type};
}

SunMMIOValue
SunmmioMlirTileOp::TileSet(const std::string &result_name,
                           const SunMMIOValue &value, const SunMMIOValue &tile,
                           const std::vector<SunMMIOValue> &indices,
                           const SunMMIOType &result_type, DataType dtype) {
  mlir::Type result_mlir_type = MapMlirType(ctx_, result_type);
  mlir::Value value_input = ctx_.LookupValue(value, "missing_tile_set_value");
  mlir::Value tile_input = ctx_.LookupValue(tile, "missing_tile_set_src");
  MixedIndexList mixed_indices = BuildMixedIndexList(ctx_, indices);
  mlir::Value tile_value =
      mlir::suvm::TileSetOp::create(
          ctx_.builder, MapMlirLoc(ctx_), result_mlir_type, value_input,
          tile_input, mixed_indices.dynamic_values,
          ctx_.builder.getDenseI64ArrayAttr(mixed_indices.static_values))
          .getResult();
  BindRequiredResult(ctx_, result_name, tile_value, "suvm.tile.set");
  return SunMMIOValue{dtype, result_name, result_type};
}

void SunmmioMlirTileOp::TileStore(const SunMMIOValue &value,
                                  const SunMMIOValue &tile_view,
                                  const std::optional<SunMMIOValue> &mask) {
  mlir::Value base = ctx_.LookupValue(tile_view, "missing_tile_store_view");
  bool fake_view_boundary =
      base.getDefiningOp() && base.getDefiningOp()->hasAttr("sunmmio.fake");
  ICHECK(value.type.shape.size() == 1 || value.type.shape.size() == 2)
      << "suvm.tile.store supports rank-1 or rank-2 tiles";
  ICHECK_EQ(value.type.shape.size(), tile_view.type.shape.size())
      << "suvm.tile.store expects data and tile_view ranks to match";
  if (fake_view_boundary) {
    LOG(FATAL) << "Unsupported SunMMIO tile.store with fake tile_view boundary";
    TVM_FFI_UNREACHABLE();
  }
  mlir::Value data = ctx_.LookupValue(value, "missing_tile_store_value");
  mlir::Value mask_value;
  if (mask.has_value()) {
    mask_value = ctx_.LookupValue(mask.value(), "missing_tile_store_mask");
  }
  auto store_op = mlir::suvm::TileStoreOp::create(
      ctx_.builder, MapMlirLoc(ctx_), base, data, mask_value);
  ctx_.AddPendingSyncOperation(
      store_op.getOperation(),
      SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::vector) |
          SunmmioMlirContext::ToSyncUnitMask(mlir::suvm::SyncUnits::rsram));
}

} // namespace codegen
} // namespace tvm
