#ifndef TVM_TL_TARGET_SUNMMIO_MLIR_TYPE_H_
#define TVM_TL_TARGET_SUNMMIO_MLIR_TYPE_H_

#include <tvm/ir/expr.h>
#include <tvm/runtime/data_type.h>
#include <tvm/runtime/logging.h>
#include <tvm/tir/buffer.h>
#include <tvm/tir/expr.h>

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Value.h"

#include <string>
#include <unordered_map>
#include <vector>

namespace tvm {
namespace codegen {

inline DataType CanonicalizeSuvmDType(DataType dtype) {
  if (dtype.is_float16()) {
    LOG(FATAL) << "Unsupported SunMMIO SUVM dtype `" << dtype
               << "`: the current SunMMIO vector core does not support "
                  "float16/f16. Use bfloat16 for 16-bit floating point data or "
                  "float32 for fp32 data. The codegen path no longer silently "
                  "canonicalizes float16 to bfloat16 because that changes "
                  "kernel semantics.";
  }
  return dtype;
}

inline bool SupportsSuvmTilePickDType(DataType dtype) {
  dtype = CanonicalizeSuvmDType(dtype).with_lanes(1);
  if (dtype.bits() != 16 && dtype.bits() != 32) {
    return false;
  }
  return dtype.is_int() || dtype.is_uint() || dtype.is_float() ||
         dtype.is_bfloat16();
}

enum class BinaryOp {
  kAdd,
  kSub,
  kMul,
  kDiv,
  kMod,
  kMin,
  kMax,
  kAnd,
  kOr,
  kXor,
  kShl,
  kShr,
  kFloorDiv,
  kFloorMod
};

enum class ArithmeticFlavor { kFloat, kSignedInt, kUnsignedInt, kBool, kIndex };

enum class CompareOp { kEQ, kNE, kLT, kLE, kGT, kGE };

enum class CompareDomain { kFloat, kSignedInt, kUnsignedInt, kBool };

struct SunMMIOType {
  enum class Kind {
    kScalar,
    kIndex,
    kHandle,
    kVector,
    kMemRef,
    kMemTensor,
    kTileView,
    kTile,
    kUnknown,
    kDistSignal,
    kDistBatch

  };

  Kind kind{Kind::kUnknown};
  DataType dtype{DataType::Void()};
  int lanes{1};
  std::vector<PrimExpr> shape;
  std::vector<PrimExpr> layout_hshape;
  std::vector<PrimExpr> layout_hstride;
  std::vector<uint8_t> layout_dim_levels;
  std::string memory_scope;
  int64_t byte_offset{0};
  bool peer_writable{false};
  std::string signal_kind;
  int64_t signal_count{0};
};

struct SunMMIOValue {
  DataType dtype;
  std::string value;
  SunMMIOType type;
};

struct BuilderArg {
  std::string name;
  SunMMIOType type;
};

struct BufferBinding {
  tir::Buffer buffer;
  std::string handle;
  SunMMIOType buffer_type;
  std::string scope;
  bool is_external{false};
};

struct SunmmioMlirContext;

class SunmmioMlirType {
public:
  explicit SunmmioMlirType(SunmmioMlirContext &ctx);

  mlir::Location Loc() const;
  mlir::Location MakeDebugLoc(const std::string &tag) const;
  mlir::Type MapElementType(DataType dtype) const;
  mlir::Type MapType(const SunMMIOType &type) const;
  mlir::Value EnsureI1(mlir::Value v);
  mlir::Value EnsureIndex(mlir::Value v);
  mlir::Value ResolveValue(const SunMMIOValue &v, mlir::Type expected_type);

private:
  SunmmioMlirContext &ctx_;
};

} // namespace codegen
} // namespace tvm

#endif // TVM_TL_TARGET_SUNMMIO_MLIR_TYPE_H_
