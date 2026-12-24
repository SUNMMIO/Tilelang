#pragma once

#include "../../target/sunmmio_utils.h"

#include <tvm/node/structural_equal.h>
#include <tvm/tir/analysis.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt.h>

#include <optional>

namespace tvm::tl {

struct ScalarRowUpdate {
  const tir::BufferLoadNode *source;
  PrimExpr scale;
  bool scale_first;
  int64_t extent;
};

// Match dst[row, col] += src[row, other_col] * constant before sync
// injection and again in codegen. Physical tiles and allocations are checked
// by codegen once the SUVM bindings are available.
inline std::optional<ScalarRowUpdate>
MatchScalarRowUpdate(const tir::ForNode *op,
                     const tir::BufferStoreNode *store) {
  using namespace tir;
  const auto *extent = op->extent.as<IntImmNode>();
  if (!store || store->predicate.defined() || op->kind != ForKind::kSerial ||
      !is_zero(op->min) || !extent || extent->value <= 0 ||
      (op->step.defined() && !is_one(op->step.value()))) {
    return std::nullopt;
  }
  const auto *add = store->value.as<AddNode>();
  const auto *old = add ? add->a.as<BufferLoadNode>() : nullptr;
  if (!old || old->predicate.defined() || !old->buffer.same_as(store->buffer) ||
      !StructuralEqual()(old->indices, store->indices)) {
    return std::nullopt;
  }

  PrimExpr scale;
  bool scale_first = false;
  const auto *source = add->b.as<BufferLoadNode>();
  if (const auto *mul = add->b.as<MulNode>()) {
    source = mul->a.as<BufferLoadNode>();
    scale = mul->b;
    if (!source) {
      source = mul->b.as<BufferLoadNode>();
      scale = mul->a;
      scale_first = true;
    }
    // The B08 scale is a constant in the destination's element type.
    const auto *cast = scale.as<CastNode>();
    if (scale.dtype() != store->buffer->dtype ||
        !(scale.as<FloatImmNode>() ||
          (cast && cast->value.as<FloatImmNode>()))) {
      return std::nullopt;
    }
  }
  DataType dtype = store->buffer->dtype;
  if (!source || source->predicate.defined() ||
      source->buffer->dtype != dtype ||
      source->buffer->data.same_as(store->buffer->data) ||
      (dtype != DataType::BFloat(16) && dtype != DataType::Float(32))) {
    return std::nullopt;
  }

  auto is_row_access = [&](const Buffer &buffer,
                           const ffi::Array<PrimExpr> &indices) {
    const auto scope = buffer.scope();
    return (scope == kSunmmioScopeRSRAM || scope == "rsram") &&
           buffer->shape.size() == 2 && indices.size() == 2 &&
           indices[0].same_as(op->loop_var) &&
           !UsesVar(
               indices[1],
               [&](const VarNode *var) { return var == op->loop_var.get(); }) &&
           SideEffect(indices[1]) <= CallEffectKind::kPure;
  };
  if (!is_row_access(store->buffer, store->indices) ||
      !is_row_access(source->buffer, source->indices)) {
    return std::nullopt;
  }

  return ScalarRowUpdate{source, scale, scale_first, extent->value};
}

} // namespace tvm::tl
