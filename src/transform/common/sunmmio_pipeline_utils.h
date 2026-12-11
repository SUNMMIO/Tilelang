#ifndef SUNMMIO_PIPELINE_UTILS_H
#define SUNMMIO_PIPELINE_UTILS_H

#include <limits>
#include <optional>
#include <string>
#include <unordered_set>

#include <tvm/arith/analyzer.h>
#include <tvm/arith/pattern.h>
#include <tvm/tir/buffer.h>
#include <tvm/tir/stmt_functor.h>

namespace tvm {
namespace tl {
inline int name2iter(const std::string &name) {
  return std::stoi(name.substr(0, name.find('-')));
}

inline int name2id(const std::string &name) {
  return std::stoi(name.substr(name.find('-') + 1));
}

inline ffi::Map<tir::Var, PrimExpr>
BuildPipelineIterZeroSubstitutionMap(const PrimExpr &expr,
                                     const tir::Var &pipeline_loop_var) {
  std::unordered_set<const tir::VarNode *> vars;
  tir::PostOrderVisit(expr, [&](const ObjectRef &obj) {
    if (const auto *var = obj.as<tir::VarNode>()) {
      if (!pipeline_loop_var.defined() || var != pipeline_loop_var.get()) {
        vars.insert(var);
      }
    }
  });

  ffi::Map<tir::Var, PrimExpr> vmap;
  for (const tir::VarNode *node : vars) {
    tir::Var var = ffi::GetRef<tir::Var>(node);
    vmap.Set(var, tir::make_zero(var.dtype()));
  }
  return vmap;
}

inline std::optional<int> TryDetectPipelineIterOffsetFromExpr(
    const PrimExpr &expr, const tir::Var &pipeline_loop_var,
    arith::Analyzer *analyzer, bool ignore_other_vars = false) {
  if (!pipeline_loop_var.defined() ||
      !tir::UsesVar(expr,
                    [v = pipeline_loop_var.get()](const tir::VarNode *node) {
                      return node == v;
                    })) {
    return 0;
  }

  PrimExpr loop_only = expr;
  if (ignore_other_vars) {
    auto vmap = BuildPipelineIterZeroSubstitutionMap(expr, pipeline_loop_var);
    if (!vmap.empty()) {
      loop_only = tir::Substitute(loop_only, vmap);
    }
  }
  loop_only = analyzer->Simplify(loop_only);

  ffi::Array<PrimExpr> coeffs = arith::DetectLinearEquation(
      loop_only, ffi::Array<tir::Var>{pipeline_loop_var});
  if (coeffs.size() != 2) {
    return std::nullopt;
  }

  PrimExpr coeff = analyzer->Simplify(coeffs[0]);
  PrimExpr base = analyzer->Simplify(coeffs[1]);
  const auto *coeff_int = coeff.as<IntImmNode>();
  if (coeff_int == nullptr || coeff_int->value == 0) {
    return std::nullopt;
  }

  PrimExpr offset_expr = analyzer->Simplify(floordiv(base, coeff));
  PrimExpr remainder = analyzer->Simplify(floormod(base, coeff));
  if (!analyzer->CanProveEqual(remainder, tir::make_zero(remainder.dtype()))) {
    return std::nullopt;
  }

  const auto *offset_int = offset_expr.as<IntImmNode>();
  if (!offset_int || offset_int->value < std::numeric_limits<int>::min() ||
      offset_int->value > std::numeric_limits<int>::max()) {
    return std::nullopt;
  }
  return static_cast<int>(offset_int->value);
}

inline int DetectPipelineIterOffsetFromExpr(const PrimExpr &expr,
                                            const tir::Var &pipeline_loop_var,
                                            arith::Analyzer *analyzer) {
  return TryDetectPipelineIterOffsetFromExpr(expr, pipeline_loop_var, analyzer,
                                             true)
      .value_or(0);
}

inline std::optional<int> TryDetectPipelineIterOffsetFromRegion(
    const tir::BufferRegion &region, const tir::Var &pipeline_loop_var,
    arith::Analyzer *analyzer, bool ignore_other_vars = false) {
  std::optional<int> result;
  for (const Range &range : region->region) {
    PrimExpr minimum = range->min;
    if (!ignore_other_vars) {
      if (const auto *ramp = minimum.as<tir::RampNode>()) {
        minimum = ramp->base;
      }
    }
    bool uses_loop_var =
        pipeline_loop_var.defined() &&
        tir::UsesVar(minimum,
                     [v = pipeline_loop_var.get()](const tir::VarNode *node) {
                       return node == v;
                     });
    if (!uses_loop_var) {
      continue;
    }
    auto dim_offset = TryDetectPipelineIterOffsetFromExpr(
        minimum, pipeline_loop_var, analyzer, ignore_other_vars);
    if (!dim_offset || (result && result != dim_offset)) {
      return std::nullopt;
    }
    result = dim_offset;
  }
  return result.value_or(0);
}

inline int DetectPipelineIterOffsetFromRegion(const tir::BufferRegion &region,
                                              const tir::Var &pipeline_loop_var,
                                              arith::Analyzer *analyzer) {
  return TryDetectPipelineIterOffsetFromRegion(region, pipeline_loop_var,
                                               analyzer, true)
      .value_or(0);
}

} // namespace tl
} // namespace tvm
#endif
