// Copyright (c) Tile-AI Corporation.
#ifndef TVM_TL_TARGET_SUNMMIO_CROSS_ITERATION_ANALYSIS_H_
#define TVM_TL_TARGET_SUNMMIO_CROSS_ITERATION_ANALYSIS_H_

#include <optional>

#include <tvm/node/structural_equal.h>
#include <tvm/tir/stmt.h>

#include "../support/finite_width_integer.h"

namespace tvm {
namespace tl {

// Only values known to be constant throughout this invocation of the loop
// may be bound here. In particular, a load or an inner IV is not invariant.
struct IterationDomain {
  const tir::ForNode &loop;
  ffi::Map<tir::Var, Range> invariants;
  // Caller-proven upper bound on i - j for every relevant pair j < i.
  // Without one, consider all earlier iterations.
  std::optional<int64_t> max_distance = std::nullopt;
};

namespace cross_iteration {

// Match a translation of the IV, optionally rotated and then scaled. Work
// only on FiniteWidthInteger's model: narrowing or overflow that could change
// the value introduces a fresh opaque variable, which cannot match here.
inline bool Separated(PrimExpr start, FiniteWidthInteger::Wide width,
                      const IterationDomain &domain,
                      FiniteWidthInteger::Wide max_distance) {
  using namespace tir;
  auto invariant = [&](const PrimExpr &value) {
    return value.as<IntImmNode>() ||
           (value.as<VarNode>() &&
            domain.invariants.count(Downcast<Var>(value)));
  };
  bool rotated = false;
  while (!start.same_as(domain.loop.loop_var)) {
    if (auto *cast = start.as<CastNode>()) {
      start = cast->value;
    } else if (auto *add = start.as<AddNode>()) {
      if (invariant(add->a))
        start = add->b;
      else if (invariant(add->b))
        start = add->a;
      else
        return false;
    } else if (auto *sub = start.as<SubNode>(); sub && invariant(sub->b)) {
      start = sub->a;
    } else if (auto *mul = start.as<MulNode>(); mul && !rotated) {
      auto scale = FiniteWidthInteger::Literal(mul->b);
      PrimExpr index = mul->a;
      if (!scale) {
        scale = FiniteWidthInteger::Literal(mul->a);
        index = mul->b;
      }
      if (!scale || *scale <= 0)
        return false;
      width = (width - 1) / *scale + 1;
      start = index;
    } else if (auto *mod = start.as<FloorModNode>(); mod && !rotated) {
      // Equal residues require a nonzero iteration distance divisible by
      // the period. Every relevant distance is in [1, max_distance].
      auto period = FiniteWidthInteger::Literal(mod->b);
      if (!period || max_distance >= *period)
        return false;
      rotated = true;
      start = mod->a;
    } else {
      return false;
    }
  }
  return width == 1;
}

} // namespace cross_iteration

// Sufficient proof for all pairs j < i in the supplied domain. Both regions
// must describe physical accesses in a common compact view. False includes
// unknown. Keep the full IV range for overflow checks even for adjacent pairs.
inline bool CanProveDisjointAcrossIterations(const tir::BufferRegion &earlier,
                                             const tir::BufferRegion &later,
                                             const IterationDomain &domain) {
  using namespace tir;
  const auto &loop = domain.loop;
  const auto &buffer = earlier->buffer;
  if (loop.kind != ForKind::kSerial || loop.thread_binding.defined() ||
      (loop.step && !is_one(loop.step.value())) || !buffer->strides.empty() ||
      !buffer->data.same_as(later->buffer->data) ||
      !StructuralEqual()(buffer, later->buffer) ||
      earlier->region.size() != buffer->shape.size() ||
      earlier->region.size() != later->region.size() ||
      domain.invariants.count(loop.loop_var))
    return false;

  auto lo = FiniteWidthInteger::Literal(loop.min);
  auto count = FiniteWidthInteger::Literal(loop.extent);
  if (!lo || !count || *count < 2 || *count >= INT64_MAX)
    return false;
  auto distance = *count - 1;
  if (domain.max_distance) {
    if (*domain.max_distance < 1)
      return false;
    distance =
        std::min<FiniteWidthInteger::Wide>(distance, *domain.max_distance);
  }
  arith::Analyzer analyzer;
  FiniteWidthInteger facts(&analyzer);
  auto type = facts.Analyze(loop.loop_var).range;
  auto hi = *lo + *count - 1;
  if (*lo < type.lo || hi > type.hi || *lo <= INT64_MIN || hi >= INT64_MAX)
    return false;
  analyzer.const_int_bound.Update(
      loop.loop_var, arith::ConstIntBound(static_cast<int64_t>(*lo),
                                          static_cast<int64_t>(hi)));
  for (const auto &[var, range] : domain.invariants)
    analyzer.Bind(var, range);

  for (size_t dim = 0; dim < earlier->region.size(); ++dim) {
    const auto &a = earlier->region[dim];
    const auto &b = later->region[dim];
    if (!StructuralEqual()(a->min, b->min))
      continue;
    auto x = FiniteWidthInteger::Literal(a->extent);
    auto y = FiniteWidthInteger::Literal(b->extent);
    if (!x || !y || *x <= 0 || *y <= 0)
      continue;
    auto start = facts.Analyze(a->min);
    if (start.valid && cross_iteration::Separated(start.expr, std::max(*x, *y),
                                                  domain, distance))
      return true;
  }
  return false;
}

} // namespace tl
} // namespace tvm
#endif
