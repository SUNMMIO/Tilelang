/*!
 * \file tl/transform/common/sunmmio_call_access.h
 * \brief Region operands shared by local and inter-rank synchronization.
 */
#pragma once

#include "../../op/builtin.h"
#include "../../target/sunmmio_utils.h"

namespace tvm::tl {

// A dynamic predicate may select either output. A constant predicate selects
// only one, even when the accumulator is still read by the tensor core.
template <typename Visit>
void VisitSunmmioMmaWrites(const tir::CallNode *call, Visit visit) {
  bool has_final = MmaSunmmioHasFinalOut(call);
  if (!has_final || !tir::is_one(call->args[kMmaSunmmioArgWriteFinalOut]))
    visit(2, call->args[6]);
  if (has_final && !tir::is_zero(call->args[kMmaSunmmioArgWriteFinalOut]))
    visit(kMmaSunmmioArgFinalOut, call->args[kMmaSunmmioArgFinalOutOffset]);
}

// Visit each region operand with its write flag. A slide window interleaves
// source regions with three scalar arguments per window.
template <typename Visit>
bool VisitSunmmioTileOperands(const tir::CallNode *call, Visit visit) {
  if (call->op.same_as(sunmmio_cumsum())) {
    ICHECK_EQ(call->args.size(), 2U);
    visit(0, false);
    visit(1, true);
  } else if (call->op.same_as(sunmmio_slide_window())) {
    ICHECK_EQ((call->args.size() - 1) % 4, 0U);
    visit(0, true);
    for (size_t i = 1; i < call->args.size(); i += 4)
      visit(i, false);
  } else if (call->op.same_as(sunmmio_slide_region()) ||
             call->op.same_as(sunmmio_pack_even()) ||
             call->op.same_as(sunmmio_pack_odd())) {
    for (size_t i = 0; i < call->args.size(); ++i)
      visit(i, i == 0);
  } else if (call->op.same_as(mx_pack()) || call->op.same_as(mx_unpack())) {
    ICHECK_EQ(call->args.size(), 3U);
    bool pack = call->op.same_as(mx_pack());
    for (size_t i = 0; i < 3; ++i)
      visit(i, pack ? i == 2 : i != 0);
  } else {
    return false;
  }
  return true;
}

template <typename Visit>
void VisitSunmmioDeviceLibWrites(const tir::CallNode *call, Visit visit) {
  // topk also uses its input as scratch and writes the index output.
  bool topk = call->args[0].as<tir::StringImmNode>()->value == "topk";
  for (size_t i = topk ? 1 : 2; i < (topk ? 4U : 3U); ++i)
    visit(i);
}

} // namespace tvm::tl
