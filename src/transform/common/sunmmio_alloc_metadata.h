/*! \file sunmmio_alloc_metadata.h
 *  \brief Remap manual SRAM placement when a pipeline versions a buffer.
 */
#ifndef TVM_TL_TRANSFORM_COMMON_SUNMMIO_ALLOC_METADATA_H_
#define TVM_TL_TRANSFORM_COMMON_SUNMMIO_ALLOC_METADATA_H_

#include <tvm/tir/function.h>

#include <unordered_map>
#include <utility>

#include "../../op/builtin.h"

namespace tvm::tl {

// Only the injectors know whether a leading dimension was added for slots.
// Carry that fact to Allocate independently of any user batch dimensions.
inline constexpr const char *kSunmmioBankVersionAxis =
    "tl.sunmmio_bank_version_axis";

inline void RecordBankVersionAxes(
    tir::PrimFunc &f, const Map<tir::Var, tir::Var> &remap,
    const std::unordered_map<const tir::BufferNode *, tir::Buffer> &peers) {
  Map<tir::Var, Integer> axes;
  for (const auto &[buffer, peer] : peers) {
    if (peer->shape.size() > buffer->shape.size()) {
      axes.Set(remap[buffer->data], Integer(0));
      axes.Set(peer->data, Integer(0));
    }
  }
  if (!axes.empty())
    f = WithAttr(std::move(f), kSunmmioBankVersionAxis, axes);
}

// The bank anchor is consumed by planning. The two physical buffers have
// different banks, but inherit the same logical reuse group.
inline Map<tir::Var, String> RemapSunmmioAllocationMap(
    const Map<tir::Var, String> &values, const Map<tir::Var, tir::Var> &remap,
    const std::unordered_map<const tir::BufferNode *, tir::Buffer> &peers,
    bool banks, bool record_all_banks = false) {
  Map<tir::Var, String> result;
  for (const auto &[var, value] : values) {
    result.Set(remap.count(var) ? remap[var] : var, value);
  }
  for (const auto &[buffer, peer] : peers) {
    auto value = values.Get(buffer->data);
    if (!value && !record_all_banks) {
      continue;
    }
    const auto &primary = remap[buffer->data];
    result.Set(primary, banks ? String("ping") : value.value());
    result.Set(peer->data, banks ? String("pong") : value.value());
  }
  return result;
}

} // namespace tvm::tl

#endif // TVM_TL_TRANSFORM_COMMON_SUNMMIO_ALLOC_METADATA_H_
