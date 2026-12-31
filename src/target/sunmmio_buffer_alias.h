#ifndef TVM_TL_TARGET_SUNMMIO_BUFFER_ALIAS_H_
#define TVM_TL_TARGET_SUNMMIO_BUFFER_ALIAS_H_

#include "../layout/cute_layout.h"
#include "sunmmio_utils.h"
#include <tvm/arith/analyzer.h>
#include <tvm/tir/op.h>

namespace tvm {
namespace tl {

// A declared buffer and its backing buffer share a data variable. Adapt the
// inherited layout only for a dense view at the same origin. A reshape must
// cover the entire source. A vector prefix can keep its original stride.
inline bool CanAdaptSunmmioAliasLayout(const tir::Buffer &source,
                                       const Layout &layout,
                                       const tir::Buffer &view) {
  if (source->dtype != view->dtype || view->shape.empty())
    return false;

  arith::Analyzer analyzer;
  const auto source_shape = layout->InputShape();
  if (source_shape.empty() ||
      !IsSameLayout(layout, sunmmio::MakeRowMajor(source_shape), &analyzer) ||
      !analyzer.CanProveEqual(source->elem_offset, 0) ||
      !analyzer.CanProveEqual(view->elem_offset, 0))
    return false;

  const DataType i64 = DataType::Int(64);
  // A metadata-free buffer can inherit a row-major layout even when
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
  if (source.scope() == kSunmmioScopeRSRAM && source->shape.size() == 1 &&
      source_shape.size() == 1 && view->shape.size() == 1) {
    // A padded physical allocation does not extend the logical vector.
    return analyzer.CanProve(view_size <= source_size) &&
           analyzer.CanProve(view_size <= tir::Cast(i64, source->shape[0]));
  }
  return analyzer.CanProveEqual(source_size, view_size);
}

} // namespace tl
} // namespace tvm
#endif // TVM_TL_TARGET_SUNMMIO_BUFFER_ALIAS_H_
