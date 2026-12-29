/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership. The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#ifndef TVM_TL_TRANSFORM_COMMON_SUNMMIO_LOWERED_ALIAS_H_
#define TVM_TL_TRANSFORM_COMMON_SUNMMIO_LOWERED_ALIAS_H_

#include <tvm/tir/expr.h>

namespace tvm::tl {

// SUVM creates a fresh shift_memtensor result for every nonzero byte-offset
// call site. NPU-IR conservatively treats different shift results, including a
// shifted result and its root, as MayAlias regardless of their numeric offsets.
inline const tir::CallNode *
SunmmioLoweredShiftIdentity(const tir::CallNode *call,
                            const PrimExpr &extra_byte_offset) {
  if (!extra_byte_offset.defined()) {
    return nullptr;
  }
  if (const auto *offset = extra_byte_offset.as<tir::IntImmNode>()) {
    return offset->value == 0 ? nullptr : call;
  }
  // Codegen currently requires a constant byte offset. Keep standalone pass
  // use conservative if an unresolved expression reaches this analysis.
  return call;
}

inline bool SunmmioLoweredShiftIdentitiesDiffer(const tir::CallNode *lhs,
                                                const tir::CallNode *rhs) {
  return lhs != rhs;
}

} // namespace tvm::tl

#endif // TVM_TL_TRANSFORM_COMMON_SUNMMIO_LOWERED_ALIAS_H_
