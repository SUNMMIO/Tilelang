/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership. The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License. You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied. See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

#ifndef TVM_TL_TRANSFORM_COMMON_SUNMMIO_PHYSICAL_REGION_H_
#define TVM_TL_TRANSFORM_COMMON_SUNMMIO_PHYSICAL_REGION_H_

#include "../../layout/layout.h"

#include <tvm/arith/analyzer.h>
#include <tvm/tir/stmt.h>

#include <optional>

namespace tvm::tl {

struct SunmmioPhysicalRegion {
  tir::Var storage_root;
  // Conservative half-open bit interval [min_bit, max_bit).
  PrimExpr min_bit;
  PrimExpr max_bit;
};

std::optional<SunmmioPhysicalRegion>
NormalizeSunmmioPhysicalRegion(const tir::BufferRegion &region,
                               const PrimExpr &extra_byte_offset,
                               arith::Analyzer *analyzer);

std::optional<SunmmioPhysicalRegion> NormalizeSunmmioLayoutPhysicalRegion(
    const tir::BufferRegion &region, const Layout &layout,
    const tir::Var &storage_root, int64_t base_byte_offset,
    const PrimExpr &extra_byte_offset, arith::Analyzer *analyzer);

bool CanProveSunmmioPhysicalRegionsDisjoint(const SunmmioPhysicalRegion &lhs,
                                            const SunmmioPhysicalRegion &rhs,
                                            arith::Analyzer *analyzer);

} // namespace tvm::tl

#endif // TVM_TL_TRANSFORM_COMMON_SUNMMIO_PHYSICAL_REGION_H_
