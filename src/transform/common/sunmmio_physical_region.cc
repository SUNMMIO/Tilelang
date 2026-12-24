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

#include "sunmmio_physical_region.h"

#include <tvm/arith/int_set.h>
#include <tvm/tir/op.h>

#include <cstdint>
#include <vector>

namespace tvm::tl {
namespace {

PrimExpr AsI64(const PrimExpr &value) {
  if (value.dtype() == DataType::Int(64)) {
    return value;
  }
  return tir::Cast(DataType::Int(64), value);
}

std::optional<std::vector<PrimExpr>> ElementStrides(const tir::Buffer &buffer) {
  size_t rank = buffer->shape.size();
  std::vector<PrimExpr> strides(rank);
  if (!buffer->strides.empty()) {
    if (buffer->strides.size() != rank) {
      return std::nullopt;
    }
    for (size_t i = 0; i < rank; ++i) {
      strides[i] = AsI64(buffer->strides[i]);
    }
    return strides;
  }

  PrimExpr stride = tir::make_const(DataType::Int(64), 1);
  for (size_t i = rank; i != 0; --i) {
    strides[i - 1] = stride;
    stride = stride * AsI64(buffer->shape[i - 1]);
  }
  return strides;
}

} // namespace

std::optional<SunmmioPhysicalRegion>
NormalizeSunmmioPhysicalRegion(const tir::BufferRegion &region,
                               const PrimExpr &extra_byte_offset,
                               arith::Analyzer *analyzer) {
  const tir::Buffer &buffer = region->buffer;
  if (!analyzer || region->region.size() != buffer->shape.size() ||
      buffer->dtype.is_void() || buffer->dtype.is_handle()) {
    return std::nullopt;
  }

  int64_t element_bits = static_cast<int64_t>(buffer->dtype.bits()) *
                         static_cast<int64_t>(buffer->dtype.lanes());
  if (element_bits <= 0) {
    return std::nullopt;
  }
  std::optional<std::vector<PrimExpr>> strides = ElementStrides(buffer);
  if (!strides) {
    return std::nullopt;
  }

  PrimExpr linear_element = buffer->elem_offset.defined()
                                ? AsI64(buffer->elem_offset)
                                : tir::make_const(DataType::Int(64), 0);
  ffi::Map<tir::Var, arith::IntSet> domains;
  for (size_t i = 0; i < region->region.size(); ++i) {
    const Range &range = region->region[i];
    PrimExpr extent = AsI64(range->extent);
    if (analyzer->CanProve(extent <= 0)) {
      return std::nullopt;
    }
    tir::Var index("physical_region_index", DataType::Int(64));
    domains.Set(index, arith::IntSet::FromRange(
                           Range::FromMinExtent(AsI64(range->min), extent)));
    linear_element = linear_element + index * (*strides)[i];
  }

  arith::IntSet element_set = arith::EvalSet(linear_element, domains);
  if (!element_set.HasLowerBound() || !element_set.HasUpperBound()) {
    return std::nullopt;
  }
  PrimExpr eight = tir::make_const(DataType::Int(64), 8);
  PrimExpr extra_bits = extra_byte_offset.defined()
                            ? AsI64(extra_byte_offset) * eight
                            : tir::make_const(DataType::Int(64), 0);
  PrimExpr bits = tir::make_const(DataType::Int(64), element_bits);
  PrimExpr min_bit = analyzer->Simplify(element_set.min() * bits + extra_bits);
  PrimExpr max_bit =
      analyzer->Simplify((element_set.max() + 1) * bits + extra_bits);
  return SunmmioPhysicalRegion{buffer->data, min_bit, max_bit};
}

std::optional<SunmmioPhysicalRegion> NormalizeSunmmioLayoutPhysicalRegion(
    const tir::BufferRegion &region, const Layout &layout,
    const tir::Var &storage_root, int64_t base_byte_offset,
    const PrimExpr &extra_byte_offset, arith::Analyzer *analyzer) {
  const tir::Buffer &buffer = region->buffer;
  if (!analyzer || !layout.defined() ||
      region->region.size() != buffer->shape.size() ||
      layout->InputDim() != region->region.size() || layout->OutputDim() != 1 ||
      buffer->dtype.is_void() || buffer->dtype.is_handle() ||
      (buffer->elem_offset.defined() &&
       !analyzer->CanProveEqual(buffer->elem_offset, 0))) {
    return std::nullopt;
  }

  int64_t element_bits = static_cast<int64_t>(buffer->dtype.bits()) *
                         static_cast<int64_t>(buffer->dtype.lanes());
  if (element_bits <= 0 || base_byte_offset < 0) {
    return std::nullopt;
  }

  Array<PrimExpr> indices;
  ffi::Map<tir::Var, arith::IntSet> domains;
  Array<PrimExpr> layout_vars = layout->GetForwardVars();
  for (size_t i = 0; i < region->region.size(); ++i) {
    const Range &range = region->region[i];
    DataType index_dtype = layout_vars[i].dtype();
    PrimExpr extent = tir::Cast(index_dtype, range->extent);
    if (analyzer->CanProve(extent <= tir::make_zero(index_dtype))) {
      return std::nullopt;
    }
    tir::Var index("layout_physical_region_index", index_dtype);
    indices.push_back(index);
    domains.Set(index, arith::IntSet::FromRange(Range::FromMinExtent(
                           tir::Cast(index_dtype, range->min), extent)));
  }

  Array<PrimExpr> physical = layout->Forward(indices);
  if (physical.size() != 1) {
    return std::nullopt;
  }
  arith::IntSet element_set = arith::EvalSet(AsI64(physical[0]), domains);
  if (!element_set.HasLowerBound() || !element_set.HasUpperBound()) {
    return std::nullopt;
  }
  PrimExpr eight = tir::make_const(DataType::Int(64), 8);
  PrimExpr base_bits =
      tir::make_const(DataType::Int(64), base_byte_offset) * eight;
  PrimExpr extra_bits = extra_byte_offset.defined()
                            ? AsI64(extra_byte_offset) * eight
                            : tir::make_const(DataType::Int(64), 0);
  PrimExpr bits = tir::make_const(DataType::Int(64), element_bits);
  PrimExpr min_bit =
      analyzer->Simplify(base_bits + extra_bits + element_set.min() * bits);
  PrimExpr max_bit = analyzer->Simplify(base_bits + extra_bits +
                                        (element_set.max() + 1) * bits);
  return SunmmioPhysicalRegion{storage_root, min_bit, max_bit};
}

bool CanProveSunmmioPhysicalRegionsDisjoint(const SunmmioPhysicalRegion &lhs,
                                            const SunmmioPhysicalRegion &rhs,
                                            arith::Analyzer *analyzer) {
  if (!lhs.storage_root.same_as(rhs.storage_root)) {
    return true;
  }
  return analyzer && (analyzer->CanProve(lhs.max_bit <= rhs.min_bit) ||
                      analyzer->CanProve(rhs.max_bit <= lhs.min_bit));
}

} // namespace tvm::tl
