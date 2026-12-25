#include <gtest/gtest.h>

#include "target/sunmmio_cross_iteration_analysis.h"

namespace tvm {
namespace tl {
namespace {

using namespace tir;

class CrossIterationTest : public ::testing::Test {
protected:
  Var i{"i"}, offset{"offset"};
  Buffer buf = decl_buffer({4096}, DataType::Int(32), "buf");
  For loop{i, 1, 4, ForKind::kSerial, Evaluate(0)};

  BufferRegion Slice(PrimExpr start, int width = 1) const {
    return BufferRegion(buf, {Range::FromMinExtent(start, width)});
  }
  bool Prove(PrimExpr start, int x = 1, int y = 1) const {
    return CanProveDisjointAcrossIterations(
        Slice(start, x), Slice(start, y),
        {*loop.get(), {{offset, Range::FromMinExtent(0, 4)}}});
  }
};

TEST_F(CrossIterationTest, FixedStrideAndExtent) {
  EXPECT_TRUE(Prove(i));
  EXPECT_TRUE(Prove(i + 3));
  EXPECT_TRUE(Prove(i * 128 + offset, 128, 64));
  EXPECT_FALSE(Prove(i * 128, 129, 64));
  EXPECT_FALSE(Prove(i * 128, 64, 129));
  EXPECT_FALSE(Prove(offset));
  EXPECT_FALSE(CanProveDisjointAcrossIterations(Slice(i), Slice(i - 1),
                                                {*loop.get(), {}}));
}

TEST_F(CrossIterationTest, RotationAcrossAllEarlierIterations) {
  EXPECT_TRUE(Prove(floormod(i + offset, 4)));
  EXPECT_TRUE(Prove(floormod(offset + i, 5) * 32, 32, 32));
  EXPECT_FALSE(Prove(floormod(i + offset, 3)));
  EXPECT_FALSE(Prove(floormod(i * 2, 4)));
  EXPECT_FALSE(Prove(floormod(i, 4), 2, 2));
  EXPECT_FALSE(Prove(floormod(i + Var("inner"), 4)));
}

TEST_F(CrossIterationTest, DistanceMustBeStrictlyLessThanPeriod) {
  auto prove = [&](int period, int distance, int width = 32) {
    auto region = Slice(floormod(i, period) * 32, width);
    return CanProveDisjointAcrossIterations(region, region,
                                            {*loop.get(), {}, distance});
  };
  EXPECT_TRUE(prove(2, 1));
  EXPECT_TRUE(prove(3, 2));
  EXPECT_FALSE(prove(2, 2));
  EXPECT_FALSE(prove(1, 1));
  EXPECT_FALSE(prove(2, 1, 33));
  EXPECT_FALSE(prove(2, 0));
  EXPECT_FALSE(prove(2, -1));
  EXPECT_TRUE(prove(4, 8)); // Loop bounds still limit the distance to three.
}

TEST_F(CrossIterationTest, DistanceDoesNotNarrowTheIterationDomain) {
  // Consecutive iterations 3 and 4 wrap from 255 to 0, both slot 0 mod 3.
  auto start = floormod(Cast(DataType::UInt(8), i + 252), 3);
  auto region = Slice(start);
  EXPECT_FALSE(
      CanProveDisjointAcrossIterations(region, region, {*loop.get(), {}, 1}));
}

TEST_F(CrossIterationTest, LinearizedSlotsAcrossDifferentOwners) {
  Var peer("peer");
  auto owner = floormod(peer, 8);
  EXPECT_TRUE(Prove(owner * 4 + i));
  EXPECT_TRUE(Prove(i + 4 * owner));
  EXPECT_TRUE(Prove((owner * 4 + i) * 32, 32, 32));
  EXPECT_FALSE(Prove(owner * 3 + i));
  EXPECT_FALSE(Prove(owner * 4 + i, 2, 2));
  EXPECT_FALSE(Prove(floormod(owner * 4 + i, 3)));
  EXPECT_FALSE(Prove(Cast(DataType::UInt(8), owner * 85 + i)));

  auto slot = Slice(owner * 3 + i);
  EXPECT_TRUE(
      CanProveDisjointAcrossIterations(slot, slot, {*loop.get(), {}, 2}));
  EXPECT_FALSE(
      CanProveDisjointAcrossIterations(slot, slot, {*loop.get(), {}, 3}));
}

TEST_F(CrossIterationTest, OuterOffsetMustBeInvariant) {
  auto slot = Slice(floormod(i, 4) * 3 + offset);
  EXPECT_TRUE(CanProveDisjointAcrossIterations(
      slot, slot, {*loop.get(), {{offset, Range::FromMinExtent(0, 3)}}}));
  EXPECT_FALSE(CanProveDisjointAcrossIterations(slot, slot, {*loop.get(), {}}));
}

TEST_F(CrossIterationTest, IndependentOffsetsWithinBlocks) {
  IterationDomain domain{*loop.get(), {}};
  Var peer("peer");
  auto send = Slice(i * 128 + floormod(peer, 4) * 32, 32);
  auto write = Slice(32 * offset + 128 * i, 32);
  EXPECT_FALSE(CanProveDisjointAcrossIterations(send, write, domain));
  domain.bounds.Set(offset, arith::ConstIntBound(0, 3));
  EXPECT_TRUE(CanProveDisjointAcrossIterations(send, write, domain));
  EXPECT_TRUE(CanProveDisjointAcrossIterations(write, send, domain));
  EXPECT_TRUE(
      CanProveDisjointAcrossIterations(send, Slice(i * 128, 128), domain));
  EXPECT_TRUE(CanProveDisjointAcrossIterations(write, write, domain));
  EXPECT_FALSE(CanProveDisjointAcrossIterations(
      send, Slice(i * 128 + 32 * offset, 33), domain));
  EXPECT_FALSE(
      CanProveDisjointAcrossIterations(send, Slice(i * 64 + offset), domain));
  EXPECT_FALSE(CanProveDisjointAcrossIterations(
      send, Slice(Cast(DataType::UInt(8), i * 128 + offset)), domain));
  domain.bounds.Set(offset, arith::ConstIntBound(0, 4));
  EXPECT_FALSE(CanProveDisjointAcrossIterations(write, send, domain));
  domain.bounds.Set(offset, arith::ConstIntBound(-1, 3));
  EXPECT_FALSE(CanProveDisjointAcrossIterations(send, write, domain));
}

TEST_F(CrossIterationTest, BoundedDoesNotMeanInvariant) {
  IterationDomain domain{*loop.get(), {}};
  domain.bounds.Set(offset, arith::ConstIntBound(0, 3));
  auto shifted = Slice(i + offset);
  EXPECT_FALSE(CanProveDisjointAcrossIterations(shifted, shifted, domain));
  auto wrapped = Slice(floormod(i + offset, 4));
  EXPECT_FALSE(CanProveDisjointAcrossIterations(wrapped, wrapped, domain));
}

TEST_F(CrossIterationTest, PhysicalViewsAndMultipleDimensions) {
  Buffer matrix = decl_buffer({8, 32}, DataType::Int(32), "matrix");
  auto row = Range::FromMinExtent(i, 1);
  BufferRegion read(matrix, {row, Range::FromMinExtent(0, 32)});
  BufferRegion write(matrix, {row, Range::FromMinExtent(16, 16)});
  EXPECT_TRUE(CanProveDisjointAcrossIterations(read, write, {*loop.get(), {}}));
  auto view = matrix;
  view.CopyOnWrite()->elem_offset = 32;
  EXPECT_FALSE(CanProveDisjointAcrossIterations(
      read, BufferRegion(view, write->region), {*loop.get(), {}}));
  view.CopyOnWrite()->strides = {1, 1};
  BufferRegion strided(view, read->region);
  EXPECT_FALSE(
      CanProveDisjointAcrossIterations(strided, strided, {*loop.get(), {}}));
}

TEST_F(CrossIterationTest, ExplicitStridesMustBeProvablyCompact) {
  auto prove = [&](PrimExpr stride) {
    Buffer matrix = decl_buffer({8, 32}, DataType::Int(32), "matrix");
    matrix.CopyOnWrite()->strides = {stride, 1};
    BufferRegion row(matrix,
                     {Range::FromMinExtent(i, 1), Range::FromMinExtent(0, 32)});
    return CanProveDisjointAcrossIterations(row, row, {*loop.get(), {}});
  };
  EXPECT_TRUE(prove(32));
  EXPECT_FALSE(prove(16));
  EXPECT_FALSE(prove(64));
  EXPECT_FALSE(prove(Var("stride")));
}

TEST_F(CrossIterationTest, OpaqueOrWrappingIndex) {
  EXPECT_FALSE(Prove(BufferLoad(buf, {i})));
  EXPECT_FALSE(Prove(Cast(DataType::UInt(8), i * 128)));
  EXPECT_FALSE(Prove(floormod(i + INT32_MAX - 2, 4)));
  EXPECT_FALSE(Prove(floormod(i + offset, 2)));
  For nonunit(i, 1, 4, ForKind::kSerial, Evaluate(0), std::nullopt, {},
              PrimExpr(2));
  auto slot = Slice(floormod(i, 4));
  EXPECT_FALSE(
      CanProveDisjointAcrossIterations(slot, slot, {*nonunit.get(), {}}));
}

} // namespace
} // namespace tl
} // namespace tvm
