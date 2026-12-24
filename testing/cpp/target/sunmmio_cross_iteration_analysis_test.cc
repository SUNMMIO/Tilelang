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
