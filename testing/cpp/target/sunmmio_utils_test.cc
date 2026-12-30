#include <gtest/gtest.h>

#include <limits>

#include "comm.h"
#include "layout/cute_layout.h"
#include "sunmmio_utils.h"
#include "tileview/tileview_planner_common.h"

namespace tvm {
namespace tl {
namespace {

Target MakeA4ETarget() {
  return Target("llvm -mcpu=sunmmio-a4e "
                "-mattr=device_mesh_nrow_4,device_mesh_ncol_4");
}

struct DirectTransferCase {
  SunmmioTransferMechanism mechanism;
  const char *src_scope;
  const char *dst_scope;
  bool supported;
};

TEST(SunmmioDirectTransferTest, A4EScopeAndMechanismMatrix) {
  const DirectTransferCase cases[] = {
      {SunmmioTransferMechanism::kLocalDma, "global", kSunmmioScopeRSRAM, true},
      {SunmmioTransferMechanism::kLocalDma, "global", kSunmmioScopeWSRAM, true},
      {SunmmioTransferMechanism::kLocalDma, "global", kSunmmioScopeASRAM,
       false},
      {SunmmioTransferMechanism::kLocalDma, kSunmmioScopeRSRAM, "global", true},
      {SunmmioTransferMechanism::kLocalDma, kSunmmioScopeRSRAM,
       kSunmmioScopeASRAM, true},
      {SunmmioTransferMechanism::kLocalDma, kSunmmioScopeRSRAM,
       kSunmmioScopeWSRAM, true},
      {SunmmioTransferMechanism::kLocalDma, kSunmmioScopeRSRAM,
       kSunmmioScopeRSRAM, true},
      {SunmmioTransferMechanism::kTile, kSunmmioScopeRSRAM, kSunmmioScopeRSRAM,
       true},
      {SunmmioTransferMechanism::kTile, "global", kSunmmioScopeRSRAM, false},
      {SunmmioTransferMechanism::kHLink, kSunmmioScopeRSRAM, kSunmmioScopeASRAM,
       true},
      {SunmmioTransferMechanism::kHLink, kSunmmioScopeRSRAM, kSunmmioScopeRSRAM,
       true},
      {SunmmioTransferMechanism::kHLink, "global", kSunmmioScopeRSRAM, false},
      {SunmmioTransferMechanism::kHLink, kSunmmioScopeRSRAM, kSunmmioScopeWSRAM,
       false},
      {SunmmioTransferMechanism::kVLink, "global", kSunmmioScopeWSRAM, true},
      {SunmmioTransferMechanism::kVLink, "global", kSunmmioScopeRSRAM, true},
      {SunmmioTransferMechanism::kVLink, kSunmmioScopeRSRAM, kSunmmioScopeWSRAM,
       true},
      {SunmmioTransferMechanism::kVLink, kSunmmioScopeRSRAM, kSunmmioScopeRSRAM,
       true},
      {SunmmioTransferMechanism::kVLink, "global", kSunmmioScopeASRAM, false},
  };

  Target target = MakeA4ETarget();
  for (const DirectTransferCase &test_case : cases) {
    EXPECT_EQ(
        SupportsSunmmioDirectTransfer(target, test_case.mechanism,
                                      test_case.src_scope, DataType::Float(16),
                                      test_case.dst_scope, DataType::Float(16)),
        test_case.supported);
  }
}

TEST(SunmmioDirectTransferTest, A4EDTypePolicy) {
  Target target = MakeA4ETarget();

  EXPECT_FALSE(SupportsSunmmioDirectTransfer(
      target, SunmmioTransferMechanism::kLocalDma, kSunmmioScopeRSRAM,
      DataType::Float(32), "global", DataType::Float(16)));
  EXPECT_FALSE(SupportsSunmmioDirectTransfer(
      target, SunmmioTransferMechanism::kHLink, kSunmmioScopeRSRAM,
      DataType::Float(32), kSunmmioScopeRSRAM, DataType::Float(16)));
  EXPECT_FALSE(SupportsSunmmioDirectTransfer(
      target, SunmmioTransferMechanism::kVLink, kSunmmioScopeRSRAM,
      DataType::Float(32), kSunmmioScopeRSRAM, DataType::Float(16)));
  EXPECT_TRUE(SupportsSunmmioDirectTransfer(
      target, SunmmioTransferMechanism::kTile, kSunmmioScopeRSRAM,
      DataType::Float(32), kSunmmioScopeRSRAM, DataType::Float(16)));
}

TEST(SunmmioDirectTransferTest, A4EDirectCopyUsesSupportedMechanism) {
  Target target = MakeA4ETarget();

  EXPECT_TRUE(SupportsSunmmioDirectCopy(target, "global", DataType::Float(16),
                                        kSunmmioScopeRSRAM,
                                        DataType::Float(16)));
  EXPECT_TRUE(SupportsSunmmioDirectCopy(target, kSunmmioScopeRSRAM,
                                        DataType::Float(32), kSunmmioScopeRSRAM,
                                        DataType::Float(16)));
  EXPECT_FALSE(SupportsSunmmioDirectCopy(target, "global", DataType::Float(32),
                                         kSunmmioScopeRSRAM,
                                         DataType::Float(16)));
  EXPECT_FALSE(
      SupportsSunmmioDirectCopy(target, kSunmmioScopeASRAM, DataType::Float(16),
                                kSunmmioScopeRSRAM, DataType::Float(16)));
}

TEST(SunmmioDirectTransferTest, MXContainersUseDmaAndCannotImplicitlyCast) {
  Target target = MakeA4ETarget();
  const DataType mx_types[] = {DataType(DataType::kCustomBegin, 8, 1),
                               DataType(DataType::kCustomBegin + 1, 4, 1)};
  for (DataType mx : mx_types) {
    EXPECT_FALSE(SupportsSunmmioDirectTransfer(
        target, SunmmioTransferMechanism::kTile, kSunmmioScopeRSRAM, mx,
        kSunmmioScopeRSRAM, mx));
    EXPECT_TRUE(SupportsSunmmioDirectTransfer(
        target, SunmmioTransferMechanism::kLocalDma, kSunmmioScopeRSRAM, mx,
        kSunmmioScopeRSRAM, mx));
    EXPECT_TRUE(SupportsSunmmioDirectCopy(target, kSunmmioScopeRSRAM, mx,
                                          kSunmmioScopeRSRAM, mx));
    for (DataType other : {DataType::Float(16), mx_types[0], mx_types[1]}) {
      if (other == mx)
        continue;
      EXPECT_FALSE(SupportsSunmmioDirectCopy(target, kSunmmioScopeRSRAM, mx,
                                             kSunmmioScopeRSRAM, other));
      EXPECT_FALSE(SupportsSunmmioDirectCopy(target, kSunmmioScopeRSRAM, other,
                                             kSunmmioScopeRSRAM, mx));
    }
  }
}

TEST(SunmmioDirectTransferTest, A4EMapsCommunicationDirectionsToLinks) {
  Target target = MakeA4ETarget();

  EXPECT_FALSE(SupportsSunmmioDirectCommunication(
      target, CommunicationDirections::kHorizontal, "global",
      DataType::Float(16), kSunmmioScopeRSRAM, DataType::Float(16)));
  EXPECT_TRUE(SupportsSunmmioDirectCommunication(
      target, CommunicationDirections::kVertical, "global", DataType::Float(16),
      kSunmmioScopeRSRAM, DataType::Float(16)));
  EXPECT_FALSE(SupportsSunmmioDirectCommunication(
      target, CommunicationDirections::kHorizontalAndVertical, "global",
      DataType::Float(16), kSunmmioScopeRSRAM, DataType::Float(16)));
  EXPECT_TRUE(SupportsSunmmioDirectCommunication(
      target, CommunicationDirections::kHorizontalAndVertical,
      kSunmmioScopeRSRAM, DataType::Float(16), kSunmmioScopeRSRAM,
      DataType::Float(16)));
}

TEST(SunmmioStoreRegionTest, LayoutProofUsesCoveredModeSpan) {
  auto layout = [](PrimExpr stride) {
    return CuteLayout({5, 4096}, {5, 128, 32}, {stride, 1, 128}, {1, 2});
  };
  EXPECT_FALSE(HasInjectiveSunmmioLayout(layout(3968)));
  EXPECT_TRUE(HasInjectiveSunmmioLayout(layout(4096)));
  EXPECT_TRUE(HasInjectiveSunmmioLayout(layout(4224)));
  EXPECT_FALSE(HasInjectiveSunmmioLayout(layout(tir::Var("stride"))));
  EXPECT_FALSE(
      HasInjectiveSunmmioLayout(CuteLayout({5, 32}, {5, 64}, {32, 1}, {1, 1})));
}

TEST(SunmmioStoreRegionTest, DynamicTileRowsMustCoverInnerSpan) {
  tir::Var rows("rows"), stride("stride");
  auto layout = [&](PrimExpr step) {
    return CuteLayout({rows * 32, 64}, {32, rows, 32, 2}, {32, step, 1, 1024},
                      {2, 2});
  };
  EXPECT_TRUE(HasInjectiveSunmmioLayout(layout(2048)));
  EXPECT_TRUE(HasInjectiveSunmmioLayout(layout(2176)));
  EXPECT_FALSE(HasInjectiveSunmmioLayout(layout(1920)));
  EXPECT_FALSE(HasInjectiveSunmmioLayout(layout(stride)));
  EXPECT_FALSE(HasInjectiveSunmmioLayout(
      layout(IntImm(DataType::Int(64), int64_t{1} << 34))));
}

TEST(SunmmioStoreRegionTest, DynamicVectorRequiresKnownUnitStride) {
  tir::Var n("n"), stride("stride");
  auto vector = [&](PrimExpr step) {
    return CuteLayout({n}, {n}, {step}, {1});
  };
  EXPECT_TRUE(HasInjectiveSunmmioLayout(vector(1)));
  EXPECT_FALSE(HasInjectiveSunmmioLayout(vector(0)));
  EXPECT_FALSE(HasInjectiveSunmmioLayout(vector(stride)));
  EXPECT_FALSE(
      HasInjectiveSunmmioLayout(CuteLayout({2, n}, {2, n}, {32, 1}, {1, 1})));
}

TEST(SunmmioStoreRegionTest, OnlyIndependentOuterCoordinatesStayExact) {
  auto config = GetSunmmioTileProcessorConfig(MakeA4ETarget());
  auto buf =
      tir::decl_buffer({2, 2, 32}, DataType::Float(32), "buf", "shared.rsram");
  tir::Var group("group"), lane("lane");
  auto footprint = [&](int stride, int width) {
    CuteLayout layout(buf->shape, {2, 32, 1, 32, 1},
                      {stride, 32, 2048, 1, 2048}, {1, 2, 2});
    tir::Region exact;
    GetSunmmioScalarTileAccessRegion(buf, {group, 0, lane}, {{buf, layout}},
                                     config, nullptr, nullptr, {0, 0, width},
                                     &exact);
    return exact;
  };
  auto exact = footprint(1024, 32);
  ASSERT_EQ(exact.size(), 3U);
  EXPECT_TRUE(StructuralEqual()(exact[0]->min, cast(DataType::Int(64), group)));
  EXPECT_TRUE(tir::is_one(exact[0]->extent));
  EXPECT_EQ(Downcast<IntImm>(exact[2]->extent)->value, 32);
  EXPECT_TRUE(footprint(32, 32).empty());  // Slots alias in the covered layout.
  EXPECT_TRUE(footprint(1024, 4).empty()); // Physical carrier is wider.
}

TEST(SunmmioTileChunkAlignmentTest, LargeStaticExtentsDoNotOverflow) {
  constexpr int kMaxExtent = std::numeric_limits<int>::max();

  EXPECT_FALSE(IsTileChunkRsramAligned(kMaxExtent, kMaxExtent, 32, 64));
  EXPECT_TRUE(IsTileChunkRsramAligned(kMaxExtent, kMaxExtent - 15, 32, 64));
  EXPECT_TRUE(IsTileChunkRsramAligned(kMaxExtent, kMaxExtent - 7, 32, 96));
}

} // namespace
} // namespace tl
} // namespace tvm
