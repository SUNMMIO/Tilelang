#pragma once

/*!
 * \file attr.h
 * \brief Check attributes of the IR
 */

namespace tvm {
namespace tl {

constexpr const char *MainBlockName = "tilelang_root";

constexpr const char *tilelang_is_cpu_kernel_frame =
    "tilelang.is_cpu_kernel_frame";

namespace attr {
// Marks a block whose predicate came from an explicit user-facing T.where.
constexpr const char *kExplicitWhere = "tilelang.explicit_where";

// Attributes to mark CUDA sync calls
constexpr const char *kHasTriggerLaunch = "has_cuda_pdl_trigger";
constexpr const char *kHasGridSync = "has_cuda_pdl_sync";

// ---- annotations to indicate the loop is a tile-level loop ----
/*
 * When tile_level_loop is True  -> no loop-carried dependency,
 * when False -> loop carries dependency (e.g. reduction)
 */
constexpr const char *tile_level_loop = "tile.loop_parallel";
// Marks the outermost raw loop of a T.Tiles scope and stores the logical
// iteration domain before legalization.
constexpr const char *kTileDomain = "tile.domain";
constexpr const char *kTileLoopStage = "tile.loop_stage";
constexpr const char *kSunmmioCarrierAccess = "sunmmio.carrier_access";
// Requests unroll counts on materialized T.Tiles loops.
constexpr const char *kTileLoopUnroll = "tile.loop_unroll";
constexpr const char *kTileLoopUnrollAndJam = "tile.loop_unroll_and_jam";
// A scalar T.Tiles fallback that codegen may group by physical tile.
constexpr const char *kScalarTileReuse = "tile.scalar_reuse";

// ---- these attrs will be added / normalized by legalize_tiles_loop pass ----
// On an initial T.Tiles root, tile.tile_size optionally requests exact extents
// in logical domain order. Legalization replaces it with the selected extents
// in execution-axis order, dropping any serial dimensions.
constexpr const char *tile_tile_size = "tile.tile_size";
// Explicit execution-axis mapping for a planned T.Tiles scope:
//   tile.execution_domain_axes[k] gives the logical domain axis bound to
//   execution axis k. Together with tile.tile_size, this means:
//     tile.tile_size[k] applies to domain axis tile.execution_domain_axes[k].
//   tile.execution_axis on a legalized loop marks that loop as the carrier of
//   execution axis k.
// Example:
//   for j, i in T.Tiles([N, M]) with accesses A[i, j] may infer
//     tile.execution_domain_axes = [1, 0]
//   meaning execution axis 0 uses domain axis 1 (i), and execution axis 1
//   uses domain axis 0 (j).
constexpr const char *tile_execution_domain_axes = "tile.execution_domain_axes";
constexpr const char *tile_execution_axis = "tile.execution_axis";

// ---- these attrs are added by the tiles_loop pass ----
// Marks the outermost tile.execution loop — codegen entry point for a tile
// scope
constexpr const char *tile_scope_entry = "tile.scope_entry";
// Marks generated inner loops (ki, kj) that iterate within a single tile
constexpr const char *tile_interior = "tile.interior";
// Which axis of the tile shape this interior loop corresponds to (0, 1, ...)
constexpr const char *tile_interior_axis = "tile.interior_axis";

// Marks an RSRAM buffer data var as a reduction temporary lowered to an SSA
// tile register by the SunMMIO backend.  The integer value is a
// ReduceRegisterTempRole.
constexpr const char *kSunmmioReduceRegisterTemp =
    "tile.sunmmio_reduce_register_temp";

// Planned SUVM tile_view metadata carried by tl.tileop.region.
constexpr const char *kSunmmioRegionTiledDims = "sunmmio.region_tiled_dims";
constexpr const char *kSunmmioRegionViewShape = "sunmmio.region_view_shape";
} // namespace attr

enum class TileLoopStage : int {
  kInitial = 0,
  kLegalized = 1,
  kTiled = 2,
  kConsumed = 3,
};

enum class ReduceRegisterTempRole : int {
  kAccumulator = 1,
  kResult = 2,
};

} // namespace tl
} // namespace tvm
