# Changelog

All notable user-facing changes to TileLang-Mesh are documented in this file.

The project follows [Semantic Versioning](https://semver.org/) for public releases. Because this is
beta software, minor releases may still contain explicitly documented compatibility changes.

## Unreleased

### Added

- SunMMIO A4E GEMM v2 supports FP32 accumulation with direct BF16 writeback to
  a separate output tile through `final_out` and `write_final_out`.
- SunMMIO frontend and SUVM code generation for NPU-IR 0.1.5 device library
  operations: `T.topk`, `T.exp_refined`, `T.log_refined`,
  `T.reciprocal_refined`, and `T.rsqrt_refined`.
- Layout inference, memory effects, synchronization, and pipeline scheduling
  support for these operations. Device library linking and execution belong to
  the downstream integration; this change does not add runtime library packaging.
- SunSim's `SymmetricTensorSpec.per_rank` supports different logical shapes across
  ranks when per-core capacities match and the device layouts map shared
  coordinates to the same offsets.
- SunMMIO `T.Tiles` accepts an exact per-loop `tile_size` in logical axis order.
  Omit it for automatic TileView inference. Incompatible sizes fail at compile
  time. See the [tile tuning guide](docs/sunmmio/sunmmio_tilelang_user_guide.md#35-tile-loop).
- The experimental SunMMIO option [`tl.sunmmio_delegate_tile_waits`](docs/sunmmio/sunmmio_tilelang_user_guide.md#experimental-tile-synchronization)
  lets NPU-IR place eligible waits for ordinary tile accesses, including in
  kernels with device library calls. It is off by default.
- SunMMIO can reuse one static mesh barrier for proven uniform full-line communication.
  [Configuration and ablation](docs/sunmmio/sync_ablation/README.md#static-full-mesh-barriers).
- SunMMIO can share a common barrier across compatible multicast transfers.
  [Configuration and ablation](docs/sunmmio/sync_ablation/README.md#shared-multicast-barriers).
- SunMMIO can overlap independent BF16 transfers with a tensor operation on the opposite banks.
  [Configuration and ablation](docs/sunmmio/sync_ablation/README.md#overlapping-tc-and-paired-transfers).
- SunMMIO can defer independent asynchronous waits past a local tile loop.
  [Configuration and ablation](docs/sunmmio/sync_ablation/README.md#deferring-independent-waits-past-tile-loops).

### Changed

- SunSim kernels that write to another rank's DRAM now require targets allocated
  through `SymmetricMemory.create`. Declare all remote targets and pass all kernels
  sharing the `CommGroup` before its first communication launch. The DRAM signal
  pool has a fixed capacity once allocated. See the
  [migration example](testing/python/sunmmio/inter_rank/README.md#sunsim-对称内存).
- SunMMIO kernels can overlap local work with SuComm initialization. In Direct
  mode, the compiler skips redundant send waits before submission and preserves
  waits that protect source buffers from early reuse.

### Fixed

- SunMMIO SRAM reuse recognizes complete batched matrix transfers and
  full single-participant gathers.
- Two-pass BF16 GEMM keeps a hoisted activation gather outside dynamic
  loops and replays local copies from RSRAM.
- SunMMIO narrow matrix tiles pack rows for broadcasts in either direction.
  Rank-reduced loops retain their vector axis after a logical axis swap.
- Automatic tile selection honors projected vector TileViews that require
  a matrix tile larger than the default budget.
- SunMMIO tile planning checks ZZ block boundaries for offset accesses.
- GEMM initialization preserves the accumulator clear when a loop bound reads
  mutable storage.

## [0.1.0] - 2026-09-04

### Highlights

- Initial public beta release of the `tilelang-mesh` Python distribution.
- Distributed-memory and mesh-aware TileLang extensions for placement, communication, layout, and
  code generation.
- SUNMMIO/SUVM backend integration for authorized source builds with NPU-IR access.
- English and Chinese SunMMIO kernel quick-start and user guides.

### Distribution

- Public GitHub Release wheels are built with `USE_SUNMMIO=ON`, package the required NPU-IR
  executables, and do not contain the access-controlled NPU-IR source tree.
- Python source distributions are deferred until the NPU-IR packaging and redistribution boundary
  has been resolved.
- CPython 3.12 or newer is required.
- Legacy CUDA and ROCm container definitions are not included; release artifacts target the
  SunMMIO/SUVM backend.
- Authorized users can enable SUNMMIO from a recursive source checkout.
- The distribution name is `tilelang-mesh`, while the import package remains `tilelang`.

### Known Limitations

- `tilelang-mesh` cannot safely coexist with the upstream `tilelang` distribution in one Python
  environment.
- GitHub-generated "Source code" archives omit required submodule content; use an attached release
  wheel or clone the repository.
- SUNMMIO builds require access to `SUNMMIO/NPU-IR` and may require an LLVM/MLIR source checkout.
- Exact supported Python, operating-system, architecture, and accelerator combinations are listed in
  the GitHub Release notes after artifact verification.
- The previously generated API reference is temporarily omitted because inherited docstrings do not
  yet pass a strict Sphinx build; the maintained guides remain available.

### Release Process

- The `v0.1.0` Tag, `VERSION`, distribution metadata, and `tilelang.__version__` must all resolve to
  `0.1.0` before this section receives a release date.
- Replace `Unreleased` with the publication date only after final wheel smoke tests pass.

[0.1.0]: https://github.com/SUNMMIO/Tilelang/releases/tag/v0.1.0
