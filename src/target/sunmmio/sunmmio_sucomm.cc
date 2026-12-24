#include <sucomm/host.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/ir/expr.h>
#include <tvm/runtime/logging.h>

#include <array>

namespace tvm::tl {
namespace {

// Use SuComm's host header so the control blocks match the device library ABI.
ffi::Bytes MakeSuCommControlBlocks(int rank, ffi::Array<Integer> heaps,
                                   ffi::Array<Integer> apertures) {
  using namespace sucomm;
  using namespace sucomm::platform::a4e;

  const size_t ranks = heaps.size();
  ICHECK_GE(ranks, 2U);
  ICHECK_LE(ranks, static_cast<size_t>(SUCOMM_MAX_PES));
  ICHECK_GE(rank, 0);
  ICHECK_LT(static_cast<size_t>(rank), ranks);
  ICHECK_EQ(apertures.size(), ranks * csg_count);

  std::array<shmem::dram_device_control, compute_core_count> controls{};
  for (uint32_t core = 0; core < compute_core_count; ++core) {
    auto &control = controls[core];
    control.device.my_pe = rank;
    control.device.n_pes = ranks;
    for (size_t peer = 0; peer < ranks; ++peer) {
      control.device.peer_heap_bases[peer] = heaps[peer].IntValue();
      control.device.pcie_apertures[peer] =
          apertures[peer * csg_count + core / cores_per_csg].IntValue();
    }
    shmem::build_control_descriptors(control, heaps[rank].IntValue(), core);
  }
  return ffi::Bytes(reinterpret_cast<const char *>(controls.data()),
                    controls.size() * sizeof(controls[0]));
}

TVM_FFI_STATIC_INIT_BLOCK() {
  ffi::reflection::GlobalDef()
      .def("tl.MakeSuCommControlBlocks", MakeSuCommControlBlocks)
      .def("tl.SuCommHeapLayout", []() -> ffi::Array<Integer> {
        // Each DRAM signal fetch reads a full aligned ODMA block.
        return {Integer(sucomm::shmem::managed_begin),
                Integer(static_cast<int>(
                    sucomm::platform::a4e::odma_dram_alignment))};
      });
}

} // namespace
} // namespace tvm::tl
