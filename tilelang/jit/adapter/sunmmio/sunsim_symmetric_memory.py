"""Model a SuComm heap with consecutive, independently staged SunSim slots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import copy
from ctypes import c_int64
from typing import Any

import numpy as np

from tilelang import tvm

from .symmetric_memory import SymmetricMemory, SymmetricTensorSpec


def _allocate_slots(device, specs):
    return tuple(device.global_tensor(s.shape_for_rank(device.index), s.dtype, placement=s.placement, layout=s.layout) for s in specs)


def _check_existing_slots(group):
    # A failed global_tensor can advance the rank cursor without recording a
    # tensor. A later declaration would then skip or collide with a slot.
    slots = group._tensor_slots
    counts = [0] * len(group)
    error = "Inconsistent SunSim tensor slots. Recreate the CommGroup before declaring symmetric memory."
    for tensor in group._tensors:
        rank, slot = tensor.device, tensor.slot
        if not 0 <= rank < len(group) or slot != counts[rank] or slot >= len(slots) or slots[slot] != (tensor.addr, tensor.local_bytes):
            raise ValueError(error)
        counts[rank] += 1
    if max(counts) != len(slots) or any(group._declared.get(rank, 0) != count for rank, count in enumerate(counts)):
        raise ValueError(error)
    if len(set(counts)) != 1:
        raise ValueError("Declare symmetric memory before unmatched ordinary tensor slots.")


class SunsimSymmetricMemory(SymmetricMemory):
    """Native GlobalTensors stay owned, staged and collected by CommGroup."""

    @classmethod
    def build(
        cls, group, signal_count: int, tensors: Mapping[str, SymmetricTensorSpec], heap_bytes: int | None = None
    ) -> SunsimSymmetricMemory:
        import sunsim

        if not isinstance(group, sunsim.CommGroup) or len(group) < 2:
            raise ValueError("Symmetric memory requires a multi-chip sunsim.CommGroup.")
        if getattr(group, "_tilelang_symmetric_memory", None) is not None:
            raise ValueError("This CommGroup already has symmetric memory. Declare all tensors and kernels together.")

        _check_existing_slots(group)

        cores = sunsim.commgroup.MESH_CORES
        prefix, alignment = map(int, tvm.ffi.get_global_func("tl.SuCommHeapLayout")())
        specs = [SymmetricTensorSpec((cores, prefix), np.uint8, sunsim.S16(0))]
        if signal_count:
            # Each 64-bit signal fetch reads the entire aligned ODMA block.
            size = signal_count * np.dtype(np.uint64).itemsize
            pool_bytes = (size + alignment - 1) // alignment * alignment
            specs.append(SymmetricTensorSpec((cores, pool_bytes), np.uint8, sunsim.S16(0)))
        specs.extend(tensors.values())

        # Replay every rank on a copy of the live allocator. SunSim checks
        # equal per-core sizes when later ranks declare the same slot.
        probe_group = sunsim.CommGroup(devices=len(group))
        probe_group._dram = copy(group._dram)
        probe = _allocate_slots(probe_group[0], specs)
        for rank in range(1, len(group)):
            _allocate_slots(probe_group[rank], specs)
        required = probe[-1].addr + probe[-1].local_bytes - probe[0].addr - prefix
        if heap_bytes is not None and required > heap_bytes:
            raise MemoryError(f"Symmetric allocations require {required} bytes per core, exceeding heap_bytes={heap_bytes}.")

        rows = [_allocate_slots(group[r], specs) for r in range(len(group))]
        slots = tuple(zip(*rows, strict=True))
        memory = cls(slots, tensors, signal_count, alignment)
        memory._build_controls(group)
        group._tilelang_symmetric_memory = memory
        return memory

    def __init__(self, slots, names, signal_count: int, alignment: int):
        self.controls = slots[0]
        self.bases = tuple(t.addr for t in self.controls)
        self.signals = slots[1] if signal_count else ()
        self.signal_count = signal_count
        self._tensors = dict(zip(names, slots[2 if signal_count else 1 :], strict=True))

        end = 0
        for i, slot in enumerate(slots):
            offset = self._offset(slot)
            if any(t.addr % alignment or t.local_bytes != slot[0].local_bytes for t in slot):
                raise ValueError(f"Symmetric slot {i} requires {alignment}-byte alignment and equal per-core sizes.")
            if offset < end:
                raise ValueError(f"Symmetric slot {i} overlaps a preceding allocation.")
            end = offset + slot[0].local_bytes

        # Hold the native tensors above and identify an allocation by its
        # ordered tuple of object identities, never by coincident addresses.
        self._offsets = {tuple(map(id, slot)): slot[0].addr - self.bases[0] for slot in self._tensors.values()}

    def _build_controls(self, group) -> None:
        # The FFI takes signed integers. Preserve the full PCIe aperture bit pattern.
        apertures = [c_int64(s.north_pcie_aperture).value for r in range(len(group)) for s in group[r].subdevices]
        make_blocks = tvm.ffi.get_global_func("tl.MakeSuCommControlBlocks")
        bases = list(self.bases)
        self._images = tuple(
            np.frombuffer(make_blocks(r, bases, apertures), dtype=np.uint8).reshape(control.shape)
            for r, control in enumerate(self.controls)
        )

    def _offset(self, tensors) -> int:
        offsets = [t.addr - base for t, base in zip(tensors, self.bases, strict=True)]
        if len(set(offsets)) != 1:
            raise ValueError(f"Symmetric tensors must have equal heap offsets on all ranks, got {offsets}.")
        return offsets[0]

    def __getitem__(self, name: str) -> tuple[Any, ...]:
        return self._tensors[name]

    def allocation_name(self, tensor: Any) -> str | None:
        """Look up a user declaration for launch diagnostics."""
        return next((name for name, slot in self._tensors.items() if any(t is tensor for t in slot)), None)

    def validate_tensor(self, name: str, tensors: Sequence[Any]) -> None:
        expected = self._offsets.get(tuple(map(id, tensors)))
        if expected is None:
            raise ValueError(f"Remote-writable DRAM argument {name!r} must bind the same SymmetricMemory allocation on every rank.")
        if self._offset(tensors) != expected:
            raise ValueError(f"Symmetric allocation for {name!r} changed its heap offset.")

    def prepare_launch(self, signal_count: int) -> list[tuple[int, ...]]:
        if signal_count > self.signal_count:
            raise ValueError(
                f"Kernel requires {signal_count} DRAM signals, group reserved {self.signal_count}. "
                "Include all kernels in SymmetricMemory.create before launching."
            )
        # Descriptors depend only on the fixed bases and topology. Rebind
        # the immutable images before every independent simulation.
        for control, image in zip(self.controls, self._images, strict=True):
            control.array = image
        if not signal_count:
            return [(base,) for base in self.bases]
        for pool in self.signals:
            if pool.array is None:
                pool.array = np.zeros(pool.shape, dtype=np.uint8)
            else:
                pool.array.fill(0)
        return [(base, pool.addr) for base, pool in zip(self.bases, self.signals, strict=True)]
