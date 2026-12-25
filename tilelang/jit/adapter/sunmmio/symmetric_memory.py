"""Fixed, group-scoped symmetric allocations for Sunmmio communication."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class _RankShapes:
    values: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class SymmetricTensorSpec:
    """One allocation with a common shape or explicit rank-local shapes."""

    shape: tuple[int, ...] | _RankShapes
    dtype: Any
    placement: Any = None
    layout: Any = None

    @classmethod
    def per_rank(cls, shapes: Sequence[Sequence[int]], dtype: Any, placement: Any = None, layout: Any = None) -> SymmetricTensorSpec:
        """Declare shapes in rank order with a shared dtype, placement and layout."""
        return cls(_RankShapes(tuple(map(tuple, shapes))), dtype, placement, layout)

    def shape_for_rank(self, rank: int) -> tuple[int, ...]:
        return self.shape.values[rank] if isinstance(self.shape, _RankShapes) else self.shape


class SymmetricMemory(ABC):
    """One collective declaration of all peer-writable tensors in a group.

    Pass compiled kernels to reserve the largest per-core DRAM signal pool.
    The optional heap_bytes limit applies per core, excluding the control
    prefix. Names identify allocations, independent of kernel argument names.
    """

    @staticmethod
    def create(
        *,
        group: Any,
        kernels: Sequence[Any],
        tensors: Mapping[str, SymmetricTensorSpec] | None = None,
        heap_bytes: int | None = None,
    ) -> SymmetricMemory:
        if not kernels:
            raise ValueError("SymmetricMemory.create requires at least one compiled kernel.")
        backends = {kernel.execution_backend for kernel in kernels}
        if backends == {"sunmmio"}:
            raise NotImplementedError("SuDeck symmetric memory requires SuComm host runtime support.")
        if backends != {"sunmmio_sunsim"}:
            raise ValueError("Symmetric memory requires kernels from the same Sunmmio backend.")
        if heap_bytes is not None and (type(heap_bytes) is not int or heap_bytes < 0):
            raise ValueError("heap_bytes must be a nonnegative integer.")
        specs = dict(tensors or {})
        for name, spec in specs.items():
            if not isinstance(name, str) or not name or not isinstance(spec, SymmetricTensorSpec):
                raise TypeError("Expected a mapping of nonempty names to SymmetricTensorSpec objects.")
            if isinstance(spec.shape, _RankShapes) and len(spec.shape.values) != len(group):
                raise ValueError(
                    f"Symmetric tensor {name!r} requires one shape per rank, got {len(spec.shape.values)} for {len(group)} ranks."
                )
            if any(dim <= 0 for rank in range(len(group)) for dim in spec.shape_for_rank(rank)):
                raise ValueError(f"Symmetric tensor {name!r} requires positive dimensions.")

        from .sunsim_symmetric_memory import SunsimSymmetricMemory

        adapters = [kernel.adapter for kernel in kernels]
        if any(adapter._world_size != len(group) for adapter in adapters):
            raise ValueError("Every kernel world_size must match the symmetric memory group.")
        count = max(adapter.abi.dram_memory_signal_count for adapter in adapters)
        return SunsimSymmetricMemory.build(group, count, specs, heap_bytes)

    @abstractmethod
    def __getitem__(self, name: str) -> Any:
        """Return native tensor handles for the named allocation."""

    @abstractmethod
    def validate_tensor(self, name: str, tensors: Sequence[Any]) -> None:
        """Check that a peer destination refers to one collective allocation."""

    @abstractmethod
    def prepare_launch(self, signal_count: int) -> Sequence[tuple[int, ...]]:
        """Initialize communication state and return per-rank hidden arguments."""
