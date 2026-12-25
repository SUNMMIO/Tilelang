"""Group-scoped symmetric allocations, independent of the device compiler."""

from types import SimpleNamespace

import numpy as np
import pytest

import tilelang
from tilelang.jit.adapter.sunmmio import SymmetricMemory, SymmetricTensorSpec


def _kernel(signals=0, world_size=2, backend="sunmmio_sunsim"):
    abi = SimpleNamespace(dram_memory_signal_count=signals)
    return SimpleNamespace(execution_backend=backend, adapter=SimpleNamespace(_world_size=world_size, abi=abi))


def test_backend_and_resource_declarations():
    with pytest.raises(NotImplementedError, match="SuDeck"):
        SymmetricMemory.create(group=None, kernels=[_kernel(backend="sunmmio")])
    with pytest.raises(ValueError, match="same Sunmmio backend"):
        SymmetricMemory.create(group=None, kernels=[_kernel(), _kernel(backend="sunmmio")])
    with pytest.raises(ValueError, match="world_size"):
        SymmetricMemory.create(group=[0, 1], kernels=[_kernel(), _kernel(world_size=4)])
    with pytest.raises(ValueError, match="positive dimensions"):
        SymmetricMemory.create(group=[0, 1], kernels=[_kernel()], tensors={"empty": SymmetricTensorSpec((0,), np.int32)})
    with pytest.raises(ValueError, match="one shape per rank"):
        SymmetricMemory.create(group=[0, 1], kernels=[_kernel()], tensors={"dst": SymmetricTensorSpec.per_rank([(257,)], np.float32)})
    with pytest.raises(ValueError, match="positive dimensions"):
        SymmetricMemory.create(group=[0, 1], kernels=[_kernel()], tensors={"dst": SymmetricTensorSpec.per_rank([(257,), (0,)], np.float32)})


@pytest.fixture
def sunsim():
    runtime = pytest.importorskip("sunsim")
    if not hasattr(runtime, "CommGroup"):
        pytest.skip("requires sunsim.CommGroup")
    return runtime


def _allocation_state(group):
    return dict(group._declared), tuple(group._tensor_slots), tuple(map(id, group._tensors)), group._dram.high_water


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("rank", [0, 1])
def test_failed_ordinary_slot_leaves_group_unusable(sunsim, rank):
    from sunsim.memmap import DEFAULT_DRAM_SIZE

    group = sunsim.CommGroup(devices=2)
    with pytest.raises(MemoryError):
        group[rank].global_tensor((DEFAULT_DRAM_SIZE + 1,), np.uint8)
    before = _allocation_state(group)
    with pytest.raises(ValueError, match="Recreate the CommGroup"):
        SymmetricMemory.create(group=group, kernels=[_kernel()], tensors={"dst": SymmetricTensorSpec((256,), np.int32)})
    assert _allocation_state(group) == before
    assert not hasattr(group, "_tilelang_symmetric_memory")


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_per_rank_shapes_preflight_all_slot_sizes(sunsim):
    group = sunsim.CommGroup(devices=2)
    for rank in range(2):
        group[rank].global_tensor((256,), np.int32)
    before = _allocation_state(group)
    # The second rank needs only half as many bytes with the default layout.
    spec = SymmetricTensorSpec.per_rank([(512,), (256,)], np.float32)
    with pytest.raises(ValueError, match="1024.*2048"):
        SymmetricMemory.create(group=group, kernels=[_kernel()], tensors={"B": spec})
    assert _allocation_state(group) == before
    assert not hasattr(group, "_tilelang_symmetric_memory")

    spec = SymmetricTensorSpec.per_rank([(257,), (129,)], np.float32, layout=sunsim.layout.HLayout(((512,),), ((1,),)))
    memory = SymmetricMemory.create(group=group, kernels=[_kernel()], tensors={"B": spec})
    targets = memory["B"]
    assert [t.shape for t in targets] == [(257,), (129,)]
    assert [t.local_bytes for t in targets] == [2048, 2048]
    assert targets[0].addr - memory.bases[0] == targets[1].addr - memory.bases[1]
    memory.validate_tensor("B", targets)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_fixed_layout_and_reset_across_kernels(sunsim):
    prefix, alignment = map(int, tilelang.tvm.ffi.get_global_func("tl.SuCommHeapLayout")())
    boundary = alignment // np.dtype(np.uint64).itemsize
    group = sunsim.CommGroup(devices=2)
    spec = SymmetricTensorSpec((256,), np.int32)
    memory = SymmetricMemory.create(
        group=group,
        kernels=[_kernel(), _kernel(boundary + 1), _kernel(1)],
        tensors={"a": spec, "b": spec},
    )
    assert len(group._tensors) == 4 * len(group)
    bindings = memory.prepare_launch(boundary + 1)
    expected = [control.array.copy() for control in memory.controls]
    for rank, (base, pool) in enumerate(bindings):
        control, signals = memory.controls[rank], memory.signals[rank]
        a, b = memory["a"][rank], memory["b"][rank]
        assert isinstance(a, sunsim.commgroup.GlobalTensor)
        assert base == control.addr and pool == signals.addr
        assert pool >= base + prefix and pool % alignment == 0
        assert signals.local_bytes == 2 * alignment
        assert a.addr >= pool + signals.local_bytes and b.addr >= a.addr + a.local_bytes
        assert not signals.array.any()
        signals.array.fill(0xA5)
        control.array = np.full_like(control.array, 0xA5)
        a.array = np.full(256, rank + 1, np.int32)

    assert memory.prepare_launch(0) == [(base,) for base, _ in bindings]
    assert memory.prepare_launch(1) == bindings
    for rank, signals in enumerate(memory.signals):
        np.testing.assert_array_equal(memory.controls[rank].array, expected[rank])
        np.testing.assert_array_equal(memory["a"][rank].array, rank + 1)
        assert not signals.array.any()
    with pytest.raises(ValueError, match="reserved"):
        memory.prepare_launch(boundary + 2)
    with pytest.raises(ValueError, match="already has"):
        SymmetricMemory.create(group=group, kernels=[_kernel()])
    assert len(group._tensors) == 4 * len(group)


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_native_allocation_identity_and_offsets(sunsim):
    spec = SymmetricTensorSpec((256,), np.int32)
    groups = [sunsim.CommGroup(devices=2) for _ in range(2)]
    a, b = [SymmetricMemory.create(group=g, kernels=[_kernel()], tensors={"dst": spec}) for g in groups]
    assert not a.signals
    assert a["dst"][0].addr == b["dst"][0].addr
    a.validate_tensor("dst", a["dst"])
    with pytest.raises(ValueError, match="same SymmetricMemory allocation"):
        a.validate_tensor("dst", b["dst"])
    with pytest.raises(ValueError, match="same SymmetricMemory allocation"):
        a.validate_tensor("dst", a["dst"][::-1])
    a["dst"][1].addr += 1024
    with pytest.raises(ValueError, match="equal heap offsets"):
        a.validate_tensor("dst", a["dst"])
    a["dst"][0].addr += 1024
    with pytest.raises(ValueError, match="changed its heap offset"):
        a.validate_tensor("dst", a["dst"])


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_budget_checks_include_padding_before_consuming_slots(sunsim):
    group = sunsim.CommGroup(devices=2)
    spec = SymmetricTensorSpec((1,), np.int32)
    with pytest.raises(MemoryError, match="heap_bytes"):
        SymmetricMemory.create(group=group, kernels=[_kernel()], tensors={"a": spec, "b": spec}, heap_bytes=8)
    with pytest.raises(TypeError, match="not-a-dtype"):
        SymmetricMemory.create(group=group, kernels=[_kernel()], tensors={"a": spec, "b": SymmetricTensorSpec((1,), "not-a-dtype")})
    assert not group._tensors
    group[0].global_tensor((256,), np.int32)
    with pytest.raises(ValueError, match="unmatched"):
        SymmetricMemory.create(group=group, kernels=[_kernel()])
    assert len(group._tensors) == 1
    group[1].global_tensor((256,), np.int32)
    memory = SymmetricMemory.create(group=group, kernels=[_kernel()], heap_bytes=0)
    assert memory.prepare_launch(0) == [(base,) for base in memory.bases]


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_existing_slots_count_toward_device_capacity_on_retry(sunsim):
    from sunsim.memmap import DEFAULT_DRAM_SIZE

    prefix, alignment = map(int, tilelang.tvm.ffi.get_global_func("tl.SuCommHeapLayout")())
    group = sunsim.CommGroup(devices=2)
    # Metadata only. Leave room for the control prefix and one aligned block.
    for rank in range(2):
        group[rank].global_tensor((DEFAULT_DRAM_SIZE - prefix - alignment,), np.uint8)
    before = _allocation_state(group)
    with pytest.raises(MemoryError):
        SymmetricMemory.create(group=group, kernels=[_kernel()], tensors={"dst": SymmetricTensorSpec((2 * alignment,), np.uint8)})
    assert _allocation_state(group) == before

    memory = SymmetricMemory.create(group=group, kernels=[_kernel()], tensors={"dst": SymmetricTensorSpec((alignment,), np.uint8)})
    assert all(t.local_bytes == alignment for t in memory["dst"])


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_signal_pool_preflights_group_capacity(sunsim):
    prefix, alignment = map(int, tilelang.tvm.ffi.get_global_func("tl.SuCommHeapLayout")())
    group = sunsim.CommGroup(devices=2)
    group._dram.capacity = prefix + alignment - 1
    with pytest.raises(MemoryError):
        SymmetricMemory.create(group=group, kernels=[_kernel(1)])
    assert not group._declared and not group._tensors and group._dram.high_water == 0
    group._dram.capacity += 1
    memory = SymmetricMemory.create(group=group, kernels=[_kernel(1)])
    assert all(t.local_bytes == alignment for t in memory.signals)
