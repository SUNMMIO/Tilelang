"""Basic rank/world syntax and MeshTensor rank placement tests."""

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_nodes


@tilelang.jit(target="sunmmio")
def rank_sharded_kernel_factory(M, N, world_size: int = 1):
    @T.prim_func
    def main(
        A: T.MeshTensor(
            (M, N),
            placement=T.placement.row_shard(0),
            device_mesh_config=(2, 2),
            dtype=T.bfloat16,
            rank_placement=T.dist.placement.shard(0),
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel() as core_id:
            world = T.dist.world_size()
            valid_m, valid_n = A.get_local_extent(core_id, rank_id=rank_id)
            if rank_id < world:
                T.evaluate(valid_m + valid_n)

    return main


@tilelang.jit(target="sunmmio")
def replicated_kernel_factory(M, N, world_size: int = 1):
    @T.prim_func
    def main(
        A: T.MeshTensor(
            (M, N),
            placement=T.placement.replicated(),
            device_mesh_config=(2, 2),
            dtype=T.bfloat16,
        ),
        rank_id: T.dist.RankId,
    ):
        with T.Kernel():
            T.evaluate(rank_id + T.dist.world_size())

    return main


def _as_int_tuple(values):
    return tuple(int(value) for value in values)


def test_world_size_rank_id_and_rank_sharding_metadata():
    func = rank_sharded_kernel_factory.get_tir(17, 32, world_size=4)

    assert int(func.attrs["tl.dist.world_size"]) == 4
    rank_id_param_index = int(func.attrs["tl.dist.rank_id_param_index"])
    assert rank_id_param_index == 1
    assert str(func.params[rank_id_param_index].dtype) == "int32"

    meta = func.attrs["tensor_meta"]["A"]
    assert _as_int_tuple(meta["global_shape"]) == (17, 32)
    assert _as_int_tuple(meta["rank_shape"]) == (5, 32)
    assert _as_int_tuple(meta["local_shape"]) == (3, 32)
    assert _as_int_tuple(meta["rank_placement"]) == (1, 0)
    assert int(meta["world_size"]) == 4
    assert _as_int_tuple(func.buffer_map[func.params[0]].shape) == (3, 32)


def test_rank_sharding_non_divisible_valid_extents():
    func = rank_sharded_kernel_factory.get_tir(17, 32, world_size=4)
    meta = func.attrs["tensor_meta"]["A"]

    assert [int(T.get_rank_extent(meta, rank_id)[0]) for rank_id in range(4)] == [5, 4, 4, 4]
    assert int(T.get_local_extent(meta, 0, rank_id=0)[0]) == 3
    assert int(T.get_local_extent(meta, 2, rank_id=0)[0]) == 2
    assert int(T.get_local_extent(meta, 0, rank_id=1)[0]) == 2
    assert int(T.get_local_extent(meta, 3, rank_id=3)[0]) == 2


def test_omitted_rank_placement_is_replicated():
    func = replicated_kernel_factory.get_tir(17, 32, world_size=4)
    meta = func.attrs["tensor_meta"]["A"]

    assert _as_int_tuple(meta["global_shape"]) == (17, 32)
    assert _as_int_tuple(meta["rank_shape"]) == (17, 32)
    assert _as_int_tuple(meta["local_shape"]) == (17, 32)
    assert _as_int_tuple(meta["rank_placement"]) == (0, -1)
    assert _as_int_tuple(T.get_rank_extent(meta, 3)) == (17, 32)
    assert _as_int_tuple(T.get_local_extent(meta, 3)) == (17, 32)


@pytest.mark.parametrize("world_size", [0, -1, True, 2.0, None])
def test_world_size_must_be_a_positive_int(world_size):
    with pytest.raises(ValueError, match="world_size must be a positive int"):
        rank_sharded_kernel_factory.get_tir(17, 32, world_size=world_size)


def test_rank_placement_defaults_to_world_size_one():
    tensor = T.MeshTensor(
        (16, 32),
        placement=T.placement.replicated(),
        device_mesh_config=(2, 2),
        dtype=T.bfloat16,
        rank_placement=T.dist.placement.shard(0),
    )
    assert tensor.rank_shape == (16, 32)
    assert tensor.meta_data["world_size"] == 1


def test_rank_placement_rejects_invalid_dimension():
    with pytest.raises(ValueError, match="Rank shard dim must be a non-negative int"):
        T.dist.placement.shard(-1)


def test_rank_sharded_local_extent_requires_rank_id():
    func = rank_sharded_kernel_factory.get_tir(17, 32, world_size=4)
    meta = func.attrs["tensor_meta"]["A"]
    with pytest.raises(ValueError, match="rank_id is required"):
        T.get_local_extent(meta, 0)


def test_prim_func_rejects_multiple_rank_id_parameters():
    with pytest.raises(ValueError, match="at most one T.dist.RankId"):

        @T.prim_func
        def invalid(rank_id: T.dist.RankId, other_rank_id: T.dist.RankId):
            T.evaluate(rank_id + other_rank_id)


def test_world_size_returns_compile_time_intimm():
    func = replicated_kernel_factory.get_tir(8, 16, world_size=3)
    int_imms = []

    def visit(node):
        if isinstance(node, tvm.tir.IntImm):
            int_imms.append(int(node))

    tvm.tir.stmt_functor.post_order_visit(func.body, visit)
    assert 3 in int_imms


def test_world_size_partitions_the_jit_cache_and_rank_shape():
    world_two = rank_sharded_kernel_factory.get_tir(17, 32, world_size=2)
    world_four = rank_sharded_kernel_factory.get_tir(17, 32, world_size=4)

    assert int(world_two.attrs["tl.dist.world_size"]) == 2
    assert int(world_four.attrs["tl.dist.world_size"]) == 4
    assert _as_int_tuple(world_two.attrs["tensor_meta"]["A"]["rank_shape"]) == (9, 32)
    assert _as_int_tuple(world_four.attrs["tensor_meta"]["A"]["rank_shape"]) == (5, 32)


def test_eager_world_size_preserves_defaults_and_specialization():
    @tilelang.jit(target="sunmmio")
    def kernel(A, world_size: int = 2):
        A: T.Tensor((world_size * 32,), T.int32)
        with T.Kernel():
            T.evaluate(A[0])

    for kwargs, world_size in (({}, 2), ({"world_size": 4}, 4), ({}, 2)):
        func = kernel.get_tir(**kwargs)
        assert int(func.attrs["tl.dist.world_size"]) == world_size
        assert _as_int_tuple(func.buffer_map[func.params[0]].shape) == (world_size * 32,)


def test_world_size_builtin_defaults_to_one_without_compile_context():
    assert int(T.dist.world_size()) == 1


def test_world_and_rank_id_metadata_survive_to_device_tir():
    func = rank_sharded_kernel_factory.get_tir(17, 32, world_size=4)
    result = lower_to_device_tir(func, capture_passes="tl.MakePackedAPI")
    device_funcs = [candidate for candidate in result.device_mod.functions.values() if isinstance(candidate, tvm.tir.PrimFunc)]

    assert len(device_funcs) == 1
    device_func = device_funcs[0]
    assert int(device_func.attrs["tl.dist.world_size"]) == 4
    rank_id_param_index = int(device_func.attrs["tl.dist.rank_id_param_index"])
    assert rank_id_param_index == 0
    assert device_func.params[rank_id_param_index].name == "rank_id"
    assert str(device_func.params[rank_id_param_index].dtype) == "int32"

    packed_script = result.pass_snapshot("tl.MakePackedAPI").mod.script()
    assert '"shape[0]", T.int64(5)' in packed_script
    assert '"shape[0]", T.int64(17)' not in packed_script


@tilelang.jit(target="sunmmio")
def rank_offset_copy(ordinary=False, shift=0, world_size: int = 2):
    @T.prim_func
    def main(
        src: T.MeshTensor((256,), T.placement.replicated(), T.int32),
        dst: T.MeshTensor((world_size * 256,), T.placement.replicated(), T.int32),
        slot: T.dist.RankId,
        rank: T.int32,
    ):
        with T.Kernel():
            x = T.alloc_shared((256,), T.int32)
            y = T.alloc_shared((world_size * 256,), T.int32)
            T.copy(src, x)
            T.fill(y, -1)
            if ordinary:
                T.copy(x, y[rank * 256 : (rank + 1) * 256])
            else:
                T.copy(x, y[slot * 256 + shift : (slot + 1) * 256 + shift])
            T.copy(y, dst)

    return main


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("ordinary,shift", [(False, 0), (True, 0), (False, 1)])
def test_lower_tile_op_uses_only_proven_rank_bounds(world_size, ordinary, shift):
    # The ordinary scalar is deliberately named rank. Only slot is a RankId.
    func = rank_offset_copy.get_tir(ordinary, shift, world_size=world_size)
    result = lower_to_device_tir(func, capture_passes="tl.LowerTileOp")
    lowered = result.pass_snapshot("tl.LowerTileOp").mod["main"]
    stores = collect_nodes(lowered, tvm.tir.BufferStore, lambda store: isinstance(store.value, tvm.tir.BufferLoad))
    assert len(stores) == 1
    guards = collect_nodes(lowered, tvm.tir.IfThenElse)
    if not ordinary and shift == 0:
        assert not guards
    else:
        # A one-element shift can overrun the last slot. An ordinary scalar
        # can also be negative, so both bounds must remain in that case.
        (guard,) = guards
        assert guard.then_case.same_as(stores[0])
        assert isinstance(guard.condition, tvm.tir.And if ordinary else tvm.tir.LT)


def test_lower_tile_op_allows_world_size_without_rank_id():
    @tilelang.jit(target="sunmmio")
    def size_only(world_size: int = 2):
        @T.prim_func
        def main(dst: T.MeshTensor((256,), T.placement.replicated(), T.int32)):
            with T.Kernel():
                buf = T.alloc_shared((256,), T.int32)
                T.fill(buf, T.dist.world_size())
                T.copy(buf, dst)

        return main

    result = lower_to_device_tir(size_only.get_tir(world_size=2))
    assert result.device_mod.get_global_vars()
