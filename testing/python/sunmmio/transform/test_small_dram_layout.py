"""Per-core small 1D DRAM carriers and whole-copy RSRAM layout propagation."""

import pytest
import tvm_ffi
import tilelang as tl
import tilelang.language as T
from tilelang import tvm
from tilelang.layout import make_row_major, make_aligned_row_major
from tilelang.utils.target import determine_target
from testing.python.sunmmio.transform.test_layout_inference import (
    apply_passes_up_to_layout_inference,
    extract_layout_maps,
)
from testing.python.sunmmio.common.codegen_validation import (
    validate_sunmmio_codegen_with_npuir_opt,
)

mode_shape = tvm_ffi.get_global_func("tl.CuteLayout_mode_shape")


def copy_kernel(n=256, kind="compact", shard=False, dtype="bfloat16", local_kind=None, partial=False):
    shape = (n,)
    placement = T.placement.col_shard(0) if shard else T.placement.replicated()
    layout = (
        None
        if kind == "default"
        else make_row_major(shape)
        if kind == "compact"
        else make_aligned_row_major(shape, dtype, align_bytes=1024)
    )

    @T.prim_func
    def main(A: T.MeshTensor(shape, placement, dtype, layout=layout), B: T.MeshTensor(shape, placement, dtype, layout=layout)):
        with T.Kernel():
            local = T.alloc_shared(A.local_shape, dtype, scope="shared.rsram")
            if local_kind == "compact":
                T.annotate_layout({local: make_row_major(A.local_shape)})
            if partial:
                T.copy(A[0:128], local[0:128])
                T.copy(local[0:128], B[0:128])
            else:
                T.copy(A, local)
                T.copy(local, B)

    return main


def infer(program):
    target = determine_target("sunmmio", return_object=True)
    with tvm.target.Target(target):
        mod = apply_passes_up_to_layout_inference(tvm.IRModule({"main": program}), target)
    layouts = {}
    for table in extract_layout_maps(mod["main"]):
        if table is not None:
            for buf, layout in table.items():
                layouts[buf.name] = (int(buf.shape[0]), int(mode_shape(layout)[0]))
    return mod, layouts


@pytest.mark.parametrize("count", [256, 288, 320, 384, 512])
@pytest.mark.parametrize("kind", ["default", "compact", "aligned"])
@pytest.mark.parametrize("shard", [False, True])
def test_small_dram_copy_layout(count, kind, shard):
    mod, layouts = infer(copy_kernel(count * 4 if shard else count, kind, shard))
    assert layouts == {"A": (count, 512), "B": (count, 512), "local": (count, 512)}
    # The public global tensor still has its original logical extent.
    meta = mod["main"].attrs["tensor_meta"]["A"]
    assert int(meta["global_shape"][0]) == count * (4 if shard else 1)


@pytest.mark.parametrize("dtype,count,covered", [("float32", 144, 256), ("int32", 192, 256), ("uint8", 576, 1024)])
def test_small_dram_other_dtypes(dtype, count, covered):
    _, layouts = infer(copy_kernel(count * 4, "compact", True, dtype))
    assert layouts == {name: (count, covered) for name in ("A", "B", "local")}


@pytest.mark.parametrize("kind,expected", [("compact", True), ("aligned", True), ("default", False)])
def test_explicit_layout_warning(kind, expected, capfd):
    program = copy_kernel(1152, kind, True)
    target = determine_target("sunmmio", return_object=True)
    mod = tvm.tir.transform.BindTarget(target)(tvm.IRModule({"main": program}))
    resolved = tl.transform.ResolveSunmmioMeshSymbols()(mod)
    warning = capfd.readouterr().err
    assert ("explicit layout adjusted after sharding" in warning) == expected
    if expected:
        assert "576 to 1024 bytes" in warning
        assert "logical extent 288" in warning
    # Normalization is idempotent and must not warn on every pass invocation.
    tl.transform.ResolveSunmmioMeshSymbols()(resolved)
    assert "explicit layout adjusted" not in capfd.readouterr().err


@pytest.mark.parametrize("count", [512, 1024])
def test_already_aligned_no_warning(count, capfd):
    _, layouts = infer(copy_kernel(count, "compact"))
    assert layouts["A"] == (count, count)
    assert "explicit layout adjusted" not in capfd.readouterr().err


def test_strict_local_layout_is_not_overridden():
    _, layouts = infer(copy_kernel(local_kind="compact"))
    assert layouts["A"] == (256, 512)
    assert layouts["local"] == (256, 256)


def test_partial_copy_does_not_propagate_whole_carrier():
    _, layouts = infer(copy_kernel(partial=True))
    assert layouts["A"] == (256, 512)
    assert layouts["local"] == (256, 256)


@pytest.mark.parametrize("count", [256, 288, 320, 384, 512])
def test_small_dram_full_lowering(count, tmp_path):
    validate_sunmmio_codegen_with_npuir_opt(
        copy_kernel(count * 4, "compact", True), tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline")
    )


@pytest.mark.sunmmio_closed_runtime
@pytest.mark.sunmmio_toolchain
@pytest.mark.sunmmio_sunsim
@pytest.mark.parametrize(
    "dtype,count",
    [
        ("bfloat16", 1),
        ("bfloat16", 8),
        ("bfloat16", 256),
        ("bfloat16", 288),
        ("bfloat16", 320),
        ("bfloat16", 384),
        ("bfloat16", 512),
        ("float32", 144),
        ("int32", 192),
    ],
)
@pytest.mark.parametrize("shard", [False, True])
def test_small_dram_copy_device(dtype, count, shard, tmp_path):
    import numpy as np
    import ml_dtypes
    import sunsim
    from sunsim.distribute import distribute

    data_dtype = ml_dtypes.bfloat16 if dtype == "bfloat16" else np.dtype(dtype)
    n = count * 4 if shard else count
    data = (np.arange(n, dtype=np.int32) % 97 - 48).astype(data_dtype)
    placement = [sunsim.R(), sunsim.S(0)] if shard else [sunsim.R(), sunsim.R()]
    layout = sunsim.layout.row_major()
    kernel = tl.compile(copy_kernel(n, "compact", shard, dtype), target="sunmmio", execution_backend="sunmmio_sunsim")
    result = kernel(
        sunsim.Input(data, placement=placement, layout=layout),
        sunsim.Output((n,), data_dtype, placement=placement, layout=layout),
        working_dir=tmp_path,
        timeout=120,
    )
    assert result.exit_code == 0
    names = kernel.adapter.abi.device_param_names
    slots = distribute(data, placement, (4, 4), layout)
    for core, slot in enumerate(slots):
        for directory, param in [("inputs", "A"), ("outputs", "B")]:
            actual = (tmp_path / directory / f"arg{names.index(param)}" / f"core{core}.dat").read_bytes()
            assert actual == slot.tobytes(), f"{directory} core {core}"


def test_uneven_shard_keeps_valid_extent():
    _, layouts = infer(copy_kernel(1153, "compact", True))
    assert layouts == {name: (289, 512) for name in ("A", "B", "local")}


def test_large_compact_shard_not_changed(capfd):
    _, layouts = infer(copy_kernel(2052, "compact", True))
    assert layouts["A"] == (513, 513)
    assert "explicit layout adjusted" not in capfd.readouterr().err


def reduction_kernel(dtype, axis):
    shape = (32, 128)
    out_shape = (128,) if axis == 0 else (32,)

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, T.placement.replicated(), dtype),
        B: T.MeshTensor(out_shape, T.placement.replicated(), "float32", layout=make_row_major(out_shape)),
    ):
        with T.Kernel():
            a = T.alloc_shared(shape, dtype, scope="shared.rsram")
            b = T.alloc_shared(out_shape, "float32", scope="shared.rsram")
            T.copy(A, a)
            T.reduce_sum(a, b, dim=axis)
            T.copy(b, B)

    return main


@pytest.mark.sunmmio_closed_runtime
@pytest.mark.sunmmio_toolchain
@pytest.mark.sunmmio_sunsim
@pytest.mark.parametrize("dtype", ["bfloat16", "float32"])
@pytest.mark.parametrize("axis", [0, 1])
def test_small_reduction_output_device(dtype, axis, tmp_path):
    import numpy as np
    import ml_dtypes
    import sunsim

    data = ((np.arange(32 * 128) % 13) - 6).reshape(32, 128).astype(ml_dtypes.bfloat16 if dtype == "bfloat16" else np.float32)
    expected = data.astype(np.float32).sum(axis=axis)
    kernel = tl.compile(reduction_kernel(dtype, axis), target="sunmmio", execution_backend="sunmmio_sunsim")
    p = [sunsim.R(), sunsim.R()]
    result = kernel(
        sunsim.Input(data, placement=p, layout=sunsim.layout.blockwise()),
        sunsim.Output(expected.shape, np.float32, placement=p, layout=sunsim.layout.row_major()),
        working_dir=tmp_path,
        timeout=120,
    )
    assert result.exit_code == 0
    idx = kernel.adapter.abi.device_param_names.index("B")
    for core in range(16):
        actual = np.fromfile(tmp_path / "outputs" / f"arg{idx}" / f"core{core}.dat", np.float32)
        # Cancellation has the same small RDU error in the pre-fix padded control.
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-5)


def test_compact_column_uses_one_carrier_for_the_whole_shard(tmp_path):
    shape = (1024, 1)
    layout = make_row_major(shape)
    placement = T.placement.row_shard(0)

    @T.prim_func
    def column(
        x: T.MeshTensor((256,), T.placement.replicated(), T.bfloat16),
        y: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
    ):
        with T.Kernel(T.mesh_ncores()):
            tmp = T.alloc_shared((256,), T.bfloat16, scope="shared.rsram")
            T.copy(x, tmp)
            T.copy(tmp, y[0:256, 0:1])

    _, layouts = infer(column)
    assert layouts["y"] == (256, 512)
    validate_sunmmio_codegen_with_npuir_opt(column, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
