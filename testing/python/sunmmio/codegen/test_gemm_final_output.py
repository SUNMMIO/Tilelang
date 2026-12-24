import re
import subprocess
from collections import Counter

import pytest

import tilelang as tl
import tilelang.language as T
from tilelang.jit.adapter.sunmmio.libgen import find_npuir_tool
from tilelang.layout import make_zz_layout
from tilelang.utils.target import SUNMMIO_TARGET_DESC

from testing.python.sunmmio.common.compile_pipeline import target


MMA = re.compile(r"^\s*suvm\.tc\.mma (%\w+), (%\w+), (%\w+), (%\w+).*? : (.*)$", re.M)
COPY = re.compile(r"^\s*suvm\.copy_async (%\w+), (%\w+) ", re.M)


def _lower_to_llvm(kernel, tmp_path):
    src = tl.lower(kernel, target="sunmmio").kernel_source
    mlir = tmp_path / "kernel.mlir"
    llvm_ir = tmp_path / "kernel.ll"
    mlir.write_text(src)
    result = subprocess.run(
        [str(find_npuir_tool("npuir-compile")), "--target=sunmmio-a4e", "--emit=llvm-ir", str(mlir), "-o", str(llvm_ir)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert llvm_ir.stat().st_size > 0
    return src


def _view_storage(src):
    shifts = {
        view: (source, int(offset))
        for view, source, offset in re.findall(r"(%\w+) = suvm\.shift_memtensor (%\w+) byte_offset = (\d+)", src)
    }
    partitions = re.findall(r"(%\w+) = suvm\.get_partitioned_tile_view (%\w+) ", src)
    return {view: shifts.get(source, (source, 0)) for view, source in partitions}


@target("Sunmmio")
def final_output_gemm_kernel(rows, dynamic, store_final, clear, *, read_destination=False):
    blocks = 2 if dynamic else 1
    a_shape = (128, 256 * blocks)
    b_shape = (256 * blocks, 128)
    c_shape = (128, 128)
    placement = T.placement.full_shard(0, 1)

    @T.prim_func
    def main(
        A: T.MeshTensor(a_shape, placement, T.bfloat16, layout=make_zz_layout(a_shape)),
        B: T.MeshTensor(b_shape, placement, T.bfloat16, layout=make_zz_layout(b_shape)),
        C: T.MeshTensor(c_shape, placement, T.float32, layout=make_zz_layout(c_shape)),
        D: T.MeshTensor(c_shape, placement, T.bfloat16, layout=make_zz_layout(c_shape)),
    ):
        with T.Kernel():
            a = T.alloc_shared((rows, 64), T.bfloat16)
            b = T.alloc_shared((64, 32), T.bfloat16)
            c = T.alloc_shared((rows, 32), T.float32)
            d = T.alloc_shared((rows, 32), T.bfloat16)
            T.clear(c)
            T.clear(d)
            for k in T.serial(blocks):
                T.copy(A[0:rows, k * 64 : (k + 1) * 64], a)
                T.copy(B[k * 64 : (k + 1) * 64, 0:32], b)
                if read_destination:
                    if store_final:
                        T.gemm(a, b, c, clear_accum=T.Cast(T.float32, d[0, 0]) == 0, final_out=d, write_final_out=True)
                    else:
                        T.gemm(a, b, c, clear_accum=c[0, 0] == 0)
                else:
                    T.gemm(
                        a, b, c, clear_accum=k == 0 if dynamic else clear, final_out=d, write_final_out=k == 1 if dynamic else store_final
                    )
            T.copy(c, C[0:rows, 0:32])
            T.copy(d, D[0:rows, 0:32])

    return main


@pytest.mark.parametrize("store_final", [False, True], ids=["accumulator", "final-out"])
def test_split_gemm_reads_clear_condition_once(tmp_path, store_final):
    kernel = final_output_gemm_kernel(32, False, store_final, False, read_destination=True)
    src = _lower_to_llvm(kernel, tmp_path)
    assert src.count("suvm.tile.pick ") == 1
    assert src.index("suvm.tile.pick ") < src.index("suvm.tc.mma ")
    assert len(MMA.findall(src)) == 2


@pytest.mark.parametrize(
    ("rows", "dynamic", "store_final", "clear", "expected"),
    [
        pytest.param(16, False, True, False, {("bf16", "f32"): 1}, id="single-dispatch-final"),
        pytest.param(32, False, False, False, {("f32", "f32"): 2}, id="ordinary"),
        pytest.param(32, False, True, False, {("bf16", "f32"): 2}, id="final"),
        pytest.param(32, False, True, True, {("bf16", "bf16"): 2}, id="final-clear"),
        pytest.param(32, True, False, False, {("f32", "f32"): 2, ("bf16", "f32"): 2}, id="dynamic"),
    ],
)
def test_gemm_final_output_codegen(tmp_path, rows, dynamic, store_final, clear, expected):
    src = _lower_to_llvm(final_output_gemm_kernel(rows, dynamic, store_final, clear), tmp_path)
    storage = _view_storage(src)
    by_dtype = Counter()
    offsets = {}
    final_writes = []
    for mma in MMA.finditer(src):
        store, _, _, load, types = mma.groups()
        store_type, _, _, load_type = re.findall(r"!suvm\.tile_view<\d+x\d+x(\w+)>", types)
        assert (store == load) == (store_type == load_type)
        key = (store_type, load_type)
        by_dtype[key] += 1
        offsets.setdefault(key, set()).add((storage[store][1], storage[load][1]))
        if store_type == "bf16":
            final_writes.append(mma)
    assert by_dtype == expected
    second_half_offsets = {"f32": 2048, "bf16": 1024}
    for (store_type, load_type), dispatch_count in expected.items():
        expected_offsets = {(0, 0)}
        if dispatch_count == 2:
            expected_offsets.add((second_half_offsets[store_type], second_half_offsets[load_type]))
        assert offsets[(store_type, load_type)] == expected_offsets

    if final_writes:
        last_write = final_writes[-1]
        output = storage[last_write.group(1)][0]
        consumer = next(copy for copy in COPY.finditer(src, last_write.end()) if storage[copy.group(1)][0] == output)
        assert re.search(r"^\s*suvm\.sync [^\n]*\btc\b", src[last_write.end() : consumer.start()], re.M)


@target("Sunmmio")
def final_output_gemm_overwrites_activation_source():
    shape = (32, 32)
    placement = T.placement.replicated()
    layout = make_zz_layout(shape)

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        B: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        D: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
    ):
        with T.Kernel():
            output = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
            activation = T.alloc_shared(shape, T.bfloat16)
            weight = T.alloc_shared(shape, T.bfloat16)
            accumulator = T.alloc_shared(shape, T.float32)
            T.copy(A, output)
            T.copy(B, weight)
            T.copy(output, activation)
            T.gemm(activation, weight, accumulator, clear_accum=True, final_out=output, write_final_out=True)
            T.copy(output, D)

    return main


def test_gemm_final_output_preserves_activation_staging_source(tmp_path):
    src = _lower_to_llvm(final_output_gemm_overwrites_activation_source(), tmp_path)
    storage = _view_storage(src)
    first_mma, second_mma = MMA.finditer(src)
    output = storage[first_mma.group(1)][0]
    activation = storage[first_mma.group(2)][0]
    assert storage[second_mma.group(1)] == (output, 1024)
    assert storage[second_mma.group(2)][0] == activation
    first_copy, second_copy = (copy for copy in COPY.finditer(src) if storage[copy.group(2)][0] == activation)
    assert first_copy.start() < first_mma.start() < second_copy.start() < second_mma.start()
    snapshot, offset = storage[first_copy.group(1)]
    assert snapshot != output
    assert offset == 0
    assert storage[second_copy.group(1)] == (snapshot, 1024)

    snapshot_prefix = src[: first_copy.start()]
    loads = dict(re.findall(r"(%\w+) = suvm\.tile\.load (%\w+) ", snapshot_prefix))
    stores = re.findall(r"suvm\.tile\.store (%\w+), (%\w+) ", snapshot_prefix)
    assert any(storage[view][0] == snapshot and value in loads and storage[loads[value]][0] == output for value, view in stores)


@target("Sunmmio")
def gemm_reuses_final_output(reuse, write_final_out=True):
    shape = (32, 32)
    placement = T.placement.replicated()
    layout = make_zz_layout(shape)

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        B: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        Output: T.MeshTensor(shape, placement, T.float32, layout=layout),
    ):
        with T.Kernel(T.mesh_ncores()) as cid:
            reused = T.alloc_shared(shape, T.bfloat16)
            activation = T.alloc_shared(shape, T.bfloat16)
            weight = T.alloc_shared(shape, T.bfloat16)
            acc = T.alloc_shared(shape, T.float32)
            result = T.alloc_shared(shape, T.float32)
            if reuse == "overwrite-source":
                source = T.alloc_shared(shape, T.bfloat16, scope="shared.rsram")
                T.annotate_layout({source: layout})
                T.copy(A, source)
                T.copy(source, reused)
            elif reuse == "copy-view":
                dst = T.decl_buffer(shape, T.bfloat16, data=reused.data, scope="shared")
                T.copy(A, dst)
            elif reuse == "split-init":
                T.copy(A[:16, :], reused[:16, :])
                T.copy(B[16:, :], reused[16:, :])
            elif reuse == "branch-init":
                if cid % 2 == 0:
                    T.copy(A, reused)
                else:
                    T.copy(B, reused)
            else:
                T.copy(A, reused)
            T.copy(A, activation)
            T.copy(B, weight)
            T.gemm(reused, weight, acc, clear_accum=True)
            T.gemm(activation, weight, acc, clear_accum=False, final_out=reused, write_final_out=write_final_out)
            if reuse == "overwrite-source":
                T.copy(B, source)
                T.gemm(activation, reused, result, clear_accum=True)
            elif reuse == "later-write":
                T.gemm(activation, reused, result, clear_accum=True)
                T.copy(B, reused)
            elif reuse == "tile-read":
                for i, j in T.Tiles(shape):
                    result[i, j] = T.Cast(T.float32, reused[i, j]) + T.float32(32)
            elif reuse == "tile-write":
                for i, j in T.Tiles(shape):
                    reused[i, j] = T.bfloat16(2)
                T.gemm(reused, weight, result, clear_accum=True)
            elif reuse == "buffer-view":
                view = T.decl_buffer(shape, T.bfloat16, data=reused.data, scope="shared")
                T.gemm(view, weight, result, clear_accum=True)
            elif reuse == "conditional-update":
                if cid % 2 == 1:
                    T.copy(B, reused)
                T.gemm(reused, weight, result, clear_accum=True)
            else:
                if reuse == "partial-update":
                    T.copy(B[16:, :], reused[16:, :])
                elif reuse == "full-update":
                    T.copy(B, reused)
                T.gemm(reused, weight, result, clear_accum=True)
            T.copy(result, Output)

    return main


@pytest.mark.parametrize("mode", ["greedy", "ilp"])
@pytest.mark.parametrize("reuse", ["same-buffer", "buffer-view"])
def test_gemm_infers_rsram_for_reused_final_output(tmp_path, mode, reuse):
    with tl.transform.PassContext(config={tl.PassConfigKey.TL_SUNMMIO_PIPELINE_MODE: mode}):
        src = _lower_to_llvm(gemm_reuses_final_output(reuse), tmp_path)
    storage = _view_storage(src)
    copies = list(COPY.finditer(src))
    mmas = list(MMA.finditer(src))
    assert len(mmas) == 6

    def latest_activation_copy(mma):
        activation = storage[mma.group(2)]
        return next(copy for copy in reversed(copies) if copy.start() < mma.start() and storage[copy.group(2)] == activation)

    for first, final, last in zip(mmas[:2], mmas[2:4], mmas[4:], strict=True):
        output = storage[final.group(1)]
        assert final.group(1) != final.group(4)
        assert re.search(rf"^\s*{re.escape(output[0])} = suvm\.alloc\(\).*#suvm\.memory_space<rsram>", src, re.M)

        before = latest_activation_copy(first)
        after = latest_activation_copy(last)
        assert storage[before.group(1)] == storage[after.group(1)] == output
        assert before.start() < first.start() < final.start() < after.start() < last.start()
        assert re.search(r"^\s*suvm\.sync [^\n]*\btc\b", src[final.end() : after.start()], re.M)


@pytest.mark.parametrize("reuse", ["same-buffer", "full-update"])
def test_disabled_final_output_preserves_activation_scope(tmp_path, reuse):
    src = _lower_to_llvm(gemm_reuses_final_output(reuse, write_final_out=False), tmp_path)
    storage = _view_storage(src)
    mmas = list(MMA.finditer(src))
    assert len(mmas) == 6
    # The first and last GEMMs read the same activation allocation.
    assert storage[mmas[0].group(2)] == storage[mmas[4].group(2)]
    assert storage[mmas[0].group(2)] != storage[mmas[2].group(2)]


# A is all ones, B is all twos. The base value applies to rows/cores
# that have not been updated with B.
DISABLED_REUSE_BASE_VALUES = {
    "overwrite-source": 32,
    "later-write": 32,
    "buffer-view": 64,
    "copy-view": 64,
    "tile-read": 33,
    "tile-write": 128,
    "split-init": 64,
    "partial-update": 64,
    "branch-init": 64,
    "conditional-update": 64,
}


@pytest.mark.parametrize("reuse", DISABLED_REUSE_BASE_VALUES)
def test_disabled_final_output_preserves_live_storage(tmp_path, reuse):
    src = _lower_to_llvm(gemm_reuses_final_output(reuse, write_final_out=False), tmp_path)
    storage = _view_storage(src)
    mmas = list(MMA.finditer(src))
    assert len(mmas) == (4 if reuse == "tile-read" else 6)
    assert all(m.group(1) == m.group(4) for m in mmas)

    def staging_source(mma, operand):
        dest = storage[mma.group(operand)]
        copies = [c for c in COPY.finditer(src, 0, mma.start()) if storage[c.group(2)] == dest]
        return storage[copies[-1].group(1)]

    # The original copy source may have changed. Both roles must consume
    # the same live allocation, including any explicit updates to it.
    live = staging_source(mmas[0], 2)
    if reuse == "tile-read":
        loads = re.findall(r"suvm\.tile\.load (%\w+) ", src[mmas[-1].end() :])
        assert any(storage[view] == live for view in loads)
    else:
        operand = 3 if reuse in ("overwrite-source", "later-write") else 2
        assert staging_source(mmas[4], operand) == live
        updates = [c for c in COPY.finditer(src, mmas[0].end(), mmas[4].start()) if storage[c.group(2)] == live]
        assert len(updates) == int(reuse in ("partial-update", "conditional-update"))
        if reuse == "split-init":
            assert sum(storage[c.group(2)] == live for c in COPY.finditer(src, 0, mmas[0].start())) == 2


@pytest.mark.sunmmio_closed_runtime
@pytest.mark.parametrize("reuse, base_value", [*DISABLED_REUSE_BASE_VALUES.items(), ("same-buffer", 64), ("full-update", 128)])
def test_disabled_final_output_values(tmp_path, reuse, base_value):
    import numpy as np
    import sunsim
    from ml_dtypes import bfloat16

    kernel = gemm_reuses_final_output(reuse, write_final_out=False)
    program = tl.compile(kernel, target="sunmmio", execution_backend="sunmmio_sunsim")
    shape = (32, 32)
    layout = sunsim.layout.blockwise()
    result = program(
        sunsim.Input(np.ones(shape, dtype=bfloat16), layout=layout),
        sunsim.Input(np.full(shape, 2, dtype=bfloat16), layout=layout),
        sunsim.Output(shape, np.float32, layout=layout),
        working_dir=tmp_path,
        timeout=120,
    )
    assert result.exit_code == 0
    output = program.adapter.abi.device_param_names.index("Output")
    for core in range(16):
        expected = np.full(shape, base_value, dtype=np.float32)
        if reuse in ("split-init", "partial-update"):
            expected[16:, :] = 128
        elif reuse in ("branch-init", "conditional-update") and core % 2 == 1:
            expected[:, :] = 128
        values = np.fromfile(tmp_path / "outputs" / f"arg{output}" / f"core{core}.dat", np.float32).reshape(shape)
        np.testing.assert_array_equal(values, expected)


@target("Sunmmio")
def gemm_final_output_slice_kernel(partial, write_final_out):
    shape = (32, 32)
    d_shape = (64, 32) if partial else shape
    placement = T.placement.replicated()
    layout = make_zz_layout(shape)

    @T.prim_func
    def main(
        A: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        B: T.MeshTensor(shape, placement, T.bfloat16, layout=layout),
        C: T.MeshTensor(shape, placement, T.float32, layout=layout),
        D: T.MeshTensor(d_shape, placement, T.bfloat16, layout=make_zz_layout(d_shape)),
    ):
        with T.Kernel():
            a = T.alloc_shared(shape, T.bfloat16)
            b = T.alloc_shared(shape, T.bfloat16)
            c = T.alloc_shared(shape, T.float32)
            d = T.alloc_shared(d_shape, T.bfloat16)
            T.copy(A, a)
            T.copy(B, b)
            T.clear(c)
            T.clear(d)
            T.gemm(a, b, c, final_out=d[32:64, :] if partial else d[:, :], write_final_out=write_final_out)
            T.copy(c, C)
            T.copy(d, D)

    return main


def test_gemm_final_output_rejects_active_partial_slice():
    kernel = gemm_final_output_slice_kernel(partial=True, write_final_out=True)
    with pytest.raises(tl.tvm.error.InternalError, match="T.gemm final_out must cover its entire buffer"):
        tl.lower(kernel, target="sunmmio")


@pytest.mark.parametrize(
    ("partial", "write_final_out", "store_dtype"),
    [
        pytest.param(False, True, "bf16", id="active-full-slice"),
        pytest.param(True, False, "f32", id="disabled-partial-slice"),
    ],
)
def test_gemm_final_output_slice_codegen(tmp_path, partial, write_final_out, store_dtype):
    src = _lower_to_llvm(gemm_final_output_slice_kernel(partial, write_final_out), tmp_path)
    mma_stores = [mma.group(5).split(", ")[0] for mma in MMA.finditer(src)]
    assert mma_stores == [f"!suvm.tile_view<32x32x{store_dtype}>"] * 2


def test_gemm_final_output_rejects_non_rsram_destination():
    with tl.tvm.target.Target(SUNMMIO_TARGET_DESC):

        @T.prim_func
        def kernel():
            with T.Kernel():
                a = T.alloc_shared((32, 64), T.bfloat16)
                b = T.alloc_shared((64, 32), T.bfloat16)
                c = T.alloc_shared((32, 32), T.float32)
                d = T.alloc_shared((32, 32), T.bfloat16, scope="shared.asram")
                T.gemm(a, b, c, final_out=d, write_final_out=True)

    with pytest.raises(tl.tvm.error.InternalError, match="Specify invalid scope shared.asram"):
        tl.lower(kernel, target="sunmmio")
