"""Physical source ranges for local producer readiness and sender reuse."""

import re

import pytest
import tilelang
import tilelang.language as T
from tilelang import tvm
from tilelang.layout import CuteLayout
from testing.python.sunmmio.codegen.test_dist_semantics_opt_validate import generate
from testing.python.sunmmio.common.codegen_validation import simplify_suvm_mlir
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_nodes


@tilelang.jit(target="sunmmio")
def producer_kernel(mode, world_size: int = 1):
    @T.prim_func
    def main(A: T.MeshTensor((256,), T.placement.replicated(), T.int32), rank_id: T.dist.RankId, n: T.int32):
        with T.Kernel():
            src = T.alloc_shared((4096,), T.int32)
            dst = T.alloc_shared((16,), T.int32)
            sig = T.dist.signal(kind=T.dist.SignalKind.SRAM_MEMORY, expect="manual")
            T.fill(src, 1)
            b = T.Cast("int32", T.Cast("uint8", n % 2 - 1))
            # Every DMA view is aligned, including the dynamic one.
            producer = (n % 2) * 3840 if mode == "dynamic_dma" else 3840
            start = b * 16 if mode == "dynamic_source" else 0 if mode == "separate" else 4080
            T.copy(A, src[producer : producer + 256])
            T.dist.put(src[start : start + 16], dst, (rank_id + 1) % world_size, signal=sig, submit=True)
            T.dist.wait_signal(sig, expected_delta=T.Cast("uint32", n % 2))

    return main


@tilelang.jit(target="sunmmio")
def disjoint_kernel(matrix, submitted, overlap, world_size: int = 1):
    shape = (32, 32) if matrix else (640,)

    @T.prim_func
    def main(rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared(shape, T.int32)
            dst = T.alloc_shared((1, 32) if matrix else (32,), T.int32)
            s = T.dist.signal(expect="manual")
            T.fill(src, 1)
            for i in T.serial(4):
                T.dist.put(src[i * 4 : i * 4 + 1, :] if matrix else src[i * 128 : i * 128 + 32], dst, (rank_id + 1) % world_size, signal=s)
                if submitted:
                    T.dist.submit()
                for _ in T.serial(1 if matrix else 3):
                    if not matrix:
                        T.dist.wait_signal(s, expected_delta=0)
                    if matrix:
                        src[(i + (0 if overlap else 1)) * 4, 0] = 2
                    else:
                        src[(i + (0 if overlap else 1)) * 128] = 2
                if not submitted:
                    T.dist.submit()
                T.dist.wait_signal(s, expected_delta=1)

    return main


@pytest.mark.parametrize("mode", ["dynamic_source", "dynamic_dma", "constant", "separate"])
def test_local_producer_ready_before_transfer(tmp_path, mode):
    result, source = generate(producer_kernel, tmp_path, mode=mode)
    interval = source.split("suvm.copy_async", 1)[1].split("suvm.dist.batch_put", 1)[0]
    assert ("suvm.sync odma0" in interval) == (mode != "separate")

    # Specialize the already-generated dynamic MLIR, leaving the compiler's
    # descriptor construction and sync decisions intact.
    func = next(iter(result.device_mod.functions.values()))
    arg = next(i for i, v in enumerate(func.params) if v.name == "n")
    for n in (0, 1):
        head, sep, body = source.partition(") {")
        assert sep
        body = re.sub(rf"%arg{arg}\b", "%fixed_n", body)
        fixed = simplify_suvm_mlir(
            f"{head}{sep}\n    %fixed_n = arith.constant {n} : i32\n{body}",
            opt_args=("--canonicalize", "--cse", "--sccp", "--canonicalize"),
        )
        consts = dict(re.findall(r"(%[\w-]+) = arith.constant (\d+) : index", fixed))
        # The fill may span several tiles. Its loop index is unrelated to
        # the DMA and put descriptors, which must both be constant here.
        views = {
            v: (buf, int(consts[ix]) * int(width), int(width))
            for v, buf, ix, width in re.findall(
                r"(%[\w-]+) = suvm.get_partitioned_tile_view (%[\w-]+) indices = \[(%[\w-]+)\][^\n]* -> !suvm.tile_view<(\d+)xi32>", fixed
            )
            if ix in consts
        }
        dest = re.search(r"suvm.copy_async %[^,]+, (%[\w-]+)", fixed)[1]
        src = re.search(r"suvm.dist.batch_put %[^,]+, %[^,]+, (%[\w-]+)", fixed)[1]
        assert views[src][0] == views[dest][0]
        assert views[dest][1:] == ((n % 2) * 3840 if mode == "dynamic_dma" else 3840, 256)
        assert views[src][1:] == ((((n % 2 - 1) & 255) * 16 if mode == "dynamic_source" else 0 if mode == "separate" else 4080), 16)


@pytest.mark.parametrize("matrix", [False, True])
@pytest.mark.parametrize("submitted", [False, True])
@pytest.mark.parametrize("overlap", [False, True])
def test_source_reuse_uses_invariant_physical_dimensions(tmp_path, matrix, submitted, overlap):
    opts = dict(matrix=matrix, submitted=submitted, overlap=overlap)
    if overlap and not submitted:
        with pytest.raises(tvm.error.InternalError, match="source is modified"):
            generate(disjoint_kernel, tmp_path, **opts)
        return
    _, source = generate(disjoint_kernel, tmp_path, **opts)
    if submitted:
        window = source.split("suvm.dist.batch_submit", 1)[1].split("suvm.tile.store", 1)[0]
        assert ("suvm.dist.flush" in window) == overlap


@tilelang.jit(target="sunmmio")
def slot_kernel(period, partial, world_size: int = 1):
    width = 256 if partial else 512

    @T.prim_func
    def main(A: T.MeshTensor((width,), T.placement.replicated(), T.int32), rank_id: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((2048,), T.int32)
            dst = T.alloc_shared((512,), T.int32)
            ready = T.dist.signal(expect="manual")
            if partial:
                T.fill(src, 0)
            for i in T.serial(4):
                slot = (rank_id + i) % period if period else i
                start = slot * 512
                write = (i - 1) % 4 * 512 if partial else start
                T.copy(A, src[write : write + width])
                T.dist.put(src[start : start + 512], dst, (rank_id + 1) % world_size, signal=ready, submit=True)

    return main


@pytest.mark.parametrize(
    "period,partial,needs_wait",
    [(0, False, False), (4, False, False), (2, False, False), (3, False, False), (1, False, True), (0, True, True)],
    ids=["linear", "rotation", "ping-pong", "triple-buffer", "same-slot", "partial-overlap"],
)
def test_cross_iteration_copy_protects_previous_sends(tmp_path, period, partial, needs_wait):
    _, source = generate(slot_kernel, tmp_path, period=period, partial=partial)
    before_copy, after_copy = source.split("suvm.copy_async")
    assert ("suvm.dist.flush" in before_copy) == needs_wait
    before_submit, after_submit = after_copy.split("suvm.dist.batch_submit")
    assert "suvm.dist.flush" not in before_submit
    assert after_submit.count("suvm.dist.flush") == 1


@tilelang.jit(target="sunmmio")
def dram_slice_kernel(submitted, overlap, dynamic=False, world_size: int = 2):
    n = T.dynamic("n") if dynamic else 512
    start = 0 if overlap else 256

    @T.prim_func
    def main(
        A: T.MeshTensor((n,), T.placement.replicated(), T.int32),
        B: T.MeshTensor((256,), T.placement.replicated(), T.int32),
        rank: T.dist.RankId,
    ):
        with T.Kernel():
            if dynamic:
                T.assume(n >= 512)
            ready = T.dist.signal()
            scratch = T.alloc_shared((256,), T.int32)
            T.fill(scratch, 23)
            T.dist.put(A[:256], B, (rank + 1) % world_size, signal=ready)
            if submitted:
                T.dist.submit()
            T.copy(scratch, A[start : start + 256])
            if not submitted:
                T.dist.submit()
            T.dist.wait_signal(ready)

    return main


def _check_dram_source_reuse(kernel, tmp_path, submitted, expect_overlap, **kwargs):
    if expect_overlap and not submitted:
        with pytest.raises(tvm.error.InternalError, match="source is modified"):
            generate(kernel, tmp_path, submitted=submitted, **kwargs)
        return
    result, source = generate(kernel, tmp_path, submitted=submitted, **kwargs)
    tir = result.device_mod.script()
    assert (tir.index("T.dist_wait_send()") < tir.index("T.dma_copy")) == expect_overlap
    assert (source.index("suvm.dist.flush") < source.index("suvm.copy_async")) == expect_overlap


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
@pytest.mark.parametrize("submitted", [False, True], ids=["queued", "submitted"])
@pytest.mark.parametrize("overlap", [False, True], ids=["disjoint", "overlap"])
def test_compact_dram_slices(tmp_path, submitted, overlap, dynamic):
    _check_dram_source_reuse(dram_slice_kernel, tmp_path, submitted, overlap, overlap=overlap, dynamic=dynamic)


@tilelang.jit(target="sunmmio")
def dynamic_matrix_kernel(row, col, submitted, world_size: int = 2):
    m = T.dynamic("m")

    @T.prim_func
    def main(
        A: T.MeshTensor((m, 64), T.placement.replicated(), T.float32),
        B: T.MeshTensor((32, 32), T.placement.replicated(), T.float32),
        rank: T.dist.RankId,
    ):
        with T.Kernel():
            T.assume(m >= 64)
            ready = T.dist.signal()
            scratch = T.alloc_shared((32, 32), T.float32)
            T.fill(scratch, T.float32(23))
            T.dist.put(A[:32, :32], B, (rank + 1) % world_size, signal=ready)
            if submitted:
                T.dist.submit()
            T.copy(scratch, A[row : row + 32, col : col + 32])
            if not submitted:
                T.dist.submit()
            T.dist.wait_signal(ready)

    return main


@pytest.mark.parametrize("submitted", [False, True], ids=["queued", "submitted"])
@pytest.mark.parametrize("row,col", [(32, 0), (0, 32), (0, 0)], ids=["next-row", "next-column", "same-tile"])
def test_dynamic_matrix_send_source(tmp_path, row, col, submitted):
    _check_dram_source_reuse(dynamic_matrix_kernel, tmp_path, submitted, row == col == 0, row=row, col=col)


@tilelang.jit(target="sunmmio")
def dram_slot_kernel(reuse, world_size: int = 2):
    @T.prim_func
    def main(
        A: T.MeshTensor((1024,), T.placement.replicated(), T.int32),
        B: T.MeshTensor((1024,), T.placement.replicated(), T.int32),
        rank: T.dist.RankId,
    ):
        with T.Kernel():
            scratch = T.alloc_shared((256,), T.int32)
            T.fill(scratch, 23)
            ready = T.dist.signal(expect="manual")
            for i in T.serial(4):
                start = 0 if reuse else i * 256
                T.copy(scratch, A[start : start + 256])
                T.dist.put(A[start : start + 256], B[i * 256 : i * 256 + 256], (rank + 1) % world_size, signal=ready, submit=True)

    return main


@pytest.mark.parametrize("reuse", [False, True])
def test_cross_iteration_dram_slots(tmp_path, reuse):
    _, source = generate(dram_slot_kernel, tmp_path, reuse=reuse)
    before, after = source.split("suvm.copy_async")
    assert before.count("suvm.dist.flush") == int(reuse)
    assert after.index("suvm.dist.batch_submit") < after.index("suvm.dist.flush")
    assert after.count("suvm.dist.flush") == 1


@tilelang.jit(target="sunmmio")
def strided_source_kernel(stride, tiled, world_size: int = 2):
    src_layout = CuteLayout([5, 4096], [5, 4096], [stride, 1], [1, 1])._inner
    dst_layout = CuteLayout([4, 4096], [4, 4096], [4096, 1], [1, 1])._inner

    @T.prim_func
    def main(rank: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((5, 4096), T.int32)
            dst = T.alloc_shared((4, 4096), T.int32)
            T.annotate_layout({src: src_layout, dst: dst_layout})
            ready = T.dist.signal(expect="manual")
            for i in T.serial(4):
                if tiled:
                    for j in T.serial(32):
                        for lane in T.Tiles((128,)):
                            src[i, j * 128 + lane] = i + 1
                else:
                    src[i, 0] = i + 1
                T.dist.put(src[i, :], dst[i, :], (rank + 1) % world_size, signal=ready, submit=True)

    return main


@pytest.mark.parametrize("stride", [3968, 4096])
@pytest.mark.parametrize("tiled", [False, True], ids=["scalar", "nested-tile"])
def test_strided_source_waits_before_overlapping_row_store(tmp_path, stride, tiled):
    result, source = generate(strided_source_kernel, tmp_path, stride=stride, tiled=tiled)
    # Check the row loop itself, since a wait before entering it cannot
    # protect one iteration's send from the next iteration's write.
    (rows,) = collect_nodes(result.device_mod, tvm.tir.For, lambda loop: int(loop.extent) == 4)
    row_loop = rows.body.script()
    assert row_loop.count("T.dist_wait_send()") == int(stride < 4096)
    before, after = source.split("suvm.dist.batch_submit")
    assert before.count("suvm.dist.flush") == int(stride < 4096)
    if stride < 4096:
        assert row_loop.index("T.dist_wait_send()") < row_loop.index("src[")
        assert before.index("scf.for") < before.index("suvm.dist.flush") < before.index("suvm.tile.store")
    assert after.count("suvm.dist.flush") == 1


@tilelang.jit(target="sunmmio")
def peer_batch_kernel(ack, world_size: int = 4):
    @T.prim_func
    def main(A: T.MeshTensor((256,), T.placement.replicated(), T.int32), rank: T.dist.RankId, active: T.int32):
        with T.Kernel():
            src = T.alloc_shared((256,), T.int32)
            dst = T.alloc_shared((world_size * 512,), T.int32)
            ready = T.dist.signal(expect="manual")
            T.fill(src, 1)
            T.dist.put(src, dst[rank * 512 : rank * 512 + 256], (rank + 1) % world_size, signal=ready, submit=True)
            for offset in T.serial(1, world_size):
                peer = (rank + offset) % world_size
                if active > 0:
                    T.dist.put(A, dst[rank * 512 + 256 : rank * 512 + 512], peer, signal=ready)
                if ack:
                    T.dist.put_signal(ready, peer)
            T.dist.submit()
            T.copy(A, src)

    return main


@pytest.mark.parametrize("ack", [False, True])
def test_peer_loop_mandatory_ack_releases_prior_payload(tmp_path, ack):
    # An unconditional ACK makes the second batch nonempty even when no
    # peer receives data. Without it the first source can still be live.
    _, source = generate(peer_batch_kernel, tmp_path, world_size=4, ack=ack)
    first, batch, tail = source.split("suvm.dist.batch_submit")
    assert "scf.for" in batch and "suvm.dist.batch_put" in batch
    assert "suvm.dist.flush" not in first + batch
    before, after = tail.split("suvm.copy_async")
    assert before.count("suvm.dist.flush") == int(not ack)
    assert after.count("suvm.dist.flush") == int(ack)


@tilelang.jit(target="sunmmio")
def metadata_kernel(reuse, world_size: int = 2):
    @T.prim_func
    def main(rank: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((4, 2, 32), T.float32)
            dst = T.alloc_shared((4, 2, 32), T.float32)
            ready = T.dist.signal(expect="manual")
            for i in T.serial(4):
                slot = 0 if reuse else i
                for lane in T.Tiles((32,)):
                    src[slot, 0, lane] = T.float32(1)
                    src[slot, 1, lane] = T.float32(2)
                T.dist.put(src[slot, :, :], dst[i, :, :], (rank + 1) % world_size, signal=ready, submit=True)

    return main


@pytest.mark.parametrize("reuse", [False, True])
def test_tile_store_protects_only_overlapping_metadata_slots(tmp_path, reuse):
    _, source = generate(metadata_kernel, tmp_path, reuse=reuse)
    before, after = source.split("suvm.dist.batch_submit")
    assert before.count("suvm.dist.flush") == int(reuse)
    if reuse:
        assert before.index("suvm.dist.flush") < before.index("suvm.tile.store")
    assert after.count("suvm.dist.flush") == 1


@tilelang.jit(target="sunmmio")
def blocked_send_kernel(count, dynamic, world_size: int = 2):
    @T.prim_func
    def main(rank: T.dist.RankId):
        with T.Kernel():
            src = T.alloc_shared((13, 2, 32), T.float32)
            dst = T.alloc_shared((13, 2, 32), T.float32)
            ready = T.dist.signal(expect="manual")
            members = T.dist.signals(count, kind=T.dist.SignalKind.SRAM_FLAGREG_VALUE, expect="manual")
            deltas = T.alloc_shared((16,), T.uint32)
            T.fill(deltas, T.uint32(1))
            T.fill(src, T.float32(1))
            for i in T.serial(3):
                for lane in T.Tiles((32,)):
                    src[i * 4, 0, lane] = T.float32(2)
                if dynamic:
                    done = T.dist.completion(members, expected_deltas=deltas[:count])
                    while T.dist.has_pending(done):
                        member = T.dist.wait_any(done)
                        slot = i * 4 + member
                        T.dist.put(src[slot, :, :], dst[slot, :, :], (rank + 1) % world_size, signal=ready, submit=True)
                else:
                    for peer in T.serial(count):
                        slot = i * 4 + peer
                        T.dist.put(src[slot, :, :], dst[slot, :, :], (rank + 1) % world_size, signal=ready, submit=True)

    return main


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("count", [4, 5])
def test_block_boundary_includes_every_possible_member(tmp_path, count, dynamic):
    # Member 4 can still be in flight when the next iteration writes slot 0.
    _, source = generate(blocked_send_kernel, tmp_path, count=count, dynamic=dynamic)
    before, after = source.split("suvm.dist.batch_submit")
    assert before.count("suvm.dist.flush") == int(count == 5)
    if count == 5:
        store = re.search(r"suvm\.tile\.store .* !suvm\.tile<32xf32>", before)
        assert store and before.index("suvm.dist.flush") < store.start()
    assert after.count("suvm.dist.flush") == 1
