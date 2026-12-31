"""Check nonblocking Rank progress with a ring exchange and a CPU trace.

Run this file directly, optionally with --elf --output DIR, or via pytest.
Both paths validate compilation only. Neither launches the device kernel.
"""

import argparse
from pathlib import Path
import sys
import tempfile

import pytest

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[5]))

import tilelang
import tilelang.language as T
from tilelang.jit.adapter.sunmmio.libgen import SunmmioSunsimLibraryGenerator
from tilelang.layout import make_aligned_row_major
from tilelang.utils.target import get_sunmmio_target_mesh_config
from testing.python.sunmmio.common.codegen_validation import codegen_sunmmio_suvm_mlir, validate_suvm_mlir_with_npuir_opt
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_calls, strip_casts

_WAVES, _SLOTS, _WIDTH = 3, 3, 256  # One 1 KiB int32 row per core and packet.


@tilelang.jit(target="sunmmio")
def try_wait_any_kernel_factory(world_size: int = 4):
    """Send slot 2 first, then slot 0. Skip the middle wave and reuse the same signals."""
    mesh = get_sunmmio_target_mesh_config()

    def tensor(rows):
        shape = (world_size * mesh[0] * rows, mesh[1] * _WIDTH)
        layout = make_aligned_row_major(shape, T.int32, align_bytes=1024)
        return T.MeshTensor(shape, T.placement.full_shard(0, 1), mesh, T.int32, layout=layout, rank_placement=T.dist.placement.shard(0))

    @T.prim_func
    def main(Packed: tensor(_WAVES * _SLOTS), Inbox: tensor(_SLOTS), Trace: tensor(_WAVES), rank: T.dist.RankId):
        with T.Kernel():
            T.assume(rank >= 0 and rank < world_size)
            peer = (rank + 1) % world_size
            ready = T.dist.signals(_SLOTS, kind=T.dist.SignalKind.DRAM_FLAGREG_INC, expect="manual")
            phase = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            deltas = T.alloc_shared((_SLOTS,), T.int32)
            row = T.alloc_shared((1, _WIDTH), T.int32)
            trace = T.alloc_shared((1, _WIDTH), T.int32)
            T.annotate_layout(
                {
                    row: make_aligned_row_major(row, T.int32, align_bytes=1024),
                    trace: make_aligned_row_major(trace, T.int32, align_bytes=1024),
                }
            )
            for wave in T.serial(_WAVES):
                T.fill(trace, -1)
                base = wave * _SLOTS
                deltas[0] = T.if_then_else(wave == 1, 0, 1)
                deltas[1] = 0
                deltas[2] = T.if_then_else(wave == 1, 0, 1)
                progress = T.dist.completion(ready, expected_deltas=deltas)
                before = T.dist.try_wait_any(progress)
                trace[0, 0] = before
                # No peer can overwrite the previous wave until everyone has
                # read its payload and probed the new generation.
                T.dist.barrier(signal=phase)
                if wave != 1:
                    T.dist.put(Packed[base + 2, 0:_WIDTH], Inbox[2, 0:_WIDTH], dst_rank=peer, signal=ready[2], submit=True)
                    # Wait for the existing physical target without consuming the completion member.
                    T.dist.wait_signal(ready[2], expected_delta=0)
                hit = T.dist.try_wait_any(progress)
                trace[0, 1] = hit
                if hit >= 0 and hit < _SLOTS:
                    T.copy(Inbox[hit, 0:_WIDTH], row[0, 0:_WIDTH])
                    trace[0, 5] = row[0, 0]
                again = T.dist.try_wait_any(progress)
                trace[0, 2] = again
                # Hold back slot 0 until the second probe of slot 2 has missed.
                T.dist.barrier(signal=phase)
                if wave != 1:
                    T.dist.put(Packed[base, 0:_WIDTH], Inbox[0, 0:_WIDTH], dst_rank=peer, signal=ready[0], submit=True)
                if T.dist.has_pending(progress):
                    last = T.dist.wait_any(progress)
                    trace[0, 3] = last
                    if last >= 0 and last < _SLOTS:
                        T.copy(Inbox[last, 0:_WIDTH], row[0, 0:_WIDTH])
                        trace[0, 6] = row[0, 0]
                empty = T.dist.try_wait_any(progress)
                trace[0, 4] = empty
                T.dist.wait_all(progress)
                T.copy(trace[0, 0:_WIDTH], Trace[wave, 0:_WIDTH])

    return main


def reference_trace(source_words):
    """First seven Trace words per wave, given the previous Rank's Packed[:, 0] on this core."""
    counts, targets, pending = [0] * _SLOTS, [0] * _SLOTS, []

    def poll():
        for slot in pending:
            if counts[slot] >= targets[slot]:
                pending.remove(slot)
                return slot
        return -1

    rows = []
    for wave in range(_WAVES):
        if wave != 1:
            pending.extend((0, 2))
        for slot in pending:
            targets[slot] += 1

        before = poll()
        if wave != 1:
            counts[2] += 1
        hit, again = poll(), poll()
        if wave != 1:
            counts[0] += 1
        last, empty = poll(), poll()
        assert not pending
        payload = [source_words[wave * _SLOTS + slot] if slot >= 0 else -1 for slot in (hit, last)]
        rows.append([before, hit, again, last, empty, *payload])
    return rows


def test_reference_trace():
    assert reference_trace(range(_WAVES * _SLOTS)) == [
        [-1, 2, -1, 0, -1, 2, 0],
        [-1, -1, -1, -1, -1, -1, -1],
        [-1, 2, -1, 0, -1, 8, 6],
    ]


def _validate(output, world_size, *, elf=False):
    func = try_wait_any_kernel_factory.get_tir(world_size=world_size)
    assert len(collect_calls(func, "tl.dist_try_wait_any")) == 4
    result = lower_to_device_tir(func)
    device = result.device_mod
    probes = collect_calls(device, "tl.dist_try_wait_any_")
    assert len(probes) == 4 and all(call.dtype == "int32" for call in probes)
    assert len(collect_calls(device, "tl.dist_wait_any_")) == 2  # explicit wait and final drain
    # expected_delta=0 must still wait on slot 2's cumulative target, not a literal zero.
    (confirm,) = [call for call in collect_calls(device, "tl.dist_wait_signal_") if call.args[0].value == "dram_flagreg_inc"]
    target = strip_casts(confirm.args[2])
    assert int(confirm.args[1]) == 2 and int(target.indices[0]) == 2
    source = codegen_sunmmio_suvm_mlir(
        device, expected_tokens=("suvm.dist.batch_put", "suvm.dist.batch_submit", "suvm.dist.signal_wait", "suvm.dist.signal_fetch")
    )
    assert any("suvm.dist.signal_wait" in line and "space = global" in line and "cmp = ge" in line for line in source.splitlines())
    output.mkdir(parents=True, exist_ok=True)
    (output / "device_tir.py").write_text(device.script())
    validate_suvm_mlir_with_npuir_opt(source, output, mlir_filename="kernel.mlir", opt_args=("--verify-each", "--suvm-device-validate"))
    if elf:
        (name,) = device.functions.keys()
        generator = SunmmioSunsimLibraryGenerator(result.target, name.name_hint, requires_sucomm=True)
        generator.update_mlir_source(source)
        generator.update_device_tir_source(device.script())
        generator.compile_lib(output_dir=output)
        assert generator.artifact.elf_path.read_bytes().startswith(b"\x7fELF")


@pytest.mark.parametrize("world_size", [2, 4])
def test_try_wait_any_codegen(tmp_path, world_size):
    _validate(tmp_path, world_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--world-size", type=int, default=4, choices=(2, 4))
    parser.add_argument("--elf", action="store_true", help="Also build a SuComm ELF with the installed SunMMIO toolchain.")
    args = parser.parse_args()
    directory = args.output or Path(tempfile.mkdtemp(prefix="try-wait-any-"))
    test_reference_trace()
    _validate(directory, args.world_size, elf=args.elf)
    print(f"CPU trace and SUVM validation passed{', ELF generated' if args.elf else ''}. No device execution. Artifacts in {directory}")
