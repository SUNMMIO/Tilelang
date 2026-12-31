"""Probe two reusable receive slots and check the generated SUVM control flow.

Run directly with --output DIR and optionally --elf, or via pytest.
The trace supplies signal observations. No device kernel is launched.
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
from testing.python.sunmmio.common.codegen_validation import codegen_sunmmio_suvm_mlir, validate_suvm_mlir_with_npuir_opt
from testing.python.sunmmio.common.suvm_trace import trace_suvm_control_flow
from testing.python.sunmmio.inter_rank.lowering import lower_to_device_tir
from testing.python.sunmmio.inter_rank.tir_test_utils import collect_calls

_SLOTS, _WIDTH = 2, 32


@T.macro
def _consume(ready, slot, inbox, received, wave, consumed):
    # Only this wait advances the target and allows the payload read.
    T.dist.wait_signal(ready[slot], expected_delta=1)
    received[wave * _SLOTS + slot] = inbox[slot * _WIDTH]
    consumed[slot] = 1


@tilelang.jit(target="sunmmio")
def probe_slots_kernel_factory(world_size: int = 4):
    """Send slot 1 first. While slot 0 is late, slot 1 can still make progress."""

    @T.prim_func
    def main(rank: T.dist.RankId):
        with T.Kernel():
            peer = (rank + 1) % world_size
            ready = T.dist.signals(_SLOTS, kind=T.dist.SignalKind.SRAM_FLAGREG_INC, expect="manual")
            phase = T.dist.signal(kind=T.dist.SignalKind.SRAM_FLAGREG_INC)
            packed = T.alloc_shared((_SLOTS * _WIDTH,), T.int32)
            inbox = T.alloc_shared((_SLOTS * _WIDTH,), T.int32)
            received = T.alloc_shared((32,), T.int32)
            consumed = T.alloc_shared((32,), T.int32)
            for wave in T.serial(2):
                T.fill(consumed, 0)
                T.fill(packed, 0)
                packed[0] = rank * 100 + wave * 10
                packed[_WIDTH] = rank * 100 + wave * 10 + 1
                T.dist.put(packed[_WIDTH : 2 * _WIDTH], inbox[_WIDTH : 2 * _WIDTH], dst_rank=peer, signal=ready[1])
                T.dist.put(packed[0:_WIDTH], inbox[0:_WIDTH], dst_rank=peer, signal=ready[0])
                T.dist.submit()
                for _attempt in T.serial(2):
                    for slot in T.serial(_SLOTS):
                        if consumed[slot] == 0:
                            hit = T.dist.test_signal(ready[slot], expected_delta=1)
                            if hit:
                                _consume(ready, slot, inbox, received, wave, consumed)
                # Drain any late packets before recycling the receive rows.
                for slot in T.serial(_SLOTS):
                    if consumed[slot] == 0:
                        _consume(ready, slot, inbox, received, wave, consumed)
                T.dist.barrier(signal=phase)

    return main


def _check_trace(result, source, world_size):
    # Only the two slots are polled. The third counter is the barrier, with one
    # notification from every other Rank per wave.
    peers = world_size - 1
    delayed = {0: [0, 1, 1, 1], 1: [1, 1, 2]}
    expected = [
        # Wave 0. Slot 1 is consumed first. Retry only slot 0.
        ("fetch", 0, 0),
        ("fetch", 1, 1),
        ("wait", 1),
        ("fetch", 0, 1),
        ("wait", 1),
        ("wait", peers),
        # Wave 1. Stale counts cannot release either slot. Slot 1 becomes
        # ready on the second scan and slot 0 needs the final blocking wait.
        ("fetch", 0, 1),
        ("fetch", 1, 1),
        ("fetch", 0, 1),
        ("fetch", 1, 2),
        ("wait", 2),
        ("wait", 2),
        ("wait", 2 * peers),
    ]
    early = {0: [1, 2], 1: [1, 2]}
    all_ready = []
    for target in (1, 2):
        for slot in (0, 1):
            all_ready.extend([("fetch", slot, target), ("wait", target)])
        all_ready.append(("wait", target * peers))

    for rank in range(world_size):
        peer = (rank + 1) % world_size
        for samples, wanted in ((delayed, expected), (early, all_ready)):
            batches, events = trace_suvm_control_flow(result, source, rank_id=rank, signal_values=samples)
            observed = [("fetch", e[3], e[4]) if e[0] == "fetch" else e for e in events if e[0] in ("fetch", "wait")]
            assert observed == wanted
            first, barrier, second, last = batches
            assert len(barrier) == len(last) == peers
            for batch in (first, second):
                assert len(batch) == 4
                for i, slot in enumerate((1, 0)):
                    data, signal = batch[2 * i : 2 * i + 2]
                    assert data[:2] == ("data", peer)
                    assert data[3] == data[5] == slot * _WIDTH and data[6] == _WIDTH
                    assert signal == ("signal", peer, slot, None)


def _validate(output, world_size, *, elf=False):
    func = probe_slots_kernel_factory.get_tir(world_size=world_size)
    (probe,) = collect_calls(func, "tl.dist_test_signal")
    assert probe.dtype == "bool"
    result = lower_to_device_tir(func)
    device = result.device_mod
    (leaf,) = collect_calls(device, "tl.dist_test_signal_")
    assert leaf.args[0].value == "sram_flagreg_inc" and leaf.dtype == "bool"
    source = codegen_sunmmio_suvm_mlir(
        device, expected_tokens=("suvm.dist.batch_put", "suvm.dist.batch_submit", "suvm.dist.signal_wait", "suvm.dist.signal_fetch")
    )
    output.mkdir(parents=True, exist_ok=True)
    (output / "device_tir.py").write_text(device.script())
    validate_suvm_mlir_with_npuir_opt(source, output, mlir_filename="kernel.mlir", opt_args=("--verify-each", "--suvm-device-validate"))
    _check_trace(result, source, world_size)
    if elf:
        (name,) = device.functions.keys()
        generator = SunmmioSunsimLibraryGenerator(result.target, name.name_hint, requires_sucomm=True)
        generator.update_mlir_source(source)
        generator.update_device_tir_source(device.script())
        generator.compile_lib(output_dir=output)
        assert generator.artifact.elf_path.read_bytes().startswith(b"\x7fELF")


@pytest.mark.parametrize("world_size", [2, 4])
def test_probe_slots_codegen(tmp_path, world_size):
    _validate(tmp_path, world_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--world-size", type=int, default=4, choices=(2, 4))
    parser.add_argument("--elf", action="store_true", help="Also build a SuComm ELF with the installed SunMMIO toolchain.")
    args = parser.parse_args()
    directory = args.output or Path(tempfile.mkdtemp(prefix="probe-slots-"))
    _validate(directory, args.world_size, elf=args.elf)
    print(f"SUVM trace and A4E validation passed{', ELF generated' if args.elf else ''}. No device execution. Artifacts in {directory}")
