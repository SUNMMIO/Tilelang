"""Two-rank execution handoff: device assertions check data and both guard regions."""

import numpy as np
import pytest
import tilelang
import tilelang.language as T
from testing.python.sunmmio.codegen.test_dist_semantics_opt_validate import generate
from testing.python.sunmmio.common.codegen_validation import validate_suvm_mlir_with_npuir_opt


@tilelang.jit(target="sunmmio", execution_backend="sunmmio_sunsim")
def p2p_receipt_kernel(rounds=2, world_size: int = 2, check_on_device=True):
    @T.prim_func
    def main(
        rank_id: T.dist.RankId,
        receipt: T.MeshTensor((768,), T.placement.replicated(), T.int32),
    ):
        with T.Kernel():
            src = T.alloc_shared((512,), T.int32)
            window = T.alloc_shared((768,), T.int32)
            data = T.dist.signal(kind=T.dist.SignalKind.SRAM_MEMORY, expect="manual")
            ack = T.dist.signal(kind=T.dist.SignalKind.SRAM_MEMORY, expect="manual")
            if rank_id == 0:
                for lane in T.Parallel(512):
                    src[lane] = 1024 + lane
                T.dist.wait_signal(ack, expected_delta=1)
            else:
                T.fill(window, -1)
                if check_on_device:
                    assert window[256] == -1, "receive slot initialization"
                T.dist.put_signal(ack, 0, submit=True)
            for it in T.serial(rounds):
                if rank_id == 0:
                    T.dist.put(src[it * 256 : it * 256 + 256], window[256:512], 1, signal=data, submit=True)
                    T.dist.wait_signal(ack, expected_delta=1)
                else:
                    T.dist.wait_signal(data, expected_delta=1)
                    if check_on_device:
                        for lane in T.serial(256):
                            assert window[256 + lane] == 1024 + it * 256 + lane, "incorrect received payload"
                            assert window[lane] == -1 and window[512 + lane] == -1, "receive slot guard overwritten"
                    T.dist.put_signal(ack, 0, submit=True)
            if rank_id == 1:
                T.copy(window, receipt)

    return main


@pytest.mark.parametrize("rounds", [1, 2])
def test_two_rank_payload_and_guard_fixture_compiles(tmp_path, rounds):
    # The assertions below check the generated receiver path. Running the
    # kernel on two ranks will check every payload element and both guards.
    _, source = generate(p2p_receipt_kernel, tmp_path, rounds=rounds)
    receiver_wait = source.rindex("suvm.dist.signal_wait")
    ack = source.rindex("suvm.dist.batch_signal")
    assert source.index("suvm.dist.batch_put") < receiver_wait < ack
    assert source[receiver_wait:ack].count("llvm.intr.trap") == 2


def test_two_rank_payload_fixture_lowers_with_sucomm(tmp_path):
    _, source = generate(p2p_receipt_kernel, tmp_path, rounds=2, check_on_device=False)
    assert source.index("suvm.dist.signal_reset") < source.index("suvm.dist.init ")
    assert source.index("suvm.dist.init_wait") < source.index("suvm.dist.batch_put")
    result = validate_suvm_mlir_with_npuir_opt(source, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
    assert "__suvm_dist_batch_put_rsram_rsram" in result.stdout


@pytest.mark.sunmmio_sunsim
@pytest.mark.sunmmio_closed_runtime
def test_two_rank_jit_transfers_payload_and_preserves_guards(tmp_path, monkeypatch):
    sunsim = pytest.importorskip("sunsim")
    monkeypatch.setattr(tilelang.env, "TILELANG_DISABLE_CACHE", "1")
    kernel = p2p_receipt_kernel.compile(rounds=2, world_size=2, check_on_device=False)
    group = sunsim.CommGroup(devices=2)
    receipts = [group[rank].global_tensor((768,), np.int32) for rank in range(2)]
    result = kernel(
        group=group,
        rank_args=[(receipts[0],), (receipts[1],)],
        timeout=120,
        working_dir=tmp_path,
    )
    assert result.exit_code == 0
    assert "User checkpoint 60417" not in (tmp_path / "gem5/gem5_stdout.txt").read_text()
    expected = np.full(768, -1, dtype=np.int32)
    expected[256:512] = np.arange(1280, 1536, dtype=np.int32)
    np.testing.assert_array_equal(receipts[1].result, expected)
