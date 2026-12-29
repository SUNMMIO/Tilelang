"""Serialization and higher-rank contracts for public parity packing."""

import pytest
import tilelang.language as T
from tilelang.layout import make_row_major
from types import SimpleNamespace
from tilelang import tvm
from tvm.script import tir as parser
from testing.python.sunmmio.common.codegen_validation import (
    codegen_sunmmio_suvm_mlir,
    lower_sunmmio_kernel_to_device_tir,
    validate_suvm_mlir_with_npuir_opt,
)


def rank_three():
    src = (2, 8, 256)
    dst = (2, 8, 128)
    placement = T.placement.replicated()

    @T.prim_func
    def main(
        A: T.MeshTensor(src, placement, T.bfloat16, layout=make_row_major(src)),
        B: T.MeshTensor(dst, placement, T.bfloat16, layout=make_row_major(dst)),
    ):
        with T.Kernel():
            a = T.alloc_shared(src, T.bfloat16, scope="shared.rsram")
            b = T.alloc_shared(dst, T.bfloat16, scope="shared.rsram")
            T.copy(A, a)
            T.pack_odd(a, b)
            T.copy(b, B)

    return main


def test_rank_three(tmp_path):
    mod = lower_sunmmio_kernel_to_device_tir(rank_three())
    ir = codegen_sunmmio_suvm_mlir(mod)
    validate_suvm_mlir_with_npuir_opt(ir, tmp_path, opt_args=("--verify-each", "--suvm-to-llvm-pipeline"))
    assert "suvm.tile.pick" not in ir and "suvm.tile.set" not in ir


@pytest.mark.parametrize("parity", [0, 1])
def test_public_op_script_roundtrip(parity):
    @T.prim_func
    def main(A: T.Tensor((8, 256), T.bfloat16, scope="shared.rsram"), B: T.Tensor((8, 128), T.bfloat16, scope="shared.rsram")):
        if parity == 0:
            T.pack_even(A, B)
        else:
            T.pack_odd(A, B)

    # Parse the script to ensure the printer emits a real frontend interface,
    # not an internal constructor unavailable in tilelang.language.
    script = main.script()
    namespace = SimpleNamespace(
        **{
            **vars(parser),
            "region": lambda *args: tvm.tir.call_intrin("handle", tvm.ir.Op.get("tl.tileop.region"), *args),
            "pack_even": T.pack_even,
            "pack_odd": T.pack_odd,
        }
    )
    reconstructed = tvm.script.from_source(script, extra_vars={"T": namespace})
    tvm.ir.assert_structural_equal(main, reconstructed, map_free_vars=True)
