from .gemm_base import GemmBase
from tilelang.layout import make_zz_layout, make_nz_layout, make_mxzz_layout
from tilelang.layout.sunmmio_layouts import _make_mxnnz_layout
from tilelang import tvm as tvm
import tvm_ffi
from tvm.target import Target
from tvm import tir
from tilelang.transform.simplify import _Simplify
from tilelang import language as T
from tilelang.utils.language import (
    retrieve_shape,
)
from tilelang.language.utils import (
    buffer_region_to_tile_region,
)

_get_sunmmio_layout_block_shape = tvm_ffi.get_global_func("tl.target.GetSunmmioLayoutBlockShape")


def _sunmmio_block_shape(dtype):
    """Dtype-dependent block shape for Sunmmio A4E Tensor Core.

    Delegates to the C++ GetSunmmioLayoutBlockShape via FFI so that the
    bit-width → block-shape mapping is defined in exactly one place.
    """
    target = Target.current()
    return list(_get_sunmmio_layout_block_shape(target, tvm.DataType(dtype)))


def _is_mx_dtype(dtype) -> bool:
    return _canonical_mx_dtype(dtype) is not None


def _static_int(value, what: str) -> int:
    if isinstance(value, int):
        return value
    if hasattr(value, "value"):
        return int(value.value)
    try:
        return int(value)
    except TypeError as err:
        raise ValueError(f"Sunmmio MX operand alignment check requires static {what}, got {value}") from err


def _check_mx_operand_block_aligned(buffer, axis: int, operand: str, layout_name: str):
    block_extent = 32
    block_align = 2
    extent = _static_int(buffer.shape[axis], f"{operand} shape axis {axis}")
    blocks = (extent + block_extent - 1) // block_extent
    if blocks % block_align != 0:
        raise ValueError(
            f"Sunmmio MX {operand} operand layout {layout_name} requires the aligned axis "
            f"block count to be a multiple of {block_align}; got {blocks} blocks on axis "
            f"{axis} for extent {extent}. Explicit MX operand padding is not implemented yet."
        )


def _canonical_mx_dtype(dtype):
    dtype = T.dtype(dtype)
    if getattr(dtype, "type_code", None) == 129:
        return T.mxfp8
    if getattr(dtype, "type_code", None) == 130:
        return T.mxfp4
    return None


class GemmSunmmio(GemmBase):
    def infer_layout(self, target: Target, thread_nums: int):
        if self.is_gemm_sunmmio_scope():
            # A (ASRAM): ZZ with dtype-dependent block shape
            if _is_mx_dtype(self.A.dtype):
                _check_mx_operand_block_aligned(self.A, -1, "A", "MXZZ")
                a_layout = make_mxzz_layout(self.A, dtype=_canonical_mx_dtype(self.A.dtype))
            else:
                a_block = _sunmmio_block_shape(self.A.dtype)
                a_layout = make_zz_layout(self.A, block_shape=a_block)
            # B (WSRAM): MX uses MXZZ/MXNNZ; non-MX keeps ZZ/NZ.
            rank_b = len(self.B.shape)
            axes_b = [rank_b - 2, rank_b - 1]
            if _is_mx_dtype(self.B.dtype):
                if self.trans_B:
                    _check_mx_operand_block_aligned(self.B, rank_b - 1, "B", "MXZZ")
                    b_layout = make_mxzz_layout(self.B, dtype=_canonical_mx_dtype(self.B.dtype))
                else:
                    _check_mx_operand_block_aligned(self.B, rank_b - 2, "B", "MXNNZ")
                    b_layout = _make_mxnnz_layout(self.B, axes_b, dtype=_canonical_mx_dtype(self.B.dtype))
            else:
                b_block = _sunmmio_block_shape(self.B.dtype)
                if self.trans_B:
                    b_layout = make_zz_layout(self.B, block_shape=b_block)
                else:
                    b_layout = make_nz_layout(self.B.shape, axes_b, b_block)
            # C (RSRAM): ZZ with block shape from GetSunmmioLayoutBlockShape
            c_block = _sunmmio_block_shape(self.C.dtype)
            c_layout = make_zz_layout(self.C, block_shape=c_block)
            layouts = {
                self.A: a_layout,
                self.B: b_layout,
                self.C: c_layout,
            }
            final_out_region = self.gemm_node.finalOutRegion
            if final_out_region is not None:
                final_out = final_out_region.buffer
                if final_out.scope() != "shared.rsram":
                    raise ValueError("SunMMIO T.gemm final_out must be in RSRAM")
                layouts[final_out] = make_zz_layout(final_out, block_shape=_sunmmio_block_shape(final_out.dtype))
            return layouts
        else:
            raise ValueError(f"Unsupported gemm combination of Sunmmio, A: {self.A.scope()}, B: {self.B.scope()}, C: {self.C.scope()}")

    def lower(self, layout_map: dict, target: Target, thread_nums: int, thread_var: tir.Var):
        if self.is_gemm_sunmmio_scope():
            A_shape = retrieve_shape(self.ARegion)
            B_shape = retrieve_shape(self.BRegion)
            C_shape = retrieve_shape(self.CRegion)
            A_arg = buffer_region_to_tile_region(self.ARegion, "r", [r for r in A_shape])
            B_arg = buffer_region_to_tile_region(self.BRegion, "r", [r for r in B_shape])
            C_arg = buffer_region_to_tile_region(self.CRegion, "rw", [r for r in C_shape])

            args = [A_arg, B_arg, C_arg, self.trans_A, self.trans_B, self.clear_accum, self.acc_offset_byte]
            final_out_region = self.gemm_node.finalOutRegion
            if final_out_region is not None:
                out_arg = buffer_region_to_tile_region(final_out_region, "w", retrieve_shape(final_out_region))
                args.extend([out_arg, self.gemm_node.writeFinalOut, self.gemm_node.finalOutOffsetByte])

            @T.prim_func
            def _gemm_sss() -> None:
                tir.call_intrin(
                    "handle",
                    tir.op.Op.get("tl.mma_sunmmio"),
                    *args,
                )

            return _Simplify(_gemm_sss, inline_let=True)

        else:
            raise ValueError(f"Unsupported gemm combination of Sunmmio, A: {self.A.scope()}, B: {self.B.scope()}, C: {self.C.scope()}")

    def is_gemm_sunmmio_scope(self) -> bool:
        a_check = self.A.scope() == "shared.asram"
        b_check = self.B.scope() == "shared.wsram"
        c_check = self.C.scope() == "shared.rsram"
        return a_check and b_check and c_check
