"""Loop related language interfaces in TileLang."""

from __future__ import annotations
from typing import Any
from collections.abc import Iterable
from tvm import tir
from tvm.tir import IntImm
import tvm.script.ir_builder.tir as tb_tir
from .eager.builder import SerialForWithStep, UnrollForWithStep, unwrap_expr
from tilelang import _ffi_api
from tvm.script.ir_builder.tir import frame


def _normalized_for(start, stop, step, unroll, stepped, annotations):
    start, stop, step = unwrap_expr(start), unwrap_expr(stop), unwrap_expr(step)
    if isinstance(step, (int, IntImm)) and (step if isinstance(step, int) else step.value) == 0:
        raise ValueError("Invalid stepped serial: step must be non-zero")
    if isinstance(step, int) and step >= 1 << 63:
        step = tir.const(step, "uint64")
    return _ffi_api.NormalizedFor(start, stop, step, unroll, stepped, annotations or {})


def Parallel(
    *extents: int | tir.PrimExpr,
    coalesced_width: int | None = None,
    loop_layout: Any | None = None,
) -> frame.ForFrame:
    """Tools to construct nested parallel for loop.
       This can be used to create element-wise tensor expression.

    Parameters
    ----------
    extents : PrimExpr
        The extents of the iteration.

    coalesced_width : Optional[int]
        The coalesced width of the parallel loop.

    loop_layout : Optional[Fragment]
        A layout annotation for the parallel loop nest, expressed as a
        ``T.Fragment``. When provided, it is attached as the
        ``"parallel_loop_layout"`` annotation on the outermost parallel loop.
        For a k-dimensional ``T.Parallel(...)`` nest, the fragment's
        ``InputDim`` must equal ``k``.

    Notes on layout constraints
    ---------------------------
    TileLang validates parallel loop layout annotations during
    ``tl.transform.LayoutInference`` with ``ParallelLoopLayoutValidator``.
    The key constraints are:

    - Every parallel loop must be covered by a layout annotation after
      layout inference. For a nested parallel nest, this annotation must live
      on the outermost loop; inner parallel loops must not carry the layout
      annotation themselves.
    - For a nest depth of ``k``, the layout must satisfy
      ``InputDim == k``.
    - Violations (missing annotation on the outermost loop, annotations on
      inner loops, or mismatched ``InputDim``) cause a compilation error.

    Rationale: inner loops cannot control/annotate their outer loops, while the
    outermost loop can manage its inner nest. Therefore the layout is placed on
    the outermost loop so lowering passes can rewrite the entire region.

    To make this easy, ``T.Parallel`` attaches any provided ``loop_layout``
    to the outermost generated loop only. If you omit ``loop_layout``, the
    compiler will try to infer a valid layout and attach it during the
    LayoutInference pass.

    Returns
    -------
    res : frame.ForFrame
        The ForFrame.
    """
    annotations: dict[str, Any] = {}
    if coalesced_width is not None:
        annotations["coalesced_width"] = coalesced_width
    if loop_layout is not None:
        # Pass through to C++ as the standard parallel loop layout key.
        # The builder will attach it only on the outermost parallel loop.
        annotations["parallel_loop_layout"] = loop_layout
    return _ffi_api.Parallel(extents, annotations)  # type: ignore[attr-defined] # pylint: disable=no-member


_TileHint = int | tuple[int | None, ...] | None
_TILE_FACTORS = (1, 2, 4, 8, 16)


def _tile_factors(name: str, hint: _TileHint, rank: int) -> tuple[IntImm | None, ...]:
    """Normalize the scalar shorthand to a factor on the outermost axis."""
    factors = hint if isinstance(hint, tuple) else (hint,) + (None,) * (rank - 1)
    if len(factors) != rank:
        raise ValueError(f"T.Tiles {name} requires one factor per logical axis")
    for factor in factors:
        if factor is None:
            continue
        if type(factor) is not int:
            raise TypeError(f"T.Tiles {name} must be a static Python integer")
        if factor not in _TILE_FACTORS:
            raise ValueError(f"T.Tiles {name} must be one of {_TILE_FACTORS}, but got {factor}")
    return tuple(IntImm("int32", factor) if factor is not None else None for factor in factors)


def Tiles(
    domain: tir.Buffer | Iterable[int | tir.PrimExpr],
    parallel: bool = False,
    unroll: _TileHint = None,
    unroll_and_jam: _TileHint = None,
    *,
    tile_size: tuple[int, ...] | list[int] | None = None,
):
    """Construct a tiled loop over an explicit logical domain.

    The preferred form is ``T.Tiles([m, n], parallel=True)`` where the
    extents describe the logical computation domain. Passing a buffer remains
    supported as a compatibility path and uses ``buffer.shape`` as the domain.

    parallel:
        True  -> no loop-carried dependency
        False -> loop carries dependency (e.g. reduction)

    unroll:
        Optional loop-unroll factor: 1, 2, 4, 8, or 16. An integer applies to
        the outermost loop; a tuple supplies one factor per logical axis.
        Use None for automatic selection on an axis.

    unroll_and_jam:
        Optional unroll-and-jam factor, with the same scalar and tuple forms.

    tile_size:
        Exact execution tile for this loop only. Pass a tuple or list of
        positive static integers in logical domain order, one per axis.
        Omit it to let TileView inference choose an efficient legal tile.

        The primary use on A4E is to improve Vector Core register utilization.
        Keep the inferred baseline and try large legal tiles first. For a
        32×32 ZZ block, try (32, 32), (16, 32), then (8, 32). Each full BF16
        operand then carries 4, 2, or 1 register widths of data, respectively.

        A 4096-bit register holds 256 BF16 or 128 FP32 elements. An older
        planner limited each operand to one register. Adding a full FP32
        operand could shrink a shared (8, 32) tile to (4, 32), leaving each
        BF16 tile half full. The current default uses a shared 256-element
        budget, so (8, 32) can span two register widths for FP32. Check the
        lowered tile, spills, numerical results and cycles for each candidate.

        Smaller sizes such as (128,) are also valid when the access pattern
        permits them. Layouts, offsets and explicit buffer TileViews still
        apply. Narrow 2D slices require complete tiles. An infeasible request
        fails at compile time.

    On SunMMIO, repeated waits after ordinary tile accesses can be tuned
    independently of the loop hints. Pass
    ``pass_configs={"tl.sunmmio_delegate_tile_waits": True}`` to
    ``tilelang.compile`` or ``tilelang.jit``. This experimental option is off
    by default and requires SUVM sync insertion. Keep the loop parameters
    fixed when comparing output correctness and full-kernel cycles.
    """
    extents = tuple(domain.shape if isinstance(domain, tir.Buffer) else domain)
    annotations: dict[str, Any] = {
        "tile.loop_parallel": IntImm("int32", 1 if parallel else 0),
        "tile.domain": extents,
        "tile.loop_stage": IntImm("int32", 0),  # Before tile loop legalization.
    }
    if tile_size is not None:
        if not isinstance(tile_size, (tuple, list)) or len(tile_size) != len(extents):
            raise ValueError("T.Tiles tile_size requires one extent per logical axis")
        if any(type(size) is not int or not 0 < size < 2**31 for size in tile_size):
            raise ValueError("T.Tiles tile_size requires positive static int32 extents")
        annotations["tile.tile_size"] = tuple(IntImm("int32", size) for size in tile_size)
    for name, hint in (("unroll", unroll), ("unroll_and_jam", unroll_and_jam)):
        if hint is not None:
            annotations[f"tile.loop_{name}"] = _tile_factors(name, hint, len(extents))
    return _ffi_api.Tiles(extents, annotations)  # type: ignore[attr-defined] # pylint: disable=no-member


def Persistent(
    domain: list[tir.PrimExpr],
    wave_size: tir.PrimExpr,
    index: tir.PrimExpr,
    group_size: tir.PrimExpr | int | None = 8,
) -> frame.ForFrame:
    """Tools to construct persistent for loop.

    Parameters
    ----------
    domain : List[tir.PrimExpr]
        The list of dominators.
    wave_size : int
        The wave size.
    index : int
        The tile index in one wave.
    group_size : tir.PrimExpr
        The group size.
    """
    return _ffi_api.Persistent(domain, wave_size, index, group_size)


def Pipelined(
    start: tir.PrimExpr,
    stop: tir.PrimExpr | None = None,
    num_stages: int = 0,
    order: list[int] | None = None,
    stage: list[int] | None = None,
    sync: list[list[int]] | None = None,
    group: list[list[int]] | None = None,
) -> frame.ForFrame:
    """Tools to construct pipelined for loop.

    Parameters
    ----------
    start : PrimExpr
        The minimum value of iteration.
    stop : PrimExpr
        The maximum value of iteration.
    num_stages : int
        The max number of buffer used between pipeline producers and consumers.
        if num_stages is 0, pipeline will not be enabled.
    Returns
    -------
    res : frame.ForFrame
        The ForFrame.
    """
    if stop is None:
        stop = start
        start = IntImm(start.dtype, 0) if hasattr(start, "dtype") else 0
    if order is None:
        order = []
    if stage is None:
        stage = []
    if sync is None:
        sync = []
    if group is None:
        group = []
    # type: ignore[attr-defined] # pylint: disable=no-member
    return _ffi_api.Pipelined(start, stop, num_stages, order, stage, sync, group)


def serial(
    start: tir.PrimExpr,
    stop: tir.PrimExpr | None = None,
    step: tir.PrimExpr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """The serial For statement.

    Parameters
    ----------
    start : PrimExpr
        The minimum value of iteration.

    stop : PrimExpr
        The maximum value of iteration.

    step : PrimExpr
        The step size of the iteration.

    annotations : Dict[str, Any]
        The optional annotations of the For statement.

    Returns
    -------
    res : frame.ForFrame
        The ForFrame.
    """

    step_is_one = False
    step_is_one |= isinstance(step, int) and step == 1
    step_is_one |= isinstance(step, IntImm) and step.value == 1
    if step is None or step_is_one:
        if stop is None:
            stop = start
            start = IntImm(start.dtype, 0) if hasattr(start, "dtype") else 0
        return _normalized_for(start, stop, 1, False, False, annotations)
    else:
        if stop is None:
            stop = start
            start = IntImm(start.dtype, 0) if hasattr(start, "dtype") else 0
        return SerialForWithStep(start, stop, step, annotations=annotations)


def unroll(
    start: tir.PrimExpr,
    stop: tir.PrimExpr | None = None,
    step: tir.PrimExpr | None = None,
    *,
    explicit: bool = False,
    unroll_factor: int | None = None,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """The unrolled For statement.

    Parameters
    ----------
    start : PrimExpr
        The minimum value of iteration.

    stop : PrimExpr
        The maximum value of iteration.

    step : PrimExpr
        The step size of the iteration.

    explicit : bool
        Whether to explicitly unroll the loop.

    unroll_factor : int
        The unroll factor of the loop.

    annotations : Dict[str, Any]
        The optional annotations of the For statement.

    Returns
    -------
    res : frame.ForFrame
        The ForFrame.
    """

    if stop is None:
        stop = start
        if hasattr(start, "dtype"):
            start = IntImm(start.dtype, 0)
        else:
            start = 0

    # Ensure annotations has {"pragma_unroll_explicit": True} by default
    if annotations is None:
        annotations = {"pragma_unroll_explicit": explicit}
    else:
        # Add "pragma_unroll_explicit": True if not already present
        annotations = dict(annotations)
        annotations.setdefault("pragma_unroll_explicit", explicit)

    if unroll_factor is not None:
        # check pragma_unroll_explicit must be False
        if annotations.get("pragma_unroll_explicit", True):
            raise ValueError("pragma_unroll_explicit must be True when unroll_factor is not None")
        annotations.update({"pragma_unroll_factor": unroll_factor})

    if step is None:
        return _normalized_for(start, stop, 1, True, False, annotations)
    else:
        return UnrollForWithStep(start, stop, step, annotations=annotations)


# "Serial" and "Unroll" are aliases of "T.serial" and "T.unroll". We use uppercase to emphasize that they are tile-level loops.


def Serial(
    start: tir.PrimExpr,
    stop: tir.PrimExpr | None = None,
    step: tir.PrimExpr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Alias of T.serial."""

    return serial(start, stop, step, annotations=annotations)


def Unroll(
    start: tir.PrimExpr,
    stop: tir.PrimExpr | None = None,
    step: tir.PrimExpr | None = None,
    *,
    explicit: bool = False,
    unroll_factor: int | None = None,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Alias of T.unroll."""

    return unroll(start, stop, step, explicit=explicit, unroll_factor=unroll_factor, annotations=annotations)


def vectorized(
    start: tir.PrimExpr,
    stop: tir.PrimExpr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """The vectorized For statement.

    Parameters
    ----------
    start : PrimExpr
        The minimum value of iteration.

    stop : PrimExpr
        The maximum value of iteration.

    annotations : Dict[str, Any]
        The optional annotations of the For statement.

    Returns
    -------
    res : frame.ForFrame
        The ForFrame.
    """
    return tb_tir.vectorized(start, stop, annotations=annotations)


def Vectorized(
    start: tir.PrimExpr,
    stop: tir.PrimExpr | None = None,
    *,
    annotations: dict[str, Any] | None = None,
) -> frame.ForFrame:
    """Alias of T.vectorized."""

    return vectorized(start, stop, annotations=annotations)
