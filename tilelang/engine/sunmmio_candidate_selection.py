"""Production comparison for legal SunMMIO pipeline candidates.

This module intentionally contains no reporting, layout transformation cost, or
gem5 prediction. It compares only planner work that has the same statically
provable execution domain. Incomparable candidates return ``None`` so the
caller can preserve the established safe priority.
"""

from __future__ import annotations

from tvm import IRModule, ir, tir


_PIPELINE_APPLIED = "tl.sunmmio.pipeline.applied"
_SUNMMIO_SYNC = "tl.sunmmio_sync"


def _compare_deltas(deltas: list[int]) -> int | None:
    """Return the componentwise-dominance ordering shared by both models."""

    if all(delta == 0 for delta in deltas):
        return 0
    if all(delta <= 0 for delta in deltas) and any(delta < 0 for delta in deltas):
        return 1
    if all(delta >= 0 for delta in deltas) and any(delta > 0 for delta in deltas):
        return -1
    return None


def _as_int(value) -> int | None:
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, tir.IntImm):
        return int(value.value)
    return None


def _annotation_int(loop: tir.For, key: str) -> int | None:
    return _as_int(loop.annotations.get(key))


def _contains_loop(root, target: tir.For) -> bool:
    found = False

    def mark(node) -> None:
        nonlocal found
        if isinstance(node, tir.For) and node.same_as(target):
            found = True

    tir.stmt_functor.post_order_visit(root, mark)
    return found


def _collect_loops(root) -> list[tir.For]:
    loops: list[tir.For] = []

    def collect_loop(node) -> None:
        if isinstance(node, tir.For):
            loops.append(node)

    tir.stmt_functor.post_order_visit(root, collect_loop)
    return loops


def _normalized_pipeline_work(
    mod: IRModule,
) -> dict[tuple[str, tuple[str, ...]], int] | None:
    """Return planner work grouped by identical dynamic outer domains.

    Nested pipeline loops are excluded because their work is already represented
    by the enclosing applied pipeline. ``None`` means the modules cannot be
    compared without guessing a dynamic extent or planner score.
    """

    groups: dict[tuple[str, tuple[str, ...]], int] = {}
    for global_var, base_func in mod.functions.items():
        if not isinstance(base_func, tir.PrimFunc):
            continue

        loops = _collect_loops(base_func.body)
        function_name = str(global_var.name_hint)

        for pipeline_loop in loops:
            if _annotation_int(pipeline_loop, _PIPELINE_APPLIED) != 1:
                continue

            has_enclosing_pipeline = any(
                not outer.same_as(pipeline_loop)
                and _contains_loop(outer.body, pipeline_loop)
                and _annotation_int(outer, _PIPELINE_APPLIED) == 1
                for outer in loops
            )
            if has_enclosing_pipeline:
                continue

            extent = _as_int(pipeline_loop.extent)
            ii = _annotation_int(pipeline_loop, "ii")
            makespan = _annotation_int(pipeline_loop, "makespan")
            if extent is None or ii is None or makespan is None:
                return None

            static_outer_factor = 1
            dynamic_outer_extents: list[str] = []
            for outer in loops:
                if outer.same_as(pipeline_loop) or not _contains_loop(outer.body, pipeline_loop):
                    continue
                if outer.kind not in {tir.ForKind.SERIAL, tir.ForKind.UNROLLED}:
                    continue
                outer_extent = _as_int(outer.extent)
                if outer_extent is None:
                    dynamic_outer_extents.append(str(outer.extent))
                else:
                    static_outer_factor *= max(0, outer_extent)

            pipeline_score = makespan + max(0, extent - 1) * ii
            key = (function_name, tuple(dynamic_outer_extents))
            groups[key] = groups.get(key, 0) + pipeline_score * static_outer_factor

    return groups


def compare_pipeline_candidate_work(lhs: IRModule, rhs: IRModule) -> int | None:
    """Compare normalized planner work for two already-legal candidates.

    Returns ``-1`` when ``lhs`` strictly dominates, ``1`` when ``rhs`` strictly
    dominates, ``0`` when all comparable work groups are equal, and ``None``
    when their execution domains or static facts are not comparable.
    """

    lhs_groups = _normalized_pipeline_work(lhs)
    rhs_groups = _normalized_pipeline_work(rhs)
    if lhs_groups is None or rhs_groups is None:
        return None
    if set(lhs_groups) != set(rhs_groups):
        return None

    deltas = [rhs_groups[key] - lhs_groups[key] for key in sorted(lhs_groups)]
    return _compare_deltas(deltas)


def _call_op_name(call: tir.Call) -> str | None:
    if isinstance(call.op, ir.Op):
        return str(call.op.name)
    return None


def _sum_work(lhs: tuple[int, ...], rhs: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(left + right for left, right in zip(lhs, rhs))


def _scale_work(work: tuple[int, ...], factor: int) -> tuple[int, ...]:
    return tuple(value * factor for value in work)


def _post_sync_stmt_work(stmt: tir.Stmt) -> tuple[int, int, int, int] | None:
    """Count dynamic post-sync structure for one statically bounded statement.

    The tuple is ``(sync_points, drained_units, control_steps, command_issues)``.
    It deliberately has no guessed cycle weights. A caller may use componentwise
    dominance, but must treat dynamic loops and unsupported control as
    incomparable rather than inventing a trip count.
    """

    zero = (0, 0, 0, 0)
    if isinstance(stmt, tir.SeqStmt):
        work = zero
        for child in stmt.seq:
            child_work = _post_sync_stmt_work(child)
            if child_work is None:
                return None
            work = _sum_work(work, child_work)
        return work
    if isinstance(stmt, tir.For):
        extent = _as_int(stmt.extent)
        if extent is None or extent < 0:
            return None
        body_work = _post_sync_stmt_work(stmt.body)
        if body_work is None:
            return None
        repeated = _scale_work(body_work, extent)
        # One loop-control issue per executed iteration plus the terminating
        # check. Zero-trip loops still execute their entry condition.
        return _sum_work(repeated, (0, 0, extent + 1, 0))
    if isinstance(stmt, tir.IfThenElse):
        then_work = _post_sync_stmt_work(stmt.then_case)
        if then_work is None:
            return None
        else_work = zero
        if stmt.else_case is not None:
            else_work = _post_sync_stmt_work(stmt.else_case)
            if else_work is None:
                return None
        # Branch probabilities are unavailable. Charge the componentwise
        # worst case and one condition/branch issue.
        branch = tuple(max(left, right) for left, right in zip(then_work, else_work))
        return _sum_work(branch, (0, 0, 1, 0))
    if isinstance(stmt, tir.LetStmt):
        body_work = _post_sync_stmt_work(stmt.body)
        if body_work is None:
            return None
        return _sum_work(body_work, (0, 0, 1, 0))
    if isinstance(stmt, tir.AttrStmt):
        return _post_sync_stmt_work(stmt.body)
    if isinstance(stmt, tir.AssertStmt):
        body_work = _post_sync_stmt_work(stmt.body)
        if body_work is None:
            return None
        return _sum_work(body_work, (0, 0, 1, 0))
    if isinstance(stmt, tir.BlockRealize):
        return _post_sync_stmt_work(stmt.block)
    if isinstance(stmt, tir.Block):
        work = zero
        if stmt.init is not None:
            init_work = _post_sync_stmt_work(stmt.init)
            if init_work is None:
                return None
            work = _sum_work(work, init_work)
        body_work = _post_sync_stmt_work(stmt.body)
        if body_work is None:
            return None
        return _sum_work(work, body_work)
    if isinstance(stmt, tir.Evaluate):
        call = stmt.value if isinstance(stmt.value, tir.Call) else None
        if call is not None and _call_op_name(call) == _SUNMMIO_SYNC:
            if len(call.args) != 1:
                return None
            mask = _as_int(call.args[0])
            if mask is None or mask < 0:
                return None
            return (1, mask.bit_count(), 0, 0)
        return (0, 0, 0, 1)
    if isinstance(stmt, tir.BufferStore):
        return (0, 0, 0, 1)
    if isinstance(stmt, tir.Allocate):
        return _post_sync_stmt_work(stmt.body)
    if isinstance(stmt, tir.DeclBuffer):
        return _post_sync_stmt_work(stmt.body)
    if isinstance(stmt, tir.While):
        return None
    # Prefetch and no-op statement kinds carry no hardware issue here. Unknown
    # statement classes remain incomparable so selection fails closed.
    if isinstance(stmt, (tir.Prefetch,)):
        return zero
    return None


def _post_sync_work(
    mod: IRModule,
) -> dict[str, tuple[int, int, int, int]] | None:
    groups: dict[str, tuple[int, int, int, int]] = {}
    for global_var, base_func in mod.functions.items():
        if not isinstance(base_func, tir.PrimFunc):
            continue
        work = _post_sync_stmt_work(base_func.body)
        if work is None:
            return None
        groups[str(global_var.name_hint)] = work
    return groups


def compare_post_sync_candidate_work(lhs: IRModule, rhs: IRModule) -> int | None:
    """Compare candidates after dependency-driven SunMMIO sync insertion.

    Returns the same ordering convention as ``compare_pipeline_candidate_work``.
    A candidate wins only by componentwise dominance across the actual emitted
    sync/control structure; mixed trade-offs and dynamic trip counts are
    intentionally incomparable.
    """

    lhs_groups = _post_sync_work(lhs)
    rhs_groups = _post_sync_work(rhs)
    if lhs_groups is None or rhs_groups is None:
        return None
    if set(lhs_groups) != set(rhs_groups):
        return None

    deltas: list[int] = []
    for key in sorted(lhs_groups):
        deltas.extend(right - left for left, right in zip(lhs_groups[key], rhs_groups[key]))
    return _compare_deltas(deltas)
