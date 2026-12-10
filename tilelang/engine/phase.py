from __future__ import annotations
from contextlib import contextmanager
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from .sunmmio_candidate_selection import (
    compare_pipeline_candidate_work,
    compare_post_sync_candidate_work,
)
from tilelang.utils.target import target_is_sunmmio
from tvm import tir, IRModule
from tvm.target import Target
import tilelang
import tilelang.utils.target as _target_utils
from tilelang.transform import PassContext
from tilelang.contrib.nvcc import have_tma, is_hopper, have_pdl


_LOGGER = logging.getLogger(__name__)
_SUNMMIO_SHADOW_DIAGNOSTIC_ENVS = (
    "TL_SUNMMIO_ILP_PROBLEM_JSON",
    "TL_SUNMMIO_ILP_SOLUTION_JSON",
    "TL_SUNMMIO_PIPELINE_GRAPH_JSON",
)
_sunmmio_shadow_planning_depth = 0


def sunmmio_shadow_planning_active() -> bool:
    """Whether a non-selecting candidate is being planned for analysis."""
    return _sunmmio_shadow_planning_depth > 0


@contextmanager
def _sunmmio_shadow_planning_scope():
    """Keep shadow passes out of official planner artifacts and observers."""
    global _sunmmio_shadow_planning_depth
    previous = {name: os.environ.get(name) for name in _SUNMMIO_SHADOW_DIAGNOSTIC_ENVS}
    with TemporaryDirectory(prefix="tilelang_sunmmio_shadow_") as directory:
        for name, value in previous.items():
            if value is not None:
                os.environ[name] = str(Path(directory) / (name.lower() + ".json"))
        _sunmmio_shadow_planning_depth += 1
        try:
            yield
        finally:
            _sunmmio_shadow_planning_depth -= 1
            for name, value in previous.items():
                if value is None:
                    os.environ.pop(name, None)
                else:
                    os.environ[name] = value


def allow_warp_specialized(pass_ctx: PassContext | None = None, target: Target | None = None) -> bool:
    # avoid circular import
    from tilelang.jit.adapter.utils import is_cuda_target

    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    if (not is_cuda_target(target)) or (not have_tma(target)):
        return False
    disable_warp_specialized = pass_ctx.config.get("tl.disable_warp_specialized", False)
    return not disable_warp_specialized


def allow_tma_and_warp_specialized(pass_ctx: PassContext | None = None, target: Target | None = None) -> bool:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    if not have_tma(target):
        return False
    disable_tma_lower = pass_ctx.config.get("tl.disable_tma_lower", False)
    return not disable_tma_lower and allow_warp_specialized(pass_ctx=pass_ctx, target=target)


def allow_fence_proxy(target: Target | None = None) -> bool:
    return have_tma(target)


def allow_vectorize(pass_ctx: PassContext | None = None) -> bool:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    disable_vectorize = pass_ctx.config.get("tir.disable_vectorize", False)
    return not disable_vectorize


def allow_global_thread_synchronization(pass_ctx: PassContext | None = None) -> bool:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    enable_global_thread_sync = pass_ctx.config.get("tir.detect_global_barrier", False)
    return enable_global_thread_sync


def should_enable_aggressive_merge(pass_ctx: PassContext | None = None, target: Target | None = None) -> bool:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    enable_aggressive_merge = bool(pass_ctx.config.get(tilelang.PassConfigKey.TL_ENABLE_AGGRESSIVE_SHARED_MEMORY_MERGE, False))
    if allow_warp_specialized(pass_ctx=pass_ctx, target=target):
        # This is a workaround to avoid the bug in the MergeSharedMemoryAllocations pass
        # when warp specialization is enabled, as different warp threads may access different
        # buffers, but the liveness analysis is hard because we need to do pipeline.
        enable_aggressive_merge = False
    return enable_aggressive_merge


def should_force_let_inline(pass_ctx: PassContext | None = None) -> bool:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    return bool(pass_ctx and pass_ctx.config.get(tilelang.PassConfigKey.TL_FORCE_LET_INLINE, False))


def should_enable_ast_print(pass_ctx: PassContext | None = None) -> bool:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    return bool(pass_ctx and pass_ctx.config.get(tilelang.PassConfigKey.TL_AST_PRINT_ENABLE, False))


def should_enable_sunmmio_pipeline(pass_ctx: PassContext | None = None) -> bool:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    return not bool(pass_ctx.config.get(tilelang.PassConfigKey.TL_DISABLE_SUNMMIO_PIPELINE, False))


def get_sunmmio_pipeline_mode(pass_ctx: PassContext | None = None) -> str:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    mode = pass_ctx.config.get(tilelang.PassConfigKey.TL_SUNMMIO_PIPELINE_MODE, "greedy")
    mode = str(mode).strip().lower()
    if mode not in {"greedy", "ilp", "multilayer_ilp"}:
        raise ValueError(f"Invalid Sunmmio pipeline mode: {mode}. Expected one of: 'greedy', 'ilp', 'multilayer_ilp'.")
    return mode


def _sunmmio_pre_pipeline_unroll_requested(mod: IRModule) -> bool:
    """Whether a PrimFunc explicitly requests unrolling before ILP planning."""
    attr_key = "tl.sunmmio.pre_pipeline_unroll"
    for func in mod.functions.values():
        if not isinstance(func, tir.PrimFunc) or func.attrs is None:
            continue
        value = func.attrs.get(attr_key)
        if value is not None and bool(getattr(value, "value", value)):
            return True
    return False


def should_enable_sunmmio_multilayer_post_sync_selection(
    pass_ctx: PassContext | None = None,
) -> bool:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    return bool(
        pass_ctx.config.get(
            tilelang.PassConfigKey.TL_SUNMMIO_MULTILAYER_POST_SYNC_SELECTION,
            True,
        )
    )


def should_enable_layout_visual(pass_ctx: PassContext | None = None) -> bool:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    enabled = pass_ctx.config.get(tilelang.PassConfigKey.TL_LAYOUT_VISUALIZATION_ENABLE, False)
    return enabled


def should_enable_race_check(pass_ctx: PassContext | None = None) -> bool:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    enabled = not pass_ctx.config.get(tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK, False)
    return enabled


def get_layout_visual_formats(pass_ctx: PassContext | None = None) -> list[str]:
    if pass_ctx is None:
        pass_ctx = tilelang.transform.get_pass_context()
    formats_value = pass_ctx.config.get(tilelang.PassConfigKey.TL_LAYOUT_VISUALIZATION_FORMATS, "")
    if not formats_value:
        return ["txt"]

    formats_str = formats_value.strip().lower()
    valid_formats = ["txt", "png", "pdf", "svg", "all"]

    if formats_str == "all":
        return ["txt", "png", "pdf", "svg"]

    if "," in formats_str:
        formats_list = [f.strip() for f in formats_str.split(",")]
    else:
        formats_list = [formats_str]

    invalid_formats = [f for f in formats_list if f not in valid_formats]
    if invalid_formats:
        raise ValueError(
            f"Invalid formats for TL_LAYOUT_VISUALIZATION_FORMATS: {invalid_formats}. "
            f"Valid formats are: {valid_formats}. "
            f"You can choose one of the valid formats or a comma-separated list of formats.(e.g., 'txt,png,pdf')"
        )
    return formats_list


def LayoutVisual(mod: IRModule, target: Target | None = None) -> None:
    """Apply layout visualization pass if enabled."""
    if should_enable_layout_visual():
        formats = get_layout_visual_formats()
        if target is not None and target_is_sunmmio(target):
            # Sunmmio uses CuteLayouts; route to a dedicated pass so the upstream
            # fragment visualizer stays untouched (keeps merges clean).
            from tilelang.analysis.sunmmio_layout_visual import SunmmioLayoutVisual

            SunmmioLayoutVisual(formats=formats)(mod)
        else:
            tilelang.analysis.LayoutVisual(formats=formats)(mod)


def PreLowerSemanticCheck(mod: IRModule) -> None:
    """
    Check whether the module is valid before lowering. If not, raise a user-friendly error
    in Python side instead of letting the error dive into the complicated TVM/C++ stack.
    Note: This is a validation-only pipeline of passes and does not modify or return the module.
    """

    # Print AST for debugging purpose
    if should_enable_ast_print():
        tilelang.analysis.ASTPrinter()(mod)
    # Check if there are any invalid nested loops.
    tilelang.analysis.NestedLoopChecker()(mod)
    # Check if there are any invalid symbolic T.Parallel + fragment access.
    tilelang.analysis.FragmentLoopChecker()(mod)


def LowerAndLegalizeSunmmio(mod: IRModule, target: Target) -> IRModule:
    mod = tir.transform.BindTarget(target)(mod)
    mod = tilelang.transform.ValidateSunmmioFrontendSyntax()(mod)
    # Establish the parameter alias contract before lowering decisions that
    # can benefit from it. Re-running HoistNonRestrictParams later remains
    # necessary because lowering may introduce additional explicit exceptions.
    mod = tilelang.transform.HoistNonRestrictParams()(mod)
    mod = _infer_sunmmio_noalias(mod)
    mod = tilelang.transform.ResolveSunmmioMeshSymbols()(mod)
    mod = tilelang.transform.NormalizeMXViews(validate=True)(mod)
    if should_force_let_inline():
        mod = tilelang.transform.LetInline()(mod)

    mod = tilelang.transform.LegalizeNegativeIndex()(mod)
    mod = tilelang.transform.InjectAssumes()(mod)
    mod = tilelang.transform.Simplify()(mod)

    mod = tilelang.transform.LegalizeSunmmioBatchGemmViews()(mod)
    mod = tilelang.transform.InferSramScope()(mod)
    mod = tilelang.transform.NormalizeMXViews()(mod)
    mod = tilelang.transform.LegalizeSunmmioDataPath()(mod)
    mod = tilelang.transform.SunmmioLayoutInference()(mod)
    mod = tilelang.transform.NormalizeMXViews(validate=True)(mod)
    mod = tilelang.transform.LegalizeSunmmioGemm()(mod)
    if _target_utils.ENABLE_SUNMMIO_REGION_VALIDATION:
        mod = tilelang.transform.ValidateTileViewRegions()(mod)

    LayoutVisual(mod)
    mod = tilelang.transform.ValidateDynamicCommPutRoutes()(mod)
    mod = tilelang.transform.LowerTileOp()(mod)
    mod = tilelang.transform.LegalizeTilesLoop()(mod)
    mod = tilelang.transform.TilesLoop()(mod)
    mod = tilelang.transform.SunmmioTileLoopFusion()(mod)

    mod = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    mod = tilelang.transform.LowerAccessPtr()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.HoistNonRestrictParams()(mod)
    mod = tilelang.transform.HoistBlockAnnotationsToFuncAttrs()(mod)
    mod = tilelang.transform.ResolveSunmmioUnit()(mod)
    return mod


def LowerAndLegalize(mod: IRModule, target: Target) -> IRModule:
    # Bind the target device information to the module
    """
    Bind target information and progressively legalize and lower frontend Tile IR into a form suitable for downstream optimization and codegen.

    This pass pipeline:
    - Binds the provided target to the module.
    - Legalizes frontend Tile IR into TVM-compatible constructs.
    - Simplifies expressions.
    - Configures reducer layouts and performs layout inference for fragments and shared memory.
    - Lowers high-level tile operations and L2 persistent maps.
    - Legalizes vectorized loops and inserts safety checks for memory accesses.
    - Re-simplifies to remove redundancies introduced by safety checks.
    - Attempts loop vectorization for dynamic-shaped loops.

    Parameters:
        mod (IRModule): The input IR module containing frontend Tile IR.
        target (Target): Target device information to bind into the module.

    Returns:
        IRModule: The transformed module, ready for target-specific optimization passes.
    """
    if target_is_sunmmio(target):
        return LowerAndLegalizeSunmmio(mod, target)

    mod = tir.transform.BindTarget(target)(mod)
    if should_force_let_inline():
        # Force-let inline whenever the pass config requests it.
        mod = tilelang.transform.LetInline()(mod)
    # Add wrapper for single buf store
    mod = tilelang.transform.AddWrapperForSingleBufStore()(mod)
    # Normalize negative indices to canonical non-negative form
    mod = tilelang.transform.LegalizeNegativeIndex()(mod)
    # Verify parallel loop correctness
    if should_enable_race_check():
        mod = tilelang.transform.VerifyParallelLoop()(mod)
    # Inject assumes to speedup tvm prover
    mod = tilelang.transform.InjectAssumes()(mod)
    # Simplify the IR expressions
    mod = tilelang.transform.Simplify()(mod)
    # Infer memory layouts — target-conditional
    mod = tilelang.transform.LayoutReducer()(mod)
    # CUDA/ROCm/Metal: Fragment-based layout inference
    mod = tilelang.transform.LayoutInference()(mod)
    # Visualize the layout
    LayoutVisual(mod, target)
    # Lower high-level tile operations to low-level operations
    mod = tilelang.transform.LowerTileOp()(mod)
    # Plan and lower T.Tiles scopes into final tiled loops.
    mod = tilelang.transform.LowerTilesLoop()(mod)
    # Tile Loop Fusion
    mod = tilelang.transform.SunmmioTileLoopFusion()(mod)
    # Lower l2 persistent map
    mod = tilelang.transform.LowerL2Persistent()(mod)
    # Decouple type cast vectorization constraints before vectorization
    mod = tilelang.transform.DecoupleTypeCast()(mod)
    # Legalize vectorized loops to ensure they are valid
    mod = tilelang.transform.LegalizeVectorizedLoop()(mod)
    # Add safety checks for memory accesses
    mod = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    # Lower frontend pointer metadata op to standard tvm_access_ptr
    mod = tilelang.transform.LowerAccessPtr()(mod)
    # Simplify again to clean up any duplicated conditions
    # that may have been introduced by safety checks
    # use an enhanced pass to simplify the dynamic symbolics
    # TODO(lei): return to tir pass when kSymbolicBound simplification
    # is merged into tvm.
    mod = tilelang.transform.Simplify()(mod)
    # Hoist any root-block annotations to PrimFunc attrs if pass is available
    mod = tilelang.transform.HoistNonRestrictParams()(mod)
    return mod


_SUNMMIO_ALIAS_PROOF_ATTR = "tl.sunmmio.alias_analysis.proven"
_SUNMMIO_ALIAS_PROOF_REASON_ATTR = "tl.sunmmio.alias_analysis.reason"


def _infer_sunmmio_noalias_prim_func(func: tir.PrimFunc) -> tir.PrimFunc:
    """Promote the noalias contract already guaranteed by device extraction.

    ``SplitHostDevice`` marks every extracted SunMMIO device function with
    ``tir.noalias`` and carries ``tl.non_restrict_params`` as the explicit
    exception list. Pipeline planning runs before that extraction, so it
    otherwise cannot use the same contract. This bounded analysis checks that
    every handle parameter has one independent global Buffer root and that no
    exception was requested, then makes the later ABI fact visible early.

    This is deliberately fail-closed. It does not infer anything for a
    non-SunMMIO target, an explicit ``tir.noalias`` setting, an opaque handle,
    a shared parameter root, or a non-restrict parameter. Internal buffer
    views are handled separately by the existing residency and sync analyses;
    parameter noalias does not claim that those views are independent.
    """
    attrs = func.attrs
    if attrs is None or "target" not in attrs:
        return func
    if not target_is_sunmmio(attrs["target"]):
        return func
    if "tir.noalias" in attrs:
        return func

    if "tl.non_restrict_params" in attrs:
        non_restrict = attrs["tl.non_restrict_params"]
        if len(non_restrict) != 0:
            return func

    pointer_param_count = 0
    storage_roots = set()
    for param in func.params:
        if str(param.dtype) != "handle":
            continue
        pointer_param_count += 1
        if param not in func.buffer_map:
            return func
        buffer = func.buffer_map[param]
        if str(buffer.scope()) not in {"", "global"}:
            return func
        root = buffer.data
        if root in storage_roots:
            return func
        storage_roots.add(root)

    if pointer_param_count == 0:
        return func

    func = func.with_attr("tir.noalias", True)
    func = func.with_attr(_SUNMMIO_ALIAS_PROOF_ATTR, True)
    return func.with_attr(
        _SUNMMIO_ALIAS_PROOF_REASON_ATTR,
        "sunmmio_device_abi_distinct_parameter_roots",
    )


def _infer_sunmmio_noalias(mod: IRModule) -> IRModule:
    """Run the bounded compile-time alias proof on every PrimFunc."""

    def pass_fn(func: tir.PrimFunc, _mod: IRModule, _ctx):
        return _infer_sunmmio_noalias_prim_func(func)

    return tir.transform.prim_func_pass(pass_fn, opt_level=0, name="tl.InferSunmmioNoAlias")(mod)


def _apply_sunmmio_one_dimensional_ilp(mod: IRModule) -> IRModule:
    mod = tilelang.transform.SunmmioPipelinePlanningILP(debug=False)(mod)
    return tilelang.transform.InjectSunmmioPipelineILP()(mod)


def _sunmmio_pipeline_loop_counts(mod: IRModule) -> tuple[int, int]:
    """Return (unplanned, planned) SunMMIO pipeline-loop counts."""
    unplanned = 0
    planned = 0

    def visit(node):
        nonlocal unplanned, planned
        if not isinstance(node, tir.For) or not node.annotations:
            return
        if "num_stages" in node.annotations:
            unplanned += 1
        applied = node.annotations.get("tl.sunmmio.pipeline.applied")
        if "prologue_orders" in node.annotations and isinstance(applied, tir.IntImm) and bool(applied.value):
            planned += 1

    for base_func in mod.functions.values():
        if isinstance(base_func, tir.PrimFunc):
            tir.stmt_functor.post_order_visit(base_func.body, visit)
    return unplanned, planned


def _sunmmio_multilayer_fallback_diagnostic(mod: IRModule) -> dict[str, object]:
    """Return the first failed multilayer loop diagnostic in program order."""
    diagnostic: dict[str, object] = {}

    def visit(node):
        if diagnostic or not isinstance(node, tir.For) or not node.annotations:
            return
        applied = node.annotations.get("tl.sunmmio.pipeline.applied")
        reason = node.annotations.get("tl.sunmmio.pipeline.fallback_reason")
        if reason is None or (isinstance(applied, tir.IntImm) and bool(applied.value)):
            return
        for key in (
            "tl.sunmmio.pipeline.fallback_stage",
            "tl.sunmmio.pipeline.fallback_reason",
            "tl.sunmmio.pipeline.fallback_detail",
        ):
            value = node.annotations.get(key)
            if value is not None:
                diagnostic[key] = value

    for base_func in mod.functions.values():
        if isinstance(base_func, tir.PrimFunc):
            tir.stmt_functor.post_order_visit(base_func.body, visit)
    return diagnostic


def _rollback_sunmmio_multilayer_parent_candidate(child_only: IRModule, failed_parent: IRModule) -> IRModule:
    """Restore the last executable child plan after a parent candidate fails."""
    failed_diagnostic = _sunmmio_multilayer_fallback_diagnostic(failed_parent)
    diagnostic = {
        key.replace("tl.sunmmio.pipeline.fallback_", "tl.sunmmio.multilayer.rollback_"): value for key, value in failed_diagnostic.items()
    }

    def pass_fn(func, _mod, _ctx):
        def rewrite(node):
            if not isinstance(node, tir.For) or "num_stages" not in node.annotations:
                return None
            annotations = {
                key: value
                for key, value in node.annotations.items()
                if key != "num_stages" and key != "versioned_buffers" and not key.startswith("tl.sunmmio.pipeline.")
            }
            annotations.update(
                {
                    "tl.sunmmio.multilayer.transaction_rollback": True,
                    **diagnostic,
                }
            )
            return tir.For(
                node.loop_var,
                node.min,
                node.extent,
                node.kind,
                node.body,
                node.thread_binding,
                annotations,
                node.step,
            )

        body = tir.stmt_functor.ir_transform(func.body, None, rewrite, ["tir.For"])
        return func.with_body(body)

    rollback = tir.transform.prim_func_pass(pass_fn, opt_level=0, name="tl.RollbackSunmmioMultilayerParentCandidate")
    return rollback(child_only)


def _plan_sunmmio_multilayer_compact_phases(mod: IRModule) -> IRModule:
    """Expose compact child phases before solving each parent pipeline.

    Every planning step solves only the deepest remaining ``T.Pipelined``
    loops.  Intermediate injection keeps each child as at most three executable
    phase blocks (prologue, repeated steady body, and epilogue), including
    exact resource windows and data frontiers.  The ancestor jointly schedules
    those blocks with sibling commands without fully expanding child events.
    """
    remaining, _ = _sunmmio_pipeline_loop_counts(mod)
    if remaining == 0:
        return mod

    child_only_candidate = None
    # The C++ validator accepts at most three directly nested pipeline levels.
    for _ in range(3):
        planned = tilelang.transform.SunmmioMultilayerPipelinePlanningStepILP(debug=False)(mod)
        next_remaining, planned_count = _sunmmio_pipeline_loop_counts(planned)
        if next_remaining == 0:
            if planned_count == 0 and child_only_candidate is not None:
                return _rollback_sunmmio_multilayer_parent_candidate(child_only_candidate, planned)
            return planned
        if next_remaining >= remaining or planned_count == 0:
            raise RuntimeError("SunMMIO multilayer event exposure made no planning progress")

        # Keep the latest executable child plan before compact injection.  If
        # an ancestor later rejects its candidate, this is the transaction
        # rollback point; compact blocks from the rejected parent path must not
        # leak into the child-only baseline.
        child_only_candidate = planned
        mod = tilelang.transform.InjectSunmmioPipelineCompactPhasesILP()(planned)
        injected_remaining, injected_planned = _sunmmio_pipeline_loop_counts(mod)
        if injected_remaining != next_remaining or injected_planned != 0:
            raise RuntimeError("SunMMIO child pipeline phases were not compactly exposed")
        remaining = injected_remaining

    raise RuntimeError("SunMMIO pipeline nesting exceeds three levels")


def _loop_has_sunmmio_pipeline_child(loop: tir.For) -> bool:
    """Whether ``loop`` directly or transitively contains a pipeline request."""

    found = False

    def visit_child(node):
        nonlocal found
        if isinstance(node, tir.For) and "num_stages" in node.annotations:
            found = True

    tir.stmt_functor.post_order_visit(loop.body, visit_child)
    return found


def _has_sunmmio_nested_pipeline_request(mod: IRModule) -> bool:
    """Whether any requested pipeline lexically contains another request."""

    found = False

    def visit(node):
        nonlocal found
        if not found and isinstance(node, tir.For) and "num_stages" in node.annotations and _loop_has_sunmmio_pipeline_child(node):
            found = True

    for base_func in mod.functions.values():
        if isinstance(base_func, tir.PrimFunc):
            tir.stmt_functor.post_order_visit(base_func.body, visit)
    return found


def _strip_sunmmio_parent_pipeline_requests(mod: IRModule) -> IRModule:
    """Build the outer-serial, child-pipeline baseline from untouched TIR."""

    def pass_fn(func, _mod, _ctx):
        def rewrite(node):
            if not isinstance(node, tir.For) or "num_stages" not in node.annotations:
                return None
            if not _loop_has_sunmmio_pipeline_child(node):
                return None
            annotations = {
                key: value
                for key, value in node.annotations.items()
                if key not in {"num_stages", "versioned_buffers"} and not key.startswith("tl.sunmmio.pipeline.")
            }
            annotations["tl.sunmmio.multilayer.child_only_baseline"] = True
            return tir.For(
                node.loop_var,
                node.min,
                node.extent,
                node.kind,
                node.body,
                node.thread_binding,
                annotations,
                node.step,
            )

        body = tir.stmt_functor.ir_transform(func.body, None, rewrite, ["tir.For"])
        return func.with_body(body)

    strip = tir.transform.prim_func_pass(pass_fn, opt_level=0, name="tl.StripSunmmioParentPipelineRequests")
    return strip(mod)


def _build_sunmmio_multilayer_candidate(original: IRModule) -> tuple[IRModule, IRModule]:
    planned = _plan_sunmmio_multilayer_compact_phases(original)
    selected = tilelang.transform.InjectSunmmioPipelineILP()(planned)
    return planned, selected


def _comparison_name(value: int | None) -> str:
    if value == -1:
        return "multilayer_better"
    if value == 0:
        return "equal"
    if value == 1:
        return "child_only_better"
    return "incomparable"


def _annotate_sunmmio_multilayer_selection(
    mod: IRModule,
    selected: str,
    pre_sync_comparison: int | None,
    post_sync_comparison: int | None,
) -> IRModule:
    def pass_fn(func, _mod, _ctx):
        func = func.with_attr("tl.sunmmio.multilayer.selected_candidate", selected)
        func = func.with_attr(
            "tl.sunmmio.multilayer.pre_sync_comparison",
            _comparison_name(pre_sync_comparison),
        )
        return func.with_attr(
            "tl.sunmmio.multilayer.post_sync_comparison",
            _comparison_name(post_sync_comparison),
        )

    annotate = tir.transform.prim_func_pass(pass_fn, opt_level=0, name="tl.AnnotateSunmmioMultilayerSelection")
    return annotate(mod)


def _lower_sunmmio_through_sync(mod: IRModule) -> IRModule:
    """Run common lowering through dependency-driven sync insertion."""
    mod = tilelang.transform.LowerOpaqueBlock()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tir.transform.NarrowDataType(32)(mod)
    mod = tilelang.transform.ConfigIndexBitwidth()(mod)
    mod = tir.transform.Simplify()(mod)

    mod = tilelang.transform.LoopUnswitching()(mod)
    mod = tir.transform.UnrollLoop()(mod)
    mod = tilelang.transform.NormalizeMXViews()(mod)
    mod = tir.transform.RenormalizeSplitPattern()(mod)
    mod = tir.transform.Simplify()(mod)
    mod = tir.transform.RemoveNoOp()(mod)
    mod = tilelang.transform.RemoveUnusedSunmmioAllocations()(mod)
    mod = tir.transform.HoistIfThenElse()(mod)

    mod = tir.transform.VerifyMemory()(mod)
    mod = tir.transform.AnnotateEntryFunc()(mod)
    mod = tilelang.transform.AnnotateDeviceRegions()(mod)
    mod = tilelang.transform.SplitHostDevice()(mod)
    mod = tilelang.transform.NormalizeMXViews()(mod)
    mod = tilelang.transform.AnnotateReadOnlyParams()(mod)

    mod = tilelang.transform.MergeIfStmt()(mod)
    return tilelang.transform.InjectSunmmioSync()(mod)


def _lower_sunmmio_after_sync(mod: IRModule) -> IRModule:
    """Finish ABI lowering after a post-sync candidate has been selected."""

    mod = tilelang.transform.MakePackedAPI()(mod)
    mod = tilelang.transform.Simplify()(mod)
    return tilelang.transform.LowerDeviceKernelLaunch()(mod)


def _lower_sunmmio_after_pipeline(mod: IRModule) -> IRModule:
    """Run the complete common lowering sequence."""
    return _lower_sunmmio_after_sync(_lower_sunmmio_through_sync(mod))


def _select_sunmmio_multilayer_post_sync_candidate(original: IRModule) -> IRModule:
    """Choose multilayer or outer-serial child-only after real sync insertion."""
    multilayer_planned, multilayer_selected = _build_sunmmio_multilayer_candidate(original)
    child_original = _strip_sunmmio_parent_pipeline_requests(original)

    try:
        with _sunmmio_shadow_planning_scope():
            child_planned, child_selected = _build_sunmmio_multilayer_candidate(child_original)
            child_post_sync = _lower_sunmmio_through_sync(child_selected)
    except Exception as error:
        _LOGGER.warning(
            "SunMMIO child-only shadow candidate failed; retaining multilayer candidate: %s",
            error,
        )
        multilayer_post_sync = _lower_sunmmio_through_sync(multilayer_selected)
        return _annotate_sunmmio_multilayer_selection(multilayer_post_sync, "multilayer", None, None)

    try:
        multilayer_post_sync = _lower_sunmmio_through_sync(multilayer_selected)
    except Exception as error:
        _LOGGER.warning(
            "SunMMIO multilayer candidate failed during sync lowering; selecting child-only: %s",
            error,
        )
        child_planned, child_selected = _build_sunmmio_multilayer_candidate(child_original)
        child_post_sync = _lower_sunmmio_through_sync(child_selected)
        return _annotate_sunmmio_multilayer_selection(child_post_sync, "child_only", None, 1)

    pre_sync_comparison = compare_pipeline_candidate_work(multilayer_planned, child_planned)
    post_sync_comparison = compare_post_sync_candidate_work(multilayer_post_sync, child_post_sync)
    multilayer_dominates = (
        pre_sync_comparison in {-1, 0} and post_sync_comparison in {-1, 0} and (pre_sync_comparison == -1 or post_sync_comparison == -1)
    )
    if multilayer_dominates:
        return _annotate_sunmmio_multilayer_selection(
            multilayer_post_sync,
            "multilayer",
            pre_sync_comparison,
            post_sync_comparison,
        )

    # Rebuild the winner outside the shadow scope so official planner
    # diagnostics describe the emitted child-only candidate.
    child_planned, child_selected = _build_sunmmio_multilayer_candidate(child_original)
    child_post_sync = _lower_sunmmio_through_sync(child_selected)
    return _annotate_sunmmio_multilayer_selection(
        child_post_sync,
        "child_only",
        pre_sync_comparison,
        post_sync_comparison,
    )


def OptimizeForSunmmio(mod: IRModule, target: Target) -> IRModule:
    pass_ctx = tilelang.transform.get_pass_context()
    # Make the downstream SunMMIO device ABI alias contract available to
    # pipeline planning. Unknown or explicitly non-restrict parameters remain
    # unchanged and therefore keep the existing conservative fallback.
    mod = _infer_sunmmio_noalias(mod)
    mod = tilelang.transform.IfStmtBinding()(mod)
    multilayer_post_sync = None
    if should_enable_sunmmio_pipeline(pass_ctx):
        mod = tilelang.transform.CheckMXViewPipeline()(mod)
        pipeline_mode = get_sunmmio_pipeline_mode(pass_ctx)
        if pipeline_mode in {"ilp", "multilayer_ilp"} and _sunmmio_pre_pipeline_unroll_requested(mod):
            # InferSramScope has already assigned the original loop-carried
            # buffers.  Expanding only explicit T.unroll loops here exposes
            # their commands to the planner without multiplying the
            # source-level ASRAM/WSRAM allocations.
            mod = tilelang.transform.UnrollLoop()(mod)
        if pipeline_mode == "ilp":
            mod = _apply_sunmmio_one_dimensional_ilp(mod)
        elif pipeline_mode == "multilayer_ilp":
            if should_enable_sunmmio_multilayer_post_sync_selection(pass_ctx) and _has_sunmmio_nested_pipeline_request(mod):
                multilayer_post_sync = _select_sunmmio_multilayer_post_sync_candidate(mod)
            else:
                _, mod = _build_sunmmio_multilayer_candidate(mod)
        else:
            mod = tilelang.transform.SunmmioPipelinePlanning(debug=False)(mod)
            mod = tilelang.transform.InjectSunmmioPipeline()(mod)

    if multilayer_post_sync is not None:
        return _lower_sunmmio_after_sync(multilayer_post_sync)
    return _lower_sunmmio_after_pipeline(mod)


def OptimizeForTarget(mod: IRModule, target: Target) -> IRModule:
    if target_is_sunmmio(target):
        return OptimizeForSunmmio(mod, target)

    pass_ctx = tilelang.transform.get_pass_context()
    # Lower the shared.barrier into specific initialization slot
    mod = tilelang.transform.LowerSharedBarrier()(mod)
    # Lower the shared.tmem into specific initialization slot
    mod = tilelang.transform.LowerSharedTmem()(mod)
    # which may be introduced by the LegalizeSafeMemoryAccess
    if allow_tma_and_warp_specialized(pass_ctx=pass_ctx, target=target):
        mod = tilelang.transform.IfStmtBinding()(mod)
        mod = tilelang.transform.MultiVersionBuffer()(mod)
        mod = tilelang.transform.WarpSpecialized()(mod)
        mod = tilelang.transform.InjectTmaBarrier()(mod)
        # if tma is not enabled, we can also do pipeline planning
        # to get better performance with async copy
        mod = tilelang.transform.PipelinePlanning()(mod)
        mod = tilelang.transform.InjectSoftwarePipeline()(mod)
        # warp_specialized pass will pack the if stmt into the block
        # so we need to lower the opaque block first
        mod = tilelang.transform.LowerOpaqueBlock()(mod)
        if is_hopper(target):
            mod = tilelang.transform.RewriteWgmmaSync()(mod)
    else:
        mod = tilelang.transform.IfStmtBinding()(mod)
        mod = tilelang.transform.PlanAndUpdateBufferAllocationLocation()(mod)
        mod = tilelang.transform.PipelinePlanning()(mod)
        mod = tilelang.transform.InjectSoftwarePipeline()(mod)

    mod = tilelang.transform.LowerOpaqueBlock()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tir.transform.NarrowDataType(32)(mod)
    mod = tilelang.transform.FlattenBuffer()(mod)
    # ConfigIndexBitwidth must be applied after FlattenBuffer
    # as it will flatten index computing
    mod = tilelang.transform.ConfigIndexBitwidth()(mod)
    mod = tir.transform.Simplify()(mod)
    mod = tilelang.transform.VectorizeLoop(enable_vectorize=allow_vectorize(pass_ctx=pass_ctx))(mod)
    mod = tilelang.transform.StorageRewrite()(mod)
    mod = tilelang.transform.LoopUnswitching()(mod)
    mod = tilelang.transform.UnrollLoop()(mod)
    mod = tir.transform.RenormalizeSplitPattern()(mod)
    mod = tir.transform.Simplify()(mod)
    mod = tir.transform.RemoveNoOp()(mod)
    mod = tir.transform.HoistIfThenElse()(mod)

    mod = tir.transform.VerifyMemory()(mod)
    mod = tir.transform.AnnotateEntryFunc()(mod)
    # TODO(lei): This is a hack to make sure the
    # thread level allreduce pass can be applied
    # in TL. As Tl only use one thread dimension
    # the var binding information will be lost
    # in the lowering process with Legalization
    # and Simplify pass.
    # We can find a way better to create var instead
    # of putting the LowerThreadAllreduce before
    # the Legalization.
    mod = tir.transform.InferFragment()(mod)
    mod = tilelang.transform.LowerThreadAllreduce()(mod)
    mod = tilelang.transform.LowerLDGSTG()(mod)
    mod = tilelang.transform.LowerHopperIntrin()(mod)
    # Global Barrier Synchronization must be applied before
    # SplitHostDevice pass, as the global barrier
    if allow_global_thread_synchronization():
        mod = tilelang.transform.ThreadSync("global")(mod)
    mod = tilelang.transform.AnnotateDeviceRegions()(mod)
    mod = tilelang.transform.SplitHostDevice()(mod)

    # Mark the function contains pdl_sync or pdl_trigger
    mod = tilelang.transform.MarkCudaSyncCalls(have_pdl(target))(mod)

    mod = tilelang.transform.AnnotateReadOnlyParams()(mod)
    # MergeSharedMemoryAllocations must be applied after SplitHostDevice
    # because the merged allocation site is at the beginning of each device function
    enable_aggressive_merge = should_enable_aggressive_merge(pass_ctx=pass_ctx, target=target)
    mod = tilelang.transform.MergeSharedMemoryAllocations(enable_aggressive_merge=enable_aggressive_merge)(mod)
    if allow_tma_and_warp_specialized(pass_ctx=pass_ctx, target=target):
        mod = tilelang.transform.InjectFenceProxy()(mod)
    else:
        if allow_fence_proxy(target=target):
            # in hopper device, wgmma is an async proxy
            # so we need to inject a fence proxy before it
            mod = tilelang.transform.InjectFenceProxy()(mod)
    mod = tilelang.transform.ThreadSync("shared")(mod)
    mod = tilelang.transform.ThreadSync("shared.dyn")(mod)
    mod = tilelang.transform.MergeIfStmt()(mod)
    # Inject PTX async copy must behind the thread sync pass
    # as ptx async copy won't be recognized as a valid buffer load
    mod = tilelang.transform.InjectPTXAsyncCopy()(mod)
    if allow_tma_and_warp_specialized(pass_ctx=pass_ctx, target=target):
        mod = tilelang.transform.AnnotateWarpGroupRegAlloc()(mod)
    mod = tilelang.transform.MakePackedAPI()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.LowerDeviceKernelLaunch()(mod)

    # Transform threadblock to persistent threadblock
    mod = tilelang.transform.PersistThreadblock()(mod)

    return mod
