"""SunMMIO planner options must invalidate both levels of kernel caching."""

import pytest
import tilelang as tl
import tilelang.language as T
from tilelang.jit.adapter.sunmmio.kernel_cache import SunmmioKernelCache


def _make_jit(config):
    @tl.jit(target="sunmmio", execution_backend="sunmmio_sunsim", pass_configs=config)
    def kernel():
        @T.prim_func
        def main():
            with T.Kernel():
                buf = T.alloc_shared((32, 32), T.float32)
                T.fill(buf, 0)

        return main

    return kernel


@pytest.mark.parametrize(
    "mode,option,before,after,config,changes",
    [
        ("greedy", "COST_MODEL", "heuristic", "gem5_a4e_2026", {}, True),
        ("ilp", "COST_MODEL", "heuristic", "gem5_a4e_2026", {}, True),
        ("ilp", "COST_MODEL", "heuristic", "gem5_a4e_2026", {"tl.sunmmio_cost_model": "heuristic"}, False),
        ("ilp", "DISABLE_GCD_SCALING", "0", "yes", {"tl.sunmmio_faster": 32}, True),
        ("ilp", "DISABLE_GCD_SCALING", "1", "true", {}, False),
        ("greedy", "DISABLE_GCD_SCALING", "0", "1", {}, False),
        ("ilp", "FASTER", "1", "2", {"tl.sunmmio_cost_model_strict": True}, True),
        ("ilp", "FASTER", "1", "2", {"tl.sunmmio_faster": 0}, True),
        ("ilp", "FASTER", "1", "2", {"tl.sunmmio_faster": 32}, False),
        ("greedy", "FASTER", "1", "2", {"tl.sunmmio_faster": -1}, False),
        ("greedy", "FASTER", "1", "2", {}, True),
    ],
)
def test_planner_cache_keys(monkeypatch, mode, option, before, after, config, changes):
    monkeypatch.setenv("TL_SUNMMIO_COST_MODEL", "gem5_a4e_2026")
    config = {"tl.sunmmio_pipeline_mode": mode, **config}
    kernel = _make_jit(config)
    main = kernel.get_tir()
    monkeypatch.setattr(kernel, "compile", object)

    def lookup(value):
        monkeypatch.setenv(f"TL_SUNMMIO_{option}", value)
        disk_key = SunmmioKernelCache()._generate_key(main, None, "sunmmio_sunsim", args=(), target="sunmmio", pass_configs=config)
        return kernel(), disk_key

    first, key = lookup(before)
    second, other_key = lookup(after)
    assert (first is not second) == changes
    assert (key != other_key) == changes
    assert lookup(before) == (first, key)


def test_dist_mode_separates_both_cache_levels(monkeypatch):
    kernel = _make_jit({"tl.sunmmio_dist_mode": "direct"})
    main = kernel.get_tir()
    monkeypatch.setattr(kernel, "compile", object)

    def lookup(mode):
        kernel.pass_configs["tl.sunmmio_dist_mode"] = mode
        key = SunmmioKernelCache()._generate_key(main, None, "sunmmio_sunsim", args=(), target="sunmmio", pass_configs=kernel.pass_configs)
        return kernel(), key

    direct, direct_key = lookup("direct")
    proxy, proxy_key = lookup("proxy")
    assert direct is not proxy
    assert direct_key != proxy_key
    assert lookup("direct") == (direct, direct_key)
