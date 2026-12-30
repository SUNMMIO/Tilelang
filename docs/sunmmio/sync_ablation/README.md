# SunMMIO synchronization ablations

These are compiler experiments on top of TileLang #507 at `00709fe3`. The baseline enables
`tl.sunmmio_delegate_tile_waits` and uses ILP. Every comparison keeps the input program, tile
parameters, placement and numerical reference fixed. Options below are passed in `pass_configs`
to `tilelang.compile` or `tilelang.jit`. Check `tilelang.transform.PassContext.list_configs()`
when using a different build.

## Reading the data

Each CSV has one row per program and input configuration. Cycle counts span the earliest kernel
entry to the last return across 16 cores on gem5 `3fc1ec77`, with NPU-IR `feed1119` and toolchain
v0.2.9. The harness checked numerical results, per-core input and output bytes, executable and
ABI identity, a complete window and a strict profile. Identical executables for the same workload
reuse verified results. The per-commit builds were compared with these archived executables.
The external kernel suite and simulation traces are outside this repository.

The primary group (`reg`) contains 159 inputs. 129 were comparable, including 60 microbenchmarks.
The remaining 30 retained their baseline compile failures. The other groups are diagnostic controls
and can overlap with primary inputs. `pp` fixes the bank interface, `support` fixes addressing
proofs, `pins` uses both compatibility changes, `bounds` fixes loop bounds and `counted` uses
equivalent counted loops. Compatibility changes stay outside this series.

Non-numeric cells identify compile failures. `region` and `align` denote address checks,
`unbound` an unbound variable, `assert` an unsupported assertion, `trip-count` a loop bound
check and `ASRAM` or `WSRAM` an allocation failure. Exclude unpaired rows from speedups.
The ratios below are equally weighted geometric means of control cycles divided by candidate
cycles over the primary group. Ratios above 1.01 count as faster, below 0.99 as slower.
Differences within that band can reflect run-to-run variation.

## Static full-mesh barriers

Compare `default` (line barriers) with `whole` (`tl.sunmmio_mesh_barriers="whole"`).
The primary group improved by **1.0783×** with 76 faster, 53 within the band and 0 slower.
D06 fell from 31,425 to 28,371 cycles.

The separate `pins` control `mlp256.handoff` slowed from 46,346 to 47,847 cycles
(three-run medians). For `pp/d02.manual` the baseline ranged from 35,123 to 37,893 cycles.
Its first run regressed, while the medians were 37,891 and 37,061. The CSV keeps the first
paired run for every input. Five other `pins` inputs compiled only with the mesh option.
Their additional coverage earns no speedup.

[Per-input measurements](whole.csv)

## Shared multicast barriers

Hold `tl.sunmmio_mesh_barriers="whole"` fixed and switch `tl.sunmmio_share_mcast_barriers`
from false (`whole`) to true (`batch`). The primary group improved by **1.0020×** with
6 faster, 123 within the band and 0 slower. D06 changed from 28,371 to 28,293 cycles.
This is a small incremental gain. Sharing needs the same proven barrier on both links.
With the default line groups the flag alone leaves the groups unchanged.

[Per-input measurements](sharing.csv)

## Overlapping TC and paired transfers

Keep the two barrier optimizations enabled (`batch`). Add `tl.sunmmio_overlap_banked_tc=True`
(`batch+tc`). The primary group improved by **1.0305×** with 38 faster, 91 within the band
and 0 slower. D06 fell from 28,293 to 24,806 cycles and D07 from 30,362 to 26,894.
In a separate line-barrier control the same switch changed D06 from 31,425 to 27,712 cycles.
The gain depends on proving independence for both transfers.

[Per-input measurements](banked_tc.csv)

## Deferring independent waits past tile loops

Switch `tl.sunmmio_defer_tile_units` on and off independently in two pairs. The suffix
`+defer` denotes the enabled setting.

| Control | Candidate | Speedup | Faster | Within band | Slower |
| --- | --- | ---: | ---: | ---: | ---: |
| batch | batch+defer | 1.0037× | 14 | 115 | 0 |
| batch+tc | batch+tc+defer | 1.0038× | 14 | 115 | 0 |

Flash four-block fell from 43,245 to 41,505 cycles. On the separate `support` controls,
MLP256 fell from 53,290 to 49,436 and MLP512 from 106,769 to 99,165. On `pins/writeback`,
the four columns isolate the interaction between overlap and deferral. Starting from 30,191
cycles, TC overlap alone took 29,283, deferral alone 27,705 and both together 26,784.

The cumulative comparison against #507 was **1.1176×** with 88 faster, 41 within the band
and 0 slower. It covers all four changes. The separate `mlp256.handoff` control took
41,740 cycles with the #507 option enabled and 41,117 with it disabled (three-run medians).
Remeasure the combination for the target workload.

[Per-input measurements](tile_exit.csv)
