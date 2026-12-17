# Logical buffer slides on SunMMIO

`T.slide_up` and `T.slide_down` move data within each logical row of an RSRAM
buffer. They support BF16 and FP32 and preserve the bits of copied elements.
They do not rotate data or communicate between cores.

```python
# src and dst are same-shaped RSRAM buffers or regions, in distinct storage.
# Each core operates on its own rows. Only the last axis is currently supported.
T.slide_down(src, dst, distance=3, axis=-1, fill_value=0)
# src: [a, b, c, d, e, f] -> dst: [d, e, f, 0, 0, 0]

T.slide_up(src, dst, distance=2)
# src: [a, b, c, d, e, f] -> dst: [0, 0, a, b, c, d]
```

For row width `W` and a nonnegative distance `d`, down reads `src[j+d]` when
`j+d < W`; up reads `src[j-d]` when `j >= d`. Every other output position is
positive zero. A distance of zero copies the region. A distance at least `W`
fills the complete destination region with zero. Elements outside the specified
destination region are unchanged.

## Supported contract

- `distance` is a compile-time nonnegative integer fitting int64. Non-power-of-two
  distances are supported. Runtime distances are rejected.
- Source and destination regions have equal, nonzero rank and equal extents.
  The last extent is a positive compile-time constant.
- Both buffers reside in `shared.rsram`, have the same BF16 or FP32 dtype, and
  use distinct backing storage. In-place and overlapping aliases are rejected.
- This implementation supports `axis=-1` and `fill_value=0`. Other axes and
  nonzero fills are rejected rather than silently approximated.
- Layout inference requests aligned row-major storage. An explicit incompatible
  layout is not a way to reinterpret the physical bytes.

## Lowering and synchronization

The distance is relative to the logical row, not to a vector register. A move
can cross one or several register boundaries. For aligned, evenly partitioned
regions, each output block reads at most two aligned source blocks, extracts the
required slices, and inserts them into a zero-filled result. Whole-block moves
need no slice. Out-of-range source blocks are not loaded, including when the
entire row is filled with zero.

The synchronization pass sees every source block that the operation actually
loads and its complete output block. Non-vector-aligned regions use bounded
scalar accesses and a conservative stage boundary for the wider pick/set
carriers. That fallback is correct but is not an efficient register-slide path.

The existing BF16 distance-one down path additionally forwards a complete row
from a compatible producer through the slide to its consumer when its strict
single-use and layout checks hold. Other distances use the generalized buffer
path; this does not promise cross-stage register residency for a scan.

The B06 pooling companion optimization recognizes full-row BF16 even/odd
stores such as `out[r,j] = input[r,2*j+parity]`, for constant parity 0 or 1.
The public `T.pack_even` and `T.pack_odd` APIs share this lowering. See
[lane packing](lane_packing.md) for the supported contract. These operations
are not a general shuffle API.

## Inclusive prefix sum

The parallel scan recurrence uses **slide up** at distances `1, 2, 4, 8, ...`:

```text
x_next[j] = x[j] + (x[j-d] if j >= d else 0)
```

For `[1, 2, 3, 4]`, distance 1 produces `[1, 3, 5, 7]`, then distance 2
produces `[1, 3, 6, 10]`. Each stage must read the complete previous-stage state.
Use separate buffers and exchange their roles between stages; do not overwrite
a source region while later blocks still need its old values. This is a
per-core scan and does not add a carry from another core.

Floating-point addition is reassociated by this algorithm. Its numerical
contract must allow that reassociation. A dedicated cumsum lowering can keep
several scan stages in registers; expressing each stage as a buffer slide does
not guarantee the same traffic or performance.
