# Even and odd lane packing on SunMMIO

`T.pack_even(src, dst)` and `T.pack_odd(src, dst)` compact alternating BF16
positions along each core-local logical row. They copy element bits without
floating-point arithmetic, preserving NaN payloads, signed zero and subnormals.
Neither operation communicates between cores or changes the source.

```python
# Excerpt inside T.Kernel(); input/output DMA omitted.
# Each core owns a BF16 RSRAM source [8, 256] and two destinations [8, 128].
# These shapes have no row padding under the operators' inferred 64-byte
# aligned row-major layout. Global placement is determined by the caller.
a = T.alloc_shared((8, 256), T.bfloat16, scope="shared.rsram")
e = T.alloc_shared((8, 128), T.bfloat16, scope="shared.rsram")
o = T.alloc_shared((8, 128), T.bfloat16, scope="shared.rsram")
T.pack_even(a, e)  # e[r,j] = a[r,2*j],   j = 0..127
T.pack_odd(a, o)   # o[r,j] = a[r,2*j+1], j = 0..127
```

For a row `[a,b,c,d,e,f,g,h]`, the logical results are `[a,c,e,g]` and
`[b,d,f,h]`. This eight-element example explains the mapping; it is smaller
than the currently supported physical row granularity.

## Supported contract

- Both operands are BF16 in `shared.rsram`, with equal nonzero rank and
  matching leading region extents. The source's last extent is exactly twice
  the destination's.
- Destination row width is static, positive and a multiple of 32 BF16 elements
  on A4E (64 bytes). Source rows therefore contain a multiple of 64 elements.
  Widths larger than one vector register are processed in blocks; widths need
  not be powers of two. There is no scalar fallback for unsupported widths.
- Layout inference requests 64-byte aligned row-major storage. The supported
  row widths make this identical to contiguous row-major. Explicit incompatible
  layouts are not reinterpreted as row-major.
- Whole buffers and provably in-bounds subsets of complete rows are supported,
  including different source and destination starting rows. Partial column
  regions, explicit strides and nonzero buffer element offsets are rejected.
- Source and destination must use distinct backing storage. In-place packing
  and aliases sharing the same data variable are rejected. As with other
  buffer operations, externally supplied distinct pointers must not overlap.
- Elements outside the destination region are unchanged. No source allocation
  padding is treated as a logical element. Ordinary DRAM alignment requirements
  still apply to separate copies into and out of these local buffers.

## Lowering and pattern recognition

Both public operators and the recognized `T.Tiles` idiom share a row/block
lowering. Each block loads consecutive BF16 pairs and bitcasts them to i32.
Even packing truncates each pair to its low 16 bits. Odd packing first performs
an unsigned right shift by 16, then the same truncation. A final bitcast restores
BF16 and a contiguous store writes the packed result. No removed `su_vshuffle`
API, floating conversion, or per-element `tile.pick`/`tile.set` is required.

The synchronization pass tracks the full loaded pair regions (including the
lanes discarded by packing) and the output regions. This is a buffer operation;
it does not promise fusion or register residency across neighboring operators.

Existing code can also benefit from recognizing either of these expressions:

```python
# Excerpt: a/e/o have the same local shapes and layouts as above.
# This matcher currently requires a one-dimensional Tiles scope containing
# one direct load/store. The outer row loop is separate.
for r in T.serial(8):
    for j in T.Tiles((128,), parallel=True):
        e[r, j] = a[r, 2*j]
    for j in T.Tiles((128,), parallel=True):
        o[r, j] = a[r, 2*j + 1]
```

The matcher requires allocated BF16 RSRAM buffers with contiguous row-major
layouts, complete rows, no predicates, and no source/destination alias. Other
loop forms continue through the normal Tiles legalization; they are not
promised this fast path. Prefer the explicit APIs when compaction is the intent.

This feature does not provide a general shuffle, arbitrary indexed gather,
FP32 packing, MX packing, or cross-core routing.

## Validation

`testing/python/sunmmio/ops/test_pack_lanes.py` checks direct and recognized
forms, multiple block sizes, row subsets and rejection boundaries. Device tests
compare raw BF16 bits on all 16 cores, preserve destination sentinels and verify
that the source remains unchanged. The large fixture covers all 65,536 BF16 bit
patterns in each output parity across two launches. Compilation tests validate
SUVM-to-LLVM lowering and reject scalar pick/set in the supported paths.
