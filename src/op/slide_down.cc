#include "../layout/cute_layout.h"
#include "../target/sunmmio_utils.h"
#include "../target/utils.h"
#include "../transform/common/attr.h"
#include "builtin.h"
#include "operator.h"
#include "utils.h"

#include <algorithm>
#include <tvm/tir/op.h>
#include <tvm/tir/op_attr_types.h>
#include <tvm/tir/stmt_functor.h>

namespace tvm {
namespace tl {

class SlideDownNode : public TileOperatorNode {
public:
  BufferRegion src, dst;
  int64_t distance{1};
  bool up{false};
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.SlideDown", SlideDownNode,
                                    TileOperatorNode);
  TileOperator Clone() const override;
  LayoutMap InferLayout(const LayoutInferArgs &T,
                        InferLevel level) const override {
    LayoutMap layouts;
    if (level == InferLevel::kStrict) {
      int alignment = GetSunmmioTileProcessorConfig(T.target).rsram_align_bytes;
      for (const auto &buffer : {src->buffer, dst->buffer}) {
        layouts.Set(buffer, sunmmio::MakeAlignedRowMajor(
                                buffer->shape, buffer->dtype, alignment));
      }
    }
    return layouts;
  }
  Stmt Lower(const LowerArgs &T, arith::Analyzer *analyzer) const override;
};

class SlideDown : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(SlideDown, TileOperator,
                                             SlideDownNode);
  static const Op &Get();
  SlideDown(Array<PrimExpr> args, Map<String, ObjectRef>, bool up = false) {
    auto n = tvm::ffi::make_object<SlideDownNode>();
    n->src = NormalizeToBufferRegion(args[0]);
    n->dst = NormalizeToBufferRegion(args[1]);
    const auto *distance = args[2].as<IntImmNode>();
    ICHECK(distance && distance->value >= 0)
        << "slide distance must be a nonnegative compile-time integer";
    n->distance = distance->value;
    n->up = up;
    data_ = std::move(n);
  }
};

TileOperator SlideDownNode::Clone() const {
  return SlideDown(tvm::ffi::make_object<SlideDownNode>(*this));
}

Stmt SlideDownNode::Lower(const LowerArgs &T, arith::Analyzer *analyzer) const {
  ICHECK(TargetIsSunmmio(T.target)) << "Sunmmio slide requires Sunmmio";
  auto a = src->buffer, b = dst->buffer;
  ICHECK(a.scope() == kSunmmioScopeRSRAM && b.scope() == kSunmmioScopeRSRAM)
      << "Sunmmio slide requires shared.rsram buffers";
  ICHECK(
      (a->dtype == DataType::BFloat(16) || a->dtype == DataType::Float(32)) &&
      b->dtype == a->dtype)
      << "slide requires BF16 or FP32";
  ICHECK(!a->data.same_as(b->data))
      << "Sunmmio slide requires distinct storage";
  const int rank = src->region.size();
  ICHECK(rank > 0 && dst->region.size() == static_cast<size_t>(rank))
      << "Sunmmio slide requires equal nonzero ranks";
  Array<PrimExpr> from, to;
  Array<Var> rows;
  for (int d = 0; d < rank; ++d) {
    ICHECK(
        analyzer->CanProveEqual(src->region[d]->extent, dst->region[d]->extent))
        << "Sunmmio slide requires equal region shapes";
    PrimExpr index = 0;
    if (d + 1 < rank) {
      Var row("row", src->region[d]->extent.dtype());
      rows.push_back(row);
      if (!is_one(src->region[d]->extent))
        index = row;
    }
    from.push_back(src->region[d]->min + index);
    to.push_back(dst->region[d]->min + index);
  }
  const auto *width = src->region.back()->extent.as<IntImmNode>();
  ICHECK(width && width->value > 0)
      << "Sunmmio slide requires a positive static row width";
  int last = rank - 1;
  Var j("column", src->region.back()->extent.dtype());
  auto index = [&](Array<PrimExpr> base, PrimExpr offset) {
    base.Set(last, base[last] + offset);
    return base;
  };

  // Keep shifted accesses inside a separate serial stage. The generic fusion
  // pass has no proof that the next column block has already been produced.
  Stmt body;
  auto config = GetSunmmioTileProcessorConfig(T.target);
  int full = config.register_bits / a->dtype.bits();
  int granule = config.rsram_align_bytes / a->dtype.bytes();
  int lanes = std::min<int64_t>(full, width->value);
  while (lanes >= granule &&
         (width->value % lanes || lanes % granule ||
          // Partitioned tile views must divide both backing rows, not only
          // the requested logical region (e.g. 192 BF16 lanes in a 512 row).
          !analyzer->CanProveEqual(floormod(a->shape.back(), lanes), 0) ||
          !analyzer->CanProveEqual(floormod(b->shape.back(), lanes), 0) ||
          !analyzer->CanProveEqual(floormod(from[last], lanes), 0) ||
          !analyzer->CanProveEqual(floormod(to[last], lanes), 0))) {
    --lanes;
  }
  if (lanes >= granule &&
      (up || distance != 1 || a->dtype != DataType::BFloat(16))) {
    // Each output block intersects at most two aligned source blocks, even
    // when distance spans several registers. Missing blocks supply zeros.
    // Emit only in-range regions: Select eagerly evaluates its operands.
    const int64_t blocks = width->value / lanes;
    const int64_t clipped = std::min(distance, width->value);
    const int64_t quotient = clipped / lanes, remainder = clipped % lanes;
    const int64_t delta = up ? -quotient - (remainder != 0) : quotient;
    const int64_t offset = up && remainder ? lanes - remainder : remainder;
    Var q("slide_block", j.dtype());
    PrimExpr first = q + Integer(delta);
    auto region = [&](Buffer buf, Array<PrimExpr> origin) {
      Array<Range> ranges;
      for (int d = 0; d < rank; ++d)
        ranges.push_back(
            Range::FromMinExtent(origin[d], d == last ? lanes : 1));
      return MakeRegionExpr(buf, ranges, buf.same_as(b) ? 2 : 1);
    };
    auto emit = [&](bool have_first, bool have_second) -> Stmt {
      Array<PrimExpr> args{region(b, index(to, q * lanes))};
      auto segment = [&](PrimExpr block, int64_t begin, int64_t dest,
                         int64_t count) {
        args.push_back(region(a, index(from, block * lanes)));
        args.push_back(Integer(begin));
        args.push_back(Integer(dest));
        args.push_back(Integer(count));
      };
      if (have_first)
        segment(first, offset, 0, lanes - offset);
      if (have_second)
        segment(first + 1, 0, lanes - offset, offset);
      return Evaluate(Call(DataType::Handle(), sunmmio_slide_window(), args));
    };
    Array<Stmt> phases;
    if (distance >= width->value) {
      phases.push_back(
          For(q, 0, Integer(blocks), ForKind::kSerial, emit(false, false)));
    } else {
      // Partition at static validity boundaries instead of testing bounds in
      // every output iteration. Within each phase, all loaded blocks are valid.
      std::vector<int64_t> cuts{0, blocks};
      auto cut = [&](int64_t point) {
        cuts.push_back(std::clamp<int64_t>(point, 0, blocks));
      };
      cut(-delta);
      cut(blocks - delta);
      if (offset) {
        cut(-delta - 1);
        cut(blocks - delta - 1);
      }
      std::sort(cuts.begin(), cuts.end());
      cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
      for (size_t i = 1; i < cuts.size(); ++i) {
        int64_t begin = cuts[i - 1], end = cuts[i], source = begin + delta;
        bool first_valid = source >= 0 && source < blocks;
        bool second_valid = offset && source + 1 >= 0 && source + 1 < blocks;
        Var phase_block("slide_block", q.dtype());
        Stmt block_body = Substitute(emit(first_valid, second_valid),
                                     Map<Var, PrimExpr>{{q, phase_block}});
        phases.push_back(For(phase_block, Integer(begin), Integer(end - begin),
                             ForKind::kSerial, block_body));
      }
    }
    body = SeqStmt::Flatten(phases);
  } else if (lanes >= granule) {
    auto block = [&](PrimExpr base, bool has_neighbor) -> Stmt {
      bool complete_row = analyzer->CanProveEqual(a->shape.back(), lanes) &&
                          analyzer->CanProveEqual(b->shape.back(), lanes);
      if (lanes < full && !complete_row) {
        // A T.Tiles tail can acquire a wider masked carrier. Give sync and
        // codegen the actual aligned subregister transactions instead.
        auto region = [&](Buffer buf, Array<PrimExpr> origin, int mask) {
          Array<Range> ranges;
          for (int d = 0; d < rank; ++d)
            ranges.push_back(
                Range::FromMinExtent(origin[d], d == last ? lanes : 1));
          return MakeRegionExpr(buf, ranges, mask);
        };
        Array<PrimExpr> operands{region(b, index(to, base), 2),
                                 region(a, index(from, base), 1)};
        if (has_neighbor)
          operands.push_back(region(a, index(from, base + lanes), 1));
        return Evaluate(
            Call(DataType::Handle(), sunmmio_slide_region(), operands));
      }
      Array<PrimExpr> args{BufferLoad(a, index(from, base + j))};
      if (has_neighbor)
        args.push_back(BufferLoad(a, index(from, base + lanes + j)));
      args.push_back(Integer(lanes));
      Stmt store = BufferStore(b, Call(a->dtype, sunmmio_slide_block(), args),
                               index(to, base + j));
      return For(j, 0, lanes, ForKind::kSerial, store, std::nullopt,
                 {{attr::tile_level_loop, Integer(1)},
                  {attr::kTileLoopStage,
                   Integer(static_cast<int>(TileLoopStage::kInitial))},
                  {attr::kTileDomain, Array<PrimExpr>{Integer(lanes)}}});
    };
    int64_t blocks = width->value / lanes;
    body = block(Integer((blocks - 1) * lanes), false);
    if (blocks > 1) {
      Var q("block", j.dtype());
      body = SeqStmt({For(q, 0, Integer(blocks - 1), ForKind::kSerial,
                          block(q * lanes, true)),
                      body});
    }
  } else {
    // Unsupported vector alignment uses bounded scalar accesses. In particular
    // no out-of-range BufferLoad may appear inside an eagerly evaluated Select.
    int64_t shift = std::min(distance, width->value);
    int64_t valid = width->value - shift;
    Array<Stmt> stages;
    if (valid > 0)
      stages.push_back(For(
          j, 0, Integer(valid), ForKind::kSerial,
          BufferStore(b,
                      BufferLoad(a, index(from, j + Integer(up ? 0 : shift))),
                      index(to, j + Integer(up ? shift : 0)))));
    if (shift > 0) {
      Var padding("padding", j.dtype());
      stages.push_back(
          For(padding, 0, Integer(shift), ForKind::kSerial,
              BufferStore(b, make_zero(b->dtype),
                          index(to, padding + Integer(up ? 0 : valid)))));
    }
    body = SeqStmt::Flatten(stages);
  }

  for (int d = last - 1; d >= 0; --d)
    if (!is_one(src->region[d]->extent))
      body = For(rows[d], 0, src->region[d]->extent, ForKind::kSerial, body);
  if (lanes < granule) {
    // Scalar pick/set can read a wider aligned carrier and preserve its
    // remaining lanes with a read-modify-write. Fence the full fallback
    // stage so that concurrent unit accesses cannot race any such carrier.
    body = AttrStmt(b->data, attr::kSunmmioCarrierAccess, Integer(1), body);
  }
  return body;
}

class SlideUp : public SlideDown {
public:
  using SlideDown::SlideDown;
  static const Op &Get();
  SlideUp(Array<PrimExpr> args, Map<String, ObjectRef> annotations)
      : SlideDown(args, annotations, true) {}
};

TIR_REGISTER_TL_TILE_OP(SlideUp, slide_up)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TIR_REGISTER_TL_TILE_OP(SlideDown, slide_down)
    .set_num_inputs(3)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));

TVM_FFI_STATIC_INIT_BLOCK() {
  tvm::ffi::reflection::ObjectDef<SlideDownNode>()
      .def_ro("src", &SlideDownNode::src)
      .def_ro("dst", &SlideDownNode::dst)
      .def_ro("distance", &SlideDownNode::distance)
      .def_ro("up", &SlideDownNode::up);
}
} // namespace tl
} // namespace tvm
