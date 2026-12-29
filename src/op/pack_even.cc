#include "pack_even.h"
#include "../layout/cute_layout.h"
#include "../target/utils.h"
#include "builtin.h"
#include "operator.h"
#include "utils.h"
#include <tvm/tir/analysis.h>
#include <tvm/tir/op_attr_types.h>
#include <tvm/tir/stmt_functor.h>
namespace tvm {
namespace tl {
using namespace tir;
// Both public operators and recognized loops use this complete-row lowering.
static Stmt EmitPackRow(Buffer src, Buffer dst, Array<PrimExpr> from,
                        Array<PrimExpr> to, int64_t width, int parity,
                        const SunmmioTileProcessorConfig &config) {
  int lanes = config.register_bits / 32;
  int granule = config.rsram_align_bytes / 2;
  while (lanes >= granule && width % lanes)
    lanes -= granule;
  ICHECK_GE(lanes, granule) << "pack requires aligned output rows";
  Var q("pack_block", from.back().dtype());
  auto region = [&](Buffer b, Array<PrimExpr> origin, int stride, int mask) {
    Array<Range> ranges;
    for (size_t d = 0; d + 1 < origin.size(); ++d)
      ranges.push_back(Range::FromMinExtent(origin[d], 1));
    ranges.push_back(
        Range::FromMinExtent(q * (lanes * stride), lanes * stride));
    return MakeRegionExpr(b, ranges, mask);
  };
  Stmt pack = Evaluate(Call(DataType::Handle(),
                            parity ? sunmmio_pack_odd() : sunmmio_pack_even(),
                            {region(dst, to, 1, 2), region(src, from, 2, 1)}));
  return For(q, 0, Integer(width / lanes), ForKind::kSerial, pack);
}

// Bound the entire physical source transaction, including dropped lanes.
Optional<Stmt>
TryPackLanes(const ForNode *loop, const Map<Buffer, Layout> &layouts,
             const SunmmioTileProcessorConfig &config,
             const std::unordered_set<const BufferNode *> &allocated) {
  auto store = loop->body.as<BufferStoreNode>();
  auto load = store ? store->value.as<BufferLoadNode>() : nullptr;
  if (!load || !is_zero(loop->min) || load->predicate || store->predicate ||
      load->indices.empty() || store->indices.empty() ||
      load->buffer->data.same_as(store->buffer->data))
    return std::nullopt;
  auto width = loop->extent.as<IntImmNode>();
  if (!width || width->value <= 0)
    return std::nullopt;
  arith::Analyzer az;
  int lanes = config.register_bits / 32;
  int min_lanes = config.rsram_align_bytes / 2;
  while (lanes >= min_lanes && width->value % lanes)
    lanes -= min_lanes;
  if (lanes < min_lanes)
    return std::nullopt;
  int parity = -1;
  for (int p : {0, 1})
    if (az.CanProveEqual(load->indices.back(), loop->loop_var * 2 + p))
      parity = p;
  if (parity < 0)
    return std::nullopt;
  auto supported = [&](Buffer b, Array<PrimExpr> indices, int stride) {
    if (!allocated.count(b.get()) || b.scope() != "shared.rsram" ||
        b->dtype != DataType::BFloat(16) || !layouts.count(b) ||
        b->shape.size() != indices.size() || !is_zero(b->elem_offset) ||
        !b->strides.empty() ||
        !IsSameLayout(layouts[b], sunmmio::MakeRowMajor(b->shape), &az) ||
        !az.CanProveEqual(indices.back(), loop->loop_var * stride +
                                              (stride == 2 ? parity : 0)) ||
        !az.CanProveEqual(b->shape.back(), Integer(width->value * stride)))
      return false;
    for (size_t d = 0; d + 1 < indices.size(); ++d) {
      if (SideEffect(indices[d]) > CallEffectKind::kPure ||
          UsesVar(indices[d], [&](const VarNode *var) {
            return loop->loop_var.get() == var;
          }))
        return false;
    }
    return true;
  };
  if (!supported(load->buffer, load->indices, 2) ||
      !supported(store->buffer, store->indices, 1))
    return std::nullopt;
  return EmitPackRow(load->buffer, store->buffer, load->indices, store->indices,
                     width->value, parity, config);
}

class PackLanesNode : public TileOperatorNode {
public:
  BufferRegion src, dst;
  int parity{0};
  TVM_FFI_DECLARE_OBJECT_INFO_FINAL("tl.PackLanes", PackLanesNode,
                                    TileOperatorNode);
  TileOperator Clone() const override;
  LayoutMap InferLayout(const LayoutInferArgs &T,
                        InferLevel level) const override {
    LayoutMap layouts;
    if (level == InferLevel::kStrict) {
      int align = GetSunmmioTileProcessorConfig(T.target).rsram_align_bytes;
      for (const auto &b : {src->buffer, dst->buffer})
        layouts.Set(b, sunmmio::MakeAlignedRowMajor(b->shape, b->dtype, align));
    }
    return layouts;
  }
  Stmt Lower(const LowerArgs &T, arith::Analyzer *az) const override {
    ICHECK(TargetIsSunmmio(T.target)) << "pack requires Sunmmio";
    auto a = src->buffer, b = dst->buffer;
    ICHECK(a.scope() == kSunmmioScopeRSRAM && b.scope() == kSunmmioScopeRSRAM)
        << "pack requires shared.rsram buffers";
    ICHECK(a->dtype == DataType::BFloat(16) && b->dtype == a->dtype)
        << "pack requires BF16 operands";
    ICHECK(!a->data.same_as(b->data)) << "pack requires distinct storage";
    int rank = src->region.size();
    ICHECK(rank > 0 && dst->region.size() == size_t(rank))
        << "pack requires equal nonzero ranks";
    for (const auto &region : {src, dst}) {
      auto buf = region->buffer;
      ICHECK(is_zero(buf->elem_offset) && buf->strides.empty())
          << "pack requires zero-offset contiguous buffers";
      ICHECK(T.layout_map.count(buf) &&
             IsSameLayout(T.layout_map[buf], sunmmio::MakeRowMajor(buf->shape),
                          az))
          << "pack requires contiguous row-major layout";
      ICHECK(
          is_zero(region->region.back()->min) &&
          az->CanProveEqual(region->region.back()->extent, buf->shape.back()))
          << "pack requires complete backing rows";
      for (int d = 0; d < rank; ++d)
        ICHECK(
            az->CanProve(region->region[d]->min >= 0) &&
            az->CanProve(region->region[d]->extent > 0) &&
            az->CanProve(region->region[d]->min + region->region[d]->extent <=
                         buf->shape[d]))
            << "pack region must be in bounds";
    }
    auto width = dst->region.back()->extent.as<IntImmNode>();
    auto config = GetSunmmioTileProcessorConfig(T.target);
    ICHECK(width && width->value > 0 &&
           width->value % (config.rsram_align_bytes / 2) == 0)
        << "pack output row width must be a positive multiple of 32 BF16 "
           "elements on A4E";
    ICHECK(az->CanProveEqual(src->region.back()->extent,
                             Integer(2 * width->value)))
        << "pack source row width must be twice destination width";
    Array<PrimExpr> from, to;
    Array<Var> rows;
    for (int d = 0; d < rank - 1; ++d) {
      ICHECK(az->CanProveEqual(src->region[d]->extent, dst->region[d]->extent))
          << "pack leading region extents must match";
      Var r("pack_row", src->region[d]->extent.dtype());
      rows.push_back(r);
      PrimExpr index =
          is_one(src->region[d]->extent) ? PrimExpr(0) : PrimExpr(r);
      from.push_back(src->region[d]->min + index);
      to.push_back(dst->region[d]->min + index);
    }
    from.push_back(0);
    to.push_back(0);
    Stmt body = EmitPackRow(a, b, from, to, width->value, parity, config);
    for (int d = rank - 2; d >= 0; --d)
      if (!is_one(src->region[d]->extent))
        body = For(rows[d], 0, src->region[d]->extent, ForKind::kSerial, body);
    return body;
  }
};

class PackLanes : public TileOperator {
public:
  TVM_FFI_DEFINE_OBJECT_REF_METHODS_NULLABLE(PackLanes, TileOperator,
                                             PackLanesNode);
  PackLanes(Array<PrimExpr> args, int parity) {
    auto n = tvm::ffi::make_object<PackLanesNode>();
    n->src = NormalizeToBufferRegion(args[0]);
    n->dst = NormalizeToBufferRegion(args[1]);
    n->parity = parity;
    data_ = std::move(n);
  }
};
TileOperator PackLanesNode::Clone() const {
  return PackLanes(tvm::ffi::make_object<PackLanesNode>(*this));
}
class PackEven : public PackLanes {
public:
  using PackLanes::PackLanes;
  static const Op &Get();
  PackEven(Array<PrimExpr> args, Map<String, ObjectRef>) : PackLanes(args, 0) {}
};
class PackOdd : public PackLanes {
public:
  using PackLanes::PackLanes;
  static const Op &Get();
  PackOdd(Array<PrimExpr> args, Map<String, ObjectRef>) : PackLanes(args, 1) {}
};
TIR_REGISTER_TL_TILE_OP(PackEven, pack_even)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));
TIR_REGISTER_TL_TILE_OP(PackOdd, pack_odd)
    .set_num_inputs(2)
    .set_attr<TCallEffectKind>("TCallEffectKind",
                               Integer(CallEffectKind::kOpaque));
TVM_FFI_STATIC_INIT_BLOCK() {
  tvm::ffi::reflection::ObjectDef<PackLanesNode>()
      .def_ro("src", &PackLanesNode::src)
      .def_ro("dst", &PackLanesNode::dst)
      .def_ro("parity", &PackLanesNode::parity);
}

} // namespace tl
} // namespace tvm
