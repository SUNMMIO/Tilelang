#include "pack_even.h"
#include "../layout/cute_layout.h"
#include "builtin.h"
#include "utils.h"
#include <tvm/tir/analysis.h>
#include <tvm/tir/stmt_functor.h>
namespace tvm {
namespace tl {
using namespace tir;
// Compact a complete BF16 row of even lanes. Bound the physical source
// transaction including the odd lanes dropped by integer truncation.
Optional<Stmt>
TryPackEven(const ForNode *loop, const Map<Buffer, Layout> &layouts,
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
  auto region = [&](Buffer b, Array<PrimExpr> indices, int stride,
                    PrimExpr chunk, int mask) -> Optional<PrimExpr> {
    if (!allocated.count(b.get()) || b.scope() != "shared.rsram" ||
        b->dtype != DataType::BFloat(16) || !layouts.count(b) ||
        b->shape.size() != indices.size() || !is_zero(b->elem_offset) ||
        !b->strides.empty() ||
        !IsSameLayout(layouts[b], sunmmio::MakeRowMajor(b->shape), &az) ||
        !az.CanProveEqual(indices.back(), loop->loop_var * stride) ||
        !az.CanProveEqual(b->shape.back(), Integer(width->value * stride)))
      return std::nullopt;
    Array<Range> ranges;
    for (size_t d = 0; d + 1 < indices.size(); ++d) {
      if (SideEffect(indices[d]) > CallEffectKind::kPure ||
          UsesVar(indices[d], [&](const VarNode *var) {
            return loop->loop_var.get() == var;
          }))
        return std::nullopt;
      ranges.push_back(Range::FromMinExtent(indices[d], 1));
    }
    ranges.push_back(
        Range::FromMinExtent(chunk * (lanes * stride), lanes * stride));
    return MakeRegionExpr(b, ranges, mask);
  };
  Var q("pack_block", loop->loop_var.dtype());
  auto src = region(load->buffer, load->indices, 2, q, 1);
  auto dst = region(store->buffer, store->indices, 1, q, 2);
  if (!src || !dst)
    return std::nullopt;
  Stmt pack = Evaluate(Call(DataType::Handle(), sunmmio_pack_even(),
                            {dst.value(), src.value()}));
  return For(q, 0, Integer(width->value / lanes), ForKind::kSerial, pack);
}

} // namespace tl
} // namespace tvm
