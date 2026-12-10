#include "sunmmio_full_row_slide.h"
#include "../layout/cute_layout.h"
#include "../op/builtin.h"
#include "common/attr.h"
#include <tvm/node/structural_equal.h>
#include <tvm/tir/analysis.h>
#include <tvm/tir/stmt_functor.h>

namespace tvm {
namespace tl {
namespace {
using namespace tir;

// Limit forwarding to whole, compact rows in distinct local allocations.
// A producer and its shifted value may each have several reads in the final
// expression. Reads anywhere else keep the materialized implementation.
struct RowMap {
  const ForNode *row;
  const ForNode *col;
  const BufferStoreNode *store;

  static std::optional<RowMap> Match(Stmt stmt, int lanes) {
    auto row = stmt.as<ForNode>();
    auto col = row ? row->body.as<ForNode>() : nullptr;
    auto store = col ? col->body.as<BufferStoreNode>() : nullptr;
    if (!store || store->predicate || store->indices.size() != 2 ||
        store->buffer->shape.size() != 2 || !col->extent.as<IntImmNode>() ||
        col->extent.as<IntImmNode>()->value != lanes ||
        !row->extent.as<IntImmNode>() || !is_zero(row->min) ||
        !is_zero(col->min) || !store->indices[0].same_as(row->loop_var) ||
        !store->indices[1].same_as(col->loop_var) ||
        !StructuralEqual()(store->buffer->shape,
                           Array<PrimExpr>{row->extent, col->extent}))
      return std::nullopt;
    for (const ForNode *loop : {row, col}) {
      if (loop->kind != ForKind::kSerial || loop->thread_binding ||
          (loop->step && !is_one(loop->step.value())))
        return std::nullopt;
      for (const auto &[key, value] : loop->annotations) {
        if (key != attr::kTileDomain && key != attr::tile_level_loop &&
            key != attr::kTileLoopStage && key != attr::kTileLoopUnroll)
          return std::nullopt;
      }
    }
    return RowMap{row, col, store};
  }
};

class SubstituteReads : public ExprMutator {
public:
  SubstituteReads(Buffer original, Buffer shifted, PrimExpr v, PrimExpr right)
      : original_(original), shifted_(shifted), v_(v), right_(right) {}

private:
  PrimExpr VisitExpr_(const BufferLoadNode *load) final {
    return load->buffer.same_as(original_) ? v_ : right_;
  }
  Buffer original_, shifted_;
  PrimExpr v_, right_;
};

class FullRowSlideFuser : public StmtMutator {
public:
  explicit FullRowSlideFuser(int lanes) : lanes_(lanes) {}

private:
  Optional<Stmt> Match(const BlockNode *block, const SeqStmtNode *seq, size_t i,
                       std::unordered_set<const BufferNode *> *removed) {
    auto mid = RowMap::Match(seq->seq[i + 1], lanes_);
    if (!mid)
      return std::nullopt;
    auto call = mid->store->value.as<CallNode>();
    if (!call || !call->op.same_as(sunmmio_slide_block()) ||
        call->args.size() != 2)
      return std::nullopt;
    auto before = RowMap::Match(seq->seq[i], lanes_);
    auto after = RowMap::Match(seq->seq[i + 2], lanes_);
    if (!before || !after ||
        !StructuralEqual()(before->row->extent, mid->row->extent) ||
        !StructuralEqual()(after->row->extent, mid->row->extent))
      return std::nullopt;
    auto src = call->args[0].as<BufferLoadNode>();
    auto v = before->store->buffer, right = mid->store->buffer,
         out = after->store->buffer;
    if (!src || src->predicate || !src->buffer.same_as(v) ||
        !StructuralEqual()(src->indices, mid->store->indices) ||
        v->data.same_as(right->data) || v->data.same_as(out->data) ||
        right->data.same_as(out->data))
      return std::nullopt;
    auto annotation = block->annotations.Get(attr::kLayoutMap);
    if (!annotation)
      return std::nullopt;
    auto layouts = annotation.value().as<Map<Buffer, Layout>>();
    auto compact = [&](Buffer b) {
      return std::find(block->alloc_buffers.begin(), block->alloc_buffers.end(),
                       b) != block->alloc_buffers.end() &&
             b->dtype == DataType::BFloat(16) && b.scope() == "shared.rsram" &&
             b->strides.empty() && is_zero(b->elem_offset) && layouts &&
             layouts.value().count(b) &&
             IsSameLayout(layouts.value()[b], sunmmio::MakeRowMajor(b->shape));
    };
    if (!compact(v) || !compact(right) || !compact(out))
      return std::nullopt;
    for (size_t pos = 0; pos < seq->seq.size(); ++pos) {
      if (pos >= i && pos <= i + 2)
        continue;
      if (UsesVar(seq->seq[pos], [&](const VarNode *var) {
            return var == v->data.get() || var == right->data.get();
          }))
        return std::nullopt;
      bool has_alias = false;
      PostOrderVisit(seq->seq[pos], [&](const ObjectRef &n) {
        if (auto b = n.as<BlockNode>())
          has_alias |= !b->match_buffers.empty();
      });
      if (has_alias)
        return std::nullopt;
    }
    bool legal = true, sees_shift = false;
    for (bool producer : {true, false}) {
      const RowMap &map = producer ? *before : *after;
      PostOrderVisit(map.store->value, [&](const ObjectRef &n) {
        if (n.as<CallNode>() || n.as<SelectNode>())
          legal = false;
        if (auto var = n.as<VarNode>())
          legal &= !var->dtype.is_handle();
        if (auto l = n.as<BufferLoadNode>()) {
          if (l->predicate || !compact(l->buffer) || l->indices.size() != 2 ||
              !l->indices[1].same_as(map.col->loop_var)) {
            legal = false;
            return;
          }
          if (producer) {
            // A slide consumes all lanes at once. A shorter vector
            // partition of the producer cannot feed this fused operation.
            const auto *pitch = l->buffer->shape.back().as<IntImmNode>();
            legal &= pitch && pitch->value % lanes_ == 0 &&
                     !l->buffer->data.same_as(out->data) &&
                     !l->buffer->data.same_as(v->data) &&
                     !l->buffer->data.same_as(right->data) &&
                     !UsesVar(l->indices[0], [&](const VarNode *var) {
                       return var == map.col->loop_var.get();
                     });
          } else {
            legal &= (l->buffer.same_as(v) || l->buffer.same_as(right)) &&
                     l->indices[0].same_as(map.row->loop_var);
            sees_shift |= l->buffer.same_as(right);
          }
        }
      });
    }
    if (!legal || !sees_shift)
      return std::nullopt;
    Map<Var, PrimExpr> vars{{before->row->loop_var, mid->row->loop_var},
                            {before->col->loop_var, mid->col->loop_var}};
    PrimExpr produced = Substitute(before->store->value, vars);
    Var value("slide_input", v->dtype);
    auto shifted =
        Call(v->dtype, sunmmio_slide_block(), {value, Integer(lanes_)});
    auto expr = SubstituteReads(v, right, value, shifted)(after->store->value);
    expr = Substitute(
        expr, Map<Var, PrimExpr>{{after->row->loop_var, mid->row->loop_var},
                                 {after->col->loop_var, mid->col->loop_var}});
    Stmt write =
        LetStmt(value, produced, BufferStore(out, expr, mid->store->indices));
    For col = ffi::GetRef<For>(mid->col);
    col.CopyOnWrite()->body = write;
    For row = ffi::GetRef<For>(mid->row);
    row.CopyOnWrite()->body = col;
    if (auto hint = before->row->annotations.Get(attr::kTileLoopUnroll))
      row.CopyOnWrite()->annotations.Set(attr::kTileLoopUnroll, hint.value());
    removed->insert(v.get());
    removed->insert(right.get());
    return row;
  }
  Stmt VisitStmt_(const BlockNode *op) final {
    auto seq = op->body.as<SeqStmtNode>();
    if (!seq || seq->seq.size() < 3 || op->init || !op->match_buffers.empty())
      return StmtMutator::VisitStmt_(op);
    Array<Stmt> stmts;
    std::unordered_set<const BufferNode *> removed;
    for (size_t i = 0; i < seq->seq.size(); ++i) {
      if (i + 2 < seq->seq.size()) {
        if (auto fused = Match(op, seq, i, &removed)) {
          stmts.push_back(fused.value());
          i += 2;
          continue;
        }
      }
      stmts.push_back(VisitStmt(seq->seq[i]));
    }
    if (removed.empty() &&
        std::equal(stmts.begin(), stmts.end(), seq->seq.begin(),
                   [](const Stmt &a, const Stmt &b) { return a.same_as(b); }))
      return ffi::GetRef<Block>(op);
    Block b = ffi::GetRef<Block>(op);
    b.CopyOnWrite()->body = SeqStmt::Flatten(stmts);
    if (!removed.empty()) {
      Array<Buffer> live;
      for (const Buffer &buf : op->alloc_buffers)
        if (!removed.count(buf.get()))
          live.push_back(buf);
      b.CopyOnWrite()->alloc_buffers = live;
    }
    return b;
  }
  int lanes_;
};
} // namespace
tir::PrimFunc FuseFullRowSlides(tir::PrimFunc func, int lanes) {
  Stmt body = FullRowSlideFuser(lanes)(func->body);
  if (!func->body.same_as(body))
    func.CopyOnWrite()->body = body;
  return func;
}
} // namespace tl
} // namespace tvm
