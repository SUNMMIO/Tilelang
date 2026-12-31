/*!
 * \file tl/transform/validate_dynamic_comm_put.cc
 * \brief Validate inter-core put routes and communication-line participation.
 */

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/attrs.h>
#include <tvm/tir/analysis.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>

#include <algorithm>
#include <cstdint>
#include <unordered_map>
#include <vector>

#include "../op/comm.h"
#include "../target/sunmmio_utils.h"
#include "../target/utils.h"

namespace tvm {
namespace tl {

using namespace tir;
using namespace tir::transform;

namespace {

// A control buffer must be allocated locally, filled unconditionally by one
// full broadcast, and used only for scalar reads afterwards. Conservatively
// discard the whole buffer on an alias, a second writer or an opaque use.
// Checking the whole function also catches overwrites on loop backedges.
class BroadcastControls : public StmtExprVisitor {
public:
  explicit BroadcastControls(const Stmt &body) : body_(body) {}

  // Most kernels have no memory-dependent static put. Scan at most once,
  // and only if the existing pure-expression check needs this proof.
  void Analyze() {
    if (body_.defined()) {
      VisitStmt(body_);
      if (has_early_exit_)
        buffers_.clear();
      body_ = Stmt();
    }
  }

  const BroadcastOpNode *Lookup(const Buffer &buffer) const {
    auto it = buffers_.find(buffer->data.get());
    return it == buffers_.end() || !it->second.allocated.same_as(buffer)
               ? nullptr
               : it->second.writer.get();
  }

private:
  struct Control {
    Buffer allocated;
    BroadcastOp writer;
  };

  void VisitStmt(const Stmt &stmt) final {
    bool saved = unconditional_;
    if (const auto *block = stmt.as<BlockRealizeNode>()) {
      unconditional_ &= is_one(block->predicate);
    } else if (const auto *alloc = stmt.as<AllocateNode>()) {
      // LowerDistCommunication wraps the body in signal-state allocations.
      unconditional_ &= is_one(alloc->condition);
    } else if (!stmt.as<BlockNode>() && !stmt.as<SeqStmtNode>() &&
               !stmt.as<LetStmtNode>() && !stmt.as<AttrStmtNode>() &&
               !stmt.as<DeclBufferNode>() && !stmt.as<EvaluateNode>()) {
      unconditional_ = false;
    }
    StmtExprVisitor::VisitStmt(stmt);
    unconditional_ = saved;
  }

  void VisitStmt_(const BlockNode *op) final {
    if (op->init.defined())
      unconditional_ = false;
    for (const Buffer &buffer : op->alloc_buffers) {
      const auto dtype = buffer->dtype;
      if (buffer.scope() == kSunmmioScopeRSRAM &&
          (dtype.is_int() ||
           (dtype.is_uint() && !dtype.is_predicate_dtype()))) {
        buffers_.emplace(buffer->data.get(), Control{buffer, {}});
      }
    }
    for (const auto &match : op->match_buffers) {
      buffers_.erase(match->source->buffer->data.get());
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const DeclBufferNode *op) final {
    buffers_.erase(op->buffer->data.get());
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvaluateNode *op) final {
    const auto *call = op->value.as<CallNode>();
    if (unconditional_ && call && call->op.same_as(BroadcastOp::Get())) {
      BroadcastOp broadcast(call->args, call->annotations);
      auto it = buffers_.find(broadcast->dst->data.get());
      if (it != buffers_.end() && !it->second.writer.defined() &&
          it->second.allocated.same_as(broadcast->dst) &&
          IsFullBroadcast(broadcast)) {
        it->second.writer = broadcast;
        // The destination is the only non-scalar use we permit.
        for (size_t i = 0; i < call->args.size(); ++i) {
          if (i != 1)
            VisitArgument(call->args[i]);
        }
        return;
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  static bool IsFullBroadcast(const BroadcastOp &broadcast) {
    if (broadcast->direction != 0 ||
        broadcast->src_range.size() != broadcast->dst_range.size() ||
        broadcast->dst_range.size() != broadcast->dst->shape.size()) {
      return false;
    }
    int64_t remaining = broadcast->size->value;
    for (size_t i = 0; i < broadcast->dst_range.size(); ++i) {
      const Range &dst = broadcast->dst_range[i];
      const auto *extent = dst->extent.as<IntImmNode>();
      if (!extent || extent->value <= 0 || !is_zero(dst->min) ||
          !StructuralEqual()(dst->extent, broadcast->dst->shape[i]) ||
          !StructuralEqual()(dst->extent, broadcast->src_range[i]->extent)) {
        return false;
      }
      // -1 means the whole source. Check an explicit count without
      // multiplying user-provided dimensions into a potentially large size.
      if (remaining != -1) {
        if (remaining <= 0 || remaining % extent->value != 0)
          return false;
        remaining /= extent->value;
      }
    }
    return remaining == -1 || remaining == 1;
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    buffers_.erase(op->buffer->data.get());
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const VarNode *op) final {
    if (op->dtype.is_handle())
      buffers_.erase(op);
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    if (!Lookup(op->buffer) || !op->dtype.is_scalar()) {
      buffers_.erase(op->buffer->data.get());
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  void VisitArgument(const PrimExpr &arg) {
    // A tile operand can be a BufferLoad even when it denotes a write.
    if (const auto *load = arg.as<BufferLoadNode>()) {
      buffers_.erase(load->buffer->data.get());
    }
    VisitExpr(arg);
  }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::ret()) ||
        op->op.same_as(builtin::thread_return()) ||
        op->op.same_as(builtin::break_loop()) ||
        op->op.same_as(builtin::continue_loop())) {
      // Lexical order alone cannot prove participation across early exits.
      has_early_exit_ = true;
    }
    for (const PrimExpr &arg : op->args)
      VisitArgument(arg);
  }

  Stmt body_;
  bool has_early_exit_ = false;
  bool unconditional_ = true;
  std::unordered_map<const VarNode *, Control> buffers_;
};

class ValidateCommPutMutator : public StmtExprMutator {
public:
  static PrimFunc Run(PrimFunc func) {
    auto target = func->GetAttr<Target>(tvm::attr::kTarget);
    if (!target.defined() || !TargetIsSunmmio(target.value())) {
      return func;
    }
    ValidateCommPutMutator validator(target.value(), func->body);
    Stmt body = validator.VisitStmt(func->body);
    if (!body.same_as(func->body)) {
      func.CopyOnWrite()->body = std::move(body);
    }
    return func;
  }

private:
  ValidateCommPutMutator(Target target, const Stmt &body) : controls_(body) {
    auto mesh = GetSunmmioMeshConfig(target);
    mesh_nrows_ = mesh.nrow;
    mesh_ncols_ = mesh.ncol;
  }

  struct Route {
    int64_t src;
    int64_t dst;
  };

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key != tir::attr::thread_extent) {
      return StmtExprMutator::VisitStmt_(op);
    }
    IterVar iv = Downcast<IterVar>(op->node);
    if (iv->thread_tag != "blockIdx.x") {
      return StmtExprMutator::VisitStmt_(op);
    }
    Var previous_core = current_core_;
    int64_t previous_extent = core_extent_;
    current_core_ = iv->var;
    const auto *extent = op->value.as<IntImmNode>();
    core_extent_ = extent ? extent->value : -1;
    Stmt result = StmtExprMutator::VisitStmt_(op);
    current_core_ = previous_core;
    core_extent_ = previous_extent;
    return result;
  }

  Stmt VisitStmt_(const IfThenElseNode *op) final {
    PrimExpr condition = VisitExpr(op->condition);
    PrimExpr previous_predicate = execution_predicate_;

    execution_predicate_ =
        analyzer_.Simplify(And(previous_predicate, condition));
    Stmt then_case = VisitStmt(op->then_case);

    Optional<Stmt> else_case;
    if (op->else_case.defined()) {
      execution_predicate_ =
          analyzer_.Simplify(And(previous_predicate, Not(condition)));
      else_case = VisitStmt(op->else_case.value());
    }
    execution_predicate_ = previous_predicate;

    if (condition.same_as(op->condition) && then_case.same_as(op->then_case) &&
        ((!else_case.defined() && !op->else_case.defined()) ||
         (else_case.defined() && op->else_case.defined() &&
          else_case.value().same_as(op->else_case.value())))) {
      return tvm::ffi::GetRef<Stmt>(op);
    }
    return IfThenElse(condition, then_case, else_case, op->span);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    size_t old_size = loop_bounds_.size();
    loop_bounds_.push_back(ResolveLets(op->min));
    loop_bounds_.push_back(ResolveLets(op->extent));
    if (op->step.defined()) {
      loop_bounds_.push_back(ResolveLets(op->step.value()));
    }
    ++control_depth_;
    Stmt result = StmtExprMutator::VisitStmt_(op);
    --control_depth_;
    loop_bounds_.resize(old_size);
    return result;
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    loop_bounds_.push_back(ResolveLets(op->condition));
    ++control_depth_;
    Stmt result = StmtExprMutator::VisitStmt_(op);
    --control_depth_;
    loop_bounds_.pop_back();
    return result;
  }

  Stmt VisitStmt_(const LetStmtNode *op) final {
    // Route proofs substitute scalar values, not buffer data handles.
    if (op->var.dtype().is_handle())
      return StmtExprMutator::VisitStmt_(op);
    PrimExpr value = VisitExpr(op->value);
    let_bindings_.emplace(op->var.get(), ResolveLets(value));
    Stmt body = VisitStmt(op->body);
    let_bindings_.erase(op->var.get());
    if (value.same_as(op->value) && body.same_as(op->body)) {
      return tvm::ffi::GetRef<Stmt>(op);
    }
    return LetStmt(op->var, value, body, op->span);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    PrimExpr visited = StmtExprMutator::VisitExpr_(op);
    const auto *call = visited.as<CallNode>();
    ICHECK(call);
    if (!call->op.same_as(PutOp::Get()) ||
        call->annotations.count(kCommDistLocalRouteAttr)) {
      return visited;
    }
    ICHECK_EQ(call->args.size(), 5U);
    ICHECK(current_core_.defined() && core_extent_ > 0 &&
           core_extent_ <= mesh_nrows_ * mesh_ncols_)
        << "T.comm.put requires a constant blockIdx.x extent within "
           "the Sunmmio mesh";
    ICHECK_LE(core_extent_, 64) << "T.comm.put supports at most 64 cores";

    PrimExpr src_core = analyzer_.Simplify(ResolveLets(call->args[3]));
    PrimExpr dst_core = analyzer_.Simplify(ResolveLets(call->args[4]));
    const auto *src_imm = src_core.as<IntImmNode>();
    const auto *dst_imm = dst_core.as<IntImmNode>();
    if (src_imm && dst_imm) {
      int64_t src = src_imm->value;
      int64_t dst = dst_imm->value;
      ValidateCore(src, "src_core");
      ValidateCore(dst, "dst_core");
      if (src / mesh_ncols_ == dst / mesh_ncols_) {
        ValidateStaticLine(/*direction=*/0, src / mesh_ncols_);
      } else {
        ValidateStaticLine(/*direction=*/1, src % mesh_ncols_);
        if (src % mesh_ncols_ != dst % mesh_ncols_) {
          ValidateStaticLine(/*direction=*/0, dst / mesh_ncols_);
        }
      }
      if (src_core.same_as(call->args[3]) && dst_core.same_as(call->args[4])) {
        return visited;
      }
      Array<PrimExpr> args = call->args;
      args.Set(3, src_core);
      args.Set(4, dst_core);
      return Call(call->dtype, call->op, args, call->annotations, call->span);
    }
    ICHECK_EQ(control_depth_, 0)
        << "Dynamic T.comm.put requires uniform control flow";

    std::vector<Route> routes;
    routes.reserve(core_extent_);
    int direction = -1;
    for (int64_t cid = 0; cid < core_extent_; ++cid) {
      int64_t src = Resolve(call->args[3], cid, "src_core");
      int64_t dst = Resolve(call->args[4], cid, "dst_core");
      ICHECK_GE(src, 0) << "T.comm.put src_core is out of range at cid=" << cid;
      ICHECK_GE(dst, 0) << "T.comm.put dst_core is out of range at cid=" << cid;
      ICHECK_LT(src, core_extent_)
          << "T.comm.put src_core is not an active core at cid=" << cid;
      ICHECK_LT(dst, core_extent_)
          << "T.comm.put dst_core is not an active core at cid=" << cid;
      ICHECK_NE(src, dst) << "T.comm.put requires distinct cores at cid="
                          << cid;
      int route_direction = -1;
      if (src / mesh_ncols_ == dst / mesh_ncols_) {
        route_direction = 0;
      } else if (src % mesh_ncols_ == dst % mesh_ncols_) {
        route_direction = 1;
      }
      ICHECK_GE(route_direction, 0)
          << "Dynamic T.comm.put requires two hops at cid=" << cid << ": "
          << src << " -> " << dst;
      if (direction < 0) {
        direction = route_direction;
      }
      ICHECK_EQ(direction, route_direction)
          << "Dynamic T.comm.put requires one uniform row/column direction";
      routes.push_back({src, dst});
    }

    std::vector<bool> active;
    active.reserve(core_extent_);
    for (int64_t cid = 0; cid < core_extent_; ++cid) {
      active.push_back(
          Resolve(execution_predicate_, cid, "execution predicate") != 0);
    }

    // A dynamic put schedule is a one-hop permutation on each physical line.
    std::vector<int64_t> sender_for_target(core_extent_, -1);
    for (int64_t cid = 0; cid < core_extent_; ++cid) {
      const Route &route = routes[cid];
      ICHECK_EQ(route.src, cid)
          << "Dynamic T.comm.put without a sender guard requires src_core "
             "to equal cid; got src_core="
          << route.src << " at cid=" << cid;
      ICHECK_EQ(sender_for_target[route.dst], -1)
          << "Dynamic T.comm.put has multiple senders for dst_core="
          << route.dst;
      sender_for_target[route.dst] = cid;
    }
    for (int64_t target = 0; target < core_extent_; ++target) {
      ICHECK_NE(sender_for_target[target], -1)
          << "Dynamic T.comm.put has no sender for dst_core=" << target;
    }

    int64_t line_count = direction == 0 ? mesh_nrows_ : mesh_ncols_;
    int64_t line_size = GetLineSize(direction);
    std::vector<int64_t> barrier_masks(core_extent_, 0);
    for (int64_t line = 0; line < line_count; ++line) {
      int64_t first = CoreOnLine(direction, line, 0);
      if (first >= core_extent_) {
        continue;
      }
      CheckLineWithinExtent(direction, line);
      uint64_t mask = 0;
      for (int64_t position = 0; position < line_size; ++position) {
        int64_t core = CoreOnLine(direction, line, position);
        ICHECK_EQ(active[core], active[first])
            << "Dynamic T.comm.put execution predicate must be uniform across "
               "each communication line; mismatch on "
            << (direction == 0 ? "row " : "column ") << line;
        mask |= uint64_t{1} << core;
      }
      for (int64_t position = 0; position < line_size; ++position) {
        barrier_masks[CoreOnLine(direction, line, position)] =
            static_cast<int64_t>(mask);
      }
    }

    std::vector<int64_t> recv_masks(core_extent_, 0);
    for (int64_t target = 0; target < core_extent_; ++target) {
      int64_t sender = sender_for_target[target];
      int64_t sender_local =
          direction == 0 ? sender % mesh_ncols_ : sender / mesh_ncols_;
      recv_masks[target] = static_cast<int64_t>(uint64_t{1} << sender_local);
    }

    Map<String, ObjectRef> annotations = call->annotations;
    annotations.Set(kCommPutDirectionAttr,
                    IntImm(DataType::Int(32), direction));
    annotations.Set(kCommBarrierMaskAttr, MakePerCoreValue(barrier_masks));
    annotations.Set(kCommPutRecvMaskAttr, MakePerCoreValue(recv_masks));
    return Call(call->dtype, call->op, call->args, annotations, call->span);
  }

  PrimExpr MakePerCoreValue(const std::vector<int64_t> &values) {
    ICHECK(!values.empty());
    // Barrier lowering enumerates the distinct physical-line masks.
    PrimExpr result = IntImm(DataType::Int(64), values.back());
    for (int64_t cid = static_cast<int64_t>(values.size()) - 2; cid >= 0;
         --cid) {
      result = Select(current_core_ == IntImm(current_core_.dtype(), cid),
                      IntImm(DataType::Int(64), values[cid]), result);
    }
    return analyzer_.Simplify(result);
  }

  PrimExpr ResolveLets(const PrimExpr &expr) {
    Map<Var, PrimExpr> replacements;
    for (const auto &[var, bound] : let_bindings_) {
      replacements.Set(tvm::ffi::GetRef<Var>(var), bound);
    }
    return Substitute(expr, replacements);
  }

  PrimExpr AtCore(const PrimExpr &expr, int64_t core) {
    return analyzer_.Simplify(Substitute(
        expr, {{current_core_, IntImm(current_core_.dtype(), core)}}));
  }

  int64_t Resolve(const PrimExpr &expr, int64_t cid, const char *name) {
    PrimExpr value = AtCore(ResolveLets(expr), cid);
    const auto *imm = value.as<IntImmNode>();
    ICHECK(imm) << "Dynamic T.comm.put " << name
                << " must depend only on cid and compile-time constants; "
                   "cannot resolve at cid="
                << cid << ": " << value;
    return imm->value;
  }

  void ValidateCore(int64_t core, const char *name) const {
    ICHECK(core >= 0 && core < core_extent_)
        << "T.comm.put " << name << " is not an active core: " << core;
  }

  int64_t GetLineSize(int direction) const {
    return direction == 0 ? mesh_ncols_ : mesh_nrows_;
  }

  int64_t CoreOnLine(int direction, int64_t line, int64_t position) const {
    return direction == 0 ? line * mesh_ncols_ + position
                          : position * mesh_ncols_ + line;
  }

  void CheckLineWithinExtent(int direction, int64_t line) const {
    ICHECK_LT(CoreOnLine(direction, line, GetLineSize(direction) - 1),
              core_extent_)
        << "T.comm.put requires every core in its communication line";
  }

  // Build proof-only expressions. Never substitute a load in executable TIR:
  // the actual broadcast and the wait before its first read must survive.
  class RowUniformLoads : public ExprMutator {
  public:
    RowUniformLoads(ValidateCommPutMutator *validator, int64_t row)
        : validator_(validator), row_(row) {}

  private:
    PrimExpr VisitExpr_(const BufferLoadNode *op) final {
      const auto *broadcast = validator_->controls_.Lookup(op->buffer);
      if (!broadcast || op->predicate.defined() ||
          op->indices.size() != op->buffer->shape.size() ||
          !SameField(op, validator_->ResolveLets(broadcast->src_core))) {
        return tvm::ffi::GetRef<PrimExpr>(op);
      }
      return Var("row_uniform", op->dtype);
    }

    bool SameField(const BufferLoadNode *op, const PrimExpr &source) {
      const int64_t first = row_ * validator_->mesh_ncols_;
      auto constant = [&](const PrimExpr &expr, int64_t low, int64_t high) {
        if (SideEffect(expr) > CallEffectKind::kPure)
          return false;
        int64_t value = -1;
        for (int64_t i = 0; i < validator_->mesh_ncols_; ++i) {
          PrimExpr local = validator_->AtCore(expr, first + i);
          const auto *imm = local.as<IntImmNode>();
          if (!imm || imm->value < low || imm->value >= high ||
              (i && imm->value != value)) {
            return false;
          }
          value = imm->value;
        }
        return true;
      };
      if (!constant(source, first, first + validator_->mesh_ncols_)) {
        return false;
      }
      for (size_t i = 0; i < op->indices.size(); ++i) {
        const auto *size = op->buffer->shape[i].as<IntImmNode>();
        if (!size || !constant(op->indices[i], 0, size->value))
          return false;
      }
      return true;
    }

    ValidateCommPutMutator *validator_;
    int64_t row_;
  };

  void ValidateStaticLine(int direction, int64_t line) {
    CheckLineWithinExtent(direction, line);
    int64_t first = CoreOnLine(direction, line, 0);
    auto check_uniform = [&](PrimExpr expr, const char *description) {
      auto report = [&] {
        return std::string("Static T.comm.put ") + description +
               " must be uniform across each communication line; mismatch on " +
               (direction == 0 ? "row " : "column ") + std::to_string(line);
      };
      if (direction == 0 && SideEffect(expr) == CallEffectKind::kReadState) {
        controls_.Analyze();
        expr = RowUniformLoads(this, line)(expr);
      }
      ICHECK(SideEffect(expr) <= CallEffectKind::kPure) << report();
      PrimExpr reference = AtCore(expr, first);
      for (int64_t position = 1; position < GetLineSize(direction);
           ++position) {
        PrimExpr other = AtCore(expr, CoreOnLine(direction, line, position));
        ICHECK(StructuralEqual()(reference, other) ||
               analyzer_.CanProveEqual(reference, other))
            << report();
      }
    };
    check_uniform(ResolveLets(execution_predicate_), "execution predicate");
    for (const PrimExpr &bound : loop_bounds_) {
      check_uniform(bound, "loop bounds and conditions");
    }
  }

  BroadcastControls controls_;
  arith::Analyzer analyzer_;
  Var current_core_;
  int64_t core_extent_ = -1;
  int64_t mesh_nrows_ = 0;
  int64_t mesh_ncols_ = 0;
  int control_depth_ = 0;
  PrimExpr execution_predicate_ = Bool(true);
  std::vector<PrimExpr> loop_bounds_;
  std::unordered_map<const VarNode *, PrimExpr> let_bindings_;
};

} // namespace

tvm::transform::Pass ValidateDynamicCommPutRoutes() {
  auto pass_func = [](PrimFunc func, const IRModule &,
                      const PassContext &) -> PrimFunc {
    return ValidateCommPutMutator::Run(std::move(func));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.ValidateDynamicCommPutRoutes",
                            {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.transform.ValidateDynamicCommPutRoutes",
                        ValidateDynamicCommPutRoutes);
}

} // namespace tl
} // namespace tvm
