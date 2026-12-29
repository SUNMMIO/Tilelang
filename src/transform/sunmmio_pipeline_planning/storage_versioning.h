/*!
 * \file storage_versioning.h
 * \brief Ownership of executable accesses to SunMMIO pipeline storage.
 */
#ifndef TVM_TL_TRANSFORM_SUNMMIO_PIPELINE_STORAGE_VERSIONING_H_
#define TVM_TL_TRANSFORM_SUNMMIO_PIPELINE_STORAGE_VERSIONING_H_

#include "../../op/builtin.h"
#include "../../op/region.h"
#include "../../op/utils.h"
#include "../../target/sunmmio_utils.h"
#include "../common/mx_view.h"
#include "../common/sunmmio_pipeline_utils.h"

#include <algorithm>
#include <set>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <tvm/tir/builtin.h>
#include <tvm/tir/stmt_functor.h>

namespace tvm::tl {
using namespace tir;

using PipelineStorageRoots = std::unordered_set<const VarNode *>;
using PipelineBufferRemaps = std::unordered_map<const ForNode *, Array<Buffer>>;

// This is the subset of command bodies peeled the same way by both planners
// and injectors. Expressions in the wrappers are not scheduled commands.
inline const SeqStmtNode *VersionedPipelineCommands(const ForNode *loop) {
  if (loop->kind != ForKind::kSerial ||
      (loop->step && !is_one(loop->step.value()))) {
    return nullptr;
  }
  Stmt body = loop->body;
  if (const auto *block = body.as<BlockRealizeNode>()) {
    body = block->block->body;
  }
  while (true) {
    if (const auto *let = body.as<LetStmtNode>()) {
      body = let->body;
    } else if (const auto *branch = body.as<IfThenElseNode>();
               branch && !branch->else_case.defined()) {
      body = branch->then_case;
    } else {
      return body.as<SeqStmtNode>();
    }
  }
}

class PipelineStorageVersioning : private StmtExprVisitor {
public:
  explicit PipelineStorageVersioning(const PrimFunc &func, bool ilp,
                                     bool planned = false)
      : ilp_(ilp), planned_(planned) {
    for (const auto &[field, view] : CollectMXViews(func->body)) {
      mx_storage_.insert(field);
      mx_storage_.insert(view.parent->data.get());
    }
    PostOrderVisit(func->body, [&](const ObjectRef &node) {
      if (const auto *block = node.as<BlockNode>()) {
        for (const Buffer &buffer : block->alloc_buffers) {
          if (IsOrdinaryStorage(buffer)) {
            auto [it, inserted] =
                allocations_.emplace(buffer->data.get(), buffer.get());
            if (!inserted && it->second != buffer.get()) {
              it->second = nullptr;
            }
          }
        }
        for (const MatchBufferRegion &match : block->match_buffers) {
          AddAlias(match->buffer->data, match->source->buffer->data);
        }
      } else if (const auto *allocate = node.as<AllocateNode>()) {
        const auto *pointer =
            allocate->buffer_var->type_annotation.as<PointerTypeNode>();
        if (pointer && IsSramScope(pointer->storage_scope) &&
            allocate->dtype.code() < DataType::kCustomBegin &&
            !mx_storage_.count(allocate->buffer_var.get())) {
          // The injectors remap Block allocations. A raw allocation still
          // participates in ownership and alias analysis, but stays
          // single-slot.
          allocations_[allocate->buffer_var.get()] = nullptr;
        }
      } else if (const auto *let = node.as<LetStmtNode>()) {
        if (let->var.dtype().is_handle() &&
            !mx_storage_.count(let->var.get())) {
          if (const auto *var = let->value.as<VarNode>()) {
            AddAlias(let->var, ffi::GetRef<Var>(var));
          } else if (const auto *call = let->value.as<CallNode>()) {
            if (call->op.same_as(builtin::address_of()) &&
                !call->args.empty()) {
              if (const auto *load = call->args[0].as<BufferLoadNode>()) {
                AddAlias(let->var, load->buffer->data);
              }
            } else if (call->op.same_as(builtin::tvm_access_ptr()) &&
                       call->args.size() > 1) {
              if (const auto *var = call->args[1].as<VarNode>()) {
                AddAlias(let->var, ffi::GetRef<Var>(var));
              }
            }
          }
        }
      }
    });
    VisitStmt(func->body);
    // Keep root identity separate from Buffer identity. The version rewriters
    // currently rebuild one Buffer descriptor per allocation.
    for (const auto &[data, use] : uses_) {
      auto allocation = allocations_.find(data);
      if (!use.owner || use.unsafe || allocation == allocations_.end() ||
          allocation->second != use.buffer) {
        fixed_.insert(data);
      }
    }
  }

  bool IsOrdinaryRsram(const Buffer &buffer) const {
    return buffer.scope() == kSunmmioScopeRSRAM && IsOrdinaryStorage(buffer);
  }

  const PipelineStorageRoots &FixedStorage() const { return fixed_; }

  bool HasUnsupportedAlias(const ForNode *loop) const {
    return unsupported_alias_loops_.count(loop) != 0;
  }

  std::optional<std::string>
  Validate(const PipelineBufferRemaps &remaps) const {
    for (const auto &[loop, buffers] : remaps) {
      for (const Buffer &buffer : buffers) {
        // ILP also remaps resident inputs, initialized in both banks before
        // the loop. Their accesses do not select an iteration version.
        if (!IsOrdinaryStorage(buffer) ||
            (ilp_ && !IsOrdinaryRsram(buffer) &&
             !ListsBuffer(loop, "versioned_buffers", buffer))) {
          continue;
        }
        const auto *data = buffer->data.get();
        auto it = uses_.find(data);
        if (it == uses_.end() || fixed_.count(data) ||
            it->second.owner != loop || it->second.buffer != buffer.get() ||
            HasUnsupportedAlias(loop) ||
            !ScheduleContains(loop, it->second.commands) ||
            !ListsBuffer(loop, "used_buffers", buffer)) {
          return "cannot establish the command and iteration for versioned "
                 "SRAM buffer " +
                 std::string(buffer->name);
        }
      }
    }
    return std::nullopt;
  }

private:
  // Only accesses owned by the same pipeline get a physical version.
  // An external reader would otherwise see the default ping slot, regardless
  // of the last writer. Keep such panels on their original bank and include
  // their hazards in the planners' single-slot dependencies.
  static bool IsSramScope(const String &scope) {
    return scope == kSunmmioScopeRSRAM || scope == kSunmmioScopeASRAM ||
           scope == kSunmmioScopeWSRAM;
  }

  bool IsOrdinaryStorage(const Buffer &buffer) const {
    return IsSramScope(buffer.scope()) &&
           buffer->dtype.code() < DataType::kCustomBegin &&
           !mx_storage_.count(buffer->data.get());
  }

  struct StorageUse {
    const ForNode *owner{nullptr};
    const BufferNode *buffer{nullptr};
    bool unsafe{false};
    std::set<int> commands;
  };

  void AddAlias(const Var &alias, const Var &source) {
    if (!alias.same_as(source)) {
      aliases_[alias.get()].insert(source.get());
    }
  }

  // A view may itself refer to another view. Keep all known roots when a raw
  // handle has multiple bindings; none of those allocations can be versioned.
  PipelineStorageRoots ResolveRoots(const VarNode *data) const {
    PipelineStorageRoots visited;
    PipelineStorageRoots roots;
    std::vector<const VarNode *> queue{data};
    while (!queue.empty()) {
      const auto *current = queue.back();
      queue.pop_back();
      if (!visited.insert(current).second) {
        continue;
      }
      auto it = aliases_.find(current);
      if (it == aliases_.end()) {
        roots.insert(current);
      } else {
        queue.insert(queue.end(), it->second.begin(), it->second.end());
      }
    }
    if (roots.empty()) {
      roots.insert(data);
    }
    return roots;
  }

  bool IsPipeline(const ForNode *loop) const {
    if (planned_) {
      return loop->annotations.count("iterations") ||
             loop->annotations.count("tl.sunmmio.pipeline.requested");
    }
    auto stages = loop->annotations.Get("num_stages");
    return stages && Downcast<IntImm>(stages.value())->value > 0;
  }

  void VisitStmt_(const ForNode *op) final {
    // The header executes in the enclosing context, before this loop runs.
    VisitExpr(op->min);
    VisitExpr(op->extent);
    if (op->step) {
      VisitExpr(op->step.value());
    }
    if (!IsPipeline(op)) {
      VisitStmt(op->body);
      return;
    }

    const auto *parent_loop = loop_;
    const auto *parent_commands = commands_;
    int parent_command = command_;
    loop_ = op;
    commands_ = parent_loop ? nullptr : VersionedPipelineCommands(op);
    command_ = -1;
    VisitStmt(op->body);
    loop_ = parent_loop;
    commands_ = parent_commands;
    command_ = parent_command;
  }

  void VisitStmt_(const SeqStmtNode *op) final {
    if (op != commands_ || command_ >= 0) {
      StmtExprVisitor::VisitStmt_(op);
      return;
    }
    for (int i = 0; i < static_cast<int>(op->seq.size()); ++i) {
      command_ = i;
      VisitStmt(op->seq[i]);
    }
    command_ = -1;
  }

  void VisitStmt_(const BlockNode *op) final {
    // Read/write annotations describe the body. Only its executable
    // expressions supply storage uses.
    for (const Buffer &buffer : op->alloc_buffers) {
      VisitBufferShape(buffer);
    }
    for (const MatchBufferRegion &match : op->match_buffers) {
      VisitBufferShape(match->buffer);
      for (const Range &range : match->source->region) {
        VisitExpr(range->min);
        VisitExpr(range->extent);
      }
    }
    if (op->init) {
      VisitStmt(op->init.value());
    }
    VisitStmt(op->body);
  }

  void VisitStmt_(const DeclBufferNode *op) final {
    VisitBufferShape(op->buffer);
    VisitStmt(op->body);
  }

  void VisitBinding(const Var &var, const PrimExpr &value) {
    bool parent_opaque = opaque_;
    opaque_ |= var.dtype().is_handle() && !mx_storage_.count(var.get());
    VisitExpr(value);
    opaque_ = parent_opaque;
  }

  void VisitStmt_(const LetStmtNode *op) final {
    VisitBinding(op->var, op->value);
    VisitStmt(op->body);
  }

  void VisitExpr_(const LetNode *op) final {
    VisitBinding(op->var, op->value);
    VisitExpr(op->body);
  }

  void VisitBufferShape(const Buffer &buffer) {
    bool parent_opaque = opaque_;
    opaque_ = true;
    for (const PrimExpr &extent : buffer->shape) {
      VisitExpr(extent);
    }
    for (const PrimExpr &stride : buffer->strides) {
      VisitExpr(stride);
    }
    VisitExpr(buffer->elem_offset);
    opaque_ = parent_opaque;
  }

  void VisitStmt_(const BufferStoreNode *op) final {
    Record(op->buffer, op->indices);
    StmtExprVisitor::VisitStmt_(op);
    if (op->predicate) {
      VisitExpr(op->predicate.value());
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    Record(op->buffer, op->indices);
    StmtExprVisitor::VisitExpr_(op);
    if (op->predicate) {
      VisitExpr(op->predicate.value());
    }
  }

  void VisitExpr_(const CallNode *op) final {
    // The ILP injector adds a slot dimension to versioned storage, but
    // transpose requires both operands to remain rank two.
    if (ilp_ && op->op.same_as(sunmmio_transpose())) {
      for (int i : {0, 1}) {
        fixed_.insert(NormalizeToBufferRegion(op->args[i])->buffer->data.get());
      }
    }
    bool parent_opaque = opaque_;
    if (op->op.same_as(builtin::address_of()) ||
        op->op.same_as(builtin::tvm_access_ptr()) ||
        op->op.same_as(tl::access_ptr()) || !op->op.as<OpNode>() ||
        op->op.same_as(builtin::call_extern()) ||
        op->op.same_as(builtin::call_pure_extern()) ||
        op->op.same_as(builtin::tvm_call_packed()) ||
        op->op.same_as(builtin::tvm_call_packed_lowered())) {
      opaque_ = true;
    }
    // A region's BufferLoad is a carrier for the referenced storage. This
    // walker records uses, so it also visits the carrier and all its bounds.
    StmtExprVisitor::VisitExpr_(op);
    opaque_ = parent_opaque;
  }

  void VisitExpr(const PrimExpr &expr) final {
    if (const auto *region = expr.as<BufferRegionNode>()) {
      Array<PrimExpr> minima;
      for (const Range &range : region->region) {
        minima.push_back(range->min);
        VisitExpr(range->min);
        VisitExpr(range->extent);
      }
      Record(region->buffer, minima);
      return;
    }
    StmtExprVisitor::VisitExpr(expr);
  }

  void VisitExpr_(const VarNode *op) final {
    if (!op->dtype.is_handle()) {
      return;
    }
    for (const auto *root : ResolveRoots(op)) {
      if (allocations_.count(root)) {
        uses_[root].unsafe = true;
        if (loop_ && command_ >= 0 && root != op) {
          unsupported_alias_loops_.insert(loop_);
        }
      }
    }
  }

  void Record(const Buffer &buffer, const Array<PrimExpr> &indices) {
    const auto *data = buffer->data.get();
    for (const auto *root : ResolveRoots(data)) {
      if (!allocations_.count(root) && !IsOrdinaryStorage(buffer)) {
        continue;
      }
      auto &entry = uses_[root];
      if (entry.buffer && entry.buffer != buffer.get()) {
        entry.unsafe = true;
      }
      entry.buffer = buffer.get();
      if (root != data && allocations_.count(root) && loop_ && command_ >= 0) {
        // Existing dependency and sync collection cannot equate different
        // handles. Keep the original order for this alias form.
        unsupported_alias_loops_.insert(loop_);
      }
      if (command_ < 0 || opaque_ || root != data ||
          (entry.owner && entry.owner != loop_)) {
        entry.unsafe = true;
      } else {
        entry.owner = loop_;
        entry.commands.insert(command_);
        std::optional<int> access_offset;
        for (const PrimExpr &index : indices) {
          PrimExpr minimum = index;
          if (const auto *ramp = index.as<RampNode>()) {
            minimum = ramp->base;
          }
          if (!UsesVar(minimum, [&](const VarNode *var) {
                return var == loop_->loop_var.get();
              })) {
            continue;
          }
          auto offset = TryDetectPipelineIterOffsetFromExpr(
              minimum, loop_->loop_var, &analyzer_);
          if (!offset || (!ilp_ && *offset != 0) ||
              (access_offset && access_offset != offset)) {
            entry.unsafe = true;
            break;
          }
          access_offset = offset;
        }
      }
    }
  }

  static bool ListsBuffer(const ForNode *loop, const char *key,
                          const Buffer &buffer) {
    auto used = loop->annotations.Get(key);
    if (!used) {
      return false;
    }
    auto buffers = Downcast<Array<Buffer>>(used.value());
    return std::any_of(buffers.begin(), buffers.end(), [&](const Buffer &item) {
      return item.same_as(buffer);
    });
  }

  static bool ScheduleContains(const ForNode *loop,
                               const std::set<int> &commands) {
    auto *seq = VersionedPipelineCommands(loop);
    if (!seq || !loop->annotations.count("used_buffers") ||
        !loop->annotations.count("iterations") ||
        !loop->annotations.count("prologue_orders") ||
        !loop->annotations.count("body_orders")) {
      return false;
    }
    std::set<int> scheduled;
    auto record = [&](const Array<String> &orders) {
      for (const String &order : orders) {
        std::string name(order);
        if (name.find('-') == std::string::npos) {
          return false;
        }
        int id = name2id(name);
        if (id < 0 || id >= static_cast<int>(seq->seq.size()) ||
            name2iter(name) < 0) {
          return false;
        }
        scheduled.insert(id);
      }
      return true;
    };
    for (const char *key :
         {"prologue_orders", "body_orders", "epilogue_orders"}) {
      if (auto orders = loop->annotations.Get(key)) {
        if (!record(Downcast<Array<String>>(orders.value()))) {
          return false;
        }
      }
    }
    if (auto dynamic = loop->annotations.Get("dynamic_epilogue_orders")) {
      for (const auto &[_, orders] :
           Downcast<Map<Integer, Array<String>>>(dynamic.value())) {
        if (!record(orders)) {
          return false;
        }
      }
    }
    return std::includes(scheduled.begin(), scheduled.end(), commands.begin(),
                         commands.end());
  }

  PipelineStorageRoots mx_storage_;
  std::unordered_map<const VarNode *, const BufferNode *> allocations_;
  PipelineStorageRoots fixed_;
  std::unordered_map<const VarNode *, PipelineStorageRoots> aliases_;
  std::unordered_map<const VarNode *, StorageUse> uses_;
  std::unordered_set<const ForNode *> unsupported_alias_loops_;
  const ForNode *loop_{nullptr};
  const SeqStmtNode *commands_{nullptr};
  int command_{-1};
  bool opaque_{false};
  bool ilp_;
  bool planned_;
  arith::Analyzer analyzer_;
};

// The global layout rewrite adds an axis before commands are expanded. A
// private marker makes an unfinished executable slot distinguishable from a
// correctly selected slot zero.
class PendingPipelineSlotFinder : private StmtExprVisitor {
public:
  static bool Exists(const Stmt &body, const Var &marker) {
    PendingPipelineSlotFinder visitor(marker);
    visitor.VisitStmt(body);
    return visitor.found_;
  }

private:
  explicit PendingPipelineSlotFinder(const Var &marker)
      : marker_(marker.get()) {}
  void VisitExpr_(const VarNode *var) final { found_ |= var == marker_; }
  void VisitExpr_(const BufferLoadNode *op) final {
    StmtExprVisitor::VisitExpr_(op);
    if (op->predicate) {
      VisitExpr(op->predicate.value());
    }
  }
  void VisitStmt_(const BufferStoreNode *op) final {
    StmtExprVisitor::VisitStmt_(op);
    if (op->predicate) {
      VisitExpr(op->predicate.value());
    }
  }
  const VarNode *marker_;
  bool found_{false};
};

class ResolveSequentialPipelineSlot : private StmtExprMutator {
public:
  static Stmt Substitute(const Stmt &body, const Var &marker) {
    ResolveSequentialPipelineSlot rewriter(marker);
    return rewriter.VisitStmt(body);
  }

private:
  explicit ResolveSequentialPipelineSlot(const Var &marker)
      : marker_(marker.get()) {}
  PrimExpr VisitExpr_(const VarNode *var) final {
    if (var == marker_) {
      return Integer(0);
    }
    return ffi::GetRef<Var>(var);
  }
  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto load = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    if (load->predicate) {
      PrimExpr predicate = VisitExpr(load->predicate.value());
      load.CopyOnWrite()->predicate = predicate;
    }
    return load;
  }
  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto store = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    if (store->predicate) {
      PrimExpr predicate = VisitExpr(store->predicate.value());
      store.CopyOnWrite()->predicate = predicate;
    }
    return store;
  }
  const VarNode *marker_;
};

} // namespace tvm::tl

#endif // TVM_TL_TRANSFORM_SUNMMIO_PIPELINE_STORAGE_VERSIONING_H_
