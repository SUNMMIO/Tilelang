/*!
 * \file scalar_pipeline.h
 * \brief Shared admission and storage dependencies for SunMMIO scalar commands.
 */
#ifndef TVM_TL_TRANSFORM_SUNMMIO_PIPELINE_PLANNING_SCALAR_PIPELINE_H_
#define TVM_TL_TRANSFORM_SUNMMIO_PIPELINE_PLANNING_SCALAR_PIPELINE_H_

#include "../../op/builtin.h"
#include "../../target/sunmmio/hardware_types.h"
#include "../../target/sunmmio_utils.h"
#include "../common/attr.h"
#include "storage_versioning.h"

#include <tvm/tir/analysis.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/stmt_functor.h>

#include <algorithm>
#include <map>
#include <set>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tvm {
namespace tl {

using namespace tir;

inline Stmt GetPipelineCommandBody(Stmt body) {
  while (true) {
    if (const auto *block = body.as<BlockRealizeNode>()) {
      body = block->block->body;
    } else if (const auto *let = body.as<LetStmtNode>()) {
      body = let->body;
    } else if (const auto *branch = body.as<IfThenElseNode>();
               branch && !branch->else_case.defined()) {
      body = branch->then_case;
    } else {
      return body;
    }
  }
}

struct ScalarPipelineLoop {
  Stmt body;
  const char *error{nullptr};
  bool single_command{false};
};

class ScalarPipelineAnalysis {
public:
  template <typename CollectWrites>
  ScalarPipelineAnalysis(const PrimFunc &func, CollectWrites collect_writes) {
    std::vector<const ForNode *> pipeline_loops;
    PostOrderVisit(func->body, [&](const ObjectRef &node) {
      if (const auto *block = node.as<BlockNode>()) {
        for (const Buffer &buffer : block->alloc_buffers) {
          if (buffer.scope() == kSunmmioScopeRSRAM) {
            local_storage_.insert(buffer->data.get());
          }
        }
        for (const MatchBufferRegion &match : block->match_buffers) {
          ambiguous_storage_.insert(match->buffer->data.get());
          ambiguous_storage_.insert(match->source->buffer->data.get());
        }
      } else if (const auto *loop = node.as<ForNode>()) {
        loop_vars_.insert(loop->loop_var.get());
        if (auto stages = loop->annotations.Get("num_stages");
            stages && Downcast<IntImm>(stages.value())->value > 0) {
          pipeline_loops.push_back(loop);
        }
      } else if (const auto *var = node.as<VarNode>();
                 var && var->dtype.is_handle()) {
        // Raw uses of allocation handles can introduce aliases that Buffer
        // regions do not describe.
        ambiguous_storage_.insert(var);
      } else if (const auto *call = node.as<CallNode>();
                 call && IsPointerAccess(*call)) {
        PostOrderVisit(ffi::GetRef<PrimExpr>(call), [&](const ObjectRef &arg) {
          if (const auto *load = arg.as<BufferLoadNode>()) {
            ambiguous_storage_.insert(load->buffer->data.get());
          }
        });
      }
    });
    if (pipeline_loops.empty()) {
      return;
    }

    ScalarStorageCollector(this)(func->body);

    std::for_each(
        pipeline_loops.begin(), pipeline_loops.end(), [&](const ForNode *loop) {
          Stmt commands = GetPipelineCommandBody(loop->body);
          const auto *seq = commands.as<SeqStmtNode>();
          if (!seq) {
            if (IsSingleCommand(commands)) {
              ScalarPipelineLoop &info = loops_[loop];
              info.single_command = true;
              PostOrderVisit(
                  ffi::GetRef<For>(loop), [&](const ObjectRef &access) {
                    const BufferNode *buffer = nullptr;
                    if (const auto *load = access.as<BufferLoadNode>()) {
                      buffer = load->buffer.get();
                    } else if (const auto *store =
                                   access.as<BufferStoreNode>()) {
                      buffer = store->buffer.get();
                    }
                    if (buffer) {
                      const auto *data = buffer->data.get();
                      bool is_local = local_storage_.count(data);
                      if (is_local) {
                        fixed_storage_.insert(data);
                      }
                      if ((is_local || commands.as<BufferStoreNode>()) &&
                          ambiguous_storage_.count(data)) {
                        info.error = "scalar_storage_alias";
                      }
                    }
                  });
            }
            return;
          }
          if (std::none_of(seq->seq.begin(), seq->seq.end(),
                           [](const Stmt &stmt) {
                             return stmt.as<BufferStoreNode>();
                           })) {
            return;
          }

          ScalarPipelineLoop &info = loops_[loop];
          bool uses_pointers = false;
          PostOrderVisit(commands, [&](const ObjectRef &node) {
            if (const auto *call = node.as<CallNode>()) {
              uses_pointers |= IsPointerAccess(*call);
            }
          });
          if (uses_pointers) {
            info.error = "scalar_storage_alias";
            return;
          }
          PipelineStorageRoots roots;
          info.body = NormalizeBody(loop->body, collect_writes);
          if (!info.body.defined()) {
            info.error = "scalar_control_flow";
            return;
          }
          Stmt normalized = GetPipelineCommandBody(info.body);
          for (const Stmt &stmt : normalized.as<SeqStmtNode>()->seq) {
            if (const auto *store = stmt.as<BufferStoreNode>();
                store && !CheckStore(*store, &roots)) {
              info.error = "unsupported_scalar_store";
              return;
            }
          }
          fixed_storage_.insert(roots.begin(), roots.end());
        });
  }

  const ScalarPipelineLoop *Find(const ForNode *loop) const {
    auto it = loops_.find(loop);
    return it == loops_.end() ? nullptr : &it->second;
  }

  const PipelineStorageRoots &FixedStorage() const { return fixed_storage_; }

private:
  static bool IsPointerAccess(const CallNode &call) {
    return call.op.same_as(builtin::address_of()) ||
           call.op.same_as(builtin::tvm_access_ptr()) ||
           call.op.same_as(tl::access_ptr());
  }

  // Bare scalar loads and stores keep their existing single-slot policy
  // independently of the allocation ownership check.
  class ScalarStorageCollector : public StmtVisitor {
  public:
    explicit ScalarStorageCollector(ScalarPipelineAnalysis *analysis)
        : analysis_(analysis) {}

  private:
    void VisitStmt_(const ForNode *op) final {
      bool parent_in_tiles = in_tiles_;
      in_tiles_ |= op->annotations.count(tl::attr::tile_scope_entry) != 0;
      StmtVisitor::VisitStmt_(op);
      in_tiles_ = parent_in_tiles;
    }

    void VisitStmt_(const BufferStoreNode *op) final {
      if (in_tiles_ || op->buffer.scope() != kSunmmioScopeRSRAM ||
          !op->buffer->dtype.is_scalar()) {
        return;
      }
      Pin(op->buffer);
      PostOrderVisit(ffi::GetRef<Stmt>(op), [&](const ObjectRef &node) {
        if (const auto *load = node.as<BufferLoadNode>()) {
          Pin(load->buffer);
        }
      });
    }

    void Pin(const Buffer &buffer) {
      if (analysis_->IsPlainStorage(buffer)) {
        analysis_->fixed_storage_.insert(buffer->data.get());
      }
    }

    ScalarPipelineAnalysis *analysis_;
    bool in_tiles_{false};
  };

  static bool IsSingleCommand(const Stmt &stmt) {
    return stmt.as<BufferStoreNode>() || stmt.as<EvaluateNode>() ||
           (stmt.as<ForNode>() &&
            !HardwareMapper::HasNestedHardwareCommands(stmt));
  }

  bool IsPlainStorage(const Buffer &buffer) const {
    const auto *data = buffer->data.get();
    return buffer.scope() == kSunmmioScopeRSRAM && local_storage_.count(data) &&
           !ambiguous_storage_.count(data);
  }

  bool IsDirectIndex(const PrimExpr &index) const {
    bool valid = index.dtype().is_scalar();
    PostOrderVisit(index, [&](const ObjectRef &node) {
      if (const auto *var = node.as<VarNode>()) {
        valid &= loop_vars_.count(var) != 0;
      } else if (const auto *mul = node.as<MulNode>()) {
        valid &= mul->a.as<IntImmNode>() || mul->b.as<IntImmNode>();
      } else if (const auto *div = node.as<FloorDivNode>()) {
        valid &= is_const_int(div->b);
      } else if (const auto *mod = node.as<FloorModNode>()) {
        valid &= is_const_int(mod->b);
      } else {
        valid &= node.as<IntImmNode>() || node.as<AddNode>() ||
                 node.as<SubNode>() || node.as<CastNode>();
      }
    });
    return valid;
  }

  bool CheckValue(const PrimExpr &value, PipelineStorageRoots *roots) const {
    bool valid = value.dtype().is_scalar() &&
                 SideEffect(value) <= CallEffectKind::kReadState;
    PostOrderVisit(value, [&](const ObjectRef &node) {
      if (!valid) {
        return;
      }
      if (const auto *load = node.as<BufferLoadNode>()) {
        DataType dtype = load->dtype;
        valid = (dtype == DataType::BFloat(16) || dtype == DataType::Int(32) ||
                 dtype == DataType::Float(32)) &&
                IsPlainStorage(load->buffer) && !load->predicate.defined() &&
                std::all_of(load->indices.begin(), load->indices.end(),
                            [&](const PrimExpr &index) {
                              return IsDirectIndex(index);
                            });
        roots->insert(load->buffer->data.get());
      } else if (const auto *call = node.as<CallNode>()) {
        valid = call->op.same_as(Op::Get("tir.fabs"));
      } else {
        valid = node.as<VarNode>() || node.as<IntImmNode>() ||
                node.as<FloatImmNode>() || node.as<CastNode>() ||
                node.as<AddNode>() || node.as<SubNode>() ||
                node.as<MulNode>() || node.as<DivNode>() ||
                node.as<FloorDivNode>() || node.as<FloorModNode>() ||
                node.as<MinNode>() || node.as<MaxNode>();
      }
    });
    return valid;
  }

  bool CheckStore(const BufferStoreNode &store,
                  PipelineStorageRoots *roots) const {
    DataType dtype = store.buffer->dtype;
    if (store.predicate.defined() || store.indices.empty() ||
        (dtype != DataType::BFloat(16) && dtype != DataType::Int(32)) ||
        !IsPlainStorage(store.buffer) ||
        !std::all_of(
            store.indices.begin(), store.indices.end(),
            [&](const PrimExpr &index) { return IsDirectIndex(index); })) {
      return false;
    }
    roots->insert(store.buffer->data.get());
    return CheckValue(store.value, roots);
  }

  template <typename CollectWrites>
  Stmt NormalizeBody(const Stmt &stmt,
                     const CollectWrites &collect_writes) const {
    if (const auto *realize = stmt.as<BlockRealizeNode>()) {
      if (!is_one(realize->predicate) || !realize->iter_values.empty() ||
          realize->block->init.defined()) {
        return Stmt();
      }
      Stmt body = NormalizeBody(realize->block->body, collect_writes);
      if (!body.defined() || body.same_as(realize->block->body)) {
        return body.defined() ? stmt : Stmt();
      }
      Block block = realize->block;
      block.CopyOnWrite()->body = body;
      BlockRealize replacement = ffi::GetRef<BlockRealize>(realize);
      replacement.CopyOnWrite()->block = block;
      return replacement;
    }
    Stmt body = stmt;
    std::vector<const LetStmtNode *> bindings;
    while (const auto *let = body.as<LetStmtNode>()) {
      bindings.push_back(let);
      body = let->body;
    }
    if (!body.as<SeqStmtNode>()) {
      return Stmt();
    }
    if (bindings.empty()) {
      return stmt;
    }

    // The injector may move commands to different logical iterations. Inline
    // only bindings whose inputs are stable across this loop.
    const auto written = collect_writes(body);
    for (const LetStmtNode *let : bindings) {
      PipelineStorageRoots reads;
      if (!CheckValue(let->value, &reads) ||
          std::any_of(reads.begin(), reads.end(), [&](const VarNode *data) {
            return written.count(data);
          })) {
        return Stmt();
      }
    }
    for (auto it = bindings.rbegin(); it != bindings.rend(); ++it) {
      const LetStmtNode *let = *it;
      body = tir::Substitute(body, {{let->var, let->value}});
    }
    return body;
  }

  PipelineStorageRoots local_storage_;
  PipelineStorageRoots ambiguous_storage_;
  PipelineStorageRoots loop_vars_;
  PipelineStorageRoots fixed_storage_;
  std::unordered_map<const ForNode *, ScalarPipelineLoop> loops_;
};

// Physical ordering is supplemental to the precise logical regions. In
// particular, a partial scalar write never replaces another lane's definition.
class ScalarStorageDependencies {
public:
  explicit ScalarStorageDependencies(const PipelineStorageRoots &storage)
      : storage_(storage) {}

  void Add(int command, const Buffer &buffer, bool write) {
    const auto *data = buffer->data.get();
    if (storage_.count(data)) {
      accesses_[data][command] |= write;
    }
  }

  std::set<std::tuple<int, int, int>> Edges() const {
    std::set<std::tuple<int, int, int>> edges;
    for (const auto &[_, accesses] : accesses_) {
      for (const auto &[source, source_writes] : accesses) {
        for (const auto &[target, target_writes] : accesses) {
          if (!source_writes && !target_writes) {
            continue;
          }
          if (source < target) {
            edges.emplace(source, target, 0);
          }
          edges.emplace(source, target, 1);
        }
      }
    }
    return edges;
  }

private:
  const PipelineStorageRoots &storage_;
  std::unordered_map<const VarNode *, std::map<int, bool>> accesses_;
};

} // namespace tl
} // namespace tvm

#endif // TVM_TL_TRANSFORM_SUNMMIO_PIPELINE_PLANNING_SCALAR_PIPELINE_H_
