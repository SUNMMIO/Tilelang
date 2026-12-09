#include "../layout/cute_layout.h"
#include "../layout/utils.h"
#include "../op/builtin.h"
#include "../op/copy.h"
#include "../op/parallel.h"
#include "../op/region.h"
#include "../op/utils.h"
#include "../target/sunmmio_utils.h"
#include "../target/utils.h"
#include "../tileview/tileview.h"
#include "common/ast_traverser.h"
#include "common/loop_fusion_utils.h"
#include "common/remap_buffer_rewriter.h"
#include "common/sunmmio_pipeline_utils.h"
#include "sunmmio_pipeline_planning/pipeline_diagnostic.h"
#include "tir/transforms/ir_utils.h"
#include "tvm/ir/attrs.h"
#include "tvm/ir/expr.h"
#include "tvm/node/cast.h"
#include "tvm/node/structural_equal.h"
#include "tvm/runtime/logging.h"
#include "tvm/tir/function.h"
#include "tvm/tir/stmt.h"
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/tir/analysis.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/expr.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>

#include <algorithm>
#include <exception>
#include <limits>
#include <tuple>
#include <vector>

namespace tvm {
namespace tl {

using namespace tir;

struct LetWrapper {
  Var var;
  PrimExpr value;
};

int CeilDiv(int a, int b) {
  ICHECK_GT(b, 0);
  return (a + b - 1) / b;
}

void AppendUniqueBuffer(Array<Buffer> *buffers, const Buffer &buffer) {
  if (std::find(buffers->begin(), buffers->end(), buffer) == buffers->end()) {
    buffers->push_back(buffer);
  }
}

Array<Buffer>
DeriveRuntimeMultiversionBuffers(const Optional<Any> &runtime_buffers_anno,
                                 const Optional<Any> &versioned_buffers_anno,
                                 const Array<Buffer> &banked_buffers,
                                 int iterations) {
  bool enable_banked_multiversion = iterations > 2;
  if (runtime_buffers_anno) {
    return Downcast<Array<Buffer>>(runtime_buffers_anno.value());
  }
  if (!versioned_buffers_anno) {
    Array<Buffer> runtime_buffers;
    if (enable_banked_multiversion) {
      for (const Buffer &buffer : banked_buffers) {
        AppendUniqueBuffer(&runtime_buffers, buffer);
      }
    }
    return runtime_buffers;
  }

  std::unordered_set<const BufferNode *> banked;
  for (const Buffer &buffer : banked_buffers) {
    banked.insert(buffer.get());
  }

  Array<Buffer> runtime_buffers;
  for (const Buffer &buffer :
       Downcast<Array<Buffer>>(versioned_buffers_anno.value())) {
    runtime_buffers.push_back(buffer);
  }
  if (enable_banked_multiversion) {
    for (const Buffer &buffer : banked_buffers) {
      if (!banked.count(buffer.get())) {
        continue;
      }
      AppendUniqueBuffer(&runtime_buffers, buffer);
    }
  }
  return runtime_buffers;
}

class SunmmioILPMultiVersionBufferRewriter : public StmtExprMutator {
public:
  SunmmioILPMultiVersionBufferRewriter(const PrimFunc &f) {
    for (const auto &kv : f->buffer_map) {
      const Buffer &buffer = kv.second;
      buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
  }

  static Stmt Substitute(PrimFunc &f) {
    SunmmioILPMultiVersionBufferRewriter substituter(f);
    // collect used_buffers and iterations
    substituter.VisitStmt(f->body);
    substituter.replace_flag = true;

    for (auto &buffer : substituter.versioned_buffers_) {
      int num_versions = substituter.GetVersionCount(buffer);
      if (substituter.IsBankedBuffer(buffer)) {
        Buffer ping_buffer =
            substituter.makeRuntimeBuffer(buffer, num_versions, "_ping", true);
        Buffer pong_buffer =
            substituter.makeRuntimeBuffer(buffer, num_versions, "_pong", false);
        substituter.buffer_remap_.Set(buffer, ping_buffer);
        substituter.bank_peer_buffers_[buffer.get()] = pong_buffer;
      } else {
        substituter.buffer_remap_.Set(
            buffer, substituter.makeRuntimeBuffer(buffer, num_versions));
      }
    }

    substituter.RewriteFunctionLayoutAttrs(f);
    substituter.RecordDefaultPingPongAttrs(f);

    f.CopyOnWrite()->body =
        RemapBufferRewriter::Substitute(f->body, substituter.buffer_remap_);

    return substituter.VisitStmt(f->body);
  }

private:
  void RecordDefaultPingPongAttrs(PrimFunc &f) {
    if (buffer_remap_.empty()) {
      return;
    }

    Map<Var, String> alloc_ping_pong;
    for (const auto &kv : bank_peer_buffers_) {
      const Buffer &peer_buffer = kv.second;
      alloc_ping_pong.Set(peer_buffer->data, String("pong"));
    }

    if (alloc_ping_pong.empty()) {
      return;
    }

    f = WithAttr(std::move(f), tl::attr::kSunmmioAllocPingPong,
                 alloc_ping_pong);
  }

  void RewriteFunctionLayoutAttrs(PrimFunc &f) {
    auto layout_map_opt = f->GetAttr<Map<Buffer, Layout>>(attr::kLayoutMap);
    if (!layout_map_opt) {
      return;
    }

    arith::Analyzer analyzer;
    Map<Buffer, Layout> new_layout_map;
    for (const auto &[buffer, layout] : layout_map_opt.value()) {
      auto it = buffer_remap_.find(buffer);
      if (it == buffer_remap_.end()) {
        new_layout_map.Set(buffer, layout);
        continue;
      }

      const Buffer &new_buffer = (*it).second;
      Optional<Layout> derived_layout =
          DeriveLayoutLikeForDType(layout, new_buffer->shape, new_buffer->dtype,
                                   Optional<Array<Integer>>(), &analyzer);
      ICHECK(derived_layout.defined())
          << "Failed to derive ILP multiversioned layout for buffer "
          << buffer->name << " with shape " << new_buffer->shape;
      new_layout_map.Set(new_buffer, derived_layout.value());
      auto peer_it = bank_peer_buffers_.find(buffer.get());
      if (peer_it != bank_peer_buffers_.end()) {
        const Buffer &peer_buffer = peer_it->second;
        Optional<Layout> peer_layout = DeriveLayoutLikeForDType(
            layout, peer_buffer->shape, peer_buffer->dtype,
            Optional<Array<Integer>>(), &analyzer);
        ICHECK(peer_layout.defined())
            << "Failed to derive ILP ping/pong layout for buffer "
            << buffer->name << " with shape " << peer_buffer->shape;
        new_layout_map.Set(peer_buffer, peer_layout.value());
      }
    }
    f = WithAttr(std::move(f), attr::kLayoutMap, new_layout_map);
  }

  bool HasVersionAxis(const Buffer &buffer) const {
    return version_axis_buffers_.count(buffer.get()) != 0;
  }

  bool IsBankedBuffer(const Buffer &buffer) const {
    return banked_buffers_.count(buffer.get()) != 0;
  }

  int GetVersionCount(const Buffer &buffer) const {
    auto it = buffer_versions_.find(buffer.get());
    int num_versions = it == buffer_versions_.end() ? 1 : it->second;
    if (HasVersionAxis(buffer) && IsBankedBuffer(buffer)) {
      return CeilDiv(num_versions, 2);
    }
    return num_versions;
  }

  Array<PrimExpr> AddDefaultRuntimeAxes(const Buffer &buffer,
                                        Array<PrimExpr> indices) const {
    if (HasVersionAxis(buffer)) {
      indices.insert(indices.begin(), Integer(0));
    }
    return indices;
  }

  Array<Range> AddDefaultRuntimeAxes(const Buffer &buffer,
                                     Array<Range> ranges) const {
    if (HasVersionAxis(buffer)) {
      ranges.insert(ranges.begin(), Range::FromMinExtent(0, 1));
    }
    return ranges;
  }

  Buffer makeRuntimeBuffer(const Buffer &buffer, int num_version,
                           const std::string &name_suffix = "",
                           bool reuse_primary_var = true) {
    const auto *ptr_type =
        TVM_TYPE_AS(buffer->data->type_annotation, PointerTypeNode);
    Var new_var;
    std::string data_name = std::string(buffer->data->name_hint) + name_suffix;
    std::string buffer_name = std::string(buffer->name) + name_suffix;
    if (reuse_primary_var && var_remap_.count(buffer->data)) {
      new_var = var_remap_[buffer->data];
    } else {
      Type new_type =
          PointerType(ptr_type->element_type, ptr_type->storage_scope);
      new_var = Var(data_name, new_type);
      if (reuse_primary_var) {
        var_remap_.Set(buffer->data, new_var);
      }
    }
    auto shape = buffer->shape;
    if (HasVersionAxis(buffer)) {
      shape.insert(shape.begin(), num_version);
    }
    return Buffer(new_var, buffer->dtype, shape, {}, buffer->elem_offset,
                  String(buffer_name), buffer->data_alignment,
                  buffer->offset_factor, buffer->buffer_type);
  }

  BufferRegion
  RewritePipelineBufferRegion(const BufferRegion &buffer_region) const {
    auto it = buffer_remap_.find(buffer_region->buffer);
    if (it != buffer_remap_.end()) {
      Region new_region = buffer_region->region;
      if (HasVersionAxis(buffer_region->buffer)) {
        new_region.insert(new_region.begin(), Range::FromMinExtent(0, 1));
      }
      const Buffer &new_buffer = (*it).second;
      return BufferRegion(new_buffer, new_region);
    }
    return buffer_region;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    For loop = Downcast<For>(StmtExprMutator::VisitStmt_(op));
    auto runtime_buffers_anno =
        op->annotations.Get("runtime_multiversion_buffers");
    auto versioned_buffers_anno = op->annotations.Get("versioned_buffers");
    auto banked_buffers_anno = op->annotations.Get("runtime_banked_buffers");
    auto resident_banked_buffers_anno =
        op->annotations.Get("runtime_resident_banked_buffers");
    auto used_buffers_anno = op->annotations.Get("used_buffers");
    auto iterations_anno = op->annotations.Get("iterations");
    auto bank_start_phases_anno =
        op->annotations.Get("runtime_bank_start_phases");
    auto bank_read_delta_parities_anno =
        op->annotations.Get("runtime_bank_read_delta_parities");
    auto bank_writer_phases_anno =
        op->annotations.Get("runtime_bank_writer_phases");
    auto bank_reader_phases_anno =
        op->annotations.Get("runtime_bank_reader_phases");
    auto bank_flip_modes_anno = op->annotations.Get("runtime_bank_flip_modes");
    if (used_buffers_anno && iterations_anno &&
        (runtime_buffers_anno || versioned_buffers_anno)) {
      Array<Buffer> banked_buffers;
      if (banked_buffers_anno) {
        banked_buffers = Downcast<Array<Buffer>>(banked_buffers_anno.value());
      }
      int iterations = Downcast<IntImm>(iterations_anno.value())->value;
      Array<Buffer> runtime_buffers = DeriveRuntimeMultiversionBuffers(
          runtime_buffers_anno, versioned_buffers_anno, banked_buffers,
          iterations);
      if (!replace_flag) {
        for (const Buffer &buffer : runtime_buffers) {
          AppendUniqueBuffer(&versioned_buffers_, buffer);
          version_axis_buffers_.insert(buffer.get());
          int &num_versions = buffer_versions_[buffer.get()];
          num_versions = std::max(num_versions, iterations);
        }
        for (const Buffer &buffer : banked_buffers) {
          AppendUniqueBuffer(&versioned_buffers_, buffer);
          banked_buffers_.insert(buffer.get());
        }
      } else {
        Array<Buffer> new_runtime_buffers;
        for (const Buffer &buffer : runtime_buffers) {
          if (buffer_remap_.count(buffer)) {
            new_runtime_buffers.push_back(buffer_remap_[buffer]);
          } else {
            new_runtime_buffers.push_back(buffer);
          }
        }
        loop.CopyOnWrite()->annotations.Set("runtime_multiversion_buffers",
                                            new_runtime_buffers);
        if (versioned_buffers_anno) {
          Array<Buffer> versioned_buffers =
              Downcast<Array<Buffer>>(versioned_buffers_anno.value());
          Array<Buffer> new_versioned_buffers;
          for (const Buffer &buffer : versioned_buffers) {
            if (buffer_remap_.count(buffer)) {
              new_versioned_buffers.push_back(buffer_remap_[buffer]);
            } else {
              new_versioned_buffers.push_back(buffer);
            }
          }
          loop.CopyOnWrite()->annotations.Set("versioned_buffers",
                                              new_versioned_buffers);
        }
        if (banked_buffers_anno) {
          Array<Buffer> banked_buffers =
              Downcast<Array<Buffer>>(banked_buffers_anno.value());
          Array<Buffer> new_banked_buffers;
          for (const Buffer &buffer : banked_buffers) {
            if (buffer_remap_.count(buffer)) {
              new_banked_buffers.push_back(buffer_remap_[buffer]);
            } else {
              new_banked_buffers.push_back(buffer);
            }
          }
          loop.CopyOnWrite()->annotations.Set("runtime_banked_buffers",
                                              new_banked_buffers);
        }
        if (resident_banked_buffers_anno) {
          Array<Buffer> resident_buffers =
              Downcast<Array<Buffer>>(resident_banked_buffers_anno.value());
          Array<Buffer> new_resident_buffers;
          for (const Buffer &buffer : resident_buffers) {
            auto it = buffer_remap_.find(buffer);
            new_resident_buffers.push_back(
                it == buffer_remap_.end() ? buffer : (*it).second);
          }
          loop.CopyOnWrite()->annotations.Set("runtime_resident_banked_buffers",
                                              new_resident_buffers);
        }
        if (bank_start_phases_anno) {
          Map<Buffer, PrimExpr> bank_start_phases =
              Downcast<Map<Buffer, PrimExpr>>(bank_start_phases_anno.value());
          Map<Buffer, PrimExpr> new_bank_start_phases;
          for (const auto &[buffer, phase] : bank_start_phases) {
            if (buffer_remap_.count(buffer)) {
              new_bank_start_phases.Set(buffer_remap_[buffer], phase);
            } else {
              new_bank_start_phases.Set(buffer, phase);
            }
          }
          loop.CopyOnWrite()->annotations.Set("runtime_bank_start_phases",
                                              new_bank_start_phases);
        }
        if (bank_read_delta_parities_anno) {
          Map<Buffer, PrimExpr> bank_read_delta_parities =
              Downcast<Map<Buffer, PrimExpr>>(
                  bank_read_delta_parities_anno.value());
          Map<Buffer, PrimExpr> new_bank_read_delta_parities;
          for (const auto &[buffer, parity] : bank_read_delta_parities) {
            if (buffer_remap_.count(buffer)) {
              new_bank_read_delta_parities.Set(buffer_remap_[buffer], parity);
            } else {
              new_bank_read_delta_parities.Set(buffer, parity);
            }
          }
          loop.CopyOnWrite()->annotations.Set(
              "runtime_bank_read_delta_parities", new_bank_read_delta_parities);
        }
        if (bank_writer_phases_anno) {
          Map<Buffer, Map<Integer, PrimExpr>> bank_writer_phases =
              Downcast<Map<Buffer, Map<Integer, PrimExpr>>>(
                  bank_writer_phases_anno.value());
          Map<Buffer, Map<Integer, PrimExpr>> new_bank_writer_phases;
          for (const auto &[buffer, per_op] : bank_writer_phases) {
            if (buffer_remap_.count(buffer)) {
              new_bank_writer_phases.Set(buffer_remap_[buffer], per_op);
            } else {
              new_bank_writer_phases.Set(buffer, per_op);
            }
          }
          loop.CopyOnWrite()->annotations.Set("runtime_bank_writer_phases",
                                              new_bank_writer_phases);
        }
        if (bank_reader_phases_anno) {
          Map<Buffer, Map<Integer, PrimExpr>> bank_reader_phases =
              Downcast<Map<Buffer, Map<Integer, PrimExpr>>>(
                  bank_reader_phases_anno.value());
          Map<Buffer, Map<Integer, PrimExpr>> new_bank_reader_phases;
          for (const auto &[buffer, per_op] : bank_reader_phases) {
            if (buffer_remap_.count(buffer)) {
              new_bank_reader_phases.Set(buffer_remap_[buffer], per_op);
            } else {
              new_bank_reader_phases.Set(buffer, per_op);
            }
          }
          loop.CopyOnWrite()->annotations.Set("runtime_bank_reader_phases",
                                              new_bank_reader_phases);
        }
        if (bank_flip_modes_anno) {
          Map<Buffer, PrimExpr> flip_modes =
              Downcast<Map<Buffer, PrimExpr>>(bank_flip_modes_anno.value());
          Map<Buffer, PrimExpr> new_flip_modes;
          for (const auto &[buffer, flip] : flip_modes) {
            auto it = buffer_remap_.find(buffer);
            new_flip_modes.Set(
                it == buffer_remap_.end() ? buffer : (*it).second, flip);
          }
          loop.CopyOnWrite()->annotations.Set("runtime_bank_flip_modes",
                                              new_flip_modes);
        }
        if (banked_buffers_anno) {
          Array<Buffer> banked_buffers =
              Downcast<Array<Buffer>>(banked_buffers_anno.value());
          Map<Buffer, Buffer> runtime_bank_peer_buffers;
          for (const Buffer &buffer : banked_buffers) {
            auto remap_it = buffer_remap_.find(buffer);
            auto peer_it = bank_peer_buffers_.find(buffer.get());
            if (remap_it != buffer_remap_.end() &&
                peer_it != bank_peer_buffers_.end()) {
              runtime_bank_peer_buffers.Set((*remap_it).second,
                                            peer_it->second);
            }
          }
          loop.CopyOnWrite()->annotations.Set("runtime_bank_peer_buffers",
                                              runtime_bank_peer_buffers);
        }
        Array<Buffer> used_buffers =
            Downcast<Array<Buffer>>(used_buffers_anno.value());
        Array<Buffer> new_used_buffers;
        for (const Buffer &buffer : used_buffers) {
          if (buffer_remap_.count(buffer)) {
            new_used_buffers.push_back(buffer_remap_[buffer]);
          } else {
            new_used_buffers.push_back(buffer);
          }
        }
        loop.CopyOnWrite()->annotations.Set("used_buffers", new_used_buffers);
        auto remap_frontier_annotation = [&](const char *name) {
          auto annotation = op->annotations.Get(name);
          if (!annotation) {
            return;
          }
          Map<Buffer, Array<Integer>> frontiers =
              Downcast<Map<Buffer, Array<Integer>>>(annotation.value());
          Map<Buffer, Array<Integer>> remapped;
          for (const auto &[buffer, frontier] : frontiers) {
            auto it = buffer_remap_.find(buffer);
            if (it == buffer_remap_.end()) {
              remapped.Set(buffer, frontier);
              continue;
            }
            remapped.Set((*it).second, frontier);
            // Compact phase frontiers are exported before runtime banking.
            // Once a logical buffer becomes separate ping/pong allocations,
            // either physical bank can occur in the materialized phase body.
            // Preserve the conservative logical frontier for both banks so a
            // parent planner can account for every rewritten access.
            auto peer_it = bank_peer_buffers_.find(buffer.get());
            if (peer_it != bank_peer_buffers_.end()) {
              remapped.Set(peer_it->second, frontier);
            }
          }
          loop.CopyOnWrite()->annotations.Set(name, remapped);
        };
        remap_frontier_annotation(
            "tl.sunmmio.pipeline.compact_prologue_buffer_frontiers_raw");
        remap_frontier_annotation(
            "tl.sunmmio.pipeline.compact_body_buffer_frontiers_raw");
        remap_frontier_annotation(
            "tl.sunmmio.pipeline.compact_epilogue_buffer_frontiers_raw");
        auto remap_access_window_annotation = [&](const char *name) {
          auto annotation = op->annotations.Get(name);
          if (!annotation) {
            return;
          }
          Map<Buffer, Array<Array<Integer>>> logical_windows =
              Downcast<Map<Buffer, Array<Array<Integer>>>>(annotation.value());
          Map<Buffer, Array<Array<Integer>>> physical_windows;
          for (const auto &[buffer, windows] : logical_windows) {
            auto remap_it = buffer_remap_.find(buffer);
            Buffer ping =
                remap_it == buffer_remap_.end() ? buffer : (*remap_it).second;
            auto peer_it = bank_peer_buffers_.find(buffer.get());
            for (const Array<Integer> &window : windows) {
              ICHECK_EQ(window.size(), 4U);
              const int bank = static_cast<int>(window[0]->value);
              Buffer target = ping;
              if (bank == 1) {
                ICHECK(peer_it != bank_peer_buffers_.end())
                    << "compact phase window selects pong without a peer for "
                    << buffer->name;
                target = peer_it->second;
              } else {
                ICHECK(bank == 0 || bank == -1);
              }
              Array<Array<Integer>> target_windows;
              auto existing = physical_windows.Get(target);
              if (existing) {
                target_windows = existing.value();
              }
              target_windows.push_back({window[1], window[2], window[3]});
              physical_windows.Set(target, target_windows);
            }
          }
          loop.CopyOnWrite()->annotations.Set(name, physical_windows);
        };
        remap_access_window_annotation(
            "tl.sunmmio.pipeline.compact_prologue_buffer_access_windows_raw");
        remap_access_window_annotation(
            "tl.sunmmio.pipeline.compact_body_buffer_access_windows_raw");
        remap_access_window_annotation(
            "tl.sunmmio.pipeline.compact_epilogue_buffer_access_windows_raw");
      }
    }
    return loop;
  }

  Stmt VisitStmt_(const BlockRealizeNode *op) final {
    BlockRealize block_realize =
        Downcast<BlockRealize>(StmtExprMutator::VisitStmt_(op));
    Block block = block_realize->block;
    if (!replace_flag) {
      for (const Buffer &alloc_buffer : block->alloc_buffers) {
        buffer_data_to_buffer_.Set(alloc_buffer->data, alloc_buffer);
      }
      return block_realize;
    }

    // do block attributes remap
    if (block->annotations.count(attr::kLayoutMap)) {
      auto map_anno = block->annotations.Get(attr::kLayoutMap);
      Map<Buffer, Layout> map = Downcast<Map<Buffer, Layout>>(map_anno.value());
      Map<Buffer, Layout> new_map;
      for (const auto &[buffer, layout] : map) {
        if (buffer_remap_.count(buffer)) {
          new_map.Set(buffer_remap_[buffer], layout);
          auto peer_it = bank_peer_buffers_.find(buffer.get());
          if (peer_it != bank_peer_buffers_.end()) {
            new_map.Set(peer_it->second, layout);
          }
        } else {
          new_map.Set(buffer, layout);
        }
      }
      block.CopyOnWrite()->annotations.Set(attr::kLayoutMap, new_map);
    }

    if (block->annotations.count(attr::kTileViewMap)) {
      auto map = block->annotations.Get(attr::kTileViewMap)
                     ->as<Map<Var, TileView>>()
                     .value();
      Map<Var, TileView> new_map;
      for (const auto &[var, tileView] : map) {
        if (var_remap_.count(var)) {
          new_map.Set(var_remap_[var], tileView);
        } else {
          new_map.Set(var, tileView);
        }
      }
      block.CopyOnWrite()->annotations.Set(attr::kTileViewMap, new_map);
    }

    block.CopyOnWrite()->reads.MutateByApply(
        [this](const BufferRegion &buffer_region) {
          return RewritePipelineBufferRegion(buffer_region);
        });
    block.CopyOnWrite()->writes.MutateByApply(
        [this](const BufferRegion &buffer_region) {
          return RewritePipelineBufferRegion(buffer_region);
        });

    // do block->alloc_buffers remap
    Array<Buffer> alloc_buffers;
    for (const Buffer &buf : block->alloc_buffers) {
      auto remap_it = buffer_remap_.find(buf);
      if (remap_it != buffer_remap_.end()) {
        alloc_buffers.push_back((*remap_it).second);
        auto peer_it = bank_peer_buffers_.find(buf.get());
        if (peer_it != bank_peer_buffers_.end()) {
          alloc_buffers.push_back(peer_it->second);
        }
      } else {
        alloc_buffers.push_back(buf);
      }
    }

    if (!alloc_buffers.same_as(block->alloc_buffers)) {
      block.CopyOnWrite()->alloc_buffers = alloc_buffers;
    }
    block_realize.CopyOnWrite()->block = block;

    return block_realize;
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto load = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    if (!replace_flag) {
      return load;
    }
    auto buffer = load->buffer;
    if (buffer_remap_.count(buffer)) {
      auto new_buffer = buffer_remap_[load->buffer];
      auto indices = AddDefaultRuntimeAxes(buffer, load->indices);
      return BufferLoad(new_buffer, indices);
    }
    auto expr = StmtExprMutator::VisitExpr_(op);
    return expr;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto store = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    if (!replace_flag) {
      return store;
    }
    auto buffer = store->buffer;
    if (buffer_remap_.count(buffer)) {
      auto new_buffer = buffer_remap_[store->buffer];
      auto indices = AddDefaultRuntimeAxes(buffer, store->indices);
      return BufferStore(new_buffer, store->value, indices);
    }
    return store;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (!replace_flag)
      return StmtExprMutator::VisitExpr_(op);
    if (op->op.same_as(builtin::tvm_access_ptr())) {
      ICHECK_EQ(op->args.size(), 5U);
      Var buffer_data = Downcast<Var>(op->args[1]);
      if (!var_remap_.count(buffer_data)) {
        return StmtExprMutator::VisitExpr_(op);
      }
      Var new_data = var_remap_[buffer_data];
      return Call(
          op->dtype, op->op,
          {op->args[0], new_data, op->args[2], op->args[3], op->args[4]});
    } else if (op->op.same_as(RegionOp::Get())) {
      RegionOp original_region(op->args);
      Buffer original_buffer = original_region->GetBuffer();

      if (!buffer_remap_.count(original_buffer)) {
        return StmtExprMutator::VisitExpr_(op);
      }

      Buffer new_buffer = buffer_remap_[original_buffer];
      Array<Range> new_ranges =
          AddDefaultRuntimeAxes(original_buffer, original_region->GetRanges());

      Array<PrimExpr> new_args;
      new_args.push_back(BufferLoad(new_buffer, [new_ranges]() {
        Array<PrimExpr> mins;
        for (auto r : new_ranges) {
          mins.push_back(r->min);
        }
        return mins;
      }()));
      new_args.push_back(original_region->GetAccessMask());
      for (auto r : new_ranges) {
        new_args.push_back(r->extent);
      }

      return Call(DataType::Handle(), RegionOp::Get(), new_args);
    }
    auto expr = StmtExprMutator::VisitExpr_(op);
    return expr;
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    Var var = tvm::ffi::GetRef<Var>(op);
    if (!replace_flag) {
      return std::move(var);
    }
    if (var_remap_.count(var)) {
      auto new_var = var_remap_[var];
      return std::move(new_var);
    }
    return std::move(var);
  }

  Array<Buffer> versioned_buffers_;
  int iterations_ = -1;
  bool replace_flag = false;
  Map<Buffer, Buffer> buffer_remap_;
  Map<Var, Var> var_remap_;
  Map<Var, Buffer> buffer_data_to_buffer_;
  std::unordered_map<const BufferNode *, int> buffer_versions_;
  std::unordered_set<const BufferNode *> version_axis_buffers_;
  std::unordered_set<const BufferNode *> banked_buffers_;
  std::unordered_map<const BufferNode *, Buffer> bank_peer_buffers_;
};

class SunmmioILPPipelineBodyRewriter : public StmtExprMutator {
public:
  SunmmioILPPipelineBodyRewriter(
      Array<Buffer> runtime_buffers, Array<Buffer> version_axis_buffers,
      Array<Buffer> banked_buffers, Map<Buffer, Buffer> bank_peer_buffers,
      Map<Buffer, PrimExpr> bank_start_phases,
      Map<Buffer, PrimExpr> bank_read_delta_parities,
      Map<Buffer, Map<Integer, PrimExpr>> bank_writer_phases,
      Map<Buffer, Map<Integer, PrimExpr>> bank_reader_phases,
      Map<Buffer, PrimExpr> bank_flip_modes, For pipeline_loop,
      int iterations) {
    pipeline_loop_ = std::move(pipeline_loop);
    iterations_ = iterations;
    for (const Buffer &it : runtime_buffers) {
      rewritten_buffers_.insert(it.get());
      buffer_data_to_buffer_.Set(it->data, it);
    }
    for (const Buffer &it : version_axis_buffers) {
      version_axis_buffers_.insert(it.get());
    }
    for (const Buffer &it : banked_buffers) {
      banked_buffers_.insert(it.get());
    }
    for (const auto &[buffer, peer] : bank_peer_buffers) {
      bank_peer_buffers_[buffer.get()] = peer;
      buffer_data_to_buffer_.Set(peer->data, peer);
    }
    for (const auto &[buffer, phase] : bank_start_phases) {
      if (const auto *imm = phase.as<IntImmNode>()) {
        buffer_bank_start_phase_[buffer.get()] = imm->value;
      }
    }
    for (const auto &[buffer, parity] : bank_read_delta_parities) {
      if (const auto *imm = parity.as<IntImmNode>()) {
        buffer_read_delta_parity_[buffer.get()] = imm->value & 1;
      }
    }
    for (const auto &[buffer, per_op] : bank_writer_phases) {
      auto &dst = buffer_writer_phase_[buffer.get()];
      for (const auto &[op_id, phase] : per_op) {
        if (const auto *op_imm = op_id.as<IntImmNode>()) {
          if (const auto *phase_imm = phase.as<IntImmNode>()) {
            dst[op_imm->value] = phase_imm->value;
          }
        }
      }
    }
    for (const auto &[buffer, per_op] : bank_reader_phases) {
      auto &dst = buffer_reader_phase_[buffer.get()];
      for (const auto &[op_id, phase] : per_op) {
        if (const auto *op_imm = op_id.as<IntImmNode>()) {
          if (const auto *phase_imm = phase.as<IntImmNode>()) {
            dst[op_imm->value] = phase_imm->value;
          }
        }
      }
    }
    for (const auto &[buffer, flip] : bank_flip_modes) {
      if (const auto *imm = flip.as<IntImmNode>()) {
        buffer_bank_flip_[buffer.get()] = imm->value != 0;
      }
    }
  }

  void set_current_stmt_id(int stmt_id) { current_stmt_id_ = stmt_id; }

  void set_loop_var_replacement(PrimExpr p) {
    replaced_loop_var_ = p;
    loop_var_replacements_.Set(pipeline_loop_->loop_var, std::move(p));
  }
  void set_var_replacement(const Var &var, PrimExpr replacement) {
    loop_var_replacements_.Set(var, std::move(replacement));
  }
  void set_logical_iter_parity_override(int parity) {
    logical_iter_parity_override_ = parity;
  }
  void clear_logical_iter_parity_override() {
    logical_iter_parity_override_ = -1;
  }
  void set_pipeline_loop_parity_override(int parity) {
    pipeline_loop_parity_override_ = parity;
  }
  void clear_pipeline_loop_parity_override() {
    pipeline_loop_parity_override_ = -1;
  }
  void clear_parity_overrides() {
    clear_logical_iter_parity_override();
    clear_pipeline_loop_parity_override();
  }
  void set_version_expr_override(const Buffer &buffer, PrimExpr version) {
    buffer_version_expr_overrides_[buffer.get()] = std::move(version);
  }
  void clear_version_expr_overrides() {
    buffer_version_expr_overrides_.clear();
  }

  void clear_current_stmt_id() { current_stmt_id_ = -1; }

private:
  int VersionAxis(const Buffer &buffer) const {
    return version_axis_buffers_.count(buffer.get()) ? 0 : -1;
  }

  PrimExpr LogicalIterExpr() const {
    return replaced_loop_var_ - pipeline_loop_->min;
  }

  PrimExpr EffectiveVersionExpr(const Buffer &buffer,
                                int access_iter_offset = 0) const {
    if (!version_axis_buffers_.count(buffer.get())) {
      return Integer(0);
    }
    auto override_it = buffer_version_expr_overrides_.find(buffer.get());
    if (override_it != buffer_version_expr_overrides_.end()) {
      return override_it->second;
    }
    PrimExpr logical_iter = LogicalIterExpr() + access_iter_offset;
    if (banked_buffers_.count(buffer.get())) {
      auto it_flip = buffer_bank_flip_.find(buffer.get());
      bool flip = it_flip == buffer_bank_flip_.end() || it_flip->second;
      int num_versions = CeilDiv(iterations_, 2);
      if (!flip) {
        return floormod(logical_iter, Integer(num_versions));
      }
      return floormod(floordiv(logical_iter, Integer(2)),
                      Integer(num_versions));
    }
    return floormod(logical_iter, Integer(iterations_));
  }

  int ResolveLogicalIterParity() const {
    if (logical_iter_parity_override_ >= 0) {
      return logical_iter_parity_override_;
    }
    if (pipeline_loop_parity_override_ >= 0) {
      arith::Analyzer analyzer;
      PrimExpr iter_offset =
          analyzer.Simplify(LogicalIterExpr() - pipeline_loop_->loop_var);
      if (const auto *imm = iter_offset.as<IntImmNode>()) {
        int parity = (pipeline_loop_parity_override_ + imm->value) % 2;
        return parity < 0 ? parity + 2 : parity;
      }
    }
    arith::Analyzer analyzer;
    PrimExpr simplified = analyzer.Simplify(LogicalIterExpr());
    if (const auto *imm = simplified.as<IntImmNode>()) {
      int parity = imm->value % 2;
      return parity < 0 ? parity + 2 : parity;
    }
    return -1;
  }

  Buffer ResolveTargetBuffer(const Buffer &buffer, bool is_read = false) const {
    if (!banked_buffers_.count(buffer.get())) {
      return buffer;
    }
    // Bank annotations store a phase offset. Flipping buffers XOR it with the
    // logical iteration parity; non-flipping buffers use the offset directly.
    auto it_flip = buffer_bank_flip_.find(buffer.get());
    bool flip = it_flip == buffer_bank_flip_.end() || it_flip->second;
    int iter_phase = 0;
    if (flip) {
      int logical_iter_parity = ResolveLogicalIterParity();
      ICHECK_GE(logical_iter_parity, 0)
          << "Dynamic bank parity must resolve before selecting ping/pong for "
          << buffer->name;
      iter_phase = logical_iter_parity;
    }
    int bank = -1;
    if (current_stmt_id_ >= 0) {
      if (is_read) {
        auto it_buf = buffer_reader_phase_.find(buffer.get());
        if (it_buf != buffer_reader_phase_.end()) {
          auto it_stmt = it_buf->second.find(current_stmt_id_);
          if (it_stmt != it_buf->second.end()) {
            bank = (iter_phase + it_stmt->second) % 2;
          }
        }
      } else {
        auto it_buf = buffer_writer_phase_.find(buffer.get());
        if (it_buf != buffer_writer_phase_.end()) {
          auto it_stmt = it_buf->second.find(current_stmt_id_);
          if (it_stmt != it_buf->second.end()) {
            bank = (iter_phase + it_stmt->second) % 2;
          }
        }
      }
    }
    if (bank < 0) {
      int start_phase = 0;
      auto it = buffer_bank_start_phase_.find(buffer.get());
      if (it != buffer_bank_start_phase_.end()) {
        start_phase = it->second;
      }
      int read_delta_parity = 0;
      if (is_read) {
        auto it_delta = buffer_read_delta_parity_.find(buffer.get());
        if (it_delta != buffer_read_delta_parity_.end()) {
          read_delta_parity = it_delta->second;
        }
      }
      bank = (iter_phase + start_phase + read_delta_parity) % 2;
    }
    if (bank < 0) {
      bank += 2;
    }
    if (bank == 0) {
      return buffer;
    }
    auto peer_it = bank_peer_buffers_.find(buffer.get());
    ICHECK(peer_it != bank_peer_buffers_.end())
        << "Missing peer buffer for banked runtime buffer " << buffer->name;
    return peer_it->second;
  }

  PrimExpr RewriteBufferAccess(const Call &call,
                               const std::vector<int> &arg_indices) {
    auto product = [](const Array<PrimExpr> &input) {
      return foldl(
          [](PrimExpr a, PrimExpr b, Span span) {
            return mul(std::move(a), std::move(b), std::move(span));
          },
          make_const(DataType::Int(32), 1), input);
    };
    auto axis_stride = [&](const Buffer &buffer, int axis) {
      if (!buffer->strides.empty()) {
        return buffer->strides[axis];
      }
      Array<PrimExpr> suffix;
      for (size_t j = axis + 1; j < buffer->shape.size(); ++j) {
        suffix.push_back(buffer->shape[j]);
      }
      return product(suffix);
    };
    Array<PrimExpr> new_args = call->args;
    for (int i : arg_indices) {
      Var buffer_data = Downcast<Var>(call->args[i]);
      if (!buffer_data_to_buffer_.count(buffer_data)) {
        continue;
      }
      const Buffer &buffer = buffer_data_to_buffer_[buffer_data];
      if (!rewritten_buffers_.count(buffer.get())) {
        continue;
      }
      ICHECK_GT(call->args.size(), static_cast<size_t>(i + 3));
      int access_mask = 2;
      if (const auto *imm = call->args[i + 3].as<IntImmNode>()) {
        access_mask = imm->value;
      }
      ICHECK_NE(access_mask & 3, 0)
          << "tvm_access_ptr must carry a read/write access mask";
      // Read-write accesses select the writer version.  For a banked
      // read-write operation its reader and writer offsets must agree.
      bool is_read = (access_mask & 2) == 0;
      Buffer target_buffer = ResolveTargetBuffer(buffer, is_read);
      PrimExpr new_index = call->args[i + 1];
      int version_axis = VersionAxis(buffer);
      if (version_axis >= 0) {
        PrimExpr offset = axis_stride(target_buffer, version_axis);
        new_index = new_index + EffectiveVersionExpr(buffer) * offset;
      }
      new_args.Set(i, target_buffer->data);
      new_args.Set(i + 1, new_index);
    }
    return Call(call->dtype, call->op, new_args, call->annotations, call->span);
  }

  PrimExpr RewriteRegionExpr(const Call &call) {
    RegionOp original_region(call->args);
    Buffer original_buffer = original_region->GetBuffer();
    arith::Analyzer analyzer;
    int access_iter_offset = DetectPipelineIterOffsetFromRegion(
        BufferRegion(original_buffer, original_region->GetRanges()),
        pipeline_loop_->loop_var, &analyzer);
    Buffer target_buffer = original_buffer;
    if (rewritten_buffers_.count(original_buffer.get())) {
      int access_mask = original_region->GetAccessMask();
      ICHECK_NE(access_mask & 3, 0)
          << "tl.region must carry a read/write access mask";
      // Region masks use 1=read, 2=write, 3=read-write.  A destination region
      // must use the per-op writer offset; treating it as a reader can map the
      // producer and consumer of one logical value to different ping/pong
      // banks.
      bool is_read = (access_mask & 2) == 0;
      target_buffer = ResolveTargetBuffer(original_buffer, is_read);
    }
    Array<Range> new_ranges;
    for (const Range &range : original_region->GetRanges()) {
      new_ranges.push_back(Range::FromMinExtent(VisitExpr(range->min),
                                                VisitExpr(range->extent)));
    }
    int version_axis = VersionAxis(original_buffer);
    if (version_axis >= 0) {
      new_ranges.Set(
          version_axis,
          Range::FromMinExtent(
              EffectiveVersionExpr(original_buffer, access_iter_offset), 1));
    }
    return MakeRegionExpr(target_buffer, new_ranges,
                          original_region->GetAccessMask());
  }

  Stmt VisitStmt_(const BlockNode *op) final {
    Block block = Downcast<Block>(StmtExprMutator::VisitStmt_(op));
    BlockNode *n = block.CopyOnWrite();
    // n->reads.MutateByApply([this](const BufferRegion &buffer_region) {
    //   return RewritePipelineBufferRegion(buffer_region);
    // });
    // n->writes.MutateByApply([this](const BufferRegion &buffer_region) {
    //   return RewritePipelineBufferRegion(buffer_region);
    // });
    return block;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    Array<Range> original_ranges;
    for (const PrimExpr &index : op->indices) {
      original_ranges.push_back(Range::FromMinExtent(index, 1));
    }
    arith::Analyzer analyzer;
    int access_iter_offset = DetectPipelineIterOffsetFromRegion(
        BufferRegion(op->buffer, original_ranges), pipeline_loop_->loop_var,
        &analyzer);
    int prev_stmt_id = current_stmt_id_;
    current_stmt_id_ = logical_stmt_cursor_;
    logical_stmt_cursor_ += 1;
    BufferStore store = Downcast<BufferStore>(StmtExprMutator::VisitStmt_(op));
    current_stmt_id_ = prev_stmt_id;
    if (!rewritten_buffers_.count(store->buffer.get())) {
      return store;
    }
    Buffer target_buffer =
        ResolveTargetBuffer(store->buffer, /*is_read=*/false);
    Array<PrimExpr> indices = store->indices;
    int version_axis = VersionAxis(store->buffer);
    if (version_axis >= 0) {
      indices.Set(version_axis,
                  EffectiveVersionExpr(store->buffer, access_iter_offset));
    }
    return BufferStore(target_buffer, store->value, indices);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    Array<Range> original_ranges;
    for (const PrimExpr &index : op->indices) {
      if (const auto *ramp = index.as<RampNode>()) {
        original_ranges.push_back(
            Range::FromMinExtent(ramp->base, ramp->lanes));
      } else {
        original_ranges.push_back(Range::FromMinExtent(index, 1));
      }
    }
    arith::Analyzer analyzer;
    int access_iter_offset = DetectPipelineIterOffsetFromRegion(
        BufferRegion(op->buffer, original_ranges), pipeline_loop_->loop_var,
        &analyzer);
    int prev_stmt_id = current_stmt_id_;
    current_stmt_id_ = logical_stmt_cursor_;
    logical_stmt_cursor_ += 1;
    BufferLoad load = Downcast<BufferLoad>(StmtExprMutator::VisitExpr_(op));
    current_stmt_id_ = prev_stmt_id;
    if (!rewritten_buffers_.count(load->buffer.get())) {
      return load;
    }
    Buffer target_buffer = ResolveTargetBuffer(load->buffer, /*is_read=*/true);
    Array<PrimExpr> indices = load->indices;
    int version_axis = VersionAxis(load->buffer);
    if (version_axis >= 0) {
      indices.Set(version_axis,
                  EffectiveVersionExpr(load->buffer, access_iter_offset));
    }
    return BufferLoad(target_buffer, indices);
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    // A RegionOp encodes its buffer as a transport-only BufferLoad.  Rewrite
    // the region as a unit before generic recursion, otherwise that carrier
    // BufferLoad selects a bank once and RewriteRegionExpr selects it again.
    if (op->op.same_as(RegionOp::Get())) {
      return RewriteRegionExpr(tvm::ffi::GetRef<Call>(op));
    }
    Call call = Downcast<Call>(StmtExprMutator::VisitExpr_(op));
    if (call->op.same_as(builtin::tvm_access_ptr())) {
      return RewriteBufferAccess(call, {1});
    }
    return call;
  }

  PrimExpr VisitExpr_(const VarNode *op) final {
    Var var = Downcast<Var>(StmtExprMutator::VisitExpr_(op));
    if (auto replacement = loop_var_replacements_.Get(var)) {
      return replacement.value();
    }
    return var;
  }

  std::unordered_set<const BufferNode *> rewritten_buffers_;
  std::unordered_set<const BufferNode *> version_axis_buffers_;
  std::unordered_set<const BufferNode *> banked_buffers_;
  std::unordered_map<const BufferNode *, Buffer> bank_peer_buffers_;
  std::unordered_map<const BufferNode *, int> buffer_bank_start_phase_;
  std::unordered_map<const BufferNode *, bool> buffer_bank_flip_;
  std::unordered_map<const BufferNode *, int> buffer_read_delta_parity_;
  std::unordered_map<const BufferNode *, std::unordered_map<int, int>>
      buffer_writer_phase_;
  std::unordered_map<const BufferNode *, std::unordered_map<int, int>>
      buffer_reader_phase_;
  std::unordered_map<const BufferNode *, PrimExpr>
      buffer_version_expr_overrides_;
  Map<Var, Buffer> buffer_data_to_buffer_;
  For pipeline_loop_;
  int iterations_ = 1;
  PrimExpr replaced_loop_var_;
  Map<Var, PrimExpr> loop_var_replacements_;
  int logical_iter_parity_override_ = -1;
  int pipeline_loop_parity_override_ = -1;
  int current_stmt_id_ = -1;
  int logical_stmt_cursor_ = 0;
};

class SunmmioILPPipelineInjector : public StmtExprMutator {
public:
  static Stmt Inject(const PrimFunc &func,
                     bool export_compact_child_phases = false) {
    auto global_symbol = func->GetAttr<String>(tvm::attr::kGlobalSymbol);
    SunmmioILPPipelineInjector injector(global_symbol, func,
                                        export_compact_child_phases);
    for (const auto &kv : func->buffer_map) {
      const Buffer &buffer = kv.second;
      injector.buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
    return injector(func->body);
  }

private:
  explicit SunmmioILPPipelineInjector(Optional<String> global_symbol,
                                      const PrimFunc &f,
                                      bool export_compact_child_phases)
      : global_symbol_(std::move(global_symbol)), traverser_(f),
        export_compact_child_phases_(export_compact_child_phases) {
    traverser_.clear();
  }

  Stmt VisitStmt_(const ForNode *op) final {
    auto iterations_anno = op->annotations.Get("iterations");
    auto ii_anno = op->annotations.Get("ii");
    auto makespan_anno = op->annotations.Get("makespan");
    auto steady_state_max_iter_offset_anno =
        op->annotations.Get("steady_state_max_iter_offset");
    auto used_buffers_anno = op->annotations.Get("used_buffers");
    auto runtime_buffers_anno =
        op->annotations.Get("runtime_multiversion_buffers");
    auto versioned_buffers_anno = op->annotations.Get("versioned_buffers");
    auto banked_buffers_anno = op->annotations.Get("runtime_banked_buffers");
    auto bank_start_phases_anno =
        op->annotations.Get("runtime_bank_start_phases");
    auto bank_read_delta_parities_anno =
        op->annotations.Get("runtime_bank_read_delta_parities");
    auto bank_writer_phases_anno =
        op->annotations.Get("runtime_bank_writer_phases");
    auto bank_reader_phases_anno =
        op->annotations.Get("runtime_bank_reader_phases");
    auto bank_flip_modes_anno = op->annotations.Get("runtime_bank_flip_modes");
    auto bank_peer_buffers_anno =
        op->annotations.Get("runtime_bank_peer_buffers");
    auto prologue_orders_anno = op->annotations.Get("prologue_orders");
    auto body_orders_anno = op->annotations.Get("body_orders");
    auto epilogue_orders_anno = op->annotations.Get("epilogue_orders");

    if (!iterations_anno || !used_buffers_anno || !versioned_buffers_anno ||
        !prologue_orders_anno || !body_orders_anno || !epilogue_orders_anno) {
      return StmtExprMutator::VisitStmt_(op);
    }

    // A nested parent was planned with each child pipeline represented as one
    // atomic command. Preserve that shape while expanding the parent. After
    // the parent loop disappears, recursively inject every copied child loop.
    // Visiting children first would replace the atomic child statement with
    // its expanded body and invalidate the parent's command IDs.
    bool defer_child_injection = false;
    auto nested_depth_anno =
        op->annotations.Get("tl.sunmmio.pipeline.nested_depth");
    if (nested_depth_anno) {
      const auto *nested_depth = nested_depth_anno.value().as<IntImmNode>();
      defer_child_injection =
          nested_depth != nullptr && nested_depth->value > 1;
    }
    For for_node = defer_child_injection
                       ? ffi::GetRef<For>(op)
                       : Downcast<For>(StmtExprMutator::VisitStmt_(op));
    auto inject_deferred_children = [&](Stmt stmt) -> Stmt {
      return defer_child_injection ? StmtExprMutator::VisitStmt(stmt) : stmt;
    };

    arith::Analyzer extent_analyzer;
    PrimExpr simplified_extent = extent_analyzer.Simplify(for_node->extent);
    const auto *static_extent = simplified_extent.as<IntImmNode>();
    auto make_sequential_fallback = [&](const std::string &reason,
                                        bool emit_warning = true) {
      Map<String, Any> annotations;
      for (const auto &kv : for_node->annotations) {
        if (kv.first != "num_stages" && kv.first != "iterations" &&
            kv.first != "prologue_orders" && kv.first != "body_orders" &&
            kv.first != "epilogue_orders") {
          annotations.Set(kv.first, kv.second);
        }
      }
      For sequential = for_node;
      sequential.CopyOnWrite()->annotations = annotations;
      return MakePipelineFallback(sequential, "ilp", "inject", reason,
                                  emit_warning);
    };

    // Step 2: Find the body and buffer allocations of the pipeline. The body
    // can be direct child of the for-loop. If the for-loop has BlockRealize as
    // its child, the pipeline body will be the child of the block.
    Stmt pipeline_body_root{nullptr};
    bool pipeline_body_from_block = false;
    Array<Buffer> pipeline_allocs;
    if (const auto *realize = for_node->body.as<BlockRealizeNode>()) {
      const auto &block = realize->block;
      for (const auto &buffer : block->alloc_buffers) {
        ICHECK(buffer->IsInstance<BufferNode>());
        buffer_data_to_buffer_.Set(buffer->data, buffer);
      }
      pipeline_body_root = block->body;
      pipeline_allocs = block->alloc_buffers;
      pipeline_body_from_block = true;
    } else {
      pipeline_body_root = for_node->body;
    }

    Array<Stmt> pipeline_body_statements;
    bool pipeline_body_found = false;
    std::vector<std::function<Stmt(Stmt)>> rewrap_fns;
    std::vector<LetWrapper> loop_var_let_wrappers;
    auto append_attr_wrapper = [&rewrap_fns](const AttrStmtNode *attr) {
      Any node = attr->node;
      String attr_key = attr->attr_key;
      PrimExpr value = attr->value;
      Span span = attr->span;
      rewrap_fns.emplace_back(
          [node = std::move(node), attr_key = std::move(attr_key),
           value = std::move(value), span](Stmt body) -> Stmt {
            return AttrStmt(node, attr_key, value, body, span);
          });
    };
    {
      Stmt current = pipeline_body_root;
      while (true) {
        if (const auto *seq_stmt = current.as<SeqStmtNode>()) {
          pipeline_body_statements = seq_stmt->seq;
          pipeline_body_found = true;
          break;
        }
        if (const auto *if_then_else = current.as<IfThenElseNode>()) {
          ICHECK(!if_then_else->else_case.defined())
              << "InjectSoftwarePipeline: Can't handle the body of the loop "
                 "because the IfThenElse node has an else branch";
          PrimExpr condition = if_then_else->condition;
          Span span = if_then_else->span;
          rewrap_fns.emplace_back(
              [condition = std::move(condition), span](Stmt body) -> Stmt {
                return IfThenElse(condition, body, Stmt(), span);
              });
          current = if_then_else->then_case;
          continue;
        }
        if (const auto *let_stmt = current.as<LetStmtNode>()) {
          // If this Let value uses the pipeline loop var, record it and push
          // inside each rewritten block later so the loop var can be
          // substituted with the correct per-iteration index. Otherwise, keep
          // it as a normal wrapper.
          bool uses_loop_var = UsesVar(
              let_stmt->value,
              [v = op->loop_var.get()](const VarNode *vn) { return vn == v; });
          if (uses_loop_var) {
            loop_var_let_wrappers.push_back({let_stmt->var, let_stmt->value});
          } else {
            Var var = let_stmt->var;
            PrimExpr value = let_stmt->value;
            Span span = let_stmt->span;
            rewrap_fns.emplace_back([var = std::move(var),
                                     value = std::move(value),
                                     span](Stmt body) -> Stmt {
              return LetStmt(var, value, body, span);
            });
          }
          current = let_stmt->body;
          continue;
        }
        if (const auto *attr = current.as<AttrStmtNode>()) {
          append_attr_wrapper(attr);
          current = attr->body;
          continue;
        }
        if (current.as<BlockRealizeNode>() || current.as<EvaluateNode>() ||
            current.as<ForNode>()) {
          pipeline_body_statements = Array<Stmt>{current};
          pipeline_body_found = true;
          break;
        }
        LOG(FATAL) << "ValueError: The body of the software pipeline should be "
                   << "a supported statement list, got "
                   << current->GetTypeKey();
      }
    }
    ICHECK(pipeline_body_found);

    // Step 3: Rewrite the body of loop.
    int iterations = Downcast<IntImm>(iterations_anno.value())->value;
    int ii = ii_anno ? Downcast<IntImm>(ii_anno.value())->value : iterations;
    int makespan =
        makespan_anno ? Downcast<IntImm>(makespan_anno.value())->value : -1;
    int steady_state_max_iter_offset =
        steady_state_max_iter_offset_anno
            ? Downcast<IntImm>(steady_state_max_iter_offset_anno.value())->value
            : 0;
    Array<String> prologue_orders =
        Downcast<Array<String>>(prologue_orders_anno.value());
    Array<String> body_orders =
        Downcast<Array<String>>(body_orders_anno.value());
    Array<String> epilogue_orders =
        Downcast<Array<String>>(epilogue_orders_anno.value());
    int max_logical_iter_offset = 0;
    for (const String &order : body_orders) {
      max_logical_iter_offset =
          std::max(max_logical_iter_offset, name2iter(order));
    }
    if (static_extent != nullptr &&
        static_extent->value <= max_logical_iter_offset) {
      return inject_deferred_children(
          make_sequential_fallback("short_extent_unsupported"));
    }
    Array<Buffer> versioned_buffers =
        Downcast<Array<Buffer>>(versioned_buffers_anno.value());
    Array<Buffer> used_buffers =
        Downcast<Array<Buffer>>(used_buffers_anno.value());
    for (auto it : used_buffers) {
      pipeline_allocs.push_back(it);
    }
    Array<Buffer> banked_buffers;
    if (banked_buffers_anno) {
      banked_buffers = Downcast<Array<Buffer>>(banked_buffers_anno.value());
    }
    Array<Buffer> runtime_buffers = DeriveRuntimeMultiversionBuffers(
        runtime_buffers_anno, versioned_buffers_anno, banked_buffers,
        iterations);
    Array<Buffer> rewritten_buffers = runtime_buffers;
    for (const Buffer &buffer : banked_buffers) {
      AppendUniqueBuffer(&rewritten_buffers, buffer);
    }
    Map<Buffer, PrimExpr> bank_start_phases;
    if (bank_start_phases_anno) {
      bank_start_phases =
          Downcast<Map<Buffer, PrimExpr>>(bank_start_phases_anno.value());
    }
    Map<Buffer, PrimExpr> bank_read_delta_parities;
    if (bank_read_delta_parities_anno) {
      bank_read_delta_parities = Downcast<Map<Buffer, PrimExpr>>(
          bank_read_delta_parities_anno.value());
    }
    Map<Buffer, Map<Integer, PrimExpr>> bank_writer_phases;
    if (bank_writer_phases_anno) {
      bank_writer_phases = Downcast<Map<Buffer, Map<Integer, PrimExpr>>>(
          bank_writer_phases_anno.value());
    }
    Map<Buffer, Map<Integer, PrimExpr>> bank_reader_phases;
    if (bank_reader_phases_anno) {
      bank_reader_phases = Downcast<Map<Buffer, Map<Integer, PrimExpr>>>(
          bank_reader_phases_anno.value());
    }
    Map<Buffer, PrimExpr> bank_flip_modes;
    if (bank_flip_modes_anno) {
      bank_flip_modes =
          Downcast<Map<Buffer, PrimExpr>>(bank_flip_modes_anno.value());
    }
    Map<Buffer, Buffer> bank_peer_buffers;
    if (bank_peer_buffers_anno) {
      bank_peer_buffers =
          Downcast<Map<Buffer, Buffer>>(bank_peer_buffers_anno.value());
    }
    bool requires_parity_specialization = false;
    for (const Buffer &buffer : banked_buffers) {
      auto it = bank_flip_modes.find(buffer);
      if (it == bank_flip_modes.end()) {
        requires_parity_specialization = true;
        break;
      }
      const auto *imm = (*it).second.as<IntImmNode>();
      if (imm == nullptr || imm->value != 0) {
        requires_parity_specialization = true;
        break;
      }
    }

    auto rewriter = SunmmioILPPipelineBodyRewriter(
        rewritten_buffers, runtime_buffers, banked_buffers, bank_peer_buffers,
        bank_start_phases, bank_read_delta_parities, bank_writer_phases,
        bank_reader_phases, bank_flip_modes, for_node, iterations);
    arith::Analyzer analyzer;
    auto rewrite_stmt_with_logical_iter_parity =
        [&](const Stmt &stmt, int stmt_id, const PrimExpr &replaced_loop_var,
            int parity) -> Stmt {
      rewriter.set_current_stmt_id(stmt_id);
      rewriter.set_loop_var_replacement(replaced_loop_var);
      rewriter.clear_pipeline_loop_parity_override();
      if (parity >= 0) {
        rewriter.set_logical_iter_parity_override(parity);
      } else {
        rewriter.clear_logical_iter_parity_override();
      }
      Stmt rewritten = rewriter(stmt);
      rewriter.clear_current_stmt_id();
      rewriter.clear_parity_overrides();
      return rewritten;
    };
    auto rewrite_stmt = [&](const Stmt &stmt, int stmt_id,
                            const PrimExpr &replaced_loop_var) -> Stmt {
      if (!requires_parity_specialization) {
        return rewrite_stmt_with_logical_iter_parity(stmt, stmt_id,
                                                     replaced_loop_var, -1);
      }

      PrimExpr logical_iter =
          analyzer.Simplify(replaced_loop_var - for_node->min);
      if (logical_iter.as<IntImmNode>()) {
        return rewrite_stmt_with_logical_iter_parity(stmt, stmt_id,
                                                     replaced_loop_var, -1);
      }

      Stmt even_stmt = rewrite_stmt_with_logical_iter_parity(
          stmt, stmt_id, replaced_loop_var, 0);
      Stmt odd_stmt = rewrite_stmt_with_logical_iter_parity(
          stmt, stmt_id, replaced_loop_var, 1);

      PrimExpr is_even = EQ(
          floormod(replaced_loop_var - for_node->min, Integer(2)), Integer(0));
      return IfThenElse(is_even, even_stmt, odd_stmt);
    };
    // A ping/pong schedule has period two.  Materialize two consecutive
    // steady-state bases in one super-iteration so every bank choice is fixed
    // at compile time.  In particular, do not put the same async producer's
    // consumers in runtime even/odd branches: NPU-IR requires each token to
    // have exactly one static wait consumer.
    PrimExpr steady_count =
        max(0, for_node->extent - steady_state_max_iter_offset);
    PrimExpr super_count = floordiv(steady_count, Integer(2));
    const int64_t static_steady_count =
        static_extent == nullptr ? -1
                                 : static_cast<int64_t>(static_extent->value) -
                                       steady_state_max_iter_offset;

    auto rewrite_body_at_base = [&](const PrimExpr &base,
                                    int base_parity) -> Array<Stmt> {
      Array<Stmt> result;
      for (const auto &order_str : body_orders) {
        int iter_offset = name2iter(order_str);
        int id = name2id(order_str);
        PrimExpr replaced_loop_var = base + iter_offset + for_node->min;
        Stmt stmt = pipeline_body_statements[id];
        int logical_iter_parity = (base_parity + iter_offset) % 2;
        if (logical_iter_parity < 0) {
          logical_iter_parity += 2;
        }
        result.push_back(rewrite_stmt_with_logical_iter_parity(
            stmt, id, replaced_loop_var, logical_iter_parity));
      }
      return result;
    };

    auto build_pipeline_variant = [&](bool has_steady_tail) -> Stmt {
      Array<Stmt> prologue_phase;
      Array<Stmt> body_phase;
      Array<Stmt> epilogue_phase;

      auto wrap_compact_phase = [&](const char *phase_name,
                                    Array<Stmt> statements) -> Optional<Stmt> {
        if (statements.empty()) {
          return {};
        }
        if (!export_compact_child_phases_ ||
            !for_node->annotations.count(
                "tl.sunmmio.pipeline.compact_phase_model")) {
          return SeqStmt::Flatten(statements);
        }

        const std::string prefix =
            "tl.sunmmio.pipeline.compact_" + std::string(phase_name);
        Map<String, Any> block_annotations;
        block_annotations.Set("tl.sunmmio.pipeline.compact_child_phase",
                              Bool(true));
        block_annotations.Set("tl.sunmmio.pipeline.compact_phase_kind",
                              String(phase_name));
        block_annotations.Set("tl.sunmmio.pipeline.compact_phase_group",
                              for_node->annotations.at(
                                  "tl.sunmmio.pipeline.compact_phase_group"));
        auto copy_annotation = [&](const std::string &suffix,
                                   const char *target) {
          const std::string source = prefix + suffix;
          auto value = for_node->annotations.Get(source);
          ICHECK(value) << "missing compact child phase metadata " << source;
          block_annotations.Set(target, value.value());
        };
        copy_annotation("_raw_latency",
                        "tl.sunmmio.pipeline.compact_phase_raw_latency");
        copy_annotation("_resources",
                        "tl.sunmmio.pipeline.compact_phase_resources");
        copy_annotation(
            "_resource_windows_raw",
            "tl.sunmmio.pipeline.compact_phase_resource_windows_raw");
        copy_annotation(
            "_buffer_frontiers_raw",
            "tl.sunmmio.pipeline.compact_phase_buffer_frontiers_raw");
        copy_annotation(
            "_buffer_access_windows_raw",
            "tl.sunmmio.pipeline.compact_phase_buffer_access_windows_raw");
        copy_annotation("_ordinal",
                        "tl.sunmmio.pipeline.compact_phase_ordinal");
        copy_annotation("_event_count",
                        "tl.sunmmio.pipeline.compact_phase_event_count");
        Stmt phase_body = SeqStmt::Flatten(statements);
        Block block({}, {}, {},
                    String("sunmmio_compact_" + std::string(phase_name)),
                    phase_body, std::nullopt, {}, {}, block_annotations);
        return BlockRealize({}, Bool(true), block);
      };

      auto assemble_variant = [&]() -> Stmt {
        Array<Stmt> variant;
        for (const auto &phase : {std::make_pair("prologue", prologue_phase),
                                  std::make_pair("body", body_phase),
                                  std::make_pair("epilogue", epilogue_phase)}) {
          Optional<Stmt> wrapped =
              wrap_compact_phase(phase.first, phase.second);
          if (wrapped) {
            variant.push_back(wrapped.value());
          }
        }
        return SeqStmt::Flatten(variant);
      };

      // Prologue logical iterations are constants, so their physical banks are
      // independent of the runtime extent parity.
      for (const auto &order_str : prologue_orders) {
        int iter = name2iter(order_str);
        if (iter < 0 ||
            (static_extent != nullptr && iter >= static_extent->value)) {
          continue;
        }
        int id = name2id(order_str);
        PrimExpr replaced_loop_var = iter + for_node->min;
        prologue_phase.push_back(
            rewrite_stmt(pipeline_body_statements[id], id, replaced_loop_var));
      }

      if (!requires_parity_specialization) {
        Array<Stmt> steady_body;
        for (const auto &order_str : body_orders) {
          int iter_offset = name2iter(order_str);
          int id = name2id(order_str);
          PrimExpr replaced_loop_var =
              for_node->loop_var + iter_offset + for_node->min;
          steady_body.push_back(rewrite_stmt(pipeline_body_statements[id], id,
                                             replaced_loop_var));
        }
        if (static_steady_count != 0) {
          body_phase.push_back(For(
              for_node->loop_var, PrimExpr(0), steady_count, ForKind::kSerial,
              SeqStmt::Flatten(steady_body), for_node->thread_binding, {}));
        }

        PrimExpr epilogue_base = steady_count - Integer(1);
        for (const auto &order_str : epilogue_orders) {
          int iter_offset = name2iter(order_str);
          int id = name2id(order_str);
          PrimExpr replaced_loop_var =
              epilogue_base + iter_offset + for_node->min;
          epilogue_phase.push_back(rewrite_stmt(pipeline_body_statements[id],
                                                id, replaced_loop_var));
        }
        return assemble_variant();
      }

      PrimExpr even_base = Integer(2) * for_node->loop_var;
      Array<Stmt> super_body = rewrite_body_at_base(even_base, 0);
      Array<Stmt> odd_body = rewrite_body_at_base(even_base + Integer(1), 1);
      for (const Stmt &stmt : odd_body) {
        super_body.push_back(stmt);
      }
      // For a statically known one-iteration steady region, super_count is
      // zero and the tail below contains the complete body.  Do not retain a
      // dead loop: the parent access collector intentionally analyzes loop
      // bodies structurally, so a range(0) loop would manufacture accesses
      // that have no matching finite-horizon port window.
      if (static_steady_count < 0 || static_steady_count >= 2) {
        body_phase.push_back(For(for_node->loop_var, PrimExpr(0), super_count,
                                 ForKind::kSerial, SeqStmt::Flatten(super_body),
                                 for_node->thread_binding, {}));
      }

      // After all complete pairs, an odd steady_count leaves base
      // 2*super_count.  Its parity is always even.
      if (has_steady_tail) {
        Array<Stmt> tail_body =
            rewrite_body_at_base(Integer(2) * super_count, 0);
        for (const Stmt &stmt : tail_body) {
          body_phase.push_back(stmt);
        }
      }

      // The epilogue completes the last steady-state base.  Its base parity is
      // even when steady_count is odd, and odd when steady_count is even.
      PrimExpr epilogue_base = steady_count - Integer(1);
      int epilogue_base_parity = has_steady_tail ? 0 : 1;
      for (const auto &order_str : epilogue_orders) {
        int iter_offset = name2iter(order_str);
        int id = name2id(order_str);
        PrimExpr replaced_loop_var =
            epilogue_base + iter_offset + for_node->min;
        int logical_iter_parity = (epilogue_base_parity + iter_offset) % 2;
        if (logical_iter_parity < 0) {
          logical_iter_parity += 2;
        }
        epilogue_phase.push_back(rewrite_stmt_with_logical_iter_parity(
            pipeline_body_statements[id], id, replaced_loop_var,
            logical_iter_parity));
      }
      return assemble_variant();
    };

    if (static_extent != nullptr) {
      int steady_count_value =
          static_extent->value - steady_state_max_iter_offset;
      ICHECK_GT(steady_count_value, 0);
      return inject_deferred_children(
          build_pipeline_variant((steady_count_value % 2) != 0));
    }

    if (!requires_parity_specialization) {
      Stmt injected = build_pipeline_variant(false);
      Stmt sequential = make_sequential_fallback("runtime_short_extent", false);
      return inject_deferred_children(
          IfThenElse(GT(for_node->extent, Integer(max_logical_iter_offset)),
                     injected, sequential));
    }

    // Specialize the complete pipeline, including its producers, by the
    // runtime tail parity.  This outer dispatch keeps token ownership within a
    // single branch.  Short extents take the untouched sequential loop.
    Stmt even_variant = build_pipeline_variant(false);
    Stmt odd_variant = build_pipeline_variant(true);
    PrimExpr has_even_steady_count =
        EQ(floormod(steady_count, Integer(2)), Integer(0));
    Stmt injected =
        IfThenElse(has_even_steady_count, even_variant, odd_variant);
    Stmt sequential = make_sequential_fallback("runtime_short_extent", false);
    return inject_deferred_children(
        IfThenElse(GT(for_node->extent, Integer(max_logical_iter_offset)),
                   injected, sequential));
  }

  Map<Var, Buffer> buffer_data_to_buffer_;
  Optional<String> global_symbol_;
  ASTTraverser traverser_;
  bool export_compact_child_phases_{false};
};

class ResidentPingPongInitializer : public StmtMutator {
public:
  static Stmt Substitute(const Stmt &body) {
    ResidentPingPongInitializer rewriter;
    PostOrderVisit(body, [&](const ObjectRef &node) {
      const auto *loop = node.as<ForNode>();
      if (loop == nullptr)
        return;
      auto residents = loop->annotations.Get("runtime_resident_banked_buffers");
      auto peers = loop->annotations.Get("runtime_bank_peer_buffers");
      if (!residents || !peers)
        return;
      Map<Buffer, Buffer> peer_map =
          Downcast<Map<Buffer, Buffer>>(peers.value());
      for (const Buffer &buffer : Downcast<Array<Buffer>>(residents.value())) {
        auto it = peer_map.find(buffer);
        ICHECK(it != peer_map.end())
            << "Resident banked buffer " << buffer->name
            << " must have a ping/pong peer";
        rewriter.resident_buffers_.insert(buffer.get());
        rewriter.peer_remap_.Set(buffer, (*it).second);
      }
    });
    if (rewriter.peer_remap_.empty())
      return body;
    return rewriter(body);
  }

private:
  bool WritesResidentBuffer(const Stmt &stmt) const {
    bool writes = false;
    PostOrderVisit(stmt, [&](const ObjectRef &node) {
      if (const auto *store = node.as<BufferStoreNode>()) {
        writes = writes || resident_buffers_.count(store->buffer.get());
        return;
      }
      const auto *call = node.as<CallNode>();
      if (call == nullptr || !call->op.same_as(RegionOp::Get()))
        return;
      RegionOp region(call->args);
      if ((region->GetAccessMask() & 2) != 0) {
        writes = writes || resident_buffers_.count(region->GetBuffer().get());
      }
    });
    return writes;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    if (op->annotations.count("runtime_resident_banked_buffers")) {
      ++pipeline_depth_;
      Stmt result = StmtMutator::VisitStmt_(op);
      --pipeline_depth_;
      return result;
    }
    return StmtMutator::VisitStmt_(op);
  }

  Stmt VisitStmt_(const SeqStmtNode *op) final {
    Array<Stmt> rewritten;
    for (const Stmt &original : op->seq) {
      Stmt stmt = VisitStmt(original);
      rewritten.push_back(stmt);
      if (pipeline_depth_ == 0 && !stmt.as<ForNode>() &&
          WritesResidentBuffer(stmt)) {
        rewritten.push_back(RemapBufferRewriter::Substitute(stmt, peer_remap_));
      }
    }
    return SeqStmt::Flatten(rewritten);
  }

  int pipeline_depth_{0};
  std::unordered_set<const BufferNode *> resident_buffers_;
  Map<Buffer, Buffer> peer_remap_;
};

tvm::transform::Pass
CreateInjectSunmmioPipelineILP(bool export_compact_child_phases,
                               const char *pass_name) {
  using namespace tir::transform;
  auto pass_func = [=](PrimFunc f, const IRModule &m, PassContext ctx) {
    const PrimFunc &original = f;
    std::string pipeline_mode = "ilp";
    PostOrderVisit(f->body, [&](const ObjectRef &obj) {
      if (const auto *loop = obj.as<ForNode>()) {
        auto mode = loop->annotations.Get(kPipelineMode);
        if (mode && Downcast<String>(mode.value()) == "multilayer_ilp") {
          pipeline_mode = "multilayer_ilp";
          return;
        }
      }
    });
    try {
      PrimFunc candidate = f;
      auto *fptr = candidate.CopyOnWrite();
      fptr->body = SunmmioILPMultiVersionBufferRewriter::Substitute(candidate);
      fptr->body = ResidentPingPongInitializer::Substitute(fptr->body);
      fptr->body = SunmmioILPPipelineInjector::Inject(
          candidate, export_compact_child_phases);
      fptr->body = ConvertSSA(std::move(fptr->body));
      Optional<String> disallowed =
          PipelineFallbackValidator::FindDisallowed(fptr->body);
      if (disallowed) {
        return MakePipelineFunctionFallback(
            original,
            PipelineDiagnostic{false, pipeline_mode, "inject_validation",
                               "candidate_fallback",
                               std::string(disallowed.value())});
      }
      return candidate;
    } catch (const std::exception &error) {
      return MakePipelineFunctionFallback(
          original,
          PipelineDiagnostic{false, pipeline_mode, "inject_exception",
                             "candidate_rewrite_failed", error.what()});
    } catch (...) {
      return MakePipelineFunctionFallback(
          original,
          PipelineDiagnostic{false, pipeline_mode, "inject_exception",
                             "candidate_rewrite_failed", "unknown exception"});
    }
  };
  return CreatePrimFuncPass(pass_func, 0, pass_name, {});
}

tvm::transform::Pass InjectSunmmioPipelineILP() {
  return CreateInjectSunmmioPipelineILP(
      /*export_compact_child_phases=*/false, "tl.InjectSunmmioPipelineILP");
}

tvm::transform::Pass InjectSunmmioPipelineCompactPhasesILP() {
  return CreateInjectSunmmioPipelineILP(
      /*export_compact_child_phases=*/true,
      "tl.InjectSunmmioPipelineCompactPhasesILP");
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef()
      .def("tl.transform.InjectSunmmioPipelineILP", InjectSunmmioPipelineILP)
      .def("tl.transform.InjectSunmmioPipelineCompactPhasesILP",
           InjectSunmmioPipelineCompactPhasesILP);
}

} // namespace tl
} // namespace tvm
