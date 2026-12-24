#ifndef STMT_READ_WRITE_COLLECTOR_H
#define STMT_READ_WRITE_COLLECTOR_H

#include "../../op/builtin.h"
#include "../../op/utils.h"
#include "../../target/sunmmio_utils.h"
#include "tvm/ir/expr.h"
#include "tvm/runtime/logging.h"
#include "tvm/tir/buffer.h"
#include "tvm/tir/expr.h"
#include "tvm/tir/function.h"
#include "tvm/tir/stmt.h"
#include <tvm/ffi/container/array.h>
#include <tvm/ffi/container/map.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ffi/string.h>
#include <tvm/tir/analysis.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>

namespace tvm {
namespace tl {

using namespace tir;

class BufferAccessCollector : public ExprVisitor {
public:
  BufferAccessCollector(Map<Var, Buffer> buffer_data_to_buffer)
      : buffer_data_to_buffer_(buffer_data_to_buffer) {}

  Array<BufferRegion> GetReads() const { return reads_; }
  Array<BufferRegion> GetWrites() const { return writes_; }

private:
  void VisitExpr_(const BufferLoadNode *op) final {
    auto load_buffer = op->buffer;
    Array<PrimExpr> indices = op->indices;
    // convert indices to region
    Array<Range> region;
    for (const auto &index : indices) {
      region.push_back(Range::FromMinExtent(index, 1));
    }
    auto load_region = BufferRegion(load_buffer, region);
    reads_.push_back(load_region);
    ExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    auto args = op->args;
    if (op->op.same_as(builtin::address_of())) {
      BufferRegion buffer_region;
      if (const auto *load = op->args[0].as<BufferLoadNode>()) {
        buffer_region = BufferRegion::FullRegion(load->buffer);
      } else if (const auto *var_node = op->args[0].as<VarNode>()) {
        Var data_var = tvm::ffi::GetRef<Var>(var_node);
        auto it = buffer_data_to_buffer_.find(data_var);
        if (it != buffer_data_to_buffer_.end()) {
          buffer_region = BufferRegion::FullRegion((*it).second);
        }
      }
      if (buffer_region.defined()) {
        reads_.push_back(buffer_region);
      }
    } else if (op->op.same_as(builtin::tvm_access_ptr())) {
      ICHECK(0)
          << "tvm_access_ptr call is not supported in current implementation.";
    } else {
      ExprVisitor::VisitExpr_(op);
    }
  }

private:
  Array<BufferRegion> reads_;
  Array<BufferRegion> writes_;
  Map<Var, Buffer> buffer_data_to_buffer_;
};

class StmtReadWriteCollector : public StmtVisitor {
public:
  StmtReadWriteCollector(const PrimFunc &f) {
    for (const auto &[_, buffer] : f->buffer_map) {
      this->buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
  }

  std::pair<Array<BufferRegion>, Array<BufferRegion>>
  buffer_region_collector(const PrimExpr &expr) {
    auto buf_load_collector = BufferAccessCollector(buffer_data_to_buffer_);
    buf_load_collector(expr);
    Array<BufferRegion> read_regions = buf_load_collector.GetReads();
    Array<BufferRegion> write_regions = buf_load_collector.GetWrites();
    return {read_regions, write_regions};
  }

  void VisitStmt_(const AttrStmtNode *op) {
    auto [read_regions, write_regions] = buffer_region_collector(op->value);
    for (auto it : read_regions) {
      read_buffer_regions_.insert(it);
    }
    for (auto it : write_regions) {
      write_buffer_regions_.insert(it);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const LetStmtNode *op) {
    auto [read_regions, write_regions] = buffer_region_collector(op->value);
    for (auto it : read_regions) {
      read_buffer_regions_.insert(it);
    }
    for (auto it : write_regions) {
      write_buffer_regions_.insert(it);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode *op) {
    auto [min_read_regions, min_write_regions] =
        buffer_region_collector(op->min);
    for (auto it : min_read_regions) {
      read_buffer_regions_.insert(it);
    }
    for (auto it : min_write_regions) {
      write_buffer_regions_.insert(it);
    }

    auto [extent_read_regions, extent_write_regions] =
        buffer_region_collector(op->extent);
    for (auto it : extent_read_regions) {
      read_buffer_regions_.insert(it);
    }
    for (auto it : extent_write_regions) {
      write_buffer_regions_.insert(it);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const WhileNode *op) {
    auto [read_regions, write_regions] = buffer_region_collector(op->condition);
    for (auto it : read_regions) {
      read_buffer_regions_.insert(it);
    }
    for (auto it : write_regions) {
      write_buffer_regions_.insert(it);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AllocateNode *op) {
    auto [read_regions, write_regions] = buffer_region_collector(op->condition);
    for (auto it : read_regions) {
      read_buffer_regions_.insert(it);
    }
    for (auto it : write_regions) {
      write_buffer_regions_.insert(it);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const BufferRealizeNode *op) {
    auto [read_regions, write_regions] = buffer_region_collector(op->condition);
    for (auto it : read_regions) {
      read_buffer_regions_.insert(it);
    }
    for (auto it : write_regions) {
      write_buffer_regions_.insert(it);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AssertStmtNode *op) {
    auto [condition_read_regions, condition_write_regions] =
        buffer_region_collector(op->condition);
    for (auto it : condition_read_regions) {
      read_buffer_regions_.insert(it);
    }
    for (auto it : condition_write_regions) {
      write_buffer_regions_.insert(it);
    }

    auto [message_read_regions, message_write_regions] =
        buffer_region_collector(op->message);
    for (auto it : message_read_regions) {
      read_buffer_regions_.insert(it);
    }
    for (auto it : message_write_regions) {
      write_buffer_regions_.insert(it);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const BlockRealizeNode *op) {
    auto [read_regions, write_regions] = buffer_region_collector(op->predicate);
    for (auto it : read_regions) {
      read_buffer_regions_.insert(it);
    }
    for (auto it : write_regions) {
      write_buffer_regions_.insert(it);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const BufferStoreNode *op) {
    // For a buffer store statement, we need to check the dependencies for the
    // buffer to be stored. For example, in the statement A[i] = B[j] + C[k], we
    // need to check the dependencies for the buffer A.
    Buffer store_buffer = op->buffer;
    Array<PrimExpr> indices = op->indices;
    // convert indices to region
    Array<Range> region;
    for (const auto &index : indices) {
      region.push_back(Range::FromMinExtent(index, 1));
    }
    auto store_region = BufferRegion(store_buffer, region);
    write_buffer_regions_.insert(store_region);

    // For a store statement, we also need to check the read dependencies for
    // the value to be stored. For example, in the statement A[i] = B[j] + C[k],
    // we need to check the read dependencies for the buffers B and C.
    auto [read_regions, write_regions] = buffer_region_collector(op->value);
    for (auto it : read_regions) {
      read_buffer_regions_.insert(it);
    }
    for (auto it : write_regions) {
      write_buffer_regions_.insert(it);
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvaluateNode *op) {
    const CallNode *call = op->value.as<CallNode>();
    if (call && call->op.same_as(dma_copy())) {
      BufferRegion source = NormalizeToBufferRegion(call->args[0]);
      BufferRegion destination = NormalizeToBufferRegion(call->args[1]);
      read_buffer_regions_.insert(source);
      write_buffer_regions_.insert(destination);
      // Address calculation can read buffers other than the DMA operands.
      BufferAccessCollector address_reads(buffer_data_to_buffer_);
      for (const BufferRegion &region : {source, destination}) {
        for (const Range &range : region->region) {
          address_reads(range->min);
          address_reads(range->extent);
        }
      }
      auto reads = address_reads.GetReads();
      read_buffer_regions_.insert(reads.begin(), reads.end());
    } else if (call && (call->op.same_as(sunmmio_layout_transform()) ||
                        call->op.same_as(sunmmio_transpose()) ||
                        call->op.same_as(sunmmio_cumsum()))) {
      read_buffer_regions_.insert(NormalizeToBufferRegion(call->args[0]));
      write_buffer_regions_.insert(NormalizeToBufferRegion(call->args[1]));
    } else if (call && call->op.same_as(device_lib())) {
      bool topk = call->args[0].as<StringImmNode>()->value == "topk";
      read_buffer_regions_.insert(NormalizeToBufferRegion(call->args[1]));
      if (topk)
        write_buffer_regions_.insert(NormalizeToBufferRegion(call->args[1]));
      const size_t region_end = topk ? 4 : 3;
      for (size_t i = 2; i < region_end; ++i)
        write_buffer_regions_.insert(NormalizeToBufferRegion(call->args[i]));
      for (size_t i = region_end; i < call->args.size(); ++i) {
        auto [reads, writes] = buffer_region_collector(call->args[i]);
        read_buffer_regions_.insert(reads.begin(), reads.end());
        write_buffer_regions_.insert(writes.begin(), writes.end());
      }
    } else if (call && call->op.same_as(mma_sunmmio())) {
      auto reads = buffer_region_collector(call->args[5]).first; // clear_accum
      read_buffer_regions_.insert(reads.begin(), reads.end());
      read_buffer_regions_.insert(NormalizeToBufferRegion(call->args[0]));
      read_buffer_regions_.insert(NormalizeToBufferRegion(call->args[1]));
      read_buffer_regions_.insert(NormalizeToBufferRegion(call->args[2]));

      write_buffer_regions_.insert(NormalizeToBufferRegion(call->args[2]));
      if (MmaSunmmioHasFinalOut(call)) {
        write_buffer_regions_.insert(
            NormalizeToBufferRegion(call->args[kMmaSunmmioArgFinalOut]));
      }
    } else if (call && call->op.same_as(Op::Get("tl.broadcast_"))) {
      read_buffer_regions_.insert(NormalizeToBufferRegion(call->args[0]));
      write_buffer_regions_.insert(NormalizeToBufferRegion(call->args[1]));
    } else if (call &&
               call->op.same_as(Op::Get("tl.vector_core_in_tile_reduce"))) {
      ICHECK_GE(call->args.size(), 3U);
      write_buffer_regions_.insert(NormalizeToBufferRegion(call->args[1]));
      read_buffer_regions_.insert(NormalizeToBufferRegion(call->args[2]));
    } else {
      auto [read_regions, write_regions] = buffer_region_collector(op->value);
      for (auto it : read_regions) {
        read_buffer_regions_.insert(it);
      }
      for (auto it : write_regions) {
        write_buffer_regions_.insert(it);
      }
    }
    StmtVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const BlockNode *op) final {
    for (const auto &buffer : op->alloc_buffers) {
      buffer_data_to_buffer_.Set(buffer->data, buffer);
    }
    StmtVisitor::VisitStmt_(op);
    for (const auto &buffer : op->alloc_buffers) {
      buffer_data_to_buffer_.erase(buffer->data);
    }
  }

  void clear() {
    read_buffer_regions_.clear();
    write_buffer_regions_.clear();
  }

  void traverse_stmt(Stmt stmt) {
    clear();
    VisitStmt(stmt);
  }

  void traverse_expr(PrimExpr expr) {
    clear();
    buffer_region_collector(expr);
  }

public:
  Map<Var, Buffer> buffer_data_to_buffer_;

  std::set<BufferRegion> read_buffer_regions_;
  std::set<BufferRegion> write_buffer_regions_;
};

} // namespace tl
} // namespace tvm

#endif
