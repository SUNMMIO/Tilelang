/*!
 * \file cost_model.cc
 * \brief Implementation of CostModel.
 */

#include "cost_model.h"
#include "../../op/builtin.h"
#include "../../op/comm.h"
#include "../../op/utils.h"
#include "../sunmmio_utils.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <tvm/ffi/container/array.h>
#include <tvm/runtime/logging.h>
#include <tvm/tir/analysis.h>
#include <tvm/tir/expr.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt.h>
#include <tvm/tir/stmt_functor.h>

namespace tvm {
namespace tl {

using namespace tir;

namespace {

struct ODMACost {
  enum Value : int {
    kStartupLatency = 100,
    kDmaBytesPerCycle = 1024,
    kLayoutTransformStartupLatency = 10,
    kLayoutTransformBytesPerCycle = 512,
    kTransposeStartupLatency = 10,
    kTransposeBytesPerCycle = 512,
    kBroadcastHorizontalBytesPerCycle = 1024,
    kBroadcastVerticalBytesPerCycle = 2048,
  };
};

struct VectorCoreCost {
  enum Value : int {
    kMulFlops = 1,
    kAddSubFlops = 1,
    kMinMaxFlops = 1,
    kCastFlops = 1,
    kAbsFlops = 1,
    kExp2Flops = 3,
    kBitwiseAndFlops = 1,
    kCompareFlops = 1,
    kFirstLoadFlops = 5,
    kRepeatedLoadFlops = 1,
    kBufferStoreBaseFlops = 5,
    kConstantMaterializeFlops = 1,
    kReduceMinMaxFlops = 1,
    kReduceSumFlops = 3,
    kScalarTileReadCycles = 1,
    kFlopsPerCycle = 250,
  };
};

constexpr int kMXFP8CustomTypeCode = DataType::kCustomBegin;
constexpr int kMXFP4CustomTypeCode = DataType::kCustomBegin + 1;

bool IsMXFP8DType(DataType dtype) {
  return dtype.code() == kMXFP8CustomTypeCode && dtype.bits() == 8 &&
         dtype.lanes() == 1;
}

bool IsMXFP4DType(DataType dtype) {
  return dtype.code() == kMXFP4CustomTypeCode && dtype.bits() == 4 &&
         dtype.lanes() == 1;
}

bool IsMXDType(DataType dtype) {
  return IsMXFP8DType(dtype) || IsMXFP4DType(dtype);
}

bool IsSupportedA4ETensorCorePair(DataType activation, DataType weight) {
  if (activation.is_bfloat16()) {
    return weight.is_bfloat16() || IsMXDType(weight);
  }
  return IsMXDType(activation) && IsMXDType(weight);
}

static bool ContainsExpr(const tvm::ffi::Array<PrimExpr> &exprs,
                         const PrimExpr &expr) {
  for (const PrimExpr &it : exprs) {
    if (ExprDeepEqual()(it, expr)) {
      return true;
    }
  }
  return false;
}

static void PushUniqueExpr(tvm::ffi::Array<PrimExpr> *exprs,
                           const PrimExpr &expr) {
  if (!ContainsExpr(*exprs, expr)) {
    exprs->push_back(expr);
  }
}

static bool IsImmediateScalar(const PrimExpr &expr) {
  return expr.as<IntImmNode>() || expr.as<FloatImmNode>();
}

} // namespace

/**
 * \brief Lightweight expression analyzer for VectorCore flop estimation.
 *
 * This helper only extracts local information from one expression tree:
 * - flop contribution of the expression itself
 * - constants that may need materialization
 * - reusable address expressions collected from BufferLoad indices
 *
 * It does not implement global common-subexpression reuse. Any reuse policy is
 * applied later at stmt level in a deliberately conservative way.
 */
class SunmmioExprAnalyzerV2 : public StmtExprVisitor {
public:
  SunmmioExprAnalyzerV2() {}

  void Analyze(const PrimExpr &expr) {
    load_times = 0;
    flops_ = 0;
    args_.clear();
    constants_.clear();
    StmtExprVisitor::VisitExpr(expr);
  }

  /** Reusable address expressions charged later through `once`. */
  tvm::ffi::Array<PrimExpr> args_;
  tvm::ffi::Array<PrimExpr> constants_;
  int load_times = 0;
  float flops_ = 0;

private:
  void VisitExpr_(const MulNode *op) final {
    if (IsImmediateScalar(op->a) && IsImmediateScalar(op->b)) {
      return;
    }
    flops_ += VectorCoreCost::kMulFlops;
    StmtExprVisitor::VisitExpr(op->a);
    StmtExprVisitor::VisitExpr(op->b);
  }

  void VisitExpr_(const SubNode *op) final {
    flops_ += VectorCoreCost::kAddSubFlops;
    StmtExprVisitor::VisitExpr(op->a);
    StmtExprVisitor::VisitExpr(op->b);
  }

  void VisitExpr_(const AddNode *op) final {
    flops_ += VectorCoreCost::kAddSubFlops;
    StmtExprVisitor::VisitExpr(op->a);
    StmtExprVisitor::VisitExpr(op->b);
  }

  void VisitExpr_(const MaxNode *op) final {
    flops_ += VectorCoreCost::kMinMaxFlops;
    StmtExprVisitor::VisitExpr(op->a);
    StmtExprVisitor::VisitExpr(op->b);
  }

  void VisitExpr_(const MinNode *op) final {
    flops_ += VectorCoreCost::kMinMaxFlops;
    StmtExprVisitor::VisitExpr(op->a);
    StmtExprVisitor::VisitExpr(op->b);
  }

  void VisitExpr_(const CastNode *op) final {
    flops_ += VectorCoreCost::kCastFlops;
    StmtExprVisitor::VisitExpr(op->value);
  }

  void VisitExpr_(const IntImmNode *op) final {
    PushUniqueExpr(&constants_, tvm::ffi::GetRef<PrimExpr>(op));
  }

  void VisitExpr_(const FloatImmNode *op) final {
    PushUniqueExpr(&constants_, tvm::ffi::GetRef<PrimExpr>(op));
  }

  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(Op::Get("tir.exp2"))) {
      flops_ += VectorCoreCost::kExp2Flops;
      StmtExprVisitor::VisitExpr(op->args[0]);
    } else if (op->op.same_as(Op::Get("tir.fabs"))) {
      flops_ += VectorCoreCost::kAbsFlops;
      StmtExprVisitor::VisitExpr(op->args[0]);
    } else if (op->op.same_as(Op::Get("tir.if_then_else"))) {
      StmtExprVisitor::VisitExpr(op->args[0]);
      StmtExprVisitor::VisitExpr(op->args[1]);
      StmtExprVisitor::VisitExpr(op->args[2]);
    } else if (op->op.same_as(Op::Get("tl.infinity"))) {
      PushUniqueExpr(
          &constants_,
          FloatImm(op->dtype, std::numeric_limits<float>::infinity()));
    } else if (op->op.same_as(Op::Get("tir.bitwise_and"))) {
      flops_ += VectorCoreCost::kBitwiseAndFlops;
      StmtExprVisitor::VisitExpr(op->args[0]);
      StmtExprVisitor::VisitExpr(op->args[1]);
    } else {
      ICHECK(0) << "Op " << op->op << " not supported now.";
    }
  }

  void VisitExpr_(const LENode *op) final {
    flops_ += VectorCoreCost::kCompareFlops;
    StmtExprVisitor::VisitExpr(op->a);
    StmtExprVisitor::VisitExpr(op->b);
  }

  void VisitExpr_(const LTNode *op) final {
    flops_ += VectorCoreCost::kCompareFlops;
    StmtExprVisitor::VisitExpr(op->a);
    StmtExprVisitor::VisitExpr(op->b);
  }

  void VisitExpr_(const GENode *op) final {
    flops_ += VectorCoreCost::kCompareFlops;
    StmtExprVisitor::VisitExpr(op->a);
    StmtExprVisitor::VisitExpr(op->b);
  }

  void VisitExpr_(const GTNode *op) final {
    flops_ += VectorCoreCost::kCompareFlops;
    StmtExprVisitor::VisitExpr(op->a);
    StmtExprVisitor::VisitExpr(op->b);
  }

  void VisitExpr_(const EQNode *op) final {
    flops_ += VectorCoreCost::kCompareFlops;
    StmtExprVisitor::VisitExpr(op->a);
    StmtExprVisitor::VisitExpr(op->b);
  }

  void VisitExpr_(const NENode *op) final {
    flops_ += VectorCoreCost::kCompareFlops;
    StmtExprVisitor::VisitExpr(op->a);
    StmtExprVisitor::VisitExpr(op->b);
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    if (load_times == 0) {
      load_times++;
      flops_ += VectorCoreCost::kFirstLoadFlops;
    } else {
      load_times++;
      flops_ += VectorCoreCost::kRepeatedLoadFlops;
    }
    for (auto arg : op->indices) {
      PushUniqueExpr(&args_, arg);
    }
  }
};

float CostModel::EstimateTensorCoreDelay(const tir::Stmt &stmt) {
  auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
  const auto *block = stmt.as<BlockRealizeNode>();
  ICHECK(block) << "TensorCore command must be a BlockRealizeNode: " << stmt;

  auto body = block->block->body;
  const auto *eval = body.as<EvaluateNode>();
  ICHECK(eval) << "TensorCore block body must be an EvaluateNode: " << stmt;

  const auto *call = eval->value.as<CallNode>();
  ICHECK(call) << "TensorCore evaluate body must be a CallNode: " << stmt;
  ICHECK(call->op.same_as(Op::Get("tl.mma_sunmmio")))
      << "TensorCore command must call tl.mma_sunmmio: " << stmt;

  BufferRegion a_region = NormalizeToBufferRegion(call->args[0]);
  BufferRegion b_region = NormalizeToBufferRegion(call->args[1]);
  BufferRegion c_region = NormalizeToBufferRegion(call->args[2]);
  DataType input_dtype = a_region->buffer->dtype;
  DataType rhs_dtype = b_region->buffer->dtype;
  DataType output_dtype = c_region->buffer->dtype;

  ICHECK(IsSupportedA4ETensorCorePair(input_dtype, rhs_dtype))
      << "Unsupported TensorCore input dtypes in current cost model: "
      << input_dtype << " x " << rhs_dtype << "; " << stmt;

  auto static_extent = [&](const BufferRegion &region, int axis,
                           const char *operand) {
    int rank = static_cast<int>(region->region.size());
    ICHECK(rank == 2 || rank == 3) << "TensorCore " << operand
                                   << " region must have rank 2 or 3: " << stmt;
    int normalized_axis = axis < 0 ? rank + axis : axis;
    const auto *extent =
        region->region[normalized_axis]->extent.as<IntImmNode>();
    ICHECK(extent) << "TensorCore " << operand
                   << " region extent must be IntImm on axis "
                   << normalized_axis << ": " << stmt;
    return static_cast<int>(extent->value);
  };

  int row_size = static_extent(c_region, -2, "output");
  int col_size = static_extent(c_region, -1, "output");
  int acc_size = static_extent(a_region, -1, "activation");
  int batch_size = 1;
  for (const auto &[region, operand] :
       {std::pair{a_region, "activation"}, std::pair{b_region, "weight"},
        std::pair{c_region, "output"}}) {
    if (region->region.size() != 3)
      continue;
    int extent = static_extent(region, 0, operand);
    if (extent <= 1)
      continue;
    ICHECK(batch_size == 1 || batch_size == extent)
        << "TensorCore batch extents must match: " << stmt;
    batch_size = extent;
  }

  /**
   * The effective inner-loop gap is bounded by the activation path's reduction
   * throughput and a minimum block count implied by the tile shape. The
   * output dtype contributes a small fixed latency difference between BF16
   * and FP32 stores.
   */
  int min_blk_num = (row_size <= 16 && col_size <= 32) ? 1 : 4;
  int reduction_elems_per_cycle = IsMXDType(input_dtype) ? 128 : 32;
  int gap =
      std::max(ceil_div(acc_size, reduction_elems_per_cycle), min_blk_num);
  auto store_delay = [](DataType dtype) {
    if (dtype.is_bfloat16()) {
      return 8;
    }
    ICHECK(dtype.is_float() && dtype.bits() == 32)
        << "Unsupported TensorCore output dtype in cost model: " << dtype;
    return 7;
  };
  int st_dtype_delay = store_delay(output_dtype);
  if (MmaSunmmioHasFinalOut(call) &&
      !is_zero(call->args[kMmaSunmmioArgWriteFinalOut])) {
    BufferRegion final_out =
        NormalizeToBufferRegion(call->args[kMmaSunmmioArgFinalOut]);
    DataType final_dtype = final_out->buffer->dtype;
    st_dtype_delay = std::max(st_dtype_delay, store_delay(final_dtype));
  }

  /**
   * The final TensorCore delay is modeled as:
   * - fixed frontend/setup terms (11 + 5 + 5)
   * - dtype-dependent store term
   * - tile compute term scaled by ceil(m / 16) * ceil(n / 32) * gap
   * - fixed tail latency (70)
   */
  float delay = 11 + 5 + 5 + st_dtype_delay +
                ceil_div(row_size, 16) * ceil_div(col_size, 32) * gap + 70;
  return batch_size * delay;
}

float CostModel::EstimateODMADelay(const tir::Stmt &stmt) {
  auto ceil_div = [](int a, int b) { return (a + b - 1) / b; };
  const auto *eval = stmt.as<EvaluateNode>();
  ICHECK(eval) << "ODMA command must be an EvaluateNode: " << stmt;

  const auto *call = eval->value.as<CallNode>();
  ICHECK(call) << "ODMA evaluate body must be a CallNode: " << stmt;

  if (call->op.same_as(Op::Get("tl.dma_copy"))) {
    BufferRegion src_region = NormalizeToBufferRegion(call->args[0]);
    int total_elements = 1;
    for (const Range &range : src_region->region) {
      ICHECK(range->extent.as<IntImmNode>())
          << "ODMA dma_copy source extents must be IntImm: " << stmt;
      total_elements *= range->extent.as<IntImmNode>()->value;
    }
    int bytes_per_element = ceil_div(src_region->buffer->dtype.bits() *
                                         src_region->buffer->dtype.lanes(),
                                     8);
    int total_bytes = total_elements * bytes_per_element;
    /** Model dma_copy as a fixed startup cost plus 1 KB/cycle payload transfer.
     */
    return ODMACost::kStartupLatency +
           ceil_div(total_bytes, ODMACost::kDmaBytesPerCycle);
  } else if (call->op.same_as(Op::Get("tl.sunmmio_layout_transform"))) {
    BufferRegion src_region = NormalizeToBufferRegion(call->args[0]);
    int total_elements = 1;
    for (const Range &range : src_region->region) {
      ICHECK(range->extent.as<IntImmNode>())
          << "ODMA sunmmio_layout_transform source extents must be IntImm: "
          << stmt;
      total_elements *= range->extent.as<IntImmNode>()->value;
    }
    int bytes_per_element = ceil_div(src_region->buffer->dtype.bits() *
                                         src_region->buffer->dtype.lanes(),
                                     8);
    int total_bytes = total_elements * bytes_per_element;
    /** Model layout transform as a lighter startup plus 512 B/cycle payload
     * transfer. */
    return ODMACost::kLayoutTransformStartupLatency +
           ceil_div(total_bytes, ODMACost::kLayoutTransformBytesPerCycle);
  } else if (call->op.same_as(Op::Get("tl.sunmmio_transpose"))) {
    BufferRegion src_region = NormalizeToBufferRegion(call->args[0]);
    int total_elements = 1;
    for (const Range &range : src_region->region) {
      ICHECK(range->extent.as<IntImmNode>())
          << "ODMA sunmmio_transpose source extents must be IntImm: " << stmt;
      total_elements *= range->extent.as<IntImmNode>()->value;
    }
    int bytes_per_element = ceil_div(src_region->buffer->dtype.bits() *
                                         src_region->buffer->dtype.lanes(),
                                     8);
    int total_bytes = total_elements * bytes_per_element;
    return ODMACost::kTransposeStartupLatency +
           ceil_div(total_bytes, ODMACost::kTransposeBytesPerCycle);
  } else if (call->op.same_as(Op::Get("tl.broadcast_"))) {
    ICHECK(call->args[kBroadcastArgDirection].as<IntImmNode>())
        << "ODMA broadcast direction must be IntImm: " << stmt;

    BufferRegion src_region =
        NormalizeToBufferRegion(call->args[kBroadcastArgSrc]);
    int broadcast_elements = 1;
    for (const Range &range : src_region->region) {
      ICHECK(range->extent.as<IntImmNode>())
          << "ODMA broadcast source extents must be IntImm: " << stmt;
      broadcast_elements *= range->extent.as<IntImmNode>()->value;
    }
    int direction = call->args[kBroadcastArgDirection].as<IntImmNode>()->value;
    int bytes_per_element = ceil_div(src_region->buffer->dtype.bits() *
                                         src_region->buffer->dtype.lanes(),
                                     8);
    int total_bytes = broadcast_elements * bytes_per_element;

    /**
     * Broadcast cost is modeled with a common startup cost and a direction-
     * dependent payload bandwidth:
     * - horizontal: 1 KB/cycle
     * - vertical: 2 KB/cycle
     */
    int bandwidth_bytes_per_cycle = 0;
    if (direction == 0) {
      bandwidth_bytes_per_cycle = ODMACost::kBroadcastHorizontalBytesPerCycle;
    } else if (direction == 1) {
      bandwidth_bytes_per_cycle = ODMACost::kBroadcastVerticalBytesPerCycle;
    } else {
      ICHECK(0) << "Unsupported broadcast direction in cost model: "
                << direction;
    }
    return ODMACost::kStartupLatency +
           ceil_div(total_bytes, bandwidth_bytes_per_cycle);
  }
  ICHECK(0) << "Unsupported ODMA op in cost model: " << call->op;
  return 0.0f;
}

struct VectorStmtFlopCost {
  double repeated{0.0f};
  double once{0.0f};
};

/**
 * \brief Recursive stmt-level analyzer for VectorCore flop cost.
 *
 * The current reuse policy is intentionally conservative:
 * - constants may be materialized once and reused later
 * - reusable expressions extracted from one expr are deduplicated only within
 *   that expr
 * - explicit BufferStore indices are deduplicated only within one store
 * - generic cross-stmt expression reuse is not modeled yet
 */
class VectorCoreFlopAnalyzer {
public:
  double Analyze(const Stmt &stmt) {
    VectorStmtFlopCost cost = AnalyzeStmt(stmt);
    return cost.once + cost.repeated;
  }

private:
  /**
   * \brief Analyze one whole expression and split its cost into repeated/once.
   *
   * Repeated cost models the arithmetic/load work that still belongs to the
   * expression execution itself. Once cost is reserved for values that can be
   * materialized once and reused later, including:
   * - constants that are first seen here
   * - reusable address expressions extracted from BufferLoad indices in this
   *   expression
   */
  VectorStmtFlopCost AnalyzeExpr(const PrimExpr &expr) {
    SunmmioExprAnalyzerV2 analyzer;
    analyzer.Analyze(expr);

    VectorStmtFlopCost cost;
    cost.repeated = analyzer.flops_;
    for (const PrimExpr &constant : analyzer.constants_) {
      if (!ContainsExpr(materialized_constants_, constant)) {
        materialized_constants_.push_back(constant);
        cost.once += VectorCoreCost::kConstantMaterializeFlops;
      }
    }

    tvm::ffi::Array<PrimExpr> reusable_exprs;
    for (const PrimExpr &arg : analyzer.args_) {
      PushUniqueExpr(&reusable_exprs, arg);
    }
    for (const PrimExpr &reusable_expr : reusable_exprs) {
      VectorStmtFlopCost reusable_cost = AnalyzeExpr(reusable_expr);
      cost.once += reusable_cost.once + reusable_cost.repeated;
    }
    return cost;
  }

  /**
   * \brief Estimate flop cost for one BufferStore.
   *
   * Reuse policy for the current implementation:
   * - the whole store value expression is analyzed through `AnalyzeExpr`
   * - constants are charged through `once` when first materialized
   * - locally deduplicated explicit store indices are charged through `once`
   * - ordinary expression subtrees are still charged locally through
   *   `repeated`, without cross-store common-subexpression reuse
   */
  VectorStmtFlopCost AnalyzeBufferStore(const BufferStoreNode &store) {
    VectorStmtFlopCost cost = AnalyzeExpr(store.value);
    cost.repeated += VectorCoreCost::kBufferStoreBaseFlops;

    tvm::ffi::Array<PrimExpr> index_exprs;
    for (const PrimExpr &index : store.indices) {
      PushUniqueExpr(&index_exprs, index);
    }
    for (const PrimExpr &index_expr : index_exprs) {
      VectorStmtFlopCost index_cost = AnalyzeExpr(index_expr);
      cost.once += index_cost.once + index_cost.repeated;
    }
    return cost;
  }

  static double AnalyzeEvaluate(const EvaluateNode &eval) {
    const auto *call = eval.value.as<CallNode>();
    ICHECK(call) << "VectorCore Evaluate must wrap a CallNode.";
    if (call->op.same_as(sunmmio_cumsum())) {
      auto source = NormalizeToBufferRegion(call->args[0]);
      // Each element is loaded and stored once. Each 128-lane segment
      // executes seven scan adds and one carry add.
      int64_t length = Downcast<IntImm>(source->region.back()->extent)->value;
      return length * (8 * VectorCoreCost::kAddSubFlops +
                       VectorCoreCost::kFirstLoadFlops +
                       VectorCoreCost::kBufferStoreBaseFlops);
    }
    if (call->op.same_as(Op::Get("tl.device_lib"))) {
      auto input = NormalizeToBufferRegion(call->args[1]);
      double elements = 1;
      for (const auto &range : input->region) {
        const auto *extent = range->extent.as<IntImmNode>();
        ICHECK(extent) << "Device library cost requires static region extents";
        elements *= extent->value;
      }
      if (call->args[0].as<StringImmNode>()->value == "topk") {
        const auto *k = call->args[4].as<IntImmNode>();
        // Conservative scan-per-selection estimate; the library can reuse
        // chunk summaries. Dynamic k uses the output capacity as an upper
        // bound.
        auto output = NormalizeToBufferRegion(call->args[2]);
        double rounds =
            k ? k->value
              : output->region.back()->extent.as<IntImmNode>()->value;
        return elements * rounds * VectorCoreCost::kReduceMinMaxFlops;
      }
      // A scheduling weight for a PWL refinement, not a measured latency.
      return elements *
             (2 * VectorCoreCost::kExp2Flops + 4 * VectorCoreCost::kMulFlops +
              VectorCoreCost::kAddSubFlops + VectorCoreCost::kCompareFlops +
              VectorCoreCost::kFirstLoadFlops +
              VectorCoreCost::kBufferStoreBaseFlops);
    }
    ICHECK(call->op == Op::Get("tl.vector_core_in_tile_reduce"))
        << "Unsupported VectorCore intrinsic in cost model: " << call->op;
    const auto *reduce_kind = call->args[0].as<StringImmNode>();
    ICHECK(reduce_kind)
        << "VectorCore Evaluate call must carry a StringImm reduce kind.";
    if (reduce_kind->value == "max" || reduce_kind->value == "min") {
      return VectorCoreCost::kReduceMinMaxFlops;
    }
    if (reduce_kind->value == "sum") {
      return VectorCoreCost::kReduceSumFlops;
    }
    ICHECK(0) << "Unsupported VectorCore reduce kind: " << reduce_kind->value;
    return 0.0f;
  }

  VectorStmtFlopCost AnalyzeStmt(const Stmt &stmt) {
    if (const auto *let = stmt.as<LetStmtNode>()) {
      VectorStmtFlopCost value_cost = AnalyzeExpr(let->value);
      VectorStmtFlopCost body_cost = AnalyzeStmt(let->body);
      return {value_cost.repeated + body_cost.repeated,
              value_cost.once + body_cost.once};
    }
    if (const auto *for_node = stmt.as<ForNode>()) {
      ICHECK(for_node->extent.as<IntImmNode>())
          << "VectorCore loop extent must be IntImm: " << stmt;
      VectorStmtFlopCost body_cost = AnalyzeStmt(for_node->body);
      return {body_cost.repeated * for_node->extent.as<IntImmNode>()->value,
              body_cost.once};
    }
    if (const auto *block_node = stmt.as<BlockRealizeNode>()) {
      return AnalyzeStmt(block_node->block->body);
    }
    if (const auto *seq_stmt = stmt.as<SeqStmtNode>()) {
      VectorStmtFlopCost cost;
      for (const Stmt &child : seq_stmt->seq) {
        VectorStmtFlopCost child_cost = AnalyzeStmt(child);
        cost.repeated += child_cost.repeated;
        cost.once += child_cost.once;
      }
      return cost;
    }
    if (const auto *if_stmt = stmt.as<IfThenElseNode>()) {
      // The condition is evaluated whenever the surrounding stmt executes,
      // so
      // its cost belongs to the current repeated context. Without branch
      // probability information, conservatively charge the more expensive
      // branch together with the condition.
      VectorStmtFlopCost cond_cost = AnalyzeExpr(if_stmt->condition);
      VectorStmtFlopCost then_cost = AnalyzeStmt(if_stmt->then_case);
      double branch_cost = then_cost.once + then_cost.repeated;
      if (if_stmt->else_case.defined()) {
        VectorStmtFlopCost else_cost = AnalyzeStmt(if_stmt->else_case.value());
        branch_cost =
            std::max(branch_cost, else_cost.once + else_cost.repeated);
      }
      return {cond_cost.repeated + branch_cost, cond_cost.once};
    }
    if (const auto *store = stmt.as<BufferStoreNode>()) {
      return AnalyzeBufferStore(*store);
    }
    if (const auto *eval = stmt.as<EvaluateNode>()) {
      return {AnalyzeEvaluate(*eval), 0.0f};
    }
    ICHECK(0) << "Unsupported VectorCore stmt in cost model: " << stmt;
    return {0.0f, 0.0f};
  }

  tvm::ffi::Array<PrimExpr> materialized_constants_;
};

double CostModel::EstimateVectorCoreDelay(const tir::Stmt &stmt) {
  /**
   * VectorCore delay is modeled from flop workload only. The recursive
   * analyzer walks both plain BufferStore loops and reduce blocks, and applies
   * only a conservative reuse policy:
   * - constants may be materialized once
   * - each expr may contribute reusable address expressions through `once`
   * - per-store index expressions are deduplicated locally
   * - generic cross-stmt expression reuse is intentionally not modeled yet
   */
  VectorCoreFlopAnalyzer analyzer;
  double delay = std::ceil(analyzer.Analyze(stmt) /
                           static_cast<int>(VectorCoreCost::kFlopsPerCycle));
  // A standalone scalar command reads the destination tile before updating a
  // lane. A store inside T.Tiles is already part of a vector command.
  if (stmt.as<BufferStoreNode>()) {
    delay += VectorCoreCost::kScalarTileReadCycles;
  }
  return delay;
}

double CostModel::EstimateDelay(DeviceType device_type, const tir::Stmt &stmt) {
  if (device_type == DeviceType::TensorCore) {
    return EstimateTensorCoreDelay(stmt);
  } else if (device_type == DeviceType::ODMA) {
    return EstimateODMADelay(stmt);
  } else if (device_type == DeviceType::VectorCore) {
    return EstimateVectorCoreDelay(stmt);
  }
  return 0.0f;
}

} // namespace tl
} // namespace tvm
