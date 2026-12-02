/*
 * Copyright (c) 2025 NVIDIA Corporation & Affiliates. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files
 * (the "Software"), to deal in the Software without restriction,
 * including without limitation the rights to use, copy, modify, merge,
 * publish, distribute, sublicense, and/or sell copies of the Software,
 * and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be
 * included in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,
 * EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY
 * CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,
 * TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
 * SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */

#include "Utilities.h"
#include "lib/Dialect/TritonGPU/Transforms/WarpSpecialization/PartitionAttrs.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/UB/IR/UBOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/ImplicitLocOpBuilder.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "nvidia/include/Dialect/NVWS/IR/Dialect.h"
#include "nvidia/include/Dialect/NVWS/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Utility.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/Transforms/Partition.h"
#include "triton/Dialect/TritonGPU/Transforms/PartitionBuilder.h"
#include "triton/Dialect/TritonGPU/Transforms/PipeliningUtility.h"
#include "triton/Dialect/TritonGPU/Transforms/Utility.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/Dialect.h"
#include "triton/Dialect/TritonNvidiaGPU/IR/TargetFeatures.h"
#include "triton/Dialect/TritonNvidiaGPU/Transforms/TMAUtilities.h"
#include "llvm/Support/ErrorHandling.h"

using namespace mlir::triton;
using namespace mlir::triton::gpu;
using namespace mlir::triton::nvidia_gpu;
using namespace mlir::triton::nvws;

#define DEBUG_TYPE "nvws-lower-aref"
#define DBGS() (llvm::dbgs() << "[" DEBUG_TYPE "]: ")
#define LDBG(X) LLVM_DEBUG(DBGS() << X << "\n")

namespace mlir {
namespace triton {

#define GEN_PASS_DEF_NVWSLOWERAREF
#include "nvidia/include/Dialect/NVWS/Transforms/Passes.h.inc"

namespace {

// ----------------------------------------------------------------------------

struct PartitionWsTagIds {
  std::optional<int> wsTag;
  SetVector<int> partitionIds;
};
std::optional<PartitionWsTagIds> getPartitionWsTagIds(Operation *op) {
  std::optional<PartitionWsTagIds> partitionWsTagIds;
  if (hasPartition(op)) {
    partitionWsTagIds =
        PartitionWsTagIds{std::nullopt, triton::gpu::getPartitionIds(op)};
    if (auto wsTag = getWarpSpecializeTag(op)) {
      partitionWsTagIds->wsTag = *wsTag;
    }
  }
  return partitionWsTagIds;
}

using PartitionSet = SetVector<int>;
void assignStageCluster(Operation *op,
                        std::optional<PartitionWsTagIds> partitionWsTagIds,
                        StageCluster stageCluster, OpBuilder &builder) {
  if (partitionWsTagIds) {
    setPartition(op, partitionWsTagIds->partitionIds);
    if (auto wsTag = partitionWsTagIds->wsTag) {
      setWarpSpecializeTag(op, *wsTag);
    }
    setStageCluster(builder, op, stageCluster);
  }
}

// An aref releases its buffer after MMA completion. An immutable allocation
// outside the loop can also be read across iterations without being refilled.
bool canReadAcrossIterations(Value v, scf::ForOp forOp) {
  while (Operation *def = v.getDefiningOp()) {
    if (isa<ArefPutEnterOp, ArefGetEnterOp, ArefBufferOp>(def))
      return true;
    if (!def->hasTrait<OpTrait::MemDescViewTrait>())
      break;
    v = def->getOperand(0);
  }
  return forOp.isDefinedOutsideOfLoop(v) &&
         !cast<MemDescType>(v.getType()).getMutableMemory();
}

void promoteToAsync(MMAv5OpInterface mma, unsigned defaultNumStages) {
  auto loop = mma->getParentOfType<scf::ForOp>();
  if (!loop || getNumStagesOrDefault(loop, defaultNumStages) <= 1)
    return;
  if (!canReadAcrossIterations(mma.getA(), loop) ||
      !canReadAcrossIterations(mma.getB(), loop))
    return;
  if (auto scaled = dyn_cast<TCGen5MMAScaledOp>(mma.getOperation()))
    if (!canReadAcrossIterations(scaled.getAScale(), loop) ||
        !canReadAcrossIterations(scaled.getBScale(), loop))
      return;
  mma.setIsAsync(true);
}

struct ArefValue {
  Value emptyMbars;
  Value fullMbars;
  int depth;
  SmallVector<Value> buffers;
};

Value getEmptyBarrier(PatternRewriter &rewriter, Location loc, ArefValue aref,
                      Value stage,
                      std::optional<PartitionWsTagIds> partitionWsTagIds,
                      StageCluster stageCluster) {
  auto barrier = createSingleBufferView(rewriter, aref.emptyMbars, stage);
  assignStageCluster(barrier.getDefiningOp(), partitionWsTagIds, stageCluster,
                     rewriter);
  return barrier;
}

Value getFullBarrier(PatternRewriter &rewriter, Location loc, ArefValue aref,
                     Value stage,
                     std::optional<PartitionWsTagIds> partitionWsTagIds,
                     StageCluster stageCluster) {
  auto barrier = createSingleBufferView(rewriter, aref.fullMbars, stage);
  assignStageCluster(barrier.getDefiningOp(), partitionWsTagIds, stageCluster,
                     rewriter);
  return barrier;
}

struct BarrierCount {
  int producerPendingCount{0};
  int consumerPendingCount{0};
};

SmallVector<AsyncOp> castAsyncOpAttrs(ArrayAttr opAttrs) {
  SmallVector<AsyncOp> kinds;
  for (auto asyncKind : opAttrs) {
    kinds.push_back(cast<AsyncOpAttr>(asyncKind).getValue());
  }
  return kinds;
}

BarrierCount getArrivalCount(ArefCreateOp op) {
  SetVector<int> producerGroups, consumerGroups;
  BarrierCount count;

  for (auto user : op->getUsers()) {
    if (!hasPartition(user))
      continue;
    auto partitionIds = getPartitionIds(user);

    if (auto putExitOp = dyn_cast<ArefPutExitOp>(user)) {
      assert(partitionIds.size() == 1 &&
             "aref producer must have exactly one partition");
      if (producerGroups.contains(partitionIds.front())) {
        continue;
      }
      producerGroups.insert(partitionIds.front());
      for (auto kind : castAsyncOpAttrs(putExitOp.getAsyncOps())) {
        switch (kind) {
        case AsyncOp::TC5MMA:
        case AsyncOp::TMALoad:
        case AsyncOp::NONE:
        case AsyncOp::CLC:
          count.producerPendingCount += 1;
          break;
        default:
          llvm_unreachable("unsupported producer kind");
        }
      }
    } else if (auto getExitOp = dyn_cast<ArefGetExitOp>(user)) {
      for (int partitionId : partitionIds) {
        if (!consumerGroups.insert(partitionId))
          continue;
        for (auto kind : castAsyncOpAttrs(getExitOp.getAsyncOps())) {
          switch (kind) {
          case AsyncOp::TC5MMA:
          case AsyncOp::WGMMA:
          case AsyncOp::NONE:
            count.consumerPendingCount += 1;
            break;
          default:
            llvm_unreachable("unsupported consumer kind");
          }
        }
      }
    }
  }
  // If the aref is not used within a warp-specialized loop, the pending counts
  // will be equal 0. Set them to 1.
  if (count.consumerPendingCount == 0)
    count.consumerPendingCount = 1;
  if (count.producerPendingCount == 0)
    count.producerPendingCount = 1;

  return count;
}

Value createBarriers(ImplicitLocOpBuilder &b1, ImplicitLocOpBuilder &b2,
                     int numBarriers, int arrivalCount) {
  Value barrierAlloc = createScalarAlloc(b1, b1.getI64Type(), numBarriers);
  for (unsigned i = 0; i < numBarriers; i++) {
    Value barrierView = createSingleBufferView(b1, barrierAlloc, i);
    InitBarrierOp::create(b1, barrierView, arrivalCount);
  }
  // Invalidate and deallocate the barriers.
  for (unsigned i = 0; i < numBarriers; i++) {
    Value barrierView = createSingleBufferView(b2, barrierAlloc, i);
    InvalBarrierOp::create(b2, barrierView);
  }
  LocalDeallocOp::create(b2, barrierAlloc);
  return barrierAlloc;
}

ArefValue createAndInitMbar(ArefCreateOp op, PatternRewriter &rewriter) {
  BarrierCount count = getArrivalCount(op);

  auto arefTy = op.getType();
  auto arefBufTypes = llvm::to_vector(llvm::map_range(
      arefTy.getBaseType(), [](Type type) { return cast<MemDescType>(type); }));
  auto depth = getArefDepth(arefBufTypes[0]);

  ImplicitLocOpBuilder b1(op->getLoc(), op), b2(op->getLoc(), op);
  b2.setInsertionPoint(op->getBlock()->getTerminator());

  auto emptyMbars = createBarriers(b1, b2, depth, count.consumerPendingCount);
  auto fullMbars = createBarriers(b1, b2, depth, count.producerPendingCount);

  return ArefValue{emptyMbars, fullMbars, static_cast<int>(depth),
                   op.getOperands()};
}

SmallVector<Value>
getSubViews(ArefValue arefVal, Value stage, Location loc, OpBuilder &rewriter,
            std::optional<PartitionWsTagIds> partitionWsTagIds,
            StageCluster stageCluster) {
  SmallVector<Value> views;
  for (auto buffer : arefVal.buffers) {
    auto memDescType = cast<MemDescType>(buffer.getType());
    if (isa<nvidia_gpu::TensorMemoryScalesEncodingAttr>(
            memDescType.getEncoding())) {
      // tmem scales encoding doesn't support multi-buffering, use buffer as-is
      views.push_back(buffer);
    } else {
      auto shape = memDescType.getShape();
      SmallVector<int64_t> tensorShape(shape.begin() + 1, shape.end());
      auto memDescTypeNew = MemDescType::get(
          tensorShape, memDescType.getElementType(), memDescType.getEncoding(),
          memDescType.getMemorySpace(), true);
      auto singleBuffer =
          MemDescIndexOp::create(rewriter, loc, memDescTypeNew, buffer, stage);
      assignStageCluster(singleBuffer, partitionWsTagIds, stageCluster,
                         rewriter);
      views.push_back(singleBuffer);
    }
  }

  return views;
}

void createTMALoad(triton::nvws::DescriptorLoadOp op, PatternRewriter &rewriter,
                   Value barrierAlloc, Value pred) {
  auto newLoadOp = triton::nvidia_gpu::AsyncTMACopyGlobalToLocalOp::create(
      rewriter, op.getLoc(), op.getDesc(), op.getIndices(), barrierAlloc,
      op.getResult(), pred, /*multicast=*/false, op.getCachePolicyAttr());
  assignStageCluster(newLoadOp, getPartitionWsTagIds(op), getStageCluster(op),
                     rewriter);
};

void createTMAGather(triton::nvws::DescriptorGatherOp op,
                     PatternRewriter &rewriter, Value barrierAlloc,
                     Value pred) {
  auto newGatherOp = triton::nvidia_gpu::AsyncTMAGatherOp::create(
      rewriter, op.getLoc(), op.getDesc(), op.getXOffsets(), op.getYOffset(),
      barrierAlloc, op.getResult(), pred);
  assignStageCluster(newGatherOp, getPartitionWsTagIds(op), getStageCluster(op),
                     rewriter);
}

void lowerTMALoad(ArefPutEnterOp op, Value fullBarrier,
                  PatternRewriter &rewriter, ArefValue arefVal) {
  auto loc = op.getLoc();
  int txCount = 0;
  // for now handle TMA loads in PutEnterOp
  SmallVector<Operation *> loadOps;
  for (auto buffer : op.getBuffers()) {
    for (auto user : buffer.getUsers()) {
      if (auto loadOp =
              dyn_cast<triton::nvws::DescriptorLoadOpInterface>(user)) {
        loadOps.push_back(loadOp);
        txCount += loadOp.getTxCount();
      }
    }
  }
  assert(loadOps.size() <= op.getBuffers().size());
  if (loadOps.empty())
    return;

  auto pred = arith::ConstantIntOp::create(rewriter, loc, 1, 1);
  assignStageCluster(pred, getPartitionWsTagIds(op), getStageCluster(op),
                     rewriter);
  auto expectOp = triton::nvidia_gpu::BarrierExpectOp::create(
      rewriter, loc, fullBarrier, txCount, pred);
  assignStageCluster(expectOp, getPartitionWsTagIds(op), getStageCluster(op),
                     rewriter);

  for (auto loadOp : loadOps) {
    rewriter.setInsertionPoint(loadOp);
    if (auto descLoad = dyn_cast<triton::nvws::DescriptorLoadOp>(loadOp)) {
      createTMALoad(descLoad, rewriter, fullBarrier, pred);
    } else if (auto descGather =
                   dyn_cast<triton::nvws::DescriptorGatherOp>(loadOp)) {
      createTMAGather(descGather, rewriter, fullBarrier, pred);
    } else {
      llvm_unreachable("Unknown load op");
    }
    loadOp->erase();
  }
}

void lowerCLC(ArefPutEnterOp op, Value fullBarrier, PatternRewriter &rewriter) {
  SmallVector<nvws::CLCTryCancelOp> clcOps;
  for (Value buffer : op.getBuffers()) {
    for (Operation *user : buffer.getUsers()) {
      if (auto clc = dyn_cast<nvws::CLCTryCancelOp>(user))
        clcOps.push_back(clc);
    }
  }
  assert(clcOps.size() == 1 && "expected one CLC producer per response aref");
  auto clc = clcOps.front();
  auto pred = arith::ConstantIntOp::create(rewriter, clc.getLoc(), 1, 1);
  assignStageCluster(pred, getPartitionWsTagIds(clc), getStageCluster(clc),
                     rewriter);
  auto expect = nvidia_gpu::BarrierExpectOp::create(rewriter, clc.getLoc(),
                                                    fullBarrier, 16, pred);
  assignStageCluster(expect, getPartitionWsTagIds(clc), getStageCluster(clc),
                     rewriter);
  auto issue = nvidia_gpu::CLCTryCancelOp::create(rewriter, clc.getLoc(),
                                                  clc.getResult(), fullBarrier);
  assignStageCluster(issue, getPartitionWsTagIds(clc), getStageCluster(clc),
                     rewriter);
  clc.erase();
}

void insertWaitOp(PatternRewriter &rewriter, Operation *op, Value barrier,
                  Value phase, Value stage) {
  auto waitOp = WaitBarrierOp::create(rewriter, op->getLoc(), barrier, phase);
  assignStageCluster(waitOp, getPartitionWsTagIds(op), getStageCluster(op),
                     rewriter);
}

void rewritePutEnterOp(ArefPutEnterOp op, PatternRewriter &rewriter,
                       ArefValue arefVal) {
  auto loc = op.getLoc();
  rewriter.setInsertionPointAfter(op);

  // get empty barrier at a given stage
  Value emptyBarrier =
      getEmptyBarrier(rewriter, loc, arefVal, op.getStage(),
                      getPartitionWsTagIds(op), getStageCluster(op));

  insertWaitOp(rewriter, op, emptyBarrier, op.getPhase(), op.getStage());
  auto views = getSubViews(arefVal, op.getStage(), loc, rewriter,
                           getPartitionWsTagIds(op), getStageCluster(op));
  assert(views.size() == op.getBuffers().size());

  // Use the token to find the matching enter / exit pair
  //   %bufs:n, %token = aref_put.enter %aref[%enter_idx]
  //   tma_load %bufs[0]
  //   ..
  //   tma_load %bufs[n-1]
  //   aref_put.exit %aref[%exit_idx], %token
  ArefPutExitOp exitOp;
  for (auto user : op.getToken().getUsers()) {
    if (auto op = dyn_cast<ArefPutExitOp>(user)) {
      exitOp = op;
      break;
    }
  }
  if (!exitOp)
    return;
  assert(exitOp.getAref() == op.getAref() &&
         "Expecting matching Aref on the ArefPutExitOp");

  auto asyncKinds = castAsyncOpAttrs(exitOp.getAsyncOps());
  auto hasTMA = [](AsyncOp kind) { return kind == AsyncOp::TMALoad; };
  auto hasCLC = [](AsyncOp kind) { return kind == AsyncOp::CLC; };

  if (llvm::any_of(asyncKinds, hasTMA)) {
    Value fullBarrier =
        getFullBarrier(rewriter, loc, arefVal, op.getStage(),
                       getPartitionWsTagIds(op), getStageCluster(op));
    lowerTMALoad(op, fullBarrier, rewriter, arefVal);
  }

  if (llvm::any_of(asyncKinds, hasCLC)) {
    Value fullBarrier =
        getFullBarrier(rewriter, loc, arefVal, op.getStage(),
                       getPartitionWsTagIds(op), getStageCluster(op));
    lowerCLC(op, fullBarrier, rewriter);
  }

  for (auto [oldBuffer, view] : llvm::zip(op.getBuffers(), views)) {
    oldBuffer.replaceAllUsesWith(view);
  }
}

static MemDescType getAsMutable(MemDescType type) {
  return MemDescType::get(type.getShape(), type.getElementType(),
                          type.getEncoding(), type.getMemorySpace(),
                          /*mutableMemory=*/true);
}

static void propagateMutability(Value value) {
  for (Operation *user : value.getUsers()) {
    if (user->hasTrait<OpTrait::MemDescViewTrait>()) {
      user->getResult(0).setType(
          getAsMutable(cast<MemDescType>(user->getResult(0).getType())));
      propagateMutability(user->getResult(0));
    }
  }
}

void rewriteGetEnterOp(ArefGetEnterOp op, PatternRewriter &rewriter,
                       ArefValue arefVal) {
  auto loc = op.getLoc();
  rewriter.setInsertionPointAfter(op);

  Value fullBarrier =
      getFullBarrier(rewriter, loc, arefVal, op.getStage(),
                     getPartitionWsTagIds(op), getStageCluster(op));
  insertWaitOp(rewriter, op, fullBarrier, op.getPhase(), op.getStage());
  auto views = getSubViews(arefVal, op.getStage(), loc, rewriter,
                           getPartitionWsTagIds(op), getStageCluster(op));
  assert(views.size() == op.getBuffers().size());

  for (auto [oldBuffer, view] : llvm::zip(op.getBuffers(), views)) {
    oldBuffer.replaceAllUsesWith(view);
    // Before aref lowering, memdesc_trans consumes an immutable buffer from
    // a get enter op. After lowering, all buffers are mutable.
    propagateMutability(view);
  }
}

void rewriteArefBufferOp(ArefBufferOp op, PatternRewriter &rewriter,
                         ArefValue arefVal) {
  auto loc = op->getLoc();
  rewriter.setInsertionPointAfter(op);
  auto views = getSubViews(arefVal, op.getStage(), loc, rewriter,
                           getPartitionWsTagIds(op), getStageCluster(op));
  assert(views.size() == op.getBuffers().size());
  for (int i = 0; i < op.getBuffers().size(); ++i)
    op.getBuffers()[i].replaceAllUsesWith(views[i]);
}

void insertArriveBarrier(Location loc, ArrayRef<AsyncOp> asyncOps,
                         PatternRewriter &rewriter, Value mbar,
                         std::optional<PartitionWsTagIds> partitionWsTagIds,
                         StageCluster stageCluster) {
  for (auto asyncOpEnum : asyncOps) {
    Operation *arriveOp = {};
    switch (asyncOpEnum) {
    case AsyncOp::NONE:
    case AsyncOp::WGMMA:
      arriveOp = nvidia_gpu::ArriveBarrierOp::create(rewriter, loc, mbar, 1);
      break;
    case AsyncOp::TC5MMA:
    case AsyncOp::TMEMCopy:
      arriveOp = nvidia_gpu::TCGen5CommitOp::create(rewriter, loc, mbar,
                                                    Value(), ValueRange{});
      break;
    case AsyncOp::TMALoad:
    case AsyncOp::CLC:
      // nothing to do, the arrive is done by HW
      break;
    case AsyncOp::CpAsync:
    default:
      llvm_unreachable("unknown async op");
    }
    if (arriveOp)
      assignStageCluster(arriveOp, partitionWsTagIds, stageCluster, rewriter);
  }
}

void rewritePutExitOp(ArefPutExitOp op, PatternRewriter &rewriter,
                      ArefValue arefVal) {
  auto loc = op->getLoc();
  auto stageCluster = getStageCluster(op);
  auto asyncKinds = castAsyncOpAttrs(op.getAsyncOps());
  rewriter.setInsertionPointAfter(op);

  bool needFence = [&]() {
    bool isGenericProxy = llvm::any_of(
        asyncKinds, [](AsyncOp kind) { return kind == AsyncOp::NONE; });
    if (!isGenericProxy) {
      return false;
    }
    auto tmem = TensorMemorySpaceAttr::get(op.getContext());
    auto arefType = cast<ArefType>(op.getAref().getType());
    // Currently we assume that an aref does not contain both SMEM and TMEM.
    // So checking only the first buffer is fine.
    auto arefBufType = cast<MemDescType>(arefType.getBaseType()[0]);
    if (arefBufType.getMemorySpace() == tmem) {
      return false;
    }
    for (auto arefUser : op.getAref().getUsers()) {
      if (auto getExit = dyn_cast<ArefGetExitOp>(arefUser)) {
        bool isConsumerMMAv5 =
            llvm::any_of(castAsyncOpAttrs(getExit.getAsyncOps()),
                         [](AsyncOp kind) { return kind == AsyncOp::TC5MMA; });
        if (isConsumerMMAv5) {
          return true;
        }
      }
    }
    return false;
  }();

  if (needFence) {
    auto fence = FenceAsyncSharedOp::create(rewriter, loc, /*bCluster=*/false);
    assignStageCluster(fence, getPartitionWsTagIds(op), stageCluster, rewriter);
  }

  Value fullBarrier =
      getFullBarrier(rewriter, loc, arefVal, op.getStage(),
                     getPartitionWsTagIds(op), getStageCluster(op));
  insertArriveBarrier(loc, castAsyncOpAttrs(op.getAsyncOps()), rewriter,
                      fullBarrier, getPartitionWsTagIds(op),
                      getStageCluster(op));
}

void rewriteGetExitOp(ArefGetExitOp op, PatternRewriter &rewriter,
                      ArefValue arefVal) {
  auto loc = op->getLoc();
  auto stageCluster = getStageCluster(op);
  auto asyncKinds = castAsyncOpAttrs(op.getAsyncOps());
  rewriter.setInsertionPointAfter(op);

  bool needFence = [&]() {
    bool isGenericProxy = llvm::any_of(
        asyncKinds, [](AsyncOp kind) { return kind == AsyncOp::NONE; });
    if (!isGenericProxy) {
      return false;
    }
    for (auto arefUser : op.getAref().getUsers()) {
      if (auto putExit = dyn_cast<ArefPutExitOp>(arefUser)) {
        bool isProducerTMA =
            llvm::any_of(castAsyncOpAttrs(putExit.getAsyncOps()),
                         [](AsyncOp kind) { return kind == AsyncOp::TMALoad; });
        if (isProducerTMA) {
          return true;
        }
      }
    }
    return false;
  }();

  if (needFence) {
    auto fence = FenceAsyncSharedOp::create(rewriter, loc, /*bCluster=*/false);
    assignStageCluster(fence, getPartitionWsTagIds(op), stageCluster, rewriter);
  }

  Value emptyBarrier =
      getEmptyBarrier(rewriter, loc, arefVal, op.getStage(),
                      getPartitionWsTagIds(op), getStageCluster(op));
  insertArriveBarrier(loc, asyncKinds, rewriter, emptyBarrier,
                      getPartitionWsTagIds(op), stageCluster);
}

DenseSet<MMAv5OpInterface> getAsyncMMAv5Consumers(Value aref) {
  DenseSet<MMAv5OpInterface> mmav5Ops;
  for (auto arefUser : aref.getUsers()) {
    if (auto getEnter = dyn_cast<ArefGetEnterOp>(arefUser)) {
      if (hasPartition(getEnter) && getPartitionIds(getEnter).front() == 0) {
        // Ignore mmav5 ops in the default partition. They are not warp
        // specialized.
        continue;
      }

      SmallVector<OpOperand *> worklist;
      for (OpOperand &use : getEnter->getUses())
        worklist.push_back(&use);
      DenseSet<OpOperand *> visited;
      while (!worklist.empty()) {
        OpOperand *use = worklist.pop_back_val();
        if (!visited.insert(use).second)
          continue;
        Operation *consumer = use->getOwner();
        if (auto mmav5 = dyn_cast<MMAv5OpInterface>(consumer)) {
          mmav5Ops.insert(mmav5);
        } else if (auto yieldOp = dyn_cast<scf::YieldOp>(consumer)) {
          if (auto forOp = dyn_cast<scf::ForOp>(yieldOp->getParentOp())) {
            for (OpOperand &iterUse :
                 forOp.getRegionIterArgs()[use->getOperandNumber()].getUses())
              worklist.push_back(&iterUse);
          } else if (auto ifOp = dyn_cast<scf::IfOp>(yieldOp->getParentOp())) {
            for (OpOperand &resUse :
                 ifOp.getResult(use->getOperandNumber()).getUses())
              worklist.push_back(&resUse);
          }
        } else if (consumer->hasTrait<OpTrait::MemDescViewTrait>()) {
          for (OpOperand &viewUse : consumer->getUses())
            worklist.push_back(&viewUse);
        } else if (auto forOp = consumer->getParentOfType<scf::ForOp>()) {
          // Collect the MMAs themselves: the top-level users returned here are
          // their ancestors in the loop body, e.g. an scf.if around the MMA.
          getTopLevelUsersInLoop(consumer, forOp, [&](Operation *user) {
            auto mmav5 = dyn_cast<MMAv5OpInterface>(user);
            if (mmav5)
              mmav5Ops.insert(mmav5);
            return bool(mmav5);
          });
        }
      }
    }
  }
  return mmav5Ops;
}

class LowerArefCreate : public OpRewritePattern<ArefCreateOp> {
public:
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ArefCreateOp op,
                                PatternRewriter &rewriter) const override {
    auto aref = createAndInitMbar(op, rewriter);
    SetVector<Operation *> opToDelete;
    opToDelete.insert(op.getOperation());

    for (auto userOp : op->getUsers()) {
      opToDelete.insert(userOp);
      if (auto user = dyn_cast<ArefPutEnterOp>(userOp)) {
        rewritePutEnterOp(user, rewriter, aref);
      } else if (auto user = dyn_cast<ArefGetEnterOp>(userOp)) {
        rewriteGetEnterOp(user, rewriter, aref);
      } else if (auto user = dyn_cast<ArefPutExitOp>(userOp)) {
        rewritePutExitOp(user, rewriter, aref);
      } else if (auto user = dyn_cast<ArefGetExitOp>(userOp)) {
        rewriteGetExitOp(user, rewriter, aref);
      } else if (auto user = dyn_cast<ArefBufferOp>(userOp)) {
        rewriteArefBufferOp(user, rewriter, aref);
      } else {
        llvm_unreachable("users of aref can only be ArefPut or ArefGet");
      }
    }

    auto sorted = topologicalSort(opToDelete);
    OpBuilder b(op);
    auto replToken =
        ub::PoisonOp::create(b, op.getLoc(), b.getType<AsyncTokenType>());
    for (auto op : sorted) {
      if (auto enterOp = dyn_cast<ArefPutEnterOp>(op))
        enterOp.getToken().replaceAllUsesWith(replToken);
      else if (auto enterOp = dyn_cast<ArefGetEnterOp>(op))
        enterOp.getToken().replaceAllUsesWith(replToken);
    }
    for (auto it = sorted.rbegin(); it != sorted.rend(); ++it)
      rewriter.eraseOp(*it);

    return success();
  }
};

bool isProducerLoad(ArefCreateOp arefOp) {
  for (auto user : arefOp.getResult().getUsers()) {
    if (auto putOp = dyn_cast<ArefPutEnterOp>(user)) {
      if (llvm::any_of(putOp->getUsers(), [](auto user) {
            return isa<triton::nvws::DescriptorLoadOpInterface>(user);
          })) {
        return true;
      }
    }
  }
  return false;
}

bool isSharedMemoryAref(ArefCreateOp arefOp) {
  if (arefOp.getOperands().empty())
    return false;
  for (Value opnd : arefOp.getOperands()) {
    auto alloc = opnd.getDefiningOp<LocalAllocOp>();
    if (!alloc || !alloc.isSharedMemoryAlloc())
      return false;
  }
  return true;
}

// Returns true when `arefOp` stages a register-produced tensor into shared
// memory inside a loop (via LocalStoreOp) for consumption by an async MMAv5 op
// in another partition.
bool isProducerLocalStoreForMMA(ArefCreateOp arefOp, int numStages) {
  if (numStages <= 1 || isProducerLoad(arefOp) || !isSharedMemoryAref(arefOp))
    return false;
  // Preserve any aref that was already multi-buffered upstream.
  if (getArefDepth(cast<MemDescType>(arefOp.getOperand(0).getType())) > 1)
    return false;

  bool hasInLoopLocalStore = false;
  for (Operation *user : arefOp.getResult().getUsers()) {
    auto putOp = dyn_cast<ArefPutEnterOp>(user);
    if (!putOp)
      continue;
    auto loop = putOp->getParentOfType<LoopLikeOpInterface>();
    if (!loop)
      continue;
    if (auto forOp = dyn_cast<scf::ForOp>(loop.getOperation())) {
      if (getNumStagesOrDefault(forOp, numStages) <= 1)
        return false;
    }
    for (Value buf : putOp.getBuffers()) {
      if (llvm::any_of(buf.getUsers(),
                       [](Operation *u) { return isa<LocalStoreOp>(u); })) {
        hasInLoopLocalStore = true;
      }
    }
  }
  if (!hasInLoopLocalStore)
    return false;

  return !getAsyncMMAv5Consumers(arefOp.getResult()).empty();
}

// Returns the actual shared memory allocation size in bytes for `memDescTy`,
// matching AllocationAnalysis::getExplicitValueSize.
size_t getMemDescAllocBytes(MemDescType memDescTy) {
  int64_t numElems = triton::gpu::getAllocationElems(memDescTy.getEncoding(),
                                                     memDescTy.getAllocShape());
  if (auto padded = triton::gpu::getPaddedEncoding(memDescTy.getEncoding()))
    numElems = padded.getPaddedSize({numElems});
  return static_cast<size_t>(
      numElems * getIntOrFloatOrPtrBitWidth(memDescTy.getElementType()) / 8);
}

// Returns the exact shared memory bytes for `arefOp` at `depth` stages,
// including all buffers and the 2 mbarrier slots (empty + full) per stage.
size_t getArefTotalBytes(ArefCreateOp arefOp, int depth) {
  size_t bytes = 0;
  for (Value opnd : arefOp.getOperands()) {
    auto bufTy = cast<MemDescType>(opnd.getType());
    auto resizedTy = getMultiBufferedType(
        getBufferViewType(bufTy, /*mutableMemory=*/true), depth);
    bytes += getMemDescAllocBytes(resizedTy);
  }
  // Account for emptyMbars and fullMbars (8 bytes each per stage).
  bytes += 16 * static_cast<size_t>(depth);
  return bytes;
}

// Returns the producer partition ID of `arefOp` if unique, else std::nullopt.
std::optional<int> getSingleProducerPartition(ArefCreateOp arefOp) {
  std::optional<int> partition;
  for (Operation *user : arefOp.getResult().getUsers()) {
    auto putOp = dyn_cast<ArefPutEnterOp>(user);
    if (!putOp || !hasPartition(putOp))
      continue;
    auto ids = getPartitionIds(putOp);
    if (ids.size() != 1)
      return std::nullopt;
    if (partition && *partition != ids.front())
      return std::nullopt;
    partition = ids.front();
  }
  return partition;
}

// Returns the enclosing loop of `arefOp`'s put-enter ops if unique.
Operation *getSingleProducerLoop(ArefCreateOp arefOp) {
  Operation *enclosingLoop = nullptr;
  for (Operation *user : arefOp.getResult().getUsers()) {
    auto putOp = dyn_cast<ArefPutEnterOp>(user);
    if (!putOp)
      continue;
    auto loop = putOp->getParentOfType<LoopLikeOpInterface>();
    if (!loop)
      return nullptr;
    if (enclosingLoop && enclosingLoop != loop.getOperation())
      return nullptr;
    enclosingLoop = loop.getOperation();
  }
  return enclosingLoop;
}

// Updates `minDepth` from the loop.stage span of a token-paired enter/exit op.
// Returns false if enter/exit are not in the same block or have incompatible
// stage annotations.
bool updateMinDonorDepth(Operation *enterOp, Operation *exitOp, int &minDepth) {
  if (!enterOp || enterOp->getBlock() != exitOp->getBlock())
    return false;
  auto enterStage =
      enterOp->getAttrOfType<IntegerAttr>(triton::kLoopStageAttrName);
  auto exitStage =
      exitOp->getAttrOfType<IntegerAttr>(triton::kLoopStageAttrName);
  if (bool(enterStage) != bool(exitStage))
    return false;
  if (enterStage) {
    int64_t span = exitStage.getInt() - enterStage.getInt();
    if (span < 0)
      return false;
    minDepth = std::max<int>(minDepth, static_cast<int>(span) + 1);
  }
  return true;
}

// Returns the minimum deadlock-free pipeline depth when `tmaAref` is a
// TMA-loaded shared-memory aref whose only consumer is a single-use
// LocalLoadOp (AsyncOp::NONE) in one of `targetPartitions` directly inside
// `targetLoop`, or std::nullopt if `tmaAref` is ineligible to donate stages.
// Because InsertAref places the empty barrier release immediately after a
// single-use LocalLoadOp into registers (before compute and MMA), trading
// excess pipeline slots above the enter/exit loop.stage span to double-buffer
// a downstream register-produced MMA operand in the same loop preserves
// overlap without deadlock when shared memory is tight.
std::optional<int>
getLocalLoadOnlyTmaMinDepth(ArefCreateOp tmaAref,
                            const DenseSet<int> &targetPartitions,
                            Operation *targetLoop) {
  if (!isProducerLoad(tmaAref) || !isSharedMemoryAref(tmaAref))
    return std::nullopt;
  if (getSingleProducerLoop(tmaAref) != targetLoop)
    return std::nullopt;
  if (!getAsyncMMAv5Consumers(tmaAref.getResult()).empty())
    return std::nullopt;

  bool hasGetEnter = false;
  bool hasGetExit = false;
  int minDepth = 1;
  for (Operation *user : tmaAref.getResult().getUsers()) {
    if (isa<ArefBufferOp>(user))
      return std::nullopt;
    if (auto putEnter = dyn_cast<ArefPutEnterOp>(user)) {
      if (putEnter->getParentOp() != targetLoop)
        return std::nullopt;
    } else if (auto putExit = dyn_cast<ArefPutExitOp>(user)) {
      if (putExit->getParentOp() != targetLoop)
        return std::nullopt;
      if (!updateMinDonorDepth(
              putExit.getToken().getDefiningOp<ArefPutEnterOp>(), putExit,
              minDepth))
        return std::nullopt;
    } else if (auto getEnter = dyn_cast<ArefGetEnterOp>(user)) {
      if (getEnter->getParentOp() != targetLoop)
        return std::nullopt;
      if (!hasPartition(getEnter))
        return std::nullopt;
      auto ids = getPartitionIds(getEnter);
      if (ids.size() != 1 || !targetPartitions.contains(ids.front()))
        return std::nullopt;
      for (Value buf : getEnter.getBuffers()) {
        if (!buf.hasOneUse() || !isa<LocalLoadOp>(*buf.getUsers().begin()))
          return std::nullopt;
      }
      hasGetEnter = true;
    } else if (auto getExit = dyn_cast<ArefGetExitOp>(user)) {
      if (getExit->getParentOp() != targetLoop)
        return std::nullopt;
      if (!hasPartition(getExit))
        return std::nullopt;
      auto ids = getPartitionIds(getExit);
      if (ids.size() != 1 || !targetPartitions.contains(ids.front()))
        return std::nullopt;
      auto kinds = castAsyncOpAttrs(getExit.getAsyncOps());
      if (kinds.empty() ||
          !llvm::all_of(kinds, [](AsyncOp k) { return k == AsyncOp::NONE; }))
        return std::nullopt;
      if (!updateMinDonorDepth(
              getExit.getToken().getDefiningOp<ArefGetEnterOp>(), getExit,
              minDepth))
        return std::nullopt;
      hasGetExit = true;
    }
  }
  if (!hasGetEnter || !hasGetExit)
    return std::nullopt;
  return minDepth;
}

// Returns a conservative shared-memory capacity (bytes) for the module's target
// architecture, leaving headroom for mbarrier/alignment overhead.
size_t getTargetMaxSharedMemoryBytes(ModuleOp m) {
  constexpr size_t kSafetyReserveBytes = 2048;
  auto targetAttr = m->getAttrOfType<StringAttr>(triton::gpu::AttrTargetName);
  if (!targetAttr) {
    // Unit tests without ttg.target default to Hopper/Blackwell opt-in
    // capacity.
    return 227 * 1024 - kSafetyReserveBytes;
  }
  int cc = TargetFeatures::fromModuleOp(m).getComputeCapability();
  if (cc / 10 == 12)
    return 99 * 1024 - kSafetyReserveBytes;
  if (cc >= 90)
    return 227 * 1024 - kSafetyReserveBytes;
  return 163 * 1024 - kSafetyReserveBytes;
}

void multiBufferAref(
    const SmallVector<std::pair<ArefCreateOp, int>> &arefDepths) {
  SmallVector<Operation *> allocsToErase;
  for (auto [arefOp, targetDepth] : arefDepths) {
    SmallVector<Value> allocOps;
    SmallVector<Type> arefTypes;

    bool eligible = true;
    for (auto opnd : arefOp.getOperands()) {
      if (!opnd.getDefiningOp() || isa<TMEMAllocOp>(opnd.getDefiningOp())) {
        eligible = false;
      }
    }

    if (!eligible) {
      continue;
    }

    int curDepth =
        getArefDepth(cast<MemDescType>(arefOp.getOperand(0).getType()));
    if (curDepth == targetDepth)
      continue;

    OpBuilder builder(arefOp);
    for (auto opnd : arefOp.getOperands()) {
      auto oldAlloc = opnd.getDefiningOp();
      auto arefBufType = cast<MemDescType>(opnd.getType());
      arefBufType = getMultiBufferedType(getBufferViewType(arefBufType, true),
                                         targetDepth);
      Operation *newAlloc = triton::nvws::createAlloc(
          builder, oldAlloc->getLoc(), arefBufType, Value());
      allocOps.push_back(newAlloc->getResult(0));
      arefTypes.push_back(arefBufType);
      oldAlloc->replaceAllUsesWith(newAlloc);
      allocsToErase.push_back(oldAlloc);
    }

    auto newAref =
        createArefCreateOp(builder, arefTypes, allocOps, arefOp.getLoc());

    arefOp.getResult().replaceAllUsesWith(newAref.getResult());
    arefOp.erase();
  }

  for (auto alloc : allocsToErase) {
    alloc->erase();
  }
}

template <typename EnterOp, typename ExitOp>
ExitOp createCombinedArefOps(SmallVector<EnterOp> &enterOps,
                             SmallVector<ExitOp> &exitOps, ArefCreateOp aref,
                             OpBuilder &builder,
                             Operation *combinedEnterInsertPoint = nullptr) {
  auto firstEnter = *llvm::min_element(enterOps, [](EnterOp a, EnterOp b) {
    assert(a->getBlock() == b->getBlock());
    return a->isBeforeInBlock(b);
  });

  auto lastExit = *llvm::max_element(exitOps, [](ExitOp a, ExitOp b) {
    assert(a->getBlock() == b->getBlock());
    return a->isBeforeInBlock(b);
  });

  SmallVector<Type> arefEnterBuffers;
  for (auto enterOp : enterOps) {
    arefEnterBuffers.push_back(enterOp.getResult(0).getType());
  }

  llvm::SmallSetVector<Attribute, 5> opAttrsSet;
  for (ExitOp exitOp : exitOps) {
    opAttrsSet.insert(exitOp.getAsyncOps().begin(), exitOp.getAsyncOps().end());
  }

  builder.setInsertionPointAfter(aref);
  auto zero = arith::ConstantIntOp::create(builder, aref.getLoc(), 0, 32);
  assignStageCluster(zero, getPartitionWsTagIds(firstEnter),
                     getStageCluster(firstEnter), builder);

  if (combinedEnterInsertPoint) {
    // Combined get enter must be placed after combined put enter
    builder.setInsertionPointAfter(combinedEnterInsertPoint);
  } else {
    builder.setInsertionPoint(firstEnter);
  }
  auto combinedEnter =
      EnterOp::create(builder, firstEnter.getLoc(), arefEnterBuffers,
                      builder.getType<AsyncTokenType>(), aref, zero, zero);
  assignStageCluster(combinedEnter, getPartitionWsTagIds(firstEnter),
                     getStageCluster(firstEnter), builder);

  builder.setInsertionPoint(lastExit);
  llvm::SmallVector<Attribute> AsyncOpAttrs(opAttrsSet.begin(),
                                            opAttrsSet.end());
  auto combinedExit = ExitOp::create(builder, firstEnter.getLoc(), aref,
                                     combinedEnter.getToken(), zero,
                                     builder.getArrayAttr(AsyncOpAttrs));
  assignStageCluster(combinedExit, getPartitionWsTagIds(lastExit),
                     getStageCluster(lastExit), builder);

  std::function<void(Operation *, Operation *)> moveUserAfter =
      [&](Operation *op, Operation *target) {
        auto curBlock = target->getBlock();
        for (auto user : op->getUsers()) {
          auto userOp = curBlock->findAncestorOpInBlock(*user);
          if (userOp->isBeforeInBlock(target)) {
            userOp->moveAfter(target);
            moveUserAfter(userOp, userOp);
          }
        }
      };

  for (auto [idx, enterOp] : llvm::enumerate(enterOps)) {
    moveUserAfter(enterOp, combinedEnter);
    enterOp.getBuffers()[0].replaceAllUsesWith(combinedEnter.getBuffers()[idx]);
  }

  return combinedExit;
}

SmallVector<Operation *> findSharedMemorySinkOps(Value value) {
  SmallVector<Operation *> sinkOps;
  for (Operation *user : value.getUsers()) {
    if (isa<MMAv5OpInterface, LocalLoadOp>(user)) {
      sinkOps.push_back(user);
    } else if (user->hasTrait<OpTrait::MemDescViewTrait>()) {
      auto rec = findSharedMemorySinkOps(user->getResult(0));
      sinkOps.insert(sinkOps.end(), rec.begin(), rec.end());
    }
  }
  return sinkOps;
}

Operation *getDominantConsumer(ArefGetEnterOp getEnterOp, Block &container,
                               DominanceInfo &domInfo) {
  assert(getEnterOp->getNumResults() && "Expect a single-result ArefGenterOp");
  auto buf = getEnterOp->getResult(0);
  SmallVector<Operation *> sinkOps = findSharedMemorySinkOps(buf);
  if (sinkOps.empty()) {
    return nullptr;
  }
  Operation *liveBeforeOp = findNearestCommonDominator(sinkOps, domInfo);
  return container.findAncestorOpInBlock(*liveBeforeOp);
}

// This is an optimization to combine arefs for TMA load into one, so that
// barrier arrive and wait are coalesced.
void combineArefs(scf::ForOp loop) {
  // We combine getEnterOps in the same loop body, not across a loop.
  auto getEnterOps = loop.getOps<ArefGetEnterOp>();

  // Arefs whose get-enter ops share the same dominant consumer can be combined
  DominanceInfo domInfo(loop);
  llvm::DenseMap<std::pair<Operation *, int>, SmallVector<ArefGetEnterOp>>
      liveBeforeGroups;
  for (auto getEnterOp : getEnterOps) {
    if (auto liveBeforeOp =
            getDominantConsumer(getEnterOp, *loop.getBody(), domInfo)) {
      assert(hasPartition(getEnterOp));
      auto partitionIds = getPartitionIds(getEnterOp);
      assert(partitionIds.size() == 1);
      liveBeforeGroups[{liveBeforeOp, partitionIds.front()}].push_back(
          getEnterOp);
    }
  }

  for (auto getEnterOps : llvm::make_second_range(liveBeforeGroups)) {
    if (getEnterOps.size() == 1) {
      continue;
    }

    SmallVector<ArefCreateOp> arefs;
    for (auto getEnterOp : getEnterOps) {
      arefs.push_back(cast<ArefCreateOp>(getEnterOp.getAref().getDefiningOp()));
    }

    SmallVector<ArefPutEnterOp> putEnterOps;
    SmallVector<ArefPutExitOp> putExitOps;
    SmallVector<ArefGetExitOp> getExitOps;
    SmallVector<int> producerGroupIds;
    for (auto aref : arefs) {
      for (auto user : aref->getUsers()) {
        if (auto putEnterOp = dyn_cast<ArefPutEnterOp>(user)) {
          putEnterOps.push_back(putEnterOp);
          producerGroupIds.push_back(getPartitionIds(putEnterOp).front());
        } else if (auto putExitOp = dyn_cast<ArefPutExitOp>(user)) {
          putExitOps.push_back(putExitOp);
        } else if (auto getExitOp = dyn_cast<ArefGetExitOp>(user)) {
          getExitOps.push_back(getExitOp);
        }
      }
    }

    // Producer arefs must be in the same partition.
    if (llvm::any_of(producerGroupIds,
                     [&](auto id) { return id != producerGroupIds[0]; })) {
      continue;
    }

    SmallVector<Type> arefBufTypes;
    SmallVector<Value> arefBufs;
    for (auto aref : arefs) {
      arefBufTypes.push_back(aref.getOperands()[0].getType());
      arefBufs.push_back(aref.getOperands()[0]);
    }

    // set insertion point at the last aref_create
    auto lastAref = *llvm::max_element(arefs, [](auto a, auto b) {
      assert(a->getBlock() == b->getBlock());
      return a->isBeforeInBlock(b);
    });

    OpBuilder builder(lastAref);
    auto aref =
        createArefCreateOp(builder, arefBufTypes, arefBufs, lastAref->getLoc());

    auto combinedPutExit =
        createCombinedArefOps(putEnterOps, putExitOps, aref, builder);
    createCombinedArefOps(getEnterOps, getExitOps, aref, builder,
                          combinedPutExit);

    for (auto putExitOp : putExitOps)
      putExitOp->erase();
    for (auto putEnterOp : putEnterOps)
      putEnterOp->erase();
    for (auto getExitOp : getExitOps)
      getExitOp->erase();
    for (auto getEnterOp : getEnterOps)
      getEnterOp->erase();
    for (auto aref : arefs)
      aref->erase();
  }
}

void hoistPoissonOps(triton::FuncOp funcOp) {
  SmallVector<ub::PoisonOp> poisonOps;
  auto block = &funcOp.getBody().front();
  funcOp.walk([&](ub::PoisonOp op) { op->moveBefore(&block->front()); });
}
} // anonymous namespace

class NVWSLowerAref : public impl::NVWSLowerArefBase<NVWSLowerAref> {
  using impl::NVWSLowerArefBase<NVWSLowerAref>::NVWSLowerArefBase;

public:
  void runOnOperation() override {
    MLIRContext *context = &getContext();
    mlir::ModuleOp m = getOperation();

    SmallVector<scf::ForOp> loops;
    m.walk([&](Operation *loop) {
      if (isa<scf::ForOp, scf::WhileOp>(loop) &&
          loop->hasAttr(triton::kWarpSpecializeAttrName)) {
        loop->walk([&](scf::ForOp op) { loops.push_back(op); });
      }
    });

    for (scf::ForOp loop : loops) {
      combineArefs(loop);
    }

    size_t maxSmemBytes = getTargetMaxSharedMemoryBytes(m);
    m.walk([&](triton::FuncOp funcOp) {
      SmallVector<ArefCreateOp> tmaArefs;
      SmallVector<ArefCreateOp> regMmaArefs;
      DenseMap<Operation *, int> plannedDepth;
      DenseSet<Operation *> managedAllocs;

      funcOp.walk([&](ArefCreateOp arefOp) {
        if (isProducerLoad(arefOp)) {
          tmaArefs.push_back(arefOp);
          plannedDepth[arefOp] = numStages;
          for (Value opnd : arefOp.getOperands()) {
            if (Operation *def = opnd.getDefiningOp())
              managedAllocs.insert(def);
          }
          // Check the operands while they still refer to their original arefs.
          for (auto mma : getAsyncMMAv5Consumers(arefOp.getResult()))
            promoteToAsync(mma, numStages);
        } else if (isProducerLocalStoreForMMA(arefOp, numStages)) {
          regMmaArefs.push_back(arefOp);
          plannedDepth[arefOp] = 1;
          for (Value opnd : arefOp.getOperands()) {
            if (Operation *def = opnd.getDefiningOp())
              managedAllocs.insert(def);
          }
          for (auto mma : getAsyncMMAv5Consumers(arefOp.getResult()))
            promoteToAsync(mma, numStages);
        }
      });

      if (!regMmaArefs.empty()) {
        // Compute fixed SMEM baseline from non-managed LocalAllocOps plus
        // currently planned arefs.
        size_t totalSmemBytes = 0;
        funcOp.walk([&](LocalAllocOp alloc) {
          if (managedAllocs.contains(alloc) || !alloc.isSharedMemoryAlloc())
            return;
          totalSmemBytes += getMemDescAllocBytes(alloc.getType());
        });
        for (ArefCreateOp aref : tmaArefs) {
          if (isSharedMemoryAref(aref))
            totalSmemBytes += getArefTotalBytes(aref, plannedDepth[aref]);
        }
        for (ArefCreateOp aref : regMmaArefs) {
          totalSmemBytes += getArefTotalBytes(aref, plannedDepth[aref]);
        }

        // Collect all producer partitions for register-produced MMA operands
        // per enclosing loop so split-subtile partitions in the same loop can
        // pool reclaimed slots from their LocalLoad-only TMA donors.
        DenseMap<Operation *, DenseSet<int>> loopRegProdPartitions;
        for (ArefCreateOp regAref : regMmaArefs) {
          auto prodPart = getSingleProducerPartition(regAref);
          Operation *prodLoop = getSingleProducerLoop(regAref);
          if (prodPart && prodLoop)
            loopRegProdPartitions[prodLoop].insert(*prodPart);
        }

        // Double-buffer register-produced MMA operands (depth = 2) so the
        // producer partition can compute step i+1 while tcgen05.mma consumes
        // step i. When SMEM is tight, trade excess pipeline slots from
        // LocalLoad-only TMA arefs feeding register-MMA producer partitions in
        // the same loop before falling back to depth = 1.
        for (ArefCreateOp regAref : regMmaArefs) {
          size_t extraBytes =
              getArefTotalBytes(regAref, 2) - getArefTotalBytes(regAref, 1);
          if (totalSmemBytes + extraBytes <= maxSmemBytes) {
            plannedDepth[regAref] = 2;
            totalSmemBytes += extraBytes;
            continue;
          }

          Operation *prodLoop = getSingleProducerLoop(regAref);
          if (!prodLoop)
            continue;
          auto partIt = loopRegProdPartitions.find(prodLoop);
          if (partIt == loopRegProdPartitions.end() || partIt->second.empty())
            continue;

          SmallVector<std::pair<ArefCreateOp, int>> donors;
          for (ArefCreateOp tmaAref : tmaArefs) {
            auto minDepth =
                getLocalLoadOnlyTmaMinDepth(tmaAref, partIt->second, prodLoop);
            if (minDepth && plannedDepth[tmaAref] > *minDepth) {
              donors.push_back({tmaAref, *minDepth});
            }
          }
          // Compute minimum donor reductions needed to fit double-buffering.
          SmallVector<std::pair<ArefCreateOp, int>> trialReductions;
          size_t reclaimed = 0;
          for (auto [donor, minDepth] : donors) {
            int curD = plannedDepth[donor];
            while (curD > minDepth &&
                   totalSmemBytes + extraBytes > maxSmemBytes + reclaimed) {
              reclaimed += getArefTotalBytes(donor, curD) -
                           getArefTotalBytes(donor, curD - 1);
              --curD;
            }
            if (curD != plannedDepth[donor])
              trialReductions.push_back({donor, curD});
            if (totalSmemBytes + extraBytes <= maxSmemBytes + reclaimed)
              break;
          }
          if (totalSmemBytes + extraBytes <= maxSmemBytes + reclaimed) {
            for (auto [donor, newD] : trialReductions)
              plannedDepth[donor] = newD;
            plannedDepth[regAref] = 2;
            totalSmemBytes = totalSmemBytes + extraBytes - reclaimed;
          }
        }
      }

      SmallVector<std::pair<ArefCreateOp, int>> arefDepths;
      for (ArefCreateOp aref : tmaArefs)
        arefDepths.push_back({aref, plannedDepth[aref]});
      for (ArefCreateOp aref : regMmaArefs)
        arefDepths.push_back({aref, plannedDepth[aref]});
      multiBufferAref(arefDepths);
    });

    OpPassManager pm;
    pm.addPass(createNVWSAssignStagePhase());
    if (failed(runPipeline(pm, m)))
      return signalPassFailure();

    mlir::RewritePatternSet patterns(context);
    patterns.add<LowerArefCreate>(context);
    GreedyRewriteConfig config;
    config.enableConstantCSE(false);
    config.enableFolding(false);
    if (applyPatternsGreedily(m, std::move(patterns), config).failed())
      signalPassFailure();

    // Hoist all poison ops to the top of function from nvws.wg regions.
    // They are unannotated and will trip subsequent passes, same to hoist.
    m.walk([&](triton::FuncOp funcOp) { hoistPoissonOps(funcOp); });
  }
}; // namespace triton

} // namespace triton
} // namespace mlir
