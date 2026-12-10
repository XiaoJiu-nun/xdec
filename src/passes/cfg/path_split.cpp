#include "cfg/path_split.h"

#include <algorithm>
#include <set>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/expr_rewrite.h"
#include "common/phi_utils.h"
#include "xdec/analysis/guided_sym_exec.h"
#include "xdec/il/expr_roots.h"
#include "xdec/obs/span.h"

namespace xdec::passes::cfg_detail {

namespace {

constexpr std::size_t kMaxSplitBlockOps = 32;

[[nodiscard]] bool blockDefinesEscapingValue(const il::Function& function, il::BlockId blockId) {
  std::set<uint32_t> definedHere;
  for (const il::OpId opId : function.block(blockId).ops) {
    const il::Op& op = function.op(opId);
    if (op.result.valid()) {
      definedHere.insert(op.result.index());
    }
  }
  if (definedHere.empty()) {
    return false;
  }
  std::set<uint32_t> usedOutside;
  for (const il::BlockId otherId : function.blockHandles()) {
    if (otherId == blockId) {
      continue;
    }
    for (const il::OpId opId : function.block(otherId).ops) {
      for (const il::ExprId operand : function.operands(function.op(opId))) {
        il::collectValueLeaves(function, operand, usedOutside);
      }
    }
  }
  for (const uint32_t v : definedHere) {
    if (usedOutside.contains(v)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool isSplittableBlock(const il::Function& function, il::BlockId blockId) {
  if (!blockId.valid() || blockId == function.entryBlock()) {
    return false;
  }
  const il::Block& block = function.block(blockId);
  if (block.external || block.ops.empty() || block.ops.size() > kMaxSplitBlockOps ||
      block.predecessors.size() < 2) {
    return false;
  }
  const il::OpId termId = block.terminator();
  if (!termId.valid()) {
    return false;
  }
  const il::Op& term = function.op(termId);
  if (term.code != il::OpCode::IndirectBranch || function.targets(term).size() < 2 ||
      function.operands(term).empty()) {
    return false;
  }
  // Ensure predecessors are distinct and do not self-loop through `blockId`.
  std::unordered_set<uint32_t> seenPreds;
  for (const il::BlockId pred : block.predecessors) {
    if (!pred.valid() || pred == blockId || !seenPreds.insert(pred.index()).second) {
      return false;
    }
    const il::OpId predTermId = function.block(pred).terminator();
    if (!predTermId.valid()) {
      return false;
    }
    const il::OpCode predTermCode = function.op(predTermId).code;
    if (predTermCode != il::OpCode::Branch && predTermCode != il::OpCode::CondBranch) {
      return false;
    }
  }
  for (std::size_t i = 0; i + 1 < block.ops.size(); ++i) {
    switch (function.op(block.ops[i]).code) {
      case il::OpCode::Phi:
      case il::OpCode::Load:
      case il::OpCode::Store:
      case il::OpCode::ReadReg:
      case il::OpCode::WriteReg:
      case il::OpCode::Nop:
        break;
      default:
        return false;
    }
  }
  return !blockDefinesEscapingValue(function, blockId);
}

struct SplitEdgePlan {
  std::size_t predSlot = 0;
  il::BlockId predBlock;
  il::BlockId targetBlock;
};

struct PhiSnapshot {
  std::vector<il::BlockId> oldPreds;
  std::vector<std::pair<il::OpId, std::vector<il::ExprId>>> phis;
};

[[nodiscard]] il::BlockId cloneBlockForPredecessor(
    il::Function& function, il::BlockId origBlock, const SplitEdgePlan& edge,
    std::vector<il::ExprId>& discardedTargets) {
  const il::BlockId cloneId = function.createBlock(0);
  const il::Block& orig = function.block(origBlock);
  const il::OpId termId = orig.terminator();
  const il::Op& term = function.op(termId);
  const uint64_t termVa = term.va;

  // Copy op list by value because `append*` mutates `function` pools.
  const std::vector<il::OpId> origOps = orig.ops;
  TransitiveSubst subst;

  for (const il::OpId opId : origOps) {
    if (opId == termId) {
      break;
    }
    const il::Op op = function.op(opId);
    if (op.code == il::OpCode::Phi) {
      const auto operands = function.operands(op);
      if (edge.predSlot < operands.size() && op.result.valid()) {
        subst.set(op.result, operands[edge.predSlot]);
      }
      continue;
    }

    const auto rawOperands = function.operands(op);
    std::vector<il::ExprId> rewritten;
    rewritten.reserve(rawOperands.size());
    for (const il::ExprId opnd : rawOperands) {
      rewritten.push_back(subst.apply(function, opnd));
    }

    il::ValueId newResult;
    switch (op.code) {
      case il::OpCode::Load:
        newResult = function.appendLoad(cloneId, op.va, op.type, rewritten[0]);
        break;
      case il::OpCode::Store:
        (void)function.appendStore(cloneId, op.va, op.type, rewritten[0], rewritten[1]);
        break;
      case il::OpCode::ReadReg:
        newResult = function.appendReadReg(cloneId, op.va, op.reg());
        break;
      case il::OpCode::WriteReg:
        (void)function.appendWriteReg(cloneId, op.va, op.reg(), rewritten[0]);
        break;
      case il::OpCode::Nop:
        (void)function.appendNop(cloneId, op.va);
        break;
      default:
        break;
    }
    if (op.result.valid() && newResult.valid()) {
      subst.set(op.result, function.valueRef(newResult));
    }
  }

  const auto origTermOps = function.operands(term);
  if (!origTermOps.empty()) {
    discardedTargets.push_back(subst.apply(function, origTermOps[0]));
  }
  (void)function.appendBranch(cloneId, termVa, edge.targetBlock);

  // Redirect `edge.predBlock`'s edge from `origBlock` to `cloneId`.
  const il::OpId predTermId = function.block(edge.predBlock).terminator();
  const auto predTargets = function.targets(function.op(predTermId));
  std::vector<il::BlockId> nextPredTargets(predTargets.begin(), predTargets.end());
  for (il::BlockId& t : nextPredTargets) {
    if (t == origBlock) {
      t = cloneId;
    }
  }
  function.setTargets(predTermId, nextPredTargets);
  return cloneId;
}

}  // namespace

bool splitResolvedIndirectPaths(pass::Context& context, il::Function& function,
                                std::vector<il::ExprId>& discardedTargets) {
  const ByteReader* image = context.image();
  if (image == nullptr) {
    return false;
  }
  const analysis::GuidedSymOptions* guidedOptsPtr = context.guidedSymOptions();
  const analysis::GuidedSymOptions defaultOpts;
  const analysis::GuidedSymOptions& guidedOpts =
      guidedOptsPtr != nullptr ? *guidedOptsPtr : defaultOpts;
  if (!guidedOpts.enabled) {
    return false;
  }

  std::vector<analysis::GuidedBranchTarget> candidateTargets;
  for (const il::BlockId bid : function.blockHandles()) {
    if (!isSplittableBlock(function, bid)) {
      continue;
    }
    const il::Op& term = function.op(function.block(bid).terminator());
    candidateTargets.push_back(analysis::GuidedBranchTarget{bid, function.operands(term)[0]});
  }
  if (candidateTargets.empty()) {
    return false;
  }

  XDEC_SPAN(span, "fold", "path-split", "candidates", candidateTargets.size());
  const std::vector<analysis::GuidedSymResult> guidedResults = analysis::solveMultiIndirectGuided(
      function, *image, context.entryRegFacts(), candidateTargets, guidedOpts);

  // Snapshot Phis on any target block that might gain cloned predecessors.
  std::unordered_map<uint32_t, PhiSnapshot> phiSnapshots;
  const auto ensureSnapshot = [&](il::BlockId targetBlock) {
    if (phiSnapshots.contains(targetBlock.index())) {
      return;
    }
    const il::Block& tb = function.block(targetBlock);
    if (tb.ops.empty() || function.op(tb.ops.front()).code != il::OpCode::Phi) {
      return;
    }
    PhiSnapshot snap;
    snap.oldPreds = tb.predecessors;
    for (const il::OpId opId : tb.ops) {
      const il::Op& op = function.op(opId);
      if (op.code != il::OpCode::Phi) {
        break;
      }
      const auto operands = function.operands(op);
      snap.phis.emplace_back(opId, std::vector<il::ExprId>(operands.begin(), operands.end()));
    }
    phiSnapshots.emplace(targetBlock.index(), std::move(snap));
  };

  // Maps `(targetBlockIdx -> newPredBlockIdx -> originalPredBlockId)` for Phi repair.
  std::unordered_map<uint32_t, std::unordered_map<uint32_t, il::BlockId>> phiEdgeOrigin;
  bool changed = false;

  for (std::size_t idx = 0; idx < candidateTargets.size(); ++idx) {
    const il::BlockId origBlock = candidateTargets[idx].block;
    const analysis::GuidedSymResult& res = guidedResults[idx];
    if (res.hitBudget) {
      continue;  // Only split when exploration completed soundly within budget.
    }

    const il::OpId termId = function.block(origBlock).terminator();
    const auto existingTargetsSpan = function.targets(function.op(termId));
    const std::vector<il::BlockId> existingTargets(existingTargetsSpan.begin(),
                                                   existingTargetsSpan.end());
    const auto preds = function.block(origBlock).predecessors;

    std::vector<SplitEdgePlan> splittable;
    for (std::size_t pSlot = 0; pSlot < preds.size(); ++pSlot) {
      const il::BlockId pred = preds[pSlot];
      if (res.incompletePredecessors.contains(pred.index())) {
        continue;
      }
      const auto pIt = res.perPredecessorTargets.find(pred.index());
      if (pIt == res.perPredecessorTargets.end() || pIt->second.size() != 1) {
        continue;
      }
      const il::BlockId targetBlk = function.blockAt(pIt->second[0]);
      if (!targetBlk.valid() ||
          std::find(existingTargets.begin(), existingTargets.end(), targetBlk) ==
              existingTargets.end()) {
        continue;
      }
      splittable.push_back(SplitEdgePlan{pSlot, pred, targetBlk});
    }

    if (splittable.empty()) {
      continue;
    }

    const bool allSplittable = (splittable.size() == preds.size());
    if (allSplittable) {
      bool allSameTarget = true;
      for (std::size_t i = 1; i < splittable.size(); ++i) {
        if (splittable[i].targetBlock != splittable[0].targetBlock) {
          allSameTarget = false;
          break;
        }
      }
      if (allSameTarget) {
        // Every predecessor resolves to the same target: collapse directly without cloning.
        for (const il::BlockId oldT : existingTargets) {
          if (oldT != splittable[0].targetBlock) {
            dropPhiIncoming(function, origBlock, oldT);
          }
        }
        il::Op& term = function.op(termId);
        discardedTargets.push_back(function.operands(term)[0]);
        term.code = il::OpCode::Branch;
        function.setOperands(termId, {});
        function.setTargets(termId, std::vector<il::BlockId>{splittable[0].targetBlock});
        changed = true;
        continue;
      }
    }

    for (const il::BlockId t : existingTargets) {
      ensureSnapshot(t);
    }

    // Clone all splittable predecessors except the last one when all predecessors
    // are splittable (reuse `origBlock` itself for the final predecessor so
    // `origBlock` stays reachable and clean).
    const std::size_t cloneCount = allSplittable ? (splittable.size() - 1) : splittable.size();
    std::vector<il::BlockId> splitPredBlocks;
    splitPredBlocks.reserve(cloneCount);

    for (std::size_t i = 0; i < cloneCount; ++i) {
      const SplitEdgePlan& edge = splittable[i];
      const il::BlockId cloneId = cloneBlockForPredecessor(function, origBlock, edge, discardedTargets);
      phiEdgeOrigin[edge.targetBlock.index()][cloneId.index()] = origBlock;
      splitPredBlocks.push_back(edge.predBlock);
    }

    for (const il::BlockId splitPred : splitPredBlocks) {
      dropPhiIncoming(function, splitPred, origBlock);
    }

    if (allSplittable) {
      const il::BlockId keptTarget = splittable.back().targetBlock;
      il::Op& term = function.op(termId);
      discardedTargets.push_back(function.operands(term)[0]);
      term.code = il::OpCode::Branch;
      function.setOperands(termId, {});
      function.setTargets(termId, std::vector<il::BlockId>{keptTarget});
    }

    changed = true;
  }

  if (!changed) {
    return false;
  }

  function.rebuildEdges();

  // Repair Phis on target blocks that gained cloned predecessors or lost `origBlock`.
  for (const auto& [targetIdx, snap] : phiSnapshots) {
    const il::BlockId targetBlock{targetIdx};
    const auto& newPreds = function.block(targetBlock).predecessors;
    const auto originIt = phiEdgeOrigin.find(targetIdx);
    for (const auto& [phiId, oldOps] : snap.phis) {
      if (oldOps.size() != snap.oldPreds.size()) {
        continue;
      }
      std::vector<il::ExprId> rebuilt;
      rebuilt.reserve(newPreds.size());
      for (const il::BlockId newPred : newPreds) {
        il::BlockId lookupPred = newPred;
        if (originIt != phiEdgeOrigin.end()) {
          if (const auto mapped = originIt->second.find(newPred.index());
              mapped != originIt->second.end()) {
            lookupPred = mapped->second;
          }
        }
        const auto oldIt = std::find(snap.oldPreds.begin(), snap.oldPreds.end(), lookupPred);
        if (oldIt != snap.oldPreds.end()) {
          rebuilt.push_back(oldOps[static_cast<std::size_t>(oldIt - snap.oldPreds.begin())]);
        } else {
          rebuilt.push_back(function.undefined(function.op(phiId).type));
        }
      }
      function.setOperands(phiId, rebuilt);
    }
  }

  while (simplifyTrivialPhis(function)) {
  }
  return true;
}

}  // namespace xdec::passes::cfg_detail
