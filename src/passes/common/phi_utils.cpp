#include "common/phi_utils.h"

#include <algorithm>
#include <utility>
#include <vector>

#include "common/expr_rewrite.h"

namespace xdec::passes {

void dropPhiIncoming(il::Function& function, il::BlockId fromBlock, il::BlockId targetBlock) {
  auto& preds = function.block(targetBlock).predecessors;
  const auto it = std::find(preds.begin(), preds.end(), fromBlock);
  if (it == preds.end()) {
    return;
  }
  const std::size_t slot = static_cast<std::size_t>(it - preds.begin());
  preds.erase(it);
  for (const il::OpId opId : function.block(targetBlock).ops) {
    const il::Op& op = function.op(opId);
    if (op.code != il::OpCode::Phi) {
      break;
    }
    const auto ops = function.operands(op);
    if (slot < ops.size()) {
      std::vector<il::ExprId> next;
      next.reserve(ops.size() - 1);
      for (std::size_t i = 0; i < ops.size(); ++i) {
        if (i != slot) {
          next.push_back(ops[i]);
        }
      }
      function.setOperands(opId, next);
    }
  }
}

bool simplifyTrivialPhis(il::Function& function) {
  TransitiveSubst subst;
  std::vector<std::pair<il::BlockId, il::OpId>> dead;
  for (const il::BlockId bid : function.blockHandles()) {
    for (const il::OpId oid : function.block(bid).ops) {
      const il::Op& op = function.op(oid);
      if (op.code != il::OpCode::Phi) {
        break;
      }
      if (!op.result.valid()) {
        continue;
      }
      const auto ops = function.operands(op);
      if (ops.empty()) {
        continue;
      }
      const il::ExprId selfRef = function.valueRef(op.result);
      il::ExprId unique;
      bool multi = false;
      for (const il::ExprId arm : ops) {
        if (arm == selfRef) {
          continue;
        }
        if (!unique.valid()) {
          unique = arm;
        } else if (arm != unique) {
          multi = true;
          break;
        }
      }
      if (!multi && unique.valid()) {
        subst.set(op.result, unique);
        dead.emplace_back(bid, oid);
      }
    }
  }
  if (dead.empty()) {
    return false;
  }
  // Break pure Phi cycles inside dead/unreachable loops (e.g. a=phi(b),
  // b=phi(a)) by rewriting any cycle back to `undef` so removing every op in
  // `dead` cannot leave another op reading a deleted cyclic Phi.
  ValueSubst deadToUndef;
  for (const auto& [bid, oid] : dead) {
    (void)bid;
    const il::Op& op = function.op(oid);
    deadToUndef.set(op.result, function.undefined(op.type));
  }
  TransitiveSubst cleanSubst;
  for (const auto& [bid, oid] : dead) {
    (void)bid;
    const il::Op& op = function.op(oid);
    const il::ExprId resolved = subst.apply(function, function.valueRef(op.result));
    cleanSubst.set(op.result, deadToUndef.apply(function, resolved));
  }
  return applySubstAndRemoveOps(function, cleanSubst, dead);
}

}  // namespace xdec::passes
