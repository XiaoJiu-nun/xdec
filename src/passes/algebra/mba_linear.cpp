#include "algebra/mba_solver.h"
#include "algebra/mba_internal.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xdec/support/bits.h"

namespace xdec::passes {

using namespace mba_detail;

namespace {

/// Collects leaf variables of a maximal LinearMBA / PureBitwise sub-DAG.
/// When `inBitwise` is true, only `{And, Or, Xor, Not}` and uniform constants
/// `{0, allOnes}` are descended into; any arithmetic op or non-uniform constant
/// becomes an opaque leaf variable, preserving bit-independence soundness.
void collectLinearLeaves(const il::Function& fn, il::ExprId id, bool inBitwise,
                         unsigned maxVars, LinearDag& dag,
                         std::unordered_set<uint64_t>& seen) {
  if (dag.overflow) {
    return;
  }
  const uint64_t key = (static_cast<uint64_t>(id.index()) << 1) | (inBitwise ? 1ULL : 0ULL);
  if (!seen.insert(key).second) {
    return;
  }
  if (dag.opaqueLeaves.contains(id.index())) {
    (void)dag.addOrGetLeaf(id, maxVars);
    return;
  }
  const il::Expr& e = fn.expr(id);
  if (e.type != dag.type) {
    (void)dag.addOrGetLeaf(id, maxVars);
    return;
  }

  uint64_t cval = 0;
  if (fn.asConstant(id, cval)) {
    const uint64_t m = modWidth(cval, dag.bits);
    if (inBitwise && m != 0 && m != allOnes(dag.bits)) {
      (void)dag.addOrGetLeaf(id, maxVars);
    }
    return;
  }

  if (dag.visitedOps >= kMaxVisitedNodes) {
    dag.overflow = true;
    return;
  }

  const bool isPureBoolType = dag.bits == 1;
  switch (e.op) {
    case il::ExprOp::And:
    case il::ExprOp::Or:
    case il::ExprOp::Xor:
      ++dag.visitedOps;
      if (!inBitwise) {
        dag.hasMixedOps = true;
      }
      collectLinearLeaves(fn, e.operands[0], /*inBitwise=*/true, maxVars, dag, seen);
      collectLinearLeaves(fn, e.operands[1], /*inBitwise=*/true, maxVars, dag, seen);
      return;
    case il::ExprOp::Not:
      ++dag.visitedOps;
      // Outside binary bitwise ops, `~E == -E - 1` is linear arithmetic; inside
      // binary bitwise ops, `Not` stays in bitwise mode so arithmetic children
      // remain opaque leaves.
      collectLinearLeaves(fn, e.operands[0], inBitwise, maxVars, dag, seen);
      return;
    case il::ExprOp::Add:
    case il::ExprOp::Sub:
      if (inBitwise || isPureBoolType) {
        (void)dag.addOrGetLeaf(id, maxVars);
        return;
      }
      ++dag.visitedOps;
      collectLinearLeaves(fn, e.operands[0], false, maxVars, dag, seen);
      collectLinearLeaves(fn, e.operands[1], false, maxVars, dag, seen);
      return;
    case il::ExprOp::Neg:
      if (inBitwise || isPureBoolType) {
        (void)dag.addOrGetLeaf(id, maxVars);
        return;
      }
      ++dag.visitedOps;
      collectLinearLeaves(fn, e.operands[0], false, maxVars, dag, seen);
      return;
    case il::ExprOp::Mul:
      if (!inBitwise && !isPureBoolType) {
        uint64_t k = 0;
        if (fn.asConstant(e.operands[1], k)) {
          ++dag.visitedOps;
          collectLinearLeaves(fn, e.operands[0], false, maxVars, dag, seen);
          return;
        }
        if (fn.asConstant(e.operands[0], k)) {
          ++dag.visitedOps;
          collectLinearLeaves(fn, e.operands[1], false, maxVars, dag, seen);
          return;
        }
      }
      (void)dag.addOrGetLeaf(id, maxVars);
      return;
    case il::ExprOp::Shl:
      if (!inBitwise && !isPureBoolType) {
        uint64_t amt = 0;
        if (fn.asConstant(e.operands[1], amt) && amt < dag.bits) {
          ++dag.visitedOps;
          collectLinearLeaves(fn, e.operands[0], false, maxVars, dag, seen);
          return;
        }
      }
      (void)dag.addOrGetLeaf(id, maxVars);
      return;
    default:
      (void)dag.addOrGetLeaf(id, maxVars);
      return;
  }
}

}  // namespace

namespace mba_detail {

/// Evaluates `id` over Z_{2^bits} with each leaf `leaves[i]` bound to bit `i`
/// of `assignMask` (i.e. 0 or 1). Mirrors `collectLinearLeaves`'s exact mode
/// boundary so every leaf matches consistently.
uint64_t evalLinearNode(
    const il::Function& fn, il::ExprId id, bool inBitwise, uint32_t assignMask,
    const LinearDag& dag, std::unordered_map<uint64_t, uint64_t>& memo) {
  const uint64_t key = (static_cast<uint64_t>(id.index()) << 1) | (inBitwise ? 1ULL : 0ULL);
  if (const auto it = memo.find(key); it != memo.end()) {
    return it->second;
  }

  const unsigned bits = dag.bits;
  const auto finish = [&](uint64_t v) {
    v = modWidth(v, bits);
    memo.emplace(key, v);
    return v;
  };

  if (const auto lit = dag.leafIndex.find(id.index()); lit != dag.leafIndex.end()) {
    // Only stop at `id` as a leaf when `collectLinearLeaves` treated it as a leaf:
    // either inBitwise is true (e.g. non-uniform const or arithmetic inside bitwise)
    // or `id` is genuinely a non-grammar op.
    const il::Expr& e = fn.expr(id);
    uint64_t cval = 0;
    const bool isConst = fn.asConstant(id, cval);
    const bool isLeafHere =
        isConst || dag.opaqueLeaves.contains(id.index())
            ? true  // non-uniform const or abstracted repeated sub-expression
            : (inBitwise ||
               (e.op != il::ExprOp::Add && e.op != il::ExprOp::Sub &&
                e.op != il::ExprOp::Neg && e.op != il::ExprOp::Not &&
                e.op != il::ExprOp::And && e.op != il::ExprOp::Or &&
                e.op != il::ExprOp::Xor && e.op != il::ExprOp::Mul &&
                e.op != il::ExprOp::Shl) ||
               (e.op == il::ExprOp::Mul && !fn.asConstant(e.operands[0], cval) &&
                !fn.asConstant(e.operands[1], cval)) ||
               (e.op == il::ExprOp::Shl &&
                !(fn.asConstant(e.operands[1], cval) && cval < bits)) ||
               bits == 1);
    if (isLeafHere) {
      return finish((assignMask >> lit->second) & 1u);
    }
  }

  uint64_t cval = 0;
  if (fn.asConstant(id, cval)) {
    return finish(cval);
  }

  const il::Expr& e = fn.expr(id);
  switch (e.op) {
    case il::ExprOp::And: {
      const uint64_t a = evalLinearNode(fn, e.operands[0], true, assignMask, dag, memo);
      const uint64_t b = evalLinearNode(fn, e.operands[1], true, assignMask, dag, memo);
      return finish(a & b);
    }
    case il::ExprOp::Or: {
      const uint64_t a = evalLinearNode(fn, e.operands[0], true, assignMask, dag, memo);
      const uint64_t b = evalLinearNode(fn, e.operands[1], true, assignMask, dag, memo);
      return finish(a | b);
    }
    case il::ExprOp::Xor: {
      const uint64_t a = evalLinearNode(fn, e.operands[0], true, assignMask, dag, memo);
      const uint64_t b = evalLinearNode(fn, e.operands[1], true, assignMask, dag, memo);
      return finish(a ^ b);
    }
    case il::ExprOp::Not: {
      const uint64_t a = evalLinearNode(fn, e.operands[0], inBitwise, assignMask, dag, memo);
      return finish(~a);
    }
    case il::ExprOp::Add: {
      const uint64_t a = evalLinearNode(fn, e.operands[0], false, assignMask, dag, memo);
      const uint64_t b = evalLinearNode(fn, e.operands[1], false, assignMask, dag, memo);
      return finish(a + b);
    }
    case il::ExprOp::Sub: {
      const uint64_t a = evalLinearNode(fn, e.operands[0], false, assignMask, dag, memo);
      const uint64_t b = evalLinearNode(fn, e.operands[1], false, assignMask, dag, memo);
      return finish(a - b);
    }
    case il::ExprOp::Neg: {
      const uint64_t a = evalLinearNode(fn, e.operands[0], false, assignMask, dag, memo);
      return finish(0ULL - a);
    }
    case il::ExprOp::Mul: {
      uint64_t k = 0;
      if (fn.asConstant(e.operands[1], k)) {
        const uint64_t a = evalLinearNode(fn, e.operands[0], false, assignMask, dag, memo);
        return finish(a * k);
      }
      if (fn.asConstant(e.operands[0], k)) {
        const uint64_t b = evalLinearNode(fn, e.operands[1], false, assignMask, dag, memo);
        return finish(k * b);
      }
      break;
    }
    case il::ExprOp::Shl: {
      uint64_t amt = 0;
      if (fn.asConstant(e.operands[1], amt) && amt < bits) {
        const uint64_t a = evalLinearNode(fn, e.operands[0], false, assignMask, dag, memo);
        return finish(a << amt);
      }
      break;
    }
    default:
      break;
  }
  return finish(0);
}

}  // namespace mba_detail

namespace {

void collectAllMbaConstants(const il::Function& fn, il::ExprId id, il::Type ty,
                            std::vector<uint64_t>& out,
                            std::unordered_set<uint32_t>& seen) {
  if (!id.valid() || seen.size() >= kMaxVisitedNodes || !seen.insert(id.index()).second) {
    return;
  }
  const il::Expr& e = fn.expr(id);
  if (e.type != ty) {
    return;
  }
  uint64_t c = 0;
  if (fn.asConstant(id, c)) {
    const uint64_t m = modWidth(c, ty.bits());
    if (m != 0 && m != allOnes(ty.bits()) &&
        std::find(out.begin(), out.end(), m) == out.end()) {
      out.push_back(m);
    }
    return;
  }
  switch (e.op) {
    case il::ExprOp::Add:
    case il::ExprOp::Sub:
    case il::ExprOp::Neg:
    case il::ExprOp::Not:
    case il::ExprOp::And:
    case il::ExprOp::Or:
    case il::ExprOp::Xor:
    case il::ExprOp::Mul:
      for (unsigned i = 0; i < e.operandCount; ++i) {
        collectAllMbaConstants(fn, e.operands[i], ty, out, seen);
      }
      break;
    case il::ExprOp::Shl:
      collectAllMbaConstants(fn, e.operands[0], ty, out, seen);
      break;
    default:
      break;
  }
}

[[nodiscard]] il::ExprId unifyShiftedMasks(il::Function& fn, il::ExprId id, il::Type ty,
                                           const std::vector<uint64_t>& allConsts,
                                           std::unordered_map<uint32_t, il::ExprId>& memo) {
  if (!id.valid()) {
    return id;
  }
  if (const auto it = memo.find(id.index()); it != memo.end()) {
    return it->second;
  }
  const il::Expr e = fn.expr(id);
  if (e.type != ty || e.operandCount == 0) {
    return id;
  }
  const unsigned bits = ty.bits();
  if (e.op == il::ExprOp::And || e.op == il::ExprOp::Or || e.op == il::ExprOp::Xor) {
    // 1. Factor `(x << k) op C` -> `(x op (C >> k)) << k` when the low `k` bits
    //    of `C` are zero (bit-exact identity for And/Or/Xor), exposing `x` as a
    //    shared leaf with unshifted occurrences of `x` in the surrounding MBA.
    for (const int arm : {0, 1}) {
      uint64_t cval = 0;
      if (!fn.asConstant(e.operands[arm], cval)) {
        continue;
      }
      const il::Expr other = fn.expr(e.operands[arm ^ 1]);
      uint64_t amt = 0;
      if (other.op == il::ExprOp::Shl && other.type == ty &&
          fn.asConstant(other.operands[1], amt) && amt > 0 && amt < bits) {
        const uint64_t m = modWidth(cval, bits);
        if ((m & lowMask(static_cast<unsigned>(amt))) == 0) {
          const uint64_t shiftedC = m >> amt;
          const il::ExprId newInner =
              fn.binary(e.op, other.operands[0], fn.constant(ty, shiftedC));
          const il::ExprId shifted = fn.binary(il::ExprOp::Shl, newInner, other.operands[1]);
          const il::ExprId unified = unifyShiftedMasks(fn, shifted, ty, allConsts, memo);
          memo.emplace(id.index(), unified);
          return unified;
        }
      }
    }
    // 2. Unify complementary constant pairs (`C` and `~C`) inside bitwise ops:
    //    if both `m` and `~m` appear in `allConsts` and `~m < m`, rewrite `m`
    //    to `Not(~m)` so both occurrences share a single constant leaf.
    il::Expr rebuilt = e;
    bool changed = false;
    for (unsigned i = 0; i < e.operandCount; ++i) {
      uint64_t cval = 0;
      if (fn.asConstant(e.operands[i], cval)) {
        const uint64_t m = modWidth(cval, bits);
        const uint64_t inv = modWidth(~m, bits);
        if (inv < m && std::find(allConsts.begin(), allConsts.end(), inv) != allConsts.end()) {
          rebuilt.operands[i] = fn.unary(il::ExprOp::Not, fn.constant(ty, inv));
          changed = true;
          continue;
        }
      }
      const il::ExprId next = unifyShiftedMasks(fn, e.operands[i], ty, allConsts, memo);
      changed |= (next != e.operands[i]);
      rebuilt.operands[i] = next;
    }
    const il::ExprId out = changed ? fn.intern(rebuilt) : id;
    memo.emplace(id.index(), out);
    return out;
  }
  if (e.op == il::ExprOp::Shl) {
    uint64_t amt = 0;
    if (fn.asConstant(e.operands[1], amt) && amt > 0 && amt < bits) {
      const il::Expr inner = fn.expr(e.operands[0]);
      if ((inner.op == il::ExprOp::And || inner.op == il::ExprOp::Or ||
           inner.op == il::ExprOp::Xor) &&
          inner.type == ty) {
        const uint64_t keepMask = lowMask(bits - static_cast<unsigned>(amt));
        for (const int arm : {0, 1}) {
          uint64_t maskVal = 0;
          if (!fn.asConstant(inner.operands[arm], maskVal)) {
            continue;
          }
          maskVal = modWidth(maskVal, bits);
          for (const uint64_t fullC : allConsts) {
            if (fullC != maskVal && (fullC & keepMask) == (maskVal & keepMask)) {
              const il::ExprId newOp =
                  fn.binary(inner.op, inner.operands[arm ^ 1], fn.constant(ty, fullC));
              const il::ExprId rebuilt = fn.binary(il::ExprOp::Shl, newOp, e.operands[1]);
              memo.emplace(id.index(), rebuilt);
              return rebuilt;
            }
            const uint64_t invC = modWidth(~fullC, bits);
            if ((invC & keepMask) == (maskVal & keepMask)) {
              const il::ExprId newOp =
                  fn.binary(inner.op, inner.operands[arm ^ 1],
                            fn.unary(il::ExprOp::Not, fn.constant(ty, fullC)));
              const il::ExprId rebuilt = fn.binary(il::ExprOp::Shl, newOp, e.operands[1]);
              memo.emplace(id.index(), rebuilt);
              return rebuilt;
            }
          }
        }
      }
    }
  }
  switch (e.op) {
    case il::ExprOp::Add:
    case il::ExprOp::Sub:
    case il::ExprOp::Neg:
    case il::ExprOp::Not:
    case il::ExprOp::Mul:
    case il::ExprOp::Shl: {
      il::Expr rebuilt = e;
      bool changed = false;
      for (unsigned i = 0; i < e.operandCount; ++i) {
        const il::ExprId next = unifyShiftedMasks(fn, e.operands[i], ty, allConsts, memo);
        changed |= (next != e.operands[i]);
        rebuilt.operands[i] = next;
      }
      const il::ExprId out = changed ? fn.intern(rebuilt) : id;
      memo.emplace(id.index(), out);
      return out;
    }
    default:
      memo.emplace(id.index(), id);
      return id;
  }
}

}  // namespace

il::ExprId simplifyLinearMba(il::Function& function, il::ExprId id) {
  if (!isMbaCandidateRoot(function, id)) {
    return id;
  }
  const il::Type ty = function.expr(id).type;

  // Normalize shifted masks `(x & (C & lowMask(n-k))) << k` to `(x & C) << k`
  // when `C` already appears elsewhere in the expression (e.g. MSB=1 constant
  // MBA `(x + C) - ((2*C) & (x << 1))` after shift-factoring).
  il::ExprId workId = id;
  if (ty.bits() > 1) {
    std::vector<uint64_t> allConsts;
    std::unordered_set<uint32_t> constSeen;
    collectAllMbaConstants(function, id, ty, allConsts, constSeen);
    if (allConsts.size() >= 2) {
      std::unordered_map<uint32_t, il::ExprId> unifyMemo;
      workId = unifyShiftedMasks(function, id, ty, allConsts, unifyMemo);
    }
  }

  LinearDag dag;
  dag.type = ty;
  dag.bits = ty.bits();

  std::unordered_set<uint64_t> seen;
  collectLinearLeaves(function, workId, /*inBitwise=*/false, kMaxLinearVars, dag, seen);
  if (dag.overflow) {
    // Fallback when deep multi-var sub-expressions (e.g. a 5-var bitwise DAG
    // reused twice inside `((x + sub) + ~(x & sub)) + 1`) push total leaves
    // past `kMaxLinearVars`: abstract repeated compound sub-expressions as
    // single opaque leaves and retry.
    std::unordered_map<uint32_t, uint32_t> refCounts;
    std::vector<il::ExprId> stack{workId};
    while (!stack.empty() && refCounts.size() < 256) {
      const il::ExprId cur = stack.back();
      stack.pop_back();
      if (!cur.valid()) continue;
      if (++refCounts[cur.index()] > 1) continue;
      const il::Expr& ce = function.expr(cur);
      if (ce.type != ty) continue;
      for (unsigned i = 0; i < ce.operandCount; ++i) {
        stack.push_back(ce.operands[i]);
      }
    }
    std::unordered_set<uint32_t> opaqueNodes;
    for (const auto& [idx, cnt] : refCounts) {
      if (cnt < 2 || idx == workId.index()) continue;
      const il::Expr& ce = function.expr(il::ExprId{idx});
      if (ce.operandCount >= 2 && ce.type == ty) {
        opaqueNodes.insert(idx);
      }
    }
    if (!opaqueNodes.empty()) {
      dag = LinearDag{};
      dag.type = ty;
      dag.bits = ty.bits();
      dag.opaqueLeaves = std::move(opaqueNodes);
      seen.clear();
      collectLinearLeaves(function, workId, /*inBitwise=*/false, kMaxLinearVars, dag, seen);
    }
  }
  if (dag.overflow || dag.visitedOps < 2 || dag.leaves.empty()) {
    return id;
  }

  std::unordered_set<uint32_t> leafSet;
  leafSet.reserve(dag.leaves.size());
  for (const il::ExprId leaf : dag.leaves) {
    leafSet.insert(leaf.index());
  }
  const unsigned origCost = exprOpCost(function, workId, leafSet);
  if (origCost < 2) {
    return id;
  }

  const unsigned k = static_cast<unsigned>(dag.leaves.size());
  const unsigned rows = 1u << k;
  std::array<uint64_t, kMaxLinearRows> f{};
  for (unsigned m = 0; m < rows; ++m) {
    std::unordered_map<uint64_t, uint64_t> memo;
    f[m] = evalLinearNode(function, workId, false, m, dag, memo);
  }

  const SynthExpr synth = synthesizeFromTruthTable(function, ty, dag.leaves, f);
  if (!synth.expr.valid()) {
    return id;
  }
  if (synth.cost < origCost) {
    return synth.expr;
  }
  return id;
}


}  // namespace xdec::passes
