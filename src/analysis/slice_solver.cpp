#include "xdec/analysis/slice_solver.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <optional>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xdec/il/ceval.h"
#include "xdec/support/bits.h"

namespace xdec::analysis {

namespace {

/// Bit-level knowledge: bits proved 0 (`knownZero`) and bits proved 1 (`knownOne`).
struct KnownBits {
  uint64_t knownZero = 0;
  uint64_t knownOne = 0;

  [[nodiscard]] bool conflict() const noexcept { return (knownZero & knownOne) != 0; }
};

/// Domain of one symbolic leaf (an `ExprOp::Value` or `ExprOp::EntryReg` / `Undef`).
struct VarDomain {
  unsigned width = 64;
  uint64_t uMin = 0;
  uint64_t uMax = ~uint64_t{0};
  KnownBits bits{};
  /// Mask of bits of this variable actually observed by the slice + constraints.
  /// If a variable is unconstrained except that every consumer masks it to a
  /// small set of bits (e.g. `x & 3`), we only need to enumerate those bits.
  uint64_t observedMask = 0;
  std::vector<uint64_t> excluded;

  static VarDomain full(unsigned w) noexcept {
    VarDomain d;
    d.width = w == 0 ? 64 : std::min(w, 64u);
    d.uMin = 0;
    d.uMax = lowMask(d.width);
    d.bits.knownZero = ~d.uMax;
    return d;
  }

  [[nodiscard]] bool empty() const noexcept {
    return uMin > uMax || bits.conflict() || ((uMin & bits.knownZero) != 0 && uMin == uMax) ||
           ((~uMax & bits.knownOne) != 0 && uMin == uMax);
  }
};

struct SymVarKey {
  enum class Kind : uint8_t { Value, EntryReg, Undef, PhiChoice, BoolCond };
  Kind kind = Kind::Value;
  uint32_t id = 0;  // ValueId.index(), RegId.index(), or ExprId.index()

  friend bool operator==(const SymVarKey&, const SymVarKey&) = default;
};

struct SymVarKeyHash {
  std::size_t operator()(const SymVarKey& k) const noexcept {
    return (static_cast<std::size_t>(k.kind) << 32) ^ std::hash<uint32_t>{}(k.id);
  }
};

struct PathConstraint {
  il::ExprId cond;
  bool expected = true;
  bool isEq = false;
  uint64_t expectedValue = 0;
  std::optional<std::size_t> guardPhiVar;
  uint64_t guardPhiArm = 0;
};

struct SliceState {
  const il::Function& fn;
  const Dominators& dom;
  const ByteReader& reader;
  const EntryRegFacts* entryRegs = nullptr;
  SliceSolverOptions opts;

  std::unordered_map<SymVarKey, std::size_t, SymVarKeyHash> varIndex;
  std::vector<SymVarKey> vars;
  std::vector<VarDomain> domains;
  std::vector<PathConstraint> constraints;

  std::unordered_map<uint32_t, std::vector<il::ExprId>> phiArms;
  std::unordered_map<uint32_t, il::ExprId> forwardedLoads;
  std::unordered_set<uint32_t> visitedExprs;
  std::unordered_set<uint32_t> visitedValues;
  unsigned phiDepth = 0;
  bool aborted = false;

  [[nodiscard]] std::pair<il::ExprId, bool> canonicalBoolCond(il::ExprId cond) const noexcept {
    bool invert = false;
    for (unsigned hop = 0; hop < 4 && cond.valid() && fn.hasExpr(cond); ++hop) {
      const il::Expr& e = fn.expr(cond);
      uint64_t c = 0;
      if (e.op == il::ExprOp::CmpNe && e.operandCount == 2) {
        if (asConst(e.operands[1], c) && c == 0) {
          cond = e.operands[0];
          continue;
        }
        if (asConst(e.operands[0], c) && c == 0) {
          cond = e.operands[1];
          continue;
        }
      } else if (e.op == il::ExprOp::CmpEq && e.operandCount == 2) {
        if (asConst(e.operands[1], c) && c == 0) {
          cond = e.operands[0];
          invert = !invert;
          continue;
        }
        if (asConst(e.operands[0], c) && c == 0) {
          cond = e.operands[1];
          invert = !invert;
          continue;
        }
      } else if ((e.op == il::ExprOp::ZExt || e.op == il::ExprOp::SExt) &&
                 e.operandCount == 1) {
        cond = e.operands[0];
        continue;
      } else if (e.op == il::ExprOp::Trunc && e.operandCount == 1 && e.type.isInteger()) {
        const il::Expr& inner = fn.expr(e.operands[0]);
        if (inner.op == il::ExprOp::ZExt && inner.operandCount == 1 &&
            fn.expr(inner.operands[0]).type.isInteger() &&
            fn.expr(inner.operands[0]).type.bits() <= e.type.bits()) {
          cond = inner.operands[0];
          continue;
        }
        if (inner.op == il::ExprOp::Value) {
          const il::ValueId vid{static_cast<uint32_t>(inner.immediate)};
          if (fn.hasValue(vid) && fn.hasOp(fn.value(vid).definition)) {
            const il::Op& def = fn.op(fn.value(vid).definition);
            if (def.type.isInteger() && def.type.bits() <= e.type.bits()) {
              cond = e.operands[0];
              continue;
            }
          }
        }
      }
      break;
    }
    return {cond, invert};
  }

  [[nodiscard]] bool matchStackOffset(il::ExprId addr, int64_t& delta) const noexcept {
    if (!addr.valid() || !fn.hasExpr(addr)) {
      return false;
    }
    const il::Expr& e = fn.expr(addr);
    if (e.op == il::ExprOp::EntryReg) {
      const il::RegId reg{static_cast<uint32_t>(e.immediate)};
      if (fn.registers().contains(reg) &&
          fn.registers()[reg].regClass == il::RegClass::StackPointer) {
        delta = 0;
        return true;
      }
      return false;
    }
    if ((e.op == il::ExprOp::Add || e.op == il::ExprOp::Sub) && e.operandCount == 2) {
      uint64_t c = 0;
      int64_t inner = 0;
      if (fn.asConstant(e.operands[1], c) && matchStackOffset(e.operands[0], inner)) {
        delta = e.op == il::ExprOp::Add ? (inner + static_cast<int64_t>(c))
                                        : (inner - static_cast<int64_t>(c));
        return true;
      }
      if (e.op == il::ExprOp::Add && fn.asConstant(e.operands[0], c) &&
          matchStackOffset(e.operands[1], inner)) {
        delta = inner + static_cast<int64_t>(c);
        return true;
      }
    }
    return false;
  }

  [[nodiscard]] std::optional<il::ExprId> findStackStore(il::OpId loadOpId,
                                                         il::BlockId loadBlock,
                                                         int64_t delta,
                                                         unsigned loadBits) const {
    if (!loadBlock.valid() || !fn.hasBlock(loadBlock)) {
      return std::nullopt;
    }
    il::BlockId cur = loadBlock;
    bool skipAfterLoad = true;
    for (unsigned step = 0; step < 16 && cur.valid(); ++step) {
      const auto& ops = fn.block(cur).ops;
      for (std::size_t i = ops.size(); i > 0; --i) {
        const il::OpId opId = ops[i - 1];
        if (skipAfterLoad) {
          if (opId == loadOpId) {
            skipAfterLoad = false;
          }
          continue;
        }
        const il::Op& op = fn.op(opId);
        if (op.code == il::OpCode::Call || op.code == il::OpCode::Intrinsic) {
          return std::nullopt;
        }
        if (op.code == il::OpCode::Store) {
          const auto sops = fn.operands(op);
          if (sops.size() < 2) {
            return std::nullopt;
          }
          int64_t sDelta = 0;
          if (matchStackOffset(sops[0], sDelta)) {
            if (sDelta == delta) {
              const il::Type valTy = fn.expr(sops[1]).type;
              if (valTy.isInteger() && valTy.bits() == loadBits) {
                return sops[1];
              }
              return std::nullopt;
            }
            continue;
          }
          uint64_t globalAddr = 0;
          if (!fn.asConstantThroughCasts(sops[0], globalAddr)) {
            return std::nullopt;
          }
        }
      }
      skipAfterLoad = false;
      const il::BlockId parent = dom.idom(cur);
      if (!parent.valid() || parent == cur) {
        break;
      }
      cur = parent;
    }
    return std::nullopt;
  }

  [[nodiscard]] bool checkBudget() {
    if (visitedExprs.size() + visitedValues.size() > opts.maxSliceNodes ||
        vars.size() > opts.maxVariables) {
      aborted = true;
      return false;
    }
    return true;
  }

  std::size_t internVar(SymVarKey key, unsigned width) {
    if (const auto it = varIndex.find(key); it != varIndex.end()) {
      return it->second;
    }
    const std::size_t idx = vars.size();
    vars.push_back(key);
    domains.push_back(VarDomain::full(width));
    varIndex.emplace(key, idx);
    (void)checkBudget();
    return idx;
  }

  void collectExpr(il::ExprId id, uint64_t demandMask) {
    if (aborted || !id.valid() || !fn.hasExpr(id)) {
      return;
    }
    const il::Expr& e = fn.expr(id);
    if (e.type.isScalarInteger()) {
      demandMask &= lowMask(e.type.bits());
    }
    if (!visitedExprs.insert(id.index()).second) {
      // Already visited; still propagate demandMask if it hits a leaf directly.
      if (e.op == il::ExprOp::Value) {
        const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
        if (const auto it = varIndex.find(SymVarKey{SymVarKey::Kind::Value, vid.index()});
            it != varIndex.end()) {
          domains[it->second].observedMask |= demandMask;
        }
      } else if (e.op == il::ExprOp::EntryReg) {
        const il::RegId reg{static_cast<uint32_t>(e.immediate)};
        if (const auto it = varIndex.find(SymVarKey{SymVarKey::Kind::EntryReg, reg.index()});
            it != varIndex.end()) {
          domains[it->second].observedMask |= demandMask;
        }
      } else if (e.op == il::ExprOp::Undef) {
        if (const auto it = varIndex.find(SymVarKey{SymVarKey::Kind::Undef, id.index()});
            it != varIndex.end()) {
          domains[it->second].observedMask |= demandMask;
        }
      }
      return;
    }
    if (!checkBudget()) {
      return;
    }

    const unsigned width = e.type.isInteger() ? e.type.bits() : 64u;
    switch (e.op) {
      case il::ExprOp::Const:
        return;
      case il::ExprOp::Undef: {
        const std::size_t idx = internVar(SymVarKey{SymVarKey::Kind::Undef, id.index()}, width);
        if (!aborted) {
          domains[idx].observedMask |= demandMask;
        }
        return;
      }
      case il::ExprOp::EntryReg: {
        const il::RegId reg{static_cast<uint32_t>(e.immediate)};
        if (entryRegs != nullptr && fn.registers().contains(reg) &&
            entryRegs->resolve(fn.registers().nameOf(reg)).has_value()) {
          return;  // Known platform constant.
        }
        const std::size_t idx = internVar(SymVarKey{SymVarKey::Kind::EntryReg, reg.index()}, width);
        if (!aborted) {
          domains[idx].observedMask |= demandMask;
        }
        return;
      }
      case il::ExprOp::Value: {
        const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
        if (!fn.hasValue(vid)) {
          aborted = true;
          return;
        }
        const il::ValueInfo& info = fn.value(vid);
        if (!fn.hasOp(info.definition)) {
          const std::size_t idx = internVar(SymVarKey{SymVarKey::Kind::Value, vid.index()}, width);
          if (!aborted) {
            domains[idx].observedMask |= demandMask;
          }
          return;
        }
        const il::Op& def = fn.op(info.definition);
        if (def.code == il::OpCode::Load) {
          if (visitedValues.insert(vid.index()).second && checkBudget()) {
            const auto ops = fn.operands(def);
            if (!ops.empty()) {
              int64_t delta = 0;
              if (matchStackOffset(ops[0], delta)) {
                if (const auto stored = findStackStore(info.definition, info.block, delta, width)) {
                  forwardedLoads.emplace(vid.index(), *stored);
                  collectExpr(*stored, demandMask);
                  return;
                }
              }
              collectExpr(ops[0], ~uint64_t{0});
            }
          }
          return;
        }
        if (def.code == il::OpCode::Phi && phiDepth < 4) {
          const auto ops = fn.operands(def);
          std::vector<il::ExprId> arms;
          arms.reserve(ops.size());
          for (const il::ExprId arm : ops) {
            if (arm == id || !arm.valid() || !fn.hasExpr(arm)) {
              continue;
            }
            if (fn.expr(arm).op == il::ExprOp::Undef) {
              continue;
            }
            if (std::find(arms.begin(), arms.end(), arm) == arms.end()) {
              arms.push_back(arm);
            }
          }
          if (!arms.empty() && arms.size() <= 8) {
            if (visitedValues.insert(vid.index()).second && checkBudget()) {
              const std::size_t idx =
                  internVar(SymVarKey{SymVarKey::Kind::PhiChoice, vid.index()}, 64);
              if (!aborted) {
                domains[idx].uMin = 0;
                domains[idx].uMax = static_cast<uint64_t>(arms.size() - 1);
                domains[idx].bits.knownZero = ~lowMask(domains[idx].width);
                phiArms.emplace(vid.index(), arms);
                ++phiDepth;
                for (const il::ExprId arm : arms) {
                  collectExpr(arm, demandMask);
                }
                --phiDepth;
              }
            }
            return;
          }
        }
        // ReadReg, wide/deep Phi, Call, Intrinsic are symbolic leaves.
        const std::size_t idx = internVar(SymVarKey{SymVarKey::Kind::Value, vid.index()}, width);
        if (!aborted) {
          domains[idx].observedMask |= demandMask;
        }
        return;
      }
      case il::ExprOp::Select: {
        collectExpr(e.operands[1], demandMask);
        collectExpr(e.operands[2], demandMask);
        const auto [condKey, invert] = canonicalBoolCond(e.operands[0]);
        (void)invert;
        uint64_t dummy = 0;
        if (!aborted && !asConst(condKey, dummy) &&
            !visitedExprs.contains(condKey.index())) {
          const std::size_t varsBefore = vars.size();
          const std::size_t idx =
              internVar(SymVarKey{SymVarKey::Kind::BoolCond, condKey.index()}, 1);
          if (!aborted && vars.size() > varsBefore) {
            domains[idx].uMin = 0;
            domains[idx].uMax = 1;
            domains[idx].bits.knownZero = ~uint64_t{1};
          }
        }
        return;
      }
      case il::ExprOp::And: {
        uint64_t c = 0;
        if (fn.asConstant(e.operands[1], c)) {
          collectExpr(e.operands[0], demandMask & c);
          return;
        }
        if (fn.asConstant(e.operands[0], c)) {
          collectExpr(e.operands[1], demandMask & c);
          return;
        }
        break;
      }
      case il::ExprOp::ZExt:
      case il::ExprOp::Trunc:
        collectExpr(e.operands[0], demandMask);
        return;
      case il::ExprOp::Extract: {
        const unsigned lo = static_cast<unsigned>(e.immediate);
        const uint64_t shifted = lo < 64 ? (demandMask << lo) : 0;
        collectExpr(e.operands[0], shifted);
        return;
      }
      default:
        break;
    }

    for (uint32_t i = 0; i < e.operandCount; ++i) {
      collectExpr(e.operands[i], ~uint64_t{0});
    }
  }

  /// Strips widening (`ZExt`) and returns the underlying symbolic var index if `id`
  /// is a direct leaf (or `Value` / `EntryReg` / `Undef`).
  [[nodiscard]] std::optional<std::size_t> asVar(il::ExprId id, unsigned* outWidth = nullptr) const {
    while (id.valid() && fn.hasExpr(id)) {
      const il::Expr& e = fn.expr(id);
      if (e.op == il::ExprOp::ZExt && e.operandCount == 1) {
        id = e.operands[0];
        continue;
      }
      if (e.op == il::ExprOp::Value) {
        const auto it = varIndex.find(
            SymVarKey{SymVarKey::Kind::Value, static_cast<uint32_t>(e.immediate)});
        if (it != varIndex.end()) {
          if (outWidth != nullptr) {
            *outWidth = e.type.bits();
          }
          return it->second;
        }
      } else if (e.op == il::ExprOp::EntryReg) {
        const auto it = varIndex.find(
            SymVarKey{SymVarKey::Kind::EntryReg, static_cast<uint32_t>(e.immediate)});
        if (it != varIndex.end()) {
          if (outWidth != nullptr) {
            *outWidth = e.type.bits();
          }
          return it->second;
        }
      } else if (e.op == il::ExprOp::Undef) {
        const auto it = varIndex.find(SymVarKey{SymVarKey::Kind::Undef, id.index()});
        if (it != varIndex.end()) {
          if (outWidth != nullptr) {
            *outWidth = e.type.bits();
          }
          return it->second;
        }
      }
      return std::nullopt;
    }
    return std::nullopt;
  }

  [[nodiscard]] bool asConst(il::ExprId id, uint64_t& out) const {
    if (fn.asConstant(id, out)) {
      return true;
    }
    if (id.valid() && fn.hasExpr(id)) {
      const il::Expr& e = fn.expr(id);
      if (e.op == il::ExprOp::EntryReg && entryRegs != nullptr) {
        const il::RegId reg{static_cast<uint32_t>(e.immediate)};
        if (fn.registers().contains(reg)) {
          if (const auto v = entryRegs->resolve(fn.registers().nameOf(reg))) {
            out = *v;
            return true;
          }
        }
      }
    }
    return false;
  }

  /// Applies an unsigned comparison constraint (`lhs <op> rhs`) to variable domains.
  void applyCmp(il::ExprOp cmpOp, il::ExprId lhs, il::ExprId rhs, bool truth) {
    uint64_t k = 0;
    bool varOnLeft = true;
    std::optional<std::size_t> v = asVar(lhs);
    if (v && asConst(rhs, k)) {
      varOnLeft = true;
    } else if (v = asVar(rhs); v && asConst(lhs, k)) {
      varOnLeft = false;
    } else {
      // Also handle `(var & mask) == const` / `!= const`.
      if ((cmpOp == il::ExprOp::CmpEq || cmpOp == il::ExprOp::CmpNe) &&
          asConst(rhs, k)) {
        const il::Expr& le = fn.expr(lhs);
        uint64_t mask = 0;
        if (le.op == il::ExprOp::And && le.operandCount == 2) {
          std::optional<std::size_t> mv = asVar(le.operands[0]);
          if (mv && asConst(le.operands[1], mask)) {
            applyMaskEq(*mv, mask, k, (cmpOp == il::ExprOp::CmpEq) == truth);
          } else if (mv = asVar(le.operands[1]); mv && asConst(le.operands[0], mask)) {
            applyMaskEq(*mv, mask, k, (cmpOp == il::ExprOp::CmpEq) == truth);
          }
        }
      }
      return;
    }

    VarDomain& dom = domains[*v];
    const uint64_t widthMask = lowMask(dom.width);
    k &= widthMask;

    // Normalize `truth == false` by inverting `cmpOp`.
    if (!truth) {
      switch (cmpOp) {
        case il::ExprOp::CmpEq: cmpOp = il::ExprOp::CmpNe; break;
        case il::ExprOp::CmpNe: cmpOp = il::ExprOp::CmpEq; break;
        case il::ExprOp::CmpLtU: cmpOp = il::ExprOp::CmpLeU; varOnLeft = !varOnLeft; break;
        case il::ExprOp::CmpLeU: cmpOp = il::ExprOp::CmpLtU; varOnLeft = !varOnLeft; break;
        default: return;
      }
    }

    switch (cmpOp) {
      case il::ExprOp::CmpEq:
        dom.uMin = std::max(dom.uMin, k);
        dom.uMax = std::min(dom.uMax, k);
        dom.bits.knownOne |= k;
        dom.bits.knownZero |= (~k & widthMask);
        break;
      case il::ExprOp::CmpNe:
        dom.excluded.push_back(k);
        break;
      case il::ExprOp::CmpLtU:
        if (varOnLeft) {
          // v < k
          if (k == 0) {
            dom.uMin = 1;
            dom.uMax = 0;
          } else {
            dom.uMax = std::min(dom.uMax, k - 1);
          }
        } else {
          // k < v  =>  v >= k + 1
          if (k == widthMask) {
            dom.uMin = 1;
            dom.uMax = 0;
          } else {
            dom.uMin = std::max(dom.uMin, k + 1);
          }
        }
        break;
      case il::ExprOp::CmpLeU:
        if (varOnLeft) {
          // v <= k
          dom.uMax = std::min(dom.uMax, k);
        } else {
          // k <= v
          dom.uMin = std::max(dom.uMin, k);
        }
        break;
      default:
        break;
    }
  }

  void applyMaskEq(std::size_t varIdx, uint64_t mask, uint64_t val, bool isEqual) {
    VarDomain& dom = domains[varIdx];
    const uint64_t widthMask = lowMask(dom.width);
    mask &= widthMask;
    val &= widthMask;
    if (isEqual) {
      if ((val & ~mask) != 0) {
        dom.uMin = 1;
        dom.uMax = 0;  // Unsatisfiable: `(v & mask) == val` with bits outside mask set.
        return;
      }
      dom.bits.knownOne |= val;
      dom.bits.knownZero |= (mask & ~val);
    } else if (val == 0 && std::popcount(mask) == 1) {
      // `(v & singleBit) != 0` => that bit must be 1.
      dom.bits.knownOne |= mask;
    }
  }

  void applyConstraint(il::ExprId cond, bool truth) {
    if (!cond.valid() || !fn.hasExpr(cond)) {
      return;
    }
    const il::Expr& e = fn.expr(cond);
    switch (e.op) {
      case il::ExprOp::Not:
        applyConstraint(e.operands[0], !truth);
        return;
      case il::ExprOp::And:
        if (truth) {
          applyConstraint(e.operands[0], true);
          applyConstraint(e.operands[1], true);
        }
        return;
      case il::ExprOp::Or:
        if (!truth) {
          applyConstraint(e.operands[0], false);
          applyConstraint(e.operands[1], false);
        }
        return;
      case il::ExprOp::CmpEq:
      case il::ExprOp::CmpNe:
      case il::ExprOp::CmpLtU:
      case il::ExprOp::CmpLeU:
        applyCmp(e.op, e.operands[0], e.operands[1], truth);
        return;
      case il::ExprOp::FlagCond: {
        if (!e.operands[0].valid() || !fn.hasExpr(e.operands[0])) {
          return;
        }
        const il::Expr& fd = fn.expr(e.operands[0]);
        if (fd.op != il::ExprOp::FlagDef || fd.operandCount < 2) {
          return;
        }
        const auto flagOp = il::flagDefOp(fd.immediate);
        const auto cc = static_cast<il::ConditionCode>(e.immediate);
        if (flagOp == il::FlagOp::Sub && fd.operandCount == 2) {
          const il::ExprId a = fd.operands[0];
          const il::ExprId b = fd.operands[1];
          switch (cc) {
            case il::ConditionCode::Equal: applyCmp(il::ExprOp::CmpEq, a, b, truth); break;
            case il::ConditionCode::NotEqual: applyCmp(il::ExprOp::CmpNe, a, b, truth); break;
            case il::ConditionCode::CarryClear: applyCmp(il::ExprOp::CmpLtU, a, b, truth); break;
            case il::ConditionCode::UnsignedLessEqual: applyCmp(il::ExprOp::CmpLeU, a, b, truth); break;
            case il::ConditionCode::CarrySet: applyCmp(il::ExprOp::CmpLtU, a, b, !truth); break;
            case il::ConditionCode::UnsignedGreater: applyCmp(il::ExprOp::CmpLeU, a, b, !truth); break;
            default: break;
          }
        } else if (flagOp == il::FlagOp::Logical && fd.operandCount == 1 &&
                   fn.expr(fd.operands[0]).op == il::ExprOp::And) {
          const il::Expr& andExpr = fn.expr(fd.operands[0]);
          if (cc == il::ConditionCode::Equal || cc == il::ConditionCode::NotEqual) {
            const bool isEqZero = (cc == il::ConditionCode::Equal) ? truth : !truth;
            uint64_t mask = 0;
            if (const auto v = asVar(andExpr.operands[0]);
                v && asConst(andExpr.operands[1], mask)) {
              applyMaskEq(*v, mask, 0, isEqZero);
            } else if (const auto v2 = asVar(andExpr.operands[1]);
                       v2 && asConst(andExpr.operands[0], mask)) {
              applyMaskEq(*v2, mask, 0, isEqZero);
            }
          }
        }
        return;
      }
      default:
        return;
    }
  }

  struct EvalVal {
    uint64_t value = 0;
    unsigned width = 64;
  };

  /// Evaluates `id` concretely under `assignment`, supporting image-backed `Load`s.
  [[nodiscard]] bool evalConcrete(il::ExprId id, std::span<const uint64_t> assignment,
                                  EvalVal& out, unsigned depth = 0) const {
    if (depth > 128 || !id.valid() || !fn.hasExpr(id)) {
      return false;
    }
    const il::Expr& e = fn.expr(id);
    if (e.type.isInteger() && e.type.bits() > 64) {
      return false;
    }

    switch (e.op) {
      case il::ExprOp::Const:
        out.width = e.type.isInteger() ? e.type.bits() : 64u;
        out.value = zeroExtend(e.immediate, out.width);
        return true;
      case il::ExprOp::EntryReg: {
        const il::RegId reg{static_cast<uint32_t>(e.immediate)};
        if (entryRegs != nullptr && fn.registers().contains(reg)) {
          if (const auto v = entryRegs->resolve(fn.registers().nameOf(reg))) {
            out.width = e.type.bits();
            out.value = zeroExtend(*v, out.width);
            return true;
          }
        }
        const auto it = varIndex.find(SymVarKey{SymVarKey::Kind::EntryReg, reg.index()});
        if (it == varIndex.end()) {
          return false;
        }
        out.width = e.type.bits();
        out.value = zeroExtend(assignment[it->second], out.width);
        return true;
      }
      case il::ExprOp::Undef: {
        const auto it = varIndex.find(SymVarKey{SymVarKey::Kind::Undef, id.index()});
        if (it == varIndex.end()) {
          return false;
        }
        out.width = e.type.bits();
        out.value = zeroExtend(assignment[it->second], out.width);
        return true;
      }
      case il::ExprOp::Value: {
        const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
        if (const auto it = varIndex.find(SymVarKey{SymVarKey::Kind::Value, vid.index()});
            it != varIndex.end()) {
          out.width = e.type.bits();
          out.value = zeroExtend(assignment[it->second], out.width);
          return true;
        }
        const auto fwdIt = forwardedLoads.find(vid.index());
        if (fwdIt != forwardedLoads.end()) {
          return evalConcrete(fwdIt->second, assignment, out, depth + 1);
        }
        const auto phiIt = phiArms.find(vid.index());
        if (phiIt != phiArms.end()) {
          const auto choiceIt = varIndex.find(SymVarKey{SymVarKey::Kind::PhiChoice, vid.index()});
          if (choiceIt == varIndex.end()) {
            return false;
          }
          const uint64_t armIdx = assignment[choiceIt->second];
          if (armIdx >= phiIt->second.size()) {
            return false;
          }
          return evalConcrete(phiIt->second[armIdx], assignment, out, depth + 1);
        }
        if (!fn.hasValue(vid)) {
          return false;
        }
        const il::ValueInfo& info = fn.value(vid);
        if (!fn.hasOp(info.definition)) {
          return false;
        }
        const il::Op& def = fn.op(info.definition);
        if (def.code != il::OpCode::Load) {
          return false;
        }
        const auto ops = fn.operands(def);
        if (ops.empty() || !e.type.isInteger()) {
          return false;
        }
        EvalVal addr{};
        if (!evalConcrete(ops[0], assignment, addr, depth + 1)) {
          return false;
        }
        const unsigned bytes = e.type.bits() / 8;
        if (bytes == 0 || bytes > 8 || (e.type.bits() % 8) != 0) {
          return false;
        }
        std::array<std::byte, 8> buf{};
        if (!reader(addr.value, std::span<std::byte>(buf).subspan(0, bytes))) {
          return false;
        }
        uint64_t val = 0;
        for (unsigned b = 0; b < bytes; ++b) {
          val |= static_cast<uint64_t>(buf[b]) << (b * 8);
        }
        out.width = e.type.bits();
        out.value = zeroExtend(val, out.width);
        return true;
      }
      case il::ExprOp::FlagCond:
      case il::ExprOp::FlagBit: {
        if (!e.operands[0].valid() || !fn.hasExpr(e.operands[0])) {
          return false;
        }
        const il::Expr& fd = fn.expr(e.operands[0]);
        if (fd.op != il::ExprOp::FlagDef || fd.operandCount == 0 || fd.operandCount > 3) {
          return false;
        }
        std::array<il::ConcreteValue, 3> fops{};
        for (uint32_t i = 0; i < fd.operandCount; ++i) {
          EvalVal fv{};
          if (!evalConcrete(fd.operands[i], assignment, fv, depth + 1)) {
            return false;
          }
          fops[i] = il::ConcreteValue{fv.value, 0};
        }
        const auto flagOp = il::flagDefOp(fd.immediate);
        const unsigned flagWidth = il::flagDefWidth(fd.immediate);
        const uint8_t nzcv = il::evalFlagDef(
            flagOp, flagWidth, std::span<const il::ConcreteValue>(fops).subspan(0, fd.operandCount));
        out.width = 1;
        if (e.op == il::ExprOp::FlagCond) {
          out.value = il::evalCondition(static_cast<il::ConditionCode>(e.immediate), nzcv) ? 1 : 0;
        } else {
          const unsigned bitIdx = static_cast<unsigned>(e.immediate);
          out.value = ((nzcv >> bitIdx) & 1u) != 0 ? 1 : 0;
        }
        return true;
      }
      case il::ExprOp::Select: {
        const auto [condKey, invert] = canonicalBoolCond(e.operands[0]);
        const auto condIt =
            varIndex.find(SymVarKey{SymVarKey::Kind::BoolCond, condKey.index()});
        EvalVal condVal{};
        if (condIt != varIndex.end()) {
          condVal.width = 1;
          condVal.value = (assignment[condIt->second] & 1u) ^ (invert ? 1u : 0u);
        } else if (!evalConcrete(e.operands[0], assignment, condVal, depth + 1)) {
          return false;
        }
        return evalConcrete((condVal.value != 0) ? e.operands[1] : e.operands[2], assignment, out,
                            depth + 1);
      }
      default:
        break;
    }

    std::array<EvalVal, 3> ops{};
    for (uint32_t i = 0; i < e.operandCount; ++i) {
      if (!evalConcrete(e.operands[i], assignment, ops[i], depth + 1)) {
        return false;
      }
    }

    const unsigned w = e.type.isInteger() ? e.type.bits() : 64u;
    out.width = w;
    switch (e.op) {
      case il::ExprOp::Add: out.value = zeroExtend(ops[0].value + ops[1].value, w); return true;
      case il::ExprOp::Sub: out.value = zeroExtend(ops[0].value - ops[1].value, w); return true;
      case il::ExprOp::Mul: out.value = zeroExtend(ops[0].value * ops[1].value, w); return true;
      case il::ExprOp::DivU:
        out.value = ops[1].value == 0 ? 0 : zeroExtend(ops[0].value / ops[1].value, w);
        return true;
      case il::ExprOp::RemU:
        out.value = ops[1].value == 0 ? 0 : zeroExtend(ops[0].value % ops[1].value, w);
        return true;
      case il::ExprOp::DivS: {
        const int64_t a = signExtend(ops[0].value, w);
        const int64_t b = signExtend(ops[1].value, w);
        out.value = b == 0 ? 0 : zeroExtend(static_cast<uint64_t>(a / b), w);
        return true;
      }
      case il::ExprOp::RemS: {
        const int64_t a = signExtend(ops[0].value, w);
        const int64_t b = signExtend(ops[1].value, w);
        out.value = b == 0 ? 0 : zeroExtend(static_cast<uint64_t>(a % b), w);
        return true;
      }
      case il::ExprOp::Neg: out.value = zeroExtend(0ULL - ops[0].value, w); return true;
      case il::ExprOp::And: out.value = zeroExtend(ops[0].value & ops[1].value, w); return true;
      case il::ExprOp::Or: out.value = zeroExtend(ops[0].value | ops[1].value, w); return true;
      case il::ExprOp::Xor: out.value = zeroExtend(ops[0].value ^ ops[1].value, w); return true;
      case il::ExprOp::Not: out.value = zeroExtend(~ops[0].value, w); return true;
      case il::ExprOp::Shl:
        out.value = ops[1].value >= w ? 0 : zeroExtend(ops[0].value << ops[1].value, w);
        return true;
      case il::ExprOp::ShrU:
        out.value = ops[1].value >= w ? 0 : zeroExtend(ops[0].value >> ops[1].value, w);
        return true;
      case il::ExprOp::ShrS: {
        const int64_t s = signExtend(ops[0].value, w);
        const uint64_t sh = ops[1].value >= w ? (w - 1) : ops[1].value;
        out.value = zeroExtend(static_cast<uint64_t>(s >> sh), w);
        return true;
      }
      case il::ExprOp::RotR:
        out.value = rotateRight(ops[0].value, w, static_cast<unsigned>(ops[1].value));
        return true;
      case il::ExprOp::RotL:
        out.value = rotateLeft(ops[0].value, w, static_cast<unsigned>(ops[1].value));
        return true;
      case il::ExprOp::CmpEq: out.value = (ops[0].value == ops[1].value) ? 1 : 0; return true;
      case il::ExprOp::CmpNe: out.value = (ops[0].value != ops[1].value) ? 1 : 0; return true;
      case il::ExprOp::CmpLtU: out.value = (ops[0].value < ops[1].value) ? 1 : 0; return true;
      case il::ExprOp::CmpLeU: out.value = (ops[0].value <= ops[1].value) ? 1 : 0; return true;
      case il::ExprOp::CmpLtS:
        out.value = (signExtend(ops[0].value, ops[0].width) <
                     signExtend(ops[1].value, ops[1].width))
                        ? 1
                        : 0;
        return true;
      case il::ExprOp::CmpLeS:
        out.value = (signExtend(ops[0].value, ops[0].width) <=
                     signExtend(ops[1].value, ops[1].width))
                        ? 1
                        : 0;
        return true;
      case il::ExprOp::ZExt:
      case il::ExprOp::Trunc:
      case il::ExprOp::Bitcast:
        out.value = zeroExtend(ops[0].value, w);
        return true;
      case il::ExprOp::SExt:
        out.value = signExtendTo(ops[0].value, ops[0].width, w);
        return true;
      case il::ExprOp::Extract:
        out.value = extractBits(ops[0].value, static_cast<unsigned>(e.immediate), w);
        return true;
      case il::ExprOp::Concat:
        out.value = zeroExtend((ops[0].value << ops[1].width) | ops[1].value, w);
        return true;
      case il::ExprOp::Select:
        out.value = (ops[0].value != 0) ? ops[1].value : ops[2].value;
        return true;
      default:
        return false;
    }
  }
};

[[nodiscard]] bool enumerateDomain(const VarDomain& dom, unsigned maxDomain,
                                   std::vector<uint64_t>& outValues) {
  if (dom.empty()) {
    return true;  // Empty domain -> 0 values (unsat).
  }
  const uint64_t widthMask = lowMask(dom.width);
  const auto isExcluded = [&](uint64_t v) {
    return std::find(dom.excluded.begin(), dom.excluded.end(), v) != dom.excluded.end();
  };

  // Case 1: Narrowed interval `[uMin, uMax]` is small enough to scan directly.
  if (dom.uMax >= dom.uMin && (dom.uMax - dom.uMin) < maxDomain) {
    for (uint64_t v = dom.uMin; v <= dom.uMax; ++v) {
      if ((v & dom.bits.knownZero) != 0 || ((~v) & dom.bits.knownOne) != 0) {
        continue;
      }
      if (!isExcluded(v)) {
        outValues.push_back(v);
      }
      if (v == dom.uMax) {
        break;
      }
    }
    return true;
  }

  // Case 2: Unconstrained interval, but only a few unknown bits (either from
  // KnownBits constraints or because consumers only observe `observedMask`).
  const uint64_t effectiveMask =
      (dom.observedMask != 0 && dom.uMin == 0 && dom.uMax == widthMask)
          ? (dom.observedMask & widthMask)
          : widthMask;
  const uint64_t freeMask = effectiveMask & ~(dom.bits.knownZero | dom.bits.knownOne);
  const int freeBits = std::popcount(freeMask);
  if (freeBits <= 8 && (uint64_t{1} << freeBits) <= maxDomain) {
    std::array<unsigned, 8> bitPositions{};
    unsigned count = 0;
    for (unsigned b = 0; b < 64 && count < 8; ++b) {
      if ((freeMask >> b) & 1u) {
        bitPositions[count++] = b;
      }
    }
    const uint64_t combos = uint64_t{1} << count;
    for (uint64_t c = 0; c < combos; ++c) {
      uint64_t val = dom.bits.knownOne & effectiveMask;
      for (unsigned i = 0; i < count; ++i) {
        if ((c >> i) & 1u) {
          val |= (uint64_t{1} << bitPositions[i]);
        }
      }
      if (val >= dom.uMin && val <= dom.uMax && !isExcluded(val)) {
        outValues.push_back(val);
      }
    }
    return true;
  }

  return false;
}

}  // namespace

SliceSolveResult solveIndirectSlice(const il::Function& function, const Dominators& dominators,
                                      const ByteReader& reader, const EntryRegFacts* entryRegs,
                                      il::BlockId dispatchBlock, il::ExprId targetExpr,
                                      const SliceSolverOptions& options) {
  SliceSolveResult result;
  if (!options.enabled || !dispatchBlock.valid() || !targetExpr.valid() ||
      !dominators.reachable(dispatchBlock)) {
    return result;
  }

  SliceState state{function, dominators, reader, entryRegs, options};
  state.collectExpr(targetExpr, ~uint64_t{0});
  if (state.aborted) {
    return result;
  }

  // Collect dominating path conditions on edges that uniquely reach `dispatchBlock`.
  il::BlockId cur = dispatchBlock;
  for (unsigned step = 0; step < options.maxDomSteps; ++step) {
    const il::BlockId parent = dominators.idom(cur);
    if (!parent.valid() || parent == cur) {
      break;
    }
    const il::Block& pBlock = function.block(parent);
    if (!pBlock.empty()) {
      const il::Op& term = function.op(pBlock.terminator());
      if (term.code == il::OpCode::CondBranch) {
        const auto ops = function.operands(term);
        const auto targets = function.targets(term);
        if (ops.size() == 1 && targets.size() == 2) {
          const bool takenReaches =
              targets[0] == cur || dominators.dominates(targets[0], cur);
          const bool notTakenReaches =
              targets[1] == cur || dominators.dominates(targets[1], cur);
          if (takenReaches != notTakenReaches) {
            state.constraints.push_back(PathConstraint{ops[0], takenReaches});
          }
        }
      } else if (term.code == il::OpCode::IndirectBranch) {
        const auto ops = function.operands(term);
        const auto targets = function.targets(term);
        if (ops.size() == 1 && targets.size() >= 2) {
          il::BlockId uniqueTarget{};
          unsigned reachingCount = 0;
          for (const il::BlockId tgt : targets) {
            if (tgt == cur || dominators.dominates(tgt, cur)) {
              uniqueTarget = tgt;
              ++reachingCount;
            }
          }
          if (reachingCount == 1 && uniqueTarget.valid() &&
              function.block(uniqueTarget).va != 0) {
            PathConstraint pc;
            pc.cond = ops[0];
            pc.isEq = true;
            pc.expectedValue = function.block(uniqueTarget).va;
            state.constraints.push_back(pc);
          }
        }
      }
    }
    cur = parent;
  }

  // Apply collected dominating constraints to narrow variable domains.
  for (const PathConstraint& pc : state.constraints) {
    if (!pc.isEq && !pc.guardPhiVar.has_value()) {
      state.applyConstraint(pc.cond, pc.expected);
    }
  }

  // Collect edge conditions for each PhiChoice arm so infeasible (arm, branch) pairs are pruned.
  for (std::size_t varIdx = 0; varIdx < state.vars.size(); ++varIdx) {
    if (state.vars[varIdx].kind != SymVarKey::Kind::PhiChoice) {
      continue;
    }
    const il::ValueId phiVid{state.vars[varIdx].id};
    const il::BlockId phiBlock = function.value(phiVid).block;
    if (!phiBlock.valid()) {
      continue;
    }
    const auto& preds = function.block(phiBlock).predecessors;
    for (std::size_t armIdx = 0; armIdx < preds.size(); ++armIdx) {
      const il::BlockId pred = preds[armIdx];
      if (!pred.valid() || !dominators.reachable(pred) || function.block(pred).empty()) {
        continue;
      }
      const il::Op& term = function.op(function.block(pred).terminator());
      if (term.code == il::OpCode::CondBranch) {
        const auto tOps = function.operands(term);
        const auto tTargets = function.targets(term);
        if (tOps.size() == 1 && tTargets.size() == 2 &&
            (tTargets[0] == phiBlock) != (tTargets[1] == phiBlock)) {
          PathConstraint pc;
          pc.cond = tOps[0];
          pc.expected = (tTargets[0] == phiBlock);
          pc.guardPhiVar = varIdx;
          pc.guardPhiArm = armIdx;
          state.constraints.push_back(pc);
        }
      } else if (term.code == il::OpCode::IndirectBranch) {
        const auto tOps = function.operands(term);
        const auto tTargets = function.targets(term);
        if (tOps.size() == 1 && tTargets.size() >= 2 &&
            function.block(phiBlock).va != 0 &&
            std::find(tTargets.begin(), tTargets.end(), phiBlock) != tTargets.end()) {
          PathConstraint pc;
          pc.cond = tOps[0];
          pc.isEq = true;
          pc.expectedValue = function.block(phiBlock).va;
          pc.guardPhiVar = varIdx;
          pc.guardPhiArm = armIdx;
          state.constraints.push_back(pc);
        }
      }
    }
  }

  // Enumerate each variable's candidate values.
  std::vector<std::vector<uint64_t>> perVarValues(state.vars.size());
  uint64_t totalCombos = 1;
  for (std::size_t i = 0; i < state.vars.size(); ++i) {
    if (!enumerateDomain(state.domains[i], options.maxDomainPerVar, perVarValues[i])) {
      return result;  // Domain too large to enumerate cleanly.
    }
    if (perVarValues[i].empty()) {
      result.unsat = true;
      return result;
    }
    totalCombos *= perVarValues[i].size();
    if (totalCombos > options.maxEvaluations) {
      return result;
    }
  }

  // Evaluate all combinations in the Cartesian product.
  std::vector<uint64_t> assignment(state.vars.size(), 0);
  const auto evaluateAssignment = [&]() {
    ++result.evaluations;
    for (const PathConstraint& pc : state.constraints) {
      if (pc.guardPhiVar.has_value() && assignment[*pc.guardPhiVar] != pc.guardPhiArm) {
        continue;
      }
      SliceState::EvalVal condVal{};
      if (state.evalConcrete(pc.cond, assignment, condVal)) {
        if (pc.isEq) {
          if (condVal.value != pc.expectedValue) {
            return;
          }
        } else if ((condVal.value != 0) != pc.expected) {
          return;
        }
      }
    }
    SliceState::EvalVal targetVal{};
    if (!state.evalConcrete(targetExpr, assignment, targetVal)) {
      return;
    }
    const uint64_t va = targetVal.value;
    if (va != 0 && (va % 4) == 0) {
      result.targets.push_back(va);
    }
  };

  if (state.vars.empty()) {
    evaluateAssignment();
  } else {
    std::vector<std::size_t> indices(state.vars.size(), 0);
    while (true) {
      for (std::size_t i = 0; i < state.vars.size(); ++i) {
        assignment[i] = perVarValues[i][indices[i]];
      }
      evaluateAssignment();

      std::size_t pos = state.vars.size();
      while (pos > 0) {
        --pos;
        if (++indices[pos] < perVarValues[pos].size()) {
          break;
        }
        indices[pos] = 0;
        if (pos == 0) {
          goto done;
        }
      }
    }
  done:;
  }

  std::sort(result.targets.begin(), result.targets.end());
  result.targets.erase(std::unique(result.targets.begin(), result.targets.end()),
                       result.targets.end());
  return result;
}

}  // namespace xdec::analysis
