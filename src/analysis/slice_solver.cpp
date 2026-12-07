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
  enum class Kind : uint8_t { Value, EntryReg, Undef };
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
};

struct SliceState {
  const il::Function& fn;
  const ByteReader& reader;
  const EntryRegFacts* entryRegs = nullptr;
  SliceSolverOptions opts;

  std::unordered_map<SymVarKey, std::size_t, SymVarKeyHash> varIndex;
  std::vector<SymVarKey> vars;
  std::vector<VarDomain> domains;
  std::vector<PathConstraint> constraints;

  std::unordered_set<uint32_t> visitedExprs;
  std::unordered_set<uint32_t> visitedValues;
  bool aborted = false;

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
              collectExpr(ops[0], ~uint64_t{0});
            }
          }
          return;
        }
        // ReadReg, Phi, Call, Intrinsic are symbolic leaves.
        const std::size_t idx = internVar(SymVarKey{SymVarKey::Kind::Value, vid.index()}, width);
        if (!aborted) {
          domains[idx].observedMask |= demandMask;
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

  SliceState state{function, reader, entryRegs, options};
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
      }
    }
    cur = parent;
  }

  // Apply collected constraints to narrow variable domains.
  for (const PathConstraint& pc : state.constraints) {
    state.applyConstraint(pc.cond, pc.expected);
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
      SliceState::EvalVal condVal{};
      if (state.evalConcrete(pc.cond, assignment, condVal)) {
        if ((condVal.value != 0) != pc.expected) {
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
