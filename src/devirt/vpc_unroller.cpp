#include "xdec/devirt/vpc_unroller.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <deque>
#include <format>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "xdec/il/ceval.h"
#include "xdec/spec/lift.h"
#include "xdec/support/bits.h"

namespace xdec::devirt {

namespace {

constexpr uint64_t kSymbolicVpc = ~uint64_t{0};

struct NodeKey {
  uint64_t pc = 0;
  uint64_t vpc = kSymbolicVpc;

  bool operator==(const NodeKey& o) const noexcept {
    return pc == o.pc && vpc == o.vpc;
  }
};

struct NodeKeyHash {
  std::size_t operator()(const NodeKey& k) const noexcept {
    const std::size_t h1 = std::hash<uint64_t>{}(k.pc);
    const std::size_t h2 = std::hash<uint64_t>{}(k.vpc);
    return h1 ^ (h2 + 0x9e3779b97f4a7c15ULL + (h1 << 6) + (h1 >> 2));
  }
};

struct AbstractVal {
  enum class Kind : uint8_t { Top, Concrete, Pair };
  Kind kind = Kind::Top;
  uint64_t value = 0;
  /// When kind == Pair: represents `cond ? value : falseValue` (correlated
  /// two-arm Select propagation for OLLVM/VM conditional indirect branches).
  il::ExprId cond{};
  uint64_t falseValue = 0;

  [[nodiscard]] bool isConcrete() const noexcept {
    return kind == Kind::Concrete;
  }
  [[nodiscard]] bool isPair() const noexcept { return kind == Kind::Pair; }

  static AbstractVal top() noexcept { return AbstractVal{}; }
  static AbstractVal concrete(uint64_t v) noexcept {
    AbstractVal a;
    a.kind = Kind::Concrete;
    a.value = v;
    return a;
  }
  static AbstractVal pair(il::ExprId c, uint64_t tVal, uint64_t fVal) noexcept {
    if (tVal == fVal) return concrete(tVal);
    AbstractVal a;
    a.kind = Kind::Pair;
    a.cond = c;
    a.value = tVal;
    a.falseValue = fVal;
    return a;
  }
};

struct AbstractState {
  /// Root register index -> abstract 64-bit value. Missing entries are Top.
  std::unordered_map<uint32_t, AbstractVal> regs;
  /// Byte-addressable concrete memory written during emulation.
  std::unordered_map<uint64_t, uint8_t> mem;
  /// Addresses explicitly marked Top (overriding image rodata/previous writes).
  std::unordered_set<uint64_t> memTop;

  [[nodiscard]] AbstractVal readReg(const il::RegisterFile& rf,
                                    il::RegId reg) const {
    if (!rf.contains(reg)) return AbstractVal::top();
    const il::RegId root = rf.rootOf(reg);
    auto it = regs.find(root.index());
    if (it == regs.end() || it->second.kind == AbstractVal::Kind::Top) {
      return AbstractVal::top();
    }
    if (it->second.isPair()) {
      const auto& info = rf[reg];
      const unsigned width = info.bits;
      const uint64_t tV =
          (width == 0 || width >= 64)
              ? (it->second.value >> info.offsetInParent)
              : zeroExtend(it->second.value >> info.offsetInParent, width);
      const uint64_t fV =
          (width == 0 || width >= 64)
              ? (it->second.falseValue >> info.offsetInParent)
              : zeroExtend(it->second.falseValue >> info.offsetInParent, width);
      return AbstractVal::pair(it->second.cond, tV, fV);
    }
    const auto& info = rf[reg];
    const uint64_t shifted = it->second.value >> info.offsetInParent;
    const unsigned width = info.bits;
    const uint64_t masked =
        (width == 0 || width >= 64) ? shifted : zeroExtend(shifted, width);
    return AbstractVal::concrete(masked);
  }

  void writeReg(const il::RegisterFile& rf, il::RegId reg, AbstractVal val) {
    if (!rf.contains(reg)) return;
    const il::RegId root = rf.rootOf(reg);
    if (val.kind == AbstractVal::Kind::Top) {
      regs[root.index()] = AbstractVal::top();
      return;
    }
    if (val.isPair()) {
      const auto& info = rf[reg];
      const unsigned width = info.bits;
      const uint64_t tV =
          (width == 0 || width >= 64) ? val.value : zeroExtend(val.value, width);
      const uint64_t fV =
          (width == 0 || width >= 64) ? val.falseValue : zeroExtend(val.falseValue, width);
      regs[root.index()] = AbstractVal::pair(val.cond, tV, fV);
      return;
    }
    const auto& info = rf[reg];
    const unsigned width = info.bits;
    const uint64_t masked =
        (width == 0 || width >= 64) ? val.value : zeroExtend(val.value, width);
    // On AArch64, writing a 32-bit GPR sub-register (w0..w30) zero-extends
    // into the full 64-bit root register (x0..x30).
    if (reg == root || info.zeroExtendsParent) {
      regs[root.index()] = AbstractVal::concrete(masked);
    } else {
      auto cur = regs.find(root.index());
      if (cur == regs.end() || !cur->second.isConcrete()) {
        regs[root.index()] = AbstractVal::top();
      } else {
        const uint64_t fieldMask =
            width >= 64 ? ~uint64_t{0} : (lowMask(width) << info.offsetInParent);
        const uint64_t updated =
            (cur->second.value & ~fieldMask) |
            ((masked << info.offsetInParent) & fieldMask);
        regs[root.index()] = AbstractVal::concrete(updated);
      }
    }
  }

  [[nodiscard]] AbstractVal readMem(uint64_t addr, unsigned bytes,
                                    const binary::BinaryImage& image,
                                    const VpcUnrollOptions& opts) const {
    if (bytes == 0 || bytes > 8) return AbstractVal::top();
    uint64_t acc = 0;
    for (unsigned i = 0; i < bytes; ++i) {
      const uint64_t a = addr + i;
      if (memTop.contains(a)) return AbstractVal::top();
      if (auto it = mem.find(a); it != mem.end()) {
        acc |= static_cast<uint64_t>(it->second) << (i * 8);
        continue;
      }
      // Fall back to read-only binary image or configured bytecode regions.
      bool isRo = image.isImmutable(a, 1);
      if (!isRo) {
        for (const AddressRange& r : opts.bytecodeRanges) {
          if (r.contains(a)) {
            isRo = true;
            break;
          }
        }
      }
      if (!isRo) return AbstractVal::top();
      std::byte b{};
      if (!image.read(a, std::span<std::byte>{&b, 1})) {
        return AbstractVal::top();
      }
      acc |= static_cast<uint64_t>(std::to_integer<uint8_t>(b)) << (i * 8);
    }
    return AbstractVal::concrete(acc);
  }

  void writeMem(uint64_t addr, unsigned bytes, AbstractVal val) {
    if (bytes == 0 || bytes > 8) return;
    for (unsigned i = 0; i < bytes; ++i) {
      const uint64_t a = addr + i;
      if (val.isConcrete()) {
        memTop.erase(a);
        mem[a] = static_cast<uint8_t>((val.value >> (i * 8)) & 0xffu);
      } else {
        mem.erase(a);
        memTop.insert(a);
      }
    }
  }
};

uint64_t readOneVpcLoc(const AbstractState& st, const il::RegisterFile& rf,
                       const binary::BinaryImage& image,
                       const VpcUnrollOptions& opts, const VpcLocation& loc) {
  if (loc.kind == VpcLocationKind::Register) {
    const il::RegId rid = rf.find(loc.regName);
    if (!rid.valid()) return kSymbolicVpc;
    const AbstractVal v = st.readReg(rf, rid);
    return v.isConcrete() ? v.value : kSymbolicVpc;
  }
  if (loc.kind == VpcLocationKind::MemorySlot) {
    const il::RegId baseRid = rf.find(loc.regName);
    if (!baseRid.valid()) return kSymbolicVpc;
    const AbstractVal baseVal = st.readReg(rf, baseRid);
    if (!baseVal.isConcrete()) return kSymbolicVpc;
    const uint64_t slotAddr = static_cast<uint64_t>(
        static_cast<int64_t>(baseVal.value) + loc.offset);
    const AbstractVal v = st.readMem(slotAddr, loc.widthBytes, image, opts);
    return v.isConcrete() ? v.value : kSymbolicVpc;
  }
  if (loc.kind == VpcLocationKind::GlobalAddress) {
    const AbstractVal v =
        st.readMem(loc.globalAddress, loc.widthBytes, image, opts);
    return v.isConcrete() ? v.value : kSymbolicVpc;
  }
  return kSymbolicVpc;
}

uint64_t mixKey64(uint64_t h, uint64_t x) noexcept {
  h ^= x + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
  return h;
}

uint64_t readVpcFromState(const AbstractState& st, const il::RegisterFile& rf,
                          const binary::BinaryImage& image,
                          const VpcUnrollOptions& opts) {
  if (opts.autoContextKey) {
    // Heuristic context fingerprint: hash concrete non-SP registers (sorted by
    // register index for determinism) so distinct OLLVM/VM dispatch states stay
    // separated without needing a manual VPC location.
    const il::RegId spId = rf.find("sp");
    const uint32_t spIdx = spId.valid() ? rf.rootOf(spId).index() : ~uint32_t{0};
    std::vector<std::pair<uint32_t, uint64_t>> concRegs;
    concRegs.reserve(st.regs.size());
    for (const auto& [rIdx, rVal] : st.regs) {
      if (rIdx == spIdx || !rVal.isConcrete()) continue;
      concRegs.emplace_back(rIdx, rVal.value);
    }
    std::sort(concRegs.begin(), concRegs.end());
    uint64_t h = 0xcbf29ce484222325ULL;
    for (const auto& [rIdx, v] : concRegs) {
      h = mixKey64(h, (static_cast<uint64_t>(rIdx) << 32) ^ v);
    }
    return concRegs.empty() ? kSymbolicVpc : h;
  }

  uint64_t primary = readOneVpcLoc(st, rf, image, opts, opts.vpc);
  if (opts.extraVpcKeys.empty()) {
    return primary;
  }
  uint64_t h = mixKey64(0xcbf29ce484222325ULL, primary);
  for (const VpcLocation& extra : opts.extraVpcKeys) {
    h = mixKey64(h, readOneVpcLoc(st, rf, image, opts, extra));
  }
  return h;
}

AbstractVal evalExprAbstract(
    const il::Function& fn, il::ExprId id,
    const std::unordered_map<uint32_t, AbstractVal>& localVals,
    const std::unordered_map<uint32_t, il::ValueId>& valMap,
    const std::unordered_map<uint64_t, il::ExprId>& condKeyByNzcvVal,
    std::unordered_map<uint32_t, AbstractVal>& memo) {
  if (!id.valid()) return AbstractVal::top();
  if (auto it = memo.find(id.index()); it != memo.end()) {
    return it->second;
  }

  auto sameCondExpr = [&](il::ExprId c1, il::ExprId c2) -> bool {
    if (c1 == c2) return true;
    if (!c1.valid() || !c2.valid()) return false;
    const il::Expr& e1 = fn.expr(c1);
    const il::Expr& e2 = fn.expr(c2);
    if (e1.op == il::ExprOp::FlagCond && e2.op == il::ExprOp::FlagCond &&
        e1.immediate == e2.immediate) {
      const il::Expr& f1 = fn.expr(e1.operands[0]);
      const il::Expr& f2 = fn.expr(e2.operands[0]);
      if (f1.op == il::ExprOp::Value && f2.op == il::ExprOp::Value) {
        const auto i1 = valMap.find(static_cast<uint32_t>(f1.immediate));
        const auto i2 = valMap.find(static_cast<uint32_t>(f2.immediate));
        if (i1 != valMap.end() && i2 != valMap.end()) {
          if (i1->second == i2->second) return true;
          const auto k1 = condKeyByNzcvVal.find(i1->second.index() + 1);
          const auto k2 = condKeyByNzcvVal.find(i2->second.index() + 1);
          if (k1 != condKeyByNzcvVal.end() && k2 != condKeyByNzcvVal.end() &&
              k1->second == k2->second) {
            return true;
          }
        }
      }
    }
    return false;
  };

  const il::Expr& e = fn.expr(id);
  const unsigned bits = e.type.bits();
  auto maskWidth = [bits](uint64_t v) noexcept -> uint64_t {
    return (bits == 0 || bits >= 64) ? v : zeroExtend(v, bits);
  };

  AbstractVal res = AbstractVal::top();

  switch (e.op) {
    case il::ExprOp::Const:
      res = AbstractVal::concrete(maskWidth(e.immediate));
      break;
    case il::ExprOp::Value: {
      const uint32_t vid = static_cast<uint32_t>(e.immediate);
      if (auto it = localVals.find(vid); it != localVals.end()) {
        res = it->second;
      }
      break;
    }
    case il::ExprOp::Undef:
    case il::ExprOp::EntryReg:
      res = AbstractVal::top();
      break;
    case il::ExprOp::Select: {
      const AbstractVal cond = evalExprAbstract(fn, e.operands[0], localVals, valMap, condKeyByNzcvVal, memo);
      if (cond.isConcrete()) {
        res = evalExprAbstract(fn, (cond.value & 1u) ? e.operands[1] : e.operands[2],
                               localVals, valMap, condKeyByNzcvVal, memo);
      } else {
        const AbstractVal t = evalExprAbstract(fn, e.operands[1], localVals, valMap, condKeyByNzcvVal, memo);
        const AbstractVal f = evalExprAbstract(fn, e.operands[2], localVals, valMap, condKeyByNzcvVal, memo);
        if (t.isConcrete() && f.isConcrete()) {
          res = AbstractVal::pair(e.operands[0], t.value, f.value);
        }
      }
      break;
    }
    case il::ExprOp::FlagDef: {
      std::array<il::ConcreteValue, 4> cargs{};
      bool allConcrete = true;
      for (unsigned i = 0; i < e.operandCount && i < 4; ++i) {
        const AbstractVal a = evalExprAbstract(fn, e.operands[i], localVals, valMap, condKeyByNzcvVal, memo);
        if (!a.isConcrete()) {
          allConcrete = false;
          break;
        }
        cargs[i] = il::ConcreteValue{a.value, 0};
      }
      if (allConcrete) {
        const uint8_t nzcv = il::evalFlagDef(
            static_cast<il::FlagOp>(e.immediate & 0xffu),
            static_cast<unsigned>(e.immediate >> 8),
            std::span<const il::ConcreteValue>{cargs.data(), e.operandCount});
        res = AbstractVal::concrete(nzcv);
      }
      break;
    }
    case il::ExprOp::FlagCond: {
      const AbstractVal fl = evalExprAbstract(fn, e.operands[0], localVals, valMap, condKeyByNzcvVal, memo);
      if (fl.isConcrete()) {
        const bool taken = il::evalCondition(
            static_cast<il::ConditionCode>(e.immediate),
            static_cast<uint8_t>(fl.value & 0xfu));
        res = AbstractVal::concrete(taken ? 1ULL : 0ULL);
      }
      break;
    }
    case il::ExprOp::FlagBit: {
      const AbstractVal fl = evalExprAbstract(fn, e.operands[0], localVals, valMap, condKeyByNzcvVal, memo);
      if (fl.isConcrete()) {
        const unsigned bit = static_cast<unsigned>(e.immediate);
        res = AbstractVal::concrete((fl.value >> bit) & 1ULL);
      }
      break;
    }
    case il::ExprOp::ZExt:
    case il::ExprOp::Trunc: {
      const AbstractVal a = evalExprAbstract(fn, e.operands[0], localVals, valMap, condKeyByNzcvVal, memo);
      if (a.isConcrete()) {
        res = AbstractVal::concrete(maskWidth(a.value));
      } else if (a.isPair()) {
        res = AbstractVal::pair(a.cond, maskWidth(a.value),
                                maskWidth(a.falseValue));
      }
      break;
    }
    case il::ExprOp::SExt: {
      const AbstractVal a = evalExprAbstract(fn, e.operands[0], localVals, valMap, condKeyByNzcvVal, memo);
      if (a.isConcrete()) {
        const unsigned srcBits = fn.expr(e.operands[0]).type.bits();
        const uint64_t sext =
            static_cast<uint64_t>(signExtend(a.value, srcBits));
        res = AbstractVal::concrete(maskWidth(sext));
      } else if (a.isPair()) {
        const unsigned srcBits = fn.expr(e.operands[0]).type.bits();
        res = AbstractVal::pair(
            a.cond,
            maskWidth(static_cast<uint64_t>(signExtend(a.value, srcBits))),
            maskWidth(static_cast<uint64_t>(signExtend(a.falseValue, srcBits))));
      }
      break;
    }
    case il::ExprOp::Extract: {
      const AbstractVal a = evalExprAbstract(fn, e.operands[0], localVals, valMap, condKeyByNzcvVal, memo);
      if (a.isConcrete()) {
        const unsigned lowBit = static_cast<unsigned>(e.immediate);
        res = AbstractVal::concrete(maskWidth(a.value >> lowBit));
      }
      break;
    }
    case il::ExprOp::Concat: {
      const AbstractVal hi = evalExprAbstract(fn, e.operands[0], localVals, valMap, condKeyByNzcvVal, memo);
      const AbstractVal lo = evalExprAbstract(fn, e.operands[1], localVals, valMap, condKeyByNzcvVal, memo);
      if (hi.isConcrete() && lo.isConcrete()) {
        const unsigned loBits = fn.expr(e.operands[1]).type.bits();
        if (loBits < 64) {
          res = AbstractVal::concrete(maskWidth((hi.value << loBits) | lo.value));
        }
      }
      break;
    }
    case il::ExprOp::Neg: {
      const AbstractVal a = evalExprAbstract(fn, e.operands[0], localVals, valMap, condKeyByNzcvVal, memo);
      if (a.isConcrete()) {
        res = AbstractVal::concrete(maskWidth(0ULL - a.value));
      }
      break;
    }
    case il::ExprOp::Not: {
      const AbstractVal a = evalExprAbstract(fn, e.operands[0], localVals, valMap, condKeyByNzcvVal, memo);
      if (a.isConcrete()) {
        res = AbstractVal::concrete(maskWidth(~a.value));
      }
      break;
    }
    default: {
      if (e.operandCount == 2) {
        const AbstractVal a = evalExprAbstract(fn, e.operands[0], localVals, valMap, condKeyByNzcvVal, memo);
        const AbstractVal b = evalExprAbstract(fn, e.operands[1], localVals, valMap, condKeyByNzcvVal, memo);
        // Zero-absorbing shortcuts even when one side is Top.
        if (e.op == il::ExprOp::And &&
            ((a.isConcrete() && a.value == 0) || (b.isConcrete() && b.value == 0))) {
          res = AbstractVal::concrete(0);
          break;
        }
        if (e.op == il::ExprOp::Mul &&
            ((a.isConcrete() && a.value == 0) || (b.isConcrete() && b.value == 0))) {
          res = AbstractVal::concrete(0);
          break;
        }
        if (e.op == il::ExprOp::Xor && e.operands[0] == e.operands[1]) {
          res = AbstractVal::concrete(0);
          break;
        }
        if (e.op == il::ExprOp::Sub && e.operands[0] == e.operands[1]) {
          res = AbstractVal::concrete(0);
          break;
        }
        // Correlated 2-arm Pair propagation (e.g. `*(cond ? p1 : p2) + (cond ? off1 : off2)`).
        if ((a.isPair() || b.isPair()) &&
            (a.isConcrete() || a.isPair()) &&
            (b.isConcrete() || b.isPair())) {
          const bool sameCond =
              !a.isPair() || !b.isPair() || sameCondExpr(a.cond, b.cond);
          if (sameCond &&
              (e.op == il::ExprOp::Add || e.op == il::ExprOp::Sub ||
               e.op == il::ExprOp::Xor || e.op == il::ExprOp::And ||
               e.op == il::ExprOp::Or || e.op == il::ExprOp::Shl)) {
            const il::ExprId pairCond = a.isPair() ? a.cond : b.cond;
            const uint64_t aT = a.value;
            const uint64_t aF = a.isPair() ? a.falseValue : a.value;
            const uint64_t bT = b.value;
            const uint64_t bF = b.isPair() ? b.falseValue : b.value;
            auto applyPairOp = [&](uint64_t x, uint64_t y) -> uint64_t {
              switch (e.op) {
                case il::ExprOp::Add: return maskWidth(x + y);
                case il::ExprOp::Sub: return maskWidth(x - y);
                case il::ExprOp::Xor: return maskWidth(x ^ y);
                case il::ExprOp::And: return maskWidth(x & y);
                case il::ExprOp::Or: return maskWidth(x | y);
                case il::ExprOp::Shl: return maskWidth(x << (y & 63u));
                default: return 0;
              }
            };
            res = AbstractVal::pair(pairCond, applyPairOp(aT, bT),
                                    applyPairOp(aF, bF));
            break;
          }
        }
        if (!a.isConcrete() || !b.isConcrete()) break;

        const unsigned opBits = fn.expr(e.operands[0]).type.bits();
        const uint64_t av = a.value;
        const uint64_t bv = b.value;
        switch (e.op) {
          case il::ExprOp::Add: res = AbstractVal::concrete(maskWidth(av + bv)); break;
          case il::ExprOp::Sub: res = AbstractVal::concrete(maskWidth(av - bv)); break;
          case il::ExprOp::Mul: res = AbstractVal::concrete(maskWidth(av * bv)); break;
          case il::ExprOp::DivU:
            res = AbstractVal::concrete(bv ? maskWidth(av / bv) : 0ULL);
            break;
          case il::ExprOp::DivS: {
            const int64_t sa = signExtend(av, opBits);
            const int64_t sb = signExtend(bv, opBits);
            res = AbstractVal::concrete(
                sb != 0 ? maskWidth(static_cast<uint64_t>(sa / sb)) : 0ULL);
            break;
          }
          case il::ExprOp::RemU:
            res = AbstractVal::concrete(bv ? maskWidth(av % bv) : 0ULL);
            break;
          case il::ExprOp::And: res = AbstractVal::concrete(maskWidth(av & bv)); break;
          case il::ExprOp::Or: res = AbstractVal::concrete(maskWidth(av | bv)); break;
          case il::ExprOp::Xor: res = AbstractVal::concrete(maskWidth(av ^ bv)); break;
          case il::ExprOp::Shl: {
            const unsigned sh = static_cast<unsigned>(bv % (opBits ? opBits : 64));
            res = AbstractVal::concrete(maskWidth(av << sh));
            break;
          }
          case il::ExprOp::ShrU: {
            const unsigned sh = static_cast<unsigned>(bv % (opBits ? opBits : 64));
            res = AbstractVal::concrete(maskWidth(av >> sh));
            break;
          }
          case il::ExprOp::ShrS: {
            const unsigned sh = static_cast<unsigned>(bv % (opBits ? opBits : 64));
            const int64_t sa = signExtend(av, opBits);
            res = AbstractVal::concrete(
                maskWidth(static_cast<uint64_t>(sa >> sh)));
            break;
          }
          case il::ExprOp::CmpEq: res = AbstractVal::concrete(av == bv ? 1ULL : 0ULL); break;
          case il::ExprOp::CmpNe: res = AbstractVal::concrete(av != bv ? 1ULL : 0ULL); break;
          case il::ExprOp::CmpLtU: res = AbstractVal::concrete(av < bv ? 1ULL : 0ULL); break;
          case il::ExprOp::CmpLeU: res = AbstractVal::concrete(av <= bv ? 1ULL : 0ULL); break;
          case il::ExprOp::CmpLtS:
            res = AbstractVal::concrete(
                signExtend(av, opBits) < signExtend(bv, opBits) ? 1ULL : 0ULL);
            break;
          case il::ExprOp::CmpLeS:
            res = AbstractVal::concrete(
                signExtend(av, opBits) <= signExtend(bv, opBits) ? 1ULL : 0ULL);
            break;
          default: break;
        }
      }
      break;
    }
  }

  memo[id.index()] = res;
  return res;
}

/// Clones an expression tree from `src` into `dst`, remapping `ValueId` leaves.
il::ExprId cloneExpr(const il::Function& src, il::Function& dst, il::ExprId id,
                     const std::unordered_map<uint32_t, il::ValueId>& valMap,
                     std::unordered_map<uint32_t, il::ExprId>& exprMap) {
  if (!id.valid()) return {};
  if (auto it = exprMap.find(id.index()); it != exprMap.end()) {
    return it->second;
  }
  const il::Expr& e = src.expr(id);
  il::Expr copy = e;
  if (e.op == il::ExprOp::Value) {
    const auto vit = valMap.find(static_cast<uint32_t>(e.immediate));
    copy.immediate = vit != valMap.end() ? vit->second.index() : e.immediate;
  } else {
    for (unsigned i = 0; i < e.operandCount; ++i) {
      copy.operands[i] = cloneExpr(src, dst, e.operands[i], valMap, exprMap);
    }
  }
  const il::ExprId out = dst.intern(copy);
  exprMap[id.index()] = out;
  return out;
}

void clobberCallerSaved(AbstractState& st, const il::RegisterFile& rf) {
  // AAPCS64 caller-saved GPRs x0..x18 and nzcv become Top across calls.
  static constexpr std::array<std::string_view, 20> kClobbered = {{
      "x0",  "x1",  "x2",  "x3",  "x4",  "x5",  "x6",  "x7",  "x8",  "x9",
      "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x18", "nzcv",
  }};
  for (std::string_view name : kClobbered) {
    const il::RegId rid = rf.find(name);
    if (rid.valid()) {
      st.writeReg(rf, rid, AbstractVal::top());
    }
  }
}

}  // namespace

Result<VpcUnrollResult> unrollVpcSensitive(const binary::BinaryImage& image,
                                           const spec::SpecEngine& engine,
                                           const VpcUnrollOptions& options) {
  if (!image.isExecutable(options.entryVa)) {
    return err(DiagCode::UnmappedAddress,
               std::format("entry 0x{:x} is not executable", options.entryVa));
  }

  const il::RegisterFile& rf = engine.program().registers;

  // Symbolized locations persisted across rounds (Pushan §5.3).
  std::unordered_map<NodeKey, std::unordered_set<uint32_t>, NodeKeyHash>
      symbolizedRegs;
  std::unordered_map<NodeKey, std::unordered_set<uint64_t>, NodeKeyHash>
      symbolizedMem;

  // Cache lifted single native blocks by native PC across all rounds.
  std::unordered_map<uint64_t, spec::LiftedBlock> liftedCache;
  auto getLiftedBlock = [&](uint64_t pc) -> Result<const spec::LiftedBlock*> {
    if (auto it = liftedCache.find(pc); it != liftedCache.end()) {
      return &it->second;
    }
    const std::size_t maxBytes = options.maxBlockInstructions * 4;
    std::vector<std::byte> buf;
    buf.reserve(maxBytes);
    for (std::size_t off = 0; off < maxBytes; off += 4) {
      std::byte insnBytes[4]{};
      if (!image.read(pc + off, insnBytes)) break;
      buf.insert(buf.end(), insnBytes, insnBytes + 4);
    }
    if (buf.empty()) {
      return err(DiagCode::UnmappedAddress,
                 std::format("cannot read code bytes at 0x{:x}", pc));
    }
    XDEC_TRY(auto lifted, spec::liftBasicBlock(engine, buf, pc));
    auto [it, _] = liftedCache.emplace(pc, std::move(lifted));
    return &it->second;
  };

  VpcUnrollResult finalResult;
  const unsigned maxRounds =
      options.maxSymbolizationRounds == 0 ? 1 : options.maxSymbolizationRounds;

  for (unsigned round = 1; round <= maxRounds; ++round) {
    auto outFn = std::make_unique<il::Function>(image.arch(), rf, options.entryVa);

    AbstractState initState;
    const uint64_t spInit =
        options.initialSp != 0 ? options.initialSp : 0x7fff00100000ULL;
    if (const il::RegId sp = rf.find("sp"); sp.valid()) {
      initState.writeReg(rf, sp, AbstractVal::concrete(spInit));
    }
    for (const auto& [regName, val] : options.initialRegisters) {
      const il::RegId rid = rf.find(regName);
      if (rid.valid()) {
        initState.writeReg(rf, rid, AbstractVal::concrete(val));
      }
    }

    const uint64_t initVpc = readVpcFromState(initState, rf, image, options);
    const NodeKey entryKey{options.entryVa, initVpc};

    std::unordered_map<NodeKey, il::BlockId, NodeKeyHash> keyToBlock;
    std::unordered_set<uint64_t> usedBlockVas;
    uint64_t nextSyntheticVa =
        std::max<uint64_t>(0x10000000000ULL,
                           (image.memory().highestAddress() + 0x10000ULL) &
                               ~0xfffULL);
    std::unordered_map<NodeKey, AbstractState, NodeKeyHash> visitedEntryState;
    std::unordered_set<NodeKey, NodeKeyHash> expanded;

    auto getOrCreateBlock = [&](const NodeKey& key) -> il::BlockId {
      if (auto it = keyToBlock.find(key); it != keyToBlock.end()) {
        return it->second;
      }
      // Pushan §7: rewrite duplicated `(pc, vpc)` node identifiers into unique
      // decompiler-compatible block addresses so IL verification succeeds.
      uint64_t blockVa = key.pc;
      if (!usedBlockVas.insert(blockVa).second) {
        blockVa = nextSyntheticVa;
        nextSyntheticVa += 0x10;
        usedBlockVas.insert(blockVa);
      }
      const il::BlockId bid = outFn->createBlock(blockVa);
      keyToBlock.emplace(key, bid);
      return bid;
    };

    const il::BlockId entryBlock = getOrCreateBlock(entryKey);
    outFn->setEntryBlock(entryBlock);

    struct WorkItem {
      NodeKey key;
      AbstractState state;
    };
    std::deque<WorkItem> worklist;
    worklist.push_back(WorkItem{entryKey, std::move(initState)});

    bool newSymbolized = false;
    bool hitLimit = false;
    std::size_t prunedOpaque = 0;
    std::size_t resolvedIndirect = 0;
    std::size_t unresolvedIndirect = 0;

    auto applySymbolizedAtNode = [&](const NodeKey& key, AbstractState& st) {
      if (auto it = symbolizedRegs.find(key); it != symbolizedRegs.end()) {
        for (uint32_t rootIdx : it->second) {
          st.regs[rootIdx] = AbstractVal::top();
        }
      }
      if (auto it = symbolizedMem.find(key); it != symbolizedMem.end()) {
        for (uint64_t addr : it->second) {
          st.mem.erase(addr);
          st.memTop.insert(addr);
        }
      }
    };

    const il::RegId spRegId = rf.find("sp");
    const uint32_t spRootIdx =
        spRegId.valid() ? rf.rootOf(spRegId).index() : ~uint32_t{0};

    auto scheduleEdge = [&](uint64_t targetPc, const AbstractState& rawSuccState)
        -> il::BlockId {
      // Strip block-local Pair conditions before crossing block boundaries.
      AbstractState succState = rawSuccState;
      for (auto& [rIdx, rVal] : succState.regs) {
        if (rVal.isPair()) rVal = AbstractVal::top();
      }
      const uint64_t succVpc = readVpcFromState(succState, rf, image, options);
      const NodeKey succKey{targetPc, succVpc};
      const il::BlockId succBlock = getOrCreateBlock(succKey);

      if (auto vit = visitedEntryState.find(succKey);
          vit != visitedEntryState.end()) {
        // Merge check (Pushan §5.3): differing concrete constants at the same
        // (pc, vpc) node trigger symbolization for the next round.
        // Never symbolize the host stack pointer `sp` (losing sp blinds all
        // subsequent local stack accesses).
        const AbstractState& prev = vit->second;
        for (const auto& [rIdx, val] : succState.regs) {
          if (rIdx == spRootIdx) continue;
          auto pit = prev.regs.find(rIdx);
          const bool prevConc = pit != prev.regs.end() && pit->second.isConcrete();
          if ((val.isConcrete() && prevConc && val.value != pit->second.value) ||
              (val.isConcrete() != prevConc)) {
            if (symbolizedRegs[succKey].insert(rIdx).second) {
              newSymbolized = true;
            }
          }
        }
        for (const auto& [rIdx, pval] : prev.regs) {
          if (rIdx == spRootIdx) continue;
          if (pval.isConcrete() && !succState.regs.contains(rIdx)) {
            if (symbolizedRegs[succKey].insert(rIdx).second) {
              newSymbolized = true;
            }
          }
        }
        for (const auto& [addr, byteVal] : succState.mem) {
          auto pit = prev.mem.find(addr);
          if (pit == prev.mem.end() || pit->second != byteVal) {
            if (symbolizedMem[succKey].insert(addr).second) {
              newSymbolized = true;
            }
          }
        }
        for (const auto& [addr, _] : prev.mem) {
          if (!succState.mem.contains(addr)) {
            if (symbolizedMem[succKey].insert(addr).second) {
              newSymbolized = true;
            }
          }
        }
        return succBlock;
      }

      if (!expanded.contains(succKey) &&
          keyToBlock.size() < options.maxBlocks) {
        worklist.push_back(WorkItem{succKey, succState});
      } else if (!expanded.contains(succKey)) {
        hitLimit = true;
      }
      return succBlock;
    };

    while (!worklist.empty()) {
      WorkItem item = std::move(worklist.front());
      worklist.pop_front();

      if (expanded.contains(item.key)) continue;
      applySymbolizedAtNode(item.key, item.state);
      expanded.insert(item.key);
      visitedEntryState.emplace(item.key, item.state);

      const il::BlockId dstBlock = getOrCreateBlock(item.key);

      auto liftedRes = getLiftedBlock(item.key.pc);
      if (!liftedRes) {
        outFn->appendUnreachable(dstBlock, item.key.pc);
        continue;
      }
      const spec::LiftedBlock& lifted = **liftedRes;
      const il::Function& srcFn = *lifted.function;
      const il::Block& srcBlk = srcFn.block(lifted.block);

      AbstractState st = item.state;
      std::unordered_map<uint32_t, AbstractVal> localVals;
      std::unordered_map<uint32_t, il::ValueId> valMap;
      std::unordered_map<uint32_t, il::ExprId> exprMap;
      // Canonicalize repeated ReadReg(nzcv) between flag writes so multiple
      // CSEL instructions sharing one CMP produce identical Pair::cond ExprIds.
      const il::RegId nzcvReg = rf.find("nzcv");
      il::ValueId canonicalNzcvVal{};
      // Intra-block unmodified load cache: repeated loads from the exact same
      // concrete address with no intervening Store/Call yield the same ValueId,
      // and repeated FlagDefs over the same operands produce the same Condition.
      std::unordered_map<uint64_t, il::ExprId> condKeyByNzcvVal;
      std::unordered_map<uint32_t, il::ExprId> regLastExpr;
      std::unordered_map<uint32_t, il::ExprId> valToCanonExpr;
      std::unordered_map<uint64_t, std::pair<unsigned, il::ValueId>>
          unmodifiedLoadVal;
      bool emittedTerminator = false;

      auto canonicalizeForCond = [&](auto&& self, il::ExprId dstId) -> il::ExprId {
        if (!dstId.valid()) return {};
        const il::Expr e = outFn->expr(dstId);
        if (e.op == il::ExprOp::Value) {
          const uint32_t vid = static_cast<uint32_t>(e.immediate);
          if (auto it = valToCanonExpr.find(vid);
              it != valToCanonExpr.end() &&
              outFn->expr(it->second).type == e.type) {
            return it->second;
          }
          return dstId;
        }
        il::Expr copy = e;
        for (unsigned i = 0; i < copy.operandCount; ++i) {
          copy.operands[i] = self(self, copy.operands[i]);
        }
        return outFn->intern(copy);
      };

      for (const il::OpId oid : srcBlk.ops) {
        const il::Op& op = srcFn.op(oid);
        const auto ops = srcFn.operands(op);
        std::unordered_map<uint32_t, AbstractVal> evalMemo;

        switch (op.code) {
          case il::OpCode::Nop:
            break;
          case il::OpCode::ReadReg: {
            const AbstractVal rv = st.readReg(rf, op.reg());
            if (op.result.valid()) {
              localVals[op.result.index()] = rv;
              if (nzcvReg.valid() && rf.rootOf(op.reg()) == nzcvReg) {
                if (!canonicalNzcvVal.valid()) {
                  const il::ValueId newV =
                      outFn->appendReadReg(dstBlock, op.va, op.reg());
                  valMap[op.result.index()] = newV;
                  canonicalNzcvVal = newV;
                  if (auto kit = condKeyByNzcvVal.find(0);
                      kit != condKeyByNzcvVal.end()) {
                    condKeyByNzcvVal[newV.index() + 1] = kit->second;
                  }
                } else {
                  valMap[op.result.index()] = canonicalNzcvVal;
                }
              } else {
                const il::ValueId newV =
                    outFn->appendReadReg(dstBlock, op.va, op.reg());
                valMap[op.result.index()] = newV;
                if (auto rit = regLastExpr.find(rf.rootOf(op.reg()).index());
                    rit != regLastExpr.end()) {
                  valToCanonExpr[newV.index()] = rit->second;
                }
              }
            }
            break;
          }
          case il::OpCode::WriteReg: {
            const AbstractVal wv =
                evalExprAbstract(srcFn, ops[0], localVals, valMap, condKeyByNzcvVal, evalMemo);
            st.writeReg(rf, op.reg(), wv);
            const il::ExprId dstVal =
                cloneExpr(srcFn, *outFn, ops[0], valMap, exprMap);
            const il::ExprId canonVal = canonicalizeForCond(canonicalizeForCond, dstVal);
            if (nzcvReg.valid() && rf.rootOf(op.reg()) == nzcvReg) {
              canonicalNzcvVal = {};
              condKeyByNzcvVal[0] = canonVal;
            } else {
              regLastExpr[rf.rootOf(op.reg()).index()] = canonVal;
            }
            outFn->appendWriteReg(dstBlock, op.va, op.reg(), dstVal);
            break;
          }
          case il::OpCode::Load: {
            const AbstractVal addr =
                evalExprAbstract(srcFn, ops[0], localVals, valMap, condKeyByNzcvVal, evalMemo);
            const unsigned bytes = (op.type.bits() + 7) / 8;
            AbstractVal loaded = AbstractVal::top();
            if (addr.isConcrete()) {
              loaded = st.readMem(addr.value, bytes, image, options);
            } else if (addr.isPair()) {
              const AbstractVal vT =
                  st.readMem(addr.value, bytes, image, options);
              const AbstractVal vF =
                  st.readMem(addr.falseValue, bytes, image, options);
              if (vT.isConcrete() && vF.isConcrete()) {
                loaded = AbstractVal::pair(addr.cond, vT.value, vF.value);
              }
            }
            if (op.result.valid()) {
              localVals[op.result.index()] = loaded;
              if (addr.isConcrete()) {
                if (auto lit = unmodifiedLoadVal.find(addr.value);
                    lit != unmodifiedLoadVal.end() && lit->second.first == bytes) {
                  valMap[op.result.index()] = lit->second.second;
                  break;
                }
              }
              const il::ExprId dstAddr =
                  cloneExpr(srcFn, *outFn, ops[0], valMap, exprMap);
              const il::ValueId newV =
                  outFn->appendLoad(dstBlock, op.va, op.type, dstAddr);
              valMap[op.result.index()] = newV;
              if (addr.isConcrete()) {
                unmodifiedLoadVal[addr.value] = {bytes, newV};
              }
            }
            break;
          }
          case il::OpCode::Store: {
            unmodifiedLoadVal.clear();
            const AbstractVal addr =
                evalExprAbstract(srcFn, ops[0], localVals, valMap, condKeyByNzcvVal, evalMemo);
            const AbstractVal val =
                evalExprAbstract(srcFn, ops[1], localVals, valMap, condKeyByNzcvVal, evalMemo);
            const unsigned bytes = (op.type.bits() + 7) / 8;
            if (addr.isConcrete()) {
              st.writeMem(addr.value, bytes, val);
            } else {
              // Soundness: an unknown-address store may alias any mutable
              // cached byte in abstract memory (rodata/bytecode remain intact).
              st.mem.clear();
            }
            const il::ExprId dstAddr =
                cloneExpr(srcFn, *outFn, ops[0], valMap, exprMap);
            const il::ExprId dstVal =
                cloneExpr(srcFn, *outFn, ops[1], valMap, exprMap);
            outFn->appendStore(dstBlock, op.va, op.type, dstAddr, dstVal);
            break;
          }
          case il::OpCode::Call: {
            unmodifiedLoadVal.clear();
            const il::ExprId dstTgt =
                cloneExpr(srcFn, *outFn, ops[0], valMap, exprMap);
            const il::OpId newOp =
                outFn->appendCall(dstBlock, op.va, dstTgt, op.type);
            if (op.result.valid()) {
              localVals[op.result.index()] = AbstractVal::top();
              valMap[op.result.index()] = outFn->op(newOp).result;
            }
            clobberCallerSaved(st, rf);
            canonicalNzcvVal = {};
            condKeyByNzcvVal.erase(0);
            regLastExpr.clear();
            break;
          }
          case il::OpCode::Intrinsic: {
            std::vector<il::ExprId> dstArgs;
            dstArgs.reserve(ops.size());
            for (const il::ExprId arg : ops) {
              dstArgs.push_back(cloneExpr(srcFn, *outFn, arg, valMap, exprMap));
            }
            const il::OpId newOp = outFn->appendIntrinsic(
                dstBlock, op.va, srcFn.nameOf(op.payload), op.type, dstArgs);
            if (op.result.valid()) {
              localVals[op.result.index()] = AbstractVal::top();
              valMap[op.result.index()] = outFn->op(newOp).result;
            }
            break;
          }
          case il::OpCode::Branch: {
            const auto tgts = srcFn.targets(op);
            const uint64_t targetPc = srcFn.block(tgts[0]).va;
            // Pushan §7: rewrite jumps leaving the VM code region into external
            // executable code as Call + Return.
            if (options.vmCodeRange.end > options.vmCodeRange.start &&
                !options.vmCodeRange.contains(targetPc) &&
                image.isExecutable(targetPc)) {
              outFn->appendCall(dstBlock, op.va,
                                outFn->constant(il::Type::integer(64), targetPc));
              outFn->appendReturn(dstBlock, op.va);
            } else {
              const il::BlockId succ = scheduleEdge(targetPc, st);
              outFn->appendBranch(dstBlock, op.va, succ);
            }
            emittedTerminator = true;
            break;
          }
          case il::OpCode::CondBranch: {
            const AbstractVal cond =
                evalExprAbstract(srcFn, ops[0], localVals, valMap, condKeyByNzcvVal, evalMemo);
            const auto tgts = srcFn.targets(op);
            const uint64_t truePc = srcFn.block(tgts[0]).va;
            const uint64_t falsePc = srcFn.block(tgts[1]).va;
            if (cond.isConcrete()) {
              // Opaque / constant branch: prune the dead arm (Pushan §5.2).
              ++prunedOpaque;
              const uint64_t livePc = (cond.value & 1u) ? truePc : falsePc;
              const il::BlockId succ = scheduleEdge(livePc, st);
              outFn->appendBranch(dstBlock, op.va, succ);
            } else {
              // Symbolic condition: unconditionally explore BOTH arms.
              const il::BlockId tBlk = scheduleEdge(truePc, st);
              const il::BlockId fBlk = scheduleEdge(falsePc, st);
              const il::ExprId dstCond =
                  cloneExpr(srcFn, *outFn, ops[0], valMap, exprMap);
              outFn->appendCondBranch(dstBlock, op.va, dstCond, tBlk, fBlk);
            }
            emittedTerminator = true;
            break;
          }
          case il::OpCode::IndirectBranch: {
            const AbstractVal target =
                evalExprAbstract(srcFn, ops[0], localVals, valMap, condKeyByNzcvVal, evalMemo);
            if (target.isConcrete() && image.isExecutable(target.value)) {
              ++resolvedIndirect;
              if (options.vmCodeRange.end > options.vmCodeRange.start &&
                  !options.vmCodeRange.contains(target.value)) {
                outFn->appendCall(
                    dstBlock, op.va,
                    outFn->constant(il::Type::integer(64), target.value));
                outFn->appendReturn(dstBlock, op.va);
              } else {
                const il::BlockId succ = scheduleEdge(target.value, st);
                outFn->appendBranch(dstBlock, op.va, succ);
              }
            } else if (target.isPair() && image.isExecutable(target.value) &&
                       image.isExecutable(target.falseValue)) {
              // Correlated 2-way conditional indirect branch (e.g. OLLVM CSEL
              // over relocated table slots): collapse every register/memory Pair
              // sharing `target.condKey` on each arm before scheduling!
              ++resolvedIndirect;
              auto sameBranchCond = [&](il::ExprId c1, il::ExprId c2) -> bool {
                if (c1 == c2) return true;
                if (!c1.valid() || !c2.valid()) return false;
                const il::Expr& e1 = srcFn.expr(c1);
                const il::Expr& e2 = srcFn.expr(c2);
                if (e1.op == il::ExprOp::FlagCond &&
                    e2.op == il::ExprOp::FlagCond &&
                    e1.immediate == e2.immediate) {
                  const il::Expr& f1 = srcFn.expr(e1.operands[0]);
                  const il::Expr& f2 = srcFn.expr(e2.operands[0]);
                  if (f1.op == il::ExprOp::Value && f2.op == il::ExprOp::Value) {
                    const auto i1 = valMap.find(static_cast<uint32_t>(f1.immediate));
                    const auto i2 = valMap.find(static_cast<uint32_t>(f2.immediate));
                    if (i1 != valMap.end() && i2 != valMap.end()) {
                      if (i1->second == i2->second) return true;
                      const auto k1 = condKeyByNzcvVal.find(i1->second.index() + 1);
                      const auto k2 = condKeyByNzcvVal.find(i2->second.index() + 1);
                      if (k1 != condKeyByNzcvVal.end() &&
                          k2 != condKeyByNzcvVal.end() &&
                          k1->second == k2->second) {
                        return true;
                      }
                    }
                  }
                }
                return false;
              };
              auto specializeForArm = [&](bool takeTrue) {
                AbstractState armSt = st;
                for (auto& [rIdx, rVal] : armSt.regs) {
                  if (rVal.isPair() && sameBranchCond(rVal.cond, target.cond)) {
                    rVal = AbstractVal::concrete(takeTrue ? rVal.value
                                                          : rVal.falseValue);
                  }
                }
                return armSt;
              };
              const il::BlockId tBlk =
                  scheduleEdge(target.value, specializeForArm(true));
              const il::BlockId fBlk =
                  scheduleEdge(target.falseValue, specializeForArm(false));
              const il::ExprId dstCond =
                  cloneExpr(srcFn, *outFn, target.cond, valMap, exprMap);
              outFn->appendCondBranch(dstBlock, op.va, dstCond, tBlk, fBlk);
            } else {
              ++unresolvedIndirect;
              const il::ExprId dstTgt =
                  cloneExpr(srcFn, *outFn, ops[0], valMap, exprMap);
              outFn->appendIndirectBranch(dstBlock, op.va, dstTgt);
            }
            emittedTerminator = true;
            break;
          }
          case il::OpCode::Return: {
            outFn->appendReturn(dstBlock, op.va);
            emittedTerminator = true;
            break;
          }
          default: {
            outFn->appendUnreachable(dstBlock, op.va);
            emittedTerminator = true;
            break;
          }
        }
        if (emittedTerminator) break;
      }

      if (!emittedTerminator) {
        outFn->appendUnreachable(dstBlock, item.key.pc);
      }
    }

    // Seal any unexpanded blocks (e.g. if maxBlocks was reached) so the emitted
    // Function always passes IL verification cleanly.
    for (const il::BlockId bid : outFn->blockHandles()) {
      if (outFn->block(bid).ops.empty() ||
          !outFn->op(outFn->block(bid).ops.back()).isTerminator()) {
        outFn->appendUnreachable(bid, outFn->block(bid).va);
      }
    }
    outFn->rebuildEdges();

    std::size_t symCount = 0;
    for (const auto& [k, s] : symbolizedRegs) symCount += s.size();
    for (const auto& [k, s] : symbolizedMem) symCount += s.size();

    finalResult.function = std::move(outFn);
    finalResult.entryBlock = entryBlock;
    finalResult.unrolledBlocks = expanded.size();
    finalResult.symbolizationRounds = round;
    finalResult.symbolizedLocations = symCount;
    finalResult.prunedOpaqueBranches = prunedOpaque;
    finalResult.resolvedIndirectBranches = resolvedIndirect;
    finalResult.unresolvedIndirectBranches = unresolvedIndirect;
    finalResult.hitBlockLimit = hitLimit;

    if (!newSymbolized) {
      break;
    }
  }

  return finalResult;
}

}  // namespace xdec::devirt
