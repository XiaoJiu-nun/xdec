#include "vm_analysis_internal.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xdec/il/ceval.h"

namespace xdec::analysis::detail {

namespace {

constexpr uint64_t kFakeVspInit = 0x700000000000ULL;

enum class ProbeInputKind : uint8_t {
  StackSlot = 0,
  IndexedReg,
  FixedSlot,
};

struct ProbeInputSpec {
  ProbeInputKind kind = ProbeInputKind::FixedSlot;
  int64_t offset = 0;       // stack offset (relative to initial vsp) or ctx offset
  uint32_t bfShift = 0;     // for IndexedReg when index comes from insn bitfield
  uint64_t bfMask = 0;
  uint64_t exprFallback = 0;
  CanonicalBase base{};
  unsigned bits = 64;

  friend bool operator==(const ProbeInputSpec&, const ProbeInputSpec&) = default;
};

struct ProbeOutputSpec {
  ProbeInputKind kind = ProbeInputKind::FixedSlot;
  int64_t offset = 0;
  int64_t finalRelativeStackOff = 0;
  uint32_t bfShift = 0;
  uint64_t bfMask = 0;
  int64_t scale = 0;
  CanonicalBase base{};
  unsigned bits = 64;
  il::OpId storeOp{};
};

[[nodiscard]] uint64_t maskBits(uint64_t v, unsigned bits) noexcept {
  if (bits == 0 || bits >= 64) {
    return v;
  }
  return v & ((uint64_t{1} << bits) - 1);
}

[[nodiscard]] int64_t signExtend(uint64_t v, unsigned bits) noexcept {
  if (bits == 0 || bits >= 64) {
    return static_cast<int64_t>(v);
  }
  const uint64_t shift = 64U - bits;
  return static_cast<int64_t>(v << shift) >> shift;
}

[[nodiscard]] std::optional<uint64_t> makeInputKey(const ProbeInputSpec& spec) {
  uint64_t h = static_cast<uint64_t>(spec.kind) * 0x9e3779b97f4a7c15ULL;
  h ^= static_cast<uint64_t>(spec.offset) + 0x517cc1b727220a95ULL;
  h = std::rotl(h, 17);
  h ^= (static_cast<uint64_t>(spec.bfShift) << 32) ^ spec.bfMask ^
       spec.exprFallback;
  h = std::rotl(h, 13);
  h ^= CanonicalBaseHash{}(spec.base);
  return h;
}

struct ProbeEnv {
  const il::Function& fn;
  const HandlerSlice& slice;
  const VmContextProfile& profile;
  const ForwardedLoadMap& fwd;
  std::vector<ProbeInputSpec> inputs;
  std::unordered_map<uint64_t, std::size_t> inputIndexByKey;
  std::unordered_map<uint32_t, std::size_t> loadOpToInput;
  std::unordered_map<uint32_t, int64_t> regFileLoadOps;

  // Dynamic concrete execution state per vector run:
  std::unordered_map<uint32_t, uint64_t> valConcrete;
  std::unordered_map<uint32_t, uint64_t> regConcrete;
  std::unordered_map<int64_t, uint64_t> vStackMem;  // offset from initial vSP -> value
  std::unordered_map<std::size_t, uint64_t> regOrSlotMem;
  uint64_t curVsp = kFakeVspInit;
  std::optional<ProbeOutputSpec> primaryOut;
  std::vector<std::pair<int64_t, uint64_t>> finalStackWrites;
};

[[nodiscard]] std::optional<ProbeInputSpec> classifyInputAddr(
    const il::Function& fn, const VmContextProfile& profile,
    const ForwardedLoadMap& fwd, il::ExprId addrExpr, unsigned valBits) {
  const ResolvedSlotInfo si = inspectAddress(fn, addrExpr, fwd);
  if (!si.valid) {
    return std::nullopt;
  }
  if (isNoiseTarget(profile, si)) {
    return std::nullopt;
  }

  // 1. Virtual stack slot: *(*(vspSlot) + off)
  if (profile.vspSlot.has_value() && !si.isIndexed) {
    const DerefLoad baseLoad = inspectLoadedExpr(fn, si.slot.base, fwd);
    if (baseLoad.isLoad && baseLoad.slotInfo.fixedSlot.has_value() &&
        *baseLoad.slotInfo.fixedSlot == *profile.vspSlot) {
      ProbeInputSpec spec;
      spec.kind = ProbeInputKind::StackSlot;
      spec.offset = si.slot.offset;
      spec.base = profile.vspSlot->base.valid() ? profile.vspSlot->base
                                                : si.baseCanonical;
      spec.bits = valBits > 0 ? valBits : 64;
      return spec;
    }
  }

  // 2. Indexed register file read: *(regFile + idx * scale + off)
  if (si.isIndexed) {
    const bool matchesRegFile =
        !profile.primaryRegFileBase.has_value() ||
        si.baseCanonical == *profile.primaryRegFileBase ||
        (profile.regSlotScale > 0 && si.slot.scale == profile.regSlotScale);
    if (!matchesRegFile) {
      return std::nullopt;
    }
    ProbeInputSpec spec;
    spec.kind = ProbeInputKind::IndexedReg;
    spec.offset = si.slot.offset;
    spec.base = si.baseCanonical;
    spec.bits = valBits > 0 ? valBits : 64;
    if (const auto bf = extractBitfieldInfo(fn, si.slot.index, fwd)) {
      spec.bfShift = bf->shift;
      spec.bfMask = bf->mask;
    } else {
      spec.exprFallback = unwrapCastsAndMasks(fn, si.slot.index, true).index();
    }
    return spec;
  }

  // 3. Fixed ctx / register slot (exclude GlobalConst and control pointers)
  if (si.fixedSlot.has_value()) {
    if (si.fixedSlot->base.kind == CanonicalBaseKind::GlobalConst) {
      return std::nullopt;
    }
    if (profile.vspSlot.has_value() && *si.fixedSlot == *profile.vspSlot) {
      return std::nullopt;
    }
    if (profile.vpcSlot.has_value() && *si.fixedSlot == *profile.vpcSlot) {
      return std::nullopt;
    }
    if (profile.insnWordSlot.has_value() &&
        *si.fixedSlot == *profile.insnWordSlot) {
      return std::nullopt;
    }
    // Skip loads of pointers used purely as bases (e.g., regFile pointer slot).
    if (profile.primaryRegFileBase.has_value() &&
        profile.primaryRegFileBase->kind == CanonicalBaseKind::LoadedSlot &&
        si.fixedSlot->base.kind == CanonicalBaseKind::EntryReg &&
        si.fixedSlot->base.regOrParentId ==
            profile.primaryRegFileBase->regOrParentId &&
        si.fixedSlot->offset == profile.primaryRegFileBase->parentOffset) {
      return std::nullopt;
    }
    ProbeInputSpec spec;
    spec.kind = ProbeInputKind::FixedSlot;
    spec.offset = si.fixedSlot->offset;
    spec.base = si.fixedSlot->base;
    spec.bits = valBits > 0 ? valBits : 64;
    return spec;
  }
  return std::nullopt;
}

[[nodiscard]] bool evalExprConcrete(ProbeEnv& env, il::ExprId id, uint64_t& out,
                                    unsigned depth = 0) {
  if (!id.valid() || !env.fn.hasExpr(id) || depth > 96) {
    return false;
  }
  const il::Expr& e = env.fn.expr(id);
  const unsigned w = e.type.isFlags() ? 8U : e.type.bits();
  const unsigned bits = (w == 0 || w > 64) ? 64U : w;

  switch (e.op) {
    case il::ExprOp::Const:
      out = maskBits(e.immediate, bits);
      return true;
    case il::ExprOp::EntryReg: {
      const il::RegId reg{static_cast<uint32_t>(e.immediate)};
      if (const auto it = env.regConcrete.find(reg.index());
          it != env.regConcrete.end()) {
        out = maskBits(it->second, bits);
        return true;
      }
      // Deterministic non-zero anchor per entry register (avoids alias collisions).
      out = maskBits(0x400000000000ULL + static_cast<uint64_t>(reg.index()) * 0x100000ULL,
                     bits);
      return true;
    }
    case il::ExprOp::Undef:
      out = 0;
      return true;
    case il::ExprOp::Value: {
      const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
      if (const auto vit = env.valConcrete.find(vid.index());
          vit != env.valConcrete.end()) {
        out = maskBits(vit->second, bits);
        return true;
      }
      if (const auto fit = env.fwd.find(vid.index()); fit != env.fwd.end()) {
        return evalExprConcrete(env, fit->second, out, depth + 1);
      }
      if (env.fn.hasValue(vid) && env.fn.hasOp(env.fn.value(vid).definition)) {
        const il::OpId defId = env.fn.value(vid).definition;
        if (const auto lit = env.loadOpToInput.find(defId.index());
            lit != env.loadOpToInput.end()) {
          out = maskBits(env.regOrSlotMem[lit->second], bits);
          return true;
        }
      }
      return false;
    }
    default:
      break;
  }

  std::array<uint64_t, il::kMaxExprOperands> args{};
  std::array<il::ConcreteValue, il::kMaxExprOperands> cargs{};
  for (unsigned i = 0; i < e.operandCount; ++i) {
    if (!evalExprConcrete(env, e.operands[i], args[i], depth + 1)) {
      return false;
    }
    cargs[i] = il::ConcreteValue{args[i], 0};
  }

  auto opBits = [&](unsigned idx) -> unsigned {
    if (idx >= e.operandCount || !env.fn.hasExpr(e.operands[idx])) return 64U;
    const unsigned b = env.fn.expr(e.operands[idx]).type.bits();
    return (b == 0 || b > 64) ? 64U : b;
  };

  switch (e.op) {
    case il::ExprOp::Add:
      out = maskBits(args[0] + args[1], bits);
      return true;
    case il::ExprOp::Sub:
      out = maskBits(args[0] - args[1], bits);
      return true;
    case il::ExprOp::Mul:
      out = maskBits(args[0] * args[1], bits);
      return true;
    case il::ExprOp::DivU:
      out = (args[1] == 0) ? 0 : maskBits(args[0] / args[1], bits);
      return true;
    case il::ExprOp::DivS: {
      const int64_t a = signExtend(args[0], bits);
      const int64_t b = signExtend(args[1], bits);
      if (b == 0 || (a == std::numeric_limits<int64_t>::min() && b == -1)) {
        out = 0;
      } else {
        out = maskBits(static_cast<uint64_t>(a / b), bits);
      }
      return true;
    }
    case il::ExprOp::RemU:
      out = (args[1] == 0) ? 0 : maskBits(args[0] % args[1], bits);
      return true;
    case il::ExprOp::RemS: {
      const int64_t a = signExtend(args[0], bits);
      const int64_t b = signExtend(args[1], bits);
      if (b == 0 || (a == std::numeric_limits<int64_t>::min() && b == -1)) {
        out = 0;
      } else {
        out = maskBits(static_cast<uint64_t>(a % b), bits);
      }
      return true;
    }
    case il::ExprOp::Neg:
      out = maskBits(0ULL - args[0], bits);
      return true;
    case il::ExprOp::And:
      out = maskBits(args[0] & args[1], bits);
      return true;
    case il::ExprOp::Or:
      out = maskBits(args[0] | args[1], bits);
      return true;
    case il::ExprOp::Xor:
      out = maskBits(args[0] ^ args[1], bits);
      return true;
    case il::ExprOp::Not:
      out = maskBits(~args[0], bits);
      return true;
    case il::ExprOp::Shl: {
      const unsigned sh = static_cast<unsigned>(args[1] % bits);
      out = maskBits(args[0] << sh, bits);
      return true;
    }
    case il::ExprOp::ShrU: {
      const unsigned sh = static_cast<unsigned>(args[1] % bits);
      out = maskBits(maskBits(args[0], bits) >> sh, bits);
      return true;
    }
    case il::ExprOp::ShrS: {
      const unsigned sh = static_cast<unsigned>(args[1] % bits);
      const int64_t sa = signExtend(args[0], bits);
      out = maskBits(static_cast<uint64_t>(sa >> sh), bits);
      return true;
    }
    case il::ExprOp::RotR: {
      const unsigned sh = static_cast<unsigned>(args[1] % bits);
      const uint64_t m = maskBits(args[0], bits);
      out = sh == 0 ? m : maskBits((m >> sh) | (m << (bits - sh)), bits);
      return true;
    }
    case il::ExprOp::RotL: {
      const unsigned sh = static_cast<unsigned>(args[1] % bits);
      const uint64_t m = maskBits(args[0], bits);
      out = sh == 0 ? m : maskBits((m << sh) | (m >> (bits - sh)), bits);
      return true;
    }
    case il::ExprOp::CmpEq:
      out = (maskBits(args[0], opBits(0)) == maskBits(args[1], opBits(0))) ? 1 : 0;
      return true;
    case il::ExprOp::CmpNe:
      out = (maskBits(args[0], opBits(0)) != maskBits(args[1], opBits(0))) ? 1 : 0;
      return true;
    case il::ExprOp::CmpLtU:
      out = (maskBits(args[0], opBits(0)) < maskBits(args[1], opBits(0))) ? 1 : 0;
      return true;
    case il::ExprOp::CmpLeU:
      out = (maskBits(args[0], opBits(0)) <= maskBits(args[1], opBits(0))) ? 1 : 0;
      return true;
    case il::ExprOp::CmpLtS:
      out = (signExtend(args[0], opBits(0)) < signExtend(args[1], opBits(0))) ? 1 : 0;
      return true;
    case il::ExprOp::CmpLeS:
      out = (signExtend(args[0], opBits(0)) <= signExtend(args[1], opBits(0))) ? 1 : 0;
      return true;
    case il::ExprOp::ZExt:
    case il::ExprOp::Trunc:
    case il::ExprOp::Bitcast:
      out = maskBits(args[0], bits);
      return true;
    case il::ExprOp::SExt:
      out = maskBits(static_cast<uint64_t>(signExtend(args[0], opBits(0))), bits);
      return true;
    case il::ExprOp::Extract: {
      const unsigned sh = static_cast<unsigned>(e.immediate);
      out = sh >= 64 ? 0 : maskBits(args[0] >> sh, bits);
      return true;
    }
    case il::ExprOp::Concat: {
      const unsigned loBits = opBits(1);
      out = maskBits((args[0] << loBits) | maskBits(args[1], loBits), bits);
      return true;
    }
    case il::ExprOp::Clz: {
      const uint64_t m = maskBits(args[0], bits);
      out = (m == 0)
                ? bits
                : static_cast<uint64_t>(static_cast<unsigned>(std::countl_zero(m)) -
                                        (64U - bits));
      return true;
    }
    case il::ExprOp::Ctz: {
      const uint64_t m = maskBits(args[0], bits);
      out = (m == 0) ? bits : static_cast<uint64_t>(std::countr_zero(m));
      return true;
    }
    case il::ExprOp::PopCount:
      out = static_cast<uint64_t>(std::popcount(maskBits(args[0], bits)));
      return true;
    case il::ExprOp::ByteSwap: {
      const unsigned nBytes = std::max(1U, bits / 8U);
      uint64_t swapped = 0;
      for (unsigned bi = 0; bi < nBytes; ++bi) {
        swapped = (swapped << 8) | ((args[0] >> (bi * 8U)) & 0xffULL);
      }
      out = maskBits(swapped, bits);
      return true;
    }
    case il::ExprOp::Select:
      out = ((args[0] & 1ULL) != 0) ? maskBits(args[1], bits)
                                    : maskBits(args[2], bits);
      return true;
    case il::ExprOp::FlagDef:
      out = il::evalFlagDef(
          il::flagDefOp(e.immediate), il::flagDefWidth(e.immediate),
          std::span<const il::ConcreteValue>(cargs.data(), e.operandCount));
      return true;
    case il::ExprOp::FlagCond:
      out = il::evalCondition(
                static_cast<il::ConditionCode>(e.immediate),
                static_cast<uint8_t>(args[0] & 0xFU))
                ? 1
                : 0;
      return true;
    case il::ExprOp::FlagBit: {
      const auto fb = static_cast<il::FlagBitIndex>(e.immediate);
      const uint8_t nzcv = static_cast<uint8_t>(args[0] & 0xFU);
      switch (fb) {
        case il::FlagBitIndex::Negative: out = (nzcv >> 3) & 1U; return true;
        case il::FlagBitIndex::Zero:     out = (nzcv >> 2) & 1U; return true;
        case il::FlagBitIndex::Carry:    out = (nzcv >> 1) & 1U; return true;
        case il::FlagBitIndex::Overflow: out = nzcv & 1U; return true;
        default: return false;
      }
    }
    default:
      return false;
  }
}

[[nodiscard]] bool runSliceVector(ProbeEnv& env,
                                  const std::vector<uint64_t>& vec,
                                  std::vector<uint64_t>& outValues,
                                  std::optional<ProbeOutputSpec>& outSpec) {
  env.valConcrete.clear();
  env.regConcrete.clear();
  env.vStackMem.clear();
  env.regOrSlotMem.clear();
  env.curVsp = kFakeVspInit;
  env.finalStackWrites.clear();

  for (std::size_t i = 0; i < env.inputs.size(); ++i) {
    const uint64_t masked = maskBits(vec[i], env.inputs[i].bits);
    env.regOrSlotMem[i] = masked;
    if (env.inputs[i].kind == ProbeInputKind::StackSlot) {
      env.vStackMem[env.inputs[i].offset] = masked;
    }
  }

  std::unordered_set<uint32_t> sliceSet;
  sliceSet.reserve(env.slice.blocks.size());
  for (const il::BlockId bid : env.slice.blocks) {
    if (bid.valid()) sliceSet.insert(bid.index());
  }

  il::BlockId cur = env.slice.entry;
  il::BlockId prev{};
  std::size_t steps = 0;
  const std::size_t maxSteps = std::max<std::size_t>(env.slice.blocks.size() * 3, 16);

  std::optional<ProbeOutputSpec> lastRealWrite;
  std::unordered_map<int64_t, uint64_t> lastSlotVal;

  while (cur.valid() && env.fn.hasBlock(cur) && steps++ < maxSteps) {
    const il::Block& b = env.fn.block(cur);
    const std::size_t predCount = b.predecessors.size();
    std::optional<std::size_t> predIdx;
    if (prev.valid()) {
      for (std::size_t p = 0; p < predCount; ++p) {
        if (b.predecessors[p] == prev) {
          predIdx = p;
          break;
        }
      }
    }

    il::BlockId next{};
    for (const il::OpId opId : b.ops) {
      const il::Op& op = env.fn.op(opId);
      const auto ops = env.fn.operands(op);
      const il::ValueId resVal = env.fn.resultOf(opId);

      if (op.code == il::OpCode::Phi) {
        if (resVal.valid() && predIdx.has_value() && *predIdx < ops.size()) {
          uint64_t pv = 0;
          if (evalExprConcrete(env, ops[*predIdx], pv)) {
            env.valConcrete[resVal.index()] = pv;
          }
        }
        continue;
      }

      if (op.code == il::OpCode::ReadReg) {
        if (resVal.valid()) {
          if (const auto rit = env.regConcrete.find(op.reg().index());
              rit != env.regConcrete.end()) {
            env.valConcrete[resVal.index()] = rit->second;
          } else {
            env.valConcrete[resVal.index()] =
                0x400000000000ULL + static_cast<uint64_t>(op.reg().index()) * 0x100000ULL;
          }
        }
        continue;
      }

      if (op.code == il::OpCode::WriteReg && !ops.empty()) {
        uint64_t rv = 0;
        if (evalExprConcrete(env, ops[0], rv)) {
          env.regConcrete[op.reg().index()] = rv;
        }
        continue;
      }

      if (op.code == il::OpCode::Load && !ops.empty()) {
        uint64_t loaded = 0;
        bool found = false;
        // First check if this load is one of the mapped inputs.
        if (const auto lit = env.loadOpToInput.find(opId.index());
            lit != env.loadOpToInput.end()) {
          loaded = env.regOrSlotMem[lit->second];
          found = true;
        } else {
          const ResolvedSlotInfo si = inspectAddress(env.fn, ops[0], env.fwd);
          if (si.valid && env.profile.vspSlot.has_value() &&
              si.fixedSlot.has_value() && *si.fixedSlot == *env.profile.vspSlot) {
            loaded = env.curVsp;
            found = true;
          } else {
            // Check local virtual stack address space if vSP-derived.
            uint64_t concreteAddr = 0;
            if (evalExprConcrete(env, ops[0], concreteAddr) &&
                concreteAddr >= kFakeVspInit - 0x10000 &&
                concreteAddr <= kFakeVspInit + 0x10000) {
              const int64_t stackOff =
                  static_cast<int64_t>(concreteAddr - kFakeVspInit);
              if (const auto vit = env.vStackMem.find(stackOff);
                  vit != env.vStackMem.end()) {
                loaded = vit->second;
                found = true;
              }
            }
            if (!found) {
              // Deterministic non-varying constant for control words / regFile base ptrs.
              loaded = 0x0011223344556677ULL + static_cast<uint64_t>(opId.index()) * 0x1337ULL;
              found = true;
            }
          }
        }
        if (found && resVal.valid()) {
          const unsigned bits = env.fn.value(resVal).type.bits();
          env.valConcrete[resVal.index()] = maskBits(loaded, bits);
        }
        continue;
      }

      if (op.code == il::OpCode::Store && ops.size() >= 2) {
        uint64_t stVal = 0;
        if (!evalExprConcrete(env, ops[1], stVal)) {
          return false;
        }
        const unsigned stBits = env.fn.hasExpr(ops[1]) && env.fn.expr(ops[1]).type.bits() > 0
                                    ? env.fn.expr(ops[1]).type.bits()
                                    : 64U;
        stVal = maskBits(stVal, stBits);

        const ResolvedSlotInfo dst = inspectAddress(env.fn, ops[0], env.fwd);
        if (dst.valid && env.profile.vspSlot.has_value() &&
            dst.fixedSlot.has_value() && *dst.fixedSlot == *env.profile.vspSlot) {
          if (const auto delta =
                  matchSlotDelta(env.fn, *env.profile.vspSlot, ops[1], env.fwd)) {
            env.curVsp = static_cast<uint64_t>(
                static_cast<int64_t>(kFakeVspInit) + *delta);
          } else {
            env.curVsp = stVal;
          }
          continue;
        }
        if (dst.valid && isNoiseTarget(env.profile, dst)) {
          continue;
        }
        if (dst.valid && env.profile.vpcSlot.has_value() &&
            dst.fixedSlot.has_value() && *dst.fixedSlot == *env.profile.vpcSlot) {
          continue;
        }

        // Virtual stack store?
        bool isVstack = false;
        int64_t stackOff = 0;
        if (dst.valid && env.profile.vspSlot.has_value() && !dst.isIndexed) {
          const DerefLoad baseLoad = inspectLoadedExpr(env.fn, dst.slot.base, env.fwd);
          if (baseLoad.isLoad && baseLoad.slotInfo.fixedSlot.has_value() &&
              *baseLoad.slotInfo.fixedSlot == *env.profile.vspSlot) {
            isVstack = true;
            stackOff = dst.slot.offset;
          }
        }
        if (!isVstack && env.profile.vspSlot.has_value()) {
          uint64_t concreteAddr = 0;
          if (evalExprConcrete(env, ops[0], concreteAddr) &&
              concreteAddr >= kFakeVspInit - 0x10000 &&
              concreteAddr <= kFakeVspInit + 0x10000) {
            isVstack = true;
            stackOff = static_cast<int64_t>(concreteAddr - kFakeVspInit);
          }
        }

        if (isVstack) {
          env.vStackMem[stackOff] = stVal;
          ProbeOutputSpec po;
          po.kind = ProbeInputKind::StackSlot;
          po.offset = stackOff;
          po.finalRelativeStackOff = stackOff;
          po.bits = stBits;
          po.storeOp = opId;
          lastRealWrite = po;
          lastSlotVal[stackOff] = stVal;
        } else if (isSlotValidForRegRole(env.profile, dst)) {
          ProbeOutputSpec po;
          if (dst.isIndexed) {
            po.kind = ProbeInputKind::IndexedReg;
            po.scale = dst.slot.scale;
            po.base = dst.baseCanonical;
            if (const auto bf = extractBitfieldInfo(env.fn, dst.slot.index, env.fwd)) {
              po.bfShift = bf->shift;
              po.bfMask = bf->mask;
            }
          } else {
            po.kind = ProbeInputKind::FixedSlot;
            po.offset = dst.fixedSlot->offset;
            po.base = dst.fixedSlot->base;
          }
          po.bits = stBits;
          po.storeOp = opId;
          lastRealWrite = po;
          outValues = {stVal};
        }
        continue;
      }

      if (op.code == il::OpCode::Branch && !b.successors.empty()) {
        next = b.successors[0];
      } else if (op.code == il::OpCode::CondBranch && !ops.empty() &&
                 b.successors.size() >= 2) {
        uint64_t cv = 0;
        if (!evalExprConcrete(env, ops[0], cv)) {
          return false;
        }
        next = ((cv & 1ULL) != 0) ? b.successors[0] : b.successors[1];
      } else if (op.code == il::OpCode::Call) {
        // Unknown calls abort semantic probing cleanly so external side effects
        // don't produce false arithmetic matches.
        return false;
      }
    }

    if (!next.valid() || !sliceSet.contains(next.index())) {
      break;
    }
    prev = cur;
    cur = next;
  }

  if (!lastRealWrite.has_value()) {
    return false;
  }
  outSpec = *lastRealWrite;
  if (lastRealWrite->kind == ProbeInputKind::StackSlot) {
    outValues.clear();
    if (env.inputs.size() == 2 && env.inputs[0].kind == ProbeInputKind::StackSlot &&
        env.inputs[1].kind == ProbeInputKind::StackSlot &&
        env.vStackMem.contains(env.inputs[0].offset) &&
        env.vStackMem.contains(env.inputs[1].offset)) {
      env.finalStackWrites.push_back(
          {env.inputs[0].offset, env.vStackMem.at(env.inputs[0].offset)});
      env.finalStackWrites.push_back(
          {env.inputs[1].offset, env.vStackMem.at(env.inputs[1].offset)});
    }
    outValues.push_back(env.vStackMem.at(lastRealWrite->offset));
  }
  return !outValues.empty();
}

}  // namespace

std::optional<VmHandlerMatch> probeVmSliceSemantics(
    const il::Function& fn, const HandlerSlice& slice,
    const VmContextProfile& profile, const ForwardedLoadMap& fwd,
    const CaseEffectSummary& eff, std::optional<int64_t> vspDelta) {
  if (slice.blocks.empty() || !slice.entry.valid() || !eff.calls.empty()) {
    return std::nullopt;
  }

  ProbeEnv env{fn, slice, profile, fwd, {}, {}, {}, {}, {}, {}, {}, {}, kFakeVspInit,
               std::nullopt, {}};

  // Register every meaningful non-noise Load across all slice blocks.
  for (const il::BlockId bid : slice.blocks) {
    if (!bid.valid() || !fn.hasBlock(bid)) continue;
    for (const il::OpId opId : fn.block(bid).ops) {
      const il::Op& op = fn.op(opId);
      if (op.code != il::OpCode::Load) continue;
      const auto ops = fn.operands(op);
      if (ops.empty()) continue;
      const il::ValueId resVal = fn.resultOf(opId);
      const unsigned bits = resVal.valid() ? fn.value(resVal).type.bits() : 64U;
      auto spec = classifyInputAddr(fn, profile, fwd, ops[0], bits);
      if (!spec.has_value()) continue;
      const uint64_t key = *makeInputKey(*spec);
      auto [it, inserted] = env.inputIndexByKey.try_emplace(key, env.inputs.size());
      if (inserted) {
        if (env.inputs.size() >= 3) {
          return std::nullopt;
        }
        env.inputs.push_back(*spec);
      } else {
        env.inputs[it->second].bits = std::max(env.inputs[it->second].bits, spec->bits);
      }
      env.loadOpToInput[opId.index()] = it->second;
    }
  }

  if (env.inputs.empty() || env.inputs.size() > 2) {
    return std::nullopt;
  }

  // Deterministic boundary + PRNG test vectors (64-bit / truncated per input bitwidth).
  static constexpr std::array<std::array<uint64_t, 2>, 8> kVectors = {{
      {0x0000000000000000ULL, 0x0000000000000000ULL},
      {0x0000000000000001ULL, 0x0000000000000003ULL},
      {0x00000000ffffffffULL, 0x0000000012345678ULL},
      {0x8000000000000000ULL, 0x000000000000001fULL},
      {0x13579bdf02468aceULL, 0xdeadbeefcafebabeULL},
      {0xfedcba9876543210ULL, 0x0f1e2d3c4b5a6978ULL},
      {0xffffffffffffffffULL, 0x0000000000000007ULL},
      {0x7fffffffffffffffULL, 0xaaaaaaaaaaaaaaaaULL},
  }};

  std::optional<ProbeOutputSpec> outputSpec;
  std::array<uint64_t, 8> observed{};
  bool isSwapAll = (env.inputs.size() == 2 &&
                    env.inputs[0].kind == ProbeInputKind::StackSlot &&
                    env.inputs[1].kind == ProbeInputKind::StackSlot);

  for (std::size_t v = 0; v < kVectors.size(); ++v) {
    std::vector<uint64_t> args(env.inputs.size());
    for (std::size_t i = 0; i < env.inputs.size(); ++i) {
      args[i] = kVectors[v][i];
    }
    std::vector<uint64_t> outs;
    std::optional<ProbeOutputSpec> stepSpec;
    if (!runSliceVector(env, args, outs, stepSpec) || !stepSpec.has_value()) {
      return std::nullopt;
    }
    if (!outputSpec.has_value()) {
      outputSpec = stepSpec;
    } else if (outputSpec->kind != stepSpec->kind ||
               outputSpec->bits != stepSpec->bits) {
      return std::nullopt;
    }
    observed[v] = outs[0];

    if (isSwapAll) {
      if (env.finalStackWrites.size() == 2) {
        const uint64_t a = maskBits(args[0], env.inputs[0].bits);
        const uint64_t b = maskBits(args[1], env.inputs[1].bits);
        if (env.finalStackWrites[0].second != b ||
            env.finalStackWrites[1].second != a) {
          isSwapAll = false;
        }
      } else {
        isSwapAll = false;
      }
    }
  }

  if (isSwapAll && !vspDelta.has_value()) {
    VmHandlerMatch m;
    m.kind = VmHandlerKind::StackSwap;
    m.confidence = 93;
    if (profile.vspSlot.has_value()) {
      m.bindings.offsets["sp_off"] = profile.vspSlot->offset;
    }
    m.note = "stack-swap+probe";
    return m;
  }

  const unsigned outBits = (outputSpec->bits == 0 || outputSpec->bits > 64)
                               ? 64U
                               : outputSpec->bits;
  const bool dstIsStack = outputSpec->kind == ProbeInputKind::StackSlot;
  const bool dstIsReg = outputSpec->kind == ProbeInputKind::IndexedReg ||
                        outputSpec->kind == ProbeInputKind::FixedSlot;
  if (!dstIsStack && !dstIsReg) {
    return std::nullopt;
  }

  auto makeRegOrStackMatch = [&](VmHandlerKind rk, VmHandlerKind sk,
                                 il::ExprOp alu, uint8_t conf,
                                 std::string_view tag,
                                 std::optional<uint64_t> imm = std::nullopt)
      -> std::optional<VmHandlerMatch> {
    if (!dstIsStack && profile.primaryRegFileBase.has_value() &&
        outputSpec->kind == ProbeInputKind::FixedSlot) {
      if (imm.has_value() && isRelocationOrOllvmBiasImm(rk, *imm)) {
        return std::nullopt;
      }
      conf = scoreDynamicRegWrite(profile, rk, false, outputSpec->offset,
                                  outBits, conf);
    }
    VmHandlerMatch m;
    m.kind = dstIsStack ? sk : rk;
    m.aluOp = alu;
    m.confidence = conf;
    if (dstIsStack && profile.vspSlot.has_value()) {
      m.bindings.offsets["sp_off"] = profile.vspSlot->offset;
    } else if (outputSpec->kind == ProbeInputKind::FixedSlot) {
      m.bindings.offsets["dst_off"] = outputSpec->offset;
    } else if (outputSpec->scale != 0) {
      m.bindings.offsets["scale"] = outputSpec->scale;
    }
    if (imm.has_value()) {
      m.bindings.consts["imm"] = *imm;
    }
    m.note = std::format("{}+probe", tag);
    return m;
  };

  if (env.inputs.size() == 1) {
    const unsigned inBits = std::min(outBits, env.inputs[0].bits);
    auto matchAll1 = [&](auto&& fn1) -> bool {
      for (std::size_t v = 0; v < kVectors.size(); ++v) {
        const uint64_t x = maskBits(kVectors[v][0], inBits);
        if (maskBits(fn1(x), outBits) != maskBits(observed[v], outBits)) {
          return false;
        }
      }
      return true;
    };

    // Identity move / StackDup
    if (matchAll1([](uint64_t x) { return x; })) {
      if (dstIsStack && vspDelta.has_value() && *vspDelta > 0) {
        return makeRegOrStackMatch(VmHandlerKind::RegMove,
                                   VmHandlerKind::StackDup, il::ExprOp::Const,
                                   91, "dup");
      }
      if (!dstIsStack && !(env.inputs[0].kind == outputSpec->kind &&
                           env.inputs[0].kind == ProbeInputKind::FixedSlot &&
                           env.inputs[0].offset == outputSpec->offset)) {
        return makeRegOrStackMatch(VmHandlerKind::RegMove,
                                   VmHandlerKind::StackDup, il::ExprOp::Const,
                                   89, "id");
      }
    }

    // Unary ops
    if (matchAll1([&](uint64_t x) { return 0ULL - x; })) {
      return makeRegOrStackMatch(VmHandlerKind::RegUnaryOp,
                                 VmHandlerKind::StackUnaryOp, il::ExprOp::Neg,
                                 91, "neg");
    }
    if (matchAll1([&](uint64_t x) { return ~x; })) {
      return makeRegOrStackMatch(VmHandlerKind::RegUnaryOp,
                                 VmHandlerKind::StackUnaryOp, il::ExprOp::Not,
                                 91, "not");
    }
    if (env.inputs[0].bits < outBits &&
        matchAll1([&](uint64_t x) {
          return static_cast<uint64_t>(signExtend(x, env.inputs[0].bits));
        })) {
      return makeRegOrStackMatch(VmHandlerKind::RegCast,
                                 VmHandlerKind::StackUnaryOp, il::ExprOp::SExt,
                                 89, "sext");
    }

    // Binary-with-constant inferred from boundary vectors (vec 0 has x = 0, vec 1 has x = 1):
    const uint64_t yAtZero = maskBits(observed[0], outBits);
    const uint64_t yAtOne = maskBits(observed[1], outBits);

    if (yAtZero != 0 && matchAll1([&](uint64_t x) { return x + yAtZero; })) {
      return makeRegOrStackMatch(VmHandlerKind::RegBinOpImm,
                                 VmHandlerKind::StackBinOp, il::ExprOp::Add,
                                 90, "add-imm", yAtZero);
    }
    if (yAtZero != 0 && matchAll1([&](uint64_t x) { return x ^ yAtZero; })) {
      return makeRegOrStackMatch(VmHandlerKind::RegBinOpImm,
                                 VmHandlerKind::StackBinOp, il::ExprOp::Xor,
                                 90, "xor-imm", yAtZero);
    }
    if (yAtZero != 0 && matchAll1([&](uint64_t x) { return x | yAtZero; })) {
      return makeRegOrStackMatch(VmHandlerKind::RegBinOpImm,
                                 VmHandlerKind::StackBinOp, il::ExprOp::Or,
                                 89, "or-imm", yAtZero);
    }
    if (yAtOne > 1 && matchAll1([&](uint64_t x) { return x * yAtOne; })) {
      return makeRegOrStackMatch(VmHandlerKind::RegBinOpImm,
                                 VmHandlerKind::StackBinOp, il::ExprOp::Mul,
                                 89, "mul-imm", yAtOne);
    }
    return std::nullopt;
  }

  // Two-input behavioral probing
  const unsigned b0 = std::min(outBits, env.inputs[0].bits);
  const unsigned b1 = std::min(outBits, env.inputs[1].bits);
  auto matchAll2 = [&](auto&& fn2) -> bool {
    for (std::size_t v = 0; v < kVectors.size(); ++v) {
      const uint64_t x = maskBits(kVectors[v][0], b0);
      const uint64_t y = maskBits(kVectors[v][1], b1);
      if (maskBits(fn2(x, y), outBits) != maskBits(observed[v], outBits)) {
        return false;
      }
    }
    return true;
  };

  struct BinCandidate {
    il::ExprOp op;
    bool isCmp;
    std::string_view tag;
    uint64_t (*eval)(uint64_t, uint64_t, unsigned);
  };
  static constexpr std::array<BinCandidate, 16> kBinCands = {{
      {il::ExprOp::Add, false, "add",
       [](uint64_t a, uint64_t b, unsigned) { return a + b; }},
      {il::ExprOp::Sub, false, "sub",
       [](uint64_t a, uint64_t b, unsigned) { return a - b; }},
      {il::ExprOp::Sub, false, "sub-rev",
       [](uint64_t a, uint64_t b, unsigned) { return b - a; }},
      {il::ExprOp::Mul, false, "mul",
       [](uint64_t a, uint64_t b, unsigned) { return a * b; }},
      {il::ExprOp::Xor, false, "xor",
       [](uint64_t a, uint64_t b, unsigned) { return a ^ b; }},
      {il::ExprOp::And, false, "and",
       [](uint64_t a, uint64_t b, unsigned) { return a & b; }},
      {il::ExprOp::Or, false, "or",
       [](uint64_t a, uint64_t b, unsigned) { return a | b; }},
      {il::ExprOp::Shl, false, "shl",
       [](uint64_t a, uint64_t b, unsigned w) { return a << (b % w); }},
      {il::ExprOp::ShrU, false, "shru",
       [](uint64_t a, uint64_t b, unsigned w) { return a >> (b % w); }},
      {il::ExprOp::ShrS, false, "shrs",
       [](uint64_t a, uint64_t b, unsigned w) {
         return static_cast<uint64_t>(signExtend(a, w) >> (b % w));
       }},
      {il::ExprOp::CmpEq, true, "cmpeq",
       [](uint64_t a, uint64_t b, unsigned) -> uint64_t { return a == b ? 1 : 0; }},
      {il::ExprOp::CmpNe, true, "cmpne",
       [](uint64_t a, uint64_t b, unsigned) -> uint64_t { return a != b ? 1 : 0; }},
      {il::ExprOp::CmpLtU, true, "cmpltu",
       [](uint64_t a, uint64_t b, unsigned) -> uint64_t { return a < b ? 1 : 0; }},
      {il::ExprOp::CmpLeU, true, "cmpleu",
       [](uint64_t a, uint64_t b, unsigned) -> uint64_t { return a <= b ? 1 : 0; }},
      {il::ExprOp::CmpLtS, true, "cmplts",
       [](uint64_t a, uint64_t b, unsigned w) -> uint64_t {
         return signExtend(a, w) < signExtend(b, w) ? 1 : 0;
       }},
      {il::ExprOp::CmpLeS, true, "cmples",
       [](uint64_t a, uint64_t b, unsigned w) -> uint64_t {
         return signExtend(a, w) <= signExtend(b, w) ? 1 : 0;
       }},
  }};

  for (const BinCandidate& cand : kBinCands) {
    if (matchAll2([&](uint64_t a, uint64_t b) {
          return cand.eval(a, b, outBits);
        })) {
      return makeRegOrStackMatch(
          cand.isCmp ? VmHandlerKind::RegCmp : VmHandlerKind::RegBinOp,
          cand.isCmp ? VmHandlerKind::StackCmp : VmHandlerKind::StackBinOp,
          cand.op, 92, cand.tag);
    }
  }

  return std::nullopt;
}

}  // namespace xdec::analysis::detail
