#include "xdec/analysis/vm_analysis.h"
#include "vm_analysis_internal.h"

#include <algorithm>
#include <array>
#include <format>
#include <queue>
#include <unordered_map>

#include "xdec/analysis/dispatch_region.h"
#include "xdec/analysis/dispatcher_shape.h"
#include "xdec/analysis/effect_summary.h"
#include "xdec/analysis/guided_sym_exec.h"

namespace xdec::analysis {

namespace detail {

[[nodiscard]] bool isTransparentCast(const il::Expr& e) noexcept {
  if (e.operandCount != 1) {
    return false;
  }
  switch (e.op) {
    case il::ExprOp::ZExt:
    case il::ExprOp::SExt:
    case il::ExprOp::Trunc:
    case il::ExprOp::Bitcast:
      return true;
    case il::ExprOp::Extract:
      return e.immediate == 0;
    default:
      return false;
  }
}

[[nodiscard]] il::ExprId unwrapCastsAndMasks(const il::Function& fn,
                                             il::ExprId expr,
                                             bool stripMasks) {
  for (unsigned d = 0; d < 8 && expr.valid() && fn.hasExpr(expr); ++d) {
    const il::Expr& e = fn.expr(expr);
    if (isTransparentCast(e)) {
      expr = e.operands[0];
      continue;
    }
    if (stripMasks && e.op == il::ExprOp::And && e.operandCount == 2) {
      auto isMask = [](uint64_t c) {
        return c == 0xffULL || c == 0xffffULL || c == 0xffffffffULL;
      };
      uint64_t c = 0;
      if (fn.asConstant(e.operands[1], c) && isMask(c)) {
        expr = e.operands[0];
        continue;
      }
      if (fn.asConstant(e.operands[0], c) && isMask(c)) {
        expr = e.operands[1];
        continue;
      }
    }
    break;
  }
  return expr;
}

[[nodiscard]] std::optional<CanonicalSlot> canonicalizeFixedSlot(
    const il::Function& fn, il::ExprId addr) {
  const IndexedSlotRef slot = decomposeIndexedSlot(fn, addr);
  if (!slot.valid() || slot.isIndexed()) {
    return std::nullopt;
  }
  const CanonicalBase base = canonicalizeBase(fn, slot.base);
  if (!base.valid()) {
    return std::nullopt;
  }
  return CanonicalSlot{base, slot.offset};
}

[[nodiscard]] CanonicalBase canonicalizeBase(const il::Function& fn,
                                             il::ExprId expr) {
  expr = unwrapCastsAndMasks(fn, expr, true);
  if (!expr.valid() || !fn.hasExpr(expr)) {
    return {};
  }
  const il::Expr& e = fn.expr(expr);
  uint64_t c = 0;
  if (fn.asConstant(expr, c)) {
    return CanonicalBase{CanonicalBaseKind::GlobalConst, 0, 0, c, false};
  }
  if (e.op == il::ExprOp::EntryReg) {
    const il::RegId reg{static_cast<uint32_t>(e.immediate)};
    const bool isSp = fn.registers().contains(reg) &&
                      fn.registers()[reg].regClass == il::RegClass::StackPointer;
    return CanonicalBase{CanonicalBaseKind::EntryReg, reg.index(), 0, 0, isSp};
  }
  if (e.op == il::ExprOp::Value) {
    const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
    if (fn.hasValue(vid) && fn.hasOp(fn.value(vid).definition)) {
      const il::Op& def = fn.op(fn.value(vid).definition);
      if (def.code == il::OpCode::Load) {
        const auto ops = fn.operands(def);
        if (!ops.empty()) {
          const IndexedSlotRef parent = decomposeIndexedSlot(fn, ops[0]);
          if (parent.valid() && !parent.isIndexed()) {
            const il::ExprId pb = unwrapCastsAndMasks(fn, parent.base, true);
            const il::Expr& pbe = fn.expr(pb);
            if (pbe.op == il::ExprOp::EntryReg) {
              const il::RegId reg{static_cast<uint32_t>(pbe.immediate)};
              return CanonicalBase{CanonicalBaseKind::LoadedSlot, reg.index(),
                                   parent.offset, 0, false};
            }
          }
        }
      }
    }
  }
  return CanonicalBase{CanonicalBaseKind::Expr, 0, 0, expr.index(), false};
}

[[nodiscard]] il::ExprId resolveForwardedExpr(const il::Function& fn,
                                              il::ExprId expr,
                                              const ForwardedLoadMap& fwd,
                                              unsigned depth) {
  if (!expr.valid() || !fn.hasExpr(expr) || depth > 8) {
    return expr;
  }
  const il::ExprId unwrapped = unwrapCastsAndMasks(fn, expr, false);
  const il::Expr& e = fn.expr(unwrapped);
  if (e.op == il::ExprOp::Value) {
    const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
    if (const auto it = fwd.find(vid.index()); it != fwd.end()) {
      return resolveForwardedExpr(fn, it->second, fwd, depth + 1);
    }
  }
  return expr;
}

[[nodiscard]] SlotRegion classifySlotRegion(const VmContextProfile* profile,
                                            const CanonicalSlot& slot) {
  if (!slot.valid()) return SlotRegion::Unknown;
  if (slot.base.isHostSp) return SlotRegion::HostStack;
  if (profile != nullptr) {
    if (profile->primaryRegFileBase.has_value() &&
        slot.base == *profile->primaryRegFileBase) {
      return SlotRegion::RegFile;
    }
    if (profile->primaryCtxBase.has_value() &&
        slot.base == *profile->primaryCtxBase) {
      return SlotRegion::PrimaryCtx;
    }
  }
  return SlotRegion::Other;
}

[[nodiscard]] SlotRegion classifyAddressRegion(const il::Function& fn,
                                               const VmContextProfile* profile,
                                               const ResolvedSlotInfo& addr,
                                               const ForwardedLoadMap& fwd) {
  if (!addr.valid) return SlotRegion::Unknown;
  if (addr.fixedSlot.has_value()) {
    return classifySlotRegion(profile, *addr.fixedSlot);
  }
  if (profile != nullptr) {
    if (addr.isIndexed &&
        ((profile->primaryRegFileBase.has_value() &&
          addr.baseCanonical == *profile->primaryRegFileBase) ||
         (profile->regSlotScale > 0 &&
          addr.slot.scale == profile->regSlotScale))) {
      return SlotRegion::RegFile;
    }
    if (profile->vspSlot.has_value()) {
      const DerefLoad baseLoad = inspectLoadedExpr(fn, addr.slot.base, fwd);
      if (baseLoad.isLoad && baseLoad.slotInfo.fixedSlot.has_value() &&
          *baseLoad.slotInfo.fixedSlot == *profile->vspSlot) {
        return SlotRegion::VirtualStack;
      }
    }
  }
  if (addr.baseCanonical.isHostSp) return SlotRegion::HostStack;
  return SlotRegion::Other;
}

[[nodiscard]] ForwardedLoadMap buildLocalLoadMap(
    const il::Function& fn, const HandlerSlice& slice,
    const VmContextProfile* profile, const VmHelperSummaryMap* helpers) {
  ForwardedLoadMap out;
  // Iterative forward dataflow intersection across slice blocks using
  // partitioned SlotRegion alias invalidation and optional helper summaries.
  // Entries live along ALL paths reaching a merge point survive the merge.
  struct ActiveSlot {
    il::ExprId expr{};
    SlotRegion region = SlotRegion::Other;
    bool operator==(const ActiveSlot& o) const noexcept {
      return expr == o.expr && region == o.region;
    }
  };
  using SlotMap =
      std::unordered_map<CanonicalSlot, ActiveSlot, CanonicalSlotHash>;

  std::unordered_set<uint32_t> sliceSet;
  sliceSet.reserve(slice.blocks.size());
  for (const il::BlockId bid : slice.blocks) {
    if (bid.valid() && fn.hasBlock(bid)) {
      sliceSet.insert(bid.index());
    }
  }

  std::unordered_map<uint32_t, SlotMap> blockOut;
  std::unordered_set<uint32_t> visited;

  auto eraseRegions = [](SlotMap& active, auto pred) {
    for (auto it = active.begin(); it != active.end();) {
      if (pred(it->first, it->second.region)) {
        it = active.erase(it);
      } else {
        ++it;
      }
    }
  };

  constexpr int kMaxDataflowIters = 8;
  for (int iter = 0; iter < kMaxDataflowIters; ++iter) {
    bool changed = false;
    out.clear();

    for (const il::BlockId bid : slice.blocks) {
      if (!bid.valid() || !fn.hasBlock(bid)) continue;

      SlotMap active;
      if (bid != slice.entry) {
        const auto& preds = fn.block(bid).predecessors;
        bool hasExternalPred = false;
        std::vector<const SlotMap*> visitedPreds;
        visitedPreds.reserve(preds.size());
        for (const il::BlockId pid : preds) {
          if (!pid.valid() || !sliceSet.contains(pid.index())) {
            hasExternalPred = true;
            break;
          }
          if (visited.contains(pid.index())) {
            visitedPreds.push_back(&blockOut[pid.index()]);
          }
        }
        if (!hasExternalPred && !visitedPreds.empty()) {
          active = *visitedPreds.front();
          for (std::size_t p = 1; p < visitedPreds.size() && !active.empty();
               ++p) {
            const SlotMap& other = *visitedPreds[p];
            for (auto it = active.begin(); it != active.end();) {
              const auto oit = other.find(it->first);
              if (oit == other.end() || !(oit->second == it->second)) {
                it = active.erase(it);
              } else {
                ++it;
              }
            }
          }
        }
      }

      for (const il::OpId opId : fn.block(bid).ops) {
        const il::Op& op = fn.op(opId);
        const auto operands = fn.operands(op);
        if (op.code == il::OpCode::Call) {
          bool handled = false;
          if (helpers != nullptr && !operands.empty()) {
            uint64_t targetVa = 0;
            if (fn.asConstant(operands[0], targetVa)) {
              if (const auto hit = helpers->find(targetVa);
                  hit != helpers->end()) {
                const VmHelperSummary& hs = hit->second;
                if (hs.behavior == VmHelperBehavior::PurePreserveCtx) {
                  handled = true;
                } else if (hs.behavior == VmHelperBehavior::CtxMutator) {
                  handled = true;
                  eraseRegions(active, [&](const CanonicalSlot& s, SlotRegion r) {
                    if (r == SlotRegion::HostStack) {
                      return !hs.preservesHostStack;
                    }
                    if (r == SlotRegion::PrimaryCtx) {
                      return std::find(hs.writtenArg0Offsets.begin(),
                                       hs.writtenArg0Offsets.end(),
                                       s.offset) != hs.writtenArg0Offsets.end();
                    }
                    return r == SlotRegion::Other;
                  });
                }
              }
            }
          }
          if (!handled) {
            active.clear();
          }
        } else if (op.code == il::OpCode::Load && !operands.empty()) {
          const il::ExprId resAddr = resolveForwardedExpr(fn, operands[0], out);
          if (const auto slot = canonicalizeFixedSlot(fn, resAddr)) {
            if (const auto it = active.find(*slot); it != active.end()) {
              const il::ValueId defVal = fn.resultOf(opId);
              if (defVal.valid()) {
                out[defVal.index()] = it->second.expr;
              }
            }
          }
        } else if (op.code == il::OpCode::Store && operands.size() >= 2) {
          const il::ExprId resAddr = resolveForwardedExpr(fn, operands[0], out);
          const ResolvedSlotInfo dstInfo = inspectAddress(fn, resAddr, out);
          if (dstInfo.valid && dstInfo.fixedSlot.has_value()) {
            active[*dstInfo.fixedSlot] = ActiveSlot{
                resolveForwardedExpr(fn, operands[1], out),
                classifySlotRegion(profile, *dstInfo.fixedSlot)};
          } else {
            const SlotRegion dstReg =
                classifyAddressRegion(fn, profile, dstInfo, out);
            if (dstReg == SlotRegion::RegFile) {
              eraseRegions(active, [](const CanonicalSlot&, SlotRegion r) {
                return r == SlotRegion::RegFile || r == SlotRegion::Other;
              });
            } else if (dstReg == SlotRegion::VirtualStack) {
              eraseRegions(active, [](const CanonicalSlot&, SlotRegion r) {
                return r == SlotRegion::VirtualStack || r == SlotRegion::Other;
              });
            } else if (dstReg == SlotRegion::PrimaryCtx) {
              eraseRegions(active, [](const CanonicalSlot&, SlotRegion r) {
                return r == SlotRegion::PrimaryCtx || r == SlotRegion::Other;
              });
            } else if (dstReg == SlotRegion::HostStack) {
              eraseRegions(active, [](const CanonicalSlot&, SlotRegion r) {
                return r == SlotRegion::HostStack || r == SlotRegion::Other;
              });
            } else {
              eraseRegions(active, [](const CanonicalSlot&, SlotRegion r) {
                return r != SlotRegion::HostStack;
              });
            }
          }
        }
      }

      const bool wasVisited = !visited.insert(bid.index()).second;
      auto& prevOut = blockOut[bid.index()];
      if (!wasVisited || prevOut != active) {
        prevOut = std::move(active);
        changed = true;
      }
    }

    if (!changed) {
      break;
    }
  }
  return out;
}

[[nodiscard]] bool isCompareOp(il::ExprOp op) noexcept {
  const auto cat = il::info(op).category;
  return cat == il::ExprCategory::IntCompare ||
         cat == il::ExprCategory::FloatCompare;
}

[[nodiscard]] bool isFloatOp(il::ExprOp op) noexcept {
  return il::info(op).category == il::ExprCategory::FloatArithmetic;
}

[[nodiscard]] bool isCastOp(il::ExprOp op) noexcept {
  const auto cat = il::info(op).category;
  return cat == il::ExprCategory::Cast || cat == il::ExprCategory::FloatCast;
}

[[nodiscard]] bool isBinaryAlu(il::ExprOp op) noexcept {
  const auto cat = il::info(op).category;
  return cat == il::ExprCategory::IntArithmetic ||
         cat == il::ExprCategory::IntBitwise ||
         cat == il::ExprCategory::IntShift ||
         cat == il::ExprCategory::IntCompare ||
         cat == il::ExprCategory::FloatArithmetic ||
         cat == il::ExprCategory::FloatCompare;
}

[[nodiscard]] ResolvedSlotInfo inspectAddress(const il::Function& fn,
                                              il::ExprId addr,
                                              const ForwardedLoadMap& fwd) {
  ResolvedSlotInfo info;
  const il::ExprId res = resolveForwardedExpr(fn, addr, fwd);
  info.slot = decomposeIndexedSlot(fn, res);
  if (!info.slot.valid()) {
    return info;
  }
  info.valid = true;
  info.isIndexed = info.slot.isIndexed();
  info.baseCanonical = canonicalizeBase(fn, info.slot.base);
  if (!info.isIndexed && info.baseCanonical.valid()) {
    info.fixedSlot = CanonicalSlot{info.baseCanonical, info.slot.offset};
  }
  return info;
}

[[nodiscard]] bool isFloatCastOp(il::ExprOp op) noexcept {
  return il::info(op).category == il::ExprCategory::FloatCast;
}

[[nodiscard]] DerefLoad inspectLoadedExprDepth(const il::Function& fn,
                                               il::ExprId expr,
                                               const ForwardedLoadMap& fwd,
                                               unsigned depth) {
  DerefLoad out;
  if (depth > 4) {
    return out;
  }
  il::ExprId res = unwrapCastsAndMasks(
      fn, resolveForwardedExpr(fn, expr, fwd), true);
  // Also unwrap float<->int conversions (e.g. `scvtf` / `fcvtzs` in tagged-union
  // VMs that coerce integer registers to float or vice versa before ALU ops).
  for (unsigned d = 0; d < 4 && res.valid() && fn.hasExpr(res); ++d) {
    const il::Expr& fe = fn.expr(res);
    if (fe.operandCount == 1 && isFloatCastOp(fe.op)) {
      res = unwrapCastsAndMasks(
          fn, resolveForwardedExpr(fn, fe.operands[0], fwd), true);
      continue;
    }
    break;
  }
  if (!res.valid() || !fn.hasExpr(res)) {
    return out;
  }
  const il::Expr& e = fn.expr(res);
  if (e.op == il::ExprOp::Select && e.operandCount == 3) {
    DerefLoad tArm = inspectLoadedExprDepth(fn, e.operands[1], fwd, depth + 1);
    DerefLoad fArm = inspectLoadedExprDepth(fn, e.operands[2], fwd, depth + 1);
    if (tArm.isLoad && tArm.slotInfo.isIndexed) return tArm;
    if (fArm.isLoad && fArm.slotInfo.isIndexed) return fArm;
    if (tArm.isLoad) return tArm;
    return fArm;
  }
  if (e.op != il::ExprOp::Value) {
    return out;
  }
  const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
  if (!fn.hasValue(vid) || !fn.hasOp(fn.value(vid).definition)) {
    return out;
  }
  const il::Op& def = fn.op(fn.value(vid).definition);
  if (def.code == il::OpCode::Phi) {
    DerefLoad bestArm;
    for (const il::ExprId arm : fn.operands(def)) {
      if (arm == res) continue;
      const il::ExprOp armOp = fn.expr(arm).op;
      if (armOp == il::ExprOp::Undef) continue;
      DerefLoad cand = inspectLoadedExprDepth(fn, arm, fwd, depth + 1);
      if (cand.isLoad) {
        if (cand.slotInfo.isIndexed) {
          return cand;
        }
        if (!bestArm.isLoad) {
          bestArm = std::move(cand);
        }
      }
    }
    return bestArm;
  }
  if (def.code != il::OpCode::Load) {
    return out;
  }
  const auto ops = fn.operands(def);
  if (ops.empty()) {
    return out;
  }
  out.isLoad = true;
  out.loadOp = fn.value(vid).definition;
  out.slotInfo = inspectAddress(fn, ops[0], fwd);
  return out;
}

[[nodiscard]] DerefLoad inspectLoadedExpr(const il::Function& fn,
                                          il::ExprId expr,
                                          const ForwardedLoadMap& fwd) {
  return inspectLoadedExprDepth(fn, expr, fwd, 0);
}

[[nodiscard]] bool isNoiseTarget(const VmContextProfile& profile,
                                 const ResolvedSlotInfo& target) {
  if (!target.fixedSlot.has_value()) {
    return false;
  }
  return profile.stateVarSlots.contains(*target.fixedSlot) ||
         profile.spillSlots.contains(*target.fixedSlot) ||
         profile.handoffSpillSlots.contains(*target.fixedSlot);
}

}  // namespace detail

using namespace detail;

namespace {

void hashCombine(std::size_t& seed, uint64_t v) noexcept {
  seed ^= std::hash<uint64_t>{}(v) + 0x9e3779b97f4a7c15ULL + (seed << 6) +
          (seed >> 2);
}

using FrameAliasMap = std::unordered_map<uint32_t, std::pair<il::RegId, int64_t>>;

[[nodiscard]] FrameAliasMap buildFrameAliasMap(const il::Function& fn) {
  FrameAliasMap aliases;
  const il::BlockId entry = fn.entryBlock();
  if (!entry.valid() || !fn.hasBlock(entry)) {
    return aliases;
  }
  for (const il::OpId opId : fn.block(entry).ops) {
    const il::Op& op = fn.op(opId);
    if (op.code != il::OpCode::WriteReg) continue;
    const auto ops = fn.operands(op);
    if (ops.empty()) continue;
    const IndexedSlotRef decomposed = decomposeIndexedSlot(fn, ops[0]);
    if (!decomposed.valid() || decomposed.isIndexed()) continue;
    const il::ExprId base = unwrapCastsAndMasks(fn, decomposed.base, true);
    if (!base.valid() || !fn.hasExpr(base)) continue;
    const il::Expr& be = fn.expr(base);
    if (be.op == il::ExprOp::EntryReg) {
      const il::RegId srcReg{static_cast<uint32_t>(be.immediate)};
      if (fn.registers().contains(srcReg) &&
          fn.registers()[srcReg].regClass == il::RegClass::StackPointer) {
        aliases[op.reg().index()] = {srcReg, decomposed.offset};
      }
    }
  }
  return aliases;
}

}  // namespace

namespace detail {

[[nodiscard]] std::optional<DecodedBitfield> extractBitfieldInfo(
    const il::Function& fn, il::ExprId expr, const ForwardedLoadMap& fwd) {
  const il::ExprId res = resolveForwardedExpr(fn, expr, fwd);
  if (!res.valid() || !fn.hasExpr(res)) return std::nullopt;
  const il::ExprId noCast = unwrapCastsAndMasks(fn, res, false);
  const il::Expr& e = fn.expr(noCast);

  auto tryWordShift = [&](il::ExprId inner, uint64_t mask)
      -> std::optional<DecodedBitfield> {
    const il::ExprId core = unwrapCastsAndMasks(fn, resolveForwardedExpr(fn, inner, fwd), false);
    if (!core.valid() || !fn.hasExpr(core)) return std::nullopt;
    const il::Expr& ce = fn.expr(core);
    uint32_t shift = 0;
    il::ExprId srcExpr = core;
    if (ce.op == il::ExprOp::ShrU && ce.operandCount == 2) {
      uint64_t sh = 0;
      if (!fn.asConstant(ce.operands[1], sh) || sh >= 64) {
        return std::nullopt;
      }
      shift = static_cast<uint32_t>(sh);
      srcExpr = ce.operands[0];
    } else if (ce.op == il::ExprOp::Extract && ce.operandCount == 1) {
      shift = static_cast<uint32_t>(ce.immediate);
      srcExpr = ce.operands[0];
    }
    const DerefLoad dl = inspectLoadedExpr(fn, srcExpr, fwd);
    if (!dl.isLoad || !dl.slotInfo.fixedSlot.has_value()) {
      return std::nullopt;
    }
    return DecodedBitfield{*dl.slotInfo.fixedSlot, shift, mask};
  };

  if (e.op == il::ExprOp::And && e.operandCount == 2) {
    uint64_t mask = 0;
    if (fn.asConstant(e.operands[1], mask) && mask > 0 && mask <= 0xffff) {
      return tryWordShift(e.operands[0], mask);
    }
    if (fn.asConstant(e.operands[0], mask) && mask > 0 && mask <= 0xffff) {
      return tryWordShift(e.operands[1], mask);
    }
  }
  const il::Expr& rawE = fn.expr(res);
  if ((rawE.op == il::ExprOp::Trunc || rawE.op == il::ExprOp::Extract) &&
      rawE.operandCount == 1 && rawE.type.isScalarInteger() &&
      rawE.type.bits() > 0 && rawE.type.bits() <= 16) {
    const uint64_t mask = (uint64_t{1} << rawE.type.bits()) - 1;
    return tryWordShift(rawE.operands[0], mask);
  }
  return std::nullopt;
}

struct FoldedBinOp {
  bool isIdentityMove = false;
  il::ExprId identitySrc{};
  il::ExprOp op = il::ExprOp::Const;
  il::ExprId lhs{};
  il::ExprId rhs{};
};

[[nodiscard]] std::optional<FoldedBinOp> tryFoldForwardedAlu(
    const il::Function& fn, il::ExprId expr, const ForwardedLoadMap& fwd) {
  const il::ExprId core = unwrapCastsAndMasks(fn, resolveForwardedExpr(fn, expr, fwd), false);
  if (!core.valid() || !fn.hasExpr(core)) return std::nullopt;
  const il::Expr& e = fn.expr(core);
  if (e.operandCount != 2) return std::nullopt;
  const il::ExprId a = resolveForwardedExpr(fn, e.operands[0], fwd);
  const il::ExprId b = resolveForwardedExpr(fn, e.operands[1], fwd);

  uint64_t kc = 0;
  // Algebraic identity moves: x + 0, x - 0, x ^ 0, x | 0
  if (e.op == il::ExprOp::Add || e.op == il::ExprOp::Or || e.op == il::ExprOp::Xor) {
    if (fn.asConstant(b, kc) && kc == 0) {
      return FoldedBinOp{true, a, e.op, a, b};
    }
    if (fn.asConstant(a, kc) && kc == 0) {
      return FoldedBinOp{true, b, e.op, a, b};
    }
  } else if (e.op == il::ExprOp::Sub && fn.asConstant(b, kc) && kc == 0) {
    return FoldedBinOp{true, a, e.op, a, b};
  }

  // MBA normalization:
  // 1) (x ^ y) + 2*(x & y)  or  (x ^ y) + ((x & y) << 1)  -> Add(x, y)
  // 2) (x & y) + (x | y)                                   -> Add(x, y)
  // 3) (x | y) - (x & y)                                   -> Xor(x, y)
  auto matchPairOp = [&](il::ExprId id, il::ExprOp wantOp,
                         il::ExprId& x, il::ExprId& y) -> bool {
    const il::ExprId u = unwrapCastsAndMasks(fn, id, false);
    const il::Expr& ue = fn.expr(u);
    if (ue.op == wantOp && ue.operandCount == 2) {
      x = resolveForwardedExpr(fn, ue.operands[0], fwd);
      y = resolveForwardedExpr(fn, ue.operands[1], fwd);
      return true;
    }
    return false;
  };
  auto matchTwiceAnd = [&](il::ExprId id, il::ExprId x, il::ExprId y) -> bool {
    const il::ExprId u = unwrapCastsAndMasks(fn, id, false);
    const il::Expr& ue = fn.expr(u);
    uint64_t k = 0;
    il::ExprId inner{};
    if (ue.op == il::ExprOp::Shl && ue.operandCount == 2 &&
        fn.asConstant(ue.operands[1], k) && k == 1) {
      inner = ue.operands[0];
    } else if (ue.op == il::ExprOp::Mul && ue.operandCount == 2) {
      if (fn.asConstant(ue.operands[1], k) && k == 2) inner = ue.operands[0];
      else if (fn.asConstant(ue.operands[0], k) && k == 2) inner = ue.operands[1];
    }
    if (!inner.valid()) return false;
    il::ExprId ax, ay;
    return matchPairOp(inner, il::ExprOp::And, ax, ay) &&
           ((ax == x && ay == y) || (ax == y && ay == x));
  };

  if (e.op == il::ExprOp::Add) {
    il::ExprId x, y;
    if ((matchPairOp(a, il::ExprOp::Xor, x, y) && matchTwiceAnd(b, x, y)) ||
        (matchPairOp(b, il::ExprOp::Xor, x, y) && matchTwiceAnd(a, x, y))) {
      return FoldedBinOp{false, {}, il::ExprOp::Add, x, y};
    }
    il::ExprId ox, oy;
    if ((matchPairOp(a, il::ExprOp::And, x, y) && matchPairOp(b, il::ExprOp::Or, ox, oy) &&
         ((x == ox && y == oy) || (x == oy && y == ox))) ||
        (matchPairOp(b, il::ExprOp::And, x, y) && matchPairOp(a, il::ExprOp::Or, ox, oy) &&
         ((x == ox && y == oy) || (x == oy && y == ox)))) {
      return FoldedBinOp{false, {}, il::ExprOp::Add, x, y};
    }
  }
  if (e.op == il::ExprOp::Sub) {
    il::ExprId x, y, ax, ay;
    if (matchPairOp(a, il::ExprOp::Or, x, y) &&
        matchPairOp(b, il::ExprOp::And, ax, ay) &&
        ((x == ax && y == ay) || (x == ay && y == ax))) {
      return FoldedBinOp{false, {}, il::ExprOp::Xor, x, y};
    }
  }
  return std::nullopt;
}

[[nodiscard]] std::string formatExprShort(const il::Function& fn,
                                          il::ExprId expr,
                                          unsigned depth = 0) {
  if (!expr.valid() || !fn.hasExpr(expr) || depth > 3) {
    return expr.valid() ? std::format("expr#{}", expr.index()) : "<invalid>";
  }
  uint64_t c = 0;
  if (fn.asConstant(expr, c)) {
    return std::format("{:#x}", c);
  }
  const il::Expr& e = fn.expr(expr);
  if (e.op == il::ExprOp::EntryReg) {
    const il::RegId reg{static_cast<uint32_t>(e.immediate)};
    return fn.registers().contains(reg) ? std::string(fn.registers().nameOf(reg))
                                        : std::format("reg#{}", reg.index());
  }
  if (e.op == il::ExprOp::Value) {
    const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
    if (fn.hasValue(vid) && fn.hasOp(fn.value(vid).definition)) {
      const il::Op& def = fn.op(fn.value(vid).definition);
      const auto ops = fn.operands(def);
      if (def.code == il::OpCode::Load && !ops.empty()) {
        return std::format("*({})", formatExprShort(fn, ops[0], depth + 1));
      }
      if (def.code == il::OpCode::ReadReg) {
        return fn.registers().contains(def.reg())
                   ? std::string(fn.registers().nameOf(def.reg()))
                   : std::format("reg#{}", def.reg().index());
      }
      if (def.code == il::OpCode::Phi) {
        if (!ops.empty()) {
          return std::format("phi({}, ...)",
                             formatExprShort(fn, ops[0], depth + 1));
        }
        return "phi(...)";
      }
      if (def.code == il::OpCode::Call && !ops.empty()) {
        return std::format("call({})", formatExprShort(fn, ops[0], depth + 1));
      }
    }
    return std::format("val#{}", vid.index());
  }
  if ((e.op == il::ExprOp::Add || e.op == il::ExprOp::Sub) &&
      e.operandCount == 2) {
    uint64_t k = 0;
    if (fn.asConstant(e.operands[1], k)) {
      const int64_t sk = static_cast<int64_t>(k);
      const int64_t off = (e.op == il::ExprOp::Add) ? sk : -sk;
      return std::format("{}{:+#x}",
                         formatExprShort(fn, e.operands[0], depth + 1), off);
    }
  }
  if (isTransparentCast(e) && e.operandCount == 1) {
    return formatExprShort(fn, e.operands[0], depth + 1);
  }
  return std::format("expr#{}", expr.index());
}

[[nodiscard]] bool isSelfCopyStore(const il::Function& fn,
                                   const ResolvedSlotInfo& dst, il::ExprId val,
                                   const ForwardedLoadMap& fwd) {
  if (!dst.fixedSlot.has_value()) {
    return false;
  }
  const DerefLoad loaded = inspectLoadedExpr(fn, val, fwd);
  return loaded.isLoad && loaded.slotInfo.fixedSlot.has_value() &&
         *loaded.slotInfo.fixedSlot == *dst.fixedSlot;
}

// Checks if `expr` evaluates to `(base_ptr + delta)` where `base_ptr` is loaded from `slot`.
[[nodiscard]] std::optional<int64_t> matchSlotDelta(
    const il::Function& fn, const CanonicalSlot& slot, il::ExprId val,
    const ForwardedLoadMap& fwd) {
  const il::ExprId core = unwrapCastsAndMasks(fn, resolveForwardedExpr(fn, val, fwd), true);
  const IndexedSlotRef decomposed = decomposeIndexedSlot(fn, core);
  if (!decomposed.valid() || decomposed.isIndexed()) {
    return std::nullopt;
  }
  const DerefLoad baseLoad = inspectLoadedExpr(fn, decomposed.base, fwd);
  if (baseLoad.isLoad && baseLoad.slotInfo.fixedSlot.has_value() &&
      *baseLoad.slotInfo.fixedSlot == slot) {
    return decomposed.offset;
  }
  return std::nullopt;
}

}  // namespace detail

namespace {

void collectDispatchSourceSlots(
    const il::Function& fn, il::ExprId expr,
    std::unordered_set<CanonicalSlot, CanonicalSlotHash>& out,
    std::unordered_set<uint32_t>& visitedExprs, unsigned depth = 0) {
  if (!expr.valid() || !fn.hasExpr(expr) || depth > 8 ||
      !visitedExprs.insert(expr.index()).second) {
    return;
  }
  const il::Expr& e = fn.expr(expr);
  if (e.op == il::ExprOp::Value) {
    const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
    if (fn.hasValue(vid) && fn.hasOp(fn.value(vid).definition)) {
      const il::Op& def = fn.op(fn.value(vid).definition);
      if (def.code == il::OpCode::Load) {
        const auto ops = fn.operands(def);
        if (!ops.empty()) {
          if (const auto slot = canonicalizeFixedSlot(fn, ops[0])) {
            out.insert(*slot);
          }
        }
        return;
      }
      if (def.code == il::OpCode::Phi) {
        for (const il::ExprId opnd : fn.operands(def)) {
          collectDispatchSourceSlots(fn, opnd, out, visitedExprs, depth + 1);
        }
      }
    }
    return;
  }
  for (unsigned i = 0; i < e.operandCount; ++i) {
    collectDispatchSourceSlots(fn, e.operands[i], out, visitedExprs, depth + 1);
  }
}

[[nodiscard]] bool isCffStateCompareBlock(const il::Function& fn, il::BlockId bid) {
  if (!bid.valid() || !fn.hasBlock(bid) || fn.block(bid).empty()) {
    return false;
  }
  const il::Op& term = fn.op(fn.block(bid).terminator());
  if (term.code != il::OpCode::CondBranch || fn.operands(term).empty()) {
    return false;
  }
  const il::ExprId cond = unwrapCastsAndMasks(fn, fn.operands(term)[0], true);
  if (!cond.valid() || !fn.hasExpr(cond)) {
    return false;
  }
  const il::Expr& ce = fn.expr(cond);
  if ((ce.op == il::ExprOp::CmpEq || ce.op == il::ExprOp::CmpNe) &&
      ce.operandCount == 2) {
    uint64_t rhs = 0;
    if (!fn.asConstant(ce.operands[1], rhs) && !fn.asConstant(ce.operands[0], rhs)) {
      return false;
    }
    const il::ExprId lhs = fn.asConstant(ce.operands[1], rhs) ? ce.operands[0]
                                                             : ce.operands[1];
    const il::ExprId lhsCore = unwrapCastsAndMasks(fn, lhs, true);
    const il::Expr& le = fn.expr(lhsCore);
    // OLLVM state encoding idiom: (state - offset) == next_va_or_id
    if ((le.op == il::ExprOp::Sub || le.op == il::ExprOp::Add) &&
        le.operandCount == 2) {
      uint64_t k = 0;
      if (fn.asConstant(le.operands[1], k) || fn.asConstant(le.operands[0], k)) {
        return rhs > 0x1000 && k > 0x1000;
      }
    }
  }
  return false;
}

}  // namespace

std::size_t CanonicalBaseHash::operator()(const CanonicalBase& b) const noexcept {
  std::size_t seed = static_cast<std::size_t>(b.kind);
  hashCombine(seed, b.regOrParentId);
  hashCombine(seed, static_cast<uint64_t>(b.parentOffset));
  hashCombine(seed, b.constOrExprId);
  return seed;
}

std::size_t CanonicalSlotHash::operator()(const CanonicalSlot& s) const noexcept {
  std::size_t seed = CanonicalBaseHash{}(s.base);
  hashCombine(seed, static_cast<uint64_t>(s.offset));
  return seed;
}

std::string formatCanonicalBase(const il::Function& fn,
                                const CanonicalBase& base) {
  switch (base.kind) {
    case CanonicalBaseKind::EntryReg: {
      const il::RegId reg{base.regOrParentId};
      if (fn.registers().contains(reg)) {
        return std::string(fn.registers().nameOf(reg));
      }
      return std::format("reg#{}", base.regOrParentId);
    }
    case CanonicalBaseKind::GlobalConst:
      return std::format("{:#x}", base.constOrExprId);
    case CanonicalBaseKind::LoadedSlot: {
      const il::RegId reg{base.regOrParentId};
      const std::string_view rname = fn.registers().contains(reg)
                                         ? fn.registers().nameOf(reg)
                                         : "ctx";
      return std::format("*({}{:+#x})", rname, base.parentOffset);
    }
    case CanonicalBaseKind::Expr:
      return formatExprShort(
          fn, il::ExprId{static_cast<uint32_t>(base.constOrExprId)});
    case CanonicalBaseKind::Unknown:
      return "<unknown>";
  }
  return "<unknown>";
}

std::string formatCanonicalSlot(const il::Function& fn,
                                const CanonicalSlot& slot) {
  return std::format("{}{:+#x}", formatCanonicalBase(fn, slot.base), slot.offset);
}

VmHelperSummary summarizeVmHelperFunction(const il::Function& fn,
                                           uint64_t entryVa) {
  VmHelperSummary summary;
  summary.entryVa = entryVa;
  summary.name = fn.name();
  if (!fn.entryBlock().valid() || !fn.hasBlock(fn.entryBlock())) {
    return summary;
  }

  std::optional<uint32_t> arg0RegIdx;
  bool sawUnknownCall = false;
  bool sawNonCtxStore = false;
  std::set<int64_t> arg0Offsets;

  for (const il::BlockId bid : fn.blockHandles()) {
    const il::Block& b = fn.block(bid);
    for (const il::OpId opId : b.ops) {
      const il::Op& op = fn.op(opId);
      const auto ops = fn.operands(op);
      if (op.code == il::OpCode::Call || op.code == il::OpCode::Unimplemented) {
        sawUnknownCall = true;
      } else if (op.code == il::OpCode::Store && ops.size() >= 2) {
        const auto slot = canonicalizeFixedSlot(fn, ops[0]);
        if (!slot.has_value()) {
          sawNonCtxStore = true;
          continue;
        }
        if (slot->base.isHostSp) {
          continue;
        }
        if (slot->base.kind == CanonicalBaseKind::EntryReg) {
          if (!arg0RegIdx.has_value()) {
            arg0RegIdx = slot->base.regOrParentId;
          }
          if (*arg0RegIdx == slot->base.regOrParentId) {
            arg0Offsets.insert(slot->offset);
          } else {
            sawNonCtxStore = true;
          }
        } else {
          sawNonCtxStore = true;
        }
      } else if (op.code == il::OpCode::Return && !ops.empty()) {
        const il::ExprId retCore = unwrapCastsAndMasks(fn, ops[0], false);
        if (retCore.valid() && fn.hasExpr(retCore)) {
          const il::Expr& re = fn.expr(retCore);
          if (isBinaryAlu(re.op) || isCastOp(re.op) ||
              re.op == il::ExprOp::Neg || re.op == il::ExprOp::Not) {
            summary.aluOp = re.op;
          }
        }
      }
    }
  }

  if (sawUnknownCall || sawNonCtxStore) {
    summary.behavior = VmHelperBehavior::Unknown;
  } else if (arg0Offsets.empty()) {
    summary.behavior = VmHelperBehavior::PurePreserveCtx;
  } else {
    summary.behavior = VmHelperBehavior::CtxMutator;
    summary.writtenArg0Offsets.assign(arg0Offsets.begin(), arg0Offsets.end());
  }
  return summary;
}

HandlerSlice extractHandlerSlice(const il::Function& fn, il::BlockId entry,
                                 const std::unordered_set<uint32_t>& stopBlocks,
                                 std::size_t maxBlocks) {
  HandlerSlice slice;
  if (!entry.valid() || !fn.hasBlock(entry) || maxBlocks == 0) {
    return slice;
  }
  slice.entry = entry;

  std::unordered_set<uint32_t> visited;
  std::queue<il::BlockId> q;
  visited.insert(entry.index());
  q.push(entry);

  while (!q.empty() && slice.blocks.size() < maxBlocks) {
    const il::BlockId cur = q.front();
    q.pop();
    slice.blocks.push_back(cur);

    const il::Block& b = fn.block(cur);
    if (b.empty() || b.external) {
      continue;
    }
    const il::Op& term = fn.op(b.terminator());
    // Stop expansion at exits or big multi-way dispatchers.
    if (term.code == il::OpCode::Return ||
        term.code == il::OpCode::Unreachable ||
        term.code == il::OpCode::Unimplemented ||
        (term.code == il::OpCode::IndirectBranch &&
         fn.targets(term).size() >= 3)) {
      continue;
    }

    for (const il::BlockId succ : b.successors) {
      if (!succ.valid() || !fn.hasBlock(succ) || fn.block(succ).external) {
        continue;
      }
      if (stopBlocks.contains(succ.index())) {
        continue;
      }
      if (visited.insert(succ.index()).second &&
          (slice.blocks.size() + q.size()) < maxBlocks) {
        q.push(succ);
      }
    }
  }
  return slice;
}

VmContextProfile inferVmContextProfile(const il::Function& fn,
                                       std::span<const HandlerSlice> slices) {
  VmContextProfile profile;

  // 1. Structural dispatch overhead & OLLVM state-variable detection.
  const auto regions = findDispatchRegions(fn);
  for (const DispatchRegion& reg : regions) {
    if (reg.sharedTail.has_value()) {
      profile.overheadBlocks.insert(reg.sharedTail->merge.index());
      profile.overheadBlocks.insert(reg.sharedTail->hub.index());
    }
    for (const DispatchSite& site : reg.sites) {
      if (site.targets.size() >= 3) {
        profile.overheadBlocks.insert(site.dispatchBlock.index());
      }
      std::unordered_set<uint32_t> vis;
      collectDispatchSourceSlots(fn, site.indexExpr, profile.stateVarSlots, vis);
    }
    for (const DispatchJoin& join : findDispatchJoins(fn, reg)) {
      profile.overheadBlocks.insert(join.hub.index());
    }
  }

  for (const il::BlockId bid : fn.blockHandles()) {
    const il::Block& b = fn.block(bid);
    if (b.empty()) continue;
    const il::Op& term = fn.op(b.terminator());
    if (term.code == il::OpCode::IndirectBranch && fn.targets(term).size() >= 3) {
      profile.overheadBlocks.insert(bid.index());
      if (const auto shape = matchDispatcherShape(fn, bid, fn.targets(term))) {
        profile.overheadBlocks.insert(shape->merge.index());
        profile.overheadBlocks.insert(shape->hub.index());
      }
      if (!fn.operands(term).empty()) {
        std::unordered_set<uint32_t> vis;
        collectDispatchSourceSlots(fn, fn.operands(term)[0],
                                   profile.stateVarSlots, vis);
      }
    } else if (isCffStateCompareBlock(fn, bid)) {
      profile.overheadBlocks.insert(bid.index());
      if (!fn.operands(term).empty()) {
        std::unordered_set<uint32_t> vis;
        collectDispatchSourceSlots(fn, fn.operands(term)[0],
                                   profile.stateVarSlots, vis);
      }
    }
  }

  // 2. Scan handler slices for shared vSP, vPC, RegFile, Context, and Spill patterns.
  struct SpVotes {
    std::size_t incCount = 0;
    std::size_t decCount = 0;
    std::size_t derefCount = 0;
    int64_t stride = 8;
  };
  std::unordered_map<CanonicalSlot, SpVotes, CanonicalSlotHash> spVotes;
  std::unordered_map<CanonicalSlot, std::size_t, CanonicalSlotHash> pcVotes;
  std::unordered_map<CanonicalSlot, std::size_t, CanonicalSlotHash> bitfieldTempVotes;
  std::unordered_map<CanonicalBase, std::size_t, CanonicalBaseHash> ctxVotes;
  struct RegFileVotes {
    std::size_t hits = 0;
    int64_t scale = 0;
  };
  std::unordered_map<CanonicalBase, RegFileVotes, CanonicalBaseHash> regFileVotes;
  std::unordered_map<CanonicalSlot, std::size_t, CanonicalSlotHash> selfCopyVotes;
  std::unordered_map<CanonicalSlot, std::size_t, CanonicalSlotHash> nonSpillUseVotes;
  std::unordered_map<CanonicalSlot, std::size_t, CanonicalSlotHash> wordDecodeVotes;
  std::unordered_map<uint64_t, VmBitfieldUse> seenBitfields;
  const FrameAliasMap frameAliases = buildFrameAliasMap(fn);
  (void)frameAliases;

  // Detect bulk live-register handoff / epilogue spill clusters (>= 4 pure
  // slot-to-slot copies inside one block preceding IndirectBranch/dispatcher).
  std::vector<CanonicalSlot> bulkHandoffCandidates;
  for (const il::BlockId bid : fn.blockHandles()) {
    const il::Block& b = fn.block(bid);
    if (b.empty()) continue;
    const il::Op& term = fn.op(b.terminator());
    if (term.code != il::OpCode::IndirectBranch &&
        term.code != il::OpCode::Branch) {
      continue;
    }
    std::vector<CanonicalSlot> blockCopies;
    for (const il::OpId opId : b.ops) {
      const il::Op& op = fn.op(opId);
      if (op.code != il::OpCode::Store) continue;
      const auto operands = fn.operands(op);
      if (operands.size() < 2) continue;
      const auto dst = canonicalizeFixedSlot(fn, operands[0]);
      if (!dst.has_value()) continue;
      const il::ExprId v = unwrapCastsAndMasks(fn, operands[1], false);
      if (!v.valid() || !fn.hasExpr(v)) continue;
      if (fn.expr(v).op == il::ExprOp::Value) {
        const il::ValueId vid{static_cast<uint32_t>(fn.expr(v).immediate)};
        if (fn.hasValue(vid) && fn.hasOp(fn.value(vid).definition) &&
            fn.op(fn.value(vid).definition).code == il::OpCode::Load) {
          blockCopies.push_back(*dst);
        }
      }
    }
    if (blockCopies.size() >= 4) {
      bulkHandoffCandidates.insert(bulkHandoffCandidates.end(),
                                   blockCopies.begin(), blockCopies.end());
    }
  }

  for (const HandlerSlice& slice : slices) {
    const ForwardedLoadMap fwd = buildLocalLoadMap(fn, slice);
    const CaseEffectSummary eff = summarizeCaseEffects(fn, slice.blocks);

    for (const SlotReadEffect& r : eff.loads) {
      const ResolvedSlotInfo info = inspectAddress(fn, r.source.rawAddress, fwd);
      if (info.valid && !info.isIndexed) {
        const DerefLoad baseLoad = inspectLoadedExpr(fn, info.slot.base, fwd);
        if (baseLoad.isLoad && baseLoad.slotInfo.fixedSlot.has_value()) {
          spVotes[*baseLoad.slotInfo.fixedSlot].derefCount++;
        }
      }
      if (info.valid && info.fixedSlot.has_value()) {
        nonSpillUseVotes[*info.fixedSlot]++;
      }
      if (info.valid && info.isIndexed && info.baseCanonical.valid() &&
          (info.slot.scale == 2 || info.slot.scale == 4 || info.slot.scale == 8 ||
           info.slot.scale == 16)) {
        auto& rv = regFileVotes[info.baseCanonical];
        rv.hits++;
        rv.scale = info.slot.scale;
        if (const auto bf = extractBitfieldInfo(fn, info.slot.index, fwd)) {
          wordDecodeVotes[bf->wordSlot]++;
          const uint64_t bfKey =
              (static_cast<uint64_t>(bf->shift) << 32) ^ bf->mask;
          seenBitfields.try_emplace(
              bfKey, VmBitfieldUse{bf->shift, bf->mask, "src_reg"});
        }
      }
    }

    for (const SlotWriteEffect& w : eff.stores) {
      const ResolvedSlotInfo dst = inspectAddress(fn, w.target.rawAddress, fwd);
      if (!dst.valid) continue;

      if (dst.isIndexed && dst.baseCanonical.valid() &&
          (dst.slot.scale == 2 || dst.slot.scale == 4 || dst.slot.scale == 8 ||
           dst.slot.scale == 16)) {
        auto& rv = regFileVotes[dst.baseCanonical];
        rv.hits++;
        rv.scale = dst.slot.scale;
        if (const auto bf = extractBitfieldInfo(fn, dst.slot.index, fwd)) {
          wordDecodeVotes[bf->wordSlot]++;
          const uint64_t bfKey =
              (static_cast<uint64_t>(bf->shift) << 32) ^ bf->mask;
          seenBitfields.try_emplace(
              bfKey, VmBitfieldUse{bf->shift, bf->mask, "dst_reg"});
        }
      }

      if (!dst.fixedSlot.has_value()) {
        continue;
      }
      const CanonicalSlot& slot = *dst.fixedSlot;

      if (isSelfCopyStore(fn, dst, w.value.rawExpr, fwd)) {
        selfCopyVotes[slot]++;
        continue;
      }
      if (profile.stateVarSlots.contains(slot)) {
        continue;
      }

      if (!slot.base.isHostSp) {
        ctxVotes[slot.base]++;
      }

      if (const auto delta = matchSlotDelta(fn, slot, w.value.rawExpr, fwd)) {
        const int64_t absD = *delta >= 0 ? *delta : -(*delta);
        if (absD == 4 || absD == 8 || absD == 16) {
          auto& sv = spVotes[slot];
          if (*delta > 0) sv.incCount++;
          if (*delta < 0) sv.decCount++;
          sv.stride = absD;
        }
        if (*delta > 0 && *delta <= 256) {
          pcVotes[slot]++;
        }
      } else if (w.value.rootOp == il::ExprOp::Select) {
        pcVotes[slot]++;
      } else if (const auto bf = extractBitfieldInfo(fn, w.value.rawExpr, fwd)) {
        bitfieldTempVotes[slot]++;
        wordDecodeVotes[bf->wordSlot]++;
        const uint64_t bfKey =
            (static_cast<uint64_t>(bf->shift) << 32) ^ bf->mask;
        seenBitfields.try_emplace(
            bfKey, VmBitfieldUse{bf->shift, bf->mask, "field"});
      }
    }
  }

  for (const auto& [slot, selfCnt] : selfCopyVotes) {
    // Slots seen copied to themselves in spills without arithmetic use are spills.
    if (selfCnt >= 1 && slot.base.isHostSp) {
      profile.spillSlots.insert(slot);
    }
  }
  for (const auto& [slot, bfCnt] : bitfieldTempVotes) {
    if (bfCnt >= 1) {
      profile.spillSlots.insert(slot);
    }
  }
  if (!wordDecodeVotes.empty()) {
    std::size_t bestWordHits = 0;
    for (const auto& [ws, cnt] : wordDecodeVotes) {
      if (cnt > bestWordHits) {
        bestWordHits = cnt;
        profile.insnWordSlot = ws;
      }
    }
  }
  for (const auto& [k, bfu] : seenBitfields) {
    (void)k;
    profile.commonBitfields.push_back(bfu);
  }

  // Pick best vSP candidate (must have stack derefs or both inc & dec updates).
  std::size_t bestSpScore = 0;
  for (const auto& [slot, v] : spVotes) {
    if (profile.stateVarSlots.contains(slot) || profile.spillSlots.contains(slot)) {
      continue;
    }
    const std::size_t total = v.incCount + v.decCount;
    if (total == 0) continue;
    if (v.derefCount == 0 && !(v.incCount > 0 && v.decCount > 0)) {
      continue;
    }
    const std::size_t score =
        total * ((v.incCount > 0 && v.decCount > 0) ? 4 : 1) +
        v.derefCount * 2;
    if (score > bestSpScore) {
      bestSpScore = score;
      profile.vspSlot = slot;
      profile.stackSlotStride = v.stride;
    }
  }

  // Pick best vPC candidate (distinct from vSP).
  std::size_t bestPcScore = 0;
  for (const auto& [slot, cnt] : pcVotes) {
    if (profile.vspSlot.has_value() && *profile.vspSlot == slot) {
      continue;
    }
    if (profile.stateVarSlots.contains(slot) || profile.spillSlots.contains(slot)) {
      continue;
    }
    if (cnt > bestPcScore) {
      bestPcScore = cnt;
      profile.vpcSlot = slot;
    }
  }

  // Pick primary Register-File base (indexed base seen across handlers).
  std::size_t bestRegHits = 0;
  for (const auto& [base, rv] : regFileVotes) {
    if (rv.hits > bestRegHits) {
      bestRegHits = rv.hits;
      profile.primaryRegFileBase = base;
      profile.regSlotScale = rv.scale;
    }
  }

  // Pick primary ctx base.
  std::size_t bestCtxHits = 0;
  for (const auto& [base, hits] : ctxVotes) {
    if (hits > bestCtxHits) {
      bestCtxHits = hits;
      profile.primaryCtxBase = base;
    }
  }
  if (!profile.primaryCtxBase.has_value() && profile.vspSlot.has_value()) {
    profile.primaryCtxBase = profile.vspSlot->base;
  }
  for (const CanonicalSlot& hc : bulkHandoffCandidates) {
    if (profile.vspSlot.has_value() && hc == *profile.vspSlot) continue;
    if (profile.vpcSlot.has_value() && hc == *profile.vpcSlot) continue;
    if (profile.insnWordSlot.has_value() && hc == *profile.insnWordSlot) continue;
    profile.handoffSpillSlots.insert(hc);
  }

  return profile;
}

VmHandlerMatch classifyVmHandlerSlice(const il::Function& fn,
                                      const HandlerSlice& slice,
                                      const VmContextProfile& profile,
                                      const VmAnalysisOptions& options) {
  if (slice.blocks.empty() || !slice.entry.valid() || !fn.hasBlock(slice.entry)) {
    return {};
  }

  const ForwardedLoadMap fwd =
      buildLocalLoadMap(fn, slice, &profile, options.helperSummaries);
  const CaseEffectSummary eff = summarizeCaseEffects(fn, slice.blocks);

  std::optional<VmHandlerMatch> best;
  uint8_t bestScore = 0;

  auto consider = [&](VmHandlerMatch cand, uint8_t score) {
    if (cand.kind == VmHandlerKind::Unknown || score == 0) {
      return;
    }
    cand.block = slice.entry;
    cand.sliceBlocks = slice.blocks;
    cand.confidence = score;
    if (!best.has_value() || score > bestScore) {
      bestScore = score;
      best = std::move(cand);
    }
  };

  // Partition stores into VM-meaningful stores vs spill/OLLVM-state noise.
  struct AnalyzedStore {
    const SlotWriteEffect* raw = nullptr;
    ResolvedSlotInfo dst;
    il::ExprId resolvedVal{};
  };
  std::vector<AnalyzedStore> realStores;
  std::size_t noiseStoreCount = 0;

  for (const SlotWriteEffect& w : eff.stores) {
    const ResolvedSlotInfo dst = inspectAddress(fn, w.target.rawAddress, fwd);
    if (!dst.valid) continue;
    if (isNoiseTarget(profile, dst) ||
        isSelfCopyStore(fn, dst, w.value.rawExpr, fwd)) {
      ++noiseStoreCount;
      continue;
    }
    // Also reject writing to a host stack spill slot whose value comes strictly
    // from an EntryReg and is in a slice that looks like a pure dispatcher/trampoline.
    realStores.push_back(
        AnalyzedStore{&w, dst, resolveForwardedExpr(fn, w.value.rawExpr, fwd)});
  }

  // If the entry is a known overhead block or only contains noise stores with
  // no calls/branches/returns, mark as DispatcherOverhead instead of false positive.
  if (profile.overheadBlocks.contains(slice.entry.index()) &&
      eff.calls.empty() && eff.returns.empty() && realStores.empty()) {
    VmHandlerMatch m;
    m.kind = VmHandlerKind::DispatcherOverhead;
    m.note = "dispatcher-or-cff";
    consider(std::move(m), 85);
    return *best;
  }

  std::unordered_set<uint32_t> sliceBlockSet;
  std::unordered_set<uint32_t> unreachableTrapCallOps;
  sliceBlockSet.reserve(slice.blocks.size());
  for (const il::BlockId bid : slice.blocks) {
    if (bid.valid() && fn.hasBlock(bid)) {
      sliceBlockSet.insert(bid.index());
      const il::Block& b = fn.block(bid);
      if (!b.empty() &&
          fn.op(b.terminator()).code == il::OpCode::Unreachable) {
        for (const il::OpId opId : b.ops) {
          if (fn.op(opId).code == il::OpCode::Call) {
            unreachableTrapCallOps.insert(opId.index());
          }
        }
      }
    }
  }

  std::vector<CallEffect> activeCalls;
  activeCalls.reserve(eff.calls.size());
  for (const CallEffect& ce : eff.calls) {
    if (!unreachableTrapCallOps.contains(ce.op.index())) {
      activeCalls.push_back(ce);
    }
  }

  auto findBoundStoreOp = [&](const VmHandlerMatch& bm) -> std::optional<il::OpId> {
    for (const char* key :
         {"store_res", "store_loadmem", "store_mem", "store_mov", "store_const"}) {
      if (const auto it = bm.bindings.ops.find(key);
          it != bm.bindings.ops.end() && it->second.valid() &&
          fn.hasOp(it->second)) {
        return it->second;
      }
    }
    return std::nullopt;
  };

  auto classifySlotRole = [&](const ResolvedSlotInfo& s) -> bool {
    return detail::isSlotValidForRegRole(profile, s);
  };

  // 1. Run block-level `il_pattern` across every block in the slice, while
  //    filtering matches that accidentally latched onto spill/state slots or
  //    identity copies.
  for (const il::BlockId bid : slice.blocks) {
    VmHandlerMatch bm = classifyVmHandlerBlock(fn, bid);
    if (bm.kind == VmHandlerKind::Unknown) {
      continue;
    }
    // Suppress internal conditional branches inside multi-block slices (e.g.
    // dynamic type-tag guards) when real stores already exist or both targets
    // stay inside the handler slice.
    if (bm.kind == VmHandlerKind::VmCondJump &&
        bm.bindings.ops.contains("brc")) {
      const il::OpId brcId = bm.bindings.ops.at("brc");
      if (brcId.valid() && fn.hasOp(brcId)) {
        const auto succs = fn.block(bid).successors;
        const bool allSuccsInSlice =
            !succs.empty() &&
            std::all_of(succs.begin(), succs.end(), [&](il::BlockId s) {
              return s.valid() && sliceBlockSet.contains(s.index());
            });
        if (allSuccsInSlice) {
          continue;
        }
      }
    }
    if (const auto ctxIt = bm.bindings.exprs.find("ctx");
        ctxIt != bm.bindings.exprs.end()) {
      const CanonicalBase cbase = canonicalizeBase(fn, ctxIt->second);
      if (cbase.kind == CanonicalBaseKind::GlobalConst) {
        continue;
      }
      auto isNoiseOff = [&](std::string_view offKey) {
        const auto oit = bm.bindings.offsets.find(std::string(offKey));
        if (oit == bm.bindings.offsets.end() || !cbase.valid()) return false;
        const CanonicalSlot s{cbase, oit->second};
        return profile.spillSlots.contains(s) ||
               profile.handoffSpillSlots.contains(s) ||
               profile.stateVarSlots.contains(s) ||
               (profile.insnWordSlot.has_value() && s == *profile.insnWordSlot);
      };
      if (isNoiseOff("dst_off") || isNoiseOff("sp_off") || isNoiseOff("pc_off")) {
        continue;
      }
      if (profile.vpcSlot.has_value() && cbase == profile.vpcSlot->base &&
          bm.bindings.offsets.contains("dst_off") &&
          bm.bindings.offsets.at("dst_off") == profile.vpcSlot->offset) {
        continue;
      }
      if (bm.kind == VmHandlerKind::RegMove) {
        const auto dIt = bm.bindings.offsets.find("dst_off");
        const auto sIt = bm.bindings.offsets.find("src_off");
        if (dIt != bm.bindings.offsets.end() &&
            sIt != bm.bindings.offsets.end() && dIt->second == sIt->second) {
          continue;
        }
      }
    }

    if (bm.kind == VmHandlerKind::VmCondJump &&
        bm.bindings.ops.contains("store_pc") && profile.vpcSlot.has_value()) {
      const auto pcIt = bm.bindings.offsets.find("pc_off");
      if (pcIt != bm.bindings.offsets.end() &&
          pcIt->second != profile.vpcSlot->offset) {
        continue;
      }
    }
    uint8_t score = bm.confidence > 0 ? bm.confidence : 80;
    if (bm.kind == VmHandlerKind::VmCondJump &&
        bm.bindings.ops.contains("brc") && !realStores.empty()) {
      score = std::min<uint8_t>(score, 65);
    }

    // Inspect resolved target and load source when available so Step 1
    // rejects forwarded RegFile-tag false RegLoadMem and relocation-bias noise.
    const std::optional<il::OpId> boundStore = findBoundStoreOp(bm);
    std::optional<ResolvedSlotInfo> storeDst;
    uint32_t storeBits = 0;
    if (boundStore.has_value()) {
      const auto sops = fn.operands(fn.op(*boundStore));
      if (sops.size() >= 2) {
        storeDst = inspectAddress(fn, sops[0], fwd);
        if (storeDst->valid &&
            (isNoiseTarget(profile, *storeDst) ||
             isSelfCopyStore(fn, *storeDst, sops[1], fwd))) {
          continue;
        }
        const uint32_t opBits = fn.op(*boundStore).type.bits();
        if (opBits > 0) {
          storeBits = opBits;
        } else if (fn.hasExpr(sops[1])) {
          storeBits = fn.expr(sops[1]).type.bits();
        }
        if (bm.kind == VmHandlerKind::RegLoadMem &&
            profile.primaryRegFileBase.has_value()) {
          const DerefLoad outer = inspectLoadedExpr(fn, sops[1], fwd);
          if (outer.isLoad && outer.slotInfo.valid &&
              outer.slotInfo.baseCanonical == *profile.primaryRegFileBase) {
            continue;
          }
        }
        if (bm.kind == VmHandlerKind::RegStoreMem && storeDst->valid) {
          const DerefLoad ptrLoad =
              inspectLoadedExpr(fn, storeDst->slot.base, fwd);
          if (detail::isFixedCtxSyncStore(profile, *storeDst, ptrLoad)) {
            continue;
          }
        }
        // Reject indirect pointer stores (*ptr = ...) misclassified as direct
        // Reg* register writes unless `storeDst` is a real slot or RegFile element.
        if (detail::isRegValueKind(bm.kind) && !classifySlotRole(*storeDst)) {
          continue;
        }
      }
    }

    // In dynamic-RegFile VMs, unindexed fixed-offset constants > 0xff or huge
    // address biases (e.g. OLLVM state IDs / PC relocations) are control noise.
    const bool dstIsIndexed =
        bm.bindings.offsets.contains("scale") ||
        (storeDst.has_value() && storeDst->valid && storeDst->isIndexed);
    if (profile.primaryRegFileBase.has_value()) {
      if (!dstIsIndexed) {
        if (const auto iit = bm.bindings.consts.find("imm");
            iit != bm.bindings.consts.end()) {
          if (detail::isRelocationOrOllvmBiasImm(bm.kind, iit->second)) {
            continue;
          }
          if (bm.kind == VmHandlerKind::RegBinOpImm &&
              iit->second >= 0x10000000ULL) {
            bool srcIsGlobal = false;
            for (const auto& [capName, capExpr] : bm.bindings.exprs) {
              if (capName == "ctx" || capName == "dst") continue;
              const DerefLoad dl = inspectLoadedExpr(fn, capExpr, fwd);
              if (dl.isLoad &&
                  dl.slotInfo.baseCanonical.kind == CanonicalBaseKind::GlobalConst) {
                srcIsGlobal = true;
                break;
              }
            }
            if (srcIsGlobal) continue;
          }
        }
      }

      if (detail::isRegValueKind(bm.kind)) {
        int64_t dstOff = 0;
        if (storeDst.has_value() && storeDst->valid) {
          dstOff = storeDst->slot.offset;
        } else if (const auto oit = bm.bindings.offsets.find("dst_off");
                   oit != bm.bindings.offsets.end()) {
          dstOff = oit->second;
        }
        score = detail::scoreDynamicRegWrite(profile, bm.kind, dstIsIndexed,
                                             dstOff, storeBits, score);
      }
    }

    if (profile.vspSlot.has_value() && bm.bindings.offsets.contains("sp_off") &&
        bm.bindings.offsets.at("sp_off") == profile.vspSlot->offset) {
      score = static_cast<uint8_t>(std::min<int>(99, score + 6));
    }
    if (bm.kind == VmHandlerKind::VmCall) {
      if (const auto callIt = bm.bindings.ops.find("call");
          callIt != bm.bindings.ops.end() &&
          unreachableTrapCallOps.contains(callIt->second.index())) {
        continue;
      }
      if (!activeCalls.empty()) {
        if (activeCalls.front().constantTarget.has_value()) {
          bm.bindings.consts["target"] = *activeCalls.front().constantTarget;
        }
        if (options.helperSummaries != nullptr && !realStores.empty()) {
          const bool allPure = std::all_of(activeCalls.begin(), activeCalls.end(),
                                           [&](const CallEffect& ce) {
                                             if (!ce.constantTarget.has_value()) return false;
                                             const auto it = options.helperSummaries->find(
                                                 *ce.constantTarget);
                                             return it != options.helperSummaries->end() &&
                                                    it->second.behavior ==
                                                        VmHelperBehavior::PurePreserveCtx;
                                           });
          if (allPure) {
            score = 72;
            bm.note = "pure-helper";
          }
        }
      }
    }
    consider(std::move(bm), score);
  }

  // 2. Multi-block / forwarded Stack-VM & Register-VM semantic analyzer over `realStores`.
  std::optional<int64_t> vspDelta;
  if (profile.vspSlot.has_value()) {
    for (const AnalyzedStore& st : realStores) {
      if (st.dst.fixedSlot.has_value() && *st.dst.fixedSlot == *profile.vspSlot) {
        if (const auto d = matchSlotDelta(fn, *profile.vspSlot, st.resolvedVal, fwd)) {
          vspDelta = *d;
          break;
        }
      }
    }
  }

  auto isStackSlotAddr = [&](const ResolvedSlotInfo& s, int64_t& outOff) -> bool {
    if (!profile.vspSlot.has_value() || !s.valid || s.isIndexed) return false;
    const DerefLoad baseLoad = inspectLoadedExpr(fn, s.slot.base, fwd);
    if (baseLoad.isLoad && baseLoad.slotInfo.fixedSlot.has_value() &&
        *baseLoad.slotInfo.fixedSlot == *profile.vspSlot) {
      outOff = s.slot.offset;
      return true;
    }
    return false;
  };

  if (profile.vspSlot.has_value()) {
    const int64_t stride = profile.stackSlotStride > 0 ? profile.stackSlotStride : 8;
    for (const AnalyzedStore& st : realStores) {
      int64_t stackOff = 0;
      if (isStackSlotAddr(st.dst, stackOff)) {
        const il::ExprId coreVal = unwrapCastsAndMasks(fn, st.resolvedVal, false);
        if (!coreVal.valid() || !fn.hasExpr(coreVal)) continue;
        const il::Expr& ve = fn.expr(coreVal);
        if (stackOff == -2 * stride && vspDelta == -stride &&
            ve.operandCount == 2 && isBinaryAlu(ve.op)) {
          const DerefLoad l0 = inspectLoadedExpr(fn, ve.operands[0], fwd);
          const DerefLoad l1 = inspectLoadedExpr(fn, ve.operands[1], fwd);
          int64_t o0 = 0, o1 = 0;
          if (l0.isLoad && l1.isLoad && isStackSlotAddr(l0.slotInfo, o0) &&
              isStackSlotAddr(l1.slotInfo, o1) &&
              ((o0 == -2 * stride && o1 == -stride) ||
               (o1 == -2 * stride && o0 == -stride))) {
            VmHandlerMatch m;
            m.kind = isCompareOp(ve.op) ? VmHandlerKind::StackCmp
                                        : VmHandlerKind::StackBinOp;
            m.aluOp = ve.op;
            m.bindings.offsets["sp_off"] = profile.vspSlot->offset;
            m.note = slice.blocks.size() > 1 ? "multi-block" : "";
            consider(std::move(m), 96);
          }
        } else if (stackOff == 0 && vspDelta == stride) {
          uint64_t imm = 0;
          if (fn.asConstant(coreVal, imm)) {
            VmHandlerMatch m;
            m.kind = VmHandlerKind::StackPushConst;
            m.bindings.offsets["sp_off"] = profile.vspSlot->offset;
            m.bindings.consts["imm"] = imm;
            m.note = slice.blocks.size() > 1 ? "multi-block" : "";
            consider(std::move(m), 93);
          } else {
            const DerefLoad src = inspectLoadedExpr(fn, coreVal, fwd);
            int64_t srcStackOff = 0;
            if (src.isLoad && isStackSlotAddr(src.slotInfo, srcStackOff) &&
                srcStackOff == -stride) {
              VmHandlerMatch m;
              m.kind = VmHandlerKind::StackDup;
              m.bindings.offsets["sp_off"] = profile.vspSlot->offset;
              consider(std::move(m), 94);
            } else if (src.isLoad && src.slotInfo.fixedSlot.has_value() &&
                       *src.slotInfo.fixedSlot != *profile.vspSlot) {
              VmHandlerMatch m;
              m.kind = VmHandlerKind::StackPushReg;
              m.bindings.offsets["sp_off"] = profile.vspSlot->offset;
              m.bindings.offsets["src_off"] = src.slotInfo.slot.offset;
              consider(std::move(m), 93);
            }
          }
        } else if (stackOff == -stride) {
          if (ve.operandCount == 1) {
            const DerefLoad src = inspectLoadedExpr(fn, ve.operands[0], fwd);
            int64_t srcOff = 0;
            if (src.isLoad && isStackSlotAddr(src.slotInfo, srcOff) &&
                srcOff == -stride) {
              VmHandlerMatch m;
              m.kind = VmHandlerKind::StackUnaryOp;
              m.aluOp = ve.op;
              m.bindings.offsets["sp_off"] = profile.vspSlot->offset;
              consider(std::move(m), 91);
            }
          }
        }
      } else if (vspDelta == -stride && st.dst.fixedSlot.has_value() &&
                 *st.dst.fixedSlot != *profile.vspSlot &&
                 !isNoiseTarget(profile, st.dst)) {
        const DerefLoad src = inspectLoadedExpr(fn, st.resolvedVal, fwd);
        int64_t srcOff = 0;
        if (src.isLoad && isStackSlotAddr(src.slotInfo, srcOff) &&
            srcOff == -stride) {
          VmHandlerMatch m;
          m.kind = VmHandlerKind::StackPop;
          m.bindings.offsets["sp_off"] = profile.vspSlot->offset;
          m.bindings.offsets["dst_off"] = st.dst.slot.offset;
          consider(std::move(m), 92);
        }
      }
    }
  }

  for (const AnalyzedStore& st : realStores) {
    // Skip writes into the fetched instruction word slot (fetch epilogue noise).
    if (profile.insnWordSlot.has_value() && st.dst.fixedSlot.has_value() &&
        *st.dst.fixedSlot == *profile.insnWordSlot) {
      continue;
    }
    // Skip vPC advance-only noise unless nothing else matches.
    if (profile.vpcSlot.has_value() && st.dst.fixedSlot.has_value() &&
        *st.dst.fixedSlot == *profile.vpcSlot) {
      const ExprRootSummary valSum = summarizeExprRoot(fn, st.resolvedVal);
      if (valSum.rootOp == il::ExprOp::Select) {
        VmHandlerMatch m;
        m.kind = VmHandlerKind::VmCondJump;
        m.bindings.offsets["pc_off"] = st.dst.slot.offset;
        m.note = "select-vpc";
        consider(std::move(m), 88);
      } else {
        VmHandlerMatch m;
        m.kind = VmHandlerKind::VmJump;
        m.bindings.offsets["pc_off"] = st.dst.slot.offset;
        m.note = "write-vpc";
        consider(std::move(m), 70);
      }
      continue;
    }

    // Skip vSP updates here; Stack patterns below check vSP paired with stack writes.
    if (profile.vspSlot.has_value() && st.dst.fixedSlot.has_value() &&
        *st.dst.fixedSlot == *profile.vspSlot) {
      continue;
    }

    il::ExprId coreVal = unwrapCastsAndMasks(fn, st.resolvedVal, false);
    if (!coreVal.valid() || !fn.hasExpr(coreVal)) continue;
    // Unwrap trailing zero-extension masks (`& 0xffffffff` / `& 0xffff` /
    // `& 0xff`) wrapping an inner ALU expression (e.g. 32-bit masked XOR/ADD).
    {
      const il::Expr& ce = fn.expr(coreVal);
      uint64_t zextMask = 0;
      if (ce.op == il::ExprOp::And && ce.operandCount == 2 &&
          fn.asConstant(ce.operands[1], zextMask) &&
          (zextMask == 0xffffffffULL || zextMask == 0xffffULL ||
           zextMask == 0xffULL)) {
        const il::ExprId inner = unwrapCastsAndMasks(fn, ce.operands[0], false);
        if (inner.valid() && fn.hasExpr(inner)) {
          const il::ExprOp iop = fn.expr(inner).op;
          if (isBinaryAlu(iop) || iop == il::ExprOp::Neg ||
              iop == il::ExprOp::Not) {
            coreVal = inner;
          }
        }
      }
    }
    const il::Expr& ve = fn.expr(coreVal);

    const uint32_t storeBits = st.raw ? st.raw->widthBits : 0;
    const bool narrowTagSubfield =
        detail::classifyDynamicRegTier(profile, VmHandlerKind::RegMove,
                                       st.dst.isIndexed, st.dst.slot.offset,
                                       storeBits) ==
        detail::SemanticTier::TagSubfieldWrite;
    auto scoreRegOp = [&](uint8_t baseScore, bool isCmp) -> uint8_t {
      const VmHandlerKind hintKind =
          isCmp ? VmHandlerKind::RegCmp : VmHandlerKind::RegBinOp;
      return detail::scoreDynamicRegWrite(profile, hintKind, st.dst.isIndexed,
                                          st.dst.slot.offset, storeBits,
                                          baseScore);
    };

    auto extractDirectBcOff = [&](il::ExprId expr) -> std::optional<int64_t> {
      if (!expr.valid()) return std::nullopt;
      const DerefLoad ld =
          inspectLoadedExpr(fn, unwrapCastsAndMasks(fn, expr, true), fwd);
      if (ld.isLoad && !ld.slotInfo.isIndexed &&
          ld.slotInfo.fixedSlot.has_value() &&
          !ld.slotInfo.fixedSlot->base.isHostSp &&
          ld.slotInfo.fixedSlot->base.kind == CanonicalBaseKind::EntryReg &&
          ld.slotInfo.fixedSlot->offset >= 0 &&
          ld.slotInfo.fixedSlot->offset <= 32) {
        return ld.slotInfo.fixedSlot->offset;
      }
      return std::nullopt;
    };

    auto findBasePtrRegLoad = [&](il::ExprId ptrExpr) -> DerefLoad {
      DerefLoad direct = inspectLoadedExpr(fn, ptrExpr, fwd);
      if (direct.isLoad && classifySlotRole(direct.slotInfo)) {
        return direct;
      }
      const il::ExprId unwrapped = unwrapCastsAndMasks(fn, ptrExpr, true);
      if (unwrapped.valid() && fn.hasExpr(unwrapped)) {
        const il::Expr& pe = fn.expr(unwrapped);
        if ((pe.op == il::ExprOp::Add || pe.op == il::ExprOp::Sub) &&
            pe.operandCount == 2) {
          DerefLoad a = inspectLoadedExpr(fn, pe.operands[0], fwd);
          if (a.isLoad && classifySlotRole(a.slotInfo)) return a;
          if (pe.op == il::ExprOp::Add) {
            DerefLoad b = inspectLoadedExpr(fn, pe.operands[1], fwd);
            if (b.isLoad && classifySlotRole(b.slotInfo)) return b;
          }
        }
      }
      return {};
    };

    // Dereferenced memory store: *(*(reg) + off) = src_val or
    // *(R[base] + R[idx] / *(vPC + off)) = R[val] / *(vPC + off).
    // Only consider unindexed stores or unscaled (`scale == 1`) dynamic-offset
    // stores so indexed register-file writes (`scale >= 4`) never enter here.
    if (!st.dst.isIndexed || st.dst.slot.scale == 1) {
      DerefLoad ptrLoad = findBasePtrRegLoad(st.dst.slot.base);
      if (!ptrLoad.isLoad && st.dst.isIndexed && st.dst.slot.scale == 1 &&
          st.dst.slot.index.valid()) {
        ptrLoad = findBasePtrRegLoad(st.dst.slot.index);
      }
      // Also allow stores through a fixed non-SP EntryReg pointer slot with a
      // non-zero offset (e.g. `*(R[sp] - 8) = imm` when `vSP` lives at a fixed
      // register-file slot and no central dispatcher profile identified it).
      if (!ptrLoad.isLoad && !st.dst.isIndexed && st.dst.slot.offset != 0) {
        const DerefLoad fixedPtr = inspectLoadedExpr(fn, st.dst.slot.base, fwd);
        if (fixedPtr.isLoad && !fixedPtr.slotInfo.isIndexed &&
            fixedPtr.slotInfo.fixedSlot.has_value() &&
            !fixedPtr.slotInfo.fixedSlot->base.isHostSp &&
            fixedPtr.slotInfo.fixedSlot->base.kind == CanonicalBaseKind::EntryReg) {
          ptrLoad = fixedPtr;
        }
      }
      if (ptrLoad.isLoad) {
        const DerefLoad valLoad = inspectLoadedExpr(fn, coreVal, fwd);
        const bool valIsReg = valLoad.isLoad && classifySlotRole(valLoad.slotInfo);
        const bool valIsBcImm =
            !valIsReg && valLoad.isLoad && !valLoad.slotInfo.isIndexed &&
            valLoad.slotInfo.fixedSlot.has_value() &&
            !valLoad.slotInfo.fixedSlot->base.isHostSp &&
            valLoad.slotInfo.fixedSlot->base.kind == CanonicalBaseKind::EntryReg;
        if ((valIsReg || valIsBcImm) &&
            !detail::isFixedCtxSyncStore(profile, st.dst, ptrLoad)) {
          VmHandlerMatch m;
          m.kind = VmHandlerKind::RegStoreMem;
          m.bindings.offsets["mem_off"] = st.dst.slot.offset;
          if (storeBits == 8 || storeBits == 16 || storeBits == 32 ||
              storeBits == 64) {
            m.bindings.offsets["mem_width"] = static_cast<int64_t>(storeBits / 8);
          }
          if (ptrLoad.slotInfo.fixedSlot.has_value()) {
            m.bindings.offsets["base_off"] = ptrLoad.slotInfo.slot.offset;
          } else if (ptrLoad.slotInfo.isIndexed) {
            if (auto off = extractDirectBcOff(ptrLoad.slotInfo.slot.index)) {
              m.bindings.offsets["dst_idx_off"] = *off;
            }
          }
          if (valIsReg && valLoad.slotInfo.isIndexed) {
            if (auto off = extractDirectBcOff(valLoad.slotInfo.slot.index)) {
              m.bindings.offsets["src1_idx_off"] = *off;
            }
          } else if (valIsBcImm) {
            m.bindings.offsets["imm_off"] = valLoad.slotInfo.fixedSlot->offset;
          }
          if (st.dst.isIndexed && st.dst.slot.scale == 1 &&
              st.dst.slot.index.valid()) {
            // Check whether the non-base term of `[base + off]` is a bytecode
            // stream immediate or a second indexed VM register.
            const il::ExprId offTerm =
                findBasePtrRegLoad(st.dst.slot.base).isLoad ? st.dst.slot.index
                                                            : st.dst.slot.base;
            if (auto immOff = extractDirectBcOff(offTerm)) {
              m.bindings.offsets["imm_off"] = *immOff;
            } else {
              const DerefLoad idxReg = inspectLoadedExpr(fn, offTerm, fwd);
              if (idxReg.isLoad && idxReg.slotInfo.isIndexed) {
                if (auto off = extractDirectBcOff(idxReg.slotInfo.slot.index)) {
                  m.bindings.offsets["src2_idx_off"] = *off;
                }
              }
            }
          }
          m.note = ptrLoad.slotInfo.isIndexed ? "indexed-ptr" : "fixed-ptr";
          consider(std::move(m), ptrLoad.slotInfo.isIndexed ? 91 : 86);
          continue;
        }
      }
    }

    if (!classifySlotRole(st.dst)) continue;
    const std::string dstTag = st.dst.isIndexed ? "indexed" : "fixed";

    // Try post-forwarding MBA & algebraic identity normalization first.
    if (const auto folded = tryFoldForwardedAlu(fn, coreVal, fwd)) {
      if (folded->isIdentityMove) {
        const DerefLoad src = inspectLoadedExpr(fn, folded->identitySrc, fwd);
        if (src.isLoad && classifySlotRole(src.slotInfo)) {
          const bool sameFixed = st.dst.fixedSlot.has_value() &&
                                 src.slotInfo.fixedSlot.has_value() &&
                                 *st.dst.fixedSlot == *src.slotInfo.fixedSlot;
          if (!sameFixed) {
            VmHandlerMatch m;
            m.kind = VmHandlerKind::RegMove;
            if (st.dst.fixedSlot.has_value()) {
              m.bindings.offsets["dst_off"] = st.dst.slot.offset;
            } else {
              m.bindings.offsets["scale"] = st.dst.slot.scale;
              if (auto off = extractDirectBcOff(st.dst.slot.index)) {
                m.bindings.offsets["dst_idx_off"] = *off;
              }
              if (src.slotInfo.isIndexed) {
                if (auto off = extractDirectBcOff(src.slotInfo.slot.index)) {
                  m.bindings.offsets["src1_idx_off"] = *off;
                }
              }
            }
            m.note = dstTag + "+idfold";
            const uint8_t mvBase =
                (st.dst.isIndexed && src.slotInfo.isIndexed) ? 89 : 86;
            consider(std::move(m), scoreRegOp(mvBase, false));
            continue;
          }
        }
      } else {
        const DerefLoad l0 = inspectLoadedExpr(fn, folded->lhs, fwd);
        const DerefLoad l1 = inspectLoadedExpr(fn, folded->rhs, fwd);
        if (l0.isLoad && classifySlotRole(l0.slotInfo) &&
            l1.isLoad && classifySlotRole(l1.slotInfo)) {
          VmHandlerMatch m;
          m.aluOp = folded->op;
          const bool isCmp = isCompareOp(folded->op);
          m.kind = isCmp ? VmHandlerKind::RegCmp
                         : (isFloatOp(folded->op) ? VmHandlerKind::RegFloatBinOp
                                                  : VmHandlerKind::RegBinOp);
          if (st.dst.fixedSlot.has_value()) {
            m.bindings.offsets["dst_off"] = st.dst.slot.offset;
          } else {
            m.bindings.offsets["scale"] = st.dst.slot.scale;
          }
          m.note = dstTag + "+mba";
          consider(std::move(m), scoreRegOp(92, isCmp));
          continue;
        }
      }
    }

    // Unary ALU (Neg / Not / FNeg / FAbs / FSqrt) into register slot
    if (ve.operandCount == 1 &&
        (ve.op == il::ExprOp::Neg || ve.op == il::ExprOp::Not ||
         ve.op == il::ExprOp::FNeg || ve.op == il::ExprOp::FAbs ||
         ve.op == il::ExprOp::FSqrt)) {
      const DerefLoad src = inspectLoadedExpr(fn, ve.operands[0], fwd);
      if (src.isLoad && classifySlotRole(src.slotInfo)) {
        VmHandlerMatch m;
        m.kind = VmHandlerKind::RegUnaryOp;
        m.aluOp = ve.op;
        if (st.dst.fixedSlot.has_value()) {
          m.bindings.offsets["dst_off"] = st.dst.slot.offset;
        } else {
          m.bindings.offsets["scale"] = st.dst.slot.scale;
        }
        m.note = dstTag + (fwd.empty() ? "" : "+fwd");
        consider(std::move(m), scoreRegOp(91, false));
        continue;
      }
    }

    // Binary ALU / Compare / Float / BinOpImm into register slot
    if (ve.operandCount == 2 && isBinaryAlu(ve.op)) {
      il::ExprId rhsOperand = ve.operands[1];
      // Unwrap architectural shift-amount masks (`& 63`, `& 31`, `& 15`, `& 7`)
      // emitted when lifting variable-count shifts (`lsl`/`lsr`/`asr`).
      if (ve.op == il::ExprOp::Shl || ve.op == il::ExprOp::ShrU ||
          ve.op == il::ExprOp::ShrS) {
        const il::ExprId unwrappedRhs = unwrapCastsAndMasks(fn, rhsOperand, true);
        if (unwrappedRhs.valid() && fn.hasExpr(unwrappedRhs)) {
          const il::Expr& re = fn.expr(unwrappedRhs);
          uint64_t shiftMask = 0;
          if (re.op == il::ExprOp::And && re.operandCount == 2 &&
              fn.asConstant(re.operands[1], shiftMask) &&
              (shiftMask == 7 || shiftMask == 15 || shiftMask == 31 ||
               shiftMask == 63)) {
            rhsOperand = re.operands[0];
          }
        }
      }
      const DerefLoad l0 = inspectLoadedExpr(fn, ve.operands[0], fwd);
      const DerefLoad l1 = inspectLoadedExpr(fn, rhsOperand, fwd);
      uint64_t imm = 0;
      const bool c0 = fn.asConstant(unwrapCastsAndMasks(fn, ve.operands[0], true), imm);
      const bool c1 = fn.asConstant(unwrapCastsAndMasks(fn, rhsOperand, true), imm);

      const bool l0Valid = l0.isLoad && classifySlotRole(l0.slotInfo);
      const bool l1Valid = l1.isLoad && classifySlotRole(l1.slotInfo);
      // Support `R[A] = R[B] op ConstPool[C]` when writing directly into an
      // indexed register-file slot and the second operand is an indexed load
      // from an auxiliary table (e.g. a constant pool).
      const bool l0AuxIndexed =
          st.dst.isIndexed && !l0Valid && l0.isLoad && l0.slotInfo.isIndexed;
      const bool l1AuxIndexed =
          st.dst.isIndexed && !l1Valid && l1.isLoad && l1.slotInfo.isIndexed;

      auto extractBcIdxOff = [&](il::ExprId idxExpr) -> std::optional<int64_t> {
        if (!idxExpr.valid()) return std::nullopt;
        const DerefLoad idxLd = inspectLoadedExpr(fn, unwrapCastsAndMasks(fn, idxExpr, true), fwd);
        if (idxLd.isLoad && !idxLd.slotInfo.isIndexed &&
            idxLd.slotInfo.fixedSlot.has_value() &&
            !idxLd.slotInfo.fixedSlot->base.isHostSp &&
            idxLd.slotInfo.fixedSlot->base.kind == CanonicalBaseKind::EntryReg &&
            idxLd.slotInfo.fixedSlot->offset >= 0 &&
            idxLd.slotInfo.fixedSlot->offset <= 32) {
          return idxLd.slotInfo.fixedSlot->offset;
        }
        return std::nullopt;
      };
      auto attachDirectStepBytes = [&](VmHandlerMatch& m) {
        for (const AnalyzedStore& s2 : realStores) {
          if (!s2.dst.valid || s2.dst.isIndexed || !s2.resolvedVal.valid()) continue;
          const il::Expr& se = fn.expr(s2.resolvedVal);
          if (se.op == il::ExprOp::Add && se.operandCount == 2 &&
              fn.expr(se.operands[0]).op == il::ExprOp::EntryReg) {
            uint64_t step = 0;
            if (fn.asConstant(se.operands[1], step) &&
                (step == 8 || step == 12 || step == 16 || step == 24 ||
                 step == 32 || step == 48 || step == 64)) {
              m.bindings.offsets["insn_bytes"] = static_cast<int64_t>(step);
              return;
            }
          }
        }
      };

      if ((l0Valid && (l1Valid || l1AuxIndexed)) ||
          (l1Valid && l0AuxIndexed)) {
        VmHandlerMatch m;
        m.aluOp = ve.op;
        const bool isCmp = isCompareOp(ve.op);
        if (isCmp) {
          m.kind = VmHandlerKind::RegCmp;
        } else if (isFloatOp(ve.op)) {
          m.kind = VmHandlerKind::RegFloatBinOp;
        } else {
          m.kind = VmHandlerKind::RegBinOp;
        }
        if (st.dst.fixedSlot.has_value()) {
          m.bindings.offsets["dst_off"] = st.dst.slot.offset;
        } else {
          m.bindings.offsets["scale"] = st.dst.slot.scale;
          if (auto off = extractBcIdxOff(st.dst.slot.index)) {
            m.bindings.offsets["dst_idx_off"] = *off;
          }
          if (l0.slotInfo.isIndexed) {
            if (auto off = extractBcIdxOff(l0.slotInfo.slot.index)) {
              m.bindings.offsets["src1_idx_off"] = *off;
            }
          }
          if (l1.slotInfo.isIndexed) {
            if (auto off = extractBcIdxOff(l1.slotInfo.slot.index)) {
              m.bindings.offsets["src2_idx_off"] = *off;
            }
          }
          attachDirectStepBytes(m);
        }
        const bool usedAux = l0AuxIndexed || l1AuxIndexed;
        m.note = dstTag + (usedAux ? "+constpool" : "") + (fwd.empty() ? "" : "+fwd");
        consider(std::move(m), scoreRegOp(usedAux ? 90 : 91, isCmp));
        continue;
      }
      // Support `R[A] = R[B] op *(vPC + off)` when writing directly into an
      // indexed register-file slot and the other operand is an immediate loaded
      // from the bytecode stream (a fixed non-SP EntryReg base).
      auto isBytecodeStreamImm = [&](const DerefLoad& ld) -> bool {
        return st.dst.isIndexed && ld.isLoad && !ld.slotInfo.isIndexed &&
               ld.slotInfo.fixedSlot.has_value() &&
               !ld.slotInfo.fixedSlot->base.isHostSp &&
               ld.slotInfo.fixedSlot->base.kind == CanonicalBaseKind::EntryReg;
      };
      const bool l0BcImm = !l0Valid && isBytecodeStreamImm(l0);
      const bool l1BcImm = !l1Valid && isBytecodeStreamImm(l1);
      if ((l0Valid && l1BcImm) || (l1Valid && l0BcImm)) {
        const DerefLoad& bcLoad = l1BcImm ? l1 : l0;
        const DerefLoad& regLoad = l1BcImm ? l0 : l1;
        VmHandlerMatch m;
        m.aluOp = ve.op;
        const bool isCmp = isCompareOp(ve.op);
        if (isCmp) {
          m.kind = VmHandlerKind::RegCmp;
        } else if (isFloatOp(ve.op)) {
          m.kind = VmHandlerKind::RegFloatBinOp;
        } else {
          m.kind = VmHandlerKind::RegBinOpImm;
        }
        m.bindings.offsets["scale"] = st.dst.slot.scale;
        m.bindings.offsets["imm_off"] = bcLoad.slotInfo.fixedSlot->offset;
        if (auto off = extractBcIdxOff(st.dst.slot.index)) {
          m.bindings.offsets["dst_idx_off"] = *off;
        }
        if (regLoad.slotInfo.isIndexed) {
          if (auto off = extractBcIdxOff(regLoad.slotInfo.slot.index)) {
            m.bindings.offsets["src1_idx_off"] = *off;
          }
        }
        attachDirectStepBytes(m);
        m.note = dstTag + "+bcimm" + (fwd.empty() ? "" : "+fwd");
        consider(std::move(m), scoreRegOp(89, isCmp));
        continue;
      }
      if ((l0Valid && c1) || (l1Valid && c0)) {
        // Ignore VM operand-field unpacking `(insn >> shift) & mask` written to
        // fixed scratch slots rather than arithmetic register writes.
        if (ve.op == il::ExprOp::And && !st.dst.isIndexed && imm > 0 && imm <= 0xff) {
          const il::ExprId other = unwrapCastsAndMasks(
              fn, l0Valid ? ve.operands[0] : ve.operands[1], false);
          const il::Expr& oe = fn.expr(other);
          if (oe.op == il::ExprOp::ShrU || oe.op == il::ExprOp::Value) {
            continue;
          }
        }
        if (profile.primaryRegFileBase.has_value() && !st.dst.isIndexed &&
            detail::isRelocationOrOllvmBiasImm(VmHandlerKind::RegBinOpImm, imm)) {
          continue;
        }
        VmHandlerMatch m;
        m.aluOp = ve.op;
        const bool isCmp = isCompareOp(ve.op);
        m.kind = isCmp ? VmHandlerKind::RegCmp : VmHandlerKind::RegBinOpImm;
        m.bindings.consts["imm"] = imm;
        if (st.dst.fixedSlot.has_value()) {
          m.bindings.offsets["dst_off"] = st.dst.slot.offset;
        } else {
          m.bindings.offsets["scale"] = st.dst.slot.scale;
        }
        m.note = dstTag + "+imm";
        consider(std::move(m), scoreRegOp(88, isCmp));
        continue;
      }
    }

    // Dereferenced memory load into register slot: dst = *(*(src_reg) + off)
    // or multi-hop context/closure struct array load into indexed RegFile.
    // (Exclude indexed register-file reads `*(regFilePtr + idx*scale)`, where
    // `outer`'s base itself IS the shared `primaryRegFileBase` loaded from ctx.)
    {
      const DerefLoad outer = inspectLoadedExpr(fn, coreVal, fwd);
      if (outer.isLoad && outer.slotInfo.valid) {
        const bool isRegFileRead =
            profile.primaryRegFileBase.has_value() &&
            outer.slotInfo.baseCanonical == *profile.primaryRegFileBase;
        if (!isRegFileRead) {
          const DerefLoad inner =
              inspectLoadedExpr(fn, outer.slotInfo.slot.base, fwd);
          bool reachedRoot = inner.isLoad && classifySlotRole(inner.slotInfo);
          if (!reachedRoot && findBasePtrRegLoad(outer.slotInfo.slot.base).isLoad) {
            reachedRoot = true;
          }
          if (!reachedRoot && outer.slotInfo.isIndexed &&
              outer.slotInfo.slot.scale == 1 && outer.slotInfo.slot.index.valid() &&
              findBasePtrRegLoad(outer.slotInfo.slot.index).isLoad) {
            reachedRoot = true;
          }
          std::string memNote = dstTag + "+deref";
          if (!reachedRoot && st.dst.isIndexed && !narrowTagSubfield &&
              inner.isLoad && inner.slotInfo.valid) {
            il::ExprId curPtr = inner.slotInfo.slot.base;
            for (int hop = 0; hop < 3; ++hop) {
              const DerefLoad nextHop = inspectLoadedExpr(fn, curPtr, fwd);
              if (!nextHop.isLoad || !nextHop.slotInfo.valid) break;
              if (classifySlotRole(nextHop.slotInfo)) {
                reachedRoot = true;
                memNote = dstTag + "+deref-chain";
                break;
              }
              curPtr = nextHop.slotInfo.slot.base;
            }
          }
          if (reachedRoot) {
            VmHandlerMatch m;
            m.kind = VmHandlerKind::RegLoadMem;
            m.bindings.offsets["mem_off"] = outer.slotInfo.slot.offset;
            if (st.dst.fixedSlot.has_value()) {
              m.bindings.offsets["dst_off"] = st.dst.slot.offset;
            } else {
              m.bindings.offsets["scale"] = st.dst.slot.scale;
              auto getBcOff = [&](il::ExprId expr) -> std::optional<int64_t> {
                if (!expr.valid()) return std::nullopt;
                const DerefLoad ld =
                    inspectLoadedExpr(fn, unwrapCastsAndMasks(fn, expr, true), fwd);
                if (ld.isLoad && !ld.slotInfo.isIndexed &&
                    ld.slotInfo.fixedSlot.has_value() &&
                    !ld.slotInfo.fixedSlot->base.isHostSp &&
                    ld.slotInfo.fixedSlot->base.kind == CanonicalBaseKind::EntryReg &&
                    ld.slotInfo.fixedSlot->offset >= 0 &&
                    ld.slotInfo.fixedSlot->offset <= 32) {
                  return ld.slotInfo.fixedSlot->offset;
                }
                return std::nullopt;
              };
              if (auto off = getBcOff(st.dst.slot.index)) {
                m.bindings.offsets["dst_idx_off"] = *off;
              }
              if (inner.isLoad && inner.slotInfo.isIndexed) {
                if (auto off = getBcOff(inner.slotInfo.slot.index)) {
                  m.bindings.offsets["src1_idx_off"] = *off;
                }
              }
              if (outer.slotInfo.isIndexed && outer.slotInfo.slot.index.valid()) {
                if (auto immOff = getBcOff(outer.slotInfo.slot.index)) {
                  m.bindings.offsets["imm_off"] = *immOff;
                } else {
                  const DerefLoad idxReg =
                      inspectLoadedExpr(fn, outer.slotInfo.slot.index, fwd);
                  if (idxReg.isLoad && idxReg.slotInfo.isIndexed) {
                    if (auto off = getBcOff(idxReg.slotInfo.slot.index)) {
                      m.bindings.offsets["src2_idx_off"] = *off;
                    }
                  }
                }
              }
            }
            m.note = std::move(memNote);
            consider(std::move(m), scoreRegOp(89, false));
            continue;
          }
        }
      }
    }

    // Cast into register slot (explicit Cast expr wrapping a register load)
    const il::ExprId directVal = resolveForwardedExpr(fn, st.raw->value.rawExpr, fwd);
    if (directVal.valid() && fn.hasExpr(directVal)) {
      const il::Expr& dve = fn.expr(directVal);
      if (dve.operandCount == 1 && isCastOp(dve.op)) {
        const DerefLoad src = inspectLoadedExpr(fn, dve.operands[0], fwd);
        if (src.isLoad && classifySlotRole(src.slotInfo)) {
          VmHandlerMatch m;
          m.kind = VmHandlerKind::RegCast;
          m.aluOp = dve.op;
          if (st.dst.fixedSlot.has_value()) {
            m.bindings.offsets["dst_off"] = st.dst.slot.offset;
          } else {
            m.bindings.offsets["scale"] = st.dst.slot.scale;
          }
          m.note = dstTag + "+cast";
          consider(std::move(m), scoreRegOp(85, false));
          continue;
        }
      }
    }

    // Register Move (only if source is genuinely another slot!)
    {
      const DerefLoad src = inspectLoadedExpr(fn, coreVal, fwd);
      if (src.isLoad && classifySlotRole(src.slotInfo)) {
        const bool sameFixed = st.dst.fixedSlot.has_value() &&
                               src.slotInfo.fixedSlot.has_value() &&
                               *st.dst.fixedSlot == *src.slotInfo.fixedSlot;
        if (!sameFixed) {
          VmHandlerMatch m;
          m.kind = VmHandlerKind::RegMove;
          if (st.dst.fixedSlot.has_value()) {
            m.bindings.offsets["dst_off"] = st.dst.slot.offset;
          } else {
            m.bindings.offsets["scale"] = st.dst.slot.scale;
            if (auto off = extractDirectBcOff(st.dst.slot.index)) {
              m.bindings.offsets["dst_idx_off"] = *off;
            }
            if (src.slotInfo.isIndexed) {
              if (auto off = extractDirectBcOff(src.slotInfo.slot.index)) {
                m.bindings.offsets["src1_idx_off"] = *off;
              }
            }
          }
          m.note = dstTag;
          const uint8_t mvBase =
              (st.dst.isIndexed && src.slotInfo.isIndexed) ? 88 : 77;
          consider(std::move(m), scoreRegOp(mvBase, false));
          continue;
        }
      }
    }

    // Direct-threaded unconditional vPC jump (when no dispatcher-wide vpcSlot
    // profile is present): a handler whose sole store updates a fixed non-SP
    // ctx slot with a dynamically loaded offset (`vPC + *(vPC+off)<<k` or
    // `R[idx] + *(vPC+off)`) and ends in a tail indirect dispatch.
    if (!profile.vpcSlot.has_value() && realStores.size() == 1 &&
        !st.dst.isIndexed && st.dst.fixedSlot.has_value() &&
        !st.dst.fixedSlot->base.isHostSp &&
        st.dst.fixedSlot->base.kind == CanonicalBaseKind::EntryReg &&
        ve.operandCount == 2 &&
        (ve.op == il::ExprOp::Add || ve.op == il::ExprOp::Sub)) {
      std::function<bool(il::ExprId, unsigned)> containsLoad =
          [&](il::ExprId eid, unsigned depth) -> bool {
        if (!eid.valid() || !fn.hasExpr(eid) || depth > 5) return false;
        const DerefLoad dl = inspectLoadedExpr(fn, eid, fwd);
        if (dl.isLoad) return true;
        const il::Expr& e = fn.expr(eid);
        for (uint8_t k = 0; k < e.operandCount; ++k) {
          if (containsLoad(e.operands[k], depth + 1)) return true;
        }
        return false;
      };
      bool hasTailDispatch = false;
      for (const il::BlockId bid : slice.blocks) {
        if (!bid.valid() || !fn.hasBlock(bid)) continue;
        const il::Block& blk = fn.block(bid);
        if (blk.empty()) continue;
        const il::OpCode tc = fn.op(blk.terminator()).code;
        if (tc == il::OpCode::IndirectBranch || tc == il::OpCode::Unimplemented) {
          hasTailDispatch = true;
          break;
        }
      }
      if (hasTailDispatch &&
          (containsLoad(ve.operands[0], 0) || containsLoad(ve.operands[1], 0))) {
        VmHandlerMatch m;
        m.kind = VmHandlerKind::VmJump;
        m.bindings.offsets["pc_off"] = st.dst.slot.offset;
        m.note = "direct-vpc";
        consider(std::move(m), 76);
        continue;
      }
      uint64_t stepConst = 0;
      if (hasTailDispatch && ve.op == il::ExprOp::Add &&
          fn.asConstant(ve.operands[1], stepConst) && stepConst > 0 &&
          stepConst <= 64) {
        VmHandlerMatch m;
        m.kind = VmHandlerKind::DispatcherOverhead;
        m.bindings.offsets["pc_off"] = st.dst.slot.offset;
        m.note = "nop-advance";
        consider(std::move(m), 72);
        continue;
      }
    }

    // Register Load Const from bytecode stream: `R[A] = *(vPC + off)` or
    // `R[A] = *(vPC + off) << k` in direct-threaded / variable-width VMs.
    if (st.dst.isIndexed && !narrowTagSubfield) {
      il::ExprId bcCand = coreVal;
      bool shiftedBc = false;
      if (ve.operandCount == 2 &&
          (ve.op == il::ExprOp::Shl || ve.op == il::ExprOp::ShrU ||
           ve.op == il::ExprOp::ShrS)) {
        uint64_t shAmt = 0;
        if (fn.asConstant(ve.operands[1], shAmt) && shAmt > 0 && shAmt < 64) {
          bcCand = ve.operands[0];
          shiftedBc = true;
        }
      }
      const DerefLoad src = inspectLoadedExpr(fn, bcCand, fwd);
      if (src.isLoad && !src.slotInfo.isIndexed &&
          src.slotInfo.fixedSlot.has_value() &&
          !src.slotInfo.fixedSlot->base.isHostSp &&
          src.slotInfo.fixedSlot->base.kind == CanonicalBaseKind::EntryReg) {
        VmHandlerMatch m;
        m.kind = VmHandlerKind::RegLoadConst;
        m.bindings.offsets["scale"] = st.dst.slot.scale;
        m.bindings.offsets["imm_off"] = src.slotInfo.fixedSlot->offset;
        if (auto off = extractDirectBcOff(st.dst.slot.index)) {
          m.bindings.offsets["dst_idx_off"] = *off;
        }
        m.note = dstTag + (shiftedBc ? "+bcimm-shift" : "+bcimm");
        consider(std::move(m), scoreRegOp(86, false));
        continue;
      }
    }

    // Register Load Const (never emit for host spills or OLLVM CFF large-tag
    // stores to unindexed scratch slots when an indexed RegFile exists)
    uint64_t imm = 0;
    if (fn.asConstant(coreVal, imm)) {
      const bool hostSpSpillRisk =
          st.dst.baseCanonical.isHostSp && profile.primaryCtxBase.has_value() &&
          !profile.primaryCtxBase->isHostSp;
      const bool ollvmStateConstRisk =
          profile.primaryRegFileBase.has_value() && !st.dst.isIndexed &&
          detail::isRelocationOrOllvmBiasImm(VmHandlerKind::RegLoadConst, imm);
      if (!hostSpSpillRisk && !ollvmStateConstRisk) {
        VmHandlerMatch m;
        m.kind = VmHandlerKind::RegLoadConst;
        m.bindings.consts["imm"] = imm;
        if (st.dst.fixedSlot.has_value()) {
          m.bindings.offsets["dst_off"] = st.dst.slot.offset;
        } else {
          m.bindings.offsets["scale"] = st.dst.slot.scale;
        }
        m.note = dstTag;
        const uint8_t regConstScore = detail::scoreDynamicRegWrite(
            profile, VmHandlerKind::RegLoadConst, st.dst.isIndexed,
            st.dst.slot.offset, storeBits, 73);
        consider(std::move(m), regConstScore);
      }
    }
  }

  // 2.5. Run I/O behavioral semantic probing on slices that remain unrecognized
  //      or below high-confidence thresholds (e.g. MBA-wrapped or split ops).
  if (options.enableSemanticProbe && (!best.has_value() || bestScore < 90)) {
    if (auto probed =
            probeVmSliceSemantics(fn, slice, profile, fwd, eff, vspDelta)) {
      const uint8_t pScore = probed->confidence > 0 ? probed->confidence : 90;
      consider(std::move(*probed), pScore);
    }
  }

  // 3. Multi-block Call / Syscall / CondBranch / Return signals
  if (!activeCalls.empty()) {
    bool isPureHelperOnly = options.helperSummaries != nullptr;
    if (isPureHelperOnly) {
      for (const CallEffect& ce : activeCalls) {
        if (!ce.constantTarget.has_value()) {
          isPureHelperOnly = false;
          break;
        }
        const auto hit = options.helperSummaries->find(*ce.constantTarget);
        if (hit == options.helperSummaries->end() ||
            hit->second.behavior != VmHelperBehavior::PurePreserveCtx) {
          isPureHelperOnly = false;
          break;
        }
      }
    }
    VmHandlerMatch m;
    m.kind = VmHandlerKind::VmCall;
    m.bindings.ops["call"] = activeCalls.front().op;
    if (activeCalls.front().constantTarget.has_value()) {
      m.bindings.consts["target"] = *activeCalls.front().constantTarget;
      m.note = isPureHelperOnly ? "pure-helper" : "direct";
    } else {
      m.note = "indirect";
    }
    // When a handler already performs an inline indexed compute op (e.g.
    // fast-path arithmetic/unary with a slow-path metamethod/overflow fallback)
    // or explicitly returns from the dispatcher, a Call in the same slice is a
    // runtime fallback rather than the primary `VmCall` opcode.
    const bool hasInlineCompute =
        best.has_value() && bestScore >= 85 &&
        (best->kind == VmHandlerKind::RegBinOp ||
         best->kind == VmHandlerKind::RegFloatBinOp ||
         best->kind == VmHandlerKind::RegUnaryOp ||
         best->kind == VmHandlerKind::RegBinOpImm);
    const uint8_t callScore =
        (isPureHelperOnly && !realStores.empty())
            ? 72
            : ((hasInlineCompute || !eff.returns.empty()) ? 82 : 90);
    consider(std::move(m), callScore);
  }
  if (!eff.condBranches.empty() && realStores.empty()) {
    VmHandlerMatch m;
    m.kind = VmHandlerKind::VmCondJump;
    m.bindings.ops["brc"] = eff.condBranches.front().op;
    m.note = "region-brc";
    consider(std::move(m), 82);
  }
  if (!eff.returns.empty() &&
      (!best.has_value() || best->kind == VmHandlerKind::VmCall)) {
    VmHandlerMatch m;
    m.kind = VmHandlerKind::VmRet;
    m.note = "region-ret";
    consider(std::move(m), activeCalls.empty() ? 75 : 86);
  }
  if (!best.has_value() && noiseStoreCount > 0 && realStores.empty() &&
      activeCalls.empty() && eff.condBranches.empty()) {
    VmHandlerMatch m;
    m.kind = VmHandlerKind::DispatcherOverhead;
    m.note = "spill-or-state-only";
    consider(std::move(m), 70);
  }

  if (!best.has_value()) {
    return {};
  }

  // Enrich the winning match with operand bitfield decoding schema & ordered
  // composite micro-operation effects observed across the slice.
  VmHandlerMatch result = std::move(*best);
  std::unordered_set<uint64_t> seenBfKeys;
  auto collectBfFromExpr = [&](il::ExprId expr, std::string_view role) {
    if (const auto bf = extractBitfieldInfo(fn, expr, fwd)) {
      const uint64_t key =
          (static_cast<uint64_t>(bf->shift) << 32) ^ bf->mask;
      if (seenBfKeys.insert(key).second) {
        result.bitfields.push_back(
            VmBitfieldUse{bf->shift, bf->mask, std::string(role)});
      }
    }
  };
  for (const SlotReadEffect& r : eff.loads) {
    const ResolvedSlotInfo si = inspectAddress(fn, r.source.rawAddress, fwd);
    if (si.valid && si.isIndexed) {
      collectBfFromExpr(si.slot.index, "src_reg");
    }
  }
  for (const SlotWriteEffect& w : eff.stores) {
    const ResolvedSlotInfo dst = inspectAddress(fn, w.target.rawAddress, fwd);
    if (dst.valid && dst.isIndexed) {
      collectBfFromExpr(dst.slot.index, "dst_reg");
    }
    collectBfFromExpr(w.value.rawExpr, "field");
  }

  if (!result.bitfields.empty()) {
    std::string d = "decode(";
    for (std::size_t k = 0; k < result.bitfields.size(); ++k) {
      if (k > 0) d += ",";
      d += std::format("{}@{}:{:#x}", result.bitfields[k].role,
                       result.bitfields[k].shift, result.bitfields[k].mask);
    }
    d += ")";
    result.effects.push_back(std::move(d));
  }
  for (const AnalyzedStore& st : realStores) {
    if (profile.vpcSlot.has_value() && st.dst.fixedSlot.has_value() &&
        *st.dst.fixedSlot == *profile.vpcSlot) {
      result.effects.push_back(
          std::format("write_vpc({})", il::toString(summarizeExprRoot(fn, st.resolvedVal).rootOp)));
      continue;
    }
    if (profile.vspSlot.has_value() && st.dst.fixedSlot.has_value() &&
        *st.dst.fixedSlot == *profile.vspSlot) {
      if (vspDelta.has_value()) {
        result.effects.push_back(std::format("adj_vsp({:+#x})", *vspDelta));
      }
      continue;
    }
    const ExprRootSummary vs = summarizeExprRoot(fn, st.resolvedVal);
    const std::string targetDesc =
        st.dst.isIndexed
            ? std::format("reg[idx*{:+#x}]", st.dst.slot.scale)
            : (st.dst.fixedSlot.has_value()
                   ? std::format("slot({:+#x})", st.dst.slot.offset)
                   : "mem");
    if (vs.isMemoryLoad) {
      result.effects.push_back(std::format("{}<-load", targetDesc));
    } else if (isBinaryAlu(vs.rootOp)) {
      result.effects.push_back(
          std::format("{}<-{}", targetDesc, il::toString(vs.rootOp)));
    } else if (isCastOp(vs.rootOp)) {
      result.effects.push_back(
          std::format("{}<-{}", targetDesc, il::toString(vs.rootOp)));
    } else {
      result.effects.push_back(std::format("{}<-store", targetDesc));
    }
  }
  for (const CallEffect& c : eff.calls) {
    if (c.constantTarget.has_value()) {
      result.effects.push_back(std::format("call({:#x})", *c.constantTarget));
    } else {
      result.effects.push_back("call(ind)");
    }
  }
  if (!eff.condBranches.empty()) {
    result.effects.push_back("cond_branch");
  }
  if (!eff.returns.empty()) {
    result.effects.push_back("ret");
  }

  if (!result.bindings.offsets.contains("insn_bytes")) {
    for (const AnalyzedStore& s2 : realStores) {
      if (!s2.dst.valid || s2.dst.isIndexed || !s2.resolvedVal.valid()) continue;
      const il::Expr& se = fn.expr(s2.resolvedVal);
      if (se.op == il::ExprOp::Add && se.operandCount == 2 &&
          fn.expr(se.operands[0]).op == il::ExprOp::EntryReg) {
        uint64_t step = 0;
        if (fn.asConstant(se.operands[1], step) &&
            (step == 8 || step == 12 || step == 16 || step == 24 ||
             step == 32 || step == 48 || step == 64)) {
          result.bindings.offsets["insn_bytes"] = static_cast<int64_t>(step);
          break;
        }
      }
    }
  }

  return result;
}

VmAnalysisResult analyzeVmDispatcher(
    const il::Function& fn,
    std::span<const std::pair<uint64_t, il::BlockId>> explicitEntries,
    const VmAnalysisOptions& options) {
  VmAnalysisResult res;

  // Build initial stop set from dispatcher hubs / merges / CFF switches.
  std::unordered_set<uint32_t> stopBlocks;
  const auto regions = findDispatchRegions(fn);
  for (const DispatchRegion& reg : regions) {
    if (reg.sharedTail.has_value()) {
      stopBlocks.insert(reg.sharedTail->merge.index());
      stopBlocks.insert(reg.sharedTail->hub.index());
    }
    for (const DispatchSite& site : reg.sites) {
      if (site.targets.size() >= 3) {
        stopBlocks.insert(site.dispatchBlock.index());
      }
    }
    for (const DispatchJoin& join : findDispatchJoins(fn, reg)) {
      stopBlocks.insert(join.hub.index());
    }
  }
  for (const il::BlockId bid : fn.blockHandles()) {
    const il::Block& b = fn.block(bid);
    if (b.empty()) continue;
    const il::Op& term = fn.op(b.terminator());
    if (term.code == il::OpCode::IndirectBranch && fn.targets(term).size() >= 3) {
      stopBlocks.insert(bid.index());
      if (const auto shape = matchDispatcherShape(fn, bid, fn.targets(term))) {
        stopBlocks.insert(shape->merge.index());
        stopBlocks.insert(shape->hub.index());
      }
    } else if (isCffStateCompareBlock(fn, bid)) {
      stopBlocks.insert(bid.index());
    }
  }
  std::vector<std::pair<uint64_t, il::BlockId>> targets;
  if (!explicitEntries.empty()) {
    targets.assign(explicitEntries.begin(), explicitEntries.end());
  } else {
    std::set<uint64_t> seenVas;
    for (const il::BlockId bid : fn.blockHandles()) {
      const il::Block& b = fn.block(bid);
      if (b.empty()) continue;
      const il::Op& term = fn.op(b.terminator());
      if (term.code == il::OpCode::IndirectBranch && fn.targets(term).size() >= 3) {
        for (const il::BlockId tgt : fn.targets(term)) {
          if (tgt.valid() && fn.hasBlock(tgt) &&
              seenVas.insert(fn.block(tgt).va).second) {
            targets.emplace_back(targets.size(), tgt);
          }
        }
      }
    }
    if (targets.empty()) {
      for (const il::BlockId bid : fn.blockHandles()) {
        if (stopBlocks.contains(bid.index())) continue;
        if (seenVas.insert(fn.block(bid).va).second) {
          targets.emplace_back(targets.size(), bid);
        }
      }
    }
  }

  std::unordered_set<uint32_t> sliceStopBlocks = stopBlocks;
  for (const auto& [op, bid] : targets) {
    if (bid.valid()) {
      sliceStopBlocks.insert(bid.index());
    }
  }

  // Only treat merge blocks converging back to a dispatcher as shared stopBlocks
  // when >= 2 distinct handler entries reach them (do NOT cut single-handler
  // internal diamond tails).
  {
    std::unordered_map<uint32_t, std::size_t> reachCount;
    const std::size_t reachBudget = std::max<std::size_t>(48, options.maxSliceBlocks * 2);
    for (const auto& [op, tgt] : targets) {
      (void)op;
      if (!tgt.valid() || !fn.hasBlock(tgt)) continue;
      const HandlerSlice reach =
          extractHandlerSlice(fn, tgt, sliceStopBlocks, reachBudget);
      for (const il::BlockId rbid : reach.blocks) {
        reachCount[rbid.index()]++;
      }
    }
    for (const il::BlockId bid : fn.blockHandles()) {
      const il::Block& b = fn.block(bid);
      if (b.predecessors.size() >= 2 && b.successors.size() == 1 &&
          stopBlocks.contains(b.successors[0].index())) {
        const auto rcIt = reachCount.find(bid.index());
        if (rcIt != reachCount.end() && rcIt->second >= 2) {
          stopBlocks.insert(bid.index());
          sliceStopBlocks.insert(bid.index());
        }
      }
    }
  }

  std::vector<HandlerSlice> slices;
  slices.reserve(targets.size());
  for (const auto& [op, bid] : targets) {
    slices.push_back(
        extractHandlerSlice(fn, bid, sliceStopBlocks, options.maxSliceBlocks));
  }

  res.profile = options.profileOverride != nullptr
                    ? *options.profileOverride
                    : inferVmContextProfile(fn, slices);

  res.entries.reserve(targets.size());
  for (std::size_t i = 0; i < targets.size(); ++i) {
    const auto [opcode, bid] = targets[i];
    const uint64_t va = (bid.valid() && fn.hasBlock(bid)) ? fn.block(bid).va : 0;
    VmHandlerMatch match =
        classifyVmHandlerSlice(fn, slices[i], res.profile, options);

    // Trace-merge trampoline / single-edge micro-handler chains that were clipped
    // at an intermediate handler or relay block before hitting dispatcher hub.
    if (options.mergeChainedTrampolines &&
        (match.kind == VmHandlerKind::Unknown ||
         match.kind == VmHandlerKind::DispatcherOverhead) &&
        bid.valid() && fn.hasBlock(bid) && !stopBlocks.contains(bid.index())) {
      const HandlerSlice mergedSlice =
          extractHandlerSlice(fn, bid, stopBlocks, options.maxSliceBlocks);
      if (mergedSlice.blocks.size() > slices[i].blocks.size()) {
        VmHandlerMatch mergedMatch =
            classifyVmHandlerSlice(fn, mergedSlice, res.profile, options);
        if (mergedMatch.kind != VmHandlerKind::Unknown &&
            mergedMatch.kind != VmHandlerKind::DispatcherOverhead) {
          mergedMatch.note =
              mergedMatch.note.empty() ? "chain" : (mergedMatch.note + "+chain");
          match = std::move(mergedMatch);
        }
      }
    }

    if (match.kind == VmHandlerKind::DispatcherOverhead) {
      ++res.overhead;
    } else if (match.kind == VmHandlerKind::Unknown) {
      ++res.unknown;
    } else {
      ++res.recognized;
    }
    res.entries.push_back(VmAnalyzedEntry{opcode, va, std::move(match)});
  }
  return res;
}

VmHandlerMatch analyzeVmHandlerFunction(const il::Function& fn,
                                        const VmAnalysisOptions& options) {
  if (!fn.entryBlock().valid() || !fn.hasBlock(fn.entryBlock())) {
    return {};
  }
  std::unordered_set<uint32_t> stopBlocks;
  for (const il::BlockId bid : fn.blockHandles()) {
    const il::Block& b = fn.block(bid);
    if (b.empty()) continue;
    const il::Op& term = fn.op(b.terminator());
    if (term.code == il::OpCode::IndirectBranch && fn.targets(term).size() >= 3) {
      stopBlocks.insert(bid.index());
    }
  }
  const HandlerSlice slice =
      extractHandlerSlice(fn, fn.entryBlock(), stopBlocks, options.maxSliceBlocks);
  const std::array<HandlerSlice, 1> single{slice};
  VmContextProfile effectiveProfile;
  const VmContextProfile* profilePtr = options.profileOverride;
  if (profilePtr == nullptr) {
    effectiveProfile = inferVmContextProfile(fn, single);
    profilePtr = &effectiveProfile;
  }
  auto ensureDirectStepBytes = [&](VmHandlerMatch& hm) {
    if (hm.kind == VmHandlerKind::Unknown ||
        hm.bindings.offsets.contains("insn_bytes")) {
      return;
    }
    for (const il::BlockId bid : fn.blockHandles()) {
      for (const il::OpId oid : fn.block(bid).ops) {
        const il::Op& op = fn.op(oid);
        if (op.code != il::OpCode::Store) continue;
        const auto ops = fn.operands(op);
        if (ops.size() < 2) continue;
        const il::Expr& ve = fn.expr(ops[1]);
        uint64_t step = 0;
        if (ve.op == il::ExprOp::Add && ve.operandCount == 2 &&
            fn.expr(ve.operands[0]).op == il::ExprOp::EntryReg &&
            fn.asConstant(ve.operands[1], step) &&
            (step == 8 || step == 12 || step == 16 || step == 24 ||
             step == 32 || step == 48 || step == 64)) {
          hm.bindings.offsets["insn_bytes"] = static_cast<int64_t>(step);
          return;
        }
      }
    }
  };
  auto enrichDirectBranch = [&](VmHandlerMatch& hm) {
    if (hm.kind != VmHandlerKind::VmCondJump &&
        hm.kind != VmHandlerKind::VmJump &&
        hm.kind != VmHandlerKind::VmCall) {
      return;
    }
    const ForwardedLoadMap emptyFwd;
    auto inspectBcLoad = [&](il::ExprId eid)
        -> std::optional<std::tuple<int64_t, uint32_t, bool>> {
      if (!eid.valid() || !fn.hasExpr(eid)) return std::nullopt;
      bool isSigned = false;
      il::ExprId cur = eid;
      for (int depth = 0; depth < 6 && cur.valid() && fn.hasExpr(cur); ++depth) {
        const il::Expr& e = fn.expr(cur);
        if (e.op == il::ExprOp::SExt && e.operandCount == 1) {
          isSigned = true;
          cur = e.operands[0];
          continue;
        }
        if ((e.op == il::ExprOp::ZExt || e.op == il::ExprOp::Trunc ||
             e.op == il::ExprOp::Bitcast) &&
            e.operandCount == 1) {
          cur = e.operands[0];
          continue;
        }
        break;
      }
      const DerefLoad ld = inspectLoadedExpr(fn, cur, emptyFwd);
      if (!ld.isLoad || ld.slotInfo.isIndexed ||
          !ld.slotInfo.fixedSlot.has_value() ||
          ld.slotInfo.fixedSlot->base.isHostSp ||
          ld.slotInfo.fixedSlot->base.kind != CanonicalBaseKind::EntryReg) {
        return std::nullopt;
      }
      const int64_t off = ld.slotInfo.fixedSlot->offset;
      if (off < 0 || off > 32) return std::nullopt;
      uint32_t loadBits = 64;
      if (cur.valid() && fn.hasExpr(cur)) {
        const uint32_t b = fn.expr(cur).type.bits();
        if (b == 8 || b == 16 || b == 32 || b == 64) loadBits = b;
      }
      if (loadBits == 64) isSigned = true;
      return std::make_tuple(off, loadBits / 8U, isSigned);
    };
    auto findJumpInBlock = [&](il::BlockId bid)
        -> std::optional<std::tuple<int64_t, uint32_t, bool, uint32_t>> {
      if (!bid.valid() || !fn.hasBlock(bid)) return std::nullopt;
      for (const il::OpId oid : fn.block(bid).ops) {
        const il::Op& op = fn.op(oid);
        if (op.code != il::OpCode::Store) continue;
        const auto ops = fn.operands(op);
        if (ops.size() < 2 || !ops[1].valid() || !fn.hasExpr(ops[1])) continue;
        const il::Expr& ve = fn.expr(ops[1]);
        if (ve.op != il::ExprOp::Add || ve.operandCount != 2) continue;
        il::ExprId deltaExpr{};
        if (fn.expr(ve.operands[0]).op == il::ExprOp::EntryReg) {
          deltaExpr = ve.operands[1];
        } else if (fn.expr(ve.operands[1]).op == il::ExprOp::EntryReg) {
          deltaExpr = ve.operands[0];
        } else {
          continue;
        }
        uint32_t shift = 0;
        il::ExprId inner = deltaExpr;
        if (inner.valid() && fn.hasExpr(inner)) {
          const il::Expr& de = fn.expr(inner);
          uint64_t shAmt = 0;
          if (de.op == il::ExprOp::Shl && de.operandCount == 2 &&
              fn.asConstant(de.operands[1], shAmt) && shAmt <= 8) {
            shift = static_cast<uint32_t>(shAmt);
            inner = de.operands[0];
          }
        }
        if (auto bc = inspectBcLoad(inner)) {
          return std::make_tuple(std::get<0>(*bc), std::get<1>(*bc),
                                 std::get<2>(*bc), shift);
        }
      }
      return std::nullopt;
    };

    if (hm.kind == VmHandlerKind::VmJump || hm.kind == VmHandlerKind::VmCall) {
      for (const il::BlockId bid : fn.blockHandles()) {
        if (auto jmp = findJumpInBlock(bid)) {
          hm.bindings.offsets["imm_off"] = std::get<0>(*jmp);
          hm.bindings.offsets["imm_bytes"] = static_cast<int64_t>(std::get<1>(*jmp));
          hm.bindings.offsets["imm_signed"] = std::get<2>(*jmp) ? 1 : 0;
          hm.bindings.offsets["jmp_shift"] = static_cast<int64_t>(std::get<3>(*jmp));
          if (hm.kind == VmHandlerKind::VmCall) {
            hm.bindings.offsets["call_rel"] = 1;
          }
          return;
        }
      }
      if (hm.kind == VmHandlerKind::VmCall) {
        // Check if this helper call writes its result into an indexed VM register
        // (e.g. `R[dst] = helper(ctx, *(vPC + imm_off))`).
        bool foundDst = false;
        for (const il::BlockId bid : fn.blockHandles()) {
          for (const il::OpId oid : fn.block(bid).ops) {
            const il::Op& op = fn.op(oid);
            if (op.code != il::OpCode::Store) continue;
            const auto ops = fn.operands(op);
            if (ops.size() < 2 || !ops[0].valid()) continue;
            const ResolvedSlotInfo dst = inspectAddress(fn, ops[0], emptyFwd);
            if (dst.valid && dst.isIndexed && dst.slot.scale >= 4) {
              if (auto bc = inspectBcLoad(dst.slot.index)) {
                hm.bindings.offsets["dst_idx_off"] = std::get<0>(*bc);
                foundDst = true;
                break;
              }
            }
          }
          if (foundDst) break;
        }
        // If this linear-step helper writes R[dst] and passes a bytecode-stream
        // immediate (>= 32 bits) to the helper, record it as a pure data/symbol
        // address helper so lifting preserves the exact immediate without
        // clobbering caller-prepared call-window registers.
        if (foundDst && hm.bindings.offsets.contains("insn_bytes")) {
          for (const il::BlockId bid : fn.blockHandles()) {
            bool foundImm = false;
            for (const il::OpId oid : fn.block(bid).ops) {
              const il::Op& op = fn.op(oid);
              if (op.code != il::OpCode::Load) continue;
              const auto lops = fn.operands(op);
              if (lops.empty() || !lops[0].valid()) continue;
              const ResolvedSlotInfo lsi = inspectAddress(fn, lops[0], emptyFwd);
              const uint32_t loadBits = op.type.bits();
              if (lsi.valid && !lsi.isIndexed && lsi.fixedSlot.has_value() &&
                  !lsi.fixedSlot->base.isHostSp &&
                  lsi.fixedSlot->base.kind == CanonicalBaseKind::EntryReg &&
                  lsi.fixedSlot->offset >= 2 && lsi.fixedSlot->offset <= 32 &&
                  loadBits >= 32) {
                hm.bindings.offsets["imm_off"] = lsi.fixedSlot->offset;
                hm.bindings.offsets["imm_bytes"] =
                    static_cast<int64_t>(loadBits / 8U);
                hm.bindings.offsets["imm_signed"] = 1;
                hm.bindings.offsets["call_pure_addr"] = 1;
                foundImm = true;
                break;
              }
            }
            if (foundImm) break;
          }
        }
      }
      return;
    }

    for (const il::BlockId bid : fn.blockHandles()) {
      const il::Block& blk = fn.block(bid);
      if (blk.empty()) continue;
      const il::Op& term = fn.op(blk.terminator());
      if (term.code != il::OpCode::CondBranch) continue;
      const auto ops = fn.operands(term);
      const auto tgts = fn.targets(term);
      if (ops.empty() || tgts.size() < 2) continue;

      const auto trueJmp = findJumpInBlock(tgts[0]);
      const auto falseJmp = findJumpInBlock(tgts[1]);
      if (!trueJmp.has_value() && !falseJmp.has_value()) continue;

      const bool takenIsFalse = !trueJmp.has_value() && falseJmp.has_value();
      const auto& jmp = takenIsFalse ? *falseJmp : *trueJmp;
      hm.bindings.offsets["imm_off"] = std::get<0>(jmp);
      hm.bindings.offsets["imm_bytes"] = static_cast<int64_t>(std::get<1>(jmp));
      hm.bindings.offsets["imm_signed"] = std::get<2>(jmp) ? 1 : 0;
      hm.bindings.offsets["jmp_shift"] = static_cast<int64_t>(std::get<3>(jmp));

      bool invert = takenIsFalse;
      il::ExprId condId = ops[0];
      for (int d = 0; d < 4 && condId.valid() && fn.hasExpr(condId); ++d) {
        const il::Expr& ce = fn.expr(condId);
        if (ce.op == il::ExprOp::Not && ce.operandCount == 1) {
          invert = !invert;
          condId = ce.operands[0];
          continue;
        }
        break;
      }
      if (!condId.valid() || !fn.hasExpr(condId)) break;
      const il::Expr& ce = fn.expr(condId);
      if (il::info(ce.op).category != il::ExprCategory::IntCompare ||
          ce.operandCount != 2) {
        break;
      }
      il::ExprOp cmpOp = ce.op;
      il::ExprId lhs = ce.operands[0];
      il::ExprId rhs = ce.operands[1];
      if (invert) {
        switch (cmpOp) {
          case il::ExprOp::CmpEq: cmpOp = il::ExprOp::CmpNe; break;
          case il::ExprOp::CmpNe: cmpOp = il::ExprOp::CmpEq; break;
          case il::ExprOp::CmpLtU: cmpOp = il::ExprOp::CmpLeU; std::swap(lhs, rhs); break;
          case il::ExprOp::CmpLeU: cmpOp = il::ExprOp::CmpLtU; std::swap(lhs, rhs); break;
          case il::ExprOp::CmpLtS: cmpOp = il::ExprOp::CmpLeS; std::swap(lhs, rhs); break;
          case il::ExprOp::CmpLeS: cmpOp = il::ExprOp::CmpLtS; std::swap(lhs, rhs); break;
          default: break;
        }
      }
      hm.aluOp = cmpOp;

      auto extractRegIdx = [&](il::ExprId eid) -> std::optional<int64_t> {
        const DerefLoad ld =
            inspectLoadedExpr(fn, unwrapCastsAndMasks(fn, eid, true), emptyFwd);
        if (ld.isLoad && ld.slotInfo.isIndexed) {
          if (auto bc = inspectBcLoad(ld.slotInfo.slot.index)) {
            return std::get<0>(*bc);
          }
        }
        return std::nullopt;
      };

      const auto lhsReg = extractRegIdx(lhs);
      const auto rhsReg = extractRegIdx(rhs);
      if (lhsReg.has_value() && rhsReg.has_value()) {
        hm.bindings.offsets["src1_idx_off"] = *lhsReg;
        hm.bindings.offsets["src2_idx_off"] = *rhsReg;
      } else if (lhsReg.has_value()) {
        hm.bindings.offsets["src1_idx_off"] = *lhsReg;
        uint64_t cval = 0;
        if (auto bc = inspectBcLoad(rhs)) {
          hm.bindings.offsets["cmp_imm_off"] = std::get<0>(*bc);
          hm.bindings.offsets["cmp_imm_bytes"] = static_cast<int64_t>(std::get<1>(*bc));
          hm.bindings.offsets["cmp_imm_signed"] = std::get<2>(*bc) ? 1 : 0;
        } else if (fn.asConstant(rhs, cval)) {
          hm.bindings.consts["cmp_imm"] = cval;
        }
      } else if (rhsReg.has_value()) {
        hm.bindings.offsets["src1_idx_off"] = *rhsReg;
        hm.bindings.offsets["cmp_swap"] = 1;
        uint64_t cval = 0;
        if (auto bc = inspectBcLoad(lhs)) {
          hm.bindings.offsets["cmp_imm_off"] = std::get<0>(*bc);
          hm.bindings.offsets["cmp_imm_bytes"] = static_cast<int64_t>(std::get<1>(*bc));
          hm.bindings.offsets["cmp_imm_signed"] = std::get<2>(*bc) ? 1 : 0;
        } else if (fn.asConstant(lhs, cval)) {
          hm.bindings.consts["cmp_imm"] = cval;
        }
      }
      break;
    }
  };
  auto detectDirectEpilogueRet = [&](VmHandlerMatch& hm) {
    // A direct-threaded VM epilogue/return handler restores saved frame slots
    // (bulk register-window / callee-saved restores) and reloads vPC from a
    // saved link slot rather than advancing `EntryReg(vPC) + step`.
    if (hm.kind != VmHandlerKind::VmCall ||
        hm.bindings.offsets.contains("insn_bytes")) {
      return;
    }
    const ForwardedLoadMap emptyFwd;
    std::size_t restoreStores = 0;
    bool reloadsVpcFromSavedLink = false;
    bool hasTailIndirectDispatch = false;
    for (const il::BlockId bid : fn.blockHandles()) {
      const il::Block& blk = fn.block(bid);
      if (!blk.empty()) {
        const il::OpCode tc = fn.op(blk.terminator()).code;
        if (tc == il::OpCode::IndirectBranch || tc == il::OpCode::Unimplemented) {
          hasTailIndirectDispatch = true;
        }
      }
      for (const il::OpId oid : blk.ops) {
        const il::Op& op = fn.op(oid);
        if (op.code != il::OpCode::Store) continue;
        const auto ops = fn.operands(op);
        if (ops.size() < 2 || !ops[0].valid() || !ops[1].valid()) continue;
        const ResolvedSlotInfo dst = inspectAddress(fn, ops[0], emptyFwd);
        if (dst.valid && !dst.isIndexed && dst.fixedSlot.has_value() &&
            !dst.fixedSlot->base.isHostSp &&
            dst.fixedSlot->base.kind == CanonicalBaseKind::EntryReg) {
          const DerefLoad valLd = inspectLoadedExpr(fn, ops[1], emptyFwd);
          if (valLd.isLoad) {
            ++restoreStores;
          }
          const il::Expr& ve = fn.expr(ops[1]);
          uint64_t step = 0;
          if (ve.op == il::ExprOp::Add && ve.operandCount == 2 &&
              fn.asConstant(ve.operands[1], step) && step >= 4 && step <= 64 &&
              fn.expr(ve.operands[0]).op != il::ExprOp::EntryReg) {
            const DerefLoad linkLd =
                inspectLoadedExpr(fn, ve.operands[0], emptyFwd);
            if (linkLd.isLoad && linkLd.slotInfo.fixedSlot.has_value() &&
                !linkLd.slotInfo.fixedSlot->base.isHostSp) {
              reloadsVpcFromSavedLink = true;
            }
          }
        }
      }
    }
    if (hasTailIndirectDispatch && reloadsVpcFromSavedLink && restoreStores >= 8) {
      hm.kind = VmHandlerKind::VmRet;
      hm.note = "direct-epilogue-ret";
    }
  };
  auto detectDirectPrologue = [&](VmHandlerMatch& hm) {
    // A direct-threaded VM function prologue adjusts the VM frame/stack pointer,
    // bulk-spills >= 8 register-window/frame slots, does NOT write an indexed
    // VM register, and linearly advances `vPC += insn_bytes`.
    if (hm.kind != VmHandlerKind::VmCall ||
        !hm.bindings.offsets.contains("insn_bytes")) {
      return;
    }
    const ForwardedLoadMap emptyFwd;
    std::size_t frameSaveStores = 0;
    bool writesIndexedReg = false;
    bool hasTailIndirectDispatch = false;
    // Detect register-window argument moves within the same regFile base:
    // `regFile[inOff] = regFile[outOff]` (e.g. SPARC-style out r8..r13 -> in r24..r29).
    std::map<int64_t, std::set<int64_t>> windowMovesByDelta;
    for (const il::BlockId bid : fn.blockHandles()) {
      const il::Block& blk = fn.block(bid);
      if (!blk.empty()) {
        const il::OpCode tc = fn.op(blk.terminator()).code;
        if (tc == il::OpCode::IndirectBranch || tc == il::OpCode::Unimplemented) {
          hasTailIndirectDispatch = true;
        }
      }
      for (const il::OpId oid : blk.ops) {
        const il::Op& op = fn.op(oid);
        if (op.code != il::OpCode::Store) continue;
        const auto ops = fn.operands(op);
        if (ops.size() < 2 || !ops[0].valid() || !ops[1].valid()) continue;
        const ResolvedSlotInfo dst = inspectAddress(fn, ops[0], emptyFwd);
        if (dst.valid && dst.isIndexed && dst.slot.scale >= 4) {
          writesIndexedReg = true;
        }
        const DerefLoad valLd = inspectLoadedExpr(fn, ops[1], emptyFwd);
        if (valLd.isLoad) {
          ++frameSaveStores;
          if (dst.valid && !dst.isIndexed && dst.fixedSlot.has_value() &&
              !dst.fixedSlot->base.isHostSp &&
              !valLd.slotInfo.isIndexed && valLd.slotInfo.fixedSlot.has_value() &&
              dst.fixedSlot->base == valLd.slotInfo.fixedSlot->base) {
            const int64_t srcOff = valLd.slotInfo.fixedSlot->offset;
            const int64_t dstOff = dst.fixedSlot->offset;
            if (srcOff > 0 && dstOff > srcOff &&
                (srcOff % 8) == 0 && (dstOff % 8) == 0) {
              windowMovesByDelta[(dstOff - srcOff) / 8].insert(srcOff / 8);
            }
          }
        }
      }
    }
    if (hasTailIndirectDispatch && !writesIndexedReg && frameSaveStores >= 8) {
      hm.kind = VmHandlerKind::DispatcherOverhead;
      hm.note = "direct-prologue";
      int64_t bestDelta = 0;
      int64_t bestStart = 0;
      std::size_t bestRun = 0;
      for (const auto& [delta, srcs] : windowMovesByDelta) {
        int64_t curStart = -1;
        int64_t prev = -100;
        std::size_t curRun = 0;
        for (const int64_t s : srcs) {
          if (s == prev + 1) {
            ++curRun;
          } else {
            curStart = s;
            curRun = 1;
          }
          prev = s;
          if (curRun > bestRun) {
            bestRun = curRun;
            bestStart = curStart;
            bestDelta = delta;
          }
        }
      }
      if (bestRun >= 4 && bestDelta > 0) {
        hm.bindings.offsets["win_out_base"] = bestStart;
        hm.bindings.offsets["win_in_base"] = bestStart + bestDelta;
        hm.bindings.offsets["win_arg_count"] =
            static_cast<int64_t>(std::min<std::size_t>(bestRun, 6));
      }
    }
  };
  VmHandlerMatch m =
      classifyVmHandlerSlice(fn, slice, *profilePtr, options);
  if (m.kind != VmHandlerKind::Unknown) {
    ensureDirectStepBytes(m);
    detectDirectEpilogueRet(m);
    detectDirectPrologue(m);
    enrichDirectBranch(m);
    return m;
  }
  if (options.profileOverride == nullptr) {
    VmHandlerMatch fallback = classifyVmHandler(fn);
    ensureDirectStepBytes(fallback);
    detectDirectEpilogueRet(fallback);
    detectDirectPrologue(fallback);
    enrichDirectBranch(fallback);
    return fallback;
  }
  return m;
}

std::vector<uint64_t> discoverVmSliceBridges(
    const il::Function& fn, const ByteReader& reader,
    const EntryRegFacts* entryRegs, std::span<const il::BlockId> sliceEntries,
    const std::unordered_set<uint32_t>& stopBlocks,
    std::size_t maxBranchesToSolve) {
  std::set<uint64_t> existingVas;
  for (const il::BlockId bid : fn.blockHandles()) {
    if (bid.valid() && fn.hasBlock(bid) && !fn.block(bid).external) {
      existingVas.insert(fn.block(bid).va);
    }
  }

  std::set<uint64_t> discovered;
  std::size_t solvedCount = 0;

  GuidedSymOptions opts;
  opts.maxStates = 96;
  opts.maxStepsPerPath = 48;
  opts.maxConcolicSeeds = 4;
  opts.maxConcolicSteps = 128;

  for (const il::BlockId entry : sliceEntries) {
    if (solvedCount >= maxBranchesToSolve) break;
    if (!entry.valid() || !fn.hasBlock(entry)) continue;

    const HandlerSlice slice = extractHandlerSlice(fn, entry, stopBlocks, 12);
    std::vector<GuidedBranchTarget> unresolved;
    for (const il::BlockId bid : slice.blocks) {
      const il::Block& b = fn.block(bid);
      if (b.empty()) continue;
      const il::Op& term = fn.op(b.terminator());
      if (term.code == il::OpCode::IndirectBranch &&
          fn.targets(term).empty() && !fn.operands(term).empty()) {
        unresolved.push_back(GuidedBranchTarget{bid, fn.operands(term)[0]});
      }
    }
    if (unresolved.empty()) continue;

    opts.startBlock = entry;
    const auto results =
        solveMultiIndirectGuided(fn, reader, entryRegs, unresolved, opts);
    solvedCount += unresolved.size();
    for (const GuidedSymResult& r : results) {
      for (const uint64_t tgtVa : r.targets) {
        if (!existingVas.contains(tgtVa)) {
          discovered.insert(tgtVa);
        }
      }
    }
  }

  return std::vector<uint64_t>(discovered.begin(), discovered.end());
}

}  // namespace xdec::analysis
