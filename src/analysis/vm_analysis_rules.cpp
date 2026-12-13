// Unified VM handler semantic tiering, slot-role validation, and noise/bias
// filtering shared across block pattern matching (Step 1), slice store
// analysis (Step 2), and concrete semantic probing (Step 2.5).
//
// Completely target- and protector-agnostic: encodes generic VM semantic
// hierarchy rather than target-specific offsets or tag values.
#include "vm_analysis_internal.h"

#include <algorithm>

namespace xdec::analysis::detail {

[[nodiscard]] bool isRegValueKind(VmHandlerKind kind) noexcept {
  return kind == VmHandlerKind::RegBinOp ||
         kind == VmHandlerKind::RegBinOpImm ||
         kind == VmHandlerKind::RegFloatBinOp ||
         kind == VmHandlerKind::RegCmp ||
         kind == VmHandlerKind::RegUnaryOp ||
         kind == VmHandlerKind::RegCast ||
         kind == VmHandlerKind::RegMove ||
         kind == VmHandlerKind::RegLoadConst ||
         kind == VmHandlerKind::RegLoadMem;
}

[[nodiscard]] bool isRelocationOrOllvmBiasImm(VmHandlerKind kind,
                                              uint64_t imm) noexcept {
  if (kind == VmHandlerKind::RegLoadConst && imm > 0xffULL) {
    return true;
  }
  if (kind == VmHandlerKind::RegBinOpImm) {
    // High 64-bit non-canonical / OLLVM state constants.
    if (imm > 0xffffULL && (imm & 0xffffffff00000000ULL) != 0 &&
        imm < 0xffffffff00000000ULL) {
      return true;
    }
    // Signed negative 32-bit relocation biases (<= -64KB).
    if (imm >= 0xffffffff80000000ULL && imm <= 0xffffffffffff0000ULL) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool isSlotValidForRegRole(const VmContextProfile& profile,
                                         const ResolvedSlotInfo& s) noexcept {
  if (!s.valid) {
    return false;
  }
  if (s.baseCanonical.kind == CanonicalBaseKind::GlobalConst) {
    return false;
  }
  if (s.isIndexed) {
    if (!profile.primaryRegFileBase.has_value() ||
        s.baseCanonical == *profile.primaryRegFileBase ||
        s.slot.scale == profile.regSlotScale) {
      return true;
    }
    // Allow secondary indexed register files (e.g. a dedicated FP/SIMD register
    // file in a direct-threaded VM with `scale = 4/8/16` alongside the GPR file).
    return s.baseCanonical.kind == CanonicalBaseKind::EntryReg &&
           !s.baseCanonical.isHostSp &&
           (s.slot.scale == 4 || s.slot.scale == 8 || s.slot.scale == 16);
  }
  if (!s.fixedSlot.has_value()) {
    return false;
  }
  // When a VM defines an explicit RegFile and Ctx base, an arbitrary loaded
  // pointer *(*(ctx+p)) whose base is neither primaryCtxBase nor
  // primaryRegFileBase is a memory dereference rather than a register slot.
  if (profile.primaryRegFileBase.has_value() &&
      profile.primaryCtxBase.has_value() &&
      s.baseCanonical != *profile.primaryCtxBase &&
      s.baseCanonical != *profile.primaryRegFileBase) {
    return false;
  }
  return true;
}

[[nodiscard]] bool isFixedCtxSyncStore(const VmContextProfile& profile,
                                       const ResolvedSlotInfo& dst,
                                       const DerefLoad& ptrLoad) noexcept {
  return profile.primaryRegFileBase.has_value() && dst.valid && !dst.isIndexed &&
         dst.slot.offset == 0 && ptrLoad.isLoad && !ptrLoad.slotInfo.isIndexed;
}

[[nodiscard]] SemanticTier classifyDynamicRegTier(
    const VmContextProfile& profile, VmHandlerKind kind, bool dstIsIndexed,
    int64_t dstOffset, uint32_t storeBits) noexcept {
  if (!profile.primaryRegFileBase.has_value()) {
    return SemanticTier::PrimaryVmOp;
  }
  const bool isNarrow = storeBits > 0 && storeBits <= 16;
  const bool isTagSubfield =
      profile.regSlotScale >= 16 && dstOffset > 0 &&
      dstOffset < profile.regSlotScale && storeBits > 0 && storeBits <= 32;
  // Writing a constant into a tagged-union slot's non-zero metadata/tag field
  // (e.g. `slot[i].tag = TYPE_INT`) is type-tag bookkeeping, not loading a
  // constant payload into the virtual register.
  if (isTagSubfield && kind == VmHandlerKind::RegLoadConst) {
    return SemanticTier::Rejected;
  }
  if (dstIsIndexed) {
    if (isNarrow && dstOffset != 0) {
      return SemanticTier::TagSubfieldWrite;
    }
    if (kind == VmHandlerKind::RegLoadConst) {
      return SemanticTier::ControlOrConst;
    }
    return SemanticTier::PrimaryVmOp;
  }
  if (kind == VmHandlerKind::RegCmp || isNarrow) {
    return SemanticTier::PredicateOrFlag;
  }
  if (kind == VmHandlerKind::RegLoadConst) {
    return SemanticTier::ControlOrConst;
  }
  if (kind == VmHandlerKind::RegLoadMem) {
    return SemanticTier::PrimaryVmOp;
  }
  return SemanticTier::AuxFixedCompute;
}

[[nodiscard]] uint8_t scoreDynamicRegWrite(const VmContextProfile& profile,
                                           VmHandlerKind kind,
                                           bool dstIsIndexed, int64_t dstOffset,
                                           uint32_t storeBits,
                                           uint8_t baseScore) noexcept {
  if (!profile.primaryRegFileBase.has_value()) {
    return baseScore;
  }
  const bool isNarrow = storeBits > 0 && storeBits <= 16;
  const SemanticTier tier = classifyDynamicRegTier(profile, kind, dstIsIndexed,
                                                   dstOffset, storeBits);
  switch (tier) {
    case SemanticTier::PrimaryVmOp:
      return dstIsIndexed
                 ? static_cast<uint8_t>(std::min<int>(97, baseScore + 4))
                 : baseScore;
    case SemanticTier::AuxFixedCompute:
      return static_cast<uint8_t>(std::min<int>(baseScore, 78));
    case SemanticTier::ControlOrConst:
      if (kind == VmHandlerKind::RegLoadConst) {
        return dstIsIndexed ? 76 : 73;
      }
      return static_cast<uint8_t>(std::min<int>(baseScore, 76));
    case SemanticTier::TagSubfieldWrite:
      if (kind == VmHandlerKind::RegLoadConst) {
        return 68;
      }
      return static_cast<uint8_t>(std::min<int>(baseScore, 78));
    case SemanticTier::PredicateOrFlag:
      return static_cast<uint8_t>(std::min<int>(baseScore, isNarrow ? 62 : 66));
    case SemanticTier::Rejected:
      return 0;
  }
  return baseScore;
}

}  // namespace xdec::analysis::detail
