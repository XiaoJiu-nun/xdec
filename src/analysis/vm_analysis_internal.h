// Internal shared helpers across `vm_analysis.cpp` and `vm_semantic_probe.cpp`.
#pragma once

#include <cstdint>
#include <optional>
#include <unordered_map>

#include "xdec/analysis/effect_summary.h"
#include "xdec/analysis/vm_analysis.h"

namespace xdec::analysis::detail {

enum class SlotRegion : uint8_t {
  Unknown = 0,
  HostStack,
  PrimaryCtx,
  RegFile,
  VirtualStack,
  Other,
};

struct ResolvedSlotInfo {
  IndexedSlotRef slot;
  std::optional<CanonicalSlot> fixedSlot;
  CanonicalBase baseCanonical;
  bool valid = false;
  bool isIndexed = false;
};

struct DerefLoad {
  bool isLoad = false;
  ResolvedSlotInfo slotInfo;
  il::OpId loadOp{};
};

struct DecodedBitfield {
  CanonicalSlot wordSlot;
  uint32_t shift = 0;
  uint64_t mask = 0;
};

using ForwardedLoadMap = std::unordered_map<uint32_t, il::ExprId>;

[[nodiscard]] bool isTransparentCast(const il::Expr& e) noexcept;
[[nodiscard]] il::ExprId unwrapCastsAndMasks(const il::Function& fn,
                                             il::ExprId expr,
                                             bool stripMasks = true);

[[nodiscard]] CanonicalBase canonicalizeBase(const il::Function& fn,
                                             il::ExprId expr);
[[nodiscard]] std::optional<CanonicalSlot> canonicalizeFixedSlot(
    const il::Function& fn, il::ExprId addr);

[[nodiscard]] il::ExprId resolveForwardedExpr(const il::Function& fn,
                                              il::ExprId expr,
                                              const ForwardedLoadMap& fwd,
                                              unsigned depth = 0);

[[nodiscard]] ResolvedSlotInfo inspectAddress(const il::Function& fn,
                                              il::ExprId addr,
                                              const ForwardedLoadMap& fwd);
[[nodiscard]] DerefLoad inspectLoadedExpr(const il::Function& fn,
                                          il::ExprId expr,
                                          const ForwardedLoadMap& fwd);

[[nodiscard]] SlotRegion classifySlotRegion(const VmContextProfile* profile,
                                            const CanonicalSlot& slot);
[[nodiscard]] SlotRegion classifyAddressRegion(const il::Function& fn,
                                               const VmContextProfile* profile,
                                               const ResolvedSlotInfo& addr,
                                               const ForwardedLoadMap& fwd);

[[nodiscard]] ForwardedLoadMap buildLocalLoadMap(
    const il::Function& fn, const HandlerSlice& slice,
    const VmContextProfile* profile = nullptr,
    const VmHelperSummaryMap* helpers = nullptr);

[[nodiscard]] bool isNoiseTarget(const VmContextProfile& profile,
                                 const ResolvedSlotInfo& target);
[[nodiscard]] bool isSelfCopyStore(const il::Function& fn,
                                   const ResolvedSlotInfo& dst, il::ExprId val,
                                   const ForwardedLoadMap& fwd);
[[nodiscard]] std::optional<int64_t> matchSlotDelta(
    const il::Function& fn, const CanonicalSlot& slot, il::ExprId val,
    const ForwardedLoadMap& fwd);

[[nodiscard]] std::optional<DecodedBitfield> extractBitfieldInfo(
    const il::Function& fn, il::ExprId expr, const ForwardedLoadMap& fwd);

[[nodiscard]] bool isCompareOp(il::ExprOp op) noexcept;
[[nodiscard]] bool isFloatOp(il::ExprOp op) noexcept;
[[nodiscard]] bool isCastOp(il::ExprOp op) noexcept;
[[nodiscard]] bool isBinaryAlu(il::ExprOp op) noexcept;

/// Explicit semantic priority tiers used to rank competing VM handler matches
/// without ad-hoc magic-number duplication across matcher layers.
enum class SemanticTier : uint8_t {
  Rejected = 0,
  PredicateOrFlag = 1,   // Narrow (<=16b) unindexed writes or unindexed RegCmp
  TagSubfieldWrite = 2,  // Indexed narrow non-zero subfield (e.g. TValue.tag)
  ControlOrConst = 3,    // Constant loads / low-priority control updates
  AuxFixedCompute = 4,   // Unindexed 32/64-bit auxiliary compute in RegFile VM
  PrimaryVmOp = 5,       // Indexed RegFile ops, memory ops, calls, stack ops
};

[[nodiscard]] bool isRegValueKind(VmHandlerKind kind) noexcept;
[[nodiscard]] bool isRelocationOrOllvmBiasImm(VmHandlerKind kind,
                                              uint64_t imm) noexcept;
[[nodiscard]] bool isSlotValidForRegRole(const VmContextProfile& profile,
                                         const ResolvedSlotInfo& s) noexcept;
[[nodiscard]] bool isFixedCtxSyncStore(const VmContextProfile& profile,
                                       const ResolvedSlotInfo& dst,
                                       const DerefLoad& ptrLoad) noexcept;
[[nodiscard]] SemanticTier classifyDynamicRegTier(
    const VmContextProfile& profile, VmHandlerKind kind, bool dstIsIndexed,
    int64_t dstOffset, uint32_t storeBits) noexcept;
[[nodiscard]] uint8_t scoreDynamicRegWrite(const VmContextProfile& profile,
                                           VmHandlerKind kind,
                                           bool dstIsIndexed, int64_t dstOffset,
                                           uint32_t storeBits,
                                           uint8_t baseScore) noexcept;

/// Evaluates the slice symbolically over boundary + PRNG input vectors to
/// identify semantically obfuscated / MBA-wrapped operations without relying
/// solely on syntactic patterns.
[[nodiscard]] std::optional<VmHandlerMatch> probeVmSliceSemantics(
    const il::Function& fn, const HandlerSlice& slice,
    const VmContextProfile& profile, const ForwardedLoadMap& fwd,
    const CaseEffectSummary& eff, std::optional<int64_t> vspDelta);

}  // namespace xdec::analysis::detail
