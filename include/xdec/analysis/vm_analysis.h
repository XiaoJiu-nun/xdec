// Multi-block VM handler slicing, context profiling, and noise-filtered classification.
//
// Builds on `effect_summary`, `dispatch_region`, `dispatcher_shape`, and `il_pattern`
// to recognize VM handler semantics across multi-block regions, dynamic indexed register
// files, intra-handler temporary spill slots, and obfuscated (e.g. OLLVM-flattened)
// dispatchers — while remaining completely target- and protector-agnostic.
#pragma once

#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xdec/analysis/guided_sym_exec.h"
#include "xdec/analysis/il_pattern.h"
#include "xdec/il/function.h"
#include "xdec/support/reader.h"

namespace xdec::analysis {

enum class CanonicalBaseKind : uint8_t {
  Unknown = 0,
  EntryReg,
  GlobalConst,
  LoadedSlot,
  Expr,
};

struct CanonicalBase {
  CanonicalBaseKind kind = CanonicalBaseKind::Unknown;
  uint32_t regOrParentId = 0;
  int64_t parentOffset = 0;
  uint64_t constOrExprId = 0;
  bool isHostSp = false;

  [[nodiscard]] bool valid() const noexcept {
    return kind != CanonicalBaseKind::Unknown;
  }
  [[nodiscard]] bool operator==(const CanonicalBase& o) const noexcept {
    return kind == o.kind && regOrParentId == o.regOrParentId &&
           parentOffset == o.parentOffset && constOrExprId == o.constOrExprId;
  }
};

struct CanonicalSlot {
  CanonicalBase base;
  int64_t offset = 0;

  [[nodiscard]] bool valid() const noexcept { return base.valid(); }
  [[nodiscard]] bool operator==(const CanonicalSlot& o) const noexcept {
    return base == o.base && offset == o.offset;
  }
};

struct CanonicalSlotHash {
  [[nodiscard]] std::size_t operator()(const CanonicalSlot& s) const noexcept;
};

struct CanonicalBaseHash {
  [[nodiscard]] std::size_t operator()(const CanonicalBase& b) const noexcept;
};

struct HandlerSlice {
  il::BlockId entry{};
  std::vector<il::BlockId> blocks;
};

struct VmContextProfile {
  std::optional<CanonicalBase> primaryCtxBase;
  std::optional<CanonicalSlot> vspSlot;
  int64_t stackSlotStride = 8;
  std::optional<CanonicalSlot> vpcSlot;
  std::optional<CanonicalBase> primaryRegFileBase;
  int64_t regSlotScale = 0;
  std::optional<CanonicalSlot> insnWordSlot;
  std::vector<VmBitfieldUse> commonBitfields;

  std::unordered_set<CanonicalSlot, CanonicalSlotHash> stateVarSlots;
  std::unordered_set<CanonicalSlot, CanonicalSlotHash> spillSlots;
  std::unordered_set<CanonicalSlot, CanonicalSlotHash> handoffSpillSlots;
  std::unordered_set<uint32_t> overheadBlocks;  // BlockId::index()
};

struct VmAnalyzedEntry {
  uint64_t opcode = 0;
  uint64_t va = 0;
  VmHandlerMatch match;
};

enum class VmHelperBehavior : uint8_t {
  Unknown = 0,
  PurePreserveCtx,
  CtxMutator,
};

struct VmHelperSummary {
  uint64_t entryVa = 0;
  std::string name;
  VmHelperBehavior behavior = VmHelperBehavior::Unknown;
  il::ExprOp aluOp = il::ExprOp::Const;
  std::vector<int64_t> writtenArg0Offsets;
  bool preservesHostStack = true;
};

using VmHelperSummaryMap = std::unordered_map<uint64_t, VmHelperSummary>;

struct VmAnalysisOptions {
  std::size_t maxSliceBlocks = 24;
  bool enableSemanticProbe = true;
  bool mergeChainedTrampolines = true;
  const VmHelperSummaryMap* helperSummaries = nullptr;
  const VmContextProfile* profileOverride = nullptr;
};

struct VmAnalysisResult {
  VmContextProfile profile;
  std::vector<VmAnalyzedEntry> entries;
  std::size_t recognized = 0;
  std::size_t overhead = 0;
  std::size_t unknown = 0;
};

/// Human-readable description of a canonical base or slot for diagnostics/CLI.
[[nodiscard]] std::string formatCanonicalBase(const il::Function& fn,
                                            const CanonicalBase& base);
[[nodiscard]] std::string formatCanonicalSlot(const il::Function& fn,
                                            const CanonicalSlot& slot);

/// Summarizes a standalone callee function so handler slice analysis can
/// preserve unrelated slot-forwarding caches across direct helper calls.
[[nodiscard]] VmHelperSummary summarizeVmHelperFunction(const il::Function& fn,
                                                        uint64_t entryVa = 0);

/// Extracts a single-entry bounded multi-block slice starting at `entry`,
/// stopping before `stopBlocks`, exits (`Return`), or external multi-way dispatches.
[[nodiscard]] HandlerSlice extractHandlerSlice(
    const il::Function& fn, il::BlockId entry,
    const std::unordered_set<uint32_t>& stopBlocks, std::size_t maxBlocks = 24);

/// Infers shared VM context invariants (`vSP`, `vPC`, indexed `RegFile` base,
/// OLLVM dispatch state variables, and compiler save/restore spill slots)
/// across all handler slices in `fn`.
[[nodiscard]] VmContextProfile inferVmContextProfile(
    const il::Function& fn, std::span<const HandlerSlice> slices);

/// Classifies a multi-block `HandlerSlice` using partitioned slot forwarding,
/// `effect_summary`, `il_pattern`, I/O semantic probing, and `profile`-based
/// noise filtering.
[[nodiscard]] VmHandlerMatch classifyVmHandlerSlice(
    const il::Function& fn, const HandlerSlice& slice,
    const VmContextProfile& profile, const VmAnalysisOptions& options = {});

/// Analyzes a VM dispatcher function. When `explicitEntries` is non-empty (e.g.
/// intra-function addresses read from a handler jump table), analyzes those
/// ordered `(opcode, block)` targets in full function context; otherwise discovers
/// handler arms from multi-way `IndirectBranch`es and `DispatchRegion`s.
[[nodiscard]] VmAnalysisResult analyzeVmDispatcher(
    const il::Function& fn,
    std::span<const std::pair<uint64_t, il::BlockId>> explicitEntries = {},
    const VmAnalysisOptions& options = {});

/// Analyzes a standalone VM handler function across its entry region slice.
[[nodiscard]] VmHandlerMatch analyzeVmHandlerFunction(
    const il::Function& fn, const VmAnalysisOptions& options = {});

/// Attempts bounded target-guided symbolic execution from each `sliceEntry`
/// whose bounded slice ends in an unresolved `IndirectBranch`, returning newly
/// discovered executable continuation addresses to bridge broken slices.
[[nodiscard]] std::vector<uint64_t> discoverVmSliceBridges(
    const il::Function& fn, const ByteReader& reader,
    const EntryRegFacts* entryRegs, std::span<const il::BlockId> sliceEntries,
    const std::unordered_set<uint32_t>& stopBlocks,
    std::size_t maxBranchesToSolve = 128);

}  // namespace xdec::analysis
