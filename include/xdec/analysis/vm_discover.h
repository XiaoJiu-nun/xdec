// Automatic discovery of candidate VM handler tables and dispatcher regions.
//
// Target- and protector-agnostic image scanner: locates contiguous executable
// pointer/offset tables in read-only/relocated data sections and dense
// indirect-branch dispatcher hubs in executable code, feeding directly into
// `vm_analysis` and `xdec vm-scan --auto`.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "xdec/binary/image.h"
#include "xdec/il/function.h"

namespace xdec::analysis {

struct VmTableCandidate {
  uint64_t tableVa = 0;
  uint32_t stride = 8;      // byte stride between consecutive entries
  uint32_t entryBits = 64;  // 64, 32, 16, or 8
  bool relative = false;
  uint64_t anchor = 0;
  uint64_t entryXor = 0;
  uint64_t entryBias = 0;
  uint32_t offsetShift = 0;
  bool signedOffsets = false;
  bool fromDataFlow = false;
  uint64_t count = 0;
  uint64_t uniqueTargets = 0;
  uint64_t minTarget = 0;
  uint64_t maxTarget = 0;
  bool looksIntraFunction = false;
  uint64_t suggestedDispatcherVa = 0;
  std::string sectionName;
  uint32_t score = 0;
};

struct VmDispatcherCandidate {
  uint64_t va = 0;
  uint64_t windowEnd = 0;
  std::string symbolName;
  uint32_t indirectBranches = 0;
  std::optional<uint64_t> associatedTableVa;
  uint64_t associatedTableCount = 0;
  uint32_t score = 0;
};

struct VmDiscoveryResult {
  std::vector<VmTableCandidate> tables;
  std::vector<VmDispatcherCandidate> dispatchers;
};

struct VmDiscoverOptions {
  uint64_t minTableEntries = 8;
  uint64_t maxTableEntries = 4096;
  std::size_t maxResults = 16;
  bool scanRelative32 = true;
};

/// Decodes contiguous target code addresses for `table` from `image` using its
/// stride, width, XOR mask, bias, shift, and optional anchor.
[[nodiscard]] std::vector<uint64_t> decodeVmTableTargets(
    const binary::BinaryImage& image, const VmTableCandidate& table,
    uint64_t maxEntries = 4096);

/// Scans `image` for candidate VM handler jump tables (pointer & i32-offset runs)
/// and dense indirect-branch dispatcher hubs / enclosing prologues.
[[nodiscard]] VmDiscoveryResult discoverVmCandidates(
    const binary::BinaryImage& image, const VmDiscoverOptions& options = {});

/// Extracts potentially encrypted / biased / packed VM jump tables directly from
/// `IndirectBranch` expressions inside `fn`, validating decoded targets against `image`.
[[nodiscard]] std::vector<VmTableCandidate> discoverEncodedTablesFromIL(
    const il::Function& fn, const binary::BinaryImage& image,
    std::size_t minEntries = 4, std::size_t maxEntries = 4096);

}  // namespace xdec::analysis
