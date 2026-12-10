// Pushan-style trace-free, VPC-sensitive CFG unroller with constraint-free
// symbolic emulation and fixpoint symbolization.
//
// Reference: "Pushan: Trace-Free Deobfuscation of Virtualization-Obfuscated
// Binaries" (arXiv:2603.18355v1).
//
// Decouples CFG recovery from path satisfiability:
//   1. Context-sensitively keys every unrolled block by `(native_pc, vpc)`.
//   2. Propagates a lightweight `Concrete | Top` abstract state over registers
//      and byte-addressable memory (treating rodata and configured bytecode
//      regions as read-only concrete bytes) WITHOUT accumulating path
//      constraints: constant opaque branches are pruned; symbolic branches
//      explore both arms unconditionally.
//   3. Fixpoint symbolization: whenever a merge / loop back-edge brings a
//      different concrete value to an already-visited `(native_pc, vpc)` node,
//      that register or memory byte is marked `Top` at that node and the
//      exploration repeats until no new locations are symbolized (each loop
//      body executes at most once per round).
//   4. Emits a clean, self-contained `il::Function` ready for `decompileFromIL`.
#pragma once

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "xdec/binary/image.h"
#include "xdec/il/function.h"
#include "xdec/spec/engine.h"
#include "xdec/support/result.h"

namespace xdec::devirt {

enum class VpcLocationKind : uint8_t {
  /// VPC resides in a host register (e.g. "x20").
  Register,
  /// VPC resides in memory at `*(baseReg + offset)` (e.g. `*(x19 + 0x16f0)`).
  MemorySlot,
  /// VPC resides at a fixed global address (e.g. Themida/Tigress global VPC).
  GlobalAddress,
};

struct VpcLocation {
  VpcLocationKind kind = VpcLocationKind::Register;
  std::string regName;
  int64_t offset = 0;
  uint64_t globalAddress = 0;
  /// Width in bytes when reading VPC from memory (default 8).
  unsigned widthBytes = 8;

  static VpcLocation reg(std::string name) {
    VpcLocation loc;
    loc.kind = VpcLocationKind::Register;
    loc.regName = std::move(name);
    return loc;
  }

  static VpcLocation memSlot(std::string baseReg, int64_t off,
                             unsigned width = 8) {
    VpcLocation loc;
    loc.kind = VpcLocationKind::MemorySlot;
    loc.regName = std::move(baseReg);
    loc.offset = off;
    loc.widthBytes = width;
    return loc;
  }

  static VpcLocation global(uint64_t addr, unsigned width = 8) {
    VpcLocation loc;
    loc.kind = VpcLocationKind::GlobalAddress;
    loc.globalAddress = addr;
    loc.widthBytes = width;
    return loc;
  }
};

struct AddressRange {
  uint64_t start = 0;
  uint64_t end = 0;  // exclusive
  [[nodiscard]] bool contains(uint64_t va) const noexcept {
    return end > start && va >= start && va < end;
  }
};

struct VpcUnrollOptions {
  uint64_t entryVa = 0;
  VpcLocation vpc;
  /// Additional VPC / state-machine locations combined into the context key
  /// hash alongside `vpc` (enables multi-slot OLLVM/VM context sensitivity).
  std::vector<VpcLocation> extraVpcKeys;
  /// When true, automatically synthesizes a context key from the concrete
  /// non-SP architectural registers & recent concrete stack state (Pushan §5.1
  /// heuristic mode for functions whose VPC/state slot is not known a priori).
  bool autoContextKey = false;
  /// Optional initial register concrete bindings (e.g. initial VPC pointer,
  /// VM context pointer, stack pointer). Unspecified registers start as Top.
  std::vector<std::pair<std::string, uint64_t>> initialRegisters;
  /// Initial stack pointer value (used to separate local stack writes from
  /// unmapped memory). Zero uses a default high address.
  uint64_t initialSp = 0x7fff00100000ULL;
  /// Optional explicit read-only bytecode address ranges (in addition to
  /// `image.isImmutable(...)`). Bytes in these ranges always read as Concrete.
  std::vector<AddressRange> bytecodeRanges;
  /// Optional VM code region fence: direct/indirect jumps leaving this window
  /// into another executable image address are rewritten as `Call` + `Return`
  /// (Pushan §7 function boundary recovery).
  AddressRange vmCodeRange;
  /// Maximum number of `(pc, vpc)` blocks to unroll per round.
  std::size_t maxBlocks = 2048;
  /// Maximum fixpoint symbolization rounds.
  unsigned maxSymbolizationRounds = 8;
  /// Maximum native instructions decoded per single basic block.
  std::size_t maxBlockInstructions = 64;
};

struct VpcUnrollResult {
  std::unique_ptr<il::Function> function;
  il::BlockId entryBlock{};
  std::size_t unrolledBlocks = 0;
  unsigned symbolizationRounds = 0;
  std::size_t symbolizedLocations = 0;
  std::size_t prunedOpaqueBranches = 0;
  std::size_t resolvedIndirectBranches = 0;
  std::size_t unresolvedIndirectBranches = 0;
  bool hitBlockLimit = false;
};

/// Unrolls a virtualized function starting at `options.entryVa` into a flat,
/// VPC-sensitive `il::Function` without requiring execution traces or path
/// constraint solving.
[[nodiscard]] Result<VpcUnrollResult> unrollVpcSensitive(
    const binary::BinaryImage& image, const spec::SpecEngine& engine,
    const VpcUnrollOptions& options);

}  // namespace xdec::devirt
