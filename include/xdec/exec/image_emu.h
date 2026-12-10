// Init-time / decryption emulation that captures in-image memory mutations
// as `binary::MemoryOverlayPatch` entries for downstream static analysis.
#pragma once

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "xdec/binary/image.h"
#include "xdec/exec/emulator.h"
#include "xdec/spec/engine.h"
#include "xdec/support/result.h"

namespace xdec::exec {

struct InitEmulationOptions {
  uint64_t entryVa = 0;
  std::string backendName = "xdec";
  uint64_t maxInstructions = 200000;
  uint64_t stackTop = 0x7fff00100000ULL;
  uint64_t stackSize = 0x100000;  // 1 MiB
  bool followInImageCalls = true;
  bool stopOnCall = false;
  bool markPatchedImmutable = true;
  /// Optional initial register overrides (e.g. {{"x0", 0x...}}).
  std::vector<std::pair<std::string, uint64_t>> initialRegisters;
  ExecBlockCache* sharedBlockCache = nullptr;
};

struct InitEmulationResult {
  EmulatorRunResult run;
  std::vector<binary::MemoryOverlayPatch> patches;
  uint64_t patchedBytes = 0;
};

/// Emulates a single initialization / decryption routine starting at
/// `options.entryVa` using the selected emulator backend, and extracts all
/// writes targeting mapped regions of `image` as `MemoryOverlayPatch` values
/// (writes to the temporary scratch stack are automatically discarded).
[[nodiscard]] Result<InitEmulationResult> emulateInitToOverlay(
    const binary::BinaryImage& image, const spec::SpecEngine& engine,
    const InitEmulationOptions& options);

/// Extracts executable constructor entry addresses from `.init_array` (ELF)
/// or `__mod_init_func` (Mach-O) in load order.
[[nodiscard]] std::vector<uint64_t> collectInitArrayEntries(
    const binary::BinaryImage& image);

}  // namespace xdec::exec
