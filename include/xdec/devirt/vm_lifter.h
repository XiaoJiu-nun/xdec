// Generic VM specialization & bytecode-to-SSA-IL re-lifting pipeline.
//
// Connects `analysis::VmAnalysisResult` (`VmContextProfile` + recognized
// handlers & bitfields) with `devirt::Specializer` and `il::FunctionBuilder`
// so devirtualized bytecode streams can be lowered directly to clean IL and
// passed into `decompile::decompileFromIL()`.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "xdec/analysis/abi.h"
#include "xdec/analysis/vm_analysis.h"
#include "xdec/devirt/memory.h"
#include "xdec/devirt/specializer.h"
#include "xdec/il/function.h"
#include "xdec/pass/registry.h"
#include "xdec/support/reader.h"
#include "xdec/support/result.h"

namespace xdec::devirt {

struct VmSpecializeOptions {
  const analysis::VmContextProfile* profile = nullptr;
  const LayeredByteReader* layeredMemory = nullptr;
  ByteReader reader;
  MemoryFacts memoryFacts;
  std::size_t maxNodes = 4096;
  il::Maturity targetMaturity = il::Maturity::Vars;
};

/// Specializes a Cfg-maturity dispatcher `il::Function` using immutable memory
/// and inferred VM control/CFF state slots, then advances the specialized IL
/// through `registry` up to `options.targetMaturity`.
[[nodiscard]] Result<std::unique_ptr<il::Function>> specializeVmDispatcherIL(
    const il::Function& cfgFn, pass::Registry& registry,
    const VmSpecializeOptions& options = {});

struct VmInsnEncoding {
  uint32_t wordBytes = 4;  // 1, 2, 4, or 8 bytes per bytecode instruction
  uint32_t opcodeShift = 0;
  uint64_t opcodeMask = 0xff;
  std::optional<analysis::VmBitfieldUse> dstField;
  std::optional<analysis::VmBitfieldUse> src1Field;
  std::optional<analysis::VmBitfieldUse> src2Field;
  uint32_t immShift = 16;
  uint64_t immMask = 0xffff;
  bool immSigned = true;
  bool relativeJumpTargets = true;
};

struct VmBytecodeLiftOptions {
  uint64_t entryVa = 0;
  std::size_t maxInstructions = 256;
  std::size_t virtualRegCount = 8;
  Arch targetArch = Arch::Custom64;
  std::string functionName = "vm_devirt";
  std::optional<VmInsnEncoding> encoding;
  const LayeredByteReader* memory = nullptr;
  ByteReader rawReader;
  uint64_t stackStrideBytes = 0;  // 0 = infer from vm.profile (default 8)
};

struct VmBytecodeLiftResult {
  std::unique_ptr<il::Function> function;
  analysis::AbiSpec abi;
  VmInsnEncoding usedEncoding;
  std::size_t instructionsLifted = 0;
};

class VmBytecodeLifter {
 public:
  /// Infers instruction bitfield layout from `vm.profile` and handler
  /// `bitfields` metadata.
  [[nodiscard]] static VmInsnEncoding inferEncoding(
      const analysis::VmAnalysisResult& vm,
      std::optional<uint32_t> forceWordBytes = std::nullopt);

  /// Decodes bytecode starting at `options.entryVa` using the semantic table
  /// in `vm` and emits a verified `Cfg`-maturity `il::Function` + `AbiSpec`
  /// suitable for `decompile::decompileFromIL()`.
  [[nodiscard]] static Result<VmBytecodeLiftResult> lift(
      const analysis::VmAnalysisResult& vm,
      const VmBytecodeLiftOptions& options);
};

}  // namespace xdec::devirt
