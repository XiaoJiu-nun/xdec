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
#include <unordered_map>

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

/// Byte-offset operand layout for direct-threaded / variable-width bytecode
/// VMs whose instructions are flat structs (e.g. `[opcode:u16, regs:u8[], imm:u64]`)
/// rather than single packed 32-bit bitfield words.
struct VmByteOffsetLayout {
  uint32_t defaultInsnBytes = 16;
  uint32_t opcodeOffset = 0;
  uint32_t opcodeBytes = 2;
  uint32_t dstOffset = 2;
  uint32_t src1Offset = 5;
  uint32_t src2Offset = 6;
  uint32_t regIndexBytes = 1;
  uint32_t immOffset = 8;
  uint32_t immBytes = 8;
  uint32_t jumpScaleBytes = 16;
  bool jumpRelativeToCurPc = true;
  /// Optional per-opcode instruction byte-width overrides (e.g. 16B vs 32B).
  std::unordered_map<uint64_t, uint32_t> opcodeInsnBytes;
};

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
  /// When set, overrides packed-word bitfield decoding with byte-offset
  /// variable-width direct-threaded decoding.
  std::optional<VmByteOffsetLayout> byteLayout;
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
