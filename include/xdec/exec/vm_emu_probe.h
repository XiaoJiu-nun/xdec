// Grey-box concrete emulation prober for VM handlers.
//
// Feeds carefully chosen differential test vectors into a VM handler's virtual
// register file (using the context layout inferred by `vm_analysis`), runs the
// handler via `IEmulator`, and classifies the resulting black-box I/O relation
// into arithmetic/bitwise/move/const semantics. This cleanly punches through
// MBA, OLLVM flattening, and opaque indirect branches that defeat static passes.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

#include "xdec/binary/image.h"
#include "xdec/exec/emulator.h"
#include "xdec/il/expr.h"
#include "xdec/spec/engine.h"
#include "xdec/support/result.h"

namespace xdec::exec {

struct VmEmuBitfield {
  uint8_t shift = 0;
  uint64_t mask = 0xff;
};

enum class VmEmuRegFileMode : uint8_t {
  /// Virtual register file pointer is stored inside the VM context at
  /// `ctxBase + regFileOffset` (e.g. `regFile = *(ctx + off)`).
  IndirectFromCtx,
  /// Virtual register file base pointer is held directly in a host register
  /// named by `regFileRegName`.
  DirectRegister,
  /// Virtual register file lives inline at `ctxBase + regFileOffset`.
  InlineInCtx,
};

struct VmEmuProbeSpec {
  std::string backendName = "xdec";
  /// Host register holding the primary VM context pointer (e.g. "x19" or "x0").
  /// When empty, defaults to "sp".
  std::string ctxBaseRegName = "x0";
  uint64_t ctxSize = 0x8000;

  VmEmuRegFileMode regFileMode = VmEmuRegFileMode::IndirectFromCtx;
  std::string regFileRegName;
  int64_t regFileOffset = 0;
  uint64_t regSlotScale = 8;
  uint64_t regSlotValueOffset = 0;

  /// Optional slot tag byte offset & candidate tag bytes for tagged-union VMs
  /// (when `regSlotScale >= 16` and `slotTagCandidates` is non-empty).
  std::optional<uint64_t> slotTagOffset;
  std::vector<uint8_t> slotTagCandidates;

  /// Optional offset of the current VM instruction word inside the context.
  std::optional<int64_t> insnWordOffset;
  /// Optional offset of the virtual PC (`vPC`) pointer inside the context.
  std::optional<int64_t> vpcOffset;
  /// Additional 64-bit pointer slots inside `ctxBase` that handlers dereference
  /// (e.g. constant pool, upvalue table, VM thread state). Each is seeded with
  /// an isolated zero-initialized RW scratch buffer so handlers do not fault on
  /// null dereferences before writing back to the register file.
  std::vector<int64_t> extraCtxPointerOffsets;
  /// Up to 3 operand bitfields extracted from the VM instruction word.
  std::vector<VmEmuBitfield> operandFields;
  /// Base instruction word bits (e.g. opcode bits) OR'd with synthetic operands.
  uint64_t insnWordBase = 0;

  /// Optional direct-threaded flat bytecode probing mode:
  ///   - `directVpcRegName`: host register holding the bytecode cursor (`vPC`)
  ///   - `directTableRegName`: optional host register holding the dispatch table
  ///     (seeded with sentinel stop addresses so tail dispatch terminates cleanly)
  ///   - `direct*Off`: per-handler byte offsets inside `[vPC + off]`
  std::string directVpcRegName;
  std::string directTableRegName;
  std::optional<int64_t> directDstIdxOff;
  std::optional<int64_t> directSrc1IdxOff;
  std::optional<int64_t> directSrc2IdxOff;
  std::optional<int64_t> directImmOff;
  uint32_t directRegIdxBytes = 1;
  uint32_t directImmBytes = 8;

  /// Addresses where handler execution is considered finished (e.g. dispatcher
  /// loop head, other handler entries).
  std::unordered_set<uint64_t> stopAddresses;
  uint64_t maxInstructions = 4096;
  bool stopOnCall = true;
  ExecBlockCache* sharedBlockCache = nullptr;
  /// Optional pre-seeded emulator reused across probe runs via dirty-range
  /// rollback (eliminates repeated multi-MB image seeding).
  IEmulator* reusableEmulator = nullptr;
};

enum class VmEmuOpKind : uint8_t {
  Unknown = 0,
  RegBinOp,
  RegUnaryOp,
  RegMove,
  RegConst,
};

[[nodiscard]] std::string_view toString(VmEmuOpKind kind) noexcept;

struct VmEmuProbeResult {
  bool recognized = false;
  VmEmuOpKind kind = VmEmuOpKind::Unknown;
  il::ExprOp exprOp = il::ExprOp::Const;
  uint64_t constValue = 0;
  unsigned confidence = 0;  // 0..100
  uint64_t instructionsExecuted = 0;
  std::string detail;
};

/// Probes a single VM handler at `handlerVa` by executing differential test
/// vectors through `IEmulator` and matching output mutations in the virtual
/// register file.
[[nodiscard]] Result<VmEmuProbeResult> probeVmHandlerEmulated(
    const binary::BinaryImage& image, const spec::SpecEngine& engine,
    uint64_t handlerVa, const VmEmuProbeSpec& spec);

}  // namespace xdec::exec
