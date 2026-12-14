#include "xdec/exec/vm_emu_probe.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <format>
#include <utility>

namespace xdec::exec {

std::string_view toString(VmEmuOpKind kind) noexcept {
  switch (kind) {
    case VmEmuOpKind::Unknown: return "unknown";
    case VmEmuOpKind::RegBinOp: return "reg-binop";
    case VmEmuOpKind::RegUnaryOp: return "reg-unop";
    case VmEmuOpKind::RegMove: return "reg-move";
    case VmEmuOpKind::RegConst: return "reg-const";
  }
  return "?";
}

namespace {

constexpr uint64_t kSentinel = 0x55aa55aa55aa55aaULL;
constexpr uint64_t kReturnSentinel = 0xdeadbeef0000ULL;

struct TestVector {
  uint64_t a;
  uint64_t b;
};

// Three small (< 64), non-overflowing, non-zero-divisor vectors chosen so
// every standard binary (including shift-clamping VMs where shift >= 64
// returns 0) and unary operation yields a non-constant, unique triple.
constexpr std::array<TestVector, 3> kVectors = {{
    {0x29ULL, 0x03ULL},
    {0x35ULL, 0x05ULL},
    {0x1eULL, 0x02ULL},
}};

struct FloatTestVector {
  double a;
  double b;
};

// Three exact dyadic IEEE-754 double vectors so fadd/fsub/fmul/fdiv/fneg
// yield distinct, finite, non-constant triples.
constexpr std::array<FloatTestVector, 3> kFloatVectors = {{
    {6.0, 2.0},
    {10.0, 4.0},
    {15.0, 3.0},
}};

void encodeU64LE(uint64_t v, std::byte out[8]) noexcept {
  for (unsigned i = 0; i < 8; ++i) {
    out[i] = static_cast<std::byte>((v >> (i * 8)) & 0xffu);
  }
}

uint64_t decodeU64LE(const std::byte in[8]) noexcept {
  uint64_t v = 0;
  for (unsigned i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(std::to_integer<uint8_t>(in[i])) << (i * 8);
  }
  return v;
}

bool matchAll3(const std::array<uint64_t, 3>& y,
               uint64_t (*fn)(uint64_t, uint64_t), bool mask32) noexcept {
  for (std::size_t i = 0; i < 3; ++i) {
    uint64_t expected = fn(kVectors[i].a, kVectors[i].b);
    uint64_t actual = y[i];
    if (mask32) {
      expected &= 0xffffffffULL;
      actual &= 0xffffffffULL;
    }
    if (actual != expected) return false;
  }
  return true;
}

std::optional<VmEmuProbeResult> classifyOutputs(
    const std::array<uint64_t, 3>& y, bool mask32) {
  // A constant output across all 3 distinct input vectors (e.g. `{0, 0, 0}`
  // from reading unseeded scratch memory) must never match a binary/unary/move
  // operation; constant writes are handled separately by the caller.
  const uint64_t y0 = mask32 ? (y[0] & 0xffffffffULL) : y[0];
  const uint64_t y1 = mask32 ? (y[1] & 0xffffffffULL) : y[1];
  const uint64_t y2 = mask32 ? (y[2] & 0xffffffffULL) : y[2];
  if (y0 == y1 && y1 == y2) {
    return std::nullopt;
  }

  struct BinSpec {
    il::ExprOp op;
    const char* name;
    uint64_t (*fn)(uint64_t, uint64_t);
  };
  static constexpr std::array<BinSpec, 13> kBinOps = {{
      {il::ExprOp::Add, "add", [](uint64_t a, uint64_t b) { return a + b; }},
      {il::ExprOp::Sub, "sub", [](uint64_t a, uint64_t b) { return a - b; }},
      {il::ExprOp::Sub, "sub-rev", [](uint64_t a, uint64_t b) { return b - a; }},
      {il::ExprOp::Mul, "mul", [](uint64_t a, uint64_t b) { return a * b; }},
      {il::ExprOp::Xor, "xor", [](uint64_t a, uint64_t b) { return a ^ b; }},
      {il::ExprOp::And, "and", [](uint64_t a, uint64_t b) { return a & b; }},
      {il::ExprOp::Or, "or", [](uint64_t a, uint64_t b) { return a | b; }},
      {il::ExprOp::Shl, "shl",
       [](uint64_t a, uint64_t b) { return a << (b & 63u); }},
      {il::ExprOp::Shl, "shl-rev",
       [](uint64_t a, uint64_t b) { return b << (a & 63u); }},
      {il::ExprOp::ShrU, "shr",
       [](uint64_t a, uint64_t b) { return a >> (b & 63u); }},
      {il::ExprOp::ShrU, "shr-rev",
       [](uint64_t a, uint64_t b) { return b >> (a & 63u); }},
      {il::ExprOp::DivU, "divu",
       [](uint64_t a, uint64_t b) { return b ? a / b : 0ULL; }},
      {il::ExprOp::DivU, "divu-rev",
       [](uint64_t a, uint64_t b) { return a ? b / a : 0ULL; }},
  }};

  for (const BinSpec& bs : kBinOps) {
    if (matchAll3(y, bs.fn, mask32)) {
      VmEmuProbeResult r;
      r.recognized = true;
      r.kind = VmEmuOpKind::RegBinOp;
      r.exprOp = bs.op;
      r.confidence = mask32 ? 90 : 94;
      r.detail = std::format("emulated 3/3 match: {} ({}-bit)", bs.name,
                             mask32 ? 32 : 64);
      return r;
    }
  }

  // RegMove (either srcA or srcB copied directly).
  if (matchAll3(y, [](uint64_t a, uint64_t) { return a; }, mask32) ||
      matchAll3(y, [](uint64_t, uint64_t b) { return b; }, mask32)) {
    VmEmuProbeResult r;
    r.recognized = true;
    r.kind = VmEmuOpKind::RegMove;
    r.exprOp = il::ExprOp::Const;
    r.confidence = mask32 ? 88 : 92;
    r.detail = std::format("emulated 3/3 match: reg-move ({}-bit)",
                           mask32 ? 32 : 64);
    return r;
  }

  // Unary operations on either operand.
  if (matchAll3(y, [](uint64_t a, uint64_t) { return static_cast<uint64_t>(-static_cast<int64_t>(a)); }, mask32) ||
      matchAll3(y, [](uint64_t, uint64_t b) { return static_cast<uint64_t>(-static_cast<int64_t>(b)); }, mask32)) {
    VmEmuProbeResult r;
    r.recognized = true;
    r.kind = VmEmuOpKind::RegUnaryOp;
    r.exprOp = il::ExprOp::Neg;
    r.confidence = 90;
    r.detail = "emulated 3/3 match: neg";
    return r;
  }
  if (matchAll3(y, [](uint64_t a, uint64_t) { return ~a; }, mask32) ||
      matchAll3(y, [](uint64_t, uint64_t b) { return ~b; }, mask32)) {
    VmEmuProbeResult r;
    r.recognized = true;
    r.kind = VmEmuOpKind::RegUnaryOp;
    r.exprOp = il::ExprOp::Not;
    r.confidence = 90;
    r.detail = "emulated 3/3 match: not";
    return r;
  }

  return std::nullopt;
}

std::optional<VmEmuProbeResult> classifyFloatOutputs(
    const std::array<uint64_t, 3>& rawY,
    const std::array<FloatTestVector, 3>& vecs,
    const char* suffix) {
  std::array<double, 3> y{};
  for (std::size_t i = 0; i < 3; ++i) {
    y[i] = std::bit_cast<double>(rawY[i]);
    if (!std::isfinite(y[i])) {
      return std::nullopt;
    }
  }
  if (y[0] == y[1] && y[1] == y[2]) {
    return std::nullopt;
  }

  auto approxEq = [](double actual, double expected) noexcept {
    const double diff = std::abs(actual - expected);
    const double scale = std::max(1.0, std::abs(expected));
    return diff <= 1e-9 * scale;
  };

  struct FBinSpec {
    il::ExprOp op;
    const char* name;
    double (*fn)(double, double);
  };
  static constexpr std::array<FBinSpec, 6> kFBinOps = {{
      {il::ExprOp::FAdd, "fadd", [](double a, double b) { return a + b; }},
      {il::ExprOp::FSub, "fsub", [](double a, double b) { return a - b; }},
      {il::ExprOp::FSub, "fsub-rev", [](double a, double b) { return b - a; }},
      {il::ExprOp::FMul, "fmul", [](double a, double b) { return a * b; }},
      {il::ExprOp::FDiv, "fdiv", [](double a, double b) { return a / b; }},
      {il::ExprOp::FDiv, "fdiv-rev", [](double a, double b) { return b / a; }},
  }};

  for (const FBinSpec& bs : kFBinOps) {
    bool ok = true;
    for (std::size_t i = 0; i < 3; ++i) {
      if (!approxEq(y[i], bs.fn(vecs[i].a, vecs[i].b))) {
        ok = false;
        break;
      }
    }
    if (ok) {
      VmEmuProbeResult r;
      r.recognized = true;
      r.kind = VmEmuOpKind::RegBinOp;
      r.exprOp = bs.op;
      r.confidence = 94;
      r.detail = std::format("emulated 3/3 match: {} ({})", bs.name, suffix);
      return r;
    }
  }

  // Float unary negation.
  auto matchFNeg = [&](bool useB) {
    for (std::size_t i = 0; i < 3; ++i) {
      const double expected = -(useB ? vecs[i].b : vecs[i].a);
      if (!approxEq(y[i], expected)) return false;
    }
    return true;
  };
  if (matchFNeg(false) || matchFNeg(true)) {
    VmEmuProbeResult r;
    r.recognized = true;
    r.kind = VmEmuOpKind::RegUnaryOp;
    r.exprOp = il::ExprOp::FNeg;
    r.confidence = 90;
    r.detail = std::format("emulated 3/3 match: fneg ({})", suffix);
    return r;
  }

  return std::nullopt;
}

uint64_t buildSyntheticInsnWord(const VmEmuProbeSpec& spec,
                                std::span<const uint64_t> fieldValues) noexcept {
  uint64_t word = spec.insnWordBase;
  const std::size_t count = std::min(spec.operandFields.size(), fieldValues.size());
  for (std::size_t i = 0; i < count; ++i) {
    const VmEmuBitfield& bf = spec.operandFields[i];
    word &= ~(bf.mask << bf.shift);
    word |= (fieldValues[i] & bf.mask) << bf.shift;
  }
  return word;
}

}  // namespace

Result<VmEmuProbeResult> probeVmHandlerEmulated(
    const binary::BinaryImage& image, const spec::SpecEngine& engine,
    uint64_t handlerVa, const VmEmuProbeSpec& spec) {
  if (!image.isExecutable(handlerVa)) {
    return err(DiagCode::UnmappedAddress,
               std::format("handler 0x{:x} is not executable", handlerVa));
  }
  const uint64_t slotScale = spec.regSlotScale == 0 ? 8 : spec.regSlotScale;
  if (slotScale < 4 || slotScale > 256) {
    return err(DiagCode::OutOfRange, "invalid regSlotScale for VM probe");
  }

  // Pick high scratch addresses that never overlap the loaded image.
  const uint64_t highFloor =
      std::max<uint64_t>(0x7ffe00000000ULL,
                         (image.memory().highestAddress() + 0x1000000ULL) &
                             ~0xfffffULL);
  const uint64_t kStackBase = highFloor;
  const uint64_t kStackSize = 0x100000ULL;
  const uint64_t kCtxBase = kStackBase + kStackSize + 0x10000ULL;
  const uint64_t kCtxSize =
      std::max<uint64_t>(0x8000ULL, (spec.ctxSize + 0xfffULL) & ~0xfffULL);
  const uint64_t kRegFileBase = kCtxBase + kCtxSize + 0x10000ULL;
  constexpr uint64_t kRegSlots = 32;
  const uint64_t kRegFileSize =
      ((kRegSlots * slotScale) + 0xfffULL) & ~0xfffULL;
  const uint64_t kVpcBufBase = kRegFileBase + kRegFileSize + 0x10000ULL;
  constexpr uint64_t kVpcBufSize = 0x2000ULL;
  const uint64_t kDirectTableBase = kVpcBufBase + kVpcBufSize + 0x10000ULL;
  constexpr uint64_t kDirectTableSize = 0x2000ULL;
  const uint64_t kAuxBufBase = kDirectTableBase + kDirectTableSize + 0x10000ULL;
  constexpr uint64_t kAuxBufStride = 0x1000ULL;
  const std::size_t auxCount =
      std::min<std::size_t>(spec.extraCtxPointerOffsets.size(), 128);

  // Reuse caller-supplied emulator or create a single instance for all vectors.
  std::unique_ptr<IEmulator> ownedEmu;
  IEmulator* emu = spec.reusableEmulator;
  if (emu == nullptr) {
    XDEC_TRY(auto created, createEmulator(spec.backendName, engine));
    ownedEmu = std::move(created);
    emu = ownedEmu.get();
    XDEC_TRY_VOID(emu->seedImage(image));
  }
  auto ensureMapped = [&](uint64_t addr, uint64_t size,
                          MemoryPermission perms) -> Result<void> {
    if (size == 0) return ok();
    std::byte probeByte{};
    if (emu->readMem(addr, std::span<std::byte>{&probeByte, 1}) &&
        emu->readMem(addr + size - 1, std::span<std::byte>{&probeByte, 1})) {
      return ok();
    }
    return emu->map(addr, size, perms);
  };
  XDEC_TRY_VOID(ensureMapped(kStackBase, kStackSize,
                             MemoryPermission::Read | MemoryPermission::Write));
  XDEC_TRY_VOID(ensureMapped(kCtxBase, kCtxSize,
                             MemoryPermission::Read | MemoryPermission::Write));
  XDEC_TRY_VOID(ensureMapped(kRegFileBase, kRegFileSize,
                             MemoryPermission::Read | MemoryPermission::Write));
  XDEC_TRY_VOID(ensureMapped(kVpcBufBase, kVpcBufSize,
                             MemoryPermission::Read | MemoryPermission::Write));
  XDEC_TRY_VOID(ensureMapped(kDirectTableBase, kDirectTableSize,
                             MemoryPermission::Read | MemoryPermission::Write));
  for (std::size_t i = 0; i < auxCount; ++i) {
    XDEC_TRY_VOID(ensureMapped(
        kAuxBufBase + i * kAuxBufStride, kAuxBufStride,
        MemoryPermission::Read | MemoryPermission::Write));
  }

  auto resetScratchAndDirty = [&]() {
    // Roll back any writes to the loaded image and zero out touched scratch bytes.
    for (const MemoryRange& d : emu->dirtyRanges()) {
      if (d.size == 0 || d.size > 0x200000) continue;
      if (image.isMapped(d.address)) {
        std::vector<std::byte> orig(static_cast<std::size_t>(d.size));
        if (image.read(d.address, orig)) {
          (void)emu->writeMem(d.address, orig);
        }
      } else {
        std::vector<std::byte> zeros(static_cast<std::size_t>(d.size), std::byte{0});
        (void)emu->writeMem(d.address, zeros);
      }
    }
    // Reset architectural GPRs and scalar FP regs so previous runs never leak state.
    for (unsigned r = 0; r <= 30; ++r) {
      (void)emu->writeReg("x" + std::to_string(r), 0);
    }
    for (unsigned r = 0; r <= 31; ++r) {
      (void)emu->writeReg("d" + std::to_string(r), 0);
    }
    (void)emu->writeReg("nzcv", 0);
    emu->clearDirty();
  };

  // Candidate tag bytes to try (at least one pass with no tag or tag=0).
  std::vector<std::optional<uint8_t>> tagPasses;
  if (spec.slotTagOffset.has_value() && !spec.slotTagCandidates.empty()) {
    for (uint8_t t : spec.slotTagCandidates) {
      tagPasses.push_back(t);
    }
  } else {
    tagPasses.push_back(std::nullopt);
  }

  // Try role assignments for the synthetic slots (1, 2, 3):
  // Pass 0: slot 1 = dst (sentinel), slot 2 = a, slot 3 = b
  // Pass 1: slot 3 = dst (sentinel), slot 1 = a, slot 2 = b (covers reversed encodings)
  struct RoleLayout {
    uint64_t dstSlot;
    uint64_t srcASlot;
    uint64_t srcBSlot;
  };
  constexpr std::array<RoleLayout, 3> kLayouts = {{
      {1, 2, 3},
      {1, 3, 2},
      {3, 1, 2},
  }};
  const std::size_t layoutCount = spec.operandFields.size() >= 2 ? 3 : 1;

  struct ProbePass {
    bool isFloat;
    bool seedAuxConstPool;
  };
  std::vector<ProbePass> passes;
  passes.push_back({false, false});
  if (auxCount > 0) {
    passes.push_back({false, true});
  }
  passes.push_back({true, false});
  if (auxCount > 0) {
    passes.push_back({true, true});
  }

  const std::array<FloatTestVector, 3> intAsFloatVecs = {{
      {static_cast<double>(kVectors[0].a), static_cast<double>(kVectors[0].b)},
      {static_cast<double>(kVectors[1].a), static_cast<double>(kVectors[1].b)},
      {static_cast<double>(kVectors[2].a), static_cast<double>(kVectors[2].b)},
  }};

  VmEmuProbeResult best;
  uint64_t totalInsns = 0;

  for (const ProbePass& pass : passes) {
    const std::size_t passLayouts =
        pass.seedAuxConstPool ? std::min<std::size_t>(layoutCount, 2) : layoutCount;
    for (const auto& tagOpt : tagPasses) {
      for (std::size_t li = 0; li < passLayouts; ++li) {
        const RoleLayout& layout = kLayouts[li];
        std::array<uint64_t, 3> dstOutputs{};
        bool allRan = true;

        for (std::size_t vi = 0; vi < kVectors.size(); ++vi) {
          resetScratchAndDirty();

          const uint64_t vecA =
              pass.isFloat ? std::bit_cast<uint64_t>(kFloatVectors[vi].a)
                           : kVectors[vi].a;
          const uint64_t vecB =
              pass.isFloat ? std::bit_cast<uint64_t>(kFloatVectors[vi].b)
                           : kVectors[vi].b;

          const uint64_t spVal =
              (spec.ctxBaseRegName == "sp") ? kCtxBase : (kStackBase + kStackSize - 0x100);
          XDEC_TRY_VOID(emu->writeReg("sp", spVal));
          XDEC_TRY_VOID(emu->writeReg("x30", kReturnSentinel));
          XDEC_TRY_VOID(emu->writeReg("x29", spVal));
          if (!spec.ctxBaseRegName.empty() && spec.ctxBaseRegName != "sp") {
            XDEC_TRY_VOID(emu->writeReg(spec.ctxBaseRegName, kCtxBase));
          }

          uint64_t effectiveRegFileBase = kRegFileBase;
          if (spec.regFileMode == VmEmuRegFileMode::IndirectFromCtx) {
            std::byte ptrBytes[8];
            encodeU64LE(kRegFileBase, ptrBytes);
            XDEC_TRY_VOID(emu->writeMem(
                static_cast<uint64_t>(static_cast<int64_t>(kCtxBase) + spec.regFileOffset),
                ptrBytes));
          } else if (spec.regFileMode == VmEmuRegFileMode::DirectRegister &&
                     !spec.regFileRegName.empty()) {
            XDEC_TRY_VOID(emu->writeReg(spec.regFileRegName, kRegFileBase));
          } else if (spec.regFileMode == VmEmuRegFileMode::InlineInCtx) {
            effectiveRegFileBase = static_cast<uint64_t>(
                static_cast<int64_t>(kCtxBase) + spec.regFileOffset);
          }

          if (spec.vpcOffset.has_value()) {
            std::byte vpcPtr[8];
            encodeU64LE(kVpcBufBase + 0x100, vpcPtr);
            XDEC_TRY_VOID(emu->writeMem(
                static_cast<uint64_t>(static_cast<int64_t>(kCtxBase) + *spec.vpcOffset),
                vpcPtr));
          }

          // Direct-threaded bytecode mode: seed vPC register, polymorphic
          // operand byte offsets in the bytecode buffer, and a sentinel
          // handler dispatch table so tail `br handler` terminates cleanly.
          if (!spec.directVpcRegName.empty()) {
            const uint64_t bcBase = kVpcBufBase + 0x100;
            XDEC_TRY_VOID(emu->writeReg(spec.directVpcRegName, bcBase));
            auto writeBcField = [&](std::optional<int64_t> offOpt, uint64_t val,
                                    uint32_t widthBytes) -> Result<void> {
              if (!offOpt.has_value() || *offOpt < 0 ||
                  static_cast<uint64_t>(*offOpt) + widthBytes > 0x400) {
                return ok();
              }
              std::byte raw[8];
              encodeU64LE(val, raw);
              return emu->writeMem(bcBase + static_cast<uint64_t>(*offOpt),
                                   std::span<const std::byte>{raw, widthBytes});
            };
            const uint32_t idxW =
                (spec.directRegIdxBytes >= 1 && spec.directRegIdxBytes <= 8)
                    ? spec.directRegIdxBytes
                    : 1U;
            const uint32_t immW =
                (spec.directImmBytes >= 1 && spec.directImmBytes <= 8)
                    ? spec.directImmBytes
                    : 8U;
            XDEC_TRY_VOID(writeBcField(spec.directDstIdxOff, layout.dstSlot, idxW));
            XDEC_TRY_VOID(writeBcField(spec.directSrc1IdxOff, layout.srcASlot, idxW));
            XDEC_TRY_VOID(writeBcField(spec.directSrc2IdxOff, layout.srcBSlot, idxW));
            XDEC_TRY_VOID(writeBcField(spec.directImmOff, vecB, immW));
            if (!spec.directTableRegName.empty()) {
              std::byte sentinelBytes[8];
              encodeU64LE(kReturnSentinel, sentinelBytes);
              for (uint64_t s = 0; s < 16; ++s) {
                XDEC_TRY_VOID(emu->writeMem(kDirectTableBase + s * 8, sentinelBytes));
              }
              XDEC_TRY_VOID(emu->writeReg(spec.directTableRegName, kDirectTableBase));
            }
          }

          auto writeTaggedSlot = [&](uint64_t baseAddr, uint64_t slotIdx,
                                     uint64_t val) -> Result<void> {
            const uint64_t slotAddr = baseAddr + slotIdx * slotScale;
            std::byte vBytes[8];
            encodeU64LE(val, vBytes);
            XDEC_TRY_VOID(emu->writeMem(slotAddr + spec.regSlotValueOffset, vBytes));
            if (tagOpt.has_value() && spec.slotTagOffset.has_value() &&
                *spec.slotTagOffset < slotScale) {
              std::byte tagByte = static_cast<std::byte>(*tagOpt);
              XDEC_TRY_VOID(emu->writeMem(slotAddr + *spec.slotTagOffset,
                                          std::span<const std::byte>{&tagByte, 1}));
            }
            return ok();
          };

          for (std::size_t ai = 0; ai < auxCount; ++ai) {
            const int64_t off = spec.extraCtxPointerOffsets[ai];
            if (off < 0 || static_cast<uint64_t>(off) + 8 > kCtxSize) continue;
            if (spec.regFileMode == VmEmuRegFileMode::IndirectFromCtx &&
                off == spec.regFileOffset) continue;
            if (spec.vpcOffset.has_value() && off == *spec.vpcOffset) continue;
            if (spec.insnWordOffset.has_value() && off == *spec.insnWordOffset) continue;
            const uint64_t auxBase = kAuxBufBase + ai * kAuxBufStride + 0x100;
            std::byte auxPtr[8];
            encodeU64LE(auxBase, auxPtr);
            XDEC_TRY_VOID(emu->writeMem(
                static_cast<uint64_t>(static_cast<int64_t>(kCtxBase) + off),
                auxPtr));
            // Seed a valid 2nd-level RW target at `*(auxBase)` so dynamic-alloca
            // local pointer slots (`*(*(ctx + off))`) never dereference NULL/0x0.
            const uint64_t auxLevel2 = auxBase + 0x400;
            std::byte l2Ptr[8];
            encodeU64LE(auxLevel2, l2Ptr);
            XDEC_TRY_VOID(emu->writeMem(auxBase, l2Ptr));
            if (pass.seedAuxConstPool) {
              // Seed candidate constant-pool entries (slots 1..3) at both
              // direct (`*(ctx+off)`) and 2nd-level (`*(*(ctx+off))`) bases
              // so `R[A] = R[B] op ConstPool[C]` handlers execute their fast path.
              for (uint64_t cSlot = 1; cSlot <= 3; ++cSlot) {
                XDEC_TRY_VOID(writeTaggedSlot(auxBase, cSlot, vecB));
                XDEC_TRY_VOID(writeTaggedSlot(auxLevel2, cSlot, vecB));
              }
            }
          }

          // Populate synthetic instruction word if the VM reads operands from one.
          if (spec.insnWordOffset.has_value()) {
            const std::array<uint64_t, 3> fvals = {1, 2, 3};
            const uint64_t word = buildSyntheticInsnWord(spec, fvals);
            std::byte wBytes[8];
            encodeU64LE(word, wBytes);
            // Write 4 bytes for 32-bit VM instruction word.
            XDEC_TRY_VOID(emu->writeMem(
                static_cast<uint64_t>(static_cast<int64_t>(kCtxBase) + *spec.insnWordOffset),
                std::span<const std::byte>{wBytes, 4}));
          }

          XDEC_TRY_VOID(writeTaggedSlot(effectiveRegFileBase, layout.dstSlot, kSentinel));
          XDEC_TRY_VOID(writeTaggedSlot(effectiveRegFileBase, layout.srcASlot, vecA));
          XDEC_TRY_VOID(writeTaggedSlot(effectiveRegFileBase, layout.srcBSlot, vecB));

          emu->clearDirty();
          emu->setPc(handlerVa);

          EmulatorRunConfig runCfg;
          runCfg.maxInstructions = spec.maxInstructions;
          runCfg.stopAddresses = spec.stopAddresses;
          runCfg.stopAddresses.insert(kReturnSentinel);
          runCfg.stopOnCall = spec.stopOnCall;
          runCfg.followInImageCalls = !spec.stopOnCall;
          runCfg.sharedBlockCache = spec.sharedBlockCache;

          const EmulatorRunResult rr = emu->run(runCfg);
          totalInsns += rr.instructions;
          if (best.detail.empty()) {
            best.detail = std::format("last stop={} pc=0x{:x} ({})",
                                      toString(rr.stop), rr.pc, rr.detail);
          }

          std::byte outBytes[8]{};
          const uint64_t dstAddr =
              effectiveRegFileBase + layout.dstSlot * slotScale +
              spec.regSlotValueOffset;
          if (auto r = emu->readMem(dstAddr, outBytes); !r) {
            allRan = false;
            break;
          }
          dstOutputs[vi] = decodeU64LE(outBytes);
          // Fast bailout: if vector 0 faulted without touching dst, skip vectors 1..2.
          if (vi == 0 && rr.stop == EmulatorStop::Fault &&
              dstOutputs[0] == kSentinel) {
            allRan = false;
            break;
          }
        }

        if (!allRan) continue;

        // Ignore if destination slot was untouched across all 3 runs.
        if (dstOutputs[0] == kSentinel && dstOutputs[1] == kSentinel &&
            dstOutputs[2] == kSentinel) {
          continue;
        }

        const char* poolSuffix = pass.seedAuxConstPool ? "+constpool" : "";
        if (!pass.isFloat) {
          if (auto matched = classifyOutputs(dstOutputs, false); matched) {
            matched->instructionsExecuted = totalInsns;
            if (pass.seedAuxConstPool) matched->detail += " [constpool]";
            return *matched;
          }
          if (auto matched = classifyOutputs(dstOutputs, true); matched) {
            matched->instructionsExecuted = totalInsns;
            if (pass.seedAuxConstPool) matched->detail += " [constpool]";
            return *matched;
          }
          // Integer inputs producing an IEEE-754 double result (e.g. float div).
          if (auto matched = classifyFloatOutputs(
                  dstOutputs, intAsFloatVecs,
                  pass.seedAuxConstPool ? "int->f64, constpool" : "int->f64");
              matched) {
            matched->instructionsExecuted = totalInsns;
            return *matched;
          }
        } else {
          if (auto matched = classifyFloatOutputs(
                  dstOutputs, kFloatVectors,
                  pass.seedAuxConstPool ? "f64, constpool" : "f64");
              matched) {
            matched->instructionsExecuted = totalInsns;
            return *matched;
          }
        }

        // Constant write: dst changed from sentinel to the exact same plausible
        // constant across all 3 distinct input vectors (only from clean-aux int
        // pass; reject random 64-bit bit patterns such as unmapped/ELF-header reads).
        auto isPlausibleConst = [](uint64_t v) noexcept {
          if (v <= 0xffffULL || v >= 0xffffffff80000000ULL) return true;
          const double d = std::bit_cast<double>(v);
          return std::isfinite(d) && std::abs(d) >= 1e-6 && std::abs(d) <= 1e12;
        };
        if (!pass.isFloat && !pass.seedAuxConstPool &&
            dstOutputs[0] == dstOutputs[1] && dstOutputs[1] == dstOutputs[2] &&
            dstOutputs[0] != kSentinel && isPlausibleConst(dstOutputs[0]) &&
            !best.recognized) {
          best.recognized = true;
          best.kind = VmEmuOpKind::RegConst;
          best.exprOp = il::ExprOp::Const;
          best.constValue = dstOutputs[0];
          best.confidence = 82;
          best.instructionsExecuted = totalInsns;
          best.detail = std::format("emulated 3/3 constant write{}: 0x{:x}",
                                    poolSuffix, dstOutputs[0]);
        }
      }
    }
  }

  best.instructionsExecuted = totalInsns;
  return best;
}

}  // namespace xdec::exec
