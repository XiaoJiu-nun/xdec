#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "spec/spec_test_support.h"
#include "xdec/binary/image.h"
#include "xdec/exec/emulator.h"
#include "xdec/exec/image_emu.h"
#include "xdec/exec/vm_emu_probe.h"
#include "xdec/spec/engine.h"

namespace {

const xdec::spec::SpecEngine& arm64Engine() {
  static const std::unique_ptr<xdec::spec::SpecEngine> instance = [] {
    auto loaded =
        xdec::spec::loadSpecFile(xdec::spec::testing::arm64SpecPath());
    REQUIRE(loaded);
    return std::move(*loaded);
  }();
  return *instance;
}

std::vector<std::byte> encodeWords(std::initializer_list<uint32_t> words) {
  std::vector<std::byte> bytes;
  bytes.reserve(words.size() * 4);
  for (uint32_t w : words) {
    bytes.push_back(static_cast<std::byte>(w & 0xffu));
    bytes.push_back(static_cast<std::byte>((w >> 8) & 0xffu));
    bytes.push_back(static_cast<std::byte>((w >> 16) & 0xffu));
    bytes.push_back(static_cast<std::byte>((w >> 24) & 0xffu));
  }
  return bytes;
}

std::unique_ptr<xdec::binary::BinaryImage> makeSyntheticArm64Image(
    uint64_t codeVa, const std::vector<std::byte>& codeBytes,
    uint64_t dataVa, const std::vector<std::byte>& dataBytes) {
  xdec::binary::ImageContents contents;
  contents.format = xdec::binary::BinaryFormat::Elf;
  contents.kind = xdec::binary::BinaryKind::SharedObject;
  contents.arch = xdec::Arch::AArch64;
  contents.endian = xdec::Endian::Little;
  contents.pointerBits = 64;

  const std::size_t codePart = contents.store.addPart(
      "code", xdec::binary::FileBuffer::fromBytes(codeBytes));
  const std::size_t dataPart = contents.store.addPart(
      "data", xdec::binary::FileBuffer::fromBytes(dataBytes));
  contents.memory.setBackingParts(contents.store.spans());

  xdec::binary::MemoryRegion codeReg;
  codeReg.va = codeVa;
  codeReg.size = codeBytes.size();
  codeReg.fileOffset = 0;
  codeReg.fileSize = codeBytes.size();
  codeReg.backingIndex = static_cast<uint32_t>(codePart);
  codeReg.permissions = xdec::binary::MemoryPermissions::Read |
                        xdec::binary::MemoryPermissions::Execute;
  codeReg.name = ".text";
  contents.memory.addRegion(codeReg);

  xdec::binary::MemoryRegion dataReg;
  dataReg.va = dataVa;
  dataReg.size = dataBytes.size();
  dataReg.fileOffset = 0;
  dataReg.fileSize = dataBytes.size();
  dataReg.backingIndex = static_cast<uint32_t>(dataPart);
  dataReg.permissions = xdec::binary::MemoryPermissions::Read |
                        xdec::binary::MemoryPermissions::Write;
  dataReg.name = ".data";
  contents.memory.addRegion(dataReg);

  REQUIRE(contents.memory.finalize());
  return std::make_unique<xdec::binary::BinaryImage>(std::move(contents));
}

}  // namespace

TEST_CASE("EmulatorRegistry creates built-in xdec backend and rejects unknown",
          "[exec][emulator]") {
  auto& reg = xdec::exec::EmulatorRegistry::instance();
  REQUIRE(reg.hasBackend("xdec"));

  auto emu = xdec::exec::createEmulator("auto", arm64Engine());
  REQUIRE(emu);
  CHECK((*emu)->backendName() == "xdec");

  auto bad = xdec::exec::createEmulator("nonexistent_backend_xyz", arm64Engine());
  CHECK_FALSE(bad);
}

TEST_CASE("BinaryImage overlay patches override bytes and mark immutability",
          "[binary][emulator]") {
  const auto code = encodeWords({0xd65f03c0u});  // ret
  std::vector<std::byte> data(64, std::byte{0x11});
  auto img = makeSyntheticArm64Image(0x1000, code, 0x2000, data);

  CHECK_FALSE(img->isImmutable(0x2000, 8));
  auto before = img->readUnsigned(0x2000, 4);
  REQUIRE(before);
  CHECK(*before == 0x11111111ULL);

  // Apply two overlapping patches; second must win on the overlap.
  xdec::binary::MemoryOverlayPatch p1;
  p1.va = 0x2000;
  p1.bytes = {std::byte{0xaa}, std::byte{0xbb}, std::byte{0xcc}, std::byte{0xdd}};
  p1.markImmutable = true;

  xdec::binary::MemoryOverlayPatch p2;
  p2.va = 0x2002;
  p2.bytes = {std::byte{0x33}, std::byte{0x44}};
  p2.markImmutable = true;

  img->applyOverlayPatches(std::array{p1, p2});

  auto after = img->readUnsigned(0x2000, 4);
  REQUIRE(after);
  CHECK(*after == 0x4433bbaaULL);
  CHECK(img->isImmutable(0x2000, 4));
  CHECK_FALSE(img->isImmutable(0x2000, 8));

  // Overlay on executable code must cause codeView() to fail so callers do not
  // silently decode stale pre-decryption bytes; read() must return new bytes.
  REQUIRE(img->codeView(0x1000, 4));
  xdec::binary::MemoryOverlayPatch codePatch;
  codePatch.va = 0x1000;
  codePatch.bytes = {std::byte{0x1f}, std::byte{0x20}, std::byte{0x03}, std::byte{0xd5}};
  img->applyOverlayPatches(std::array{codePatch});
  CHECK_FALSE(img->codeView(0x1000, 4));
  auto patchedWord = img->readUnsigned(0x1000, 4);
  REQUIRE(patchedWord);
  CHECK(*patchedWord == 0xd503201fULL);
}

TEST_CASE("XdecEmulator::run preserves pre-existing dirty ranges across runs",
          "[exec][emulator]") {
  const auto code = encodeWords({0xd65f03c0u});  // ret
  std::vector<std::byte> data(64, std::byte{0});
  auto img = makeSyntheticArm64Image(0x1000, code, 0x2000, data);

  auto emu = xdec::exec::createEmulator("xdec", arm64Engine());
  REQUIRE(emu);
  REQUIRE((*emu)->seedImage(*img));
  (*emu)->clearDirty();

  const std::array<std::byte, 4> marker = {
      std::byte{0xde}, std::byte{0xad}, std::byte{0xbe}, std::byte{0xef}};
  REQUIRE((*emu)->writeMem(0x2000, marker));
  (*emu)->setPc(0x1000);
  xdec::exec::EmulatorRunConfig cfg;
  cfg.maxInstructions = 16;
  const auto rr = (*emu)->run(cfg);
  CHECK(rr.stop == xdec::exec::EmulatorStop::Returned);
  bool foundMarker = false;
  for (const auto& r : rr.dirtyRanges) {
    if (r.address <= 0x2000 && r.address + r.size >= 0x2004) {
      foundMarker = true;
    }
  }
  CHECK(foundMarker);
}

TEST_CASE("emulateInitToOverlay decrypts .data string and ignores stack writes",
          "[exec][emulator]") {
  // Plaintext "XDEC\0" XORed with 0x5a -> {0x02, 0x1e, 0x1f, 0x19, 0x5a}
  std::vector<std::byte> data(0x100, std::byte{0});
  const uint8_t enc[5] = {'X' ^ 0x5a, 'D' ^ 0x5a, 'E' ^ 0x5a, 'C' ^ 0x5a, 0x00 ^ 0x5a};
  for (std::size_t i = 0; i < 5; ++i) {
    data[i] = static_cast<std::byte>(enc[i]);
  }

  // AArch64 routine at 0x1000:
  //   str xzr, [sp, #-16]!      ; write to scratch stack (must be filtered out)
  //   movz x0, #0x2000          ; data ptr
  //   movz w1, #5               ; loop count
  //   movz w2, #0x5a            ; xor key
  // loop (0x1010):
  //   ldrb w3, [x0]
  //   eor  w3, w3, w2
  //   strb w3, [x0], #1
  //   subs w1, w1, #1
  //   b.ne -16 (0x1010)
  //   add  sp, sp, #16
  //   ret
  const auto code = encodeWords({
      0xf81f0fffu,  // str  xzr, [sp, #-16]!
      0xd2840000u,  // movz x0, #0x2000
      0x528000a1u,  // movz w1, #5
      0x52800b42u,  // movz w2, #0x5a
      0x39400003u,  // ldrb w3, [x0]
      0x4a020063u,  // eor  w3, w3, w2
      0x38001403u,  // strb w3, [x0], #1
      0x71000421u,  // subs w1, w1, #1
      0x54ffff81u,  // b.ne -16
      0x910043ffu,  // add  sp, sp, #16
      0xd65f03c0u,  // ret
  });

  auto img = makeSyntheticArm64Image(0x1000, code, 0x2000, data);

  xdec::exec::InitEmulationOptions opts;
  opts.entryVa = 0x1000;
  opts.backendName = "xdec";
  opts.maxInstructions = 1000;

  auto res = xdec::exec::emulateInitToOverlay(*img, arm64Engine(), opts);
  REQUIRE(res);
  CHECK(res->run.stop == xdec::exec::EmulatorStop::Returned);
  CHECK(res->patchedBytes == 5);
  REQUIRE(res->patches.size() == 1);
  CHECK(res->patches[0].va == 0x2000);

  img->applyOverlayPatches(res->patches);
  auto str = img->readCString(0x2000);
  REQUIRE(str);
  CHECK(*str == "XDEC");
  CHECK(img->isImmutable(0x2000, 5));
}

TEST_CASE("probeVmHandlerEmulated punches through MBA-obfuscated VM Add handler",
          "[exec][emulator][vm-analysis]") {
  // VM layout:
  //   ctx = x19
  //   regFile = *(x19 + 0x10), slotScale = 8
  //   insnWord = *(uint32_t*)(x19 + 0x20): A=[7:0], B=[15:8], C=[23:16]
  //
  // Handler at 0x1000 computes RegFile[A] = (RegFile[B] ^ RegFile[C]) + 2*(RegFile[B] & RegFile[C])
  // (classic MBA identity for RegFile[B] + RegFile[C]):
  //   ldr  x0, [x19, #0x10]       ; x0 = regFile
  //   ldr  w1, [x19, #0x20]       ; w1 = insnWord
  //   and  w2, w1, #0xff          ; A
  //   ubfx w3, w1, #8, #8         ; B
  //   ubfx w4, w1, #16, #8        ; C
  //   ldr  x5, [x0, x3, lsl #3]   ; a = regFile[B]
  //   ldr  x6, [x0, x4, lsl #3]   ; b = regFile[C]
  //   eor  x7, x5, x6             ; x7 = a ^ b
  //   and  x8, x5, x6             ; x8 = a & b
  //   add  x9, x7, x8, lsl #1     ; x9 = (a ^ b) + 2*(a & b) == a + b
  //   str  x9, [x0, x2, lsl #3]   ; regFile[A] = x9
  //   ret
  const auto code = encodeWords({
      0xf9400a60u,  // ldr  x0, [x19, #0x10]
      0xb9402261u,  // ldr  w1, [x19, #0x20]
      0x12001c22u,  // and  w2, w1, #0xff
      0x53083c23u,  // ubfx w3, w1, #8, #8
      0x53105c24u,  // ubfx w4, w1, #16, #8
      0xf8637805u,  // ldr  x5, [x0, x3, lsl #3]
      0xf8647806u,  // ldr  x6, [x0, x4, lsl #3]
      0xca0600a7u,  // eor  x7, x5, x6
      0x8a0600a8u,  // and  x8, x5, x6
      0x8b0804e9u,  // add  x9, x7, x8, lsl #1
      0xf8227809u,  // str  x9, [x0, x2, lsl #3]
      0xd65f03c0u,  // ret
  });

  std::vector<std::byte> data(16, std::byte{0});
  auto img = makeSyntheticArm64Image(0x1000, code, 0x2000, data);

  xdec::exec::VmEmuProbeSpec spec;
  spec.backendName = "xdec";
  spec.ctxBaseRegName = "x19";
  spec.regFileMode = xdec::exec::VmEmuRegFileMode::IndirectFromCtx;
  spec.regFileOffset = 0x10;
  spec.regSlotScale = 8;
  spec.insnWordOffset = 0x20;
  spec.operandFields = {{0, 0xff}, {8, 0xff}, {16, 0xff}};

  auto res = xdec::exec::probeVmHandlerEmulated(*img, arm64Engine(), 0x1000, spec);
  REQUIRE(res);
  REQUIRE(res->recognized);
  CHECK(res->kind == xdec::exec::VmEmuOpKind::RegBinOp);
  CHECK(res->exprOp == xdec::il::ExprOp::Add);
  CHECK(res->confidence >= 90);
}

TEST_CASE("probeVmHandlerEmulated classifies RegMove and RegConst handlers",
          "[exec][emulator][vm-analysis]") {
  // Handler 1 at 0x1000: RegFile[A] = RegFile[B]
  const auto moveCode = encodeWords({
      0xf9400a60u,  // ldr  x0, [x19, #0x10]
      0xb9402261u,  // ldr  w1, [x19, #0x20]
      0x12001c22u,  // and  w2, w1, #0xff
      0x53083c23u,  // ubfx w3, w1, #8, #8
      0xf8637805u,  // ldr  x5, [x0, x3, lsl #3]
      0xf8227805u,  // str  x5, [x0, x2, lsl #3]
      0xd65f03c0u,  // ret
  });

  // Handler 2 at 0x1000: RegFile[A] = 0x1234
  const auto constCode = encodeWords({
      0xf9400a60u,  // ldr  x0, [x19, #0x10]
      0xb9402261u,  // ldr  w1, [x19, #0x20]
      0x12001c22u,  // and  w2, w1, #0xff
      0xd2824685u,  // movz x5, #0x1234
      0xf8227805u,  // str  x5, [x0, x2, lsl #3]
      0xd65f03c0u,  // ret
  });

  std::vector<std::byte> data(16, std::byte{0});
  xdec::exec::VmEmuProbeSpec spec;
  spec.backendName = "xdec";
  spec.ctxBaseRegName = "x19";
  spec.regFileMode = xdec::exec::VmEmuRegFileMode::IndirectFromCtx;
  spec.regFileOffset = 0x10;
  spec.regSlotScale = 8;
  spec.insnWordOffset = 0x20;
  spec.operandFields = {{0, 0xff}, {8, 0xff}, {16, 0xff}};

  {
    auto img = makeSyntheticArm64Image(0x1000, moveCode, 0x2000, data);
    auto res = xdec::exec::probeVmHandlerEmulated(*img, arm64Engine(), 0x1000, spec);
    REQUIRE(res);
    REQUIRE(res->recognized);
    CHECK(res->kind == xdec::exec::VmEmuOpKind::RegMove);
  }

  {
    auto img = makeSyntheticArm64Image(0x1000, constCode, 0x2000, data);
    auto res = xdec::exec::probeVmHandlerEmulated(*img, arm64Engine(), 0x1000, spec);
    REQUIRE(res);
    REQUIRE(res->recognized);
    CHECK(res->kind == xdec::exec::VmEmuOpKind::RegConst);
    CHECK(res->constValue == 0x1234ULL);
  }

  // Handler 3 at 0x1000: RegFile[A] = 0 (must never false-match shift/div binop)
  const auto zeroCode = encodeWords({
      0xf9400a60u,  // ldr  x0, [x19, #0x10]
      0xb9402261u,  // ldr  w1, [x19, #0x20]
      0x12001c22u,  // and  w2, w1, #0xff
      0xf822781fu,  // str  xzr, [x0, x2, lsl #3]
      0xd65f03c0u,  // ret
  });
  {
    auto img = makeSyntheticArm64Image(0x1000, zeroCode, 0x2000, data);
    auto res = xdec::exec::probeVmHandlerEmulated(*img, arm64Engine(), 0x1000, spec);
    REQUIRE(res);
    REQUIRE(res->recognized);
    CHECK(res->kind == xdec::exec::VmEmuOpKind::RegConst);
    CHECK(res->constValue == 0ULL);
  }
}

TEST_CASE("Optional Unicorn backend matches xdec on init decryption and MBA VM probe",
          "[exec][emulator][unicorn]") {
  auto probeUc = xdec::exec::createEmulator("unicorn", arm64Engine());
  if (!probeUc) {
    // Unicorn plugin not built in this configuration; skip cleanly.
    SUCCEED("unicorn_exec plugin not available");
    return;
  }
  CHECK((*probeUc)->backendName() == "unicorn");

  // 1. Verify init-time XOR decryption via Unicorn backend.
  std::vector<std::byte> data(0x100, std::byte{0});
  const uint8_t enc[5] = {'X' ^ 0x5a, 'D' ^ 0x5a, 'E' ^ 0x5a, 'C' ^ 0x5a, 0x00 ^ 0x5a};
  for (std::size_t i = 0; i < 5; ++i) {
    data[i] = static_cast<std::byte>(enc[i]);
  }
  const auto initCode = encodeWords({
      0xf81f0fffu,  // str  xzr, [sp, #-16]!
      0xd2840000u,  // movz x0, #0x2000
      0x528000a1u,  // movz w1, #5
      0x52800b42u,  // movz w2, #0x5a
      0x39400003u,  // ldrb w3, [x0]
      0x4a020063u,  // eor  w3, w3, w2
      0x38001403u,  // strb w3, [x0], #1
      0x71000421u,  // subs w1, w1, #1
      0x54ffff81u,  // b.ne -16
      0x910043ffu,  // add  sp, sp, #16
      0xd65f03c0u,  // ret
  });
  auto initImg = makeSyntheticArm64Image(0x1000, initCode, 0x2000, data);
  xdec::exec::InitEmulationOptions initOpts;
  initOpts.entryVa = 0x1000;
  initOpts.backendName = "unicorn";
  initOpts.maxInstructions = 1000;
  auto initRes = xdec::exec::emulateInitToOverlay(*initImg, arm64Engine(), initOpts);
  REQUIRE(initRes);
  CHECK(initRes->patchedBytes == 5);
  initImg->applyOverlayPatches(initRes->patches);
  auto decStr = initImg->readCString(0x2000);
  REQUIRE(decStr);
  CHECK(*decStr == "XDEC");

  // 2. Verify MBA-obfuscated Add VM handler probing via Unicorn backend.
  const auto mbaCode = encodeWords({
      0xf9400a60u,  // ldr  x0, [x19, #0x10]
      0xb9402261u,  // ldr  w1, [x19, #0x20]
      0x12001c22u,  // and  w2, w1, #0xff
      0x53083c23u,  // ubfx w3, w1, #8, #8
      0x53105c24u,  // ubfx w4, w1, #16, #8
      0xf8637805u,  // ldr  x5, [x0, x3, lsl #3]
      0xf8647806u,  // ldr  x6, [x0, x4, lsl #3]
      0xca0600a7u,  // eor  x7, x5, x6
      0x8a0600a8u,  // and  x8, x5, x6
      0x8b0804e9u,  // add  x9, x7, x8, lsl #1
      0xf8227809u,  // str  x9, [x0, x2, lsl #3]
      0xd65f03c0u,  // ret
  });
  auto mbaImg = makeSyntheticArm64Image(0x1000, mbaCode, 0x2000, std::vector<std::byte>(16));
  xdec::exec::VmEmuProbeSpec spec;
  spec.backendName = "unicorn";
  spec.ctxBaseRegName = "x19";
  spec.regFileMode = xdec::exec::VmEmuRegFileMode::IndirectFromCtx;
  spec.regFileOffset = 0x10;
  spec.regSlotScale = 8;
  spec.insnWordOffset = 0x20;
  spec.operandFields = {{0, 0xff}, {8, 0xff}, {16, 0xff}};
  auto probeRes = xdec::exec::probeVmHandlerEmulated(*mbaImg, arm64Engine(), 0x1000, spec);
  REQUIRE(probeRes);
  REQUIRE(probeRes->recognized);
  CHECK(probeRes->kind == xdec::exec::VmEmuOpKind::RegBinOp);
  CHECK(probeRes->exprOp == xdec::il::ExprOp::Add);
}

TEST_CASE("probeVmHandlerEmulated reuses a shared emulator across handlers without page overlap",
          "[exec][emulator]") {
  const auto addCode = encodeWords({
      0xf9400a60u,  // ldr  x0, [x19, #0x10]
      0xb9402261u,  // ldr  w1, [x19, #0x20]
      0x12001c22u,  // and  w2, w1, #0xff
      0x53083c23u,  // ubfx w3, w1, #8, #8
      0x53105c24u,  // ubfx w4, w1, #16, #8
      0xf8637805u,  // ldr  x5, [x0, x3, lsl #3]
      0xf8647806u,  // ldr  x6, [x0, x4, lsl #3]
      0x8b0600a7u,  // add  x7, x5, x6
      0xf8227807u,  // str  x7, [x0, x2, lsl #3]
      0xd65f03c0u,  // ret
  });
  auto img = makeSyntheticArm64Image(0x1000, addCode, 0x2000, std::vector<std::byte>(16));
  auto sharedEmu = xdec::exec::createEmulator("xdec", arm64Engine());
  REQUIRE(sharedEmu);
  REQUIRE((*sharedEmu)->seedImage(*img));

  xdec::exec::VmEmuProbeSpec spec;
  spec.backendName = "xdec";
  spec.ctxBaseRegName = "x19";
  spec.regFileMode = xdec::exec::VmEmuRegFileMode::IndirectFromCtx;
  spec.regFileOffset = 0x10;
  spec.regSlotScale = 8;
  spec.insnWordOffset = 0x20;
  spec.operandFields = {{0, 0xff}, {8, 0xff}, {16, 0xff}};
  spec.reusableEmulator = sharedEmu->get();
  spec.extraCtxPointerOffsets = {0x30};

  auto res1 = xdec::exec::probeVmHandlerEmulated(*img, arm64Engine(), 0x1000, spec);
  REQUIRE(res1);
  REQUIRE(res1->recognized);
  CHECK(res1->exprOp == xdec::il::ExprOp::Add);

  // Second call on the same reusableEmulator with additional aux buffers must
  // not fail with "guest mapping overlaps an existing page".
  spec.extraCtxPointerOffsets = {0x30, 0x38, 0x40};
  auto res2 = xdec::exec::probeVmHandlerEmulated(*img, arm64Engine(), 0x1000, spec);
  REQUIRE(res2);
  REQUIRE(res2->recognized);
  CHECK(res2->exprOp == xdec::il::ExprOp::Add);
}
