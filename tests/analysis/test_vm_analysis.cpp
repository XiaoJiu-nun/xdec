#include <array>
#include <cstring>

#include <catch2/catch_test_macros.hpp>

#include "xdec/analysis/path_state.h"
#include "xdec/analysis/vm_analysis.h"
#include "xdec/analysis/vm_discover.h"
#include "xdec/binary/image.h"
#include "xdec/il/function.h"
#include "xdec/il/register_file.h"

namespace {

using namespace xdec;

}  // namespace

TEST_CASE("analyzeVmDispatcher classifies indexed register-file VM and filters OLLVM spills",
          "[analysis][vm-analysis]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::RegId sp = rf.add("sp", 64, il::RegClass::StackPointer);
  const il::Type i64 = il::Type::integer(64);
  const il::Type i32 = il::Type::integer(32);

  il::Function fn(Arch::AArch64, rf, 0x1000);
  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId disp = fn.createBlock(0x1010);
  const il::BlockId armAdd = fn.createBlock(0x1020);
  const il::BlockId armAddTail = fn.createBlock(0x1030);
  const il::BlockId armCmpImm = fn.createBlock(0x1040);
  const il::BlockId armCast = fn.createBlock(0x1050);
  const il::BlockId armSpill = fn.createBlock(0x1060);
  const il::BlockId armMerge = fn.createBlock(0x1070);

  fn.setEntryBlock(entry);
  const il::ExprId ctx = fn.entryReg(x0);
  const il::ExprId spReg = fn.entryReg(sp);

  // Entry jumps to dispatcher.
  fn.appendBranch(entry, 0x1000, disp);

  // Dispatcher switches on state slot (x0 + 0x100) via IndirectBranch (>= 3 targets).
  const il::ValueId opIdx = fn.appendLoad(
      disp, 0x1010, i64, fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x100)));
  const il::ExprId jtAddr = fn.binary(
      il::ExprOp::Add, fn.constant(i64, 0x90000),
      fn.binary(il::ExprOp::Shl, fn.valueRef(opIdx), fn.constant(i64, 3)));
  const il::ValueId jtLoad = fn.appendLoad(disp, 0x1014, i64, jtAddr);
  const il::OpId brOp =
      fn.appendIndirectBranch(disp, 0x1018, fn.valueRef(jtLoad));
  const std::array<il::BlockId, 4> tgts{armAdd, armCmpImm, armCast, armSpill};
  fn.setTargets(brOp, tgts);

  // Shared merge jumping back to dispatcher.
  fn.appendBranch(armMerge, 0x1070, disp);

  // Arm 0 (multi-block + temp slot forwarding + indexed regfile *(ctx + 0x31b8) + (idx << 4)):
  const il::ExprId regFileSlot =
      fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31b8));
  const il::ValueId regBase1 = fn.appendLoad(armAdd, 0x1020, i64, regFileSlot);
  const il::ValueId insnWord = fn.appendLoad(
      armAdd, 0x1024, i32, fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31cc)));
  const il::ExprId idxDst = fn.binary(
      il::ExprOp::Shl,
      fn.cast(il::ExprOp::ZExt, i64,
              fn.binary(il::ExprOp::And, fn.valueRef(insnWord), fn.constant(i32, 0xff))),
      fn.constant(i64, 4));
  const il::ExprId dstPtr = fn.binary(il::ExprOp::Add, fn.valueRef(regBase1), idxDst);
  // Store computed dst pointer into temporary local stack slot on `sp`.
  const il::ExprId tmpPtrSlot =
      fn.binary(il::ExprOp::Add, spReg, fn.constant(i64, 0x200));
  fn.appendStore(armAdd, 0x1028, i64, tmpPtrSlot, dstPtr);
  fn.appendBranch(armAdd, 0x102c, armAddTail);

  // Arm 0 tail reads back dstPtr from tmpPtrSlot, loads two indexed regs, adds & stores.
  const il::ValueId reloadedDstPtr = fn.appendLoad(armAddTail, 0x1030, i64, tmpPtrSlot);
  const il::ValueId regBase2 = fn.appendLoad(armAddTail, 0x1034, i64, regFileSlot);
  const il::ExprId idxS1 = fn.binary(
      il::ExprOp::Shl,
      fn.cast(il::ExprOp::ZExt, i64,
              fn.binary(il::ExprOp::And,
                        fn.binary(il::ExprOp::ShrU, fn.valueRef(insnWord), fn.constant(i32, 8)),
                        fn.constant(i32, 0xff))),
      fn.constant(i64, 4));
  const il::ExprId idxS2 = fn.binary(
      il::ExprOp::Shl,
      fn.cast(il::ExprOp::ZExt, i64,
              fn.binary(il::ExprOp::And,
                        fn.binary(il::ExprOp::ShrU, fn.valueRef(insnWord), fn.constant(i32, 16)),
                        fn.constant(i32, 0xff))),
      fn.constant(i64, 4));
  const il::ValueId v1 = fn.appendLoad(
      armAddTail, 0x1038, i64, fn.binary(il::ExprOp::Add, fn.valueRef(regBase2), idxS1));
  const il::ValueId v2 = fn.appendLoad(
      armAddTail, 0x103c, i64, fn.binary(il::ExprOp::Add, fn.valueRef(regBase2), idxS2));
  const il::ExprId sumTrunc = fn.cast(
      il::ExprOp::ZExt, i64,
      fn.cast(il::ExprOp::Trunc, i32,
              fn.binary(il::ExprOp::Add, fn.valueRef(v1), fn.valueRef(v2))));
  fn.appendStore(armAddTail, 0x103e, i64, fn.valueRef(reloadedDstPtr), sumTrunc);
  fn.appendBranch(armAddTail, 0x103f, armMerge);

  // Arm 1: Indexed RegCmp with immediate (`reg[dst] = reg[src] < 0x10`).
  const il::ValueId regBase3 = fn.appendLoad(armCmpImm, 0x1040, i64, regFileSlot);
  const il::ExprId cDst = fn.binary(il::ExprOp::Add, fn.valueRef(regBase3), idxDst);
  const il::ExprId cSrc = fn.binary(il::ExprOp::Add, fn.valueRef(regBase3), idxS1);
  const il::ValueId cv = fn.appendLoad(armCmpImm, 0x1044, i64, cSrc);
  const il::ExprId cmpRes =
      fn.binary(il::ExprOp::CmpLtS, fn.valueRef(cv), fn.constant(i64, 0x10));
  fn.appendStore(armCmpImm, 0x1048, i64, cDst, fn.cast(il::ExprOp::ZExt, i64, cmpRes));
  fn.appendBranch(armCmpImm, 0x104c, armMerge);

  // Arm 2: RegCast (`reg[dst] = SExt(Trunc(reg[src]))`).
  const il::ValueId regBase4 = fn.appendLoad(armCast, 0x1050, i64, regFileSlot);
  const il::ExprId caDst = fn.binary(il::ExprOp::Add, fn.valueRef(regBase4), idxDst);
  const il::ExprId caSrc = fn.binary(il::ExprOp::Add, fn.valueRef(regBase4), idxS1);
  const il::ValueId cav = fn.appendLoad(armCast, 0x1054, i32, caSrc);
  fn.appendStore(armCast, 0x1058, i64, caDst,
                 fn.cast(il::ExprOp::SExt, i64, fn.valueRef(cav)));
  fn.appendBranch(armCast, 0x105c, armMerge);

  // Arm 3: Pure OLLVM spill self-copy + state-var write (`sp - 0x100` self copy & state update).
  const il::ExprId spillAddr =
      fn.binary(il::ExprOp::Add, spReg, fn.constant(i64, static_cast<uint64_t>(-0x100)));
  const il::ValueId spillLoad = fn.appendLoad(armSpill, 0x1060, i64, spillAddr);
  fn.appendStore(armSpill, 0x1064, i64, spillAddr, fn.valueRef(spillLoad));
  fn.appendStore(armSpill, 0x1068, i64,
                 fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x100)),
                 fn.constant(i64, 0x38bf2a0));
  fn.appendBranch(armSpill, 0x106c, armMerge);

  fn.rebuildEdges();

  const analysis::VmAnalysisResult res = analysis::analyzeVmDispatcher(fn);
  REQUIRE(res.entries.size() == 4);
  REQUIRE(res.profile.primaryRegFileBase.has_value());
  REQUIRE(res.profile.regSlotScale == 16);
  REQUIRE(res.profile.insnWordSlot.has_value());
  REQUIRE(res.profile.insnWordSlot->offset == 0x31cc);
  REQUIRE(res.entries[0].match.kind == analysis::VmHandlerKind::RegBinOp);
  REQUIRE(res.entries[0].match.aluOp == il::ExprOp::Add);
  REQUIRE(res.entries[0].match.sliceBlocks.size() == 2);
  REQUIRE(!res.entries[0].match.bitfields.empty());
  REQUIRE(!res.entries[0].match.effects.empty());
  REQUIRE(res.entries[1].match.kind == analysis::VmHandlerKind::RegCmp);
  REQUIRE(res.entries[1].match.aluOp == il::ExprOp::CmpLtS);
  REQUIRE(res.entries[2].match.kind == analysis::VmHandlerKind::RegCast);
  REQUIRE(res.entries[2].match.aluOp == il::ExprOp::SExt);
  // Arm 3 must NOT be falsely classified as RegMove or RegLoadConst!
  REQUIRE(res.entries[3].match.kind != analysis::VmHandlerKind::RegMove);
  REQUIRE(res.entries[3].match.kind != analysis::VmHandlerKind::RegLoadConst);
}

TEST_CASE("analyzeVmDispatcher handles multi-block Stack-VM and StackPushReg / VmCall / VmJump",
          "[analysis][vm-analysis]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);

  il::Function fn(Arch::AArch64, rf, 0x2000);
  const il::BlockId disp = fn.createBlock(0x2000);
  const il::BlockId bAdd0 = fn.createBlock(0x2010);
  const il::BlockId bAdd1 = fn.createBlock(0x2020);
  const il::BlockId bPushReg = fn.createBlock(0x2030);
  const il::BlockId bJump = fn.createBlock(0x2040);
  const il::BlockId bCall = fn.createBlock(0x2050);

  fn.setEntryBlock(disp);
  const il::ExprId ctx = fn.entryReg(x0);
  const il::ExprId spSlot = fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x10));
  const il::ExprId pcSlot = fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x18));

  const il::OpId brOp = fn.appendIndirectBranch(disp, 0x2000, ctx);
  const std::array<il::BlockId, 4> tgts{bAdd0, bPushReg, bJump, bCall};
  fn.setTargets(brOp, tgts);

  // Multi-block StackBinOp (vSP store in bAdd0, stack ALU store in bAdd1).
  const il::ValueId vsp0 = fn.appendLoad(bAdd0, 0x2010, i64, spSlot);
  fn.appendStore(bAdd0, 0x2014, i64, spSlot,
                 fn.binary(il::ExprOp::Sub, fn.valueRef(vsp0), fn.constant(i64, 4)));
  fn.appendBranch(bAdd0, 0x2018, bAdd1);

  const il::ExprId a8 = fn.binary(il::ExprOp::Sub, fn.valueRef(vsp0), fn.constant(i64, 8));
  const il::ExprId a4 = fn.binary(il::ExprOp::Sub, fn.valueRef(vsp0), fn.constant(i64, 4));
  const il::ValueId lhs = fn.appendLoad(bAdd1, 0x2020, i64, a8);
  const il::ValueId rhs = fn.appendLoad(bAdd1, 0x2024, i64, a4);
  fn.appendStore(bAdd1, 0x2028, i64, a8,
                 fn.binary(il::ExprOp::Mul, fn.valueRef(lhs), fn.valueRef(rhs)));
  fn.appendBranch(bAdd1, 0x202c, disp);

  // StackPushReg (4-byte stride).
  const il::ValueId vsp1 = fn.appendLoad(bPushReg, 0x2030, i64, spSlot);
  const il::ValueId regVal = fn.appendLoad(
      bPushReg, 0x2034, i64, fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x40)));
  fn.appendStore(bPushReg, 0x2038, i64, fn.valueRef(vsp1), fn.valueRef(regVal));
  fn.appendStore(bPushReg, 0x203c, i64, spSlot,
                 fn.binary(il::ExprOp::Add, fn.valueRef(vsp1), fn.constant(i64, 4)));
  fn.appendBranch(bPushReg, 0x203e, disp);

  // VmJump (updates vPC slot by constant/target).
  const il::ValueId vpc0 = fn.appendLoad(bJump, 0x2040, i64, pcSlot);
  fn.appendStore(bJump, 0x2044, i64, pcSlot,
                 fn.binary(il::ExprOp::Add, fn.valueRef(vpc0), fn.constant(i64, 0x1c)));
  fn.appendBranch(bJump, 0x2048, disp);

  // VmCall (with setup store before call — Call must still win over RegLoadConst).
  fn.appendStore(bCall, 0x2050, i64,
                 fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x50)),
                 fn.constant(i64, 0x42));
  fn.appendCall(bCall, 0x2054, fn.constant(i64, 0x7770), {});
  fn.appendBranch(bCall, 0x2058, disp);

  fn.rebuildEdges();

  const analysis::VmAnalysisResult res = analysis::analyzeVmDispatcher(fn);
  REQUIRE(res.entries.size() == 4);
  REQUIRE(res.profile.vspSlot.has_value());
  REQUIRE(res.profile.stackSlotStride == 4);
  REQUIRE(res.profile.vpcSlot.has_value());
  REQUIRE(res.entries[0].match.kind == analysis::VmHandlerKind::StackBinOp);
  REQUIRE(res.entries[0].match.aluOp == il::ExprOp::Mul);
  REQUIRE(res.entries[1].match.kind == analysis::VmHandlerKind::StackPushReg);
  REQUIRE(res.entries[2].match.kind == analysis::VmHandlerKind::VmJump);
  REQUIRE(res.entries[3].match.kind == analysis::VmHandlerKind::VmCall);
  REQUIRE(res.entries[3].match.bindings.consts.at("target") == 0x7770);
}

TEST_CASE("analyzeVmDispatcher folds MBA/identity ALU and filters bulk handoff spill banks",
          "[analysis][vm-analysis]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);

  il::Function fn(Arch::AArch64, rf, 0x3000);
  const il::BlockId disp = fn.createBlock(0x3000);
  const il::BlockId armMba = fn.createBlock(0x3010);
  const il::BlockId armIdMove = fn.createBlock(0x3020);
  const il::BlockId armHandoff = fn.createBlock(0x3030);
  fn.setEntryBlock(disp);

  const il::ExprId ctx = fn.entryReg(x0);
  const il::OpId brOp = fn.appendIndirectBranch(disp, 0x3000, ctx);
  const std::array<il::BlockId, 3> tgts{armMba, armIdMove, armHandoff};
  fn.setTargets(brOp, tgts);

  // Arm 0: MBA addition `(a ^ b) + ((a & b) << 1)` -> Add(a, b)
  const il::ValueId a = fn.appendLoad(
      armMba, 0x3010, i64, fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x10)));
  const il::ValueId b = fn.appendLoad(
      armMba, 0x3014, i64, fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x18)));
  const il::ExprId xorAB = fn.binary(il::ExprOp::Xor, fn.valueRef(a), fn.valueRef(b));
  const il::ExprId andAB2 = fn.binary(
      il::ExprOp::Shl, fn.binary(il::ExprOp::And, fn.valueRef(a), fn.valueRef(b)),
      fn.constant(i64, 1));
  fn.appendStore(armMba, 0x3018, i64,
                 fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x20)),
                 fn.binary(il::ExprOp::Add, xorAB, andAB2));
  fn.appendBranch(armMba, 0x301c, disp);

  // Arm 1: Identity obfuscated move `*(ctx + 0x20) = *(ctx + 0x10) ^ 0`
  const il::ValueId s = fn.appendLoad(
      armIdMove, 0x3020, i64, fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x10)));
  fn.appendStore(armIdMove, 0x3024, i64,
                 fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x20)),
                 fn.binary(il::ExprOp::Xor, fn.valueRef(s), fn.constant(i64, 0)));
  fn.appendBranch(armIdMove, 0x3028, disp);

  // Arm 2: OLLVM bulk handoff block copying 4 state/register save slots before dispatch
  for (int64_t k = 0; k < 4; ++k) {
    const il::ValueId saved = fn.appendLoad(
        armHandoff, static_cast<uint64_t>(0x3030 + k * 8), i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, static_cast<uint64_t>(0x500 + k * 8))));
    fn.appendStore(
        armHandoff, static_cast<uint64_t>(0x3034 + k * 8), i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, static_cast<uint64_t>(0x600 + k * 8))),
        fn.valueRef(saved));
  }
  fn.appendBranch(armHandoff, 0x3050, disp);

  fn.rebuildEdges();

  const analysis::VmAnalysisResult res = analysis::analyzeVmDispatcher(fn);
  REQUIRE(res.entries.size() == 3);
  REQUIRE(res.profile.handoffSpillSlots.size() == 4);
  REQUIRE(res.entries[0].match.kind == analysis::VmHandlerKind::RegBinOp);
  REQUIRE(res.entries[0].match.aluOp == il::ExprOp::Add);
  REQUIRE(res.entries[1].match.kind == analysis::VmHandlerKind::RegMove);
  REQUIRE(res.entries[2].match.kind == analysis::VmHandlerKind::DispatcherOverhead);
}

TEST_CASE("discoverVmCandidates detects intra-function handler tables and br-reg dispatchers",
          "[analysis][vm-discover]") {
  // Build a minimal AArch64 image in memory:
  //   0x10000..0x14000 : .text (r-x), prologue at 0x10000, 70 `br x8` insns + handler blocks
  //   0x20000..0x20200 : .data.rel.ro (r--), 8-entry pointer table at 0x20040 pointing into 0x10200..0x10580
  std::vector<std::byte> raw(0x5000, std::byte{0});
  auto put32 = [&](std::size_t off, uint32_t w) {
    std::memcpy(raw.data() + off, &w, 4);
  };
  auto put64 = [&](std::size_t off, uint64_t v) {
    std::memcpy(raw.data() + off, &v, 8);
  };
  // Function prologue at .text+0 (`0x10000`):
  //   stp x29, x30, [sp, #-16]! -> 0xa9bf7bfd
  //   sub sp, sp, #0x3000       -> 0xd1400fff? Wait: sub sp, sp, #3, lsl #12 -> 0xd1400fff
  put32(0x000, 0xa9bf7bfdU);
  put32(0x004, 0xd1400fffU);
  // Dense `br x8` instructions (0xd61f0100) in .text
  for (std::size_t k = 0; k < 70; ++k) {
    put32(0x100 + k * 4, 0xd61f0100U);
  }
  // 8 intra-function handler block pointers at .data.rel.ro+0x40 (`0x20040`)
  for (uint64_t k = 0; k < 8; ++k) {
    put64(0x4040 + k * 8, 0x10200ULL + k * 0x40ULL);
  }

  binary::ImageContents contents;
  contents.format = binary::BinaryFormat::Elf;
  contents.kind = binary::BinaryKind::SharedObject;
  contents.arch = Arch::AArch64;
  contents.endian = Endian::Little;
  contents.pointerBits = 64;

  const uint32_t fileIdx = static_cast<uint32_t>(
      contents.store.addPart("synthetic.so", binary::FileBuffer::fromBytes(raw)));
  binary::MemoryRegion textReg;
  textReg.va = 0x10000;
  textReg.size = 0x4000;
  textReg.fileSize = 0x4000;
  textReg.backingIndex = fileIdx;
  textReg.fileOffset = 0;
  textReg.permissions =
      binary::MemoryPermissions::Read | binary::MemoryPermissions::Execute;
  textReg.name = ".text";

  binary::MemoryRegion dataReg;
  dataReg.va = 0x20000;
  dataReg.size = 0x1000;
  dataReg.fileSize = 0x1000;
  dataReg.backingIndex = fileIdx;
  dataReg.fileOffset = 0x4000;
  dataReg.permissions = binary::MemoryPermissions::Read;
  dataReg.name = ".data.rel.ro";

  contents.memory.addRegion(std::move(textReg));
  contents.memory.addRegion(std::move(dataReg));
  contents.memory.setBackingParts(contents.store.spans());
  REQUIRE(static_cast<bool>(contents.memory.finalize()));

  binary::Section textSec;
  textSec.name = ".text";
  textSec.va = 0x10000;
  textSec.size = 0x4000;
  textSec.fileSize = 0x4000;
  textSec.permissions = textReg.permissions;
  textSec.allocated = true;
  textSec.programData = true;
  textSec.code = true;

  binary::Section roRelSec;
  roRelSec.name = ".data.rel.ro";
  roRelSec.va = 0x20000;
  roRelSec.size = 0x1000;
  roRelSec.fileSize = 0x1000;
  roRelSec.permissions = dataReg.permissions;
  roRelSec.allocated = true;
  roRelSec.programData = true;
  roRelSec.code = false;

  contents.sections = {textSec, roRelSec};
  binary::BinaryImage img(std::move(contents));

  const analysis::VmDiscoveryResult disc = analysis::discoverVmCandidates(img);
  REQUIRE(!disc.tables.empty());
  REQUIRE(disc.tables.front().tableVa == 0x20040);
  REQUIRE(disc.tables.front().count == 8);
  REQUIRE(disc.tables.front().looksIntraFunction);
  REQUIRE(disc.tables.front().suggestedDispatcherVa == 0x10000);
  REQUIRE(!disc.dispatchers.empty());
  REQUIRE(disc.dispatchers.front().va == 0x10000);
}

TEST_CASE("Semantic probe classifies deep obfuscated MBA and stack swap handlers",
          "[analysis][vm-analysis]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);
  const il::Type i32 = il::Type::integer(32);

  il::Function fn(Arch::AArch64, rf, 0x2000);
  const il::BlockId entry = fn.createBlock(0x2000);
  const il::BlockId disp = fn.createBlock(0x2010);
  const il::BlockId armDeepXor = fn.createBlock(0x2020);
  const il::BlockId armSwap = fn.createBlock(0x2040);
  const il::BlockId armPush = fn.createBlock(0x2060);
  const il::BlockId armRet = fn.createBlock(0x2080);

  fn.setEntryBlock(entry);
  const il::ExprId ctx = fn.entryReg(x0);
  const il::ExprId vspSlot = fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x20));
  const il::ExprId wordSlot = fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x40));

  fn.appendBranch(entry, 0x2000, disp);
  const il::ValueId stIdx =
      fn.appendLoad(disp, 0x2010, i64, fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x10)));
  const il::OpId dispBr =
      fn.appendIndirectBranch(disp, 0x2014, fn.valueRef(stIdx));
  const std::array<il::BlockId, 4> tgts = {armDeepXor, armSwap, armPush, armRet};
  fn.setTargets(dispBr, tgts);

  // Arm 0: Complex bit-split obfuscated XOR into indexed regfile:
  //   val = (a & ~b) | (~a & b)
  {
    const il::ExprId rfBase = fn.valueRef(fn.appendLoad(armDeepXor, 0x2020, i64, ctx));
    const il::ExprId insn = fn.valueRef(fn.appendLoad(armDeepXor, 0x2024, i32, wordSlot));
    const il::ExprId s1Idx = fn.binary(il::ExprOp::And,
                                       fn.binary(il::ExprOp::ShrU, insn, fn.constant(i32, 8)),
                                       fn.constant(i32, 0xf));
    const il::ExprId s2Idx = fn.binary(il::ExprOp::And,
                                       fn.binary(il::ExprOp::ShrU, insn, fn.constant(i32, 12)),
                                       fn.constant(i32, 0xf));
    const il::ExprId dIdx = fn.binary(il::ExprOp::And,
                                      fn.binary(il::ExprOp::ShrU, insn, fn.constant(i32, 16)),
                                      fn.constant(i32, 0xf));
    const il::ExprId a = fn.valueRef(fn.appendLoad(
        armDeepXor, 0x2028, i64,
        fn.binary(il::ExprOp::Add, rfBase,
                  fn.binary(il::ExprOp::Mul, fn.cast(il::ExprOp::ZExt, i64, s1Idx), fn.constant(i64, 8)))));
    const il::ExprId b = fn.valueRef(fn.appendLoad(
        armDeepXor, 0x202c, i64,
        fn.binary(il::ExprOp::Add, rfBase,
                  fn.binary(il::ExprOp::Mul, fn.cast(il::ExprOp::ZExt, i64, s2Idx), fn.constant(i64, 8)))));
    const il::ExprId obfXor = fn.binary(
        il::ExprOp::Or,
        fn.binary(il::ExprOp::And, a, fn.unary(il::ExprOp::Not, b)),
        fn.binary(il::ExprOp::And, fn.unary(il::ExprOp::Not, a), b));
    const il::ExprId dstAddr = fn.binary(
        il::ExprOp::Add, rfBase,
        fn.binary(il::ExprOp::Mul, fn.cast(il::ExprOp::ZExt, i64, dIdx), fn.constant(i64, 8)));
    fn.appendStore(armDeepXor, 0x2030, i64, dstAddr, obfXor);
    fn.appendBranch(armDeepXor, 0x2034, disp);
  }

  // Arm 1: Virtual stack swap on [vsp - 16] and [vsp - 8] without changing vsp.
  {
    const il::ExprId vsp = fn.valueRef(fn.appendLoad(armSwap, 0x2040, i64, vspSlot));
    const il::ExprId pA = fn.binary(il::ExprOp::Sub, vsp, fn.constant(i64, 16));
    const il::ExprId pB = fn.binary(il::ExprOp::Sub, vsp, fn.constant(i64, 8));
    const il::ExprId vA = fn.valueRef(fn.appendLoad(armSwap, 0x2044, i64, pA));
    const il::ExprId vB = fn.valueRef(fn.appendLoad(armSwap, 0x2048, i64, pB));
    fn.appendStore(armSwap, 0x204c, i64, pA, vB);
    fn.appendStore(armSwap, 0x2050, i64, pB, vA);
    fn.appendBranch(armSwap, 0x2054, disp);
  }

  // Arm 2: Push constant + increment vsp so inferVmContextProfile identifies vspSlot.
  {
    const il::ExprId vsp = fn.valueRef(fn.appendLoad(armPush, 0x2060, i64, vspSlot));
    fn.appendStore(armPush, 0x2064, i64, vsp, fn.constant(i64, 0x42));
    fn.appendStore(armPush, 0x2068, i64, vspSlot,
                   fn.binary(il::ExprOp::Add, vsp, fn.constant(i64, 8)));
    fn.appendBranch(armPush, 0x206c, disp);
  }

  // Arm 3: Pop-like decrement so vspSlot gets both inc & dec votes.
  {
    const il::ExprId vsp = fn.valueRef(fn.appendLoad(armRet, 0x2080, i64, vspSlot));
    fn.appendStore(armRet, 0x2084, i64, vspSlot,
                   fn.binary(il::ExprOp::Sub, vsp, fn.constant(i64, 8)));
    fn.appendReturn(armRet, 0x2088);
  }

  fn.rebuildEdges();
  const analysis::VmAnalysisResult res = analysis::analyzeVmDispatcher(fn);
  REQUIRE(res.entries.size() == 4);
  REQUIRE(res.entries[0].match.kind == analysis::VmHandlerKind::RegBinOp);
  REQUIRE(res.entries[0].match.aluOp == il::ExprOp::Xor);
  REQUIRE(res.entries[1].match.kind == analysis::VmHandlerKind::StackSwap);
  REQUIRE(res.entries[2].match.kind == analysis::VmHandlerKind::StackPushConst);
}

TEST_CASE("Partitioned slot forwarding and PurePreserveCtx helper summary preserve context slots",
          "[analysis][vm-analysis]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);
  const il::Type i32 = il::Type::integer(32);

  // Build pure helper function at 0x9000: return arg0 + 1 with zero side effects.
  il::Function helperFn(Arch::AArch64, rf, 0x9000);
  const il::BlockId hBlk = helperFn.createBlock(0x9000);
  helperFn.setEntryBlock(hBlk);
  const il::OpId retOp = helperFn.appendReturn(hBlk, 0x9000);
  const std::array<il::ExprId, 1> retOps = {
      helperFn.binary(il::ExprOp::Add, helperFn.entryReg(x0),
                      helperFn.constant(i64, 1))};
  helperFn.setOperands(retOp, retOps);
  helperFn.rebuildEdges();

  const analysis::VmHelperSummary hSum =
      analysis::summarizeVmHelperFunction(helperFn, 0x9000);
  REQUIRE(hSum.behavior == analysis::VmHelperBehavior::PurePreserveCtx);

  analysis::VmHelperSummaryMap helpers;
  helpers.emplace(0x9000, hSum);

  // Build dispatcher with slice that writes ctx->scratch, does an indexed RegFile write,
  // calls pure helper 0x9000, then reads ctx->scratch + ctx->reg2 to write RegMove/BinOp.
  il::Function fn(Arch::AArch64, rf, 0x1000);
  const il::BlockId disp = fn.createBlock(0x1000);
  const il::BlockId h0 = fn.createBlock(0x1010);
  const il::BlockId h1 = fn.createBlock(0x1040);
  const il::BlockId h2 = fn.createBlock(0x1060);
  fn.setEntryBlock(disp);

  const il::ExprId ctx = fn.entryReg(x0);
  const il::ValueId opv = fn.appendLoad(disp, 0x1000, i64, ctx);
  const il::OpId br = fn.appendIndirectBranch(disp, 0x1004, fn.valueRef(opv));
  const std::array<il::BlockId, 3> tgts = {h0, h1, h2};
  fn.setTargets(br, tgts);

  // h0: load r_idx = rfBase[idx*8]; store local ptr slot (ctx+0x80) = src; store rf[16] = 7;
  //     call pure helper 0x9000; reload *(ctx+0x80) -> store rf[24] = *(*(ctx+0x80)) ^ 0x55
  {
    const il::ExprId rfBase = fn.valueRef(fn.appendLoad(h0, 0x1010, i64, ctx));
    const il::ExprId srcVal = fn.valueRef(fn.appendLoad(
        h0, 0x1014, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x18))));
    const il::ExprId tmpPtrSlot =
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x80));
    fn.appendStore(h0, 0x1018, i64, tmpPtrSlot, srcVal);
    // Indexed RegFile store that should NOT clobber PrimaryCtx (ctx+0x80)
    const il::ExprId dynIdx =
        fn.cast(il::ExprOp::ZExt, i64,
                fn.valueRef(fn.appendLoad(h0, 0x101c, i32,
                                          fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x10)))));
    fn.appendStore(h0, 0x1020, i64,
                   fn.binary(il::ExprOp::Add, rfBase,
                             fn.binary(il::ExprOp::Mul, dynIdx, fn.constant(i64, 8))),
                   fn.constant(i64, 9));
    // Pure helper call should NOT clobber local forwarding either
    (void)fn.appendCall(h0, 0x1024, fn.constant(i64, 0x9000), il::Type{});
    const il::ExprId reloaded = fn.valueRef(fn.appendLoad(h0, 0x1028, i64, tmpPtrSlot));
    fn.appendStore(h0, 0x102c, i64,
                   fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x20)),
                   fn.binary(il::ExprOp::Xor, reloaded, fn.constant(i64, 0x55)));
    fn.appendBranch(h0, 0x1030, disp);
  }
  fn.appendReturn(h1, 0x1040);
  fn.appendReturn(h2, 0x1060);
  fn.rebuildEdges();

  analysis::VmAnalysisOptions opts;
  opts.helperSummaries = &helpers;
  const analysis::VmAnalysisResult res =
      analysis::analyzeVmDispatcher(fn, {}, opts);
  REQUIRE(res.entries.size() == 3);
  REQUIRE(res.entries[0].match.kind == analysis::VmHandlerKind::RegBinOpImm);
  REQUIRE(res.entries[0].match.aluOp == il::ExprOp::Xor);
  REQUIRE(res.entries[0].match.bindings.consts.contains("imm"));
  REQUIRE(res.entries[0].match.bindings.consts.at("imm") == 0x55);
}

TEST_CASE("discoverEncodedTablesFromIL extracts XOR- and bias-encoded jump tables from IL",
          "[analysis][vm-discover]") {
  binary::ImageContents contents;
  contents.format = binary::BinaryFormat::Elf;
  contents.kind = binary::BinaryKind::SharedObject;
  contents.arch = Arch::AArch64;
  contents.endian = Endian::Little;
  contents.pointerBits = 64;

  std::vector<std::byte> bytes(0x6000, std::byte{0});
  // Write encoded 32-bit offsets at .rodata (0x20000 -> file off 0x4000) with anchor=0x10000:
  // entry = ((target - anchor) - bias) ^ xorMask, where xorMask = 0x5a5a5a5a, bias = 0x10
  constexpr uint64_t anchor = 0x10000;
  constexpr uint64_t xorMask = 0x5a5a5a5aULL;
  constexpr uint64_t bias = 0x10ULL;
  const std::array<uint64_t, 5> expectedTargets = {
      0x10100, 0x10200, 0x10300, 0x10400, 0x10500};
  for (std::size_t i = 0; i < expectedTargets.size(); ++i) {
    const uint32_t rel = static_cast<uint32_t>(expectedTargets[i] - anchor);
    const uint32_t encoded = static_cast<uint32_t>((rel - bias) ^ xorMask);
    std::memcpy(bytes.data() + 0x4000 + i * 4, &encoded, 4);
  }

  const uint32_t fileIdx = static_cast<uint32_t>(
      contents.store.addPart("encoded.so", binary::FileBuffer::fromBytes(bytes)));
  binary::MemoryRegion textReg;
  textReg.va = 0x10000;
  textReg.size = 0x4000;
  textReg.fileSize = 0x4000;
  textReg.backingIndex = fileIdx;
  textReg.fileOffset = 0;
  textReg.permissions =
      binary::MemoryPermissions::Read | binary::MemoryPermissions::Execute;
  textReg.name = ".text";

  binary::MemoryRegion roReg;
  roReg.va = 0x20000;
  roReg.size = 0x1000;
  roReg.fileSize = 0x1000;
  roReg.backingIndex = fileIdx;
  roReg.fileOffset = 0x4000;
  roReg.permissions = binary::MemoryPermissions::Read;
  roReg.name = ".rodata";

  contents.memory.addRegion(std::move(textReg));
  contents.memory.addRegion(std::move(roReg));
  contents.memory.setBackingParts(contents.store.spans());
  REQUIRE(static_cast<bool>(contents.memory.finalize()));

  binary::Section textSec{.name = ".text",
                          .va = 0x10000,
                          .size = 0x4000,
                          .fileSize = 0x4000,
                          .permissions = binary::MemoryPermissions::Read |
                                         binary::MemoryPermissions::Execute,
                          .allocated = true,
                          .programData = true,
                          .code = true};
  binary::Section roSec{.name = ".rodata",
                        .va = 0x20000,
                        .size = 0x1000,
                        .fileSize = 0x1000,
                        .permissions = binary::MemoryPermissions::Read,
                        .allocated = true,
                        .programData = true,
                        .code = false};
  contents.sections = {textSec, roSec};
  binary::BinaryImage img(std::move(contents));

  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);
  const il::Type i32 = il::Type::integer(32);

  il::Function fn(Arch::AArch64, rf, 0x10000);
  const il::BlockId disp = fn.createBlock(0x10000);
  fn.setEntryBlock(disp);
  const il::ExprId idx =
      fn.binary(il::ExprOp::Mul, fn.entryReg(x0), fn.constant(i64, 4));
  const il::ValueId raw32 = fn.appendLoad(
      disp, 0x10004, i32,
      fn.binary(il::ExprOp::Add, fn.constant(i64, 0x20000), idx));
  const il::ExprId dec = fn.binary(
      il::ExprOp::Add,
      fn.binary(il::ExprOp::Xor, fn.valueRef(raw32), fn.constant(i32, xorMask)),
      fn.constant(i32, bias));
  const il::ExprId tgtExpr = fn.binary(
      il::ExprOp::Add, fn.constant(i64, anchor),
      fn.cast(il::ExprOp::SExt, i64, dec));
  fn.appendIndirectBranch(disp, 0x10008, tgtExpr);
  fn.rebuildEdges();

  const auto found = analysis::discoverEncodedTablesFromIL(fn, img, 4);
  REQUIRE(found.size() == 1);
  REQUIRE(found[0].fromDataFlow);
  REQUIRE(found[0].tableVa == 0x20000);
  REQUIRE(found[0].entryXor == xorMask);
  REQUIRE(found[0].entryBias == bias);
  REQUIRE(found[0].count == 5);

  const auto decoded = analysis::decodeVmTableTargets(img, found[0]);
  REQUIRE(decoded.size() == 5);
  for (std::size_t i = 0; i < 5; ++i) {
    CHECK(decoded[i] == expectedTargets[i]);
  }
}

TEST_CASE("GlobalConst pointer math and OLLVM state tags are not misclassified in dynamic RegFile VMs",
          "[analysis][vm-analysis]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);
  const il::Type i32 = il::Type::integer(32);

  il::Function fn(Arch::AArch64, rf, 0x3000);
  const il::BlockId disp = fn.createBlock(0x3000);
  const il::BlockId hStateOnly = fn.createBlock(0x3010);
  const il::BlockId hRegAdd = fn.createBlock(0x3030);
  const il::BlockId hRet = fn.createBlock(0x3050);
  fn.setEntryBlock(disp);

  const il::ExprId ctx = fn.entryReg(x0);
  const il::ExprId regFileSlot =
      fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31b8));
  const il::ValueId stIdx = fn.appendLoad(disp, 0x3000, i64, ctx);
  const il::OpId br = fn.appendIndirectBranch(disp, 0x3004, fn.valueRef(stIdx));
  const std::array<il::BlockId, 3> tgts = {hStateOnly, hRegAdd, hRet};
  fn.setTargets(br, tgts);

  // Arm 0: Stores a GlobalConst-derived pointer offset *(0x839150) + 0xffffffff8335ad10
  //        and a huge OLLVM CFF constant 0x3e40a90 into scratch slots (NO real VM op).
  {
    const il::ValueId globalPtr =
        fn.appendLoad(hStateOnly, 0x3010, i64, fn.constant(i64, 0x839150));
    fn.appendStore(hStateOnly, 0x3014, i64,
                   fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x2dd8)),
                   fn.binary(il::ExprOp::Add, fn.valueRef(globalPtr),
                             fn.constant(i64, 0xffffffff8335ad10ULL)));
    fn.appendStore(hStateOnly, 0x3018, i64,
                   fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x438)),
                   fn.constant(i64, 0x3e40a90ULL));
    fn.appendBranch(hStateOnly, 0x301c, disp);
  }

  // Arm 1: Dynamic indexed RegFile read + write establishes primaryRegFileBase.
  {
    const il::ValueId rfBase = fn.appendLoad(hRegAdd, 0x3030, i64, regFileSlot);
    const il::ValueId word = fn.appendLoad(
        hRegAdd, 0x3034, i32,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31cc)));
    const il::ExprId idx0 =
        fn.cast(il::ExprOp::ZExt, i64,
                fn.binary(il::ExprOp::And, fn.valueRef(word), fn.constant(i32, 0xf)));
    const il::ExprId idx1 = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And,
                  fn.binary(il::ExprOp::ShrU, fn.valueRef(word), fn.constant(i32, 8)),
                  fn.constant(i32, 0xf)));
    const il::ExprId s0Addr = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Mul, idx0, fn.constant(i64, 8)));
    const il::ExprId dAddr = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Mul, idx1, fn.constant(i64, 8)));
    const il::ValueId lhs = fn.appendLoad(hRegAdd, 0x3038, i64, s0Addr);
    fn.appendStore(hRegAdd, 0x303c, i64, dAddr,
                   fn.binary(il::ExprOp::Add, fn.valueRef(lhs), fn.constant(i64, 7)));
    fn.appendBranch(hRegAdd, 0x3040, disp);
  }

  fn.appendReturn(hRet, 0x3050);
  fn.rebuildEdges();

  const analysis::VmAnalysisResult res = analysis::analyzeVmDispatcher(fn);
  REQUIRE(res.entries.size() == 3);
  REQUIRE(res.profile.primaryRegFileBase.has_value());
  CHECK(res.entries[0].match.kind == analysis::VmHandlerKind::Unknown);
  CHECK(res.entries[1].match.kind == analysis::VmHandlerKind::RegBinOpImm);
  CHECK(res.entries[1].match.aluOp == il::ExprOp::Add);
  CHECK(res.entries[1].match.bindings.consts.at("imm") == 7);

  // Also check profileOverride propagation into standalone analyzeVmHandlerFunction:
  il::Function singleFn(Arch::AArch64, rf, 0x4000);
  const il::BlockId sb0 = singleFn.createBlock(0x4000);
  const il::BlockId sb1 = singleFn.createBlock(0x4010);
  singleFn.setEntryBlock(sb0);
  const il::ExprId sctx = singleFn.entryReg(x0);
  const il::ValueId srf = singleFn.appendLoad(
      sb0, 0x4000, i64, singleFn.binary(il::ExprOp::Add, sctx, singleFn.constant(i64, 0x31b8)));
  const il::ValueId sword = singleFn.appendLoad(
      sb0, 0x4004, i32, singleFn.binary(il::ExprOp::Add, sctx, singleFn.constant(i64, 0x31cc)));
  singleFn.appendBranch(sb0, 0x4008, sb1);
  const il::ExprId sdIdx = singleFn.cast(
      il::ExprOp::ZExt, i64,
      singleFn.binary(il::ExprOp::And, singleFn.valueRef(sword), singleFn.constant(i32, 0xf)));
  const il::ExprId dSlot = singleFn.binary(
      il::ExprOp::Add, singleFn.valueRef(srf),
      singleFn.binary(il::ExprOp::Mul, sdIdx, singleFn.constant(i64, 8)));
  singleFn.appendStore(sb1, 0x4010, i64, dSlot, singleFn.constant(i64, 0x99));
  singleFn.appendReturn(sb1, 0x4014);
  singleFn.rebuildEdges();

  analysis::VmAnalysisOptions hOpts;
  hOpts.profileOverride = &res.profile;
  const analysis::VmHandlerMatch hm =
      analysis::analyzeVmHandlerFunction(singleFn, hOpts);
  CHECK(hm.kind == analysis::VmHandlerKind::RegLoadConst);
  CHECK(hm.bindings.consts.at("imm") == 0x99);
}

TEST_CASE("analyzeVmDispatcher preserves slot pointers across diamond merge for RegMove and suppresses narrow tag predicates and biases",
          "[analysis][vm-analysis]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);
  const il::Type i32 = il::Type::integer(32);
  const il::Type i8 = il::Type::integer(8);

  il::Function fn(Arch::AArch64, rf, 0x5000);
  const il::BlockId entry = fn.createBlock(0x5000);
  const il::BlockId disp = fn.createBlock(0x5010);

  // Case 0: Diamond CFG RegMove (caches &reg[src] / &reg[dst] across merge).
  const il::BlockId hMove = fn.createBlock(0x5100);
  const il::BlockId hMoveArmA = fn.createBlock(0x5120);
  const il::BlockId hMoveArmB = fn.createBlock(0x5130);
  const il::BlockId hMoveMerge = fn.createBlock(0x5140);

  // Case 1: Tagged RegBinOp with prior uint8_t tag < 0x13 compare + tag store.
  const il::BlockId hAddTag = fn.createBlock(0x5200);

  // Case 2: Relocation bias noise written to fixed non-RegFile slot -> Unknown.
  const il::BlockId hBias = fn.createBlock(0x5300);

  // Case 3: Pure Ret anchor so primaryRegFileBase gets >= 3 indexed hits.
  const il::BlockId hConst = fn.createBlock(0x5400);

  // Case 4: Fixed-pointer context sync `*(*(x0+0xf68)) = *(x0+0x31c0)` -> Unknown.
  const il::BlockId hCtxSync = fn.createBlock(0x5500);

  // Case 5: True indexed-pointer RegStoreMem `*(*(reg[dst])) = *(reg[src])`.
  const il::BlockId hStoreMem = fn.createBlock(0x5600);

  fn.setEntryBlock(entry);
  const il::ExprId ctx = fn.entryReg(x0);
  fn.appendBranch(entry, 0x5000, disp);

  const il::ValueId opIdx = fn.appendLoad(
      disp, 0x5010, i64, fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x100)));
  const il::ExprId jtAddr = fn.binary(
      il::ExprOp::Add, fn.constant(i64, 0x90000),
      fn.binary(il::ExprOp::Shl, fn.valueRef(opIdx), fn.constant(i64, 3)));
  const il::ValueId jtLoad = fn.appendLoad(disp, 0x5014, i64, jtAddr);
  const il::OpId brOp =
      fn.appendIndirectBranch(disp, 0x5018, fn.valueRef(jtLoad));
  const std::array<il::BlockId, 6> tgts{
      hMove, hAddTag, hBias, hConst, hCtxSync, hStoreMem};
  fn.setTargets(brOp, tgts);

  const il::ExprId regFileSlot =
      fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31b8));

  // Case 0: Diamond RegMove
  {
    const il::ValueId rfBase = fn.appendLoad(hMove, 0x5100, i64, regFileSlot);
    const il::ValueId word = fn.appendLoad(
        hMove, 0x5104, i32,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31cc)));
    const il::ExprId dstIdx = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And, fn.valueRef(word), fn.constant(i32, 0xf)));
    const il::ExprId srcIdx = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And,
                  fn.binary(il::ExprOp::ShrU, fn.valueRef(word), fn.constant(i32, 8)),
                  fn.constant(i32, 0xf)));
    const il::ExprId dstPtr = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Mul, dstIdx, fn.constant(i64, 16)));
    const il::ExprId srcPtr = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Mul, srcIdx, fn.constant(i64, 16)));
    fn.appendStore(hMove, 0x5108, i64,
                   fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0xfb8)),
                   srcPtr);
    fn.appendStore(hMove, 0x510c, i64,
                   fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0xfc0)),
                   dstPtr);
    const il::ValueId tagVal = fn.appendLoad(
        hMove, 0x5110, i8, fn.binary(il::ExprOp::Add, srcPtr, fn.constant(i64, 8)));
    fn.appendCondBranch(
        hMove, 0x5114,
        fn.binary(il::ExprOp::CmpEq, fn.valueRef(tagVal), fn.constant(i8, 0x13)),
        hMoveArmA, hMoveArmB);

    fn.appendBranch(hMoveArmA, 0x5120, hMoveMerge);
    fn.appendBranch(hMoveArmB, 0x5130, hMoveMerge);

    const il::ValueId spLoad = fn.appendLoad(
        hMoveMerge, 0x5140, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0xfb8)));
    const il::ValueId dpLoad = fn.appendLoad(
        hMoveMerge, 0x5144, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0xfc0)));
    const il::ValueId val =
        fn.appendLoad(hMoveMerge, 0x5148, i64, fn.valueRef(spLoad));
    const il::ValueId tag = fn.appendLoad(
        hMoveMerge, 0x514c, i8,
        fn.binary(il::ExprOp::Add, fn.valueRef(spLoad), fn.constant(i64, 8)));
    fn.appendStore(hMoveMerge, 0x5150, i64, fn.valueRef(dpLoad), fn.valueRef(val));
    fn.appendStore(hMoveMerge, 0x5154, i8,
                   fn.binary(il::ExprOp::Add, fn.valueRef(dpLoad), fn.constant(i64, 8)),
                   fn.valueRef(tag));
    fn.appendBranch(hMoveMerge, 0x5158, disp);
  }

  // Case 1: Narrow uint8_t tag < 0x13 compare precedes indexed Add and tag store
  {
    const il::ValueId rfBase = fn.appendLoad(hAddTag, 0x5200, i64, regFileSlot);
    const il::ValueId word = fn.appendLoad(
        hAddTag, 0x5204, i32,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31cc)));
    const il::ExprId idx0 = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And, fn.valueRef(word), fn.constant(i32, 0xf)));
    const il::ExprId idx1 = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And,
                  fn.binary(il::ExprOp::ShrU, fn.valueRef(word), fn.constant(i32, 8)),
                  fn.constant(i32, 0xf)));
    const il::ExprId s0Addr = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Mul, idx0, fn.constant(i64, 16)));
    const il::ExprId dAddr = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Mul, idx1, fn.constant(i64, 16)));
    const il::ValueId s0Tag = fn.appendLoad(
        hAddTag, 0x5208, i8, fn.binary(il::ExprOp::Add, s0Addr, fn.constant(i64, 8)));
    fn.appendStore(
        hAddTag, 0x520c, i8,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x1ed5)),
        fn.cast(il::ExprOp::ZExt, i8,
                fn.binary(il::ExprOp::CmpLtS, fn.valueRef(s0Tag), fn.constant(i8, 0x13))));
    const il::ValueId v0 = fn.appendLoad(hAddTag, 0x5210, i64, s0Addr);
    const il::ValueId v1 = fn.appendLoad(hAddTag, 0x5214, i64, dAddr);
    fn.appendStore(hAddTag, 0x5218, i64, dAddr,
                   fn.binary(il::ExprOp::Add, fn.valueRef(v0), fn.valueRef(v1)));
    fn.appendStore(hAddTag, 0x521c, i8,
                   fn.binary(il::ExprOp::Add, dAddr, fn.constant(i64, 8)),
                   fn.constant(i8, 0x13));
    fn.appendBranch(hAddTag, 0x5220, disp);
  }

  // Case 2: Signed negative 32-bit relocation bias into fixed scratch slot
  {
    const il::ValueId baseVal = fn.appendLoad(
        hBias, 0x5300, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x400)));
    fn.appendStore(
        hBias, 0x5304, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x408)),
        fn.binary(il::ExprOp::Add, fn.valueRef(baseVal),
                  fn.constant(i64, 0xfffffffffff00000ULL)));
    fn.appendBranch(hBias, 0x5308, disp);
  }

  // Case 3: Extra indexed RegLoadConst to ensure >= 3 RegFile votes
  {
    const il::ValueId rfBase = fn.appendLoad(hConst, 0x5400, i64, regFileSlot);
    const il::ValueId word = fn.appendLoad(
        hConst, 0x5404, i32,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31cc)));
    const il::ExprId idx0 = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And, fn.valueRef(word), fn.constant(i32, 0xf)));
    const il::ExprId dAddr = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Mul, idx0, fn.constant(i64, 16)));
    fn.appendStore(hConst, 0x5408, i64, dAddr, fn.constant(i64, 0x42));
    fn.appendBranch(hConst, 0x540c, disp);
  }

  // Case 4: Fixed-pointer context sync
  {
    const il::ValueId syncPtr = fn.appendLoad(
        hCtxSync, 0x5500, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0xf68)));
    const il::ValueId syncVal = fn.appendLoad(
        hCtxSync, 0x5504, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31c0)));
    fn.appendStore(hCtxSync, 0x5508, i64, fn.valueRef(syncPtr),
                   fn.valueRef(syncVal));
    fn.appendBranch(hCtxSync, 0x550c, disp);
  }

  // Case 5: True RegStoreMem via indexed RegFile pointer & value
  {
    const il::ValueId rfBase = fn.appendLoad(hStoreMem, 0x5600, i64, regFileSlot);
    const il::ValueId word = fn.appendLoad(
        hStoreMem, 0x5604, i32,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31cc)));
    const il::ExprId dstIdx = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And, fn.valueRef(word), fn.constant(i32, 0xf)));
    const il::ExprId srcIdx = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And,
                  fn.binary(il::ExprOp::ShrU, fn.valueRef(word), fn.constant(i32, 8)),
                  fn.constant(i32, 0xf)));
    const il::ExprId ptrRegSlot = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Mul, dstIdx, fn.constant(i64, 16)));
    const il::ExprId valRegSlot = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Mul, srcIdx, fn.constant(i64, 16)));
    const il::ValueId guestPtr = fn.appendLoad(hStoreMem, 0x5608, i64, ptrRegSlot);
    const il::ValueId guestVal = fn.appendLoad(hStoreMem, 0x560c, i64, valRegSlot);
    fn.appendStore(hStoreMem, 0x5610, i64, fn.valueRef(guestPtr),
                   fn.valueRef(guestVal));
    fn.appendBranch(hStoreMem, 0x5614, disp);
  }

  fn.rebuildEdges();

  const analysis::VmAnalysisResult res = analysis::analyzeVmDispatcher(fn);
  REQUIRE(res.entries.size() == 6);
  REQUIRE(res.profile.primaryRegFileBase.has_value());
  CHECK(res.entries[0].match.kind == analysis::VmHandlerKind::RegMove);
  CHECK(res.entries[1].match.kind == analysis::VmHandlerKind::RegBinOp);
  CHECK(res.entries[1].match.aluOp == il::ExprOp::Add);
  CHECK(res.entries[2].match.kind == analysis::VmHandlerKind::Unknown);
  CHECK(res.entries[3].match.kind == analysis::VmHandlerKind::RegLoadConst);
  CHECK(res.entries[4].match.kind == analysis::VmHandlerKind::Unknown);
  CHECK(res.entries[5].match.kind == analysis::VmHandlerKind::RegStoreMem);
}

TEST_CASE("analyzeVmDispatcher ignores Unreachable panic calls and recognizes multi-hop struct-array RegLoadMem",
          "[analysis][vm-analysis]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);
  const il::Type i32 = il::Type::integer(32);

  il::Function fn(Arch::AArch64, rf, 0x6000);
  const il::BlockId entry = fn.createBlock(0x6000);
  const il::BlockId disp = fn.createBlock(0x6010);
  const il::BlockId hCanary = fn.createBlock(0x6100);
  const il::BlockId hCanaryOk = fn.createBlock(0x6120);
  const il::BlockId hCanaryFail = fn.createBlock(0x6140);
  const il::BlockId hGetUpval = fn.createBlock(0x6200);
  const il::BlockId hConstAnchor = fn.createBlock(0x6300);

  fn.setEntryBlock(entry);
  const il::ExprId ctx = fn.entryReg(x0);
  fn.appendBranch(entry, 0x6000, disp);

  const il::ValueId opIdx = fn.appendLoad(
      disp, 0x6010, i64, fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x100)));
  const il::ExprId jtAddr = fn.binary(
      il::ExprOp::Add, fn.constant(i64, 0x90000),
      fn.binary(il::ExprOp::Shl, fn.valueRef(opIdx), fn.constant(i64, 3)));
  const il::ValueId jtLoad = fn.appendLoad(disp, 0x6014, i64, jtAddr);
  const il::OpId brOp =
      fn.appendIndirectBranch(disp, 0x6018, fn.valueRef(jtLoad));
  const std::array<il::BlockId, 3> tgts{hCanary, hGetUpval, hConstAnchor};
  fn.setTargets(brOp, tgts);

  const il::ExprId regFileSlot =
      fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31b8));

  // Case 0: Stack canary guard branching to cold Call + Unreachable block
  {
    const il::ValueId guard = fn.appendLoad(
        hCanary, 0x6100, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x80)));
    fn.appendCondBranch(
        hCanary, 0x6104,
        fn.binary(il::ExprOp::CmpEq, fn.valueRef(guard), fn.constant(i64, 1)),
        hCanaryOk, hCanaryFail);

    const il::ValueId rfBase = fn.appendLoad(hCanaryOk, 0x6120, i64, regFileSlot);
    const il::ValueId word = fn.appendLoad(
        hCanaryOk, 0x6124, i32,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31cc)));
    const il::ExprId idx0 = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And, fn.valueRef(word), fn.constant(i32, 0xf)));
    const il::ExprId dAddr = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Mul, idx0, fn.constant(i64, 16)));
    fn.appendStore(hCanaryOk, 0x6128, i64, dAddr, fn.constant(i64, 0x55));
    fn.appendBranch(hCanaryOk, 0x612c, disp);

    (void)fn.appendCall(hCanaryFail, 0x6140, fn.constant(i64, 0x7eef00), il::Type{});
    fn.appendUnreachable(hCanaryFail, 0x6144);
  }

  // Case 1: Multi-hop struct array load `*(*(*(ctx+0xf90)+B*8)+0x30)+0x28 -> RegFile[A]`
  {
    const il::ValueId rfBase = fn.appendLoad(hGetUpval, 0x6200, i64, regFileSlot);
    const il::ValueId word = fn.appendLoad(
        hGetUpval, 0x6204, i32,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31cc)));
    const il::ExprId aIdx = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And, fn.valueRef(word), fn.constant(i32, 0xff)));
    const il::ExprId bIdx = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And,
                  fn.binary(il::ExprOp::ShrU, fn.valueRef(word), fn.constant(i32, 16)),
                  fn.constant(i32, 0xff)));
    const il::ValueId arrBase = fn.appendLoad(
        hGetUpval, 0x6208, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0xf90)));
    const il::ValueId elemPtr = fn.appendLoad(
        hGetUpval, 0x620c, i64,
        fn.binary(il::ExprOp::Add,
                  fn.binary(il::ExprOp::Add, fn.valueRef(arrBase),
                            fn.binary(il::ExprOp::Shl, bIdx, fn.constant(i64, 3))),
                  fn.constant(i64, 0x30)));
    const il::ValueId fieldVal = fn.appendLoad(
        hGetUpval, 0x6210, i64,
        fn.binary(il::ExprOp::Add, fn.valueRef(elemPtr), fn.constant(i64, 0x28)));
    fn.appendStore(hGetUpval, 0x6214, i64,
                   fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x11f8)),
                   fn.valueRef(fieldVal));
    const il::ValueId reloadedPtr = fn.appendLoad(
        hGetUpval, 0x6218, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x11f8)));
    const il::ValueId loadedVal =
        fn.appendLoad(hGetUpval, 0x621c, i64, fn.valueRef(reloadedPtr));
    const il::ExprId dAddr = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Shl, aIdx, fn.constant(i64, 4)));
    fn.appendStore(hGetUpval, 0x6220, i64, dAddr, fn.valueRef(loadedVal));
    fn.appendBranch(hGetUpval, 0x6224, disp);
  }

  // Case 2: Extra indexed RegLoadConst anchor (>= 3 indexed RegFile hits)
  {
    const il::ValueId rfBase = fn.appendLoad(hConstAnchor, 0x6300, i64, regFileSlot);
    const il::ValueId word = fn.appendLoad(
        hConstAnchor, 0x6304, i32,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31cc)));
    const il::ExprId idx0 = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.binary(il::ExprOp::And, fn.valueRef(word), fn.constant(i32, 0xf)));
    const il::ExprId dAddr = fn.binary(
        il::ExprOp::Add, fn.valueRef(rfBase),
        fn.binary(il::ExprOp::Mul, idx0, fn.constant(i64, 16)));
    fn.appendStore(hConstAnchor, 0x6308, i64, dAddr, fn.constant(i64, 0x77));
    fn.appendBranch(hConstAnchor, 0x630c, disp);
  }

  fn.rebuildEdges();

  const analysis::VmAnalysisResult res = analysis::analyzeVmDispatcher(fn);
  REQUIRE(res.entries.size() == 3);
  REQUIRE(res.profile.primaryRegFileBase.has_value());
  CHECK(res.entries[0].match.kind == analysis::VmHandlerKind::RegLoadConst);
  CHECK(res.entries[0].match.bindings.consts.at("imm") == 0x55);
  CHECK(res.entries[1].match.kind == analysis::VmHandlerKind::RegLoadMem);
  CHECK(res.entries[1].match.bindings.offsets.at("mem_off") == 0);
  CHECK(res.entries[2].match.kind == analysis::VmHandlerKind::RegLoadConst);
}

TEST_CASE("collectSelectCondGroups merges equivalent intra-block unmodified loads and stops on intervening store",
          "[analysis][path-state][vm-analysis]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);
  const il::Type i32 = il::Type::integer(32);
  const il::Type i8 = il::Type::integer(8);

  il::Function fn(Arch::AArch64, rf, 0x7000);
  const il::BlockId b0 = fn.createBlock(0x7000);
  fn.setEntryBlock(b0);

  const il::ExprId addr =
      fn.binary(il::ExprOp::Add, fn.entryReg(x0), fn.constant(i64, 0xfcf));
  const il::ValueId l1 = fn.appendLoad(b0, 0x7000, i8, addr);
  const il::ValueId l2 = fn.appendLoad(b0, 0x7004, i8, addr);
  const il::ExprId c1 = fn.binary(
      il::ExprOp::CmpNe, fn.cast(il::ExprOp::ZExt, i32, fn.valueRef(l1)),
      fn.constant(i32, 0));
  const il::ExprId c2 = fn.binary(
      il::ExprOp::CmpNe, fn.cast(il::ExprOp::ZExt, i32, fn.valueRef(l2)),
      fn.constant(i32, 0));
  const il::ExprId s1 = fn.select(c1, fn.constant(i32, 0x3c4c5a8),
                                  fn.constant(i32, 0x326e618));
  const il::ExprId s2 = fn.select(c2, fn.constant(i32, 0x7be9404),
                                  fn.constant(i32, 0x71789fc));
  const il::ExprId diff = fn.binary(il::ExprOp::Sub, s1, s2);

  // Intervening store invalidates equivalence with a third load l3.
  fn.appendStore(b0, 0x7008, i8, addr, fn.constant(i8, 1));
  const il::ValueId l3 = fn.appendLoad(b0, 0x700c, i8, addr);
  const il::ExprId c3 = fn.binary(
      il::ExprOp::CmpNe, fn.cast(il::ExprOp::ZExt, i32, fn.valueRef(l3)),
      fn.constant(i32, 0));
  const il::ExprId s3 = fn.select(c3, fn.constant(i32, 10), fn.constant(i32, 20));
  const il::ExprId diffAcrossStore = fn.binary(il::ExprOp::Sub, s1, s3);

  fn.appendReturn(b0, 0x7010);
  fn.rebuildEdges();

  const auto mergedGroups = analysis::collectSelectCondGroups(fn, diff, {}, 2);
  REQUIRE(mergedGroups.size() == 1);
  CHECK(mergedGroups[0].same.size() == 1);
  CHECK(mergedGroups[0].inverted.empty());

  const auto splitGroups =
      analysis::collectSelectCondGroups(fn, diffAcrossStore, {}, 2);
  REQUIRE(splitGroups.size() == 2);
  CHECK(splitGroups[0].same.empty());
}
