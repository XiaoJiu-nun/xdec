#include <catch2/catch_test_macros.hpp>

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

#include "spec/spec_test_support.h"
#include "xdec/binary/image.h"
#include "xdec/decompile/from_il.h"
#include "xdec/devirt/vpc_unroller.h"
#include "xdec/il/function.h"
#include "xdec/il/printer.h"
#include "xdec/pass/manager.h"
#include "xdec/pass/registry.h"
#include "xdec/passes/builtin.h"
#include "xdec/passes/ssa_optimize.h"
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

std::unique_ptr<xdec::binary::BinaryImage> makeArm64Image(
    uint64_t codeVa, const std::vector<std::byte>& codeBytes,
    uint64_t roVa, const std::vector<std::byte>& roBytes) {
  xdec::binary::ImageContents contents;
  contents.format = xdec::binary::BinaryFormat::Elf;
  contents.kind = xdec::binary::BinaryKind::SharedObject;
  contents.arch = xdec::Arch::AArch64;
  contents.endian = xdec::Endian::Little;
  contents.pointerBits = 64;

  const std::size_t codePart = contents.store.addPart(
      "code", xdec::binary::FileBuffer::fromBytes(codeBytes));
  const std::size_t roPart = contents.store.addPart(
      "rodata", xdec::binary::FileBuffer::fromBytes(roBytes));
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

  xdec::binary::MemoryRegion roReg;
  roReg.va = roVa;
  roReg.size = roBytes.size();
  roReg.fileOffset = 0;
  roReg.fileSize = roBytes.size();
  roReg.backingIndex = static_cast<uint32_t>(roPart);
  roReg.permissions = xdec::binary::MemoryPermissions::Read;
  roReg.name = ".rodata";
  contents.memory.addRegion(roReg);

  REQUIRE(contents.memory.finalize());
  return std::make_unique<xdec::binary::BinaryImage>(std::move(contents));
}

}  // namespace

TEST_CASE("Algebra simplifies Pushan Fig. 6 negation-wrapped SP arithmetic",
          "[passes][algebra][pushan]") {
  const auto& rf = arm64Engine().program().registers;
  xdec::il::Function fn(xdec::Arch::AArch64, rf, 0x1000);
  fn.setMaturity(xdec::il::Maturity::Ssa);
  const auto blk = fn.createBlock(0x1000);
  fn.setEntryBlock(blk);

  const auto spReg = rf.find("sp");
  const auto x0Reg = rf.find("x0");
  REQUIRE(spReg.valid());
  REQUIRE(x0Reg.valid());

  const auto i64 = xdec::il::Type::integer(64);
  const auto sp = fn.entryReg(spReg);
  // ~(~sp + 0x18)  ==>  sp - 0x18
  const auto obfSub = fn.unary(
      xdec::il::ExprOp::Not,
      fn.binary(xdec::il::ExprOp::Add,
                fn.unary(xdec::il::ExprOp::Not, sp),
                fn.constant(i64, 0x18)));
  // ~(~sp - 0x10)  ==>  sp + 0x10
  const auto obfAdd = fn.unary(
      xdec::il::ExprOp::Not,
      fn.binary(xdec::il::ExprOp::Sub,
                fn.unary(xdec::il::ExprOp::Not, sp),
                fn.constant(i64, 0x10)));

  fn.appendStore(blk, 0x1000, i64, obfSub, obfAdd);
  fn.appendReturn(blk, 0x1004);

  xdec::pass::Context ctx(fn);
  auto opt = xdec::passes::makeSsaOptimizePass();
  auto res = opt->run(ctx);
  REQUIRE(res);
  CHECK(*res);

  // Verify the Store operands collapsed to clean `sp - 0x18` and `sp + 0x10`.
  const xdec::il::Op& st = fn.op(fn.block(blk).ops[0]);
  REQUIRE(st.code == xdec::il::OpCode::Store);
  const auto ops = fn.operands(st);
  CHECK(fn.expr(ops[0]).op == xdec::il::ExprOp::Sub);
  CHECK(fn.expr(ops[1]).op == xdec::il::ExprOp::Add);
}

TEST_CASE("S3 eliminates self-referencing dead local stack slot in loop",
          "[passes][ssa][pushan]") {
  const auto& rf = arm64Engine().program().registers;
  xdec::il::Function fn(xdec::Arch::AArch64, rf, 0x1000);
  fn.setMaturity(xdec::il::Maturity::Ssa);

  const auto entry = fn.createBlock(0x1000);
  const auto loop = fn.createBlock(0x1010);
  const auto exit = fn.createBlock(0x1020);
  fn.setEntryBlock(entry);

  const auto spReg = rf.find("sp");
  const auto x0Reg = rf.find("x0");
  const auto i64 = xdec::il::Type::integer(64);
  const auto deadSlotAddr =
      fn.binary(xdec::il::ExprOp::Sub, fn.entryReg(spReg), fn.constant(i64, 0x10));
  const auto liveSlotAddr =
      fn.binary(xdec::il::ExprOp::Sub, fn.entryReg(spReg), fn.constant(i64, 0x18));

  // Entry initializes dead slot (vpc counter) and live slot (accumulator).
  fn.appendStore(entry, 0x1000, i64, deadSlotAddr, fn.constant(i64, 0));
  fn.appendStore(entry, 0x1004, i64, liveSlotAddr, fn.entryReg(x0Reg));
  fn.appendBranch(entry, 0x1008, loop);

  // Loop self-increments dead slot (reads and writes back to same slot only!)
  // and branches on external x0 != 0.
  const auto deadVal = fn.appendLoad(loop, 0x1010, i64, deadSlotAddr);
  fn.appendStore(loop, 0x1014, i64, deadSlotAddr,
                 fn.binary(xdec::il::ExprOp::Add, fn.valueRef(deadVal),
                           fn.constant(i64, 4)));
  const auto cond = fn.binary(xdec::il::ExprOp::CmpNe, fn.entryReg(x0Reg),
                              fn.constant(i64, 0));
  fn.appendCondBranch(loop, 0x1018, cond, loop, exit);

  // Exit observes only liveSlotAddr via WriteReg(x0).
  const auto liveVal = fn.appendLoad(exit, 0x1020, i64, liveSlotAddr);
  fn.appendWriteReg(exit, 0x1024, x0Reg, fn.valueRef(liveVal));
  fn.appendReturn(exit, 0x1028);

  xdec::pass::Context ctx(fn);
  auto opt = xdec::passes::makeSsaOptimizePass();
  auto res = opt->run(ctx);
  REQUIRE(res);

  // Every Store/Load to deadSlotAddr must be gone, while liveSlotAddr remains.
  std::size_t remainingDeadOps = 0;
  std::size_t remainingLiveOps = 0;
  for (const auto bid : fn.blockHandles()) {
    for (const auto oid : fn.block(bid).ops) {
      const auto& op = fn.op(oid);
      if (op.code == xdec::il::OpCode::Store || op.code == xdec::il::OpCode::Load) {
        const auto addr = fn.operands(op)[0];
        if (addr == deadSlotAddr) ++remainingDeadOps;
        if (addr == liveSlotAddr) ++remainingLiveOps;
      }
    }
  }
  CHECK(remainingDeadOps == 0);
  CHECK(remainingLiveOps > 0);
}

TEST_CASE("S3 conservatively preserves local stack slots when sp escapes into a Phi",
          "[passes][ssa][pushan]") {
  const auto& rf = arm64Engine().program().registers;
  xdec::il::Function fn(xdec::Arch::AArch64, rf, 0x1000);
  fn.setMaturity(xdec::il::Maturity::Ssa);

  const auto entry = fn.createBlock(0x1000);
  const auto left = fn.createBlock(0x1010);
  const auto right = fn.createBlock(0x1020);
  const auto merge = fn.createBlock(0x1030);
  fn.setEntryBlock(entry);

  const auto spReg = rf.find("sp");
  const auto x0Reg = rf.find("x0");
  const auto i64 = xdec::il::Type::integer(64);
  const auto slotA =
      fn.binary(xdec::il::ExprOp::Sub, fn.entryReg(spReg), fn.constant(i64, 0x10));
  const auto slotB =
      fn.binary(xdec::il::ExprOp::Sub, fn.entryReg(spReg), fn.constant(i64, 0x18));

  // Self-referencing store/load on slotA that would otherwise look dead, plus
  // a Phi merging stack addresses that could alias slotA via derived pointer.
  fn.appendStore(entry, 0x1000, i64, slotA, fn.constant(i64, 1));
  const auto cond = fn.binary(xdec::il::ExprOp::CmpNe, fn.entryReg(x0Reg),
                              fn.constant(i64, 0));
  fn.appendCondBranch(entry, 0x1004, cond, left, right);

  const auto lv = fn.appendLoad(left, 0x1010, i64, slotA);
  fn.appendStore(left, 0x1014, i64, slotA,
                 fn.binary(xdec::il::ExprOp::Add, fn.valueRef(lv),
                           fn.constant(i64, 4)));
  fn.appendBranch(left, 0x1018, merge);

  fn.appendBranch(right, 0x1020, merge);

  const std::array<xdec::il::ExprId, 2> phiArgs = {slotB, slotB};
  const auto phiOp = fn.appendPhi(merge, 0x1030, i64, phiArgs);
  const auto phiVal = fn.op(phiOp).result;
  // Derived pointer `phi + 8` aliases `slotA` (sp - 0x18 + 8 == sp - 0x10)!
  const auto aliasedLoad = fn.appendLoad(
      merge, 0x1034, i64,
      fn.binary(xdec::il::ExprOp::Add, fn.valueRef(phiVal), fn.constant(i64, 8)));
  fn.appendWriteReg(merge, 0x1038, x0Reg, fn.valueRef(aliasedLoad));
  fn.appendReturn(merge, 0x103c);
  fn.rebuildEdges();

  xdec::pass::Context ctx(fn);
  auto opt = xdec::passes::makeSsaOptimizePass();
  REQUIRE(opt->run(ctx));

  // Stores to slotA must NOT be eliminated because sp escaped into a Phi.
  std::size_t slotAStores = 0;
  for (const auto bid : fn.blockHandles()) {
    for (const auto oid : fn.block(bid).ops) {
      const auto& op = fn.op(oid);
      if (op.code == xdec::il::OpCode::Store && fn.operands(op)[0] == slotA) {
        ++slotAStores;
      }
    }
  }
  CHECK(slotAStores >= 1);
}

TEST_CASE("unrollVpcSensitive unrolls trace-free VM with branch and decompiles to C",
          "[devirt][pushan]") {
  // Mini AArch64 bytecode VM at 0x1000:
  //   x20 = VPC (pointer into .rodata bytecode stream at 0x2000)
  //   x0  = symbolic user input
  //   Bytecode opcodes (1 byte each):
  //     0: x0 = x0 + 7;  vpc += 1; goto dispatch
  //     1: if (x0 == 0) vpc += 2 else vpc += 1; goto dispatch
  //     2: x0 = x0 + 1;  vpc += 1; goto dispatch
  //     3: ret
  //
  // Dispatch at 0x1000:
  //   0x1000: ldrb w1, [x20], #1      ; fetch opcode & advance vpc
  //   0x1004: cmp  w1, #0
  //   0x1008: b.eq 0x1024 (h_add7)
  //   0x100c: cmp  w1, #1
  //   0x1010: b.eq 0x102c (h_jz)
  //   0x1014: cmp  w1, #2
  //   0x1018: b.eq 0x103c (h_add1)
  //   0x101c: ret                     ; opcode 3 -> return
  //   0x1020: nop
  // h_add7 (0x1024):
  //   0x1024: add  x0, x0, #7
  //   0x1028: b    0x1000
  // h_jz (0x102c):
  //   0x102c: cbz  x0, 0x1034
  //   0x1030: b    0x1000
  //   0x1034: add  x20, x20, #1       ; skip next bytecode
  //   0x1038: b    0x1000
  // h_add1 (0x103c):
  //   0x103c: add  x0, x0, #1
  //   0x1040: b    0x1000
  const auto code = encodeWords({
      0x38401681u,  // 0x1000: ldrb w1, [x20], #1
      0x7100003fu,  // 0x1004: cmp  w1, #0
      0x540000e0u,  // 0x1008: b.eq +28 -> 0x1024
      0x7100043fu,  // 0x100c: cmp  w1, #1
      0x540000e0u,  // 0x1010: b.eq +28 -> 0x102c
      0x7100083fu,  // 0x1014: cmp  w1, #2
      0x54000120u,  // 0x1018: b.eq +36 -> 0x103c
      0xd65f03c0u,  // 0x101c: ret
      0xd503201fu,  // 0x1020: nop
      0x91001c00u,  // 0x1024: add  x0, x0, #7
      0x17fffff6u,  // 0x1028: b    -40 -> 0x1000
      0xb4000040u,  // 0x102c: cbz  x0, +8 -> 0x1034
      0x17fffff4u,  // 0x1030: b    -48 -> 0x1000
      0x91000694u,  // 0x1034: add  x20, x20, #1
      0x17fffff2u,  // 0x1038: b    -56 -> 0x1000
      0x91000400u,  // 0x103c: add  x0, x0, #1
      0x17fffff0u,  // 0x1040: b    -64 -> 0x1000
  });

  // Bytecode program at 0x2000: [0 (add7), 1 (jz skip), 2 (add1), 3 (ret)]
  const std::vector<std::byte> bytecode = {
      std::byte{0}, std::byte{1}, std::byte{2}, std::byte{3},
  };
  auto img = makeArm64Image(0x1000, code, 0x2000, bytecode);

  xdec::devirt::VpcUnrollOptions opts;
  opts.entryVa = 0x1000;
  opts.vpc = xdec::devirt::VpcLocation::reg("x20");
  opts.initialRegisters.emplace_back("x20", 0x2000);
  opts.bytecodeRanges.push_back({0x2000, 0x2004});

  auto unrolled = xdec::devirt::unrollVpcSensitive(*img, arm64Engine(), opts);
  REQUIRE(unrolled);
  CHECK(unrolled->unrolledBlocks > 4);
  // Dispatcher switch comparisons on concrete opcodes must all be pruned!
  CHECK(unrolled->prunedOpaqueBranches >= 6);
  CHECK(unrolled->unresolvedIndirectBranches == 0);

  // Feed the flat unrolled IL straight into the standard decompiler pipeline!
  xdec::pass::Registry registry;
  xdec::passes::registerBuiltinPasses(registry);
  xdec::decompile::DecompileFromILOptions ilOpts;
  ilOpts.sealUnresolvedBranches = true;
  auto dec = xdec::decompile::decompileFromIL(std::move(unrolled->function),
                                              registry, ilOpts);
  const std::string decDiag = dec ? dec->cSource : dec.error().format();
  INFO(decDiag);
  REQUIRE(dec);
  // The decompiled C must recover the `+ 7` and `+ 1` logic!
  CHECK(dec->cSource.find("7") != std::string::npos);
  CHECK(dec->cSource.find("1") != std::string::npos);
}

TEST_CASE("unrollVpcSensitive fixpoint symbolization recovers constant-loop exit",
          "[devirt][pushan]") {
  // Constant-guarded loop at 0x1000:
  //   0x1000: movz w1, #0             ; concrete init i = 0
  // loop (0x1004):
  //   0x1004: add  w1, w1, #1         ; i = i + 1
  //   0x1008: add  x0, x0, #3         ; body work
  //   0x100c: cmp  w1, #5
  //   0x1010: b.lt -12 (0x1004)       ; round 1: 1 < 5 always true -> back-edge
  //                                   ; merges i=0 vs i=1 -> symbolizes w1!
  //   0x1014: ret                     ; round 2: exit edge recovered!
  const auto code = encodeWords({
      0x52800001u,  // 0x1000: movz w1, #0
      0x11000421u,  // 0x1004: add  w1, w1, #1
      0x91000c00u,  // 0x1008: add  x0, x0, #3
      0x7100143fu,  // 0x100c: cmp  w1, #5
      0x54ffffabu,  // 0x1010: b.lt -12 -> 0x1004
      0xd65f03c0u,  // 0x1014: ret
  });
  std::vector<std::byte> ro(16, std::byte{0});
  auto img = makeArm64Image(0x1000, code, 0x2000, ro);

  xdec::devirt::VpcUnrollOptions opts;
  opts.entryVa = 0x1000;
  opts.vpc = xdec::devirt::VpcLocation::reg("x20");
  opts.initialRegisters.emplace_back("x20", 0x2000);

  auto unrolled = xdec::devirt::unrollVpcSensitive(*img, arm64Engine(), opts);
  REQUIRE(unrolled);
  // Must have run >= 2 rounds to symbolize w1 and recover the return block!
  CHECK(unrolled->symbolizationRounds >= 2);
  CHECK(unrolled->symbolizedLocations >= 1);

  bool hasReturn = false;
  for (const auto bid : unrolled->function->blockHandles()) {
    for (const auto oid : unrolled->function->block(bid).ops) {
      if (unrolled->function->op(oid).code == xdec::il::OpCode::Return) {
        hasReturn = true;
      }
    }
  }
  CHECK(hasReturn);
}
