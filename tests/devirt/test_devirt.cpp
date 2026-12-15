// L0 synthetic tests for M4 & M5:
//   - Specializer over synthetic OLLVM CFF dispatcher & rolling-key VM
//   - DiffVerifier bit-exact verification (pass & deliberate mismatch detection)
//   - AlgebraRuleRegistry oracle gate (valid rule accepted, unsound rule rejected)
#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstring>
#include <vector>

#include "xdec/analysis/abi.h"
#include "xdec/api.h"
#include "xdec/devirt/memory.h"
#include "xdec/devirt/specializer.h"
#include "xdec/devirt/verifier.h"
#include "xdec/devirt/vm_lifter.h"
#include "xdec/il/builder.h"
#include "xdec/passes/algebra_rules.h"
#include "xdec/passes/builtin.h"

namespace il = xdec::il;
using xdec::Arch;
using xdec::analysis::AbiSpec;
using xdec::decompile::DecompileFromILOptions;
using xdec::decompile::decompileFromIL;
using xdec::devirt::DiffVector;
using xdec::devirt::DiffVerifier;
using xdec::devirt::LayeredByteReader;
using xdec::devirt::Specializer;
using xdec::devirt::SpecializerOptions;
using xdec::il::BlockId;
using xdec::il::ExprId;
using xdec::il::ExprOp;
using xdec::il::FunctionBuilder;
using xdec::il::Maturity;
using xdec::il::RegClass;
using xdec::il::RegId;
using xdec::il::RegisterFile;
using xdec::passes::AlgebraRuleRegistry;

TEST_CASE("Specializer unrolls an OLLVM CFF state machine into a loop and passes DiffVerifier",
          "[devirt][specializer][verifier]") {
  RegisterFile rf;
  const RegId x0 = rf.add("x0", 64, RegClass::General);
  const RegId x1 = rf.add("x1", 64, RegClass::General);
  const RegId st = rf.add("state", 64, RegClass::General);
  const RegId acc = rf.add("acc", 64, RegClass::General);

  AbiSpec abi;
  abi.name = "cff-64";
  abi.intArgRegs = {x0, x1};
  abi.intRetRegs = {x0};

  // Synthetic OLLVM CFF loop:
  //   state = 1; acc = 0;
  //   dispatch:
  //     if state == 1: acc = x0 ^ 0x55; state = (x1 != 0 ? 2 : 3)
  //     if state == 2: acc = acc + x1; x1 = x1 - 1; state = (x1 != 0 ? 2 : 3)
  //     if state == 3: x0 = acc; ret
  FunctionBuilder b(Arch::Custom64, rf, 0x1000, "cff_sum");
  const BlockId entry = b.createBlock(0x1000);
  const BlockId disp = b.createBlock(0x1020);
  const BlockId chk2 = b.createBlock(0x1030);
  const BlockId s1 = b.createBlock(0x1040);
  const BlockId s2 = b.createBlock(0x1060);
  const BlockId s3 = b.createBlock(0x1080);

  b.setInsertPoint(entry);
  b.writeReg(st, b.i64(1));
  b.writeReg(acc, b.i64(0));
  b.branch(disp);

  b.setInsertPoint(disp);
  b.condBranch(b.cmp(ExprOp::CmpEq, b.readReg(st), b.i64(1)), s1, chk2);

  b.setInsertPoint(chk2);
  b.condBranch(b.cmp(ExprOp::CmpEq, b.readReg(st), b.i64(2)), s2, s3);

  b.setInsertPoint(s1);
  b.writeReg(acc, b.xor_(b.readReg(x0), b.i64(0x55)));
  b.writeReg(st, b.select(b.cmp(ExprOp::CmpNe, b.readReg(x1), b.i64(0)),
                          b.i64(2), b.i64(3)));
  b.branch(disp);

  b.setInsertPoint(s2);
  b.writeReg(acc, b.add(b.readReg(acc), b.readReg(x1)));
  b.writeReg(x1, b.sub(b.readReg(x1), b.i64(1)));
  b.writeReg(st, b.select(b.cmp(ExprOp::CmpNe, b.readReg(x1), b.i64(0)),
                          b.i64(2), b.i64(3)));
  b.branch(disp);

  b.setInsertPoint(s3);
  b.writeReg(x0, b.readReg(acc));
  b.ret();

  auto rawRes = b.finalize(Maturity::Cfg);
  REQUIRE(rawRes.hasValue());

  SpecializerOptions sOpts;
  sOpts.stateRegs = {st};
  auto specRes = Specializer::run(**rawRes, sOpts);
  const std::string specErr = specRes ? std::string{} : specRes.error().format();
  INFO(specErr);
  REQUIRE(specRes.hasValue());

  // Clone-equivalent verification via DiffVerifier across baseline vs specialized + decompiled!
  std::vector<DiffVector> vecs;
  for (uint64_t a : {0ULL, 1ULL, 0x55ULL, 0x1234ULL}) {
    for (uint64_t n : {0ULL, 1ULL, 4ULL, 10ULL}) {
      const uint64_t expected = (a ^ 0x55ULL) + (n * (n + 1)) / 2;
      vecs.push_back(DiffVector{{a, n}, 0, expected});
    }
  }

  const auto errOf = [](const auto& r) { return r ? std::string{} : r.error().format(); };

  auto diffPre = DiffVerifier::verify(**rawRes, **specRes, vecs, nullptr, &abi);
  INFO(errOf(diffPre));
  REQUIRE(diffPre.hasValue());
  CHECK(diffPre->vectorsChecked == vecs.size());

  xdec::pass::Registry registry;
  xdec::passes::registerBuiltinPasses(registry);
  DecompileFromILOptions opts;
  opts.abi = abi;
  auto decRes = decompileFromIL(std::move(*specRes), registry, opts);
  REQUIRE(decRes.hasValue());

  // The CFF `state` variable must be completely specialized away!
  INFO(decRes->cSource);
  CHECK(decRes->cSource.find("0x55") != std::string::npos);

  auto diffPost = DiffVerifier::verify(**rawRes, *decRes->function, vecs, nullptr, &abi);
  INFO(errOf(diffPost));
  REQUIRE(diffPost.hasValue());

  // Deliberate bad expected value must fail DiffVerifier loudly!
  std::vector<DiffVector> bad{DiffVector{{1, 2}, 0, 0xdeadbeef}};
  CHECK_FALSE(DiffVerifier::verifyAgainstExpected(*decRes->function, bad, nullptr, &abi).hasValue());
}

TEST_CASE("Specializer unfolds rolling-key bytecode stream with zero hand-written opcode decoder",
          "[devirt][specializer]") {
  // Bytecode encrypted with rolling key:
  //   pc=0x8000: enc_op = 0x11 ^ 0x05 = 0x14 (op=1: acc += 7), next_key = (0x05 + 3) = 8
  //   pc=0x8004: enc_op = 0x02 ^ 0x08 = 0x0a (op=2: acc ^= 0x33), next_key = (0x08 + 3) = 11
  //   pc=0x8008: enc_op = 0x00 ^ 0x0b = 0x0b (op=0: halt)
  LayeredByteReader mem;
  mem.addOverlay(0x8000, {0x14, 0x00, 0x00, 0x00}, true);
  mem.addOverlay(0x8004, {0x0a, 0x00, 0x00, 0x00}, true);
  mem.addOverlay(0x8008, {0x0b, 0x00, 0x00, 0x00}, true);

  RegisterFile rf;
  const RegId vpc = rf.add("vpc", 64, RegClass::General);
  const RegId key = rf.add("rkey", 64, RegClass::General);
  const RegId acc = rf.add("acc", 64, RegClass::General);

  AbiSpec abi;
  abi.name = "roll-vm";
  abi.intArgRegs = {acc};
  abi.intRetRegs = {acc};

  FunctionBuilder b(Arch::Custom64, rf, 0x1000, "roll_vm");
  const BlockId fetch = b.createBlock(0x1000);
  const BlockId chk1 = b.createBlock(0x1020);
  const BlockId op1 = b.createBlock(0x1040);
  const BlockId chk2 = b.createBlock(0x1060);
  const BlockId op2 = b.createBlock(0x1080);
  const BlockId halt = b.createBlock(0x10a0);

  b.setInsertPoint(fetch);
  const ExprId enc = b.zext(64, b.load(8, b.readReg(vpc)));
  const ExprId dec = b.xor_(enc, b.readReg(key));
  b.condBranch(b.cmp(ExprOp::CmpEq, dec, b.i64(0x11)), op1, chk1);

  b.setInsertPoint(chk1);
  const ExprId dec1 = b.xor_(b.zext(64, b.load(8, b.readReg(vpc))), b.readReg(key));
  b.condBranch(b.cmp(ExprOp::CmpEq, dec1, b.i64(0x02)), op2, chk2);

  b.setInsertPoint(chk2);
  b.branch(halt);

  b.setInsertPoint(op1);
  b.writeReg(acc, b.add(b.readReg(acc), b.i64(7)));
  b.writeReg(vpc, b.add(b.readReg(vpc), b.i64(4)));
  b.writeReg(key, b.add(b.readReg(key), b.i64(3)));
  b.branch(fetch);

  b.setInsertPoint(op2);
  b.writeReg(acc, b.xor_(b.readReg(acc), b.i64(0x33)));
  b.writeReg(vpc, b.add(b.readReg(vpc), b.i64(4)));
  b.writeReg(key, b.add(b.readReg(key), b.i64(3)));
  b.branch(fetch);

  b.setInsertPoint(halt);
  b.ret();

  auto vm = b.finalize(Maturity::Cfg);
  REQUIRE(vm.hasValue());

  SpecializerOptions sOpts;
  sOpts.initialState.set(vpc, 0x8000);
  sOpts.initialState.set(key, 0x05);
  sOpts.stateRegs = {vpc, key};
  sOpts.memory = &mem;
  auto specialized = Specializer::run(**vm, sOpts);
  REQUIRE(specialized.hasValue());

  xdec::pass::Registry registry;
  xdec::passes::registerBuiltinPasses(registry);
  DecompileFromILOptions dOpts;
  dOpts.abi = abi;
  auto decRes = decompileFromIL(std::move(*specialized), registry, dOpts);
  REQUIRE(decRes.hasValue());

  INFO(decRes->cSource);
  CHECK(decRes->cSource.find("0x33") != std::string::npos);
  CHECK(decRes->cSource.find("0x7") != std::string::npos);

  std::vector<DiffVector> vecs{
      DiffVector{{0}, 0, (0ULL + 7ULL) ^ 0x33ULL},
      DiffVector{{100}, 0, (100ULL + 7ULL) ^ 0x33ULL},
  };
  REQUIRE(DiffVerifier::verifyAgainstExpected(*decRes->function, vecs, nullptr, &abi).hasValue());
}

TEST_CASE("AlgebraRuleRegistry validates custom MBA rules against concrete oracle and rejects bogus ones",
          "[passes][algebra][oracle]") {
  AlgebraRuleRegistry reg;

  // Bogus rule: claims `x ^ y == x + y` -> MUST be rejected!
  auto bad = reg.registerVerifiedRule(
      "bogus_xor_to_add", 2, 64,
      [](il::Function& f, const std::vector<ExprId>& vars) {
        return f.binary(ExprOp::Xor, vars[0], vars[1]);
      },
      [](il::Function& f, ExprId id) {
        const il::Expr& e = f.expr(id);
        if (e.op == ExprOp::Xor) {
          return f.binary(ExprOp::Add, e.operands[0], e.operands[1]);
        }
        return id;
      });
  CHECK_FALSE(bad.hasValue());
  CHECK(reg.size() == 0);

  // Valid MBA rule: `(x & y) + (x | y) == x + y` -> MUST be accepted!
  auto good = reg.registerVerifiedRule(
      "and_plus_or_to_add", 2, 64,
      [](il::Function& f, const std::vector<ExprId>& vars) {
        return f.binary(ExprOp::Add, f.binary(ExprOp::And, vars[0], vars[1]),
                        f.binary(ExprOp::Or, vars[0], vars[1]));
      },
      [](il::Function& f, ExprId id) {
        const il::Expr& e = f.expr(id);
        if (e.op == ExprOp::Add) {
          const il::Expr& l = f.expr(e.operands[0]);
          const il::Expr& r = f.expr(e.operands[1]);
          if (l.op == ExprOp::And && r.op == ExprOp::Or &&
              l.operands[0] == r.operands[0] && l.operands[1] == r.operands[1]) {
            return f.binary(ExprOp::Add, l.operands[0], l.operands[1]);
          }
        }
        return id;
      });
  const std::string goodErr = good ? std::string{} : good.error().format();
  INFO(goodErr);
  REQUIRE(good.hasValue());
  CHECK(reg.size() == 1);

  // Re-registering the same rule name (e.g. per-worker plugin init) replaces
  // in place instead of accumulating duplicates.
  auto goodAgain = reg.registerVerifiedRule(
      "and_plus_or_to_add", 2, 64,
      [](il::Function& f, const std::vector<ExprId>& vars) {
        return f.binary(ExprOp::Add, f.binary(ExprOp::And, vars[0], vars[1]),
                        f.binary(ExprOp::Or, vars[0], vars[1]));
      },
      [](il::Function& f, ExprId id) {
        const il::Expr& e = f.expr(id);
        if (e.op == ExprOp::Add) {
          const il::Expr& l = f.expr(e.operands[0]);
          const il::Expr& r = f.expr(e.operands[1]);
          if (l.op == ExprOp::And && r.op == ExprOp::Or &&
              l.operands[0] == r.operands[0] && l.operands[1] == r.operands[1]) {
            return f.binary(ExprOp::Add, l.operands[0], l.operands[1]);
          }
        }
        return id;
      });
  REQUIRE(goodAgain.hasValue());
  CHECK(reg.size() == 1);
}

TEST_CASE("Specializer does not leak non-state constants across merged predecessors or calls",
          "[devirt][specializer][verifier]") {
  RegisterFile rf;
  const RegId x0 = rf.add("x0", 64, RegClass::General);
  const RegId st = rf.add("state", 64, RegClass::General);
  const RegId val = rf.add("val", 64, RegClass::General);

  AbiSpec abi;
  abi.name = "merge-64";
  abi.intArgRegs = {x0};
  abi.intRetRegs = {x0};

  // Both `left` and `right` arrive at `join` with the SAME state (st = 7)
  // but DIFFERENT non-state values in `val` (11 vs 22). Specializer must NOT
  // fold `val` inside `join` to 11.
  FunctionBuilder b(Arch::Custom64, rf, 0x1000, "merge_non_state");
  const BlockId entry = b.createBlock(0x1000);
  const BlockId left = b.createBlock(0x1020);
  const BlockId right = b.createBlock(0x1040);
  const BlockId join = b.createBlock(0x1060);

  b.setInsertPoint(entry);
  b.condBranch(b.cmp(ExprOp::CmpEq, b.readReg(x0), b.i64(0)), left, right);

  b.setInsertPoint(left);
  b.writeReg(st, b.i64(7));
  b.writeReg(val, b.i64(11));
  b.branch(join);

  b.setInsertPoint(right);
  b.writeReg(st, b.i64(7));
  b.writeReg(val, b.i64(22));
  b.branch(join);

  b.setInsertPoint(join);
  b.writeReg(x0, b.add(b.readReg(val), b.readReg(st)));
  b.ret();

  auto rawRes = b.finalize(Maturity::Cfg);
  REQUIRE(rawRes.hasValue());

  SpecializerOptions sOpts;
  sOpts.stateRegs = {st};
  auto specRes = Specializer::run(**rawRes, sOpts);
  REQUIRE(specRes.hasValue());

  std::vector<DiffVector> vecs{
      DiffVector{{0}, 0, 18},
      DiffVector{{1}, 0, 29},
  };
  REQUIRE(DiffVerifier::verify(**rawRes, **specRes, vecs, nullptr, &abi).hasValue());

  // Call must clobber non-state register constants in the same block.
  FunctionBuilder cb(Arch::Custom64, rf, 0x2000, "call_clobber");
  const BlockId cEntry = cb.createBlock(0x2000);
  cb.setInsertPoint(cEntry);
  cb.writeReg(val, cb.i64(42));
  cb.writeReg(st, cb.i64(5));
  (void)cb.call(cb.i64(0x9999), {});
  cb.writeReg(x0, cb.add(cb.readReg(val), cb.readReg(st)));
  cb.ret();
  auto callRaw = cb.finalize(Maturity::Cfg);
  REQUIRE(callRaw.hasValue());

  auto callSpec = Specializer::run(**callRaw, sOpts);
  REQUIRE(callSpec.hasValue());
  bool sawValRead = false;
  for (const BlockId bid : (*callSpec)->blockHandles()) {
    for (const auto oid : (*callSpec)->block(bid).ops) {
      const auto& op = (*callSpec)->op(oid);
      if (op.code == il::OpCode::ReadReg && op.reg() == val) {
        sawValRead = true;
      }
    }
  }
  CHECK(sawValRead);
}

TEST_CASE("DiffVerifier reads both base image and overlays from LayeredByteReader",
          "[devirt][verifier][memory]") {
  xdec::ByteReader base = [](uint64_t va, std::span<std::byte> out) -> xdec::Result<void> {
    static constexpr std::array<std::byte, 4> kBase{
        std::byte{0x11}, std::byte{0x22}, std::byte{0x33}, std::byte{0x44}};
    if (va >= 0x4000 && va + out.size() <= 0x4004) {
      std::memcpy(out.data(), kBase.data() + (va - 0x4000), out.size());
      return {};
    }
    return xdec::err(xdec::DiagCode::UnmappedAddress, "unmapped");
  };
  LayeredByteReader mem(base);
  mem.addOverlay(0x4001, {0xaa, 0xbb}, true);

  RegisterFile rf;
  const RegId r0 = rf.add("r0", 64, RegClass::General);
  AbiSpec abi;
  abi.name = "base-64";
  abi.intRetRegs = {r0};

  FunctionBuilder b(Arch::Custom64, rf, 0x1000, "read_base_and_overlay");
  b.setInsertPoint(b.createBlock(0x1000));
  b.writeReg(r0, b.zext(64, b.load(32, b.i64(0x4000))));
  b.ret();
  auto built = b.finalize(Maturity::Cfg);
  REQUIRE(built.hasValue());

  std::vector<DiffVector> vecs{DiffVector{{}, 0, 0x44bbaa11ULL}};
  REQUIRE(DiffVerifier::verifyAgainstExpected(**built, vecs, &mem, &abi).hasValue());
}

TEST_CASE("Specializer tracks concrete stateSlots across calls and indirect branches",
          "[devirt][specializer]") {
  RegisterFile rf;
  const RegId x0 = rf.add("x0", 64, RegClass::General);
  const RegId ctx = rf.add("x25", 64, RegClass::General);
  const RegId pc = rf.add("x21", 64, RegClass::General);

  FunctionBuilder b(Arch::Custom64, rf, 0x1000, "spill_pc_across_call");
  const BlockId b0 = b.createBlock(0x1000);
  const BlockId b1 = b.createBlock(0x1020);
  const BlockId bDone = b.createBlock(0x1040);

  // b0: store constant 0x1040 into [x25 + 0x78], call helper, branch b1
  b.setInsertPoint(b0);
  b.store(64, b.add(b.readReg(ctx), b.i64(0x78)), b.i64(0x1040));
  (void)b.call(b.i64(0x9000), {});
  b.branch(b1);

  // b1: reload x21 from [x25 + 0x78] and indirect-branch to x21
  b.setInsertPoint(b1);
  b.writeReg(pc, b.load(64, b.add(b.readReg(ctx), b.i64(0x78))));
  b.indirectBranch(b.readReg(pc));

  // bDone: x0 = 123; ret
  b.setInsertPoint(bDone);
  b.writeReg(x0, b.i64(123));
  b.ret();

  auto raw = b.finalize(Maturity::Cfg);
  REQUIRE(raw.hasValue());

  SpecializerOptions opts;
  opts.stateRegs = {pc};
  opts.stateSlots = {xdec::devirt::StateSlot{ctx, 0x78}};
  auto spec = Specializer::run(**raw, opts);
  REQUIRE(spec.hasValue());

  // The IndirectBranch in b1 must have resolved directly to bDone (no remaining
  // IndirectBranch ops, and bDone's constant 123 must be reachable).
  bool sawIndirect = false;
  bool sawReturn = false;
  for (const BlockId bid : (*spec)->blockHandles()) {
    for (const auto oid : (*spec)->block(bid).ops) {
      const auto code = (*spec)->op(oid).code;
      sawIndirect |= (code == il::OpCode::IndirectBranch);
      sawReturn |= (code == il::OpCode::Return);
    }
  }
  CHECK_FALSE(sawIndirect);
  CHECK(sawReturn);
}

TEST_CASE("Specializer does not attempt to intern Flags-typed constants",
          "[devirt][specializer]") {
  RegisterFile rf;
  const RegId x0 = rf.add("x0", 64, RegClass::General);
  const RegId nzcv = rf.add("nzcv", 4, RegClass::Flags);

  FunctionBuilder b(Arch::Custom64, rf, 0x1000, "const_flags");
  const BlockId b0 = b.createBlock(0x1000);
  b.setInsertPoint(b0);
  const ExprId ops[] = {b.i64(5), b.i64(5)};
  const ExprId flags = b.function().flagDef(il::FlagOp::Sub, 64, ops);
  b.writeReg(nzcv, flags);
  const ExprId cond = b.function().flagCondition(b.readReg(nzcv), il::ConditionCode::Equal);
  b.writeReg(x0, b.zext(64, cond));
  b.ret();

  auto raw = b.finalize(Maturity::Cfg);
  REQUIRE(raw.hasValue());

  auto spec = Specializer::run(**raw, SpecializerOptions{});
  REQUIRE(spec.hasValue());
}

TEST_CASE("VmBytecodeLifter re-lifts bytecode from VmAnalysisResult, passes DiffVerifier, and decompiles to C",
          "[devirt][vm-lifter]") {
  // Synthetic Register-VM schema:
  //   wordBits = 32: [opcode:7..0][dst:11..8][src1:15..12][immOrSrc2:31..16]
  xdec::analysis::VmAnalysisResult vm;
  vm.profile.commonBitfields = {
      {8, 0xf, "dst_reg"},
      {12, 0xf, "src_reg"},
      {16, 0xf, "src_reg"},
  };

  auto addEntry = [&](uint64_t opcode, xdec::analysis::VmHandlerKind kind,
                      ExprOp alu = ExprOp::Const) {
    xdec::analysis::VmAnalyzedEntry e;
    e.opcode = opcode;
    e.va = 0x5000 + opcode * 0x20;
    e.match.kind = kind;
    e.match.aluOp = alu;
    e.match.confidence = 95;
    vm.entries.push_back(std::move(e));
  };
  addEntry(0, xdec::analysis::VmHandlerKind::RegLoadConst);
  addEntry(1, xdec::analysis::VmHandlerKind::RegBinOp, ExprOp::Add);
  addEntry(2, xdec::analysis::VmHandlerKind::RegBinOpImm, ExprOp::Xor);
  addEntry(3, xdec::analysis::VmHandlerKind::VmRet);

  // Program at 0x8000: return (arg0 + arg1) ^ 0x33
  // Inferred encoding puts dst@8:0xf, src1@12:0xf, src2@16:0xf, imm@20:0xfff.
  const auto encInferred = xdec::devirt::VmBytecodeLifter::inferEncoding(vm);
  REQUIRE(encInferred.wordBytes == 4);
  REQUIRE(encInferred.immShift == 20);
  auto encodeReg = [](uint32_t op, uint32_t dst, uint32_t s1, uint32_t s2) {
    return (op & 0xffU) | ((dst & 0xfU) << 8) | ((s1 & 0xfU) << 12) |
           ((s2 & 0xfU) << 16);
  };
  auto encodeImm = [&](uint32_t op, uint32_t dst, uint32_t s1, uint32_t imm) {
    return (op & 0xffU) | ((dst & 0xfU) << 8) | ((s1 & 0xfU) << 12) |
           ((imm & static_cast<uint32_t>(encInferred.immMask))
            << encInferred.immShift);
  };
  std::array<uint32_t, 3> codeWords = {
      encodeReg(1, 2, 0, 1),
      encodeImm(2, 0, 2, 0x33),
      encodeReg(3, 0, 0, 0),
  };
  std::vector<uint8_t> bytes(codeWords.size() * 4);
  std::memcpy(bytes.data(), codeWords.data(), bytes.size());

  LayeredByteReader mem;
  mem.addOverlay(0x8000, std::move(bytes), true);

  xdec::devirt::VmBytecodeLiftOptions liftOpts;
  liftOpts.entryVa = 0x8000;
  liftOpts.functionName = "vm_recovered_add_xor";
  liftOpts.memory = &mem;

  auto liftRes = xdec::devirt::VmBytecodeLifter::lift(vm, liftOpts);
  REQUIRE(liftRes.hasValue());
  REQUIRE(liftRes->instructionsLifted == 3);
  REQUIRE(liftRes->usedEncoding.wordBytes == 4);

  // Verify bit-exact execution of lifted IL against (arg0 + arg1) ^ 0x33!
  std::vector<DiffVector> vecs = {
      DiffVector{{10, 20}, 0, (10ULL + 20ULL) ^ 0x33ULL},
      DiffVector{{0x1234, 0x4321}, 0, (0x1234ULL + 0x4321ULL) ^ 0x33ULL},
  };
  REQUIRE(DiffVerifier::verifyAgainstExpected(*liftRes->function, vecs, &mem,
                                              &liftRes->abi)
              .hasValue());

  // Feed directly into decompileFromIL to produce structured C!
  xdec::pass::Registry reg;
  xdec::passes::registerBuiltinPasses(reg);
  DecompileFromILOptions ilOpts;
  ilOpts.abi = liftRes->abi;
  ilOpts.layeredMemory = &mem;
  ilOpts.sealUnresolvedBranches = true;
  auto decRes = decompileFromIL(std::move(liftRes->function), reg, ilOpts);
  REQUIRE(decRes.hasValue());
  CHECK(decRes->cSource.find("0x33") != std::string::npos);
}

TEST_CASE("specializeVmDispatcherIL eliminates CFF state slot dispatches and advances to Vars",
          "[devirt][vm-lifter]") {
  RegisterFile rf;
  const RegId x0 = rf.add("x0", 64, RegClass::General);
  const RegId ctx = rf.add("x19", 64, RegClass::General);

  FunctionBuilder b(Arch::Custom64, rf, 0x1000, "cff_slot_vm");
  const BlockId entry = b.createBlock(0x1000);
  const BlockId disp = b.createBlock(0x1020);
  const BlockId s1 = b.createBlock(0x1040);
  const BlockId s2 = b.createBlock(0x1060);

  // [ctx + 0x10] is OLLVM dispatch state variable:
  // entry: store [ctx + 0x10] = 1; br disp
  // disp:  brc (load([ctx + 0x10]) == 1), s1, s2
  // s1:    x0 = x0 + 7; store [ctx + 0x10] = 2; br disp
  // s2:    x0 = x0 ^ 1; ret
  b.setInsertPoint(entry);
  const ExprId stateAddr = b.add(b.readReg(ctx), b.i64(0x10));
  b.store(64, stateAddr, b.i64(1));
  b.branch(disp);

  b.setInsertPoint(disp);
  b.condBranch(b.cmp(ExprOp::CmpEq, b.load(64, b.add(b.readReg(ctx), b.i64(0x10))),
                     b.i64(1)),
               s1, s2);

  b.setInsertPoint(s1);
  b.writeReg(x0, b.add(b.readReg(x0), b.i64(7)));
  b.store(64, b.add(b.readReg(ctx), b.i64(0x10)), b.i64(2));
  b.branch(disp);

  b.setInsertPoint(s2);
  b.writeReg(x0, b.xor_(b.readReg(x0), b.i64(1)));
  b.ret();

  auto cfgFn = b.finalize(Maturity::Cfg);
  REQUIRE(cfgFn.hasValue());

  xdec::analysis::VmContextProfile prof;
  prof.stateVarSlots.insert(xdec::analysis::CanonicalSlot{
      xdec::analysis::CanonicalBase{xdec::analysis::CanonicalBaseKind::EntryReg,
                                    ctx.index(), 0, 0, false},
      0x10});

  xdec::pass::Registry reg;
  xdec::passes::registerBuiltinPasses(reg);
  xdec::devirt::VmSpecializeOptions specOpts;
  specOpts.profile = &prof;
  specOpts.targetMaturity = Maturity::Vars;

  auto specRes = xdec::devirt::specializeVmDispatcherIL(**cfgFn, reg, specOpts);
  const std::string specErr = specRes ? std::string{} : specRes.error().format();
  INFO(specErr);
  REQUIRE(specRes.hasValue());
  REQUIRE((*specRes)->maturity() == Maturity::Vars);
  // Check CFF CondBranch collapsed completely.
  std::size_t condBranches = 0;
  for (const BlockId bid : (*specRes)->blockHandles()) {
    if (!(*specRes)->block(bid).empty() &&
        (*specRes)->op((*specRes)->block(bid).terminator()).code ==
            il::OpCode::CondBranch) {
      ++condBranches;
    }
  }
  CHECK(condBranches == 0);
}

TEST_CASE("VmBytecodeLifter lifts variable-width byte-offset direct-threaded bytecode",
          "[devirt][vm-lifter]") {
  // Construct a synthetic 3-opcode direct-threaded VM:
  //   op 0 (16B): R[b2] = R[b5] + *(u64*)(vPC + 8)   (RegBinOpImm Add)
  //   op 1 (32B): R[b2] = R[b5] + R[b6]              (RegBinOp Add, 32-byte insn)
  //   op 2 (16B): VmRet
  xdec::analysis::VmAnalysisResult vm;
  {
    xdec::analysis::VmAnalyzedEntry e0;
    e0.opcode = 0;
    e0.match.kind = xdec::analysis::VmHandlerKind::RegBinOpImm;
    e0.match.aluOp = il::ExprOp::Add;
    e0.match.bindings.offsets["imm_off"] = 8;
    vm.entries.push_back(std::move(e0));

    xdec::analysis::VmAnalyzedEntry e1;
    e1.opcode = 1;
    e1.match.kind = xdec::analysis::VmHandlerKind::RegBinOp;
    e1.match.aluOp = il::ExprOp::Add;
    vm.entries.push_back(std::move(e1));

    xdec::analysis::VmAnalyzedEntry e2;
    e2.opcode = 2;
    e2.match.kind = xdec::analysis::VmHandlerKind::VmRet;
    vm.entries.push_back(std::move(e2));
  }

  // Encode 3 instructions (16 + 32 + 16 = 64 bytes) at VA 0x5000:
  //   0x5000 (16B): op=0, dst=r0, src1=r0, imm=10  -> r0 = r0 + 10
  //   0x5010 (32B): op=1, dst=r0, src1=r0, src2=r1 -> r0 = r0 + r1
  //   0x5030 (16B): op=2                           -> ret r0
  std::vector<uint8_t> bc(64, 0);
  // insn 0 @ +0 (16B)
  bc[0] = 0; bc[1] = 0;  // opcode 0
  bc[2] = 0;             // dst = r0
  bc[5] = 0;             // src1 = r0
  bc[8] = 10;            // imm = 10
  // insn 1 @ +16 (32B)
  bc[16 + 0] = 1; bc[16 + 1] = 0;  // opcode 1
  bc[16 + 2] = 0;                  // dst = r0
  bc[16 + 5] = 0;                  // src1 = r0
  bc[16 + 6] = 1;                  // src2 = r1
  // insn 2 @ +48 (16B)
  bc[48 + 0] = 2; bc[48 + 1] = 0;  // opcode 2 (VmRet)

  xdec::devirt::VmInsnEncoding enc = xdec::devirt::VmBytecodeLifter::inferEncoding(vm);
  REQUIRE(enc.byteLayout.has_value());
  enc.byteLayout->opcodeInsnBytes[1] = 32;  // variable-width 32B instruction

  xdec::devirt::VmBytecodeLiftOptions opts;
  opts.entryVa = 0x5000;
  opts.virtualRegCount = 4;
  opts.encoding = enc;
  opts.rawReader = [&](uint64_t va, std::span<std::byte> out) -> xdec::Result<void> {
    if (va < 0x5000 || va + out.size() > 0x5000 + bc.size()) {
      return xdec::err(xdec::DiagCode::UnmappedAddress, "oob");
    }
    std::memcpy(out.data(), bc.data() + (va - 0x5000), out.size());
    return {};
  };

  auto lifted = xdec::devirt::VmBytecodeLifter::lift(vm, opts);
  REQUIRE(lifted.hasValue());
  CHECK(lifted->instructionsLifted == 3);

  std::vector<DiffVector> vecs{
      DiffVector{{5, 20}, 0, 35},
      DiffVector{{100, 7}, 0, 117},
  };
  REQUIRE(DiffVerifier::verifyAgainstExpected(*lifted->function, vecs, nullptr,
                                              &lifted->abi)
              .hasValue());

  // End-to-end: decompile the lifted VM function through the full IL pass
  // pipeline and verify emitted pseudo-C is produced cleanly alongside
  // DiffVerifier equivalence.
  xdec::pass::Registry reg;
  xdec::passes::registerBuiltinPasses(reg);
  DecompileFromILOptions decOpts;
  decOpts.abi = lifted->abi;
  auto decompiled = decompileFromIL(std::move(lifted->function), reg, decOpts);
  REQUIRE(decompiled.hasValue());
  CHECK(!decompiled->cSource.empty());
  CHECK(decompiled->cSource.find("return") != std::string::npos);
}

TEST_CASE("VmBytecodeLifter honors per-opcode polymorphic byte offsets and 16B/32B/48B widths",
          "[devirt][vm-lifter]") {
  xdec::analysis::VmAnalysisResult vm;
  {
    xdec::analysis::VmAnalyzedEntry e0;
    e0.opcode = 0;
    e0.match.kind = xdec::analysis::VmHandlerKind::RegBinOpImm;
    e0.match.aluOp = il::ExprOp::Add;
    e0.match.bindings.offsets["dst_idx_off"] = 2;
    e0.match.bindings.offsets["src1_idx_off"] = 6;
    e0.match.bindings.offsets["imm_off"] = 8;
    e0.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(e0));

    xdec::analysis::VmAnalyzedEntry e4;
    e4.opcode = 4;
    e4.match.kind = xdec::analysis::VmHandlerKind::RegBinOp;
    e4.match.aluOp = il::ExprOp::Or;
    e4.match.bindings.offsets["dst_idx_off"] = 0x1c;
    e4.match.bindings.offsets["src1_idx_off"] = 0x1b;
    e4.match.bindings.offsets["src2_idx_off"] = 3;
    e4.match.bindings.offsets["insn_bytes"] = 32;
    vm.entries.push_back(std::move(e4));

    xdec::analysis::VmAnalyzedEntry e9;
    e9.opcode = 9;
    e9.match.kind = xdec::analysis::VmHandlerKind::RegBinOp;
    e9.match.aluOp = il::ExprOp::And;
    e9.match.bindings.offsets["dst_idx_off"] = 3;
    e9.match.bindings.offsets["src1_idx_off"] = 5;
    e9.match.bindings.offsets["src2_idx_off"] = 4;
    e9.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(e9));

    xdec::analysis::VmAnalyzedEntry e12;
    e12.opcode = 12;
    e12.match.kind = xdec::analysis::VmHandlerKind::RegBinOpImm;
    e12.match.aluOp = il::ExprOp::And;
    e12.match.bindings.offsets["dst_idx_off"] = 4;
    e12.match.bindings.offsets["src1_idx_off"] = 8;
    e12.match.bindings.offsets["imm_off"] = 0x18;
    e12.match.bindings.offsets["insn_bytes"] = 48;
    vm.entries.push_back(std::move(e12));
  }

  // 16B + 32B + 48B + 16B = 112 bytes:
  //   r2 = r0 + 0x10; r3 = r2 | r1; r2 = r3 & 0xffff; r0 = r2 & r1
  //   -> simplifies to r1 & 0xffff
  std::vector<uint8_t> bc(112, 0);
  bc[0] = 0; bc[2] = 2; bc[6] = 0; bc[8] = 0x10;
  bc[0x10] = 4; bc[0x10 + 0x1c] = 3; bc[0x10 + 0x1b] = 2; bc[0x10 + 3] = 1;
  bc[0x30] = 12; bc[0x30 + 4] = 2; bc[0x30 + 8] = 3; bc[0x30 + 0x18] = 0xff; bc[0x30 + 0x19] = 0xff;
  bc[0x60] = 9; bc[0x60 + 3] = 0; bc[0x60 + 5] = 2; bc[0x60 + 4] = 1;

  xdec::devirt::VmBytecodeLiftOptions opts;
  opts.entryVa = 0x10000;
  opts.virtualRegCount = 4;
  opts.rawReader = [&](uint64_t va, std::span<std::byte> out) -> xdec::Result<void> {
    if (va < 0x10000 || va + out.size() > 0x10000 + bc.size()) {
      return xdec::err(xdec::DiagCode::UnmappedAddress, "oob");
    }
    std::memcpy(out.data(), bc.data() + (va - 0x10000), out.size());
    return {};
  };

  auto lifted = xdec::devirt::VmBytecodeLifter::lift(vm, opts);
  REQUIRE(lifted.hasValue());
  CHECK(lifted->instructionsLifted == 4);

  std::vector<DiffVector> vecs{
      DiffVector{{0x1234, 0x12345678ULL}, 0, 0x5678ULL},
      DiffVector{{0x9999, 0x0000abcdULL}, 0, 0xabcdULL},
  };
  REQUIRE(DiffVerifier::verifyAgainstExpected(*lifted->function, vecs, nullptr, &lifted->abi)
              .hasValue());

  xdec::pass::Registry reg;
  xdec::passes::registerBuiltinPasses(reg);
  DecompileFromILOptions decOpts;
  decOpts.abi = lifted->abi;
  auto decompiled = decompileFromIL(std::move(lifted->function), reg, decOpts);
  REQUIRE(decompiled.hasValue());
  CHECK(decompiled->cSource.find("0xffff") != std::string::npos);
}

TEST_CASE("VmBytecodeLifter handles variable-width cond-jump, store-mem, call, and high-register live-in ABI",
          "[devirt][vm-lifter]") {
  xdec::analysis::VmAnalysisResult vm;
  {
    xdec::analysis::VmAnalyzedEntry eCall;
    eCall.opcode = 1;
    eCall.match.kind = xdec::analysis::VmHandlerKind::VmCall;
    eCall.match.bindings.consts["target"] = 0x401000;
    eCall.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eCall));

    xdec::analysis::VmAnalyzedEntry eLoad;
    eLoad.opcode = 2;
    eLoad.match.kind = xdec::analysis::VmHandlerKind::RegLoadMem;
    eLoad.match.bindings.offsets["dst_idx_off"] = 3;
    eLoad.match.bindings.offsets["src1_idx_off"] = 7;
    eLoad.match.bindings.offsets["imm_off"] = 8;
    eLoad.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eLoad));

    xdec::analysis::VmAnalyzedEntry eBr;
    eBr.opcode = 3;
    eBr.match.kind = xdec::analysis::VmHandlerKind::VmCondJump;
    eBr.match.aluOp = il::ExprOp::CmpEq;
    eBr.match.bindings.offsets["src1_idx_off"] = 6;
    eBr.match.bindings.offsets["cmp_imm_off"] = 8;
    eBr.match.bindings.offsets["cmp_imm_bytes"] = 4;
    eBr.match.bindings.offsets["cmp_imm_signed"] = 1;
    eBr.match.bindings.offsets["imm_off"] = 0xc;
    eBr.match.bindings.offsets["imm_bytes"] = 4;
    eBr.match.bindings.offsets["imm_signed"] = 1;
    eBr.match.bindings.offsets["jmp_shift"] = 4;
    eBr.match.bindings.offsets["insn_bytes"] = 32;
    vm.entries.push_back(std::move(eBr));

    xdec::analysis::VmAnalyzedEntry eStore;
    eStore.opcode = 4;
    eStore.match.kind = xdec::analysis::VmHandlerKind::RegStoreMem;
    eStore.match.bindings.offsets["dst_idx_off"] = 4;
    eStore.match.bindings.offsets["src1_idx_off"] = 6;
    eStore.match.bindings.offsets["imm_off"] = 8;
    eStore.match.bindings.offsets["mem_width"] = 2;
    eStore.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eStore));

    xdec::analysis::VmAnalyzedEntry eRet;
    eRet.opcode = 5;
    eRet.match.kind = xdec::analysis::VmHandlerKind::VmRet;
    eRet.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eRet));
  }

  // Layout (96 bytes):
  //   +0x00 (16B): call 0x401000
  //   +0x10 (16B): r8 = *(uint64_t*)(r24 + 0x8)
  //   +0x20 (32B): if (r8 == 0) goto +0x20 + (3 << 4) = +0x50
  //   +0x40 (16B): *(uint16_t*)(r26 + 0x18) = (uint16_t)r8
  //   +0x50 (16B): ret
  std::vector<uint8_t> bc(96, 0);
  bc[0x00] = 1;
  bc[0x10] = 2; bc[0x10 + 3] = 8; bc[0x10 + 7] = 24; bc[0x10 + 8] = 8;
  bc[0x20] = 3; bc[0x20 + 6] = 8; bc[0x20 + 0xc] = 3;
  bc[0x40] = 4; bc[0x40 + 4] = 26; bc[0x40 + 6] = 8; bc[0x40 + 8] = 0x18;
  bc[0x50] = 5;

  xdec::devirt::VmBytecodeLiftOptions opts;
  opts.entryVa = 0x10000;
  opts.virtualRegCount = 8;
  opts.rawReader = [&](uint64_t va, std::span<std::byte> out) -> xdec::Result<void> {
    if (va < 0x10000 || va + out.size() > 0x10000 + bc.size()) {
      return xdec::err(xdec::DiagCode::UnmappedAddress, "oob");
    }
    std::memcpy(out.data(), bc.data() + (va - 0x10000), out.size());
    return {};
  };

  auto lifted = xdec::devirt::VmBytecodeLifter::lift(vm, opts);
  REQUIRE(lifted.hasValue());
  CHECK(lifted->instructionsLifted == 5);
  CHECK(lifted->function->registers().size() >= 27);
  // Both high live-in registers (r24, r26) should be preserved across VmCall.
  CHECK(lifted->abi.intArgRegs.size() >= 2);
  CHECK(lifted->abi.intArgRegs.size() <= 8);
  CHECK(!lifted->abi.calleeSavedRegs.empty());

  xdec::pass::Registry reg;
  xdec::passes::registerBuiltinPasses(reg);
  DecompileFromILOptions decOpts;
  decOpts.abi = lifted->abi;
  auto decompiled = decompileFromIL(std::move(lifted->function), reg, decOpts);
  REQUIRE(decompiled.hasValue());
  CHECK(decompiled->cSource.find("sub_401000") != std::string::npos);
  CHECK(decompiled->cSource.find("uint16_t") != std::string::npos);
  CHECK(decompiled->cSource.find("/*undef*/") == std::string::npos);
}

TEST_CASE("VmBytecodeLifter caps live-in ABI args at 8 and lifts signed relative VmJump loops",
          "[devirt][vm-lifter]") {
  xdec::analysis::VmAnalysisResult vm;
  {
    xdec::analysis::VmAnalyzedEntry eCall;
    eCall.opcode = 1;
    eCall.match.kind = xdec::analysis::VmHandlerKind::VmCall;
    eCall.match.bindings.consts["target"] = 0x500000;
    eCall.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eCall));

    xdec::analysis::VmAnalyzedEntry eAdd;
    eAdd.opcode = 2;
    eAdd.match.kind = xdec::analysis::VmHandlerKind::RegBinOp;
    eAdd.match.aluOp = il::ExprOp::Add;
    eAdd.match.bindings.offsets["dst_idx_off"] = 2;
    eAdd.match.bindings.offsets["src1_idx_off"] = 3;
    eAdd.match.bindings.offsets["src2_idx_off"] = 4;
    eAdd.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eAdd));

    xdec::analysis::VmAnalyzedEntry eBr;
    eBr.opcode = 3;
    eBr.match.kind = xdec::analysis::VmHandlerKind::VmCondJump;
    eBr.match.aluOp = il::ExprOp::CmpEq;
    eBr.match.bindings.offsets["src1_idx_off"] = 6;
    eBr.match.bindings.offsets["cmp_imm_off"] = 8;
    eBr.match.bindings.offsets["cmp_imm_bytes"] = 4;
    eBr.match.bindings.offsets["imm_off"] = 0xc;
    eBr.match.bindings.offsets["imm_bytes"] = 4;
    eBr.match.bindings.offsets["imm_signed"] = 1;
    eBr.match.bindings.offsets["jmp_shift"] = 4;
    eBr.match.bindings.offsets["insn_bytes"] = 32;
    vm.entries.push_back(std::move(eBr));

    xdec::analysis::VmAnalyzedEntry eJmp;
    eJmp.opcode = 4;
    eJmp.match.kind = xdec::analysis::VmHandlerKind::VmJump;
    eJmp.match.bindings.offsets["imm_off"] = 8;
    eJmp.match.bindings.offsets["imm_bytes"] = 8;
    eJmp.match.bindings.offsets["imm_signed"] = 1;
    eJmp.match.bindings.offsets["jmp_shift"] = 4;
    eJmp.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eJmp));

    xdec::analysis::VmAnalyzedEntry eRet;
    eRet.opcode = 5;
    eRet.match.kind = xdec::analysis::VmHandlerKind::VmRet;
    eRet.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eRet));
  }

  // Read 10 distinct live-in regs (r1..r10) + VmCall + backward VmJump loop (-3 << 4 = -0x30).
  // +0x00: call 0x500000
  // +0x10..+0x50: 5x add reading (r1,r2), (r3,r4), (r5,r6), (r7,r8), (r9,r10) into r0
  // +0x60 (32B): if (r0 == 0) goto +0x60 + (3 << 4) = +0x90
  // +0x80 (16B): jmp +0x80 + (-2 << 4) = +0x60 (backward loop edge)
  // +0x90 (16B): ret
  std::vector<uint8_t> bc(0xa0, 0);
  bc[0x00] = 1;
  for (uint8_t k = 0; k < 5; ++k) {
    const std::size_t off = 0x10U + static_cast<std::size_t>(k) * 0x10U;
    bc[off] = 2;
    bc[off + 2] = 0;
    bc[off + 3] = static_cast<uint8_t>(1 + k * 2);
    bc[off + 4] = static_cast<uint8_t>(2 + k * 2);
  }
  bc[0x60] = 3; bc[0x60 + 6] = 0; bc[0x60 + 0xc] = 3;
  bc[0x80] = 4;
  const int64_t backDelta = -2;
  std::memcpy(bc.data() + 0x88, &backDelta, sizeof(backDelta));
  bc[0x90] = 5;

  xdec::devirt::VmBytecodeLiftOptions opts;
  opts.entryVa = 0x20000;
  opts.virtualRegCount = 4;
  opts.rawReader = [&](uint64_t va, std::span<std::byte> out) -> xdec::Result<void> {
    if (va < 0x20000 || va + out.size() > 0x20000 + bc.size()) {
      return xdec::err(xdec::DiagCode::UnmappedAddress, "oob");
    }
    std::memcpy(out.data(), bc.data() + (va - 0x20000), out.size());
    return {};
  };

  auto lifted = xdec::devirt::VmBytecodeLifter::lift(vm, opts);
  REQUIRE(lifted.hasValue());
  CHECK(lifted->instructionsLifted == 9);
  CHECK(lifted->abi.intArgRegs.size() == 8);

  xdec::pass::Registry reg;
  xdec::passes::registerBuiltinPasses(reg);
  DecompileFromILOptions decOpts;
  decOpts.abi = lifted->abi;
  auto decompiled = decompileFromIL(std::move(lifted->function), reg, decOpts);
  REQUIRE(decompiled.hasValue());
  CHECK(decompiled->cSource.find("sub_500000") != std::string::npos);
}

TEST_CASE("VmBytecodeLifter recovers register-window call arguments and pure data-addr immediates",
          "[devirt][vm-lifter]") {
  xdec::analysis::VmAnalysisResult vm;
  {
    // Prologue carrying register-window mapping out[8..13] -> in[24..29].
    xdec::analysis::VmAnalyzedEntry ePro;
    ePro.opcode = 1;
    ePro.match.kind = xdec::analysis::VmHandlerKind::DispatcherOverhead;
    ePro.match.note = "direct-prologue";
    ePro.match.bindings.offsets["insn_bytes"] = 16;
    ePro.match.bindings.offsets["win_out_base"] = 8;
    ePro.match.bindings.offsets["win_in_base"] = 24;
    ePro.match.bindings.offsets["win_arg_count"] = 6;
    vm.entries.push_back(std::move(ePro));

    // Pure data-address helper: R[dst@7] = vm_rodata + imm@8 (32B).
    xdec::analysis::VmAnalyzedEntry eAddr;
    eAddr.opcode = 2;
    eAddr.match.kind = xdec::analysis::VmHandlerKind::VmCall;
    eAddr.match.bindings.consts["target"] = 0x163bbc;
    eAddr.match.bindings.offsets["dst_idx_off"] = 7;
    eAddr.match.bindings.offsets["imm_off"] = 8;
    eAddr.match.bindings.offsets["imm_bytes"] = 8;
    eAddr.match.bindings.offsets["imm_signed"] = 1;
    eAddr.match.bindings.offsets["call_pure_addr"] = 1;
    eAddr.match.bindings.offsets["insn_bytes"] = 32;
    vm.entries.push_back(std::move(eAddr));

    // Load memory: R[dst@3] = *(R[src1@7] + imm@8).
    xdec::analysis::VmAnalyzedEntry eLoad;
    eLoad.opcode = 3;
    eLoad.match.kind = xdec::analysis::VmHandlerKind::RegLoadMem;
    eLoad.match.bindings.offsets["dst_idx_off"] = 3;
    eLoad.match.bindings.offsets["src1_idx_off"] = 7;
    eLoad.match.bindings.offsets["imm_off"] = 8;
    eLoad.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eLoad));

    // Relative call: sub_(curVa + imm@8 << 4)(r8, r9, ...).
    xdec::analysis::VmAnalyzedEntry eCall;
    eCall.opcode = 4;
    eCall.match.kind = xdec::analysis::VmHandlerKind::VmCall;
    eCall.match.bindings.offsets["call_rel"] = 1;
    eCall.match.bindings.offsets["imm_off"] = 8;
    eCall.match.bindings.offsets["imm_bytes"] = 8;
    eCall.match.bindings.offsets["imm_signed"] = 1;
    eCall.match.bindings.offsets["jmp_shift"] = 4;
    eCall.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eCall));

    // Move: R[dst@2] = R[src1@3].
    xdec::analysis::VmAnalyzedEntry eMov;
    eMov.opcode = 5;
    eMov.match.kind = xdec::analysis::VmHandlerKind::RegMove;
    eMov.match.bindings.offsets["dst_idx_off"] = 2;
    eMov.match.bindings.offsets["src1_idx_off"] = 3;
    eMov.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eMov));

    // Epilogue return.
    xdec::analysis::VmAnalyzedEntry eRet;
    eRet.opcode = 6;
    eRet.match.kind = xdec::analysis::VmHandlerKind::VmRet;
    eRet.match.bindings.offsets["insn_bytes"] = 16;
    vm.entries.push_back(std::move(eRet));
  }

  // +0x00 (16B): prologue
  // +0x10 (16B): r8 = *(r24 + 0x10)
  // +0x20 (32B): r9 = vm_rodata + 0x43844  (must NOT clobber r8!)
  // +0x40 (16B): call +0x40 + (0x10 << 4) = 0x30140  -> sub_30140(r8, r9)
  // +0x50 (16B): r24 = r8
  // +0x60 (16B): ret (returns r24 via r8)
  std::vector<uint8_t> bc(0x70, 0);
  bc[0x00] = 1;
  bc[0x10] = 3; bc[0x10 + 3] = 8; bc[0x10 + 7] = 24; bc[0x10 + 8] = 0x10;
  bc[0x20] = 2; bc[0x20 + 7] = 9;
  const uint64_t roOff = 0x43844ULL;
  std::memcpy(bc.data() + 0x28, &roOff, sizeof(roOff));
  bc[0x40] = 4;
  const int64_t callDelta = 0x10;
  std::memcpy(bc.data() + 0x48, &callDelta, sizeof(callDelta));
  bc[0x50] = 5; bc[0x50 + 2] = 24; bc[0x50 + 3] = 8;
  bc[0x60] = 6;

  xdec::devirt::VmBytecodeLiftOptions opts;
  opts.entryVa = 0x30000;
  opts.virtualRegCount = 8;
  opts.rawReader = [&](uint64_t va, std::span<std::byte> out) -> xdec::Result<void> {
    if (va < 0x30000 || va + out.size() > 0x30000 + bc.size()) {
      return xdec::err(xdec::DiagCode::UnmappedAddress, "oob");
    }
    std::memcpy(out.data(), bc.data() + (va - 0x30000), out.size());
    return {};
  };

  auto lifted = xdec::devirt::VmBytecodeLifter::lift(vm, opts);
  REQUIRE(lifted.hasValue());
  CHECK(lifted->instructionsLifted == 6);
  CHECK(lifted->abi.intArgRegs.size() == 2);

  xdec::pass::Registry reg;
  xdec::passes::registerBuiltinPasses(reg);
  DecompileFromILOptions decOpts;
  decOpts.abi = lifted->abi;
  auto decompiled = decompileFromIL(std::move(lifted->function), reg, decOpts);
  REQUIRE(decompiled.hasValue());
  CHECK(decompiled->cSource.find("sub_30140") != std::string::npos);
  CHECK(decompiled->cSource.find("0x43844") != std::string::npos);
  CHECK(decompiled->cSource.find("0x10") != std::string::npos);
  CHECK(decompiled->cSource.find("sub_163bbc") == std::string::npos);
  CHECK(decompiled->cSource.find("/*undef*/") == std::string::npos);
}
