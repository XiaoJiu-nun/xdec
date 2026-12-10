#include <catch2/catch_test_macros.hpp>

#include "xdec/analysis/il_pattern.h"
#include "xdec/il/function.h"
#include "xdec/il/register_file.h"

namespace {

using namespace xdec;

}  // namespace

TEST_CASE("classifyVmHandler recognizes Stack-VM binary ALU handlers with noise",
          "[analysis][il-pattern]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);

  il::Function fn(Arch::AArch64, rf, 0x2000);
  const il::BlockId entry = fn.createBlock(0x2000);
  fn.setEntryBlock(entry);

  const il::ExprId ctx = fn.entryReg(x0);
  const il::ExprId spSlot =
      fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x10));

  // Unrelated noise store (e.g., vPC advance) before and between stack ops.
  const il::ExprId pcSlot =
      fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x20));
  const il::ValueId vPc = fn.appendLoad(entry, 0x2000, i64, pcSlot);
  fn.appendStore(entry, 0x2004, i64, pcSlot,
                 fn.binary(il::ExprOp::Add, fn.valueRef(vPc),
                           fn.constant(i64, 4)));

  const il::ValueId vSp = fn.appendLoad(entry, 0x2008, i64, spSlot);
  const il::ExprId vSpExpr = fn.valueRef(vSp);

  // Store updated vSP first (reversed order vs template) to verify order-independence.
  fn.appendStore(entry, 0x200c, i64, spSlot,
                 fn.binary(il::ExprOp::Add, vSpExpr,
                           fn.constant(i64, static_cast<uint64_t>(-8))));

  const il::ExprId addr16 =
      fn.binary(il::ExprOp::Add, vSpExpr,
                fn.constant(i64, static_cast<uint64_t>(-16)));
  const il::ExprId addr8 =
      fn.binary(il::ExprOp::Add, vSpExpr,
                fn.constant(i64, static_cast<uint64_t>(-8)));
  const il::ValueId lhs = fn.appendLoad(entry, 0x2010, i64, addr16);
  const il::ValueId rhs = fn.appendLoad(entry, 0x2014, i64, addr8);
  const il::ExprId xorRes =
      fn.binary(il::ExprOp::Xor, fn.valueRef(lhs), fn.valueRef(rhs));
  fn.appendStore(entry, 0x2018, i64, addr16, xorRes);
  fn.appendReturn(entry, 0x201c);

  const analysis::VmHandlerMatch match = analysis::classifyVmHandler(fn);
  REQUIRE(match.kind == analysis::VmHandlerKind::StackBinOp);
  REQUIRE(match.aluOp == il::ExprOp::Xor);
  REQUIRE(match.bindings.offsets.at("sp_off") == 0x10);
  REQUIRE(match.bindings.exprs.at("ctx") == ctx);
}

TEST_CASE("classifyVmHandler recognizes StackPushConst and StackDup",
          "[analysis][il-pattern]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);

  SECTION("StackPushConst") {
    il::Function fn(Arch::AArch64, rf, 0x3000);
    const il::BlockId entry = fn.createBlock(0x3000);
    fn.setEntryBlock(entry);

    const il::ExprId ctx = fn.entryReg(x0);
    const il::ExprId spSlot =
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x8));
    const il::ValueId vSp = fn.appendLoad(entry, 0x3000, i64, spSlot);
    const il::ExprId vSpExpr = fn.valueRef(vSp);

    fn.appendStore(entry, 0x3004, i64, vSpExpr, fn.constant(i64, 0xdeadbeef));
    fn.appendStore(entry, 0x3008, i64, spSlot,
                   fn.binary(il::ExprOp::Add, vSpExpr, fn.constant(i64, 8)));
    fn.appendReturn(entry, 0x300c);

    const analysis::VmHandlerMatch match = analysis::classifyVmHandler(fn);
    REQUIRE(match.kind == analysis::VmHandlerKind::StackPushConst);
    REQUIRE(match.bindings.consts.at("imm") == 0xdeadbeef);
    REQUIRE(match.bindings.offsets.at("sp_off") == 0x8);
  }

  SECTION("StackDup") {
    il::Function fn(Arch::AArch64, rf, 0x3100);
    const il::BlockId entry = fn.createBlock(0x3100);
    fn.setEntryBlock(entry);

    const il::ExprId ctx = fn.entryReg(x0);
    const il::ValueId vSp = fn.appendLoad(entry, 0x3100, i64, ctx);
    const il::ExprId vSpExpr = fn.valueRef(vSp);
    const il::ValueId top = fn.appendLoad(
        entry, 0x3104, i64,
        fn.binary(il::ExprOp::Sub, vSpExpr, fn.constant(i64, 8)));

    fn.appendStore(entry, 0x3108, i64, vSpExpr, fn.valueRef(top));
    fn.appendStore(entry, 0x310c, i64, ctx,
                   fn.binary(il::ExprOp::Add, vSpExpr, fn.constant(i64, 8)));
    fn.appendReturn(entry, 0x3110);

    const analysis::VmHandlerMatch match = analysis::classifyVmHandler(fn);
    REQUIRE(match.kind == analysis::VmHandlerKind::StackDup);
    REQUIRE(match.bindings.offsets.at("sp_off") == 0);
  }
}

TEST_CASE("classifyVmHandler recognizes Register-VM binary ALU handlers",
          "[analysis][il-pattern]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);

  il::Function fn(Arch::AArch64, rf, 0x4000);
  const il::BlockId entry = fn.createBlock(0x4000);
  fn.setEntryBlock(entry);

  const il::ExprId ctx = fn.entryReg(x0);
  const il::ValueId src1 = fn.appendLoad(
      entry, 0x4000, i64,
      fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x18)));
  const il::ValueId src2 = fn.appendLoad(
      entry, 0x4004, i64,
      fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x20)));
  const il::ExprId res =
      fn.binary(il::ExprOp::Sub, fn.valueRef(src1), fn.valueRef(src2));
  fn.appendStore(entry, 0x4008, i64,
                 fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x10)),
                 res);
  fn.appendReturn(entry, 0x400c);

  const analysis::VmHandlerMatch match = analysis::classifyVmHandler(fn);
  REQUIRE(match.kind == analysis::VmHandlerKind::RegBinOp);
  REQUIRE(match.aluOp == il::ExprOp::Sub);
  REQUIRE(match.bindings.offsets.at("dst_off") == 0x10);
  REQUIRE(match.bindings.offsets.at("src1_off") == 0x18);
  REQUIRE(match.bindings.offsets.at("src2_off") == 0x20);
}

TEST_CASE("SubgraphPattern enforces shared capture equality and rejects mismatches",
          "[analysis][il-pattern]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::RegId x1 = rf.add("x1", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);

  il::Function fn(Arch::AArch64, rf, 0x5000);
  const il::BlockId entry = fn.createBlock(0x5000);
  fn.setEntryBlock(entry);

  // Two stores use DIFFERENT base pointers (`x0` vs `x1`), so a pattern
  // requiring the same `?ctx` must not match.
  const il::ExprId ctx0 = fn.entryReg(x0);
  const il::ExprId ctx1 = fn.entryReg(x1);
  const il::ValueId v1 = fn.appendLoad(
      entry, 0x5000, i64,
      fn.binary(il::ExprOp::Add, ctx0, fn.constant(i64, 0x10)));
  const il::ValueId v2 = fn.appendLoad(
      entry, 0x5004, i64,
      fn.binary(il::ExprOp::Add, ctx1, fn.constant(i64, 0x18)));
  fn.appendStore(entry, 0x5008, i64, ctx0,
                 fn.binary(il::ExprOp::Add, fn.valueRef(v1),
                           fn.valueRef(v2)));
  fn.appendReturn(entry, 0x500c);

  const analysis::VmHandlerMatch match = analysis::classifyVmHandler(fn);
  REQUIRE(match.kind == analysis::VmHandlerKind::Unknown);
}

TEST_CASE("classifyVmHandler recognizes StackSwap, StackLoadMem, StackStoreMem, RegMove, RegLoadConst, and VmCondJump",
          "[analysis][il-pattern]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);

  SECTION("StackSwap") {
    il::Function fn(Arch::AArch64, rf, 0x6000);
    const il::BlockId entry = fn.createBlock(0x6000);
    fn.setEntryBlock(entry);
    const il::ExprId ctx = fn.entryReg(x0);
    const il::ValueId vSp = fn.appendLoad(entry, 0x6000, i64, ctx);
    const il::ExprId vSpExpr = fn.valueRef(vSp);
    const il::ExprId a8 =
        fn.binary(il::ExprOp::Sub, vSpExpr, fn.constant(i64, 8));
    const il::ExprId a16 =
        fn.binary(il::ExprOp::Sub, vSpExpr, fn.constant(i64, 16));
    const il::ValueId top = fn.appendLoad(entry, 0x6004, i64, a8);
    const il::ValueId second = fn.appendLoad(entry, 0x6008, i64, a16);
    fn.appendStore(entry, 0x600c, i64, a16, fn.valueRef(top));
    fn.appendStore(entry, 0x6010, i64, a8, fn.valueRef(second));
    fn.appendReturn(entry, 0x6014);

    const auto match = analysis::classifyVmHandler(fn);
    REQUIRE(match.kind == analysis::VmHandlerKind::StackSwap);
  }

  SECTION("StackLoadMem") {
    il::Function fn(Arch::AArch64, rf, 0x6100);
    const il::BlockId entry = fn.createBlock(0x6100);
    fn.setEntryBlock(entry);
    const il::ExprId ctx = fn.entryReg(x0);
    const il::ValueId vSp = fn.appendLoad(entry, 0x6100, i64, ctx);
    const il::ExprId a8 =
        fn.binary(il::ExprOp::Sub, fn.valueRef(vSp), fn.constant(i64, 8));
    const il::ValueId ptr = fn.appendLoad(entry, 0x6104, i64, a8);
    const il::ValueId val =
        fn.appendLoad(entry, 0x6108, i64, fn.valueRef(ptr));
    fn.appendStore(entry, 0x610c, i64, a8, fn.valueRef(val));
    fn.appendReturn(entry, 0x6110);

    const auto match = analysis::classifyVmHandler(fn);
    REQUIRE(match.kind == analysis::VmHandlerKind::StackLoadMem);
  }

  SECTION("StackStoreMem") {
    il::Function fn(Arch::AArch64, rf, 0x6200);
    const il::BlockId entry = fn.createBlock(0x6200);
    fn.setEntryBlock(entry);
    const il::ExprId ctx = fn.entryReg(x0);
    const il::ValueId vSp = fn.appendLoad(entry, 0x6200, i64, ctx);
    const il::ExprId vSpExpr = fn.valueRef(vSp);
    const il::ExprId a16 =
        fn.binary(il::ExprOp::Sub, vSpExpr, fn.constant(i64, 16));
    const il::ExprId a8 =
        fn.binary(il::ExprOp::Sub, vSpExpr, fn.constant(i64, 8));
    const il::ValueId ptr = fn.appendLoad(entry, 0x6204, i64, a16);
    const il::ValueId val = fn.appendLoad(entry, 0x6208, i64, a8);
    fn.appendStore(entry, 0x620c, i64, fn.valueRef(ptr), fn.valueRef(val));
    fn.appendStore(entry, 0x6210, i64, ctx,
                   fn.binary(il::ExprOp::Sub, vSpExpr, fn.constant(i64, 16)));
    fn.appendReturn(entry, 0x6214);

    const auto match = analysis::classifyVmHandler(fn);
    REQUIRE(match.kind == analysis::VmHandlerKind::StackStoreMem);
  }

  SECTION("RegMove and RegLoadConst") {
    il::Function fnMov(Arch::AArch64, rf, 0x6300);
    const il::BlockId eMov = fnMov.createBlock(0x6300);
    fnMov.setEntryBlock(eMov);
    const il::ExprId ctx = fnMov.entryReg(x0);
    const il::ValueId v = fnMov.appendLoad(
        eMov, 0x6300, i64,
        fnMov.binary(il::ExprOp::Add, ctx, fnMov.constant(i64, 0x30)));
    fnMov.appendStore(
        eMov, 0x6304, i64,
        fnMov.binary(il::ExprOp::Add, ctx, fnMov.constant(i64, 0x28)),
        fnMov.valueRef(v));
    fnMov.appendReturn(eMov, 0x6308);
    const auto mMov = analysis::classifyVmHandler(fnMov);
    REQUIRE(mMov.kind == analysis::VmHandlerKind::RegMove);
    REQUIRE(mMov.bindings.offsets.at("dst_off") == 0x28);
    REQUIRE(mMov.bindings.offsets.at("src_off") == 0x30);

    il::Function fnConst(Arch::AArch64, rf, 0x6400);
    const il::BlockId eConst = fnConst.createBlock(0x6400);
    fnConst.setEntryBlock(eConst);
    const il::ExprId ctx2 = fnConst.entryReg(x0);
    fnConst.appendStore(
        eConst, 0x6400, i64,
        fnConst.binary(il::ExprOp::Add, ctx2, fnConst.constant(i64, 0x38)),
        fnConst.constant(i64, 0x1234));
    fnConst.appendReturn(eConst, 0x6404);
    const auto mConst = analysis::classifyVmHandler(fnConst);
    REQUIRE(mConst.kind == analysis::VmHandlerKind::RegLoadConst);
    REQUIRE(mConst.bindings.consts.at("imm") == 0x1234);
  }

  SECTION("VmCondJump") {
    il::Function fn(Arch::AArch64, rf, 0x6500);
    const il::BlockId entry = fn.createBlock(0x6500);
    fn.setEntryBlock(entry);
    const il::ExprId ctx = fn.entryReg(x0);
    const il::ValueId flag = fn.appendLoad(
        entry, 0x6500, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x40)));
    const il::ExprId cond = fn.binary(il::ExprOp::CmpNe, fn.valueRef(flag),
                                      fn.constant(i64, 0));
    fn.appendStore(
        entry, 0x6504, i64,
        fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x48)),
        fn.select(cond, fn.constant(i64, 0x100), fn.constant(i64, 0x200)));
    fn.appendReturn(entry, 0x6508);

    const auto match = analysis::classifyVmHandler(fn);
    REQUIRE(match.kind == analysis::VmHandlerKind::VmCondJump);
    REQUIRE(match.bindings.offsets.at("pc_off") == 0x48);
  }
}

TEST_CASE("classifyVmHandler handles cast-unwrapped ALU, indexed regfile, and priority scoring",
          "[analysis][il-pattern]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::Type i64 = il::Type::integer(64);
  const il::Type i32 = il::Type::integer(32);

  SECTION("Cast-unwrapped indexed RegBinOp") {
    il::Function fn(Arch::AArch64, rf, 0x7000);
    const il::BlockId entry = fn.createBlock(0x7000);
    fn.setEntryBlock(entry);
    const il::ExprId ctx = fn.entryReg(x0);
    const il::ExprId regsSlot = fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31b8));
    const il::ValueId regsBase = fn.appendLoad(entry, 0x7000, i64, regsSlot);
    const il::ValueId insn = fn.appendLoad(
        entry, 0x7004, i64, fn.binary(il::ExprOp::Add, ctx, fn.constant(i64, 0x31cc)));

    const il::ExprId idxD = fn.binary(
        il::ExprOp::Shl, fn.binary(il::ExprOp::And, fn.valueRef(insn), fn.constant(i64, 0xff)),
        fn.constant(i64, 4));
    const il::ExprId idx1 = fn.binary(
        il::ExprOp::Shl,
        fn.binary(il::ExprOp::And, fn.binary(il::ExprOp::ShrU, fn.valueRef(insn), fn.constant(i64, 8)),
                  fn.constant(i64, 0xff)),
        fn.constant(i64, 4));
    const il::ExprId idx2 = fn.binary(
        il::ExprOp::Shl,
        fn.binary(il::ExprOp::And, fn.binary(il::ExprOp::ShrU, fn.valueRef(insn), fn.constant(i64, 16)),
                  fn.constant(i64, 0xff)),
        fn.constant(i64, 4));

    const il::ValueId s1 = fn.appendLoad(
        entry, 0x7008, i64, fn.binary(il::ExprOp::Add, fn.valueRef(regsBase), idx1));
    const il::ValueId s2 = fn.appendLoad(
        entry, 0x700c, i64, fn.binary(il::ExprOp::Add, fn.valueRef(regsBase), idx2));
    const il::ExprId res = fn.cast(
        il::ExprOp::ZExt, i64,
        fn.cast(il::ExprOp::Trunc, i32,
                fn.binary(il::ExprOp::Xor, fn.valueRef(s1), fn.valueRef(s2))));
    fn.appendStore(entry, 0x7010, i64,
                   fn.binary(il::ExprOp::Add, fn.valueRef(regsBase), idxD), res);
    fn.appendReturn(entry, 0x7014);

    const auto m = analysis::classifyVmHandler(fn);
    REQUIRE(m.kind == analysis::VmHandlerKind::RegBinOp);
    REQUIRE(m.aluOp == il::ExprOp::Xor);
    REQUIRE(m.bindings.offsets.at("scale") == 16);
  }

  SECTION("RegBinOpImm and VmCall priority over RegLoadConst") {
    il::Function fnImm(Arch::AArch64, rf, 0x7100);
    const il::BlockId eImm = fnImm.createBlock(0x7100);
    fnImm.setEntryBlock(eImm);
    const il::ExprId ctx = fnImm.entryReg(x0);
    const il::ValueId s = fnImm.appendLoad(
        eImm, 0x7100, i64, fnImm.binary(il::ExprOp::Add, ctx, fnImm.constant(i64, 0x10)));
    fnImm.appendStore(eImm, 0x7104, i64,
                      fnImm.binary(il::ExprOp::Add, ctx, fnImm.constant(i64, 0x20)),
                      fnImm.binary(il::ExprOp::Add, fnImm.valueRef(s), fnImm.constant(i64, 0x55)));
    const auto mImm = analysis::classifyVmHandler(fnImm);
    REQUIRE(mImm.kind == analysis::VmHandlerKind::RegBinOpImm);
    REQUIRE(mImm.aluOp == il::ExprOp::Add);
    REQUIRE(mImm.bindings.consts.at("imm") == 0x55);

    il::Function fnCall(Arch::AArch64, rf, 0x7200);
    const il::BlockId eCall = fnCall.createBlock(0x7200);
    fnCall.setEntryBlock(eCall);
    const il::ExprId ctx2 = fnCall.entryReg(x0);
    fnCall.appendStore(eCall, 0x7200, i64,
                       fnCall.binary(il::ExprOp::Add, ctx2, fnCall.constant(i64, 0x10)),
                       fnCall.constant(i64, 1));
    fnCall.appendCall(eCall, 0x7204, fnCall.constant(i64, 0x9990), {});
    const auto mCall = analysis::classifyVmHandler(fnCall);
    REQUIRE(mCall.kind == analysis::VmHandlerKind::VmCall);
  }
}
