#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cstring>
#include <map>
#include <span>
#include <vector>

#include "il/il_test_support.h"
#include "xdec/analysis/guided_sym_exec.h"
#include "xdec/analysis/path_explorer.h"
#include "xdec/il/function.h"
#include "xdec/il/register_file.h"
#include "xdec/il/verify.h"
#include "xdec/pass/pass.h"
#include "xdec/passes/fold_resolved_branch.h"
#include "xdec/passes/resolve_indirect.h"
#include "xdec/support/reader.h"

namespace {

using namespace xdec;

ByteReader emptyReader() {
  return [](uint64_t, std::span<std::byte>) -> Result<void> {
    return err(DiagCode::UnmappedAddress, "unmapped");
  };
}

struct FakeImage {
  std::map<uint64_t, uint64_t> qwords;

  [[nodiscard]] ByteReader reader() const {
    return [this](uint64_t va, std::span<std::byte> out) -> Result<void> {
      const auto it = qwords.find(va);
      if (it == qwords.end() || out.size() > 8) {
        return err(DiagCode::UnmappedAddress, "unmapped");
      }
      for (std::size_t i = 0; i < out.size(); ++i) {
        out[i] = static_cast<std::byte>(it->second >> (i * 8));
      }
      return {};
    };
  }
};

}  // namespace

TEST_CASE("GuidedSymExecutor resolves symbolic stack spill across diamond paths",
          "[analysis][guided-sym]") {
  // Neither PathExplorer (sp is symbolic; x0 is top) nor SliceSolver (stops at
  // stack Load and ignores non-dominating arms) can solve this shape:
  //   entry: if x0 <=u 3 -> b1 else fail
  //   b1:    if (x0 & 1) == 0 -> evenArm else oddArm
  //   evenArm: store [sp - 16] = x0 + 1; br merge
  //   oddArm:  store [sp - 16] = x0;     br merge
  //   merge:   idx = load [sp - 16]; target = load [0x8000 + idx * 8]; brind target
  // Feasible x0 in {0,1,2,3} => idx in {1,3} => targets {0x9008, 0x9018}.
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");
  const il::RegId sp = fn.registers().find("sp");

  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId b1 = fn.createBlock(0x1010);
  const il::BlockId evenArm = fn.createBlock(0x1020);
  const il::BlockId oddArm = fn.createBlock(0x1030);
  const il::BlockId merge = fn.createBlock(0x1040);
  const il::BlockId fail = fn.createBlock(0x1050);
  fn.setEntryBlock(entry);

  const il::ExprId ex0 = fn.entryReg(x0);
  const il::ExprId esp = fn.entryReg(sp);
  const il::ExprId slot = fn.binary(il::ExprOp::Sub, esp, fn.constant(il::Type::integer(64), 16));

  fn.appendCondBranch(
      entry, 0x1004, fn.binary(il::ExprOp::CmpLeU, ex0, fn.constant(il::Type::integer(64), 3)),
      b1, fail);
  fn.appendReturn(fail, 0x1050);

  const il::ExprId bit0 = fn.binary(il::ExprOp::And, ex0, fn.constant(il::Type::integer(64), 1));
  fn.appendCondBranch(
      b1, 0x1014, fn.binary(il::ExprOp::CmpEq, bit0, fn.constant(il::Type::integer(64), 0)),
      evenArm, oddArm);

  fn.appendStore(evenArm, 0x1020, il::Type::integer(64), slot,
                 fn.binary(il::ExprOp::Add, ex0, fn.constant(il::Type::integer(64), 1)));
  fn.appendBranch(evenArm, 0x1024, merge);

  fn.appendStore(oddArm, 0x1030, il::Type::integer(64), slot, ex0);
  fn.appendBranch(oddArm, 0x1034, merge);

  const il::ValueId idx = fn.appendLoad(merge, 0x1040, il::Type::integer(64), slot);
  const il::ExprId addr = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x8000),
      fn.binary(il::ExprOp::Shl, fn.valueRef(idx), fn.constant(il::Type::integer(64), 3)));
  const il::ValueId loaded = fn.appendLoad(merge, 0x1044, il::Type::integer(64), addr);
  const il::ExprId target = fn.valueRef(loaded);
  fn.appendIndirectBranch(merge, 0x1048, target);
  fn.rebuildEdges();

  FakeImage img;
  img.qwords[0x8000] = 0x9000;
  img.qwords[0x8008] = 0x9008;
  img.qwords[0x8010] = 0x9010;
  img.qwords[0x8018] = 0x9018;

  const auto res = analysis::solveIndirectGuided(fn, img.reader(), nullptr, merge, target);
  REQUIRE(res.targets == std::vector<uint64_t>{0x9008, 0x9018});
}

TEST_CASE("GuidedSymExecutor penetrates Phi merges and prunes infeasible branches",
          "[analysis][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");

  const il::BlockId b0 = fn.createBlock(0x1000);
  const il::BlockId b1 = fn.createBlock(0x1010);
  const il::BlockId b2 = fn.createBlock(0x1020);
  const il::BlockId merge = fn.createBlock(0x1030);
  const il::BlockId fail = fn.createBlock(0x1040);
  fn.setEntryBlock(b0);

  const il::ExprId ex0 = fn.entryReg(x0);
  // b0: x0 < 2 -> b1 else fail
  fn.appendCondBranch(
      b0, 0x1004, fn.binary(il::ExprOp::CmpLtU, ex0, fn.constant(il::Type::integer(64), 2)), b1,
      fail);
  fn.appendReturn(fail, 0x1040);

  // b1: x0 == 5 -> b2 (unsat!) else merge
  fn.appendCondBranch(
      b1, 0x1014, fn.binary(il::ExprOp::CmpEq, ex0, fn.constant(il::Type::integer(64), 5)), b2,
      merge);
  fn.appendBranch(b2, 0x1020, merge);

  const std::array<il::ExprId, 2> phiOps{
      fn.binary(il::ExprOp::Add, ex0, fn.constant(il::Type::integer(64), 10)),
      ex0,
  };
  // Predecessor order for merge after rebuildEdges is [b1, b2] or [b2, b1];
  // check by matching edge order after rebuildEdges().
  const il::OpId phiId = fn.appendPhi(merge, 0x1030, il::Type::integer(64), phiOps);
  const il::ValueId phiVal = fn.op(phiId).result;
  const il::ExprId target = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x4000),
      fn.binary(il::ExprOp::Shl, fn.valueRef(phiVal), fn.constant(il::Type::integer(64), 4)));
  fn.appendIndirectBranch(merge, 0x1034, target);
  fn.rebuildEdges();

  // Align Phi operands with the actual predecessor vector produced by rebuildEdges().
  const auto& preds = fn.block(merge).predecessors;
  REQUIRE(preds.size() == 2);
  std::array<il::ExprId, 2> orderedPhi{};
  for (std::size_t i = 0; i < 2; ++i) {
    orderedPhi[i] = (preds[i] == b2)
                        ? fn.binary(il::ExprOp::Add, ex0, fn.constant(il::Type::integer(64), 10))
                        : ex0;
  }
  fn.setOperands(phiId, orderedPhi);

  const auto res = analysis::solveIndirectGuided(fn, emptyReader(), nullptr, merge, target);
  CHECK(res.prunedEdges >= 1);
  // Only b1 -> merge is feasible (x0 in {0, 1}), so targets are 0x4000, 0x4010.
  REQUIRE(res.targets == std::vector<uint64_t>{0x4000, 0x4010});
}

TEST_CASE("GuidedSymExecutor resolves signed FlagCond bounds and affine-shifted switch guards",
          "[analysis][guided-sym]") {
  SECTION("signed FlagCond bounds") {
    il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
    const il::RegId x0 = fn.registers().find("x0");

    const il::BlockId b0 = fn.createBlock(0x1000);
    const il::BlockId b1 = fn.createBlock(0x1010);
    const il::BlockId dispatch = fn.createBlock(0x1020);
    const il::BlockId fail = fn.createBlock(0x1030);
    fn.setEntryBlock(b0);

    const il::ExprId ex0 = fn.entryReg(x0);
    // x0 >=s -2
    const std::array<il::ExprId, 2> ops1{ex0, fn.constant(il::Type::integer(64), static_cast<uint64_t>(-2LL))};
    const il::ExprId f1 = fn.flagDef(il::FlagOp::Sub, 64, ops1);
    fn.appendCondBranch(b0, 0x1004, fn.flagCondition(f1, il::ConditionCode::SignedGreaterEqual),
                        b1, fail);
    // x0 <=s 1
    const std::array<il::ExprId, 2> ops2{ex0, fn.constant(il::Type::integer(64), 1)};
    const il::ExprId f2 = fn.flagDef(il::FlagOp::Sub, 64, ops2);
    fn.appendCondBranch(b1, 0x1014, fn.flagCondition(f2, il::ConditionCode::SignedLessEqual),
                        dispatch, fail);
    fn.appendReturn(fail, 0x1030);

    // target = 0x5000 + ((x0 + 2) << 4) => x0 in {-2,-1,0,1} -> 0x5000, 0x5010, 0x5020, 0x5030
    const il::ExprId shifted = fn.binary(
        il::ExprOp::Shl, fn.binary(il::ExprOp::Add, ex0, fn.constant(il::Type::integer(64), 2)),
        fn.constant(il::Type::integer(64), 4));
    const il::ExprId target = fn.binary(il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x5000), shifted);
    fn.appendIndirectBranch(dispatch, 0x1024, target);
    fn.rebuildEdges();

    const auto res = analysis::solveIndirectGuided(fn, emptyReader(), nullptr, dispatch, target);
    REQUIRE(res.targets == std::vector<uint64_t>{0x5000, 0x5010, 0x5020, 0x5030});
  }

  SECTION("affine-shifted unsigned switch guard (x0 - 10) <=u 2") {
    il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
    const il::RegId x0 = fn.registers().find("x0");

    const il::BlockId entry = fn.createBlock(0x1000);
    const il::BlockId dispatch = fn.createBlock(0x1010);
    const il::BlockId fail = fn.createBlock(0x1020);
    fn.setEntryBlock(entry);

    const il::ExprId ex0 = fn.entryReg(x0);
    const il::ExprId sub10 = fn.binary(il::ExprOp::Sub, ex0, fn.constant(il::Type::integer(64), 10));
    fn.appendCondBranch(
        entry, 0x1004,
        fn.binary(il::ExprOp::CmpLeU, sub10, fn.constant(il::Type::integer(64), 2)),
        dispatch, fail);
    fn.appendReturn(fail, 0x1020);

    const il::ExprId target = fn.binary(
        il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x6000),
        fn.binary(il::ExprOp::Shl, sub10, fn.constant(il::Type::integer(64), 4)));
    fn.appendIndirectBranch(dispatch, 0x1014, target);
    fn.rebuildEdges();

    const auto res = analysis::solveIndirectGuided(fn, emptyReader(), nullptr, dispatch, target);
    REQUIRE(res.targets == std::vector<uint64_t>{0x6000, 0x6010, 0x6020});
  }
}

TEST_CASE("GuidedSymExecutor CFG guidance prunes unreachable branches and reaches target quickly",
          "[analysis][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");

  // Build a chain of 6 side branches where one arm returns and never reaches
  // `dispatch`. Only 7 states are needed with CFG guidance!
  il::BlockId cur = fn.createBlock(0x1000);
  fn.setEntryBlock(cur);
  const il::ExprId ex0 = fn.entryReg(x0);
  for (unsigned i = 0; i < 6; ++i) {
    const il::BlockId next = fn.createBlock(0x1010 + i * 0x20);
    const il::BlockId dead = fn.createBlock(0x1018 + i * 0x20);
    fn.appendCondBranch(
        cur, 0x1004 + i * 0x20,
        fn.binary(il::ExprOp::CmpLtU, ex0, fn.constant(il::Type::integer(64), 10 - i)),
        next, dead);
    fn.appendReturn(dead, 0x1018 + i * 0x20);
    cur = next;
  }
  // At `cur`: x0 < 5. Target = 0x7000 + (x0 << 3).
  const il::ExprId target = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x7000),
      fn.binary(il::ExprOp::Shl, ex0, fn.constant(il::Type::integer(64), 3)));
  fn.appendIndirectBranch(cur, 0x1200, target);
  fn.rebuildEdges();

  analysis::GuidedSymOptions opts;
  opts.maxStates = 12;
  const auto res = analysis::solveIndirectGuided(fn, emptyReader(), nullptr, cur, target, opts);
  CHECK_FALSE(res.hitBudget);
  CHECK(res.statesExplored == 7);
  REQUIRE(res.targets == std::vector<uint64_t>{0x7000, 0x7008, 0x7010, 0x7018, 0x7020});
}

TEST_CASE("ResolveIndirect integrates GuidedSymExecutor and honors disable flag",
          "[passes][resolve-indirect][guided-sym]") {
  auto buildFn = [](il::BlockId& outMerge, il::BlockId& outT1, il::BlockId& outT2) {
    il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
    const il::RegId x0 = fn.registers().find("x0");
    const il::RegId sp = fn.registers().find("sp");

    const il::BlockId entry = fn.createBlock(0x1000);
    const il::BlockId armA = fn.createBlock(0x1010);
    const il::BlockId armB = fn.createBlock(0x1020);
    outMerge = fn.createBlock(0x1030);
    const il::BlockId fail = fn.createBlock(0x1040);
    fn.setEntryBlock(entry);

    const il::ExprId ex0 = fn.entryReg(x0);
    const il::ExprId slot = fn.binary(il::ExprOp::Sub, fn.entryReg(sp),
                                      fn.constant(il::Type::integer(64), 16));
    fn.appendCondBranch(
        entry, 0x1004,
        fn.binary(il::ExprOp::CmpLeU, ex0, fn.constant(il::Type::integer(64), 1)), armA, fail);
    fn.appendReturn(fail, 0x1040);

    fn.appendCondBranch(
        armA, 0x1014,
        fn.binary(il::ExprOp::CmpEq, ex0, fn.constant(il::Type::integer(64), 0)), outMerge, armB);
    // Note: armA writes slot before branching to armB? Even simpler: armA stores ex0,
    // wait: let armA jump to armB on false and both store different expressions.
    // Rebuild cleanly: entry -> (x0 <= 1) ? armA : fail; armA -> (x0 == 0) ? even : odd.
    fn.dropTerminator(armA);
    const il::BlockId even = fn.createBlock(0x1018);
    fn.appendCondBranch(
        armA, 0x1014,
        fn.binary(il::ExprOp::CmpEq, ex0, fn.constant(il::Type::integer(64), 0)), even, armB);
    fn.appendStore(even, 0x1018, il::Type::integer(64), slot,
                   fn.constant(il::Type::integer(64), 0));
    fn.appendBranch(even, 0x101c, outMerge);
    fn.appendStore(armB, 0x1020, il::Type::integer(64), slot, ex0);
    fn.appendBranch(armB, 0x1024, outMerge);

    const il::ValueId idx = fn.appendLoad(outMerge, 0x1030, il::Type::integer(64), slot);
    const il::ExprId addr = fn.binary(
        il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x8000),
        fn.binary(il::ExprOp::Shl, fn.valueRef(idx), fn.constant(il::Type::integer(64), 3)));
    const il::ValueId loaded = fn.appendLoad(outMerge, 0x1034, il::Type::integer(64), addr);
    fn.appendIndirectBranch(outMerge, 0x1038, fn.valueRef(loaded));

    outT1 = fn.createBlock(0x9000);
    fn.appendReturn(outT1, 0x9000);
    outT2 = fn.createBlock(0x9100);
    fn.appendReturn(outT2, 0x9100);

    fn.rebuildEdges();
    fn.setMaturity(il::Maturity::Ssa);
    return fn;
  };

  FakeImage img;
  img.qwords[0x8000] = 0x9000;
  img.qwords[0x8008] = 0x9100;
  img.qwords[0x9000] = 0;
  img.qwords[0x9100] = 0;

  SECTION("enabled resolves the branch") {
    il::BlockId merge, t1, t2;
    il::Function fn = buildFn(merge, t1, t2);
    const auto pass = passes::makeResolveIndirectPass();
    pass::Context ctx(fn);
    ctx.setImage(img.reader());
    // Disable PathExplorer so this specifically verifies GuidedSymExecutor's integration.
    analysis::PathExploreOptions peOpts;
    peOpts.enabled = false;
    ctx.setPathExploreOptions(&peOpts);

    auto res = pass->run(ctx);
    REQUIRE(res);
    CHECK(*res);

    const il::Op& term = fn.op(fn.block(merge).terminator());
    const auto targets = fn.targets(term);
    REQUIRE(targets.size() == 2);
    CHECK(std::find(targets.begin(), targets.end(), t1) != targets.end());
    CHECK(std::find(targets.begin(), targets.end(), t2) != targets.end());
    CHECK(il::verify(fn, il::Maturity::Resolved).ok());
  }

  SECTION("disabled leaves the branch unresolved") {
    il::BlockId merge, t1, t2;
    il::Function fn = buildFn(merge, t1, t2);
    const auto pass = passes::makeResolveIndirectPass();
    pass::Context ctx(fn);
    ctx.setImage(img.reader());
    analysis::PathExploreOptions peOpts;
    peOpts.enabled = false;
    ctx.setPathExploreOptions(&peOpts);
    analysis::GuidedSymOptions gsOpts;
    gsOpts.enabled = false;
    ctx.setGuidedSymOptions(&gsOpts);

    auto res = pass->run(ctx);
    REQUIRE(res);
    CHECK_FALSE(*res);
    CHECK(fn.targets(fn.op(fn.block(merge).terminator())).empty());
  }
}

TEST_CASE("GuidedSymExecutor resolves coupled symbolic equality constraints",
          "[analysis][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");
  const il::RegId x1 = fn.registers().find("x1");

  const il::BlockId b0 = fn.createBlock(0x1000);
  const il::BlockId b1 = fn.createBlock(0x1010);
  const il::BlockId dispatch = fn.createBlock(0x1020);
  const il::BlockId fail = fn.createBlock(0x1030);
  fn.setEntryBlock(b0);

  const il::ExprId ex0 = fn.entryReg(x0);
  const il::ExprId ex1 = fn.entryReg(x1);
  // b0: x0 <= 2
  fn.appendCondBranch(
      b0, 0x1004, fn.binary(il::ExprOp::CmpLeU, ex0, fn.constant(il::Type::integer(64), 2)), b1,
      fail);
  // b1: x1 == x0 + 1
  fn.appendCondBranch(
      b1, 0x1014,
      fn.binary(il::ExprOp::CmpEq, ex1,
                fn.binary(il::ExprOp::Add, ex0, fn.constant(il::Type::integer(64), 1))),
      dispatch, fail);
  fn.appendReturn(fail, 0x1030);

  // target = 0x8000 + (x1 << 3) => x0 in {0,1,2} => x1 in {1,2,3} => {0x8008, 0x8010, 0x8018}
  const il::ExprId target = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x8000),
      fn.binary(il::ExprOp::Shl, ex1, fn.constant(il::Type::integer(64), 3)));
  fn.appendIndirectBranch(dispatch, 0x1024, target);
  fn.rebuildEdges();

  const auto res = analysis::solveIndirectGuided(fn, emptyReader(), nullptr, dispatch, target);
  REQUIRE(res.targets == std::vector<uint64_t>{0x8008, 0x8010, 0x8018});
}

TEST_CASE("GuidedSymExecutor propagates inverse bitwise and arithmetic equalities",
          "[analysis][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");

  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId dispatch = fn.createBlock(0x1010);
  const il::BlockId fail = fn.createBlock(0x1020);
  fn.setEntryBlock(entry);

  const il::ExprId ex0 = fn.entryReg(x0);
  // ((x0 ^ 0x5A) + 3) == 0x5E  =>  x0 ^ 0x5A == 0x5B  =>  x0 == 1
  const il::ExprId xored = fn.binary(il::ExprOp::Xor, ex0, fn.constant(il::Type::integer(64), 0x5A));
  const il::ExprId added = fn.binary(il::ExprOp::Add, xored, fn.constant(il::Type::integer(64), 3));
  fn.appendCondBranch(
      entry, 0x1004,
      fn.binary(il::ExprOp::CmpEq, added, fn.constant(il::Type::integer(64), 0x5E)), dispatch,
      fail);
  fn.appendReturn(fail, 0x1020);

  const il::ExprId target = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x4000),
      fn.binary(il::ExprOp::Shl, ex0, fn.constant(il::Type::integer(64), 4)));
  fn.appendIndirectBranch(dispatch, 0x1014, target);
  fn.rebuildEdges();

  const auto res = analysis::solveIndirectGuided(fn, emptyReader(), nullptr, dispatch, target);
  REQUIRE(res.targets == std::vector<uint64_t>{0x4010});
}

TEST_CASE("GuidedSymExecutor concolic tracing traverses deep loops and flips branches",
          "[analysis][guided-sym]") {
  // Entry checks `x0 != 0` (auto-seed `x0 = 0` fails!). Branch negation flips
  // `x0 != 0` -> synthesizes a non-zero seed, enters a 6-iteration loop
  // (exceeding `maxBlockRevisits = 2`), then bounds `x0 <= 2` before `brind`.
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");

  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId loop = fn.createBlock(0x1010);
  const il::BlockId checkHi = fn.createBlock(0x1020);
  const il::BlockId dispatch = fn.createBlock(0x1030);
  const il::BlockId fail = fn.createBlock(0x1040);
  fn.setEntryBlock(entry);

  const il::ExprId ex0 = fn.entryReg(x0);
  // entry: if x0 != 0 -> loop else fail
  fn.appendCondBranch(
      entry, 0x1004,
      fn.binary(il::ExprOp::CmpNe, ex0, fn.constant(il::Type::integer(64), 0)), loop, fail);

  // loop: i = phi(0, i + 1); acc = phi(0x5000, acc + 0x10); if i + 1 < 6 -> loop else checkHi
  const il::OpId phiI =
      fn.appendPhi(loop, 0x1010, il::Type::integer(64),
                   std::array<il::ExprId, 2>{fn.constant(il::Type::integer(64), 0),
                                             fn.constant(il::Type::integer(64), 0)});
  const il::OpId phiAcc =
      fn.appendPhi(loop, 0x1012, il::Type::integer(64),
                   std::array<il::ExprId, 2>{fn.constant(il::Type::integer(64), 0),
                                             fn.constant(il::Type::integer(64), 0)});
  const il::ExprId nextI = fn.binary(il::ExprOp::Add, fn.valueRef(fn.op(phiI).result),
                                     fn.constant(il::Type::integer(64), 1));
  const il::ExprId nextAcc = fn.binary(il::ExprOp::Add, fn.valueRef(fn.op(phiAcc).result),
                                       fn.constant(il::Type::integer(64), 0x10));
  fn.appendCondBranch(
      loop, 0x1014,
      fn.binary(il::ExprOp::CmpLtU, nextI, fn.constant(il::Type::integer(64), 6)), loop, checkHi);

  // checkHi: x0 <= 2 -> dispatch else fail
  fn.appendCondBranch(
      checkHi, 0x1024,
      fn.binary(il::ExprOp::CmpLeU, ex0, fn.constant(il::Type::integer(64), 2)), dispatch, fail);
  fn.appendReturn(fail, 0x1040);

  // dispatch: target = nextAcc + (x0 << 3) => 0x5060 + {1, 2}*8 = {0x5068, 0x5070}
  const il::ExprId target = fn.binary(
      il::ExprOp::Add, nextAcc,
      fn.binary(il::ExprOp::Shl, ex0, fn.constant(il::Type::integer(64), 3)));
  fn.appendIndirectBranch(dispatch, 0x1034, target);
  fn.rebuildEdges();

  const auto& preds = fn.block(loop).predecessors;
  REQUIRE(preds.size() == 2);
  std::array<il::ExprId, 2> iOps{};
  std::array<il::ExprId, 2> accOps{};
  for (std::size_t idx = 0; idx < 2; ++idx) {
    iOps[idx] = (preds[idx] == entry) ? fn.constant(il::Type::integer(64), 0) : nextI;
    accOps[idx] = (preds[idx] == entry) ? fn.constant(il::Type::integer(64), 0x5000) : nextAcc;
  }
  fn.setOperands(phiI, iOps);
  fn.setOperands(phiAcc, accOps);

  analysis::GuidedSymOptions opts;
  opts.maxBlockRevisits = 2;  // Pure symbolic exploration cannot exit the 6-iteration loop.
  const auto res = analysis::solveIndirectGuided(fn, emptyReader(), nullptr, dispatch, target, opts);
  CHECK(res.concolicTraces >= 2);
  REQUIRE(res.targets == std::vector<uint64_t>{0x5068, 0x5070});
}

TEST_CASE("GuidedSymExecutor explicit concrete seed drives concolic resolution",
          "[analysis][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");
  const il::RegId x1 = fn.registers().find("x1");

  const il::BlockId entry = fn.createBlock(0x1000);
  fn.setEntryBlock(entry);
  // target = x0 + (x1 << 2) with unconstrained x0, x1; explicit seed {x0=0x9000, x1=4} -> 0x9010.
  const il::ExprId target = fn.binary(
      il::ExprOp::Add, fn.entryReg(x0),
      fn.binary(il::ExprOp::Shl, fn.entryReg(x1), fn.constant(il::Type::integer(64), 2)));
  fn.appendIndirectBranch(entry, 0x1004, target);
  fn.rebuildEdges();

  analysis::GuidedSymOptions opts;
  analysis::GuidedSymSeed seed;
  seed.regs["x0"] = 0x9000;
  seed.regs["x1"] = 4;
  opts.seeds.push_back(std::move(seed));
  const auto res = analysis::solveIndirectGuided(fn, emptyReader(), nullptr, entry, target, opts);
  CHECK(res.concolicTraces == 1);
  REQUIRE(res.targets == std::vector<uint64_t>{0x9010});
}

TEST_CASE("GuidedSymExecutor jointly resolves multiple indirect branches with per-edge targets",
          "[analysis][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");

  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId armA = fn.createBlock(0x1010);
  const il::BlockId armB = fn.createBlock(0x1020);
  fn.setEntryBlock(entry);

  const il::ExprId ex0 = fn.entryReg(x0);
  fn.appendCondBranch(
      entry, 0x1004, fn.binary(il::ExprOp::CmpLeU, ex0, fn.constant(il::Type::integer(64), 1)),
      armA, armB);

  const il::ExprId targetA = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x4000),
      fn.binary(il::ExprOp::Shl, ex0, fn.constant(il::Type::integer(64), 4)));
  fn.appendIndirectBranch(armA, 0x1014, targetA);

  const il::ExprId maskedB = fn.binary(il::ExprOp::And, ex0, fn.constant(il::Type::integer(64), 1));
  const il::ExprId targetB = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x6000),
      fn.binary(il::ExprOp::Shl, maskedB, fn.constant(il::Type::integer(64), 4)));
  fn.appendIndirectBranch(armB, 0x1024, targetB);
  fn.rebuildEdges();

  const std::array<analysis::GuidedBranchTarget, 2> branches{
      analysis::GuidedBranchTarget{armA, targetA},
      analysis::GuidedBranchTarget{armB, targetB},
  };
  const auto results = analysis::solveMultiIndirectGuided(fn, emptyReader(), nullptr, branches);
  REQUIRE(results.size() == 2);
  CHECK(results[0].targets == std::vector<uint64_t>{0x4000, 0x4010});
  CHECK(results[0].perPredecessorTargets.at(entry.index()) ==
        std::vector<uint64_t>{0x4000, 0x4010});
  CHECK(results[1].targets == std::vector<uint64_t>{0x6000, 0x6010});
  CHECK(results[1].perPredecessorTargets.at(entry.index()) ==
        std::vector<uint64_t>{0x6000, 0x6010});
}

TEST_CASE("ResolveIndirect widens already-resolved branch via GuidedSymExecutor",
          "[passes][resolve-indirect][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");
  const il::RegId sp = fn.registers().find("sp");

  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId arm0 = fn.createBlock(0x1010);
  const il::BlockId arm1 = fn.createBlock(0x1020);
  const il::BlockId merge = fn.createBlock(0x1030);
  const il::BlockId fail = fn.createBlock(0x1040);
  fn.setEntryBlock(entry);

  const il::ExprId ex0 = fn.entryReg(x0);
  const il::ExprId slot = fn.binary(il::ExprOp::Sub, fn.entryReg(sp),
                                    fn.constant(il::Type::integer(64), 16));
  fn.appendCondBranch(
      entry, 0x1004, fn.binary(il::ExprOp::CmpLeU, ex0, fn.constant(il::Type::integer(64), 1)),
      arm0, fail);
  fn.appendReturn(fail, 0x1040);

  const il::BlockId left = fn.createBlock(0x1014);
  fn.appendCondBranch(
      arm0, 0x1012, fn.binary(il::ExprOp::CmpEq, ex0, fn.constant(il::Type::integer(64), 0)),
      left, arm1);
  fn.appendStore(left, 0x1014, il::Type::integer(64), slot,
                 fn.constant(il::Type::integer(64), 0));
  fn.appendBranch(left, 0x1018, merge);
  fn.appendStore(arm1, 0x1020, il::Type::integer(64), slot, ex0);
  fn.appendBranch(arm1, 0x1024, merge);

  const il::ValueId idx = fn.appendLoad(merge, 0x1030, il::Type::integer(64), slot);
  const il::ExprId addr = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x8000),
      fn.binary(il::ExprOp::Shl, fn.valueRef(idx), fn.constant(il::Type::integer(64), 3)));
  const il::ValueId loaded = fn.appendLoad(merge, 0x1034, il::Type::integer(64), addr);
  const il::OpId brindId = fn.appendIndirectBranch(merge, 0x1038, fn.valueRef(loaded));

  const il::BlockId t0 = fn.createBlock(0x9000);
  fn.appendReturn(t0, 0x9000);
  const il::BlockId t1 = fn.createBlock(0x9100);
  fn.appendReturn(t1, 0x9100);

  // Pretend an earlier round only resolved `t0` before `arm1` arrived.
  fn.setTargets(brindId, std::array<il::BlockId, 1>{t0});
  fn.rebuildEdges();
  fn.setMaturity(il::Maturity::Ssa);

  FakeImage img;
  img.qwords[0x8000] = 0x9000;
  img.qwords[0x8008] = 0x9100;
  img.qwords[0x9000] = 0;
  img.qwords[0x9100] = 0;

  const auto pass = passes::makeResolveIndirectPass();
  pass::Context ctx(fn);
  ctx.setImage(img.reader());
  analysis::PathExploreOptions peOpts;
  peOpts.enabled = false;
  ctx.setPathExploreOptions(&peOpts);

  auto res = pass->run(ctx);
  REQUIRE(res);
  CHECK(*res);

  const auto targets = fn.targets(fn.op(brindId));
  REQUIRE(targets.size() == 2);
  CHECK(std::find(targets.begin(), targets.end(), t0) != targets.end());
  CHECK(std::find(targets.begin(), targets.end(), t1) != targets.end());
  CHECK(il::verify(fn, il::Maturity::Resolved).ok());
}

TEST_CASE("FoldResolvedBranch concretizes 3-way stack-spilled IndirectBranch via path splitting",
          "[passes][fold-resolved-branch][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");
  const il::RegId sp = fn.registers().find("sp");

  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId check1 = fn.createBlock(0x1010);
  const il::BlockId arm0 = fn.createBlock(0x1020);
  const il::BlockId arm1 = fn.createBlock(0x1030);
  const il::BlockId arm2 = fn.createBlock(0x1040);
  const il::BlockId merge = fn.createBlock(0x1050);
  fn.setEntryBlock(entry);

  const il::ExprId ex0 = fn.entryReg(x0);
  const il::ExprId slot = fn.binary(il::ExprOp::Sub, fn.entryReg(sp),
                                    fn.constant(il::Type::integer(64), 16));
  fn.appendCondBranch(
      entry, 0x1004, fn.binary(il::ExprOp::CmpEq, ex0, fn.constant(il::Type::integer(64), 0)),
      arm0, check1);
  fn.appendCondBranch(
      check1, 0x1014, fn.binary(il::ExprOp::CmpEq, ex0, fn.constant(il::Type::integer(64), 1)),
      arm1, arm2);

  fn.appendStore(arm0, 0x1020, il::Type::integer(64), slot,
                 fn.constant(il::Type::integer(64), 0));
  fn.appendBranch(arm0, 0x1024, merge);
  fn.appendStore(arm1, 0x1030, il::Type::integer(64), slot,
                 fn.constant(il::Type::integer(64), 1));
  fn.appendBranch(arm1, 0x1034, merge);
  fn.appendStore(arm2, 0x1040, il::Type::integer(64), slot,
                 fn.constant(il::Type::integer(64), 2));
  fn.appendBranch(arm2, 0x1044, merge);

  const il::ValueId idx = fn.appendLoad(merge, 0x1050, il::Type::integer(64), slot);
  const il::ExprId addr = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x8000),
      fn.binary(il::ExprOp::Shl, fn.valueRef(idx), fn.constant(il::Type::integer(64), 3)));
  const il::ValueId loaded = fn.appendLoad(merge, 0x1054, il::Type::integer(64), addr);
  const il::OpId brindId = fn.appendIndirectBranch(merge, 0x1058, fn.valueRef(loaded));

  const il::BlockId t0 = fn.createBlock(0x9000);
  const il::BlockId t1 = fn.createBlock(0x9100);
  const il::BlockId t2 = fn.createBlock(0x9200);
  // Target block with a Phi fed by `merge` to verify Phi preservation across splitting.
  const il::OpId targetPhi =
      fn.appendPhi(t0, 0x9000, il::Type::integer(64),
                   std::array<il::ExprId, 1>{fn.constant(il::Type::integer(64), 42)});
  fn.appendReturn(t0, 0x9004);
  fn.appendReturn(t1, 0x9100);
  fn.appendReturn(t2, 0x9200);
  (void)targetPhi;

  fn.setTargets(brindId, std::array<il::BlockId, 3>{t0, t1, t2});
  fn.rebuildEdges();
  fn.setMaturity(il::Maturity::Resolved);

  FakeImage img;
  img.qwords[0x8000] = 0x9000;
  img.qwords[0x8008] = 0x9100;
  img.qwords[0x8010] = 0x9200;

  const auto pass = passes::makeFoldResolvedBranchPass();
  pass::Context ctx(fn);
  ctx.setImage(img.reader());
  auto res = pass->run(ctx);
  REQUIRE(res);
  CHECK(*res);

  // Every arm should now reach its target via a direct `Branch`, with zero `IndirectBranch`es
  // and zero unreachable blocks.
  for (const il::BlockId bid : fn.blockHandles()) {
    const il::Block& blk = fn.block(bid);
    REQUIRE_FALSE(blk.ops.empty());
    CHECK(fn.op(blk.ops.back()).code != il::OpCode::IndirectBranch);
  }
  const il::VerifyReport report = il::verify(fn, il::Maturity::Resolved);
  for (const Diag& d : report.errors) {
    INFO(d.format());
  }
  CHECK(report.ok());
  CHECK(report.warnings.empty());
}

TEST_CASE("GuidedSymExecutor resolves correlated Select arms and preserves mutable-image-guarded paths",
          "[analysis][guided-sym]") {
  FakeImage img;
  img.qwords[0x7000] = 0;       // simulates zero-filled runtime guard on disk
  img.qwords[0x8000] = 0x9000;
  img.qwords[0x8008] = 0x9010;
  img.qwords[0x8010] = 0xa000;

  SECTION("correlated Select through stack slot + disjoint store ignores decoy cross-arms") {
    il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
    const il::RegId x0 = fn.registers().find("x0");
    const il::RegId x1 = fn.registers().find("x1");
    const il::RegId sp = fn.registers().find("sp");

    const il::BlockId entry = fn.createBlock(0x1000);
    fn.setEntryBlock(entry);

    const il::ExprId ex0 = fn.entryReg(x0);
    const il::ExprId ex1 = fn.entryReg(x1);
    const il::ExprId slot =
        fn.binary(il::ExprOp::Sub, fn.entryReg(sp), fn.constant(il::Type::integer(64), 16));
    const il::ExprId condIn =
        fn.binary(il::ExprOp::CmpEq, ex0, fn.constant(il::Type::integer(64), 0));
    fn.appendStore(entry, 0x1004, il::Type::integer(8), slot,
                   fn.select(condIn, fn.constant(il::Type::integer(8), 1),
                             fn.constant(il::Type::integer(8), 0)));
    // Disjoint store to an entry pointer argument must not alias the stack flag
    // or global pointer table slots.
    fn.appendStore(entry, 0x1008, il::Type::integer(64), ex1,
                   fn.constant(il::Type::integer(64), 0xdeadbeef));

    const il::ValueId flagVal =
        fn.appendLoad(entry, 0x100c, il::Type::integer(8), slot);
    const il::ExprId cond =
        fn.binary(il::ExprOp::CmpNe, fn.valueRef(flagVal), fn.constant(il::Type::integer(8), 0));
    const il::ExprId ptr = fn.select(cond, fn.constant(il::Type::integer(64), 0x8000),
                                     fn.constant(il::Type::integer(64), 0x8010));
    const il::ValueId loadedBase = fn.appendLoad(entry, 0x1010, il::Type::integer(64), ptr);
    const il::ExprId offset = fn.select(cond, fn.constant(il::Type::integer(64), 0x100),
                                        fn.constant(il::Type::integer(64), 0x200));
    const il::ExprId target = fn.binary(il::ExprOp::Add, fn.valueRef(loadedBase), offset);
    fn.appendIndirectBranch(entry, 0x1014, target);
    fn.rebuildEdges();

    const auto res = analysis::solveIndirectGuided(fn, img.reader(), nullptr, entry, target);
    CHECK(res.complete);
    REQUIRE(res.targets == std::vector<uint64_t>{0x9100, 0xa200});
  }

  SECTION("deferred mutable global guard does not prune runtime-initialized arm") {
    il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
    const il::RegId x0 = fn.registers().find("x0");

    const il::BlockId entry = fn.createBlock(0x1000);
    const il::BlockId runtimeArm = fn.createBlock(0x1010);
    const il::BlockId zeroArm = fn.createBlock(0x1020);
    fn.setEntryBlock(entry);

    const il::ValueId guard = fn.appendLoad(entry, 0x1004, il::Type::integer(64),
                                            fn.constant(il::Type::integer(64), 0x7000));
    fn.appendCondBranch(
        entry, 0x1008,
        fn.binary(il::ExprOp::CmpEq, fn.valueRef(guard), fn.constant(il::Type::integer(64), 1)),
        runtimeArm, zeroArm);
    fn.appendReturn(zeroArm, 0x1020);

    const il::ExprId idx = fn.binary(il::ExprOp::And, fn.entryReg(x0),
                                     fn.constant(il::Type::integer(64), 1));
    const il::ExprId slotAddr = fn.binary(
        il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x8000),
        fn.binary(il::ExprOp::Shl, idx, fn.constant(il::Type::integer(64), 3)));
    const il::ValueId tableTarget =
        fn.appendLoad(runtimeArm, 0x1014, il::Type::integer(64), slotAddr);
    fn.appendIndirectBranch(runtimeArm, 0x1018, fn.valueRef(tableTarget));
    fn.rebuildEdges();

    const auto res = analysis::solveIndirectGuided(fn, img.reader(), nullptr, runtimeArm,
                                                 fn.valueRef(tableTarget));
    REQUIRE(res.targets == std::vector<uint64_t>{0x9000, 0x9010});
  }
}

TEST_CASE("GuidedSymExecutor synthesizes FlagCond constant-comparison witnesses",
          "[analysis][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");
  const il::RegId x1 = fn.registers().find("x1");

  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId body = fn.createBlock(0x1010);
  const il::BlockId dead = fn.createBlock(0x1020);
  fn.setEntryBlock(entry);

  const il::ExprId ex0 = fn.entryReg(x0);
  const il::ExprId ex1 = fn.entryReg(x1);
  const std::array<il::ExprId, 2> subOps{ex0, fn.constant(il::Type::integer(64), 0x42424242)};
  const il::ExprId flags = fn.flagDef(il::FlagOp::Sub, 64, subOps);
  fn.appendCondBranch(entry, 0x1004, fn.flagCondition(flags, il::ConditionCode::Equal), body, dead);
  fn.appendReturn(dead, 0x1020);

  const il::ExprId bit = fn.binary(il::ExprOp::And, ex1, fn.constant(il::Type::integer(64), 1));
  const il::ExprId target = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x5000),
      fn.binary(il::ExprOp::Shl, bit, fn.constant(il::Type::integer(64), 4)));
  fn.appendIndirectBranch(body, 0x1014, target);
  fn.rebuildEdges();

  const auto res = analysis::solveIndirectGuided(fn, emptyReader(), nullptr, body, target);
  REQUIRE(res.targets == std::vector<uint64_t>{0x5000, 0x5010});
}

TEST_CASE("ResolveIndirect refines correlated Select arms without decoy Cartesian targets",
          "[passes][resolve-indirect][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");

  const il::BlockId entry = fn.createBlock(0x1000);
  fn.setEntryBlock(entry);

  const il::ExprId cond =
      fn.binary(il::ExprOp::CmpEq, fn.entryReg(x0), fn.constant(il::Type::integer(64), 0));
  const il::ExprId ptr = fn.select(cond, fn.constant(il::Type::integer(64), 0x8000),
                                   fn.constant(il::Type::integer(64), 0x8008));
  const il::ValueId base = fn.appendLoad(entry, 0x1004, il::Type::integer(64), ptr);
  const il::ExprId off = fn.select(cond, fn.constant(il::Type::integer(64), 0x100),
                                   fn.constant(il::Type::integer(64), 0x200));
  const il::ExprId target = fn.binary(il::ExprOp::Add, fn.valueRef(base), off);
  const il::OpId brindId = fn.appendIndirectBranch(entry, 0x1008, target);

  // Include both true aligned targets AND the cross-arm decoys in the CFG so
  // only correlated-Select refinement distinguishes them.
  const il::BlockId t0 = fn.createBlock(0x9100);
  const il::BlockId t1 = fn.createBlock(0xa200);
  const il::BlockId decoy0 = fn.createBlock(0x9200);
  const il::BlockId decoy1 = fn.createBlock(0xa100);
  fn.appendReturn(t0, 0x9100);
  fn.appendReturn(t1, 0xa200);
  fn.appendReturn(decoy0, 0x9200);
  fn.appendReturn(decoy1, 0xa100);
  fn.rebuildEdges();
  fn.setMaturity(il::Maturity::Ssa);

  FakeImage img;
  img.qwords[0x8000] = 0x9000;
  img.qwords[0x8008] = 0xa000;
  img.qwords[0x9100] = 0;
  img.qwords[0xa200] = 0;
  img.qwords[0x9200] = 0;
  img.qwords[0xa100] = 0;

  const auto pass = passes::makeResolveIndirectPass();
  pass::Context ctx(fn);
  ctx.setImage(img.reader());
  // Disable GuidedSymExecutor so PathExplorer + ImageEval refinement alone must
  // eliminate the cross-arm decoys.
  analysis::GuidedSymOptions gsOpts;
  gsOpts.enabled = false;
  ctx.setGuidedSymOptions(&gsOpts);

  auto res = pass->run(ctx);
  REQUIRE(res);
  CHECK(*res);

  const auto targets = fn.targets(fn.op(brindId));
  REQUIRE(targets.size() == 2);
  CHECK(std::find(targets.begin(), targets.end(), t0) != targets.end());
  CHECK(std::find(targets.begin(), targets.end(), t1) != targets.end());
  CHECK(std::find(targets.begin(), targets.end(), decoy0) == targets.end());
  CHECK(std::find(targets.begin(), targets.end(), decoy1) == targets.end());
}

TEST_CASE("PathExplorer evalCorrelated eliminates opposite-polarity Select decoys behind Phi",
          "[passes][resolve-indirect][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");
  const il::RegId x1 = fn.registers().find("x1");
  const il::RegId x2 = fn.registers().find("x2");

  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId left = fn.createBlock(0x1010);
  const il::BlockId right = fn.createBlock(0x1020);
  const il::BlockId merge = fn.createBlock(0x1030);
  fn.setEntryBlock(entry);

  fn.appendCondBranch(
      entry, 0x1004,
      fn.binary(il::ExprOp::CmpEq, fn.entryReg(x1), fn.constant(il::Type::integer(64), 0)), left,
      right);
  fn.appendBranch(left, 0x1014, merge);
  fn.appendBranch(right, 0x1024, merge);

  // Merge feeds an EntryReg/value Phi so ImageEval's flow-insensitive probeEval
  // yields top() on one side, forcing PathExplorer::evalCorrelated to filter
  // the opposite-polarity correlated Selects itself.
  const std::array<il::ExprId, 2> phiOps{fn.constant(il::Type::integer(64), 0), fn.entryReg(x2)};
  const il::OpId dynOffOp =
      fn.appendPhi(merge, 0x1030, il::Type::integer(64), phiOps);
  const il::ValueId dynOff = fn.op(dynOffOp).result;
  const il::ExprId condEq =
      fn.binary(il::ExprOp::CmpEq, fn.entryReg(x0), fn.constant(il::Type::integer(64), 0));
  const il::ExprId condNe =
      fn.binary(il::ExprOp::CmpNe, fn.entryReg(x0), fn.constant(il::Type::integer(64), 0));
  const il::ExprId ptr = fn.select(condEq, fn.constant(il::Type::integer(64), 0x8000),
                                   fn.constant(il::Type::integer(64), 0x8008));
  const il::ValueId base = fn.appendLoad(merge, 0x1034, il::Type::integer(64), ptr);
  const il::ExprId off =
      fn.select(condNe, fn.constant(il::Type::integer(64), 0x200),
                fn.binary(il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x100),
                          fn.binary(il::ExprOp::And, fn.valueRef(dynOff),
                                    fn.constant(il::Type::integer(64), 0))));
  const il::ExprId target = fn.binary(il::ExprOp::Add, fn.valueRef(base), off);
  const il::OpId brindId = fn.appendIndirectBranch(merge, 0x1038, target);

  const il::BlockId t0 = fn.createBlock(0x9100);
  const il::BlockId t1 = fn.createBlock(0xa200);
  const il::BlockId decoy0 = fn.createBlock(0x9200);
  const il::BlockId decoy1 = fn.createBlock(0xa100);
  fn.appendReturn(t0, 0x9100);
  fn.appendReturn(t1, 0xa200);
  fn.appendReturn(decoy0, 0x9200);
  fn.appendReturn(decoy1, 0xa100);
  fn.rebuildEdges();
  fn.setMaturity(il::Maturity::Ssa);

  FakeImage img;
  img.qwords[0x8000] = 0x9000;
  img.qwords[0x8008] = 0xa000;
  img.qwords[0x9100] = 0;
  img.qwords[0xa200] = 0;
  img.qwords[0x9200] = 0;
  img.qwords[0xa100] = 0;

  const auto pass = passes::makeResolveIndirectPass();
  pass::Context ctx(fn);
  ctx.setImage(img.reader());
  analysis::GuidedSymOptions gsOpts;
  gsOpts.enabled = false;
  ctx.setGuidedSymOptions(&gsOpts);

  auto res = pass->run(ctx);
  REQUIRE(res);
  CHECK(*res);
  const auto targets = fn.targets(fn.op(brindId));
  REQUIRE(targets.size() == 2);
  CHECK(std::find(targets.begin(), targets.end(), t0) != targets.end());
  CHECK(std::find(targets.begin(), targets.end(), t1) != targets.end());
  CHECK(std::find(targets.begin(), targets.end(), decoy0) == targets.end());
  CHECK(std::find(targets.begin(), targets.end(), decoy1) == targets.end());
}

TEST_CASE("ResolveIndirect relocated-slot fallback honors unmodified vs mutated data slots",
          "[passes][resolve-indirect][guided-sym]") {
  FakeImage img;
  img.qwords[0x8000] = 0x9000;
  img.qwords[0x9100] = 0;

  MemoryFacts facts;
  facts.immutable = [](uint64_t, uint64_t) { return false; };  // writable .data
  facts.loader = [](uint64_t va) -> LoaderValue {
    if (va == 0x8000) {
      LoaderValue lv;
      lv.address = 0x9000;
      lv.hasAddress = true;
      return lv;
    }
    return {};
  };

  auto build = [&](bool mutateSlot, il::BlockId& outTarget, il::OpId& outBrind) {
    il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
    const il::RegId x0 = fn.registers().find("x0");
    const il::BlockId entry = fn.createBlock(0x1000);
    const il::BlockId left = fn.createBlock(0x1010);
    const il::BlockId right = fn.createBlock(0x1020);
    const il::BlockId body = fn.createBlock(0x1030);
    fn.setEntryBlock(entry);

    fn.appendCondBranch(
        entry, 0x1004,
        fn.binary(il::ExprOp::CmpEq, fn.entryReg(x0), fn.constant(il::Type::integer(64), 0)),
        left, right);
    fn.appendBranch(left, 0x1014, body);
    fn.appendBranch(right, 0x1024, body);

    // Chain 5 Phis in `body` so SliceSolver hits its `phiDepth` cutoff and
    // leaves `relocatedSlotCandidates` as the only active solver.
    il::ValueId zeroPhi{};
    for (unsigned i = 0; i < 5; ++i) {
      const il::ExprId arm = i == 0 ? fn.constant(il::Type::integer(64), 0) : fn.valueRef(zeroPhi);
      const std::array<il::ExprId, 2> phiOps{arm, arm};
      zeroPhi = fn.op(fn.appendPhi(body, 0x1030, il::Type::integer(64), phiOps)).result;
    }
    const il::ExprId slotAddr =
        fn.binary(il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x8000),
                  fn.valueRef(zeroPhi));
    if (mutateSlot) {
      fn.appendStore(body, 0x1034, il::Type::integer(64), slotAddr,
                     fn.constant(il::Type::integer(64), 0));
    }
    const il::ValueId base = fn.appendLoad(body, 0x1038, il::Type::integer(64), slotAddr);
    const il::ExprId target =
        fn.binary(il::ExprOp::Add, fn.valueRef(base), fn.constant(il::Type::integer(64), 0x100));
    outBrind = fn.appendIndirectBranch(body, 0x103c, target);
    outTarget = fn.createBlock(0x9100);
    fn.appendReturn(outTarget, 0x9100);
    fn.rebuildEdges();
    fn.setMaturity(il::Maturity::Ssa);
    return fn;
  };

  SECTION("resolves unmodified relative-relocated data slot") {
    il::BlockId t0;
    il::OpId brind;
    il::Function fn = build(false, t0, brind);
    const auto pass = passes::makeResolveIndirectPass();
    pass::Context ctx(fn);
    ctx.setImage(img.reader());
    ctx.setMemoryFacts(facts);
    analysis::PathExploreOptions peOpts;
    peOpts.enabled = false;
    ctx.setPathExploreOptions(&peOpts);
    analysis::GuidedSymOptions gsOpts;
    gsOpts.enabled = false;
    ctx.setGuidedSymOptions(&gsOpts);

    auto res = pass->run(ctx);
    REQUIRE(res);
    CHECK(*res);
    const auto targets = fn.targets(fn.op(brind));
    REQUIRE(targets.size() == 1);
    CHECK(targets[0] == t0);
  }

  SECTION("refuses relocated slot overwritten in the same function") {
    il::BlockId t0;
    il::OpId brind;
    il::Function fn = build(true, t0, brind);
    const auto pass = passes::makeResolveIndirectPass();
    pass::Context ctx(fn);
    ctx.setImage(img.reader());
    ctx.setMemoryFacts(facts);
    analysis::PathExploreOptions peOpts;
    peOpts.enabled = false;
    ctx.setPathExploreOptions(&peOpts);
    analysis::GuidedSymOptions gsOpts;
    gsOpts.enabled = false;
    ctx.setGuidedSymOptions(&gsOpts);

    auto res = pass->run(ctx);
    REQUIRE(res);
    CHECK_FALSE(*res);
    CHECK(fn.targets(fn.op(brind)).empty());
  }
}

TEST_CASE("GuidedSymExecutor local dominator fallback resolves deep branch after entry budget",
          "[analysis][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");
  const il::RegId x1 = fn.registers().find("x1");

  // Entry passes through 8 unconstrained diamond branches (exceeding
  // `maxStates = 12`), converging on `domRoot` which dominates a local switch
  // block cluster (`domRoot -> mid -> merge`).
  il::BlockId cur = fn.createBlock(0x1000);
  fn.setEntryBlock(cur);
  const il::ExprId ex0 = fn.entryReg(x0);
  for (unsigned i = 0; i < 8; ++i) {
    const uint64_t baseVa = 0x1010 + i * 0x30;
    const il::BlockId armT = fn.createBlock(baseVa);
    const il::BlockId armF = fn.createBlock(baseVa + 0x10);
    const il::BlockId join = fn.createBlock(baseVa + 0x20);
    const il::ExprId bit =
        fn.binary(il::ExprOp::And, ex0, fn.constant(il::Type::integer(64), uint64_t{1} << i));
    fn.appendCondBranch(
        cur, baseVa - 4,
        fn.binary(il::ExprOp::CmpNe, bit, fn.constant(il::Type::integer(64), 0)), armT, armF);
    fn.appendBranch(armT, baseVa, join);
    fn.appendBranch(armF, baseVa + 0x10, join);
    cur = join;
  }

  const il::BlockId mid = fn.createBlock(0x1f00);
  const il::BlockId dispatch = fn.createBlock(0x2000);
  fn.appendBranch(cur, 0x1e00, mid);
  fn.appendBranch(mid, 0x1f00, dispatch);

  const il::ExprId bit = fn.binary(il::ExprOp::And, fn.entryReg(x1),
                                   fn.constant(il::Type::integer(64), 1));
  const il::ExprId target = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x9000),
      fn.binary(il::ExprOp::Shl, bit, fn.constant(il::Type::integer(64), 4)));
  fn.appendIndirectBranch(dispatch, 0x2000, target);
  fn.rebuildEdges();

  analysis::GuidedSymOptions opts;
  opts.maxStates = 12;
  opts.enableConcolic = false;
  const auto res =
      analysis::solveIndirectGuided(fn, emptyReader(), nullptr, dispatch, target, opts);
  CHECK_FALSE(res.complete);
  REQUIRE(res.targets == std::vector<uint64_t>{0x9000, 0x9010});
}

TEST_CASE("GuidedSymExecutor handles deep shared MBA DAG without exponential blowup",
          "[analysis][guided-sym]") {
  il::Function fn(Arch::AArch64, test::arm64Registers(), 0x1000);
  const il::RegId x0 = fn.registers().find("x0");
  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId dispatch = fn.createBlock(0x1010);
  const il::BlockId fail = fn.createBlock(0x1020);
  fn.setEntryBlock(entry);
  fn.appendReturn(fail, 0x1020);

  // Build a depth-40 Fibonacci-style shared DAG (2^40 paths if unmemoized).
  const il::Type u64 = il::Type::integer(64);
  il::ExprId prev = fn.entryReg(x0);
  il::ExprId cur = fn.binary(il::ExprOp::Xor, prev, fn.constant(u64, 1));
  for (int i = 0; i < 40; ++i) {
    const il::ExprId next = fn.binary(
        il::ExprOp::Add, fn.binary(il::ExprOp::Xor, cur, prev),
        fn.binary(il::ExprOp::And, cur, prev));
    prev = cur;
    cur = next;
  }
  const il::ExprId idx = fn.binary(il::ExprOp::And, cur, fn.constant(u64, 1));
  fn.appendCondBranch(
      entry, 0x1004,
      fn.binary(il::ExprOp::CmpLeU, idx, fn.constant(u64, 1)), dispatch, fail);
  const il::ExprId target = fn.binary(
      il::ExprOp::Add, fn.constant(u64, 0x5000),
      fn.binary(il::ExprOp::Shl, idx, fn.constant(u64, 4)));
  fn.appendIndirectBranch(dispatch, 0x1014, target);
  fn.rebuildEdges();

  analysis::GuidedSymOptions opts;
  opts.maxStates = 16;
  opts.enableConcolic = true;
  opts.maxConcolicSeeds = 4;
  // Must finish promptly (milliseconds, not 2^40 hang) without throwing.
  const auto res = analysis::solveIndirectGuided(fn, emptyReader(), nullptr, dispatch, target, opts);
  CHECK(res.statesExplored <= opts.maxStates);
}
