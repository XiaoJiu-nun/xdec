#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstring>
#include <span>
#include <vector>

#include "xdec/analysis/dominators.h"
#include "xdec/analysis/slice_solver.h"
#include "xdec/il/function.h"
#include "xdec/il/register_file.h"
#include "xdec/support/reader.h"

namespace {

using namespace xdec;

ByteReader emptyReader() {
  return [](uint64_t, std::span<std::byte>) -> Result<void> {
    return err(DiagCode::UnmappedAddress, "unmapped");
  };
}

}  // namespace

TEST_CASE("SliceSolver resolves path-constrained arithmetic indirect branch",
          "[analysis][slice-solver]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);

  il::Function fn(Arch::AArch64, rf, 0x1000);
  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId dispatch = fn.createBlock(0x1010);
  const il::BlockId fallback = fn.createBlock(0x1020);
  fn.setEntryBlock(entry);

  const il::ValueId v0 = fn.appendReadReg(entry, 0x1000, x0);
  const il::ExprId e0 = fn.valueRef(v0);
  const il::ExprId three = fn.constant(il::Type::integer(64), 3);
  const std::array<il::ExprId, 2> fops{e0, three};
  const il::ExprId flags = fn.flagDef(il::FlagOp::Sub, 64, fops);
  const il::ExprId cond = fn.flagCondition(flags, il::ConditionCode::CarryClear);
  fn.appendCondBranch(entry, 0x1004, cond, dispatch, fallback);
  fn.appendReturn(fallback, 0x1020);

  // target = 0x2000 + (x0 << 4)
  const il::ExprId shift = fn.binary(il::ExprOp::Shl, e0, fn.constant(il::Type::integer(64), 4));
  const il::ExprId target = fn.binary(il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x2000), shift);
  fn.appendIndirectBranch(dispatch, 0x1014, target);
  fn.rebuildEdges();

  const analysis::Dominators dom = analysis::Dominators::compute(fn);
  const auto res = analysis::solveIndirectSlice(fn, dom, emptyReader(), nullptr, dispatch, target);
  CHECK_FALSE(res.unsat);
  REQUIRE(res.targets == std::vector<uint64_t>{0x2000, 0x2010, 0x2020});
}

TEST_CASE("SliceSolver resolves bitmask-narrowed expression without guards",
          "[analysis][slice-solver]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);

  il::Function fn(Arch::AArch64, rf, 0x1000);
  const il::BlockId entry = fn.createBlock(0x1000);
  fn.setEntryBlock(entry);

  const il::ValueId v0 = fn.appendReadReg(entry, 0x1000, x0);
  const il::ExprId masked =
      fn.binary(il::ExprOp::And, fn.valueRef(v0), fn.constant(il::Type::integer(64), 3));
  const il::ExprId xored = fn.binary(il::ExprOp::Xor, masked, fn.constant(il::Type::integer(64), 1));
  const il::ExprId target = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x3000),
      fn.binary(il::ExprOp::Shl, xored, fn.constant(il::Type::integer(64), 3)));
  fn.appendIndirectBranch(entry, 0x1008, target);
  fn.rebuildEdges();

  const analysis::Dominators dom = analysis::Dominators::compute(fn);
  const auto res = analysis::solveIndirectSlice(fn, dom, emptyReader(), nullptr, entry, target);
  CHECK_FALSE(res.unsat);
  REQUIRE(res.targets == std::vector<uint64_t>{0x3000, 0x3008, 0x3010, 0x3018});
}

TEST_CASE("SliceSolver handles combined bounds, exclusions, and image loads",
          "[analysis][slice-solver]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);

  il::Function fn(Arch::AArch64, rf, 0x1000);
  const il::BlockId b0 = fn.createBlock(0x1000);
  const il::BlockId b1 = fn.createBlock(0x1010);
  const il::BlockId b2 = fn.createBlock(0x1020);
  const il::BlockId dispatch = fn.createBlock(0x1030);
  const il::BlockId fail = fn.createBlock(0x1040);
  fn.setEntryBlock(b0);

  const il::ValueId v0 = fn.appendReadReg(b0, 0x1000, x0);
  const il::ExprId e0 = fn.valueRef(v0);
  // x0 <= 4
  fn.appendCondBranch(b0, 0x1004,
                      fn.binary(il::ExprOp::CmpLeU, e0, fn.constant(il::Type::integer(64), 4)), b1, fail);
  // !(x0 < 2)  =>  x0 >= 2
  fn.appendCondBranch(b1, 0x1014,
                      fn.binary(il::ExprOp::CmpLtU, e0, fn.constant(il::Type::integer(64), 2)), fail, b2);
  // x0 != 3
  fn.appendCondBranch(b2, 0x1024,
                      fn.binary(il::ExprOp::CmpNe, e0, fn.constant(il::Type::integer(64), 3)), dispatch,
                      fail);
  fn.appendReturn(fail, 0x1040);

  // target = load:i64(0x8000 + x0 * 8)
  const il::ExprId addr = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x8000),
      fn.binary(il::ExprOp::Shl, e0, fn.constant(il::Type::integer(64), 3)));
  const il::ValueId loaded = fn.appendLoad(dispatch, 0x1030, il::Type::integer(64), addr);
  const il::ExprId target = fn.valueRef(loaded);
  fn.appendIndirectBranch(dispatch, 0x1034, target);
  fn.rebuildEdges();

  const std::array<uint64_t, 5> table{0x5000, 0x5010, 0x5020, 0x5030, 0x5040};
  const ByteReader reader = [table](uint64_t va, std::span<std::byte> out) -> Result<void> {
    if (va >= 0x8000 && va + out.size() <= 0x8000 + table.size() * 8) {
      const auto* bytes = reinterpret_cast<const std::byte*>(table.data());
      std::memcpy(out.data(), bytes + (va - 0x8000), out.size());
      return {};
    }
    return err(DiagCode::UnmappedAddress, "unmapped");
  };

  const analysis::Dominators dom = analysis::Dominators::compute(fn);
  const auto res = analysis::solveIndirectSlice(fn, dom, reader, nullptr, dispatch, target);
  CHECK_FALSE(res.unsat);
  // x0 in {2, 4} -> {0x5020, 0x5040}
  REQUIRE(res.targets == std::vector<uint64_t>{0x5020, 0x5040});
}

TEST_CASE("SliceSolver detects unsatisfiable path constraints", "[analysis][slice-solver]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);

  il::Function fn(Arch::AArch64, rf, 0x1000);
  const il::BlockId b0 = fn.createBlock(0x1000);
  const il::BlockId b1 = fn.createBlock(0x1010);
  const il::BlockId dispatch = fn.createBlock(0x1020);
  const il::BlockId fail = fn.createBlock(0x1030);
  fn.setEntryBlock(b0);

  const il::ValueId v0 = fn.appendReadReg(b0, 0x1000, x0);
  const il::ExprId e0 = fn.valueRef(v0);
  fn.appendCondBranch(b0, 0x1004,
                      fn.binary(il::ExprOp::CmpLtU, e0, fn.constant(il::Type::integer(64), 2)), b1, fail);
  fn.appendCondBranch(b1, 0x1014,
                      fn.binary(il::ExprOp::CmpLtU, fn.constant(il::Type::integer(64), 5), e0), dispatch,
                      fail);
  fn.appendReturn(fail, 0x1030);

  const il::ExprId target = fn.binary(il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x4000),
                                      fn.binary(il::ExprOp::Shl, e0, fn.constant(il::Type::integer(64), 2)));
  fn.appendIndirectBranch(dispatch, 0x1024, target);
  fn.rebuildEdges();

  const analysis::Dominators dom = analysis::Dominators::compute(fn);
  const auto res = analysis::solveIndirectSlice(fn, dom, emptyReader(), nullptr, dispatch, target);
  CHECK(res.unsat);
  CHECK(res.targets.empty());
}

TEST_CASE("SliceSolver resolves finite-arm Phi plus Select offset", "[analysis][slice-solver]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);

  il::Function fn(Arch::AArch64, rf, 0x1000);
  const il::BlockId b0 = fn.createBlock(0x1000);
  const il::BlockId left = fn.createBlock(0x1010);
  const il::BlockId right = fn.createBlock(0x1020);
  const il::BlockId dispatch = fn.createBlock(0x1030);
  fn.setEntryBlock(b0);

  const il::ValueId v0 = fn.appendReadReg(b0, 0x1000, x0);
  const il::ExprId cond0 =
      fn.binary(il::ExprOp::CmpEq, fn.valueRef(v0), fn.constant(il::Type::integer(64), 0));
  fn.appendCondBranch(b0, 0x1004, cond0, left, right);
  fn.appendBranch(left, 0x1010, dispatch);
  fn.appendBranch(right, 0x1020, dispatch);

  const il::ValueId phi = fn.prependPhi(dispatch, 0x1030, il::Type::integer(64));
  const std::array<il::ExprId, 2> phiIncoming{
      fn.constant(il::Type::integer(64), 0x2000),
      fn.constant(il::Type::integer(64), 0x3000),
  };
  fn.setOperands(fn.value(phi).definition, phiIncoming);

  const il::ValueId v1 = fn.appendReadReg(dispatch, 0x1034, x0);
  const il::ExprId selCond =
      fn.binary(il::ExprOp::CmpNe, fn.valueRef(v1), fn.constant(il::Type::integer(64), 0));
  const il::ExprId sel = fn.select(selCond, fn.constant(il::Type::integer(64), 0x10),
                                   fn.constant(il::Type::integer(64), 0x20));
  const il::ExprId target = fn.binary(il::ExprOp::Add, fn.valueRef(phi), sel);
  fn.appendIndirectBranch(dispatch, 0x1038, target);
  fn.rebuildEdges();

  const analysis::Dominators dom = analysis::Dominators::compute(fn);
  const auto res = analysis::solveIndirectSlice(fn, dom, emptyReader(), nullptr, dispatch, target);
  CHECK_FALSE(res.unsat);
  REQUIRE(res.targets == std::vector<uint64_t>{0x2010, 0x2020, 0x3010, 0x3020});
}

TEST_CASE("SliceSolver forwards dominating stack-slot Store to Load", "[analysis][slice-solver]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);
  const il::RegId sp = rf.add("sp", 64, il::RegClass::StackPointer);

  il::Function fn(Arch::AArch64, rf, 0x1000);
  const il::BlockId entry = fn.createBlock(0x1000);
  const il::BlockId dispatch = fn.createBlock(0x1010);
  const il::BlockId fail = fn.createBlock(0x1020);
  fn.setEntryBlock(entry);

  const il::ValueId v0 = fn.appendReadReg(entry, 0x1000, x0);
  const il::ExprId slot = fn.binary(il::ExprOp::Sub, fn.entryReg(sp), fn.constant(il::Type::integer(64), 16));
  const il::ExprId val = fn.binary(il::ExprOp::And, fn.valueRef(v0), fn.constant(il::Type::integer(64), 3));
  fn.appendStore(entry, 0x1004, il::Type::integer(64), slot, val);
  fn.appendCondBranch(entry, 0x1008,
                      fn.binary(il::ExprOp::CmpLtU, fn.valueRef(v0), fn.constant(il::Type::integer(64), 2)),
                      dispatch, fail);
  fn.appendReturn(fail, 0x1020);

  const il::ValueId loaded = fn.appendLoad(dispatch, 0x1010, il::Type::integer(64), slot);
  const il::ExprId target = fn.binary(
      il::ExprOp::Add, fn.constant(il::Type::integer(64), 0x4000),
      fn.binary(il::ExprOp::Shl, fn.valueRef(loaded), fn.constant(il::Type::integer(64), 4)));
  fn.appendIndirectBranch(dispatch, 0x1014, target);
  fn.rebuildEdges();

  const analysis::Dominators dom = analysis::Dominators::compute(fn);
  const auto res = analysis::solveIndirectSlice(fn, dom, emptyReader(), nullptr, dispatch, target);
  CHECK_FALSE(res.unsat);
  REQUIRE(res.targets == std::vector<uint64_t>{0x4000, 0x4010});
}
