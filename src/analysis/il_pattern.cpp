#include "xdec/analysis/il_pattern.h"

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <utility>

#include "xdec/analysis/effect_summary.h"

namespace xdec::analysis {

namespace {

[[nodiscard]] bool isCommutative(il::ExprOp op) noexcept {
  switch (op) {
    case il::ExprOp::Add:
    case il::ExprOp::Mul:
    case il::ExprOp::And:
    case il::ExprOp::Or:
    case il::ExprOp::Xor:
    case il::ExprOp::CmpEq:
    case il::ExprOp::CmpNe:
    case il::ExprOp::FAdd:
    case il::ExprOp::FMul:
    case il::ExprOp::FCmpEq:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] bool isTransparentCastExpr(const il::Expr& e) noexcept {
  if (e.operandCount != 1) {
    return false;
  }
  switch (e.op) {
    case il::ExprOp::ZExt:
    case il::ExprOp::SExt:
    case il::ExprOp::Trunc:
    case il::ExprOp::Bitcast:
      return true;
    case il::ExprOp::Extract:
      return e.immediate == 0;
    default:
      return false;
  }
}

[[nodiscard]] il::ExprId stripWidthMask(const il::Function& fn, il::ExprId expr) {
  if (!expr.valid() || !fn.hasExpr(expr)) {
    return expr;
  }
  const il::Expr& e = fn.expr(expr);
  if (e.op == il::ExprOp::And && e.operandCount == 2) {
    auto isWidthMask = [](uint64_t m) {
      return m == 0xffULL || m == 0xffffULL || m == 0xffffffffULL;
    };
    uint64_t c = 0;
    if (fn.asConstant(e.operands[1], c) && isWidthMask(c)) {
      return e.operands[0];
    }
    if (fn.asConstant(e.operands[0], c) && isWidthMask(c)) {
      return e.operands[1];
    }
  }
  return expr;
}

[[nodiscard]] il::ExprId unwrapCastsDeep(const il::Function& fn, il::ExprId expr,
                                         bool stripMasks) {
  for (unsigned depth = 0; depth < 8 && expr.valid() && fn.hasExpr(expr); ++depth) {
    const il::Expr& e = fn.expr(expr);
    if (isTransparentCastExpr(e)) {
      expr = e.operands[0];
      continue;
    }
    if (stripMasks) {
      const il::ExprId next = stripWidthMask(fn, expr);
      if (next != expr) {
        expr = next;
        continue;
      }
    }
    break;
  }
  return expr;
}

[[nodiscard]] int64_t signExtendConst(uint64_t raw, const il::Type& type) noexcept {
  if (!type.isInteger() || type.bits() == 0 || type.bits() >= 64) {
    return static_cast<int64_t>(raw);
  }
  const unsigned bits = type.bits();
  const uint64_t mask = (uint64_t{1} << bits) - 1;
  const uint64_t signBit = uint64_t{1} << (bits - 1);
  const uint64_t v = raw & mask;
  if ((v & signBit) != 0) {
    return static_cast<int64_t>(v | ~mask);
  }
  return static_cast<int64_t>(v);
}

[[nodiscard]] bool bindExpr(MatchBindings& bindings, const std::string& name,
                            il::ExprId expr) {
  if (name.empty()) {
    return true;
  }
  const auto [it, inserted] = bindings.exprs.emplace(name, expr);
  return inserted || it->second == expr;
}

[[nodiscard]] bool bindConst(MatchBindings& bindings, const std::string& name,
                             uint64_t val) {
  if (name.empty()) {
    return true;
  }
  const auto [it, inserted] = bindings.consts.emplace(name, val);
  return inserted || it->second == val;
}

[[nodiscard]] bool bindOffset(MatchBindings& bindings, const std::string& name,
                              int64_t off) {
  if (name.empty()) {
    return true;
  }
  const auto [it, inserted] = bindings.offsets.emplace(name, off);
  return inserted || it->second == off;
}

[[nodiscard]] bool bindExprOp(MatchBindings& bindings, const std::string& name,
                              il::ExprOp op) {
  if (name.empty()) {
    return true;
  }
  const auto [it, inserted] = bindings.exprOps.emplace(name, op);
  return inserted || it->second == op;
}

[[nodiscard]] bool bindOp(MatchBindings& bindings, const std::string& name,
                          il::OpId opId) {
  if (name.empty()) {
    return true;
  }
  const auto [it, inserted] = bindings.ops.emplace(name, opId);
  return inserted || it->second == opId;
}

[[nodiscard]] bool matchExprImpl(const il::Function& fn, il::ExprId expr,
                                 const PatExpr& pattern,
                                 MatchBindings& bindings, unsigned depth) {
  if (!pattern || !expr.valid() || !fn.hasExpr(expr) || depth > 64) {
    return false;
  }
  const PatExpr::Node* node = pattern.node();
  const il::Expr& e = fn.expr(expr);

  switch (node->kind) {
    case PatExpr::Kind::Any:
      return bindExpr(bindings, node->capture, expr);

    case PatExpr::Kind::Const: {
      uint64_t val = 0;
      if (!fn.asConstant(expr, val)) {
        return false;
      }
      return bindExpr(bindings, node->capture, expr) &&
             bindConst(bindings, node->capture, val);
    }

    case PatExpr::Kind::ConstEq: {
      uint64_t val = 0;
      if (!fn.asConstant(expr, val) || val != node->constValue) {
        return false;
      }
      return bindExpr(bindings, node->capture, expr) &&
             bindConst(bindings, node->capture, val);
    }

    case PatExpr::Kind::Load: {
      if (e.op != il::ExprOp::Value || node->children.size() != 1) {
        return false;
      }
      const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
      if (!fn.hasValue(vid) || !fn.hasOp(fn.value(vid).definition)) {
        return false;
      }
      const il::Op& def = fn.op(fn.value(vid).definition);
      if (def.code != il::OpCode::Load) {
        return false;
      }
      const auto ops = fn.operands(def);
      if (ops.empty()) {
        return false;
      }
      MatchBindings saved = bindings;
      if (matchExprImpl(fn, ops[0], node->children[0], bindings, depth + 1) &&
          bindExpr(bindings, node->capture, expr)) {
        return true;
      }
      bindings = std::move(saved);
      return false;
    }

    case PatExpr::Kind::Op: {
      if (e.op != node->exprOp || e.operandCount != node->children.size()) {
        return false;
      }
      MatchBindings saved = bindings;
      auto tryOrder = [&](bool swapped) -> bool {
        for (unsigned i = 0; i < e.operandCount; ++i) {
          const unsigned patIdx = swapped ? (1u - i) : i;
          if (!matchExprImpl(fn, e.operands[i], node->children[patIdx], bindings,
                             depth + 1)) {
            return false;
          }
        }
        return bindExpr(bindings, node->capture, expr);
      };
      if (tryOrder(false)) {
        return true;
      }
      bindings = saved;
      if (e.operandCount == 2 && isCommutative(e.op) && tryOrder(true)) {
        return true;
      }
      bindings = std::move(saved);
      return false;
    }

    case PatExpr::Kind::AnyBinOp: {
      if (e.operandCount != 2 || node->children.size() != 2) {
        return false;
      }
      MatchBindings saved = bindings;
      auto tryOrder = [&](bool swapped) -> bool {
        const unsigned p0 = swapped ? 1u : 0u;
        const unsigned p1 = swapped ? 0u : 1u;
        return bindExprOp(bindings, node->opCapture, e.op) &&
               matchExprImpl(fn, e.operands[0], node->children[p0], bindings,
                             depth + 1) &&
               matchExprImpl(fn, e.operands[1], node->children[p1], bindings,
                             depth + 1) &&
               bindExpr(bindings, node->capture, expr);
      };
      if (tryOrder(false)) {
        return true;
      }
      bindings = saved;
      if (isCommutative(e.op) && tryOrder(true)) {
        return true;
      }
      bindings = std::move(saved);
      return false;
    }

    case PatExpr::Kind::AnyUnaryOp: {
      if (e.operandCount != 1 || node->children.size() != 1) {
        return false;
      }
      MatchBindings saved = bindings;
      if (bindExprOp(bindings, node->opCapture, e.op) &&
          matchExprImpl(fn, e.operands[0], node->children[0], bindings,
                        depth + 1) &&
          bindExpr(bindings, node->capture, expr)) {
        return true;
      }
      bindings = std::move(saved);
      return false;
    }

    case PatExpr::Kind::AddOffset:
    case PatExpr::Kind::AddConst: {
      if (node->children.size() != 1) {
        return false;
      }
      const bool checkFixed = (node->kind == PatExpr::Kind::AddConst);
      auto tryBaseWithOff = [&](il::ExprId baseExpr, int64_t off) -> bool {
        if (checkFixed && off != node->fixedOffset) {
          return false;
        }
        MatchBindings saved = bindings;
        if (matchExprImpl(fn, baseExpr, node->children[0], bindings, depth + 1) &&
            (checkFixed || bindOffset(bindings, node->opCapture, off)) &&
            bindExpr(bindings, node->capture, expr)) {
          return true;
        }
        bindings = std::move(saved);
        return false;
      };

      if (e.operandCount == 2 &&
          (e.op == il::ExprOp::Add || e.op == il::ExprOp::Sub)) {
        uint64_t c = 0;
        if (fn.asConstant(e.operands[1], c)) {
          const int64_t signedC = signExtendConst(c, fn.expr(e.operands[1]).type);
          const int64_t off = (e.op == il::ExprOp::Add) ? signedC : -signedC;
          if (tryBaseWithOff(e.operands[0], off)) {
            return true;
          }
        }
        if (e.op == il::ExprOp::Add && fn.asConstant(e.operands[0], c)) {
          const int64_t signedC = signExtendConst(c, fn.expr(e.operands[0]).type);
          if (tryBaseWithOff(e.operands[1], signedC)) {
            return true;
          }
        }
      }
      return tryBaseWithOff(expr, 0);
    }

    case PatExpr::Kind::UnwrapCast: {
      if (node->children.size() != 1) {
        return false;
      }
      const il::ExprId direct = unwrapCastsDeep(fn, expr, false);
      {
        MatchBindings saved = bindings;
        if (matchExprImpl(fn, direct, node->children[0], bindings, depth + 1) &&
            bindExpr(bindings, node->capture, expr)) {
          return true;
        }
        bindings = std::move(saved);
      }
      const il::ExprId masked = unwrapCastsDeep(fn, expr, true);
      if (masked != direct) {
        MatchBindings saved = bindings;
        if (matchExprImpl(fn, masked, node->children[0], bindings, depth + 1) &&
            bindExpr(bindings, node->capture, expr)) {
          return true;
        }
        bindings = std::move(saved);
      }
      return false;
    }

    case PatExpr::Kind::IndexedSlot: {
      if (node->children.size() != 2) {
        return false;
      }
      const IndexedSlotRef slot = decomposeIndexedSlot(fn, expr);
      if (!slot.valid() || !slot.isIndexed()) {
        return false;
      }
      MatchBindings saved = bindings;
      if (matchExprImpl(fn, slot.base, node->children[0], bindings, depth + 1) &&
          matchExprImpl(fn, slot.index, node->children[1], bindings, depth + 1) &&
          bindOffset(bindings, node->opCapture, slot.scale) &&
          bindOffset(bindings, node->offsetCapture, slot.offset) &&
          bindExpr(bindings, node->capture, expr)) {
        return true;
      }
      bindings = std::move(saved);
      return false;
    }
  }
  return false;
}

[[nodiscard]] bool matchSingleOp(const il::Function& fn, il::OpId opId,
                                 const OpPattern& pat, MatchBindings& bindings) {
  const il::Op& op = fn.op(opId);
  if (op.code != pat.code) {
    return false;
  }
  const auto operands = fn.operands(op);
  if (operands.size() != pat.operands.size()) {
    return false;
  }
  MatchBindings saved = bindings;
  if (!bindOp(bindings, pat.opCapture, opId)) {
    bindings = std::move(saved);
    return false;
  }
  for (std::size_t i = 0; i < operands.size(); ++i) {
    if (!matchExprImpl(fn, operands[i], pat.operands[i], bindings, 0)) {
      bindings = std::move(saved);
      return false;
    }
  }
  return true;
}

void searchBlock(const il::Function& fn, const std::vector<il::OpId>& blockOps,
                 const std::vector<OpPattern>& patterns, std::size_t patIdx,
                 std::vector<uint8_t>& usedOps, MatchBindings& current,
                 std::vector<MatchBindings>& results, std::size_t maxResults) {
  if (results.size() >= maxResults) {
    return;
  }
  if (patIdx == patterns.size()) {
    results.push_back(current);
    return;
  }
  const OpPattern& pat = patterns[patIdx];
  for (std::size_t i = 0; i < blockOps.size(); ++i) {
    if (usedOps[i]) {
      continue;
    }
    MatchBindings saved = current;
    if (matchSingleOp(fn, blockOps[i], pat, current)) {
      usedOps[i] = 1;
      searchBlock(fn, blockOps, patterns, patIdx + 1, usedOps, current, results,
                  maxResults);
      usedOps[i] = 0;
      current = std::move(saved);
      if (results.size() >= maxResults) {
        return;
      }
    }
  }
}

}  // namespace

PatExpr PatExpr::any(std::string capture) {
  auto n = std::make_shared<Node>();
  n->kind = Kind::Any;
  n->capture = std::move(capture);
  return PatExpr(std::move(n));
}

PatExpr PatExpr::constant(std::string capture) {
  auto n = std::make_shared<Node>();
  n->kind = Kind::Const;
  n->capture = std::move(capture);
  return PatExpr(std::move(n));
}

PatExpr PatExpr::constantEq(uint64_t value, std::string capture) {
  auto n = std::make_shared<Node>();
  n->kind = Kind::ConstEq;
  n->constValue = value;
  n->capture = std::move(capture);
  return PatExpr(std::move(n));
}

PatExpr PatExpr::op(il::ExprOp opcode, std::initializer_list<PatExpr> args,
                    std::string capture) {
  auto n = std::make_shared<Node>();
  n->kind = Kind::Op;
  n->exprOp = opcode;
  n->capture = std::move(capture);
  n->children.assign(args.begin(), args.end());
  return PatExpr(std::move(n));
}

PatExpr PatExpr::anyBinOp(std::string opCapture, PatExpr lhs, PatExpr rhs,
                          std::string capture) {
  auto n = std::make_shared<Node>();
  n->kind = Kind::AnyBinOp;
  n->opCapture = std::move(opCapture);
  n->capture = std::move(capture);
  n->children = {std::move(lhs), std::move(rhs)};
  return PatExpr(std::move(n));
}

PatExpr PatExpr::anyUnaryOp(std::string opCapture, PatExpr arg,
                            std::string capture) {
  auto n = std::make_shared<Node>();
  n->kind = Kind::AnyUnaryOp;
  n->opCapture = std::move(opCapture);
  n->capture = std::move(capture);
  n->children = {std::move(arg)};
  return PatExpr(std::move(n));
}

PatExpr PatExpr::load(PatExpr addr, std::string capture) {
  auto n = std::make_shared<Node>();
  n->kind = Kind::Load;
  n->capture = std::move(capture);
  n->children = {std::move(addr)};
  return PatExpr(std::move(n));
}

PatExpr PatExpr::addOffset(PatExpr base, std::string offsetCapture,
                           std::string capture) {
  auto n = std::make_shared<Node>();
  n->kind = Kind::AddOffset;
  n->opCapture = std::move(offsetCapture);
  n->capture = std::move(capture);
  n->children = {std::move(base)};
  return PatExpr(std::move(n));
}

PatExpr PatExpr::addConst(PatExpr base, int64_t offset, std::string capture) {
  auto n = std::make_shared<Node>();
  n->kind = Kind::AddConst;
  n->fixedOffset = offset;
  n->capture = std::move(capture);
  n->children = {std::move(base)};
  return PatExpr(std::move(n));
}

PatExpr PatExpr::unwrapCast(PatExpr inner, std::string capture) {
  auto n = std::make_shared<Node>();
  n->kind = Kind::UnwrapCast;
  n->capture = std::move(capture);
  n->children = {std::move(inner)};
  return PatExpr(std::move(n));
}

PatExpr PatExpr::indexedSlot(PatExpr base, PatExpr index,
                           std::string scaleCapture, std::string offsetCapture,
                           std::string capture) {
  auto n = std::make_shared<Node>();
  n->kind = Kind::IndexedSlot;
  n->opCapture = std::move(scaleCapture);
  n->offsetCapture = std::move(offsetCapture);
  n->capture = std::move(capture);
  n->children = {std::move(base), std::move(index)};
  return PatExpr(std::move(n));
}

SubgraphPattern& SubgraphPattern::addOp(OpPattern opPat) {
  ops_.push_back(std::move(opPat));
  return *this;
}

bool SubgraphPattern::matchBlock(const il::Function& fn, il::BlockId block,
                                 MatchBindings& out) const {
  const auto results = findAllInBlock(fn, block, 1);
  if (results.empty()) {
    return false;
  }
  out = results.front();
  return true;
}

std::vector<MatchBindings> SubgraphPattern::findAllInBlock(
    const il::Function& fn, il::BlockId block, std::size_t maxResults) const {
  std::vector<MatchBindings> results;
  if (!block.valid() || !fn.hasBlock(block) || ops_.empty() || maxResults == 0) {
    return results;
  }
  const auto& blockOps = fn.block(block).ops;
  std::vector<uint8_t> usedOps(blockOps.size(), 0);
  MatchBindings current;
  searchBlock(fn, blockOps, ops_, 0, usedOps, current, results, maxResults);
  return results;
}

bool SubgraphPattern::matchFunction(const il::Function& fn, MatchBindings& out,
                                    il::BlockId* matchedBlock) const {
  for (const il::BlockId bid : fn.blockHandles()) {
    if (matchBlock(fn, bid, out)) {
      if (matchedBlock != nullptr) {
        *matchedBlock = bid;
      }
      return true;
    }
  }
  return false;
}

bool matchExprPattern(const il::Function& fn, il::ExprId expr,
                      const PatExpr& pattern, MatchBindings& bindings) {
  MatchBindings saved = bindings;
  if (matchExprImpl(fn, expr, pattern, bindings, 0)) {
    return true;
  }
  bindings = std::move(saved);
  return false;
}

std::string_view vmHandlerKindName(VmHandlerKind kind) noexcept {
  switch (kind) {
    case VmHandlerKind::Unknown: return "unknown";
    case VmHandlerKind::StackBinOp: return "stack-binop";
    case VmHandlerKind::StackUnaryOp: return "stack-unop";
    case VmHandlerKind::StackPushConst: return "stack-push-const";
    case VmHandlerKind::StackPop: return "stack-pop";
    case VmHandlerKind::StackDup: return "stack-dup";
    case VmHandlerKind::StackSwap: return "stack-swap";
    case VmHandlerKind::StackLoadMem: return "stack-load-mem";
    case VmHandlerKind::StackStoreMem: return "stack-store-mem";
    case VmHandlerKind::RegBinOp: return "reg-binop";
    case VmHandlerKind::RegUnaryOp: return "reg-unop";
    case VmHandlerKind::RegMove: return "reg-move";
    case VmHandlerKind::RegLoadConst: return "reg-load-const";
    case VmHandlerKind::VmCondJump: return "vm-cond-jump";
    case VmHandlerKind::VmCall: return "vm-call";
    case VmHandlerKind::StackPushReg: return "stack-push-reg";
    case VmHandlerKind::StackCmp: return "stack-cmp";
    case VmHandlerKind::StackLoadLocal: return "stack-load-local";
    case VmHandlerKind::StackStoreLocal: return "stack-store-local";
    case VmHandlerKind::StackAdj: return "stack-adj";
    case VmHandlerKind::RegBinOpImm: return "reg-binop-imm";
    case VmHandlerKind::RegLoadMem: return "reg-load-mem";
    case VmHandlerKind::RegStoreMem: return "reg-store-mem";
    case VmHandlerKind::RegCast: return "reg-cast";
    case VmHandlerKind::RegCmp: return "reg-cmp";
    case VmHandlerKind::RegFloatBinOp: return "reg-fbinop";
    case VmHandlerKind::VmJump: return "vm-jump";
    case VmHandlerKind::VmRet: return "vm-ret";
    case VmHandlerKind::VmSyscall: return "vm-syscall";
    case VmHandlerKind::DispatcherOverhead: return "dispatcher-overhead";
  }
  return "unknown";
}

namespace {

[[nodiscard]] bool isCompareExprOp(il::ExprOp op) noexcept {
  const auto cat = il::info(op).category;
  return cat == il::ExprCategory::IntCompare ||
         cat == il::ExprCategory::FloatCompare;
}

[[nodiscard]] bool isCastExprOp(il::ExprOp op) noexcept {
  const auto cat = il::info(op).category;
  return cat == il::ExprCategory::Cast || cat == il::ExprCategory::FloatCast;
}

[[nodiscard]] bool isFloatArithOp(il::ExprOp op) noexcept {
  return il::info(op).category == il::ExprCategory::FloatArithmetic;
}

void classifyRegAluPatterns(
    const PatExpr& dstPat, const PatExpr& src1Pat, const PatExpr& src2Pat,
    const PatExpr& unarySrcPat, bool isIndexed,
    const std::function<void(const SubgraphPattern&, VmHandlerKind, uint8_t, bool,
                             std::string)>& tryPat) {
  const std::string tag = isIndexed ? "indexed" : "fixed";

  // Binary ALU / Cmp / FloatBinOp: dst = alu(src1, src2)
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {dstPat,
         PatExpr::unwrapCast(PatExpr::anyBinOp("alu", PatExpr::unwrapCast(src1Pat),
                                               PatExpr::unwrapCast(src2Pat)))},
        "store_res"});
    tryPat(pat, VmHandlerKind::RegBinOp, 88, true, tag);
  }

  // Binary ALU with immediate: dst = alu(src1, imm)
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {dstPat,
         PatExpr::unwrapCast(PatExpr::anyBinOp("alu", PatExpr::unwrapCast(src1Pat),
                                               PatExpr::constant("imm")))},
        "store_res"});
    tryPat(pat, VmHandlerKind::RegBinOpImm, 86, true, tag + "+imm");
  }

  // Unary ALU / Cast: dst = unop(src)
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {dstPat, PatExpr::anyUnaryOp("alu", PatExpr::unwrapCast(unarySrcPat))},
        "store_res"});
    tryPat(pat, VmHandlerKind::RegUnaryOp, 84, true, tag);
  }

  // Load memory: dst = *(src + mem_off) or *(base_ptr + idx*s + mem_off)
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {dstPat,
         PatExpr::unwrapCast(PatExpr::load(
             PatExpr::addOffset(PatExpr::unwrapCast(unarySrcPat), "mem_off")))},
        "store_loadmem"});
    tryPat(pat, VmHandlerKind::RegLoadMem, 85, false, tag);
  }

  // Store memory: *(dst_ptr + mem_off) = src
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {PatExpr::addOffset(PatExpr::unwrapCast(src1Pat), "mem_off"),
         PatExpr::unwrapCast(src2Pat)},
        "store_mem"});
    tryPat(pat, VmHandlerKind::RegStoreMem, 85, false, tag);
  }

  // Move: dst = src
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {dstPat, PatExpr::unwrapCast(unarySrcPat)},
        "store_mov"});
    tryPat(pat, VmHandlerKind::RegMove, 76, false, tag);
  }

  // Load const: dst = imm
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {dstPat, PatExpr::constant("imm")},
        "store_const"});
    tryPat(pat, VmHandlerKind::RegLoadConst, 72, false, tag);
  }
}

}  // namespace

VmHandlerMatch classifyVmHandlerBlock(const il::Function& fn,
                                      il::BlockId block) {
  if (!block.valid() || !fn.hasBlock(block)) {
    return {};
  }

  std::optional<VmHandlerMatch> best;
  uint8_t bestScore = 0;

  auto consider = [&](VmHandlerMatch cand, uint8_t score) {
    if (cand.kind == VmHandlerKind::Unknown) {
      return;
    }
    if (!best.has_value() || score > bestScore) {
      cand.confidence = score;
      bestScore = score;
      best = std::move(cand);
    }
  };

  auto tryPattern = [&](const SubgraphPattern& pat, VmHandlerKind kind,
                        uint8_t score, bool hasAlu = false,
                        std::string note = {}) {
    VmHandlerMatch m;
    if (!pat.matchBlock(fn, block, m.bindings)) {
      return;
    }
    m.kind = kind;
    m.block = block;
    m.note = std::move(note);
    if (hasAlu) {
      if (const auto it = m.bindings.exprOps.find("alu");
          it != m.bindings.exprOps.end()) {
        m.aluOp = it->second;
        if (m.kind == VmHandlerKind::RegBinOpImm &&
            (m.aluOp == il::ExprOp::Add || m.aluOp == il::ExprOp::Sub ||
             m.aluOp == il::ExprOp::Xor || m.aluOp == il::ExprOp::Or)) {
          if (const auto cit = m.bindings.consts.find("imm");
              cit != m.bindings.consts.end() && cit->second == 0) {
            m.kind = VmHandlerKind::RegMove;
            m.aluOp = il::ExprOp::Const;
            score = 79;
          }
        }
        if (isCompareExprOp(m.aluOp)) {
          if (m.kind == VmHandlerKind::StackBinOp) {
            m.kind = VmHandlerKind::StackCmp;
          } else if (m.kind == VmHandlerKind::RegBinOp ||
                     m.kind == VmHandlerKind::RegBinOpImm) {
            m.kind = VmHandlerKind::RegCmp;
          }
        } else if (isFloatArithOp(m.aluOp) &&
                   m.kind == VmHandlerKind::RegBinOp) {
          m.kind = VmHandlerKind::RegFloatBinOp;
        } else if (isCastExprOp(m.aluOp) &&
                   m.kind == VmHandlerKind::RegUnaryOp) {
          m.kind = VmHandlerKind::RegCast;
        }
      }
    }
    consider(std::move(m), score);
  };

  const PatExpr ctx = PatExpr::any("ctx");
  const PatExpr vspAddr = PatExpr::addOffset(ctx, "sp_off");
  const PatExpr vsp = PatExpr::load(vspAddr, "vsp");

  // 1..8 Stack-VM patterns parameterized over slot stride (8, 4, 16 bytes).
  for (const int64_t stride : {int64_t{8}, int64_t{4}, int64_t{16}}) {
    const uint8_t strideBonus = (stride == 8) ? 1 : 0;

    // Stack binary ALU / comparison:
    // *(vsp - 2*stride) = op(*(vsp - 2*stride), *(vsp - stride)); vsp = vsp - stride;
    {
      SubgraphPattern pat;
      pat.addOp(OpPattern{
          il::OpCode::Store,
          {PatExpr::addConst(vsp, -2 * stride),
           PatExpr::unwrapCast(PatExpr::anyBinOp(
               "alu",
               PatExpr::unwrapCast(PatExpr::load(PatExpr::addConst(vsp, -2 * stride))),
               PatExpr::unwrapCast(PatExpr::load(PatExpr::addConst(vsp, -stride)))))},
          "store_res"});
      pat.addOp(OpPattern{il::OpCode::Store,
                          {vspAddr, PatExpr::addConst(vsp, -stride)},
                          "store_vsp"});
      tryPattern(pat, VmHandlerKind::StackBinOp,
                 static_cast<uint8_t>(95 + strideBonus), true);
    }

    // Stack store memory:
    for (const auto& [ptrOff, valOff] :
         {std::pair<int64_t, int64_t>{-2 * stride, -stride},
          std::pair<int64_t, int64_t>{-stride, -2 * stride}}) {
      SubgraphPattern pat;
      pat.addOp(OpPattern{
          il::OpCode::Store,
          {PatExpr::unwrapCast(PatExpr::load(PatExpr::addConst(vsp, ptrOff))),
           PatExpr::unwrapCast(PatExpr::load(PatExpr::addConst(vsp, valOff)))},
          "store_mem"});
      pat.addOp(OpPattern{il::OpCode::Store,
                          {vspAddr, PatExpr::addConst(vsp, -2 * stride)},
                          "store_vsp"});
      tryPattern(pat, VmHandlerKind::StackStoreMem,
                 static_cast<uint8_t>(94 + strideBonus));
    }

    // Stack swap:
    {
      SubgraphPattern pat;
      pat.addOp(OpPattern{
          il::OpCode::Store,
          {PatExpr::addConst(vsp, -2 * stride),
           PatExpr::load(PatExpr::addConst(vsp, -stride))},
          "store_lo"});
      pat.addOp(OpPattern{
          il::OpCode::Store,
          {PatExpr::addConst(vsp, -stride),
           PatExpr::load(PatExpr::addConst(vsp, -2 * stride))},
          "store_hi"});
      tryPattern(pat, VmHandlerKind::StackSwap,
                 static_cast<uint8_t>(93 + strideBonus));
    }

    // Stack load memory:
    {
      SubgraphPattern pat;
      pat.addOp(OpPattern{
          il::OpCode::Store,
          {PatExpr::addConst(vsp, -stride),
           PatExpr::unwrapCast(PatExpr::load(
               PatExpr::unwrapCast(PatExpr::load(PatExpr::addConst(vsp, -stride)))))},
          "store_memval"});
      tryPattern(pat, VmHandlerKind::StackLoadMem,
                 static_cast<uint8_t>(92 + strideBonus));
    }

    // Stack dup:
    {
      SubgraphPattern pat;
      pat.addOp(OpPattern{
          il::OpCode::Store,
          {vsp, PatExpr::load(PatExpr::addConst(vsp, -stride))},
          "store_dup"});
      pat.addOp(OpPattern{il::OpCode::Store,
                          {vspAddr, PatExpr::addConst(vsp, stride)},
                          "store_vsp"});
      tryPattern(pat, VmHandlerKind::StackDup,
                 static_cast<uint8_t>(92 + strideBonus));
    }

    // Stack push register: *vsp = *(ctx + src_off); vsp = vsp + stride;
    {
      SubgraphPattern pat;
      pat.addOp(OpPattern{
          il::OpCode::Store,
          {vsp, PatExpr::unwrapCast(
                    PatExpr::load(PatExpr::addOffset(ctx, "src_off")))},
          "store_push_reg"});
      pat.addOp(OpPattern{il::OpCode::Store,
                          {vspAddr, PatExpr::addConst(vsp, stride)},
                          "store_vsp"});
      tryPattern(pat, VmHandlerKind::StackPushReg,
                 static_cast<uint8_t>(91 + strideBonus));
    }

    // Stack push constant:
    {
      SubgraphPattern pat;
      pat.addOp(OpPattern{il::OpCode::Store,
                          {vsp, PatExpr::constant("imm")},
                          "store_push"});
      pat.addOp(OpPattern{il::OpCode::Store,
                          {vspAddr, PatExpr::addConst(vsp, stride)},
                          "store_vsp"});
      tryPattern(pat, VmHandlerKind::StackPushConst,
                 static_cast<uint8_t>(91 + strideBonus));
    }

    // Stack pop into context slot:
    {
      SubgraphPattern pat;
      pat.addOp(OpPattern{
          il::OpCode::Store,
          {PatExpr::addOffset(ctx, "dst_off"),
           PatExpr::unwrapCast(PatExpr::load(PatExpr::addConst(vsp, -stride)))},
          "store_dst"});
      pat.addOp(OpPattern{il::OpCode::Store,
                          {vspAddr, PatExpr::addConst(vsp, -stride)},
                          "store_vsp"});
      tryPattern(pat, VmHandlerKind::StackPop,
                 static_cast<uint8_t>(90 + strideBonus));
    }

    // Stack pop discard:
    {
      SubgraphPattern pat;
      pat.addOp(OpPattern{il::OpCode::Store,
                          {vspAddr, PatExpr::addConst(vsp, -stride)},
                          "store_vsp"});
      tryPattern(pat, VmHandlerKind::StackPop,
                 static_cast<uint8_t>(87 + strideBonus));
    }

    // Stack allocate / adjust (positive or non-unit stride): vsp = vsp + delta;
    {
      SubgraphPattern pat;
      pat.addOp(OpPattern{
          il::OpCode::Store,
          {vspAddr, PatExpr::addOffset(vsp, "delta")},
          "store_vsp"});
      VmHandlerMatch m;
      if (pat.matchBlock(fn, block, m.bindings)) {
        const auto it = m.bindings.offsets.find("delta");
        if (it != m.bindings.offsets.end() && it->second != 0 &&
            it->second != -stride) {
          m.kind = VmHandlerKind::StackAdj;
          m.block = block;
          consider(std::move(m), 84);
        }
      }
    }

    // Stack unary ALU:
    {
      SubgraphPattern pat;
      pat.addOp(OpPattern{
          il::OpCode::Store,
          {PatExpr::addConst(vsp, -stride),
           PatExpr::anyUnaryOp(
               "alu", PatExpr::unwrapCast(PatExpr::load(PatExpr::addConst(vsp, -stride))))},
          "store_res"});
      tryPattern(pat, VmHandlerKind::StackUnaryOp,
                 static_cast<uint8_t>(89 + strideBonus), true);
    }
  }

  // 9. Register VM (fixed ctx + off):
  classifyRegAluPatterns(
      PatExpr::addOffset(ctx, "dst_off"),
      PatExpr::load(PatExpr::addOffset(ctx, "src1_off")),
      PatExpr::load(PatExpr::addOffset(ctx, "src2_off")),
      PatExpr::load(PatExpr::addOffset(ctx, "src_off")), false, tryPattern);

  // 10. Register VM (indexed regfile stored in ctx slot: *(ctx + regs_off) + idx * scale + off):
  {
    const PatExpr regFilePtr = PatExpr::load(PatExpr::addOffset(ctx, "regs_off"));
    const PatExpr iDst = PatExpr::indexedSlot(
        regFilePtr, PatExpr::any("dst_idx"), "scale", "dst_slot_off");
    const PatExpr iSrc1 = PatExpr::indexedSlot(
        regFilePtr, PatExpr::any("src1_idx"), "scale", "src1_slot_off");
    const PatExpr iSrc2 = PatExpr::indexedSlot(
        regFilePtr, PatExpr::any("src2_idx"), "scale", "src2_slot_off");
    const PatExpr iSrc = PatExpr::indexedSlot(
        regFilePtr, PatExpr::any("src_idx"), "scale", "src_slot_off");
    classifyRegAluPatterns(iDst, PatExpr::load(iSrc1),
                           PatExpr::load(iSrc2), PatExpr::load(iSrc), true,
                           tryPattern);
  }

  // 11. Register VM (indexed directly off ctx/regfile base: base + idx * scale + off):
  {
    const PatExpr base = PatExpr::any("reg_base");
    const PatExpr iDst = PatExpr::indexedSlot(
        base, PatExpr::any("dst_idx"), "scale", "dst_slot_off");
    const PatExpr iSrc1 = PatExpr::indexedSlot(
        base, PatExpr::any("src1_idx"), "scale", "src1_slot_off");
    const PatExpr iSrc2 = PatExpr::indexedSlot(
        base, PatExpr::any("src2_idx"), "scale", "src2_slot_off");
    const PatExpr iSrc = PatExpr::indexedSlot(
        base, PatExpr::any("src_idx"), "scale", "src_slot_off");
    classifyRegAluPatterns(iDst, PatExpr::load(iSrc1),
                           PatExpr::load(iSrc2), PatExpr::load(iSrc), true,
                           tryPattern);
  }

  // 12. VM conditional jump (Store(pc, Select(cond, t, f)) or CondBranch):
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {PatExpr::addOffset(ctx, "pc_off"),
         PatExpr::op(il::ExprOp::Select,
                     {PatExpr::any("cond"), PatExpr::any("t_pc"),
                      PatExpr::any("f_pc")})},
        "store_pc"});
    tryPattern(pat, VmHandlerKind::VmCondJump, 83);
  }
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{il::OpCode::CondBranch, {PatExpr::any("cond")}, "brc"});
    tryPattern(pat, VmHandlerKind::VmCondJump, 81);
  }

  // 13. External/native call or syscall/intrinsic inside handler:
  bool hasAnyStore = false;
  bool hasCondBranch = false;
  bool hasReturn = false;
  for (const il::OpId opId : fn.block(block).ops) {
    const il::Op& op = fn.op(opId);
    if (op.code == il::OpCode::Store) {
      hasAnyStore = true;
    } else if (op.code == il::OpCode::CondBranch) {
      hasCondBranch = true;
    } else if (op.code == il::OpCode::Return) {
      hasReturn = true;
    } else if (op.code == il::OpCode::Call) {
      VmHandlerMatch m;
      m.kind = VmHandlerKind::VmCall;
      m.block = block;
      m.bindings.ops.emplace("call", opId);
      const auto operands = fn.operands(op);
      if (!operands.empty()) {
        m.bindings.exprs.emplace("target", operands[0]);
        uint64_t targetVa = 0;
        if (fn.asConstant(operands[0], targetVa)) {
          m.bindings.consts.emplace("target", targetVa);
          m.note = "direct";
        } else {
          m.note = "indirect";
        }
      }
      consider(std::move(m), 89);
    } else if (op.code == il::OpCode::Intrinsic) {
      const std::string_view iname = fn.nameOf(op.payload);
      if (iname.find("svc") != std::string_view::npos ||
          iname.find("syscall") != std::string_view::npos) {
        VmHandlerMatch m;
        m.kind = VmHandlerKind::VmSyscall;
        m.block = block;
        m.note = std::string(iname);
        m.bindings.ops.emplace("syscall", opId);
        consider(std::move(m), 87);
      }
    }
  }

  // Pure VM return/exit block (avoid misclassifying trailing Return after failed stores).
  if (!best.has_value() && hasReturn && !hasAnyStore && !hasCondBranch) {
    VmHandlerMatch m;
    m.kind = VmHandlerKind::VmRet;
    m.block = block;
    consider(std::move(m), 60);
  }

  return best.value_or(VmHandlerMatch{});
}

VmHandlerMatch classifyVmHandler(const il::Function& fn) {
  for (const il::BlockId bid : fn.blockHandles()) {
    VmHandlerMatch m = classifyVmHandlerBlock(fn, bid);
    if (m.kind != VmHandlerKind::Unknown) {
      return m;
    }
  }
  return {};
}

}  // namespace xdec::analysis
