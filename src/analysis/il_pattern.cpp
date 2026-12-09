#include "xdec/analysis/il_pattern.h"

#include <optional>
#include <utility>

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
      return true;
    default:
      return false;
  }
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
  }
  return "unknown";
}

VmHandlerMatch classifyVmHandlerBlock(const il::Function& fn,
                                      il::BlockId block) {
  if (!block.valid() || !fn.hasBlock(block)) {
    return {};
  }

  const PatExpr vspAddr = PatExpr::addOffset(PatExpr::any("ctx"), "sp_off");
  const PatExpr vsp = PatExpr::load(vspAddr, "vsp");

  auto tryPattern = [&](const SubgraphPattern& pat, VmHandlerKind kind,
                        bool hasAlu = false) -> std::optional<VmHandlerMatch> {
    VmHandlerMatch m;
    if (pat.matchBlock(fn, block, m.bindings)) {
      m.kind = kind;
      m.block = block;
      if (hasAlu) {
        if (const auto it = m.bindings.exprOps.find("alu");
            it != m.bindings.exprOps.end()) {
          m.aluOp = it->second;
        }
      }
      return m;
    }
    return std::nullopt;
  };

  // 1. Stack binary ALU:
  //    *(vsp - 16) = op(*(vsp - 16), *(vsp - 8)); vsp = vsp - 8;
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {PatExpr::addConst(vsp, -16),
         PatExpr::anyBinOp("alu", PatExpr::load(PatExpr::addConst(vsp, -16)),
                           PatExpr::load(PatExpr::addConst(vsp, -8)))},
        "store_res"});
    pat.addOp(OpPattern{il::OpCode::Store,
                        {vspAddr, PatExpr::addConst(vsp, -8)},
                        "store_vsp"});
    if (auto m = tryPattern(pat, VmHandlerKind::StackBinOp, true)) {
      return *m;
    }
  }

  // 2. Stack store memory:
  //    *(*(vsp - 16)) = *(vsp - 8); vsp = vsp - 16;
  //    or *(*(vsp - 8)) = *(vsp - 16); vsp = vsp - 16;
  for (const auto [ptrOff, valOff] :
       {std::pair<int64_t, int64_t>{-16, -8},
        std::pair<int64_t, int64_t>{-8, -16}}) {
    SubgraphPattern pat;
    pat.addOp(OpPattern{il::OpCode::Store,
                        {PatExpr::load(PatExpr::addConst(vsp, ptrOff)),
                         PatExpr::load(PatExpr::addConst(vsp, valOff))},
                        "store_mem"});
    pat.addOp(OpPattern{il::OpCode::Store,
                        {vspAddr, PatExpr::addConst(vsp, -16)},
                        "store_vsp"});
    if (auto m = tryPattern(pat, VmHandlerKind::StackStoreMem)) {
      return *m;
    }
  }

  // 3. Stack swap:
  //    *(vsp - 16) = *(vsp - 8); *(vsp - 8) = *(vsp - 16);
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{il::OpCode::Store,
                        {PatExpr::addConst(vsp, -16),
                         PatExpr::load(PatExpr::addConst(vsp, -8))},
                        "store_lo"});
    pat.addOp(OpPattern{il::OpCode::Store,
                        {PatExpr::addConst(vsp, -8),
                         PatExpr::load(PatExpr::addConst(vsp, -16))},
                        "store_hi"});
    if (auto m = tryPattern(pat, VmHandlerKind::StackSwap)) {
      return *m;
    }
  }

  // 4. Stack load memory:
  //    *(vsp - 8) = *(*(vsp - 8));
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {PatExpr::addConst(vsp, -8),
         PatExpr::load(PatExpr::load(PatExpr::addConst(vsp, -8)))},
        "store_memval"});
    if (auto m = tryPattern(pat, VmHandlerKind::StackLoadMem)) {
      return *m;
    }
  }

  // 5. Stack duplicate (dup):
  //    *vsp = *(vsp - 8); vsp = vsp + 8;
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{il::OpCode::Store,
                        {vsp, PatExpr::load(PatExpr::addConst(vsp, -8))},
                        "store_dup"});
    pat.addOp(OpPattern{il::OpCode::Store,
                        {vspAddr, PatExpr::addConst(vsp, 8)},
                        "store_vsp"});
    if (auto m = tryPattern(pat, VmHandlerKind::StackDup)) {
      return *m;
    }
  }

  // 6. Stack push constant:
  //    *vsp = Const(imm); vsp = vsp + 8;
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{il::OpCode::Store,
                        {vsp, PatExpr::constant("imm")},
                        "store_push"});
    pat.addOp(OpPattern{il::OpCode::Store,
                        {vspAddr, PatExpr::addConst(vsp, 8)},
                        "store_vsp"});
    if (auto m = tryPattern(pat, VmHandlerKind::StackPushConst)) {
      return *m;
    }
  }

  // 7. Stack pop (into context slot or discard):
  //    *(ctx + dst_off) = *(vsp - 8); vsp = vsp - 8;
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {PatExpr::addOffset(PatExpr::any("ctx"), "dst_off"),
         PatExpr::load(PatExpr::addConst(vsp, -8))},
        "store_dst"});
    pat.addOp(OpPattern{il::OpCode::Store,
                        {vspAddr, PatExpr::addConst(vsp, -8)},
                        "store_vsp"});
    if (auto m = tryPattern(pat, VmHandlerKind::StackPop)) {
      return *m;
    }
  }
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{il::OpCode::Store,
                        {vspAddr, PatExpr::addConst(vsp, -8)},
                        "store_vsp"});
    if (auto m = tryPattern(pat, VmHandlerKind::StackPop)) {
      return *m;
    }
  }

  // 8. Stack unary ALU (in-place top of stack):
  //    *(vsp - 8) = unary_op(*(vsp - 8));
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {PatExpr::addConst(vsp, -8),
         PatExpr::anyUnaryOp("alu", PatExpr::load(PatExpr::addConst(vsp, -8)))},
        "store_res"});
    if (auto m = tryPattern(pat, VmHandlerKind::StackUnaryOp, true)) {
      return *m;
    }
  }

  // 9. Register VM binary ALU:
  //    *(ctx + dst_off) = op(*(ctx + src1_off), *(ctx + src2_off));
  {
    const PatExpr ctx = PatExpr::any("ctx");
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {PatExpr::addOffset(ctx, "dst_off"),
         PatExpr::anyBinOp("alu",
                           PatExpr::load(PatExpr::addOffset(ctx, "src1_off")),
                           PatExpr::load(PatExpr::addOffset(ctx, "src2_off")))},
        "store_res"});
    if (auto m = tryPattern(pat, VmHandlerKind::RegBinOp, true)) {
      return *m;
    }
  }

  // 10. Register VM unary ALU:
  //     *(ctx + dst_off) = unary_op(*(ctx + src_off));
  {
    const PatExpr ctx = PatExpr::any("ctx");
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {PatExpr::addOffset(ctx, "dst_off"),
         PatExpr::anyUnaryOp("alu",
                             PatExpr::load(PatExpr::addOffset(ctx, "src_off")))},
        "store_res"});
    if (auto m = tryPattern(pat, VmHandlerKind::RegUnaryOp, true)) {
      return *m;
    }
  }

  // 11. Register VM move:
  //     *(ctx + dst_off) = *(ctx + src_off);
  {
    const PatExpr ctx = PatExpr::any("ctx");
    SubgraphPattern pat;
    pat.addOp(OpPattern{il::OpCode::Store,
                        {PatExpr::addOffset(ctx, "dst_off"),
                         PatExpr::load(PatExpr::addOffset(ctx, "src_off"))},
                        "store_mov"});
    if (auto m = tryPattern(pat, VmHandlerKind::RegMove)) {
      return *m;
    }
  }

  // 12. Register VM load constant:
  //     *(ctx + dst_off) = Const(imm);
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{il::OpCode::Store,
                        {PatExpr::addOffset(PatExpr::any("ctx"), "dst_off"),
                         PatExpr::constant("imm")},
                        "store_const"});
    if (auto m = tryPattern(pat, VmHandlerKind::RegLoadConst)) {
      return *m;
    }
  }

  // 13. VM conditional jump (either CondBranch or Store(pc, Select(cond, t, f))):
  {
    SubgraphPattern pat;
    pat.addOp(OpPattern{
        il::OpCode::Store,
        {PatExpr::addOffset(PatExpr::any("ctx"), "pc_off"),
         PatExpr::op(il::ExprOp::Select,
                     {PatExpr::any("cond"), PatExpr::any("t_pc"),
                      PatExpr::any("f_pc")})},
        "store_pc"});
    if (auto m = tryPattern(pat, VmHandlerKind::VmCondJump)) {
      return *m;
    }
  }
  {
    SubgraphPattern pat;
    pat.addOp(
        OpPattern{il::OpCode::CondBranch, {PatExpr::any("cond")}, "brc"});
    if (auto m = tryPattern(pat, VmHandlerKind::VmCondJump)) {
      return *m;
    }
  }

  // 14. External/native call inside handler:
  for (const il::OpId opId : fn.block(block).ops) {
    const il::Op& op = fn.op(opId);
    if (op.code == il::OpCode::Call) {
      VmHandlerMatch m;
      m.kind = VmHandlerKind::VmCall;
      m.block = block;
      m.bindings.ops.emplace("call", opId);
      const auto operands = fn.operands(op);
      if (!operands.empty()) {
        m.bindings.exprs.emplace("target", operands[0]);
      }
      return m;
    }
  }

  return {};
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
