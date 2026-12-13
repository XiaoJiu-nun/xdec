#include "ssa/ssa_internal.h"

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "xdec/analysis/call_abi.h"
#include "xdec/il/function.h"

namespace xdec::passes {

/// Demand-driven global DCE. A value is needed when a side-effecting op or a
/// branch condition reads it, or when it feeds the definition of a needed
/// value; everything else — phis and loads — goes. A single backward sweep from
/// observable roots already computes the exact live closure because removing
/// dead Phis and Loads never drops any operand of a live op.
bool ssaDce(il::Function& function) {
  std::vector<uint8_t> needed(function.valueCount(), 0);
  std::vector<uint8_t> visitedExprs(function.exprCount(), 0);
  std::vector<il::ValueId> work;
  std::vector<il::ExprId> exprWork;

  const auto mark = [&](il::ExprId root) {
    exprWork.clear();
    exprWork.push_back(root);
    while (!exprWork.empty()) {
      const il::ExprId id = exprWork.back();
      exprWork.pop_back();
      const uint32_t idx = id.index();
      if (idx >= visitedExprs.size()) {
        visitedExprs.resize(std::max<std::size_t>(function.exprCount(), idx + 1), 0);
      }
      if (visitedExprs[idx] != 0) {
        continue;
      }
      visitedExprs[idx] = 1;
  const il::Expr& expr = function.expr(id);
  if (expr.op == il::ExprOp::Value) {
    const auto value = il::ValueId{static_cast<uint32_t>(expr.immediate)};
        if (value.valid() && value.index() < needed.size() && needed[value.index()] == 0) {
          needed[value.index()] = 1;
      work.push_back(value);
    }
        continue;
  }
  for (unsigned index = 0; index < expr.operandCount; ++index) {
        exprWork.push_back(expr.operands[index]);
      }
    }
  };

    // Roots: whatever the program observes — memory writes, calls, intrinsics,
    // and the conditions that steer control flow.
    for (const il::BlockId blockId : function.blockHandles()) {
      for (const il::OpId opId : function.block(blockId).ops) {
        const il::Op& op = function.op(opId);
        if (!il::hasSideEffects(op.code) && !op.isTerminator()) {
          continue;
        }
        for (const il::ExprId operand : function.operands(op)) {
          mark(operand);
        }
      }
    }
    // Propagate: a needed value's definition needs its own inputs.
    while (!work.empty()) {
      const il::ValueId value = work.back();
      work.pop_back();
      const il::ValueInfo& info = function.value(value);
      if (!info.definition.valid() || !function.hasOp(info.definition)) {
        continue;
      }
      for (const il::ExprId operand : function.operands(function.op(info.definition))) {
        mark(operand);
      }
    }
    std::vector<std::pair<il::BlockId, il::OpId>> dead;
    for (const il::BlockId blockId : function.blockHandles()) {
      for (const il::OpId opId : function.block(blockId).ops) {
        const il::Op& op = function.op(opId);
        if ((op.code == il::OpCode::Phi || op.code == il::OpCode::Load) &&
          op.result.valid() && op.result.index() < needed.size() &&
          needed[op.result.index()] == 0) {
          dead.emplace_back(blockId, opId);
        }
      }
    }
    if (dead.empty()) {
    return false;
    }
    for (const auto& [blockId, opId] : dead) {
      function.removeOp(blockId, opId);
    }
  return true;
}

/// True when an untracked vector/float root (`q0..q7`, `q16..q31`, etc.) is
/// caller-saved under AAPCS64 and therefore clobbered by any ordinary Call.
[[nodiscard]] bool isCallerSavedVectorRoot(std::string_view name) noexcept {
  if (name.size() < 2 || (name[0] != 'q' && name[0] != 'v' && name[0] != 'd')) {
    return false;
  }
  unsigned number = 0;
  const char* begin = name.data() + 1;
  const char* end = name.data() + name.size();
  const auto [ptr, ec] = std::from_chars(begin, end, number);
  if (ec != std::errc{} || ptr != end) {
    return false;
  }
  return number <= 7 || (number >= 16 && number <= 31);
}

/// Removes `WriteReg` ops on untracked (`Vector`/`Float`) registers when the
/// written value is never read before being completely overwritten or clobbered
/// by a `Call` in the same basic block.
bool deadUntrackedRegWrites(il::Function& function,
                            const analysis::CallNameSources& names) {
  std::vector<std::pair<il::BlockId, il::OpId>> dead;
  const auto& regs = function.registers();

  std::unordered_set<uint32_t> readRoots;
  bool hasSretX8 = false;
  std::vector<il::ExprId> exprWork;
  std::vector<uint8_t> seenExpr(function.exprCount(), 0);
  const auto scanSret = [&](il::ExprId root) {
    if (!root.valid()) {
      return;
    }
    exprWork.clear();
    exprWork.push_back(root);
    while (!exprWork.empty()) {
      const il::ExprId id = exprWork.back();
      exprWork.pop_back();
      if (id.index() < seenExpr.size()) {
        if (seenExpr[id.index()] != 0) {
          continue;
        }
        seenExpr[id.index()] = 1;
      }
      const il::Expr& e = function.expr(id);
      if (e.op == il::ExprOp::EntryReg) {
        const il::RegId r{static_cast<uint32_t>(e.immediate)};
        if (regs.contains(r) && regs.nameOf(r) == "x8") {
          hasSretX8 = true;
        }
      } else {
        for (unsigned i = 0; i < e.operandCount; ++i) {
          exprWork.push_back(e.operands[i]);
        }
      }
    }
  };
  for (const il::BlockId blockId : function.blockHandles()) {
    for (const il::OpId opId : function.block(blockId).ops) {
      const il::Op& op = function.op(opId);
      if (op.code == il::OpCode::ReadReg) {
        readRoots.insert(regs.rootOf(op.reg()).index());
      }
      for (const il::ExprId operand : function.operands(op)) {
        scanSret(operand);
      }
    }
  }

  for (const il::BlockId blockId : function.blockHandles()) {
    std::unordered_map<uint32_t, std::vector<il::OpId>> pending;
    for (const il::OpId opId : function.block(blockId).ops) {
      const il::Op& op = function.op(opId);
      if (op.code == il::OpCode::ReadReg) {
        const il::RegId root = regs.rootOf(op.reg());
        pending.erase(root.index());
        continue;
      }
      if (op.code == il::OpCode::WriteReg) {
        const il::RegId reg = op.reg();
        const il::RegId root = regs.rootOf(reg);
        const il::RegisterInfo& rootInfo = regs[root];
        if (rootInfo.regClass != il::RegClass::Vector &&
            rootInfo.regClass != il::RegClass::Float) {
          continue;
        }
        if (!readRoots.contains(root.index())) {
          const std::string_view rname = regs.nameOf(root);
          const bool isQ0 = (rname == "q0" || rname == "v0" || rname == "d0");
          if (isCallerSavedVectorRoot(rname) && (!isQ0 || hasSretX8)) {
            dead.emplace_back(blockId, opId);
            continue;
          }
        }
        const il::RegisterInfo& regInfo = regs[reg];
        if (!regInfo.isSubRegister() || regInfo.zeroExtendsParent) {
          if (const auto it = pending.find(root.index()); it != pending.end()) {
            for (const il::OpId prev : it->second) {
              dead.emplace_back(blockId, prev);
            }
            it->second.clear();
          }
        }
        pending[root.index()].push_back(opId);
        continue;
      }
      if (op.code == il::OpCode::Call) {
        const auto operands = function.operands(op);
        bool preserving = false;
        if (!operands.empty()) {
          const std::optional<std::string> targetName =
              analysis::callTargetName(function, operands[0], names);
          preserving = targetName.has_value() &&
                       analysis::isRegisterPreservingHelper(*targetName);
        }
        if (!preserving) {
          for (const auto& [rootIdx, ops] : pending) {
            if (isCallerSavedVectorRoot(regs.nameOf(il::RegId{rootIdx}))) {
              for (const il::OpId prev : ops) {
                dead.emplace_back(blockId, prev);
              }
            }
          }
        }
        pending.clear();
        continue;
      }
      if (op.code == il::OpCode::Intrinsic || op.code == il::OpCode::Unimplemented ||
          op.isTerminator()) {
        pending.clear();
      }
    }
  }

  if (dead.empty()) {
    return false;
  }
  for (const auto& [blockId, opId] : dead) {
    function.removeOp(blockId, opId);
  }
  return true;
}

namespace {

/// Matches `EntryReg(sp) + const_offset` or `EntryReg(sp) - const_offset` or
/// bare `EntryReg(sp)` and returns the signed offset.
std::optional<int64_t> matchLocalStackOffset(const il::Function& fn,
                                             il::ExprId exprId,
                                             il::RegId spReg) noexcept {
  if (!exprId.valid()) return std::nullopt;
  const il::Expr& e = fn.expr(exprId);
  if (e.op == il::ExprOp::EntryReg &&
      static_cast<uint32_t>(e.immediate) == spReg.index()) {
    return int64_t{0};
  }
  if ((e.op == il::ExprOp::Add || e.op == il::ExprOp::Sub) &&
      e.operandCount == 2) {
    uint64_t imm = 0;
    if (fn.asConstant(e.operands[1], imm)) {
      if (auto base = matchLocalStackOffset(fn, e.operands[0], spReg); base) {
        const int64_t delta = static_cast<int64_t>(imm);
        return e.op == il::ExprOp::Add ? (*base + delta) : (*base - delta);
      }
    }
    if (e.op == il::ExprOp::Add && fn.asConstant(e.operands[0], imm)) {
      if (auto base = matchLocalStackOffset(fn, e.operands[1], spReg); base) {
        return *base + static_cast<int64_t>(imm);
      }
    }
  }
  return std::nullopt;
}

bool exprReferencesReg(const il::Function& fn, il::ExprId root,
                       il::RegId targetReg) {
  std::vector<il::ExprId> work{root};
  std::unordered_set<uint32_t> seen;
  while (!work.empty()) {
    const il::ExprId id = work.back();
    work.pop_back();
    if (!id.valid() || !seen.insert(id.index()).second) continue;
    const il::Expr& e = fn.expr(id);
    if (e.op == il::ExprOp::EntryReg &&
        static_cast<uint32_t>(e.immediate) == targetReg.index()) {
      return true;
    }
    for (unsigned i = 0; i < e.operandCount; ++i) {
      work.push_back(e.operands[i]);
    }
  }
  return false;
}

}  // namespace

bool eliminateDeadStackSlotCycles(il::Function& function) {
  const il::RegId spReg = function.registers().find("sp");
  if (!spReg.valid()) {
    return false;
  }

  struct SlotInfo {
    int64_t offset = 0;
    uint32_t widthBytes = 0;
    std::vector<std::pair<il::BlockId, il::OpId>> stores;
    std::vector<il::ValueId> loadValues;
    bool escaped = false;
  };

  std::unordered_map<int64_t, SlotInfo> slots;
  std::unordered_map<uint32_t, int64_t> loadValueToSlot;
  std::unordered_set<uint32_t> candidateStoreOps;
  bool wholeStackEscaped = false;

  // Step 1: Identify non-escaped private local stack slots (sp + off, off < 0).
  for (const il::BlockId bid : function.blockHandles()) {
    for (const il::OpId oid : function.block(bid).ops) {
      const il::Op& op = function.op(oid);
      const auto operands = function.operands(op);
      if (op.code == il::OpCode::Store && operands.size() >= 2) {
        const auto off = matchLocalStackOffset(function, operands[0], spReg);
        if (off.has_value() && *off < 0 && op.type.bits() >= 8) {
          SlotInfo& info = slots[*off];
          info.offset = *off;
          const uint32_t bytes = (op.type.bits() + 7) / 8;
          if (info.widthBytes != 0 && info.widthBytes != bytes) {
            info.escaped = true;
          }
          info.widthBytes = std::max(info.widthBytes, bytes);
          info.stores.emplace_back(bid, oid);
          candidateStoreOps.insert(oid.index());
        } else if (exprReferencesReg(function, operands[0], spReg)) {
          // Dynamic stack-relative store could alias any local slot.
          wholeStackEscaped = true;
          break;
        }
        // Storing a stack pointer address into memory escapes that slot.
        if (exprReferencesReg(function, operands[1], spReg)) {
          wholeStackEscaped = true;
          break;
        }
      } else if (op.code == il::OpCode::Load && !operands.empty()) {
        const auto off = matchLocalStackOffset(function, operands[0], spReg);
        if (off.has_value() && *off < 0 && op.type.bits() >= 8) {
          SlotInfo& info = slots[*off];
          info.offset = *off;
          const uint32_t bytes = (op.type.bits() + 7) / 8;
          if (info.widthBytes != 0 && info.widthBytes != bytes) {
            info.escaped = true;
          }
          info.widthBytes = std::max(info.widthBytes, bytes);
          if (op.result.valid()) {
            info.loadValues.push_back(op.result);
            loadValueToSlot[op.result.index()] = *off;
          }
        } else if (exprReferencesReg(function, operands[0], spReg)) {
          wholeStackEscaped = true;
          break;
        }
      } else {
        // Any other op (Call, Intrinsic, Phi, Return, etc.) taking a
        // stack-derived address conservatively escapes the local frame so
        // downstream derived pointers (e.g. `phi(sp-0x10, sp-0x20) + 8`) can
        // never alias a slot we delete.
        for (const il::ExprId e : operands) {
          if (exprReferencesReg(function, e, spReg)) {
            if (op.code == il::OpCode::Call || op.code == il::OpCode::Intrinsic ||
                op.code == il::OpCode::Return || op.code == il::OpCode::Phi) {
              wholeStackEscaped = true;
              break;
            }
            if (auto off = matchLocalStackOffset(function, e, spReg); off) {
              if (*off < 0) {
                slots[*off].escaped = true;
              }
            } else {
              wholeStackEscaped = true;
              break;
            }
          }
        }
      }
    }
    if (wholeStackEscaped) return false;
  }

  if (slots.empty()) return false;

  // Check for overlapping local slot byte ranges; mark overlapping slots escaped.
  std::vector<std::pair<int64_t, uint32_t>> intervals;
  intervals.reserve(slots.size());
  for (const auto& [off, info] : slots) {
    intervals.emplace_back(off, info.widthBytes);
  }
  std::sort(intervals.begin(), intervals.end());
  for (std::size_t i = 1; i < intervals.size(); ++i) {
    const int64_t prevEnd =
        intervals[i - 1].first + static_cast<int64_t>(intervals[i - 1].second);
    if (intervals[i].first < prevEnd) {
      slots[intervals[i - 1].first].escaped = true;
      slots[intervals[i].first].escaped = true;
    }
  }

  // Step 2: Demand-driven reachability from all true observable roots
  // (excluding stores to non-escaped candidate local stack slots).
  std::vector<uint8_t> neededVal(function.valueCount(), 0);
  std::vector<uint8_t> visitedExpr(function.exprCount(), 0);
  std::unordered_set<int64_t> liveSlots;
  std::vector<il::ValueId> valWork;
  std::vector<il::ExprId> exprWork;

  auto markExpr = [&](il::ExprId root) {
    exprWork.clear();
    exprWork.push_back(root);
    while (!exprWork.empty()) {
      const il::ExprId id = exprWork.back();
      exprWork.pop_back();
      const uint32_t idx = id.index();
      if (idx >= visitedExpr.size()) {
        visitedExpr.resize(std::max<std::size_t>(function.exprCount(), idx + 1), 0);
      }
      if (visitedExpr[idx] != 0) continue;
      visitedExpr[idx] = 1;
      const il::Expr& e = function.expr(id);
      if (e.op == il::ExprOp::Value) {
        const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
        if (vid.valid() && vid.index() < neededVal.size() &&
            neededVal[vid.index()] == 0) {
          neededVal[vid.index()] = 1;
          valWork.push_back(vid);
        }
        continue;
      }
      for (unsigned i = 0; i < e.operandCount; ++i) {
        exprWork.push_back(e.operands[i]);
      }
    }
  };

  // Seed observable roots.
  for (const il::BlockId bid : function.blockHandles()) {
    for (const il::OpId oid : function.block(bid).ops) {
      const il::Op& op = function.op(oid);
      if (!il::hasSideEffects(op.code) && !op.isTerminator()) continue;
      if (op.code == il::OpCode::Store && candidateStoreOps.contains(oid.index())) {
        const auto off = matchLocalStackOffset(function, function.operands(op)[0], spReg);
        if (off.has_value() && !slots[*off].escaped) {
          continue;  // Non-escaped candidate store: only live if its slot is live.
        }
      }
      for (const il::ExprId e : function.operands(op)) {
        markExpr(e);
      }
    }
  }

  // Propagate liveness across SSA values and live local stack slots.
  while (!valWork.empty()) {
    const il::ValueId vid = valWork.back();
    valWork.pop_back();

    // If this live value came from loading a candidate slot, that slot is live!
    if (const auto it = loadValueToSlot.find(vid.index());
        it != loadValueToSlot.end()) {
      const int64_t slotOff = it->second;
      if (liveSlots.insert(slotOff).second) {
        for (const auto& [sBid, sOid] : slots[slotOff].stores) {
          (void)sBid;
          const il::Op& storeOp = function.op(sOid);
          for (const il::ExprId e : function.operands(storeOp)) {
            markExpr(e);
          }
        }
      }
    }

    const il::ValueInfo& info = function.value(vid);
    if (!info.definition.valid() || !function.hasOp(info.definition)) continue;
    for (const il::ExprId e : function.operands(function.op(info.definition))) {
      markExpr(e);
    }
  }

  // Step 3: Pushan §6.1 S3 — only eliminate non-escaped local stack slots that
  // are truly self-referencing (i.e. have at least one Load AND at least one
  // Store whose stored value transitively depends on a dead candidate slot's
  // Load). Ordinary write-only locals (such as outgoing stack arguments or
  // prologue saves with no reload) are left untouched for stack-prop / vars.
  auto storeDependsOnDeadLoad = [&](il::OpId storeOpId) -> bool {
    const il::Op& sop = function.op(storeOpId);
    const auto sops = function.operands(sop);
    if (sops.size() < 2) return false;
    std::vector<il::ExprId> eWork{sops[1]};
    std::unordered_set<uint32_t> eSeen;
    std::unordered_set<uint32_t> vSeen;
    while (!eWork.empty()) {
      const il::ExprId eid = eWork.back();
      eWork.pop_back();
      if (!eid.valid() || !eSeen.insert(eid.index()).second) continue;
      const il::Expr& e = function.expr(eid);
      if (e.op == il::ExprOp::Value) {
        const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
        if (!vid.valid() || !vSeen.insert(vid.index()).second) continue;
        if (const auto lit = loadValueToSlot.find(vid.index());
            lit != loadValueToSlot.end() && !liveSlots.contains(lit->second)) {
          return true;
        }
        const il::ValueInfo& vinfo = function.value(vid);
        if (vinfo.definition.valid() && function.hasOp(vinfo.definition)) {
          for (const il::ExprId dep :
               function.operands(function.op(vinfo.definition))) {
            eWork.push_back(dep);
          }
        }
        continue;
      }
      for (unsigned i = 0; i < e.operandCount; ++i) {
        eWork.push_back(e.operands[i]);
      }
    }
    return false;
  };

  std::vector<std::pair<il::BlockId, il::OpId>> deadStores;
  for (const auto& [off, info] : slots) {
    if (info.escaped || info.stores.empty() || info.loadValues.empty() ||
        liveSlots.contains(off)) {
      continue;
    }
    bool selfReferencing = false;
    for (const auto& [bid, oid] : info.stores) {
      (void)bid;
      if (storeDependsOnDeadLoad(oid)) {
        selfReferencing = true;
        break;
      }
    }
    if (!selfReferencing) continue;
    for (const auto& [bid, oid] : info.stores) {
      deadStores.emplace_back(bid, oid);
    }
  }

  if (deadStores.empty()) return false;
  for (const auto& [bid, oid] : deadStores) {
    function.removeOp(bid, oid);
  }
  return true;
}

}  // namespace xdec::passes
