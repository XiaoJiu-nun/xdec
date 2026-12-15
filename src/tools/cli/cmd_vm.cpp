// vm-scan and vm-unroll CLI commands.
// observe, decompile: the two commands that run the pass pipeline. The
// heavyweight file of the set -- decompile alone exercises analysis, emit and
// the decompile driver in one function.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "common.h"
#include "options.h"
#include "run_context.h"
#include "session.h"
#include "xdec/support/paths.h"
#include "xdec/analysis/callsite_facts.h"
#include "xdec/analysis/dispatch_region.h"
#include "xdec/analysis/emit_redundancy.h"
#include "xdec/analysis/execution_coverage.h"
#include "xdec/analysis/expr_reuse.h"
#include "xdec/analysis/il_pattern.h"
#include "xdec/analysis/jni_methods.h"
#include "xdec/analysis/path_explorer.h"
#include "xdec/analysis/plt_stub.h"
#include "xdec/analysis/profile.h"
#include "xdec/analysis/vm_analysis.h"
#include "xdec/analysis/vm_discover.h"
#include "xdec/binary/macho_metadata.h"
#include "xdec/decompile/driver.h"
#include "xdec/decompile/emit.h"
#include "xdec/decompile/from_il.h"
#include "xdec/decompile/program_analyzer.h"
#include "xdec/devirt/memory.h"
#include "xdec/devirt/oracle.h"
#include "xdec/devirt/vm_lifter.h"
#include "xdec/devirt/vpc_unroller.h"
#include "xdec/exec/emulator.h"
#include "xdec/exec/image_emu.h"
#include "xdec/exec/vm_emu_probe.h"
#include "xdec/il/printer.h"
#include "xdec/pass/observe.h"
#include "xdec/pass/registry.h"
#include "xdec/passes/builtin.h"
#include "xdec/plugin/loader.h"
#include "xdec/obs/span.h"
#include "xdec/spec/lift.h"
#include "xdec/types/parse.h"
#include "xdec/storage/tracedb.h"
#include "xdec/support/json.h"
#include "xdec/types/syscall_table.h"

namespace xdec::cli {

namespace {

void collectTagCandidatesFromFunction(const xdec::il::Function& fn,
                                      std::vector<uint8_t>& out,
                                      std::size_t cap) {
  std::unordered_map<uint8_t, uint32_t> counts;
  auto isNarrowLoad = [&](il::ExprId eid) -> bool {
    for (unsigned d = 0; d < 4 && eid.valid() && fn.hasExpr(eid); ++d) {
      const il::Expr& e = fn.expr(eid);
      if ((e.op == il::ExprOp::ZExt || e.op == il::ExprOp::SExt ||
           e.op == il::ExprOp::Trunc) &&
          e.operandCount == 1) {
        eid = e.operands[0];
        continue;
      }
      if (e.op == il::ExprOp::And && e.operandCount == 2) {
        uint64_t m = 0;
        if (fn.asConstant(e.operands[1], m) && m <= 0xff) {
          eid = e.operands[0];
          continue;
        }
      }
      if (e.op == il::ExprOp::Value) {
        const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
        if (fn.hasValue(vid) && fn.hasOp(fn.value(vid).definition)) {
          const il::Op& def = fn.op(fn.value(vid).definition);
          return def.code == il::OpCode::Load && def.type.bits() == 8;
        }
      }
      break;
    }
    return false;
  };

  for (uint32_t idx = 0; idx < fn.exprCount(); ++idx) {
    const il::ExprId eid{idx};
    if (!fn.hasExpr(eid)) continue;
    const il::Expr& e = fn.expr(eid);
    if ((e.op != il::ExprOp::CmpEq && e.op != il::ExprOp::CmpNe) ||
        e.operandCount != 2) {
      continue;
    }
    uint64_t c = 0;
    if (fn.asConstant(e.operands[1], c) && c >= 1 && c <= 0x7f &&
        isNarrowLoad(e.operands[0])) {
      ++counts[static_cast<uint8_t>(c)];
    } else if (fn.asConstant(e.operands[0], c) && c >= 1 && c <= 0x7f &&
               isNarrowLoad(e.operands[1])) {
      ++counts[static_cast<uint8_t>(c)];
    }
  }

  std::vector<std::pair<uint32_t, uint8_t>> ranked;
  ranked.reserve(counts.size());
  for (const auto& [tag, cnt] : counts) {
    ranked.emplace_back(cnt, tag);
  }
  std::sort(ranked.begin(), ranked.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  for (const auto& [cnt, tag] : ranked) {
    if (out.size() >= cap) break;
    if (std::find(out.begin(), out.end(), tag) == out.end()) {
      out.push_back(tag);
    }
  }
}

void collectDereferencedCtxPointerOffsets(const xdec::il::Function& fn,
                                          const xdec::spec::SpecEngine& engine,
                                          std::string_view ctxRegName,
                                          std::vector<int64_t>& out,
                                          std::size_t cap) {
  if (ctxRegName.empty()) return;
  const auto& regs = engine.program().registers;
  const il::RegId ctxRegId = regs.find(ctxRegName);
  if (!ctxRegId.valid()) return;
  const uint32_t ctxRoot = regs.rootOf(ctxRegId).index();

  std::function<std::optional<int64_t>(il::ExprId, unsigned)> matchCtxOffset =
      [&](il::ExprId eid, unsigned depth) -> std::optional<int64_t> {
    if (!eid.valid() || !fn.hasExpr(eid) || depth > 4) return std::nullopt;
    const il::Expr& e = fn.expr(eid);
    if (e.op == il::ExprOp::EntryReg &&
        static_cast<uint32_t>(e.immediate) == ctxRoot) {
      return int64_t{0};
    }
    if ((e.op == il::ExprOp::Add || e.op == il::ExprOp::Sub) &&
        e.operandCount == 2) {
      uint64_t c = 0;
      if (fn.asConstant(e.operands[1], c)) {
        if (auto baseOff = matchCtxOffset(e.operands[0], depth + 1)) {
          return e.op == il::ExprOp::Add
                     ? (*baseOff + static_cast<int64_t>(c))
                     : (*baseOff - static_cast<int64_t>(c));
        }
      }
      if (e.op == il::ExprOp::Add && fn.asConstant(e.operands[0], c)) {
        if (auto baseOff = matchCtxOffset(e.operands[1], depth + 1)) {
          return *baseOff + static_cast<int64_t>(c);
        }
      }
    }
    return std::nullopt;
  };

  std::unordered_map<uint32_t, int64_t> loadedCtxPtrVals;
  for (const il::BlockId bid : fn.blockHandles()) {
    for (const il::OpId oid : fn.block(bid).ops) {
      const il::Op& op = fn.op(oid);
      if (op.code == il::OpCode::Load && op.type.bits() == 64 &&
          op.result.valid() && !fn.operands(op).empty()) {
        if (auto off = matchCtxOffset(fn.operands(op)[0], 0);
            off && *off >= 0 && *off < 0x7ff0 && (*off % 8) == 0) {
          loadedCtxPtrVals[op.result.index()] = *off;
        }
      }
    }
  }

  std::unordered_map<int64_t, uint32_t> derefCounts;
  auto scanAddr = [&](il::ExprId root) {
    std::vector<il::ExprId> work{root};
    std::unordered_set<uint32_t> seen;
    while (!work.empty()) {
      const il::ExprId id = work.back();
      work.pop_back();
      if (!id.valid() || !seen.insert(id.index()).second) continue;
      const il::Expr& e = fn.expr(id);
      if (e.op == il::ExprOp::Value) {
        if (auto it = loadedCtxPtrVals.find(static_cast<uint32_t>(e.immediate));
            it != loadedCtxPtrVals.end()) {
          ++derefCounts[it->second];
        }
        continue;
      }
      for (unsigned k = 0; k < e.operandCount; ++k) {
        work.push_back(e.operands[k]);
      }
    }
  };
  for (const il::BlockId bid : fn.blockHandles()) {
    for (const il::OpId oid : fn.block(bid).ops) {
      const il::Op& op = fn.op(oid);
      if ((op.code == il::OpCode::Load || op.code == il::OpCode::Store) &&
          !fn.operands(op).empty()) {
        scanAddr(fn.operands(op)[0]);
      }
    }
  }

  std::vector<std::pair<uint32_t, int64_t>> ranked;
  ranked.reserve(derefCounts.size());
  for (const auto& [off, cnt] : derefCounts) {
    ranked.emplace_back(cnt, off);
  }
  std::sort(ranked.begin(), ranked.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; });
  for (const auto& [cnt, off] : ranked) {
    if (out.size() >= cap) break;
    if (std::find(out.begin(), out.end(), off) == out.end()) {
      out.push_back(off);
    }
  }
}

xdec::exec::VmEmuProbeSpec buildVmEmuProbeSpec(
    const xdec::analysis::VmContextProfile& profile,
    const xdec::il::Function* dispatcherFn,
    const xdec::spec::SpecEngine& engine, std::string_view backendName,
    uint64_t budget, const std::unordered_set<uint64_t>& allStopAddrs,
    uint64_t selfVa, std::optional<uint8_t> explicitTag) {
  xdec::exec::VmEmuProbeSpec spec;
  spec.backendName = std::string(backendName);
  spec.maxInstructions = budget;
  spec.stopOnCall = true;

  const auto& regs = engine.program().registers;
  if (profile.primaryCtxBase.has_value()) {
    const auto& cb = *profile.primaryCtxBase;
    if (cb.kind == xdec::analysis::CanonicalBaseKind::EntryReg) {
      const il::RegId rid{cb.regOrParentId};
      if (rid.index() < regs.size()) {
        spec.ctxBaseRegName = std::string(regs.nameOf(rid));
      } else if (cb.isHostSp) {
        spec.ctxBaseRegName = "sp";
      }
    } else if (cb.kind == xdec::analysis::CanonicalBaseKind::Expr &&
               dispatcherFn != nullptr) {
      const std::string formatted =
          xdec::analysis::formatCanonicalBase(*dispatcherFn, cb);
      if (regs.find(formatted).valid()) {
        spec.ctxBaseRegName = formatted;
      }
    }
  }

  spec.regSlotScale = profile.regSlotScale > 0
                          ? static_cast<uint64_t>(profile.regSlotScale)
                          : 8ULL;
  if (profile.primaryRegFileBase.has_value()) {
    const auto& rf = *profile.primaryRegFileBase;
    if (rf.kind == xdec::analysis::CanonicalBaseKind::LoadedSlot) {
      spec.regFileMode = xdec::exec::VmEmuRegFileMode::IndirectFromCtx;
      spec.regFileOffset = rf.parentOffset;
    } else if (rf.kind == xdec::analysis::CanonicalBaseKind::EntryReg) {
      if (profile.primaryCtxBase.has_value() && rf == *profile.primaryCtxBase) {
        spec.regFileMode = xdec::exec::VmEmuRegFileMode::InlineInCtx;
        spec.regFileOffset = 0;
      } else {
        spec.regFileMode = xdec::exec::VmEmuRegFileMode::DirectRegister;
        const il::RegId rid{rf.regOrParentId};
        if (rid.index() < regs.size()) {
          spec.regFileRegName = std::string(regs.nameOf(rid));
        }
      }
    } else if (rf.kind == xdec::analysis::CanonicalBaseKind::Expr &&
               dispatcherFn != nullptr) {
      const std::string formatted =
          xdec::analysis::formatCanonicalBase(*dispatcherFn, rf);
      // Match `*(<reg>+<hex>)` or `*(<reg>-<hex>)`
      if (formatted.starts_with("*(") && formatted.ends_with(")")) {
        const std::string_view inner =
            std::string_view(formatted).substr(2, formatted.size() - 3);
        const auto signPos = inner.find_first_of("+-");
        if (signPos != std::string_view::npos) {
          const bool neg = inner[signPos] == '-';
          uint64_t offVal = 0;
          if (parseNumber(inner.substr(signPos + 1), offVal)) {
            spec.regFileMode = xdec::exec::VmEmuRegFileMode::IndirectFromCtx;
            spec.regFileOffset = neg ? -static_cast<int64_t>(offVal)
                                     : static_cast<int64_t>(offVal);
          }
        }
      } else if (regs.find(formatted).valid()) {
        spec.regFileMode = xdec::exec::VmEmuRegFileMode::DirectRegister;
        spec.regFileRegName = formatted;
      }
    }
  }

  if (spec.regSlotScale >= 16) {
    spec.slotTagOffset = 8;
    if (explicitTag.has_value()) {
      spec.slotTagCandidates.push_back(*explicitTag);
    } else {
      // Try generic low integer tags (0..3) when slot width suggests a tagged union.
      spec.slotTagCandidates = {0, 1, 2, 3};
    }
  }

  if (profile.insnWordSlot.has_value()) {
    spec.insnWordOffset = profile.insnWordSlot->offset;
  }
  if (profile.vpcSlot.has_value()) {
    spec.vpcOffset = profile.vpcSlot->offset;
  }

  // Generic static scan of `dispatcherFn` for secondary 64-bit pointer slots
  // inside `ctxBase` that are loaded and subsequently dereferenced (e.g.
  // constant pools, upvalue tables, VM state structs).
  if (dispatcherFn != nullptr && !spec.ctxBaseRegName.empty()) {
    collectDereferencedCtxPointerOffsets(
        *dispatcherFn, engine, spec.ctxBaseRegName,
        spec.extraCtxPointerOffsets, 128);
  }

  // Extract up to 3 distinct operand bitfields sorted by shift.
  // Skip pre-scaled jump-table dispatch masks (e.g. `(insn >> 22) & 0x3f8`
  // where `(mask & 1) == 0`), which index dispatch tables rather than registers.
  std::vector<xdec::exec::VmEmuBitfield> fields;
  for (const auto& bf : profile.commonBitfields) {
    if (bf.mask == 0 || (bf.mask & 1ULL) == 0) {
      continue;
    }
    const bool dup = std::any_of(fields.begin(), fields.end(), [&](const auto& f) {
      return f.shift == bf.shift && f.mask == bf.mask;
    });
    if (!dup) {
      fields.push_back(xdec::exec::VmEmuBitfield{
          static_cast<uint8_t>(bf.shift), bf.mask});
    }
  }
  std::sort(fields.begin(), fields.end(),
            [](const auto& a, const auto& b) { return a.shift < b.shift; });
  if (fields.size() > 3) fields.resize(3);
  spec.operandFields = std::move(fields);

  spec.stopAddresses = allStopAddrs;
  spec.stopAddresses.erase(selfVa);
  return spec;
}

}  // namespace

int commandVmScan(std::string_view path, std::span<const std::string_view> options) {
  std::optional<uint64_t> dispatcherAddr;
  std::string symbolName;
  std::optional<uint64_t> tableAddr;
  uint64_t tableCount = 0;
  uint64_t tableStride = 8;
  uint64_t tableShift = 0;
  std::optional<bool> tableSigned;
  std::optional<uint64_t> baseAddr;
  uint64_t rounds = 4;
  bool jsonOut = false;
  bool noDefaultPlugins = false;
  bool autoDiscover = false;
  bool autoScan = false;
  bool bridgeSlices = false;
  uint64_t bridgeIters = 3;
  bool runSpecialize = false;
  bool noHelpers = false;
  bool forceDeep = false;
  bool noDeep = false;
  uint64_t deepCap = 256;
  std::optional<uint64_t> devirtVa;
  std::string devirtFilePath;
  std::string devirtBatchPath;
  uint64_t bcFileOffset = 0;
  uint64_t bcBaseVa = 0x10000ULL;
  std::optional<uint64_t> bootstrapVa;
  uint64_t bcCount = 256;
  std::optional<uint32_t> bcWidth;
  std::string devirtOutPath;
  std::vector<std::string> pluginPaths;
  std::vector<uint64_t> emuInitAddrs;
  bool emuInitArray = false;
  std::string emuBackend{"xdec"};
  uint64_t emuBudget = 200000;
  bool emuProbe = false;
  bool emuVerify = false;
  std::optional<uint8_t> emuTag;
  uint64_t scanJobs = 1;

  std::size_t i = 0;
  if (i < options.size() && !options[i].starts_with("-")) {
    uint64_t addr = 0;
    if (!parseNumber(options[i], addr)) {
      printError("'{}' is not a valid address", options[i]);
      return 1;
    }
    dispatcherAddr = addr;
    ++i;
  }
  while (i < options.size()) {
    const std::string_view opt = options[i++];
    auto takeValue = [&](std::string_view flag, std::string_view& out) -> bool {
      if (i >= options.size()) {
        printError("{} requires an argument", flag);
        return false;
      }
      out = options[i++];
      return true;
    };
    if (opt == "-s" || opt == "--symbol") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      symbolName = std::string(v);
    } else if (opt == "--table") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      uint64_t addr = 0;
      if (!parseNumber(v, addr)) {
        printError("'{}' is not a valid --table address", v);
        return 1;
      }
      tableAddr = addr;
    } else if (opt == "--count") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, tableCount) || tableCount == 0 || tableCount > 4096) {
        printError("invalid --count '{}' (expected 1..4096)", v);
        return 1;
      }
    } else if (opt == "--stride") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, tableStride) ||
          (tableStride != 1 && tableStride != 2 && tableStride != 4 && tableStride != 8)) {
        printError("invalid --stride '{}' (expected 1, 2, 4, or 8)", v);
        return 1;
      }
    } else if (opt == "--shift") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, tableShift) || tableShift > 8) {
        printError("invalid --shift '{}' (expected 0..8)", v);
        return 1;
      }
    } else if (opt == "--signed") {
      tableSigned = true;
    } else if (opt == "--unsigned") {
      tableSigned = false;
    } else if (opt == "--base") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      uint64_t addr = 0;
      if (!parseNumber(v, addr)) {
        printError("'{}' is not a valid --base address", v);
        return 1;
      }
      baseAddr = addr;
    } else if (opt == "--rounds") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, rounds) || rounds == 0) {
        printError("invalid --rounds '{}'", v);
        return 1;
      }
    } else if (opt == "--plugin") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      pluginPaths.emplace_back(v);
    } else if (opt == "--no-default-plugins") {
      noDefaultPlugins = true;
    } else if (opt == "--auto") {
      autoDiscover = true;
    } else if (opt == "--auto-scan") {
      autoDiscover = true;
      autoScan = true;
    } else if (opt == "--bridge") {
      bridgeSlices = true;
    } else if (opt == "--bridge-iters") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, bridgeIters) || bridgeIters == 0 || bridgeIters > 16) {
        printError("invalid --bridge-iters '{}' (expected 1..16)", v);
        return 1;
      }
      bridgeSlices = true;
    } else if (opt == "--specialize") {
      runSpecialize = true;
    } else if (opt == "--no-helpers") {
      noHelpers = true;
    } else if (opt == "--deep") {
      forceDeep = true;
    } else if (opt == "--no-deep") {
      noDeep = true;
    } else if (opt == "--deep-cap") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, deepCap) || deepCap < 16 || deepCap > 2048) {
        printError("invalid --deep-cap '{}' (expected 16..2048)", v);
        return 1;
      }
    } else if (opt == "--devirt") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      uint64_t addr = 0;
      if (!parseNumber(v, addr)) {
        printError("'{}' is not a valid --devirt address", v);
        return 1;
      }
      devirtVa = addr;
    } else if (opt == "--devirt-file") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      devirtFilePath = std::string(v);
    } else if (opt == "--devirt-batch") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      devirtBatchPath = std::string(v);
    } else if (opt == "--bc-offset") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, bcFileOffset)) {
        printError("'{}' is not a valid --bc-offset", v);
        return 1;
      }
    } else if (opt == "--bc-base") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, bcBaseVa)) {
        printError("'{}' is not a valid --bc-base", v);
        return 1;
      }
    } else if (opt == "--bootstrap") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      uint64_t addr = 0;
      if (!parseNumber(v, addr)) {
        printError("'{}' is not a valid --bootstrap address", v);
        return 1;
      }
      bootstrapVa = addr;
    } else if (opt == "--bc-count") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, bcCount) || bcCount == 0 || bcCount > 8192) {
        printError("invalid --bc-count '{}'", v);
        return 1;
      }
    } else if (opt == "--bc-width") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      uint64_t w = 0;
      if (!parseNumber(v, w) || (w != 1 && w != 2 && w != 4 && w != 8)) {
        printError("invalid --bc-width '{}' (expected 1, 2, 4, or 8)", v);
        return 1;
      }
      bcWidth = static_cast<uint32_t>(w);
    } else if (opt == "-o" || opt == "--output") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      devirtOutPath = std::string(v);
    } else if (opt == "-j" || opt == "--jobs") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, scanJobs) || scanJobs == 0 || scanJobs > 32) {
        printError("invalid -j '{}' (expected 1..32)", v);
        return 1;
      }
    } else if (opt == "--json") {
      jsonOut = true;
    } else if (opt == "--emu-init") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      uint64_t addr = 0;
      if (!parseNumber(v, addr)) {
        printError("'{}' is not a valid --emu-init address", v);
        return 1;
      }
      emuInitAddrs.push_back(addr);
    } else if (opt == "--emu-init-array") {
      emuInitArray = true;
    } else if (opt == "--emu-backend") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      emuBackend = std::string(v);
    } else if (opt == "--emu-budget") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, emuBudget) || emuBudget == 0) {
        printError("invalid --emu-budget '{}'", v);
        return 1;
      }
    } else if (opt == "--emu-probe") {
      emuProbe = true;
    } else if (opt == "--emu-verify") {
      emuVerify = true;
    } else if (opt == "--emu-tag") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      uint64_t t = 0;
      if (!parseNumber(v, t) || t > 255) {
        printError("invalid --emu-tag '{}' (expected 0..255)", v);
        return 1;
      }
      emuTag = static_cast<uint8_t>(t);
    } else {
      printError("unknown vm-scan option '{}'", opt);
      return 1;
    }
  }

  if (!autoDiscover && !tableAddr.has_value() && !dispatcherAddr.has_value() &&
      symbolName.empty()) {
    printError(
        "vm-scan needs <address>, -s <symbol>, --table <addr> --count <n>, or --auto");
    return 1;
  }
  if (tableAddr.has_value() && tableCount == 0) {
    printError("vm-scan --table requires --count <n>");
    return 1;
  }

  SessionLoadOptions loadOptions;
  auto session = SessionContext::open(path, loadOptions);
  if (!session) {
    return reportError(session.error());
  }
  if (!applyInitEmulationOverlays(*session->image, *session->engine,
                                  emuInitAddrs, emuInitArray, emuBackend, emuBudget)) {
    return 1;
  }
  const xdec::spec::SpecEngine& engine = *session->engine;
  const BinaryImage& image = *session->image;
  const xdec::ByteReader reader = session->reader();

  if (autoDiscover) {
    const xdec::analysis::VmDiscoveryResult disc =
        xdec::analysis::discoverVmCandidates(image);
    if (!autoScan) {
      if (jsonOut) {
        xdec::json::Value root = xdec::json::Value::object({});
        xdec::json::Value darr = xdec::json::Value::array({});
        for (const auto& d : disc.dispatchers) {
          xdec::json::Value o = xdec::json::Value::object({});
          o.set("va", xdec::json::Value(std::format("{:#x}", d.va)));
          if (!d.symbolName.empty()) {
            o.set("symbol", xdec::json::Value(d.symbolName));
          }
          o.set("indirectBranches",
                xdec::json::Value(static_cast<int64_t>(d.indirectBranches)));
          if (d.associatedTableVa.has_value()) {
            o.set("tableVa",
                  xdec::json::Value(std::format("{:#x}", *d.associatedTableVa)));
            o.set("tableCount",
                  xdec::json::Value(static_cast<int64_t>(d.associatedTableCount)));
          }
          o.set("score", xdec::json::Value(static_cast<int64_t>(d.score)));
          darr.push(std::move(o));
        }
        xdec::json::Value tarr = xdec::json::Value::array({});
        for (const auto& t : disc.tables) {
          xdec::json::Value o = xdec::json::Value::object({});
          o.set("tableVa", xdec::json::Value(std::format("{:#x}", t.tableVa)));
          o.set("stride", xdec::json::Value(static_cast<int64_t>(t.stride)));
          o.set("count", xdec::json::Value(static_cast<int64_t>(t.count)));
          o.set("uniqueTargets",
                xdec::json::Value(static_cast<int64_t>(t.uniqueTargets)));
          o.set("section", xdec::json::Value(t.sectionName));
          o.set("intraFunction", xdec::json::Value(t.looksIntraFunction));
          if (t.suggestedDispatcherVa != 0) {
            o.set("dispatcherVa", xdec::json::Value(std::format(
                                      "{:#x}", t.suggestedDispatcherVa)));
          }
          o.set("score", xdec::json::Value(static_cast<int64_t>(t.score)));
          tarr.push(std::move(o));
        }
        root.set("dispatchers", std::move(darr));
        root.set("tables", std::move(tarr));
        print("{}", root.dump(2));
      } else {
        print("vm-discover: {} dispatcher candidate(s), {} table candidate(s)",
              disc.dispatchers.size(), disc.tables.size());
        for (const auto& d : disc.dispatchers) {
          std::string extra;
          if (!d.symbolName.empty()) extra += std::format(" sym={}", d.symbolName);
          if (d.indirectBranches > 0) {
            extra += std::format(" br_reg~={}", d.indirectBranches);
          }
          if (d.associatedTableVa.has_value()) {
            extra += std::format(" table={:#x}(n={})", *d.associatedTableVa,
                                 d.associatedTableCount);
          }
          print("  disp  {:#010x}  score={:<5}{}", d.va, d.score, extra);
        }
        for (const auto& t : disc.tables) {
          std::string hint;
          if (t.looksIntraFunction && t.suggestedDispatcherVa != 0) {
            hint = std::format("intra-fn disp={:#x}", t.suggestedDispatcherVa);
          } else {
            hint = t.looksIntraFunction ? "intra-fn" : "func-table";
          }
          if (t.relative && t.anchor != 0) {
            hint += std::format(" base={:#x}", t.anchor);
          }
          if (t.offsetShift > 0) {
            hint += std::format(" <<{}", t.offsetShift);
          }
          print("  table {:#010x}  stride={} n={:<4} uniq={:<4} {:<14} {}",
                t.tableVa, t.stride, t.count, t.uniqueTargets, t.sectionName, hint);
        }
      }
      return 0;
    }

    auto applyDiscoveredTable = [&](const xdec::analysis::VmTableCandidate& t) {
      tableAddr = t.tableVa;
      tableCount = t.count;
      tableStride = t.stride;
      tableShift = t.offsetShift;
      tableSigned = t.signedOffsets;
      if (t.relative && t.anchor != 0) {
        baseAddr = t.anchor;
      }
    };

    if (!disc.dispatchers.empty()) {
      dispatcherAddr = disc.dispatchers.front().va;
      if (disc.dispatchers.front().associatedTableVa.has_value()) {
        tableAddr = *disc.dispatchers.front().associatedTableVa;
        tableCount = disc.dispatchers.front().associatedTableCount;
        for (const auto& t : disc.tables) {
          if (t.tableVa == *tableAddr) {
            applyDiscoveredTable(t);
            break;
          }
        }
      }
    } else if (!disc.tables.empty()) {
      applyDiscoveredTable(disc.tables.front());
      if (disc.tables.front().looksIntraFunction &&
          disc.tables.front().suggestedDispatcherVa != 0) {
        dispatcherAddr = disc.tables.front().suggestedDispatcherVa;
      }
    } else {
      print("vm-discover: no VM candidates found");
      return 0;
    }
  }

  if (!symbolName.empty()) {
    bool found = false;
    for (const auto& sym : image.symbols()) {
      if (sym.defined && sym.kind == xdec::binary::SymbolKind::Function &&
          sym.name == symbolName) {
        dispatcherAddr = sym.va;
        found = true;
        break;
      }
    }
    if (!found) {
      printError("symbol '{}' not found", symbolName);
      return 1;
    }
  }

  std::vector<xdec::plugin::Plugin> plugins;
  xdec::pass::Registry registry;
  xdec::passes::registerBuiltinPasses(registry);
  if (!noDefaultPlugins) {
    if (const std::string p = xdec::defaultPluginPath("ollvm_deobf");
        !p.empty() &&
        std::find(pluginPaths.begin(), pluginPaths.end(), p) == pluginPaths.end()) {
      pluginPaths.push_back(p);
    }
  }
  for (const std::string& p : pluginPaths) {
    auto loaded = xdec::plugin::Plugin::load(p, registry);
    if (!loaded) {
      return reportError(loaded.error());
    }
    plugins.push_back(std::move(*loaded));
  }

  xdec::analysis::VmAnalysisResult result;
  std::unordered_map<uint64_t, std::vector<int64_t>> handlerCtxPtrOffsets;
  std::unordered_map<uint64_t, std::vector<uint8_t>> handlerTagCandidates;
  std::string directVpcRegName;
  std::string directTableRegName;

  xdec::decompile::DriverOptions driverOpts = session->driverOptions();
  driverOpts.target = xdec::il::Maturity::Vars;
  driverOpts.maxRounds = static_cast<unsigned>(rounds);
  driverOpts.extendWhileProving = false;
  driverOpts.sealUnresolvedBranches = true;

  auto exprOpStr = [](xdec::il::ExprOp op) -> std::string_view {
    return xdec::il::toString(op);
  };

  auto readHandlerTable = [&]() -> std::vector<std::pair<uint64_t, uint64_t>> {
    std::vector<std::pair<uint64_t, uint64_t>> rawSlots;
    const uint64_t base = baseAddr.value_or(*tableAddr);
    const bool isSigned = tableSigned.value_or(tableStride == 4);
    rawSlots.reserve(static_cast<std::size_t>(tableCount));
    for (uint64_t idx = 0; idx < tableCount; ++idx) {
      const uint64_t slotVa = *tableAddr + idx * tableStride;
      uint64_t targetVa = 0;
      if (tableStride == 8) {
        std::array<std::byte, 8> bytes{};
        if (!reader(slotVa, std::span<std::byte>(bytes))) continue;
        for (std::size_t b = 0; b < 8; ++b) {
          targetVa |= static_cast<uint64_t>(static_cast<uint8_t>(bytes[b]))
                      << (b * 8);
        }
      } else if (tableStride == 4) {
        std::array<std::byte, 4> bytes{};
        if (!reader(slotVa, std::span<std::byte>(bytes))) continue;
        uint32_t raw = 0;
        for (std::size_t b = 0; b < 4; ++b) {
          raw |= static_cast<uint32_t>(static_cast<uint8_t>(bytes[b]))
                 << (b * 8);
        }
        const int64_t off = isSigned
                                ? (static_cast<int64_t>(static_cast<int32_t>(raw)) << tableShift)
                                : static_cast<int64_t>(static_cast<uint64_t>(raw) << tableShift);
        targetVa = static_cast<uint64_t>(static_cast<int64_t>(base) + off);
      } else if (tableStride == 2) {
        std::array<std::byte, 2> bytes{};
        if (!reader(slotVa, std::span<std::byte>(bytes))) continue;
        const uint16_t raw = static_cast<uint16_t>(static_cast<uint8_t>(bytes[0])) |
                             static_cast<uint16_t>(static_cast<uint16_t>(static_cast<uint8_t>(bytes[1])) << 8);
        const int64_t off = isSigned
                                ? (static_cast<int64_t>(static_cast<int16_t>(raw)) << tableShift)
                                : static_cast<int64_t>(static_cast<uint64_t>(raw) << tableShift);
        targetVa = static_cast<uint64_t>(static_cast<int64_t>(base) + off);
      } else if (tableStride == 1) {
        std::array<std::byte, 1> bytes{};
        if (!reader(slotVa, std::span<std::byte>(bytes))) continue;
        const uint8_t raw = static_cast<uint8_t>(bytes[0]);
        const int64_t off = isSigned
                                ? (static_cast<int64_t>(static_cast<int8_t>(raw)) << tableShift)
                                : static_cast<int64_t>(static_cast<uint64_t>(raw) << tableShift);
        targetVa = static_cast<uint64_t>(static_cast<int64_t>(base) + off);
      }
      if (targetVa == 0 || (driverOpts.memory.executable &&
                            !driverOpts.memory.isExecutable(targetVa))) {
        continue;
      }
      rawSlots.emplace_back(idx, targetVa);
    }
    return rawSlots;
  };

  const xdec::il::Function* dispatcherFn = nullptr;
  std::unique_ptr<xdec::il::Function> ownedDispatcherFn;

  const bool hasDispatcher = dispatcherAddr.has_value();
  if (tableAddr.has_value() && !hasDispatcher) {
    // Standalone handler functions referenced from a pointer/offset table.
    const auto slots = readHandlerTable();
    std::unordered_set<uint64_t> allTableVas;
    allTableVas.reserve(slots.size());
    for (const auto& [idx, tva] : slots) {
      allTableVas.insert(tva);
    }

    // Bound each standalone handler lift so a handler that branches through an
    // opaque predicate into a neighboring handler or mega-decoder cannot blow
    // up scan latency on large (800+ entry) tables.
    xdec::decompile::DriverOptions handlerOpts = driverOpts;
    handlerOpts.maxRounds = std::min<unsigned>(driverOpts.maxRounds, 2);
    handlerOpts.extendWhileProving = false;
    handlerOpts.sealUnresolvedBranches = true;
    handlerOpts.maxTotalEntries = 64;
    handlerOpts.maxDiscoveryPerBranch = 16;
    handlerOpts.maxBlocks = 64;
    handlerOpts.maxInsnsPerBlock = 256;
    handlerOpts.pathExplore.enabled = false;
    handlerOpts.guidedSym.enabled = false;

    std::vector<uint64_t> uniqueVas;
    uniqueVas.reserve(slots.size());
    std::unordered_set<uint64_t> seenUnique;
    for (const auto& [idx, tva] : slots) {
      if (seenUnique.insert(tva).second) {
        uniqueVas.push_back(tva);
      }
    }

    struct HandlerScanOutcome {
      xdec::analysis::VmHandlerMatch match;
      std::vector<std::pair<uint32_t, bool>> storeBaseVotes;  // (regIdx, isFixed)
      std::vector<uint32_t> vpcRegVotes;
      std::vector<uint32_t> tableLoadRegVotes;
    };
    std::vector<HandlerScanOutcome> outcomes(uniqueVas.size());
    const auto& archRegs = engine.program().registers;

    auto scanOne = [&](std::size_t uIdx) {
      const uint64_t targetVa = uniqueVas[uIdx];
      xdec::decompile::DriverOptions perHandlerOpts = handlerOpts;
      perHandlerOpts.isTailCall = [&allTableVas, targetVa](uint64_t /*from*/,
                                                           uint64_t tgt) {
        return tgt != targetVa && allTableVas.contains(tgt);
      };
      auto res = xdec::decompile::decompile(engine, reader, targetVa,
                                            registry, perHandlerOpts);
      if (res && res->function) {
        outcomes[uIdx].match =
            xdec::analysis::analyzeVmHandlerFunction(*res->function);
        if (uIdx < 64) {
          for (const xdec::il::BlockId bid : res->function->blockHandles()) {
            for (const xdec::il::OpId oid : res->function->block(bid).ops) {
              const xdec::il::Op& op = res->function->op(oid);
              const auto ops = res->function->operands(op);
              if (op.code == xdec::il::OpCode::Load && op.type.bits() == 64 &&
                  !ops.empty()) {
                const xdec::il::Expr& ae = res->function->expr(ops[0]);
                uint64_t c = 0;
                if (ae.op == xdec::il::ExprOp::Add && ae.operandCount == 2 &&
                    res->function->expr(ae.operands[0]).op == xdec::il::ExprOp::EntryReg &&
                    !res->function->asConstant(ae.operands[1], c)) {
                  const uint32_t tr =
                      static_cast<uint32_t>(res->function->expr(ae.operands[0]).immediate);
                  if (tr < archRegs.size() &&
                      archRegs.nameOf(xdec::il::RegId{tr}) != "sp") {
                    outcomes[uIdx].tableLoadRegVotes.push_back(tr);
                  }
                }
                continue;
              }
              if (op.code != xdec::il::OpCode::Store || ops.empty()) continue;
              const xdec::il::Expr& ae = res->function->expr(ops[0]);
              if (ae.op == xdec::il::ExprOp::Add && ae.operandCount == 2) {
                const xdec::il::Expr& b0 = res->function->expr(ae.operands[0]);
                uint64_t c = 0;
                if (b0.op == xdec::il::ExprOp::EntryReg) {
                  const uint32_t ridx = static_cast<uint32_t>(b0.immediate);
                  const bool isFixed =
                      res->function->asConstant(ae.operands[1], c);
                  if (!isFixed ||
                      (ridx < archRegs.size() &&
                       archRegs.nameOf(xdec::il::RegId{ridx}) != "sp")) {
                    outcomes[uIdx].storeBaseVotes.emplace_back(ridx, isFixed);
                  }
                }
              }
              if (ops.size() >= 2) {
                const xdec::il::Expr& ve = res->function->expr(ops[1]);
                uint64_t step = 0;
                if (ve.op == xdec::il::ExprOp::Add && ve.operandCount == 2 &&
                    res->function->expr(ve.operands[0]).op == xdec::il::ExprOp::EntryReg &&
                    res->function->asConstant(ve.operands[1], step) &&
                    (step == 8 || step == 12 || step == 16 || step == 24 ||
                     step == 32 || step == 48 || step == 64)) {
                  const uint32_t vr =
                      static_cast<uint32_t>(res->function->expr(ve.operands[0]).immediate);
                  if (vr < archRegs.size() &&
                      archRegs.nameOf(xdec::il::RegId{vr}) != "sp") {
                    outcomes[uIdx].vpcRegVotes.push_back(vr);
                  }
                }
              }
            }
          }
        }
      }
    };

    const std::size_t workerCount = std::min<std::size_t>(
        static_cast<std::size_t>(scanJobs), uniqueVas.size());
    if (workerCount <= 1) {
      for (std::size_t u = 0; u < uniqueVas.size(); ++u) {
        scanOne(u);
      }
    } else {
      std::atomic<std::size_t> nextIdx{0};
      std::vector<std::thread> workers;
      workers.reserve(workerCount);
      for (std::size_t w = 0; w < workerCount; ++w) {
        workers.emplace_back([&]() {
          while (true) {
            const std::size_t u = nextIdx.fetch_add(1, std::memory_order_relaxed);
            if (u >= uniqueVas.size()) break;
            scanOne(u);
          }
        });
      }
      for (auto& th : workers) {
        th.join();
      }
    }

    std::unordered_map<uint64_t, std::size_t> vaToOutcome;
    vaToOutcome.reserve(uniqueVas.size());
    std::unordered_map<uint32_t, uint32_t> rfRegVotes;
    std::unordered_map<uint32_t, uint32_t> ctxRegVotes;
    std::unordered_map<uint32_t, uint32_t> vpcRegVotes;
    std::unordered_map<uint32_t, uint32_t> tblRegVotes;
    std::unordered_map<int64_t, uint32_t> scaleVotes;
    for (std::size_t u = 0; u < uniqueVas.size(); ++u) {
      vaToOutcome.emplace(uniqueVas[u], u);
      if (u < 64) {
        if (auto sit = outcomes[u].match.bindings.offsets.find("scale");
            sit != outcomes[u].match.bindings.offsets.end() && sit->second > 0) {
          ++scaleVotes[sit->second];
        }
        for (const auto& [ridx, isFixed] : outcomes[u].storeBaseVotes) {
          if (isFixed) {
            ++ctxRegVotes[ridx];
          } else {
            ++rfRegVotes[ridx];
          }
        }
        for (const uint32_t vr : outcomes[u].vpcRegVotes) {
          ++vpcRegVotes[vr];
        }
        for (const uint32_t tr : outcomes[u].tableLoadRegVotes) {
          ++tblRegVotes[tr];
        }
      }
    }
    auto pickBestVote = [](const std::unordered_map<uint32_t, uint32_t>& m,
                           std::optional<uint32_t> exclude = std::nullopt)
        -> std::optional<uint32_t> {
      std::optional<uint32_t> best;
      uint32_t bestCnt = 0;
      for (const auto& [k, cnt] : m) {
        if (exclude.has_value() && k == *exclude) continue;
        if (cnt > bestCnt) {
          bestCnt = cnt;
          best = k;
        }
      }
      return best;
    };
    const auto bestRfRegForTbl = pickBestVote(rfRegVotes);
    if (const auto bestVpc = pickBestVote(vpcRegVotes);
        bestVpc.has_value() && *bestVpc < archRegs.size()) {
      directVpcRegName = std::string(archRegs.nameOf(xdec::il::RegId{*bestVpc}));
    }
    if (const auto bestTbl = pickBestVote(tblRegVotes, bestRfRegForTbl);
        bestTbl.has_value() && *bestTbl < archRegs.size()) {
      directTableRegName = std::string(archRegs.nameOf(xdec::il::RegId{*bestTbl}));
    }

    for (const auto& [idx, targetVa] : slots) {
      const auto& m = outcomes[vaToOutcome.at(targetVa)].match;
      if (m.kind == xdec::analysis::VmHandlerKind::DispatcherOverhead) {
        ++result.overhead;
      } else if (m.kind == xdec::analysis::VmHandlerKind::Unknown) {
        ++result.unknown;
      } else {
        ++result.recognized;
      }
      result.entries.push_back(xdec::analysis::VmAnalyzedEntry{idx, targetVa, m});
    }

    // Populate inferred profile for downstream `--emu-probe` in table-only mode.
    auto topVote = [](const auto& map) -> std::optional<typename std::decay_t<decltype(map)>::key_type> {
      uint32_t bestCnt = 0;
      std::optional<typename std::decay_t<decltype(map)>::key_type> bestKey;
      for (const auto& [k, v] : map) {
        if (v > bestCnt) {
          bestCnt = v;
          bestKey = k;
        }
      }
      return bestKey;
    };
    if (auto bestScale = topVote(scaleVotes)) {
      result.profile.regSlotScale = *bestScale;
    }
    if (auto bestCtx = topVote(ctxRegVotes)) {
      xdec::analysis::CanonicalBase cb;
      cb.kind = xdec::analysis::CanonicalBaseKind::EntryReg;
      cb.regOrParentId = *bestCtx;
      result.profile.primaryCtxBase = cb;
    }
    if (auto bestRf = topVote(rfRegVotes)) {
      xdec::analysis::CanonicalBase rf;
      rf.kind = xdec::analysis::CanonicalBaseKind::EntryReg;
      rf.regOrParentId = *bestRf;
      result.profile.primaryRegFileBase = rf;
    }
  } else {
    // Dispatcher function (with optional intra-function handler jump table seeded).
    std::vector<std::pair<uint64_t, uint64_t>> tableSlots;
    if (tableAddr.has_value()) {
      tableSlots = readHandlerTable();
      driverOpts.seedEntries.reserve(tableSlots.size());
      for (const auto& [idx, targetVa] : tableSlots) {
        driverOpts.seedEntries.push_back(targetVa);
      }
      driverOpts.maxTotalEntries = std::max<std::size_t>(
          driverOpts.maxTotalEntries, tableSlots.size() + 256);
    }

    auto res = xdec::decompile::decompile(engine, reader, *dispatcherAddr,
                                          registry, driverOpts);
    if (!res) {
      return reportError(res.error());
    }
    if (!res->function) {
      printError("vm-scan: decompile returned no function for {:#x}",
                 *dispatcherAddr);
      return 1;
    }
    ownedDispatcherFn = std::move(res->function);
    dispatcherFn = ownedDispatcherFn.get();

    // When no explicit --table was given, attempt IL-driven data-flow recovery
    // of encoded / XORed / biased jump tables from IndirectBranch sites.
    if (!tableAddr.has_value() && dispatcherFn != nullptr) {
      const auto ilTables =
          xdec::analysis::discoverEncodedTablesFromIL(*dispatcherFn, image);
      if (!ilTables.empty()) {
        const auto decoded =
            xdec::analysis::decodeVmTableTargets(image, ilTables.front());
        if (!decoded.empty()) {
          tableSlots.reserve(decoded.size());
          for (std::size_t k = 0; k < decoded.size(); ++k) {
            tableSlots.emplace_back(k, decoded[k]);
            driverOpts.seedEntries.push_back(decoded[k]);
          }
          driverOpts.maxTotalEntries = std::max<std::size_t>(
              driverOpts.maxTotalEntries, driverOpts.seedEntries.size() + 256);
          auto resTbl = xdec::decompile::decompile(engine, reader, *dispatcherAddr,
                                                   registry, driverOpts);
          if (resTbl && resTbl->function) {
            ownedDispatcherFn = std::move(resTbl->function);
            dispatcherFn = ownedDispatcherFn.get();
          }
        }
      }
    }

    auto buildExplicit = [&]() {
      std::vector<std::pair<uint64_t, xdec::il::BlockId>> explicitEntries;
      if (!tableSlots.empty()) {
        std::unordered_map<uint64_t, xdec::il::BlockId> blockByVa;
        for (const xdec::il::BlockId bid : dispatcherFn->blockHandles()) {
          blockByVa.try_emplace(dispatcherFn->block(bid).va, bid);
        }
        for (const auto& [idx, targetVa] : tableSlots) {
          const auto bit = blockByVa.find(targetVa);
          explicitEntries.emplace_back(
              idx, bit != blockByVa.end() ? bit->second : xdec::il::BlockId{});
        }
      }
      return explicitEntries;
    };

    std::vector<std::pair<uint64_t, xdec::il::BlockId>> explicitEntries =
        buildExplicit();

    if (bridgeSlices) {
      std::set<uint64_t> knownSeedSet(driverOpts.seedEntries.begin(),
                                      driverOpts.seedEntries.end());
      for (uint64_t iter = 0; iter < bridgeIters; ++iter) {
        std::vector<xdec::il::BlockId> sliceHeads;
        std::unordered_set<uint32_t> stopSet;
        for (const auto& [idx, bid] : explicitEntries) {
          if (bid.valid()) {
            sliceHeads.push_back(bid);
            stopSet.insert(bid.index());
          }
        }
        if (sliceHeads.empty()) {
          for (const xdec::il::BlockId bid : dispatcherFn->blockHandles()) {
            const auto& b = dispatcherFn->block(bid);
            if (b.empty()) continue;
            const auto& term = dispatcherFn->op(b.terminator());
            if (term.code == xdec::il::OpCode::IndirectBranch &&
                dispatcherFn->targets(term).size() >= 3) {
              stopSet.insert(bid.index());
              for (const auto tgt : dispatcherFn->targets(term)) {
                sliceHeads.push_back(tgt);
                stopSet.insert(tgt.index());
              }
            }
          }
        }
        const std::vector<uint64_t> bridges =
            xdec::analysis::discoverVmSliceBridges(
                *dispatcherFn, reader, driverOpts.entryRegs, sliceHeads, stopSet);
        std::size_t added = 0;
        for (const uint64_t bva : bridges) {
          if (knownSeedSet.insert(bva).second) {
            driverOpts.seedEntries.push_back(bva);
            ++added;
          }
        }
        if (added == 0) {
          break;
        }
        driverOpts.maxTotalEntries = std::max<std::size_t>(
            driverOpts.maxTotalEntries, driverOpts.seedEntries.size() + 256);
        auto res2 = xdec::decompile::decompile(engine, reader, *dispatcherAddr,
                                               registry, driverOpts);
        if (!res2 || !res2->function) {
          break;
        }
        ownedDispatcherFn = std::move(res2->function);
        dispatcherFn = ownedDispatcherFn.get();
        explicitEntries = buildExplicit();
      }
    }

    if (runSpecialize && dispatcherFn != nullptr) {
      const auto prelimRes =
          xdec::analysis::analyzeVmDispatcher(*dispatcherFn, explicitEntries);
      std::size_t origCovered = 0;
      for (const auto& [idx, bid] : explicitEntries) {
        if (bid.valid()) ++origCovered;
      }
      xdec::decompile::DriverOptions cfgOpts = driverOpts;
      cfgOpts.target = xdec::il::Maturity::Cfg;
      if (auto cfgRes = xdec::decompile::decompile(engine, reader, *dispatcherAddr,
                                                   registry, cfgOpts);
          cfgRes && cfgRes->function) {
        xdec::devirt::VmSpecializeOptions specOpts;
        specOpts.profile = &prelimRes.profile;
        specOpts.reader = reader;
        specOpts.memoryFacts = driverOpts.memory;
        specOpts.targetMaturity = xdec::il::Maturity::Vars;
        if (auto specRes = xdec::devirt::specializeVmDispatcherIL(
                *cfgRes->function, registry, specOpts);
            specRes && *specRes) {
          std::size_t specCovered = 0;
          if (!tableSlots.empty()) {
            std::unordered_set<uint64_t> specVas;
            for (const xdec::il::BlockId bid : (*specRes)->blockHandles()) {
              specVas.insert((*specRes)->block(bid).va);
            }
            for (const auto& [idx, targetVa] : tableSlots) {
              if (specVas.contains(targetVa)) ++specCovered;
            }
          }
          if (tableSlots.empty() || specCovered >= origCovered) {
            ownedDispatcherFn = std::move(*specRes);
            dispatcherFn = ownedDispatcherFn.get();
            explicitEntries = buildExplicit();
          }
        }
      }
    }

    xdec::analysis::VmHelperSummaryMap helperMap;
    if (!noHelpers && dispatcherFn != nullptr) {
      std::set<uint64_t> helperTargets;
      for (const xdec::il::BlockId bid : dispatcherFn->blockHandles()) {
        for (const xdec::il::OpId opId : dispatcherFn->block(bid).ops) {
          const xdec::il::Op& op = dispatcherFn->op(opId);
          if (op.code != xdec::il::OpCode::Call) continue;
          const auto ops = dispatcherFn->operands(op);
          uint64_t callVa = 0;
          if (!ops.empty() && dispatcherFn->asConstant(ops[0], callVa) &&
              callVa != *dispatcherAddr &&
              driverOpts.memory.isExecutable(callVa)) {
            if (const auto* sec = image.sectionAt(callVa);
                sec != nullptr && sec->name != ".plt" && sec->name != ".plt.got" &&
                sec->name != "__stubs") {
              helperTargets.insert(callVa);
            }
          }
        }
      }
      if (!helperTargets.empty() && helperTargets.size() <= 16) {
        xdec::decompile::DriverOptions helperOpts = session->driverOptions();
        helperOpts.target = xdec::il::Maturity::Ssa;
        helperOpts.maxRounds = 1;
        helperOpts.extendWhileProving = false;
        helperOpts.sealUnresolvedBranches = true;
        for (const uint64_t hVa : helperTargets) {
          if (auto hRes = xdec::decompile::decompile(engine, reader, hVa,
                                                     registry, helperOpts);
              hRes && hRes->function) {
            helperMap.emplace(
                hVa, xdec::analysis::summarizeVmHelperFunction(*hRes->function, hVa));
          }
        }
      }
    }

    xdec::analysis::VmAnalysisOptions vmOpts;
    vmOpts.helperSummaries = helperMap.empty() ? nullptr : &helperMap;
    result = xdec::analysis::analyzeVmDispatcher(*dispatcherFn, explicitEntries,
                                                 vmOpts);
    if (!tableSlots.empty() && result.entries.size() == tableSlots.size()) {
      for (std::size_t k = 0; k < tableSlots.size(); ++k) {
        if (result.entries[k].va == 0) {
          result.entries[k].va = tableSlots[k].second;
        }
      }
    }

    // Isolated per-handler deep re-lifting fallback for unresolved, clipped,
    // or overhead-only table handlers: lifting rooted at each handler's own entry
    // restores dominator reachability and lets OLLVM/multi-hop indirect branches
    // converge cleanly while stopping at neighboring handler entries or dispatch hubs.
    if (!noDeep && !tableSlots.empty() &&
        result.entries.size() == tableSlots.size()) {
      uint64_t minT = *dispatcherAddr;
      uint64_t maxT = *dispatcherAddr;
      std::unordered_set<uint64_t> allTableVas;
      allTableVas.reserve(tableSlots.size() + 1);
      allTableVas.insert(*dispatcherAddr);
      for (const auto& [idx, tva] : tableSlots) {
        minT = std::min(minT, tva);
        maxT = std::max(maxT, tva);
        allTableVas.insert(tva);
      }

      uint64_t fenceStart = (minT > 0x2000) ? (minT - 0x2000) : minT;
      uint64_t fenceEnd = maxT + 0x20000;
      if (const auto* sec = image.sectionAt(*dispatcherAddr)) {
        fenceStart = std::max(fenceStart, sec->va);
        fenceEnd = std::min(fenceEnd, sec->endVa());
      }

      auto sliceHasOpaqueHole = [&](const xdec::analysis::VmHandlerMatch& m) {
        for (const xdec::il::BlockId bid : m.sliceBlocks) {
          if (!bid.valid() || !dispatcherFn->hasBlock(bid)) continue;
          const auto& blk = dispatcherFn->block(bid);
          if (blk.empty()) continue;
          if (dispatcherFn->op(blk.terminator()).code ==
              xdec::il::OpCode::Unimplemented) {
            return true;
          }
        }
        return false;
      };

      std::unordered_map<uint64_t, std::optional<xdec::analysis::VmHandlerMatch>>
          deepCache;
      bool updatedAny = false;
      for (std::size_t k = 0; k < result.entries.size(); ++k) {
        auto& entry = result.entries[k];
        const bool needsDeep =
            forceDeep ||
            entry.match.kind == xdec::analysis::VmHandlerKind::Unknown ||
            entry.match.kind == xdec::analysis::VmHandlerKind::DispatcherOverhead ||
            sliceHasOpaqueHole(entry.match);
        if (!needsDeep || entry.va == 0) continue;

        auto [cit, inserted] = deepCache.try_emplace(entry.va);
        if (inserted) {
          xdec::decompile::DriverOptions isoOpts = session->driverOptions();
          isoOpts.target = xdec::il::Maturity::Vars;
          isoOpts.maxRounds = std::max<unsigned>(static_cast<unsigned>(rounds), 12);
          isoOpts.maxTotalEntries = static_cast<std::size_t>(deepCap);
          isoOpts.extendWhileProving = true;
          isoOpts.sealUnresolvedBranches = true;
          isoOpts.fence = xdec::decompile::FunctionFence{fenceStart, fenceEnd, true};
          const uint64_t selfVa = entry.va;
          isoOpts.discoveryFilter =
              [selfVa, &allTableVas](uint64_t /*branchVa*/,
                                     std::span<const uint64_t> cands)
                  -> std::vector<uint64_t> {
            // Do not walk into shared multi-way dispatch tables (> 5 targets).
            if (cands.size() >= 6) {
              return {};
            }
            std::vector<uint64_t> kept;
            kept.reserve(cands.size());
            for (const uint64_t va : cands) {
              if (va != selfVa && allTableVas.contains(va)) {
                continue;
              }
              kept.push_back(va);
            }
            return kept;
          };

          if (auto isoRes = xdec::decompile::decompile(
                  engine, reader, selfVa, registry, isoOpts);
              isoRes && isoRes->function) {
            if (emuProbe || emuVerify) {
              auto baseSpec = buildVmEmuProbeSpec(
                  result.profile, dispatcherFn, engine, emuBackend, 64, {},
                  selfVa, emuTag);
              if (!baseSpec.ctxBaseRegName.empty()) {
                collectDereferencedCtxPointerOffsets(
                    *isoRes->function, engine, baseSpec.ctxBaseRegName,
                    handlerCtxPtrOffsets[selfVa], 128);
              }
              if (baseSpec.regSlotScale >= 16 && !emuTag.has_value()) {
                collectTagCandidatesFromFunction(
                    *isoRes->function, handlerTagCandidates[selfVa], 6);
              }
            }
            xdec::analysis::VmAnalysisOptions isoVmOpts = vmOpts;
            isoVmOpts.profileOverride = &result.profile;
            isoVmOpts.maxSliceBlocks =
                static_cast<std::size_t>(std::max<uint64_t>(256, deepCap));
            xdec::analysis::VmHandlerMatch deepMatch =
                xdec::analysis::analyzeVmHandlerFunction(*isoRes->function,
                                                         isoVmOpts);
            if (deepMatch.kind != xdec::analysis::VmHandlerKind::Unknown) {
              deepMatch.note =
                  deepMatch.note.empty() ? "deep" : (deepMatch.note + "+deep");
              cit->second = std::move(deepMatch);
            } else if (isoRes->function->blockCount() >= 8) {
              // Deep lifting recovered a substantial multi-block handler body,
              // proving any shallow `DispatcherOverhead` (2-3 blocks clipped at
              // a shared trampoline) was a false positive.
              cit->second = std::move(deepMatch);
            }
          }
        }

        if (cit->second.has_value()) {
          const auto newKind = cit->second->kind;
          const bool improves =
              forceDeep ||
              (entry.match.kind == xdec::analysis::VmHandlerKind::Unknown &&
               newKind != xdec::analysis::VmHandlerKind::Unknown) ||
              (entry.match.kind ==
                   xdec::analysis::VmHandlerKind::DispatcherOverhead &&
               newKind != xdec::analysis::VmHandlerKind::DispatcherOverhead) ||
              (sliceHasOpaqueHole(entry.match) &&
               newKind != xdec::analysis::VmHandlerKind::Unknown &&
               newKind != xdec::analysis::VmHandlerKind::DispatcherOverhead);
          if (improves) {
            entry.match = *cit->second;
            updatedAny = true;
          }
        }
      }

      if (updatedAny) {
        result.recognized = 0;
        result.overhead = 0;
        result.unknown = 0;
        for (const auto& entry : result.entries) {
          if (entry.match.kind == xdec::analysis::VmHandlerKind::DispatcherOverhead) {
            ++result.overhead;
          } else if (entry.match.kind == xdec::analysis::VmHandlerKind::Unknown) {
            ++result.unknown;
          } else {
            ++result.recognized;
          }
        }
      }
    }
  }

  if ((emuProbe || emuVerify) && !result.entries.empty()) {
    std::unordered_set<uint64_t> allStopAddrs;
    if (dispatcherAddr.has_value()) {
      allStopAddrs.insert(*dispatcherAddr);
    }
    for (const auto& e : result.entries) {
      if (e.va != 0) allStopAddrs.insert(e.va);
    }
    // Also stop immediately at the VM's own fetch/dispatch blocks (multi-way
    // IndirectBranch dispatchers and blocks writing `insnWordSlot`) so a
    // finished handler never re-fetches garbage bytecode from `va=0x0` into a
    // second unrelated handler.
    if (dispatcherFn != nullptr) {
      const auto& regs = engine.program().registers;
      std::optional<uint32_t> ctxRoot;
      if (auto baseSpec = buildVmEmuProbeSpec(
              result.profile, nullptr, engine, emuBackend, 64, {}, 0, emuTag);
          !baseSpec.ctxBaseRegName.empty()) {
        if (const il::RegId cid = regs.find(baseSpec.ctxBaseRegName); cid.valid()) {
          ctxRoot = regs.rootOf(cid).index();
        }
      }
      for (const il::BlockId bid : dispatcherFn->blockHandles()) {
        const il::Block& blk = dispatcherFn->block(bid);
        if (blk.ops.empty()) continue;
        const il::Op& term = dispatcherFn->op(blk.ops.back());
        if (term.code == il::OpCode::IndirectBranch &&
            dispatcherFn->targets(term).size() >= 6) {
          if (blk.va != 0) allStopAddrs.insert(blk.va);
          if (term.va != 0) allStopAddrs.insert(term.va);
        }
        if (result.profile.insnWordSlot.has_value() && ctxRoot.has_value()) {
          const int64_t wantOff = result.profile.insnWordSlot->offset;
          for (const il::OpId oid : blk.ops) {
            const il::Op& op = dispatcherFn->op(oid);
            if (op.code != il::OpCode::Store ||
                dispatcherFn->operands(op).empty()) {
              continue;
            }
            const il::Expr& ae = dispatcherFn->expr(dispatcherFn->operands(op)[0]);
            if ((ae.op == il::ExprOp::Add || ae.op == il::ExprOp::Sub) &&
                ae.operandCount == 2) {
              uint64_t c = 0;
              if (dispatcherFn->asConstant(ae.operands[1], c)) {
                const int64_t off = ae.op == il::ExprOp::Add
                                        ? static_cast<int64_t>(c)
                                        : -static_cast<int64_t>(c);
                const il::Expr& be = dispatcherFn->expr(ae.operands[0]);
                if (off == wantOff && be.op == il::ExprOp::EntryReg &&
                    static_cast<uint32_t>(be.immediate) == *ctxRoot) {
                  if (blk.va != 0) allStopAddrs.insert(blk.va);
                  if (op.va != 0) allStopAddrs.insert(op.va);
                  break;
                }
              }
            }
          }
        }
      }
    }
    xdec::exec::ExecBlockCache probeBlockCache;
    std::unique_ptr<xdec::exec::IEmulator> sharedEmu;
    if (auto created = xdec::exec::createEmulator(emuBackend, engine); created) {
      if ((*created)->seedImage(image)) {
        sharedEmu = std::move(*created);
      }
    }
    {
      auto dbgSpec = buildVmEmuProbeSpec(
          result.profile, dispatcherFn, engine, emuBackend, 4096,
          allStopAddrs, 0, emuTag);
      std::fprintf(
          stderr,
          "[emu-probe] spec: ctx=%s rfMode=%u rfOff=0x%llx scale=%llu insnOff=%lld fields=%zu\n",
          dbgSpec.ctxBaseRegName.c_str(),
          static_cast<unsigned>(dbgSpec.regFileMode),
          static_cast<unsigned long long>(dbgSpec.regFileOffset),
          static_cast<unsigned long long>(dbgSpec.regSlotScale),
          dbgSpec.insnWordOffset ? static_cast<long long>(*dbgSpec.insnWordOffset) : -1LL,
          dbgSpec.operandFields.size());
    }
    std::size_t emuUpgraded = 0;
    std::size_t emuVerified = 0;
    std::size_t emuAttempted = 0;
    for (auto& entry : result.entries) {
      if (entry.va == 0) continue;
      const bool isUnknown =
          entry.match.kind == xdec::analysis::VmHandlerKind::Unknown;
      const bool isVerifiable =
          entry.match.kind == xdec::analysis::VmHandlerKind::RegBinOp ||
          entry.match.kind == xdec::analysis::VmHandlerKind::RegMove ||
          (entry.match.kind == xdec::analysis::VmHandlerKind::RegBinOpImm &&
           !directVpcRegName.empty() &&
           entry.match.bindings.offsets.contains("imm_off"));
      if (isUnknown && !emuProbe) continue;
      if (!isUnknown && (!emuVerify || !isVerifiable)) continue;

      ++emuAttempted;
      auto spec = buildVmEmuProbeSpec(
          result.profile, dispatcherFn, engine, emuBackend,
          std::min<uint64_t>(emuBudget, 4096), allStopAddrs, entry.va, emuTag);
      if (!directVpcRegName.empty()) {
        spec.directVpcRegName = directVpcRegName;
        spec.directTableRegName = directTableRegName;
        const auto& offs = entry.match.bindings.offsets;
        if (const auto it = offs.find("dst_idx_off"); it != offs.end()) {
          spec.directDstIdxOff = it->second;
        }
        if (const auto it = offs.find("src1_idx_off"); it != offs.end()) {
          spec.directSrc1IdxOff = it->second;
        }
        if (const auto it = offs.find("src2_idx_off"); it != offs.end()) {
          spec.directSrc2IdxOff = it->second;
        }
        if (const auto it = offs.find("imm_off"); it != offs.end()) {
          spec.directImmOff = it->second;
        }
      }
      if (const auto hit = handlerCtxPtrOffsets.find(entry.va);
          hit != handlerCtxPtrOffsets.end() && !hit->second.empty()) {
        std::vector<int64_t> merged = hit->second;
        for (const int64_t off : spec.extraCtxPointerOffsets) {
          if (merged.size() >= 128) break;
          if (std::find(merged.begin(), merged.end(), off) == merged.end()) {
            merged.push_back(off);
          }
        }
        spec.extraCtxPointerOffsets = std::move(merged);
      }
      if (const auto thit = handlerTagCandidates.find(entry.va);
          !emuTag.has_value() && thit != handlerTagCandidates.end() &&
          !thit->second.empty()) {
        std::vector<uint8_t> mergedTags = thit->second;
        for (const uint8_t t : spec.slotTagCandidates) {
          if (mergedTags.size() >= 8) break;
          if (std::find(mergedTags.begin(), mergedTags.end(), t) ==
              mergedTags.end()) {
            mergedTags.push_back(t);
          }
        }
        spec.slotTagCandidates = std::move(mergedTags);
      }
      spec.sharedBlockCache = &probeBlockCache;
      spec.reusableEmulator = sharedEmu.get();
      auto probeRes =
          xdec::exec::probeVmHandlerEmulated(image, engine, entry.va, spec);
      if (!probeRes) {
        std::fprintf(stderr, "[emu-probe] [%llu] 0x%llx err=%s\n",
                     static_cast<unsigned long long>(entry.opcode),
                     static_cast<unsigned long long>(entry.va),
                     probeRes.error().message().c_str());
        continue;
      }
      if (!probeRes->recognized) {
        std::fprintf(stderr, "[emu-probe] [%llu] 0x%llx miss insns=%llu (%s)\n",
                     static_cast<unsigned long long>(entry.opcode),
                     static_cast<unsigned long long>(entry.va),
                     static_cast<unsigned long long>(probeRes->instructionsExecuted),
                     probeRes->detail.c_str());
        continue;
      }
      if (!isUnknown) {
        ++emuVerified;
        std::fprintf(stderr, "[emu-verify] [%llu] 0x%llx static=%.*s emu=%.*s (%s)\n",
                     static_cast<unsigned long long>(entry.opcode),
                     static_cast<unsigned long long>(entry.va),
                     static_cast<int>(xdec::analysis::vmHandlerKindName(entry.match.kind).size()),
                     xdec::analysis::vmHandlerKindName(entry.match.kind).data(),
                     static_cast<int>(xdec::exec::toString(probeRes->kind).size()),
                     xdec::exec::toString(probeRes->kind).data(),
                     probeRes->detail.c_str());
        continue;
      }

      switch (probeRes->kind) {
        case xdec::exec::VmEmuOpKind::RegBinOp: {
          const bool isFloat =
              probeRes->exprOp == xdec::il::ExprOp::FAdd ||
              probeRes->exprOp == xdec::il::ExprOp::FSub ||
              probeRes->exprOp == xdec::il::ExprOp::FMul ||
              probeRes->exprOp == xdec::il::ExprOp::FDiv;
          entry.match.kind = isFloat
                                 ? xdec::analysis::VmHandlerKind::RegFloatBinOp
                                 : xdec::analysis::VmHandlerKind::RegBinOp;
          entry.match.aluOp = probeRes->exprOp;
          break;
        }
        case xdec::exec::VmEmuOpKind::RegUnaryOp:
          entry.match.kind = xdec::analysis::VmHandlerKind::RegUnaryOp;
          entry.match.aluOp = probeRes->exprOp;
          break;
        case xdec::exec::VmEmuOpKind::RegMove:
          entry.match.kind = xdec::analysis::VmHandlerKind::RegMove;
          break;
        case xdec::exec::VmEmuOpKind::RegConst:
          entry.match.kind = xdec::analysis::VmHandlerKind::RegLoadConst;
          entry.match.bindings.consts["imm"] = probeRes->constValue;
          break;
        case xdec::exec::VmEmuOpKind::Unknown:
          continue;
      }
      entry.match.confidence = static_cast<uint8_t>(probeRes->confidence);
      entry.match.note = probeRes->detail;
      ++emuUpgraded;
    }
    if (emuUpgraded > 0) {
      result.recognized = 0;
      result.overhead = 0;
      result.unknown = 0;
      for (const auto& entry : result.entries) {
        if (entry.match.kind == xdec::analysis::VmHandlerKind::DispatcherOverhead) {
          ++result.overhead;
        } else if (entry.match.kind == xdec::analysis::VmHandlerKind::Unknown) {
          ++result.unknown;
        } else {
          ++result.recognized;
        }
      }
      std::fprintf(stderr,
                   "[emu-probe] attempted=%zu upgraded=%zu verified=%zu via backend=%s\n",
                   emuAttempted, emuUpgraded, emuVerified, emuBackend.c_str());
    } else if (emuAttempted > 0) {
      std::fprintf(stderr,
                   "[emu-probe] attempted=%zu upgraded=0 verified=%zu via backend=%s\n",
                   emuAttempted, emuVerified, emuBackend.c_str());
    }
  }

  std::optional<std::string> devirtCode;
  if (devirtVa.has_value() || !devirtFilePath.empty()) {
    xdec::devirt::LayeredByteReader layered(reader, driverOpts.memory);
    if (bootstrapVa.has_value()) {
      auto bootRes = xdec::devirt::RuntimeOracle::runBootstrap(
          engine, layered, *bootstrapVa, {}, 0x7fff0000ULL, 0xdeadbeef00ULL,
          200'000, &layered, true);
      if (!bootRes) {
        return reportError(bootRes.error());
      }
    }
    std::vector<std::byte> externalBcBytes;
    xdec::devirt::VmBytecodeLiftOptions bcOpts;
    bcOpts.maxInstructions = static_cast<std::size_t>(bcCount);
    if (!devirtFilePath.empty()) {
      std::ifstream bcIn(devirtFilePath, std::ios::binary);
      if (!bcIn) {
        printError("failed to open --devirt-file '{}'", devirtFilePath);
        return 1;
      }
      bcIn.seekg(0, std::ios::end);
      const std::streamoff sz = bcIn.tellg();
      bcIn.seekg(0, std::ios::beg);
      if (sz <= 0) {
        printError("--devirt-file '{}' is empty", devirtFilePath);
        return 1;
      }
      externalBcBytes.resize(static_cast<std::size_t>(sz));
      bcIn.read(reinterpret_cast<char*>(externalBcBytes.data()), sz);
    }

    auto makeFileReader = [&externalBcBytes](uint64_t entryVa, uint64_t fileOff) {
      return [&externalBcBytes, entryVa, fileOff](
                 uint64_t va, std::span<std::byte> out) -> xdec::Result<void> {
        const int64_t rel = static_cast<int64_t>(va) - static_cast<int64_t>(entryVa);
        const int64_t pos = static_cast<int64_t>(fileOff) + rel;
        if (pos < 0 ||
            static_cast<uint64_t>(pos) + out.size() > externalBcBytes.size()) {
          return xdec::err(xdec::DiagCode::UnmappedAddress,
                           "external bytecode read out of range at 0x{:x}", va);
        }
        std::copy_n(externalBcBytes.data() + static_cast<std::size_t>(pos),
                    out.size(), out.data());
        return xdec::ok();
      };
    };

    if (!devirtBatchPath.empty()) {
      std::ifstream batchIn(devirtBatchPath);
      if (!batchIn) {
        printError("failed to open --devirt-batch '{}'", devirtBatchPath);
        return 1;
      }
      const std::optional<xdec::devirt::VmInsnEncoding> forcedEnc =
          bcWidth.has_value()
              ? std::optional<xdec::devirt::VmInsnEncoding>(
                    xdec::devirt::VmBytecodeLifter::inferEncoding(result, bcWidth))
              : std::nullopt;
      std::string combined;
      std::size_t okCount = 0;
      std::size_t failCount = 0;
      std::size_t totalInsns = 0;
      std::string line;
      while (std::getline(batchIn, line)) {
        const std::size_t first = line.find_first_not_of(" \t\r\n");
        if (first == std::string::npos || line[first] == '#') continue;
        std::istringstream iss(line.substr(first));
        std::string fnName, vaStr, offStr, maxStr;
        if (!(iss >> fnName >> vaStr >> offStr)) continue;
        uint64_t entryVa = 0;
        uint64_t fileOff = 0;
        uint64_t maxInsns = bcCount;
        if (!parseNumber(vaStr, entryVa) || !parseNumber(offStr, fileOff)) {
          continue;
        }
        if ((iss >> maxStr) && !maxStr.empty()) {
          (void)parseNumber(maxStr, maxInsns);
        }
        xdec::devirt::VmBytecodeLiftOptions itemOpts;
        itemOpts.functionName = fnName;
        itemOpts.entryVa = entryVa;
        itemOpts.maxInstructions = static_cast<std::size_t>(maxInsns);
        if (forcedEnc.has_value()) itemOpts.encoding = *forcedEnc;
        if (!devirtFilePath.empty()) {
          itemOpts.rawReader = makeFileReader(entryVa, fileOff);
        } else {
          itemOpts.memory = &layered;
        }
        auto liftedItem = xdec::devirt::VmBytecodeLifter::lift(result, itemOpts);
        if (!liftedItem) {
          ++failCount;
          combined += std::format("// [FAILED lift] {} @ 0x{:x}: {}\n\n",
                                  fnName, entryVa, liftedItem.error().message());
          continue;
        }
        xdec::decompile::DecompileFromILOptions itemIlOpts;
        itemIlOpts.abi = liftedItem->abi;
        itemIlOpts.layeredMemory = &layered;
        itemIlOpts.sealUnresolvedBranches = true;
        auto decItem = xdec::decompile::decompileFromIL(
            std::move(liftedItem->function), registry, itemIlOpts);
        if (!decItem) {
          ++failCount;
          combined += std::format("// [FAILED decompile] {} @ 0x{:x}: {}\n\n",
                                  fnName, entryVa, decItem.error().message());
          continue;
        }
        ++okCount;
        totalInsns += liftedItem->instructionsLifted;
        combined += std::format("// ============================================================\n"
                                "// Function: {} @ 0x{:x} (lifted {} VM insns)\n"
                                "// ============================================================\n",
                                fnName, entryVa, liftedItem->instructionsLifted);
        combined += decItem->cSource;
        combined += "\n";
      }
      std::fprintf(stderr,
                   "[devirt-batch] ok=%zu failed=%zu total_vm_insns=%zu\n",
                   okCount, failCount, totalInsns);
      devirtCode = std::move(combined);
      if (!devirtOutPath.empty()) {
        std::ofstream outFile(devirtOutPath);
        if (!outFile) {
          printError("failed to open '{}' for writing", devirtOutPath);
          return 1;
        }
        outFile << *devirtCode;
      }
    } else {
      if (!devirtFilePath.empty()) {
        bcOpts.entryVa = bcBaseVa;
        bcOpts.rawReader = makeFileReader(bcBaseVa, bcFileOffset);
      } else {
        bcOpts.entryVa = *devirtVa;
        bcOpts.memory = &layered;
      }
      if (bcWidth.has_value()) {
        bcOpts.encoding = xdec::devirt::VmBytecodeLifter::inferEncoding(result, bcWidth);
      }
      auto liftedBc = xdec::devirt::VmBytecodeLifter::lift(result, bcOpts);
      if (!liftedBc) {
        return reportError(liftedBc.error());
      }
      xdec::decompile::DecompileFromILOptions ilOpts;
      ilOpts.abi = liftedBc->abi;
      ilOpts.layeredMemory = &layered;
      ilOpts.sealUnresolvedBranches = true;
      auto decRes = xdec::decompile::decompileFromIL(
          std::move(liftedBc->function), registry, ilOpts);
      if (!decRes) {
        return reportError(decRes.error());
      }
      devirtCode = std::move(decRes->cSource);
      if (!devirtOutPath.empty()) {
        std::ofstream outFile(devirtOutPath);
        if (!outFile) {
          printError("failed to open '{}' for writing", devirtOutPath);
          return 1;
        }
        outFile << *devirtCode;
      }
    }
  }

  if (jsonOut) {
    xdec::json::Value root = xdec::json::Value::object({});
    if (devirtCode.has_value()) {
      root.set("devirtC", xdec::json::Value(*devirtCode));
    }
    root.set("total",
             xdec::json::Value(static_cast<int64_t>(result.entries.size())));
    root.set("recognized",
             xdec::json::Value(static_cast<int64_t>(result.recognized)));
    root.set("overhead",
             xdec::json::Value(static_cast<int64_t>(result.overhead)));
    root.set("unknown",
             xdec::json::Value(static_cast<int64_t>(result.unknown)));
    if (dispatcherFn != nullptr) {
      xdec::json::Value profObj = xdec::json::Value::object({});
      if (result.profile.primaryCtxBase.has_value()) {
        profObj.set("ctx", xdec::json::Value(xdec::analysis::formatCanonicalBase(
                               *dispatcherFn, *result.profile.primaryCtxBase)));
      }
      if (result.profile.vspSlot.has_value()) {
        profObj.set("vsp", xdec::json::Value(xdec::analysis::formatCanonicalSlot(
                               *dispatcherFn, *result.profile.vspSlot)));
        profObj.set("stackStride",
                    xdec::json::Value(result.profile.stackSlotStride));
      }
      if (result.profile.vpcSlot.has_value()) {
        profObj.set("vpc", xdec::json::Value(xdec::analysis::formatCanonicalSlot(
                               *dispatcherFn, *result.profile.vpcSlot)));
      }
      if (result.profile.primaryRegFileBase.has_value()) {
        profObj.set("regFile",
                    xdec::json::Value(xdec::analysis::formatCanonicalBase(
                        *dispatcherFn, *result.profile.primaryRegFileBase)));
        profObj.set("regScale", xdec::json::Value(result.profile.regSlotScale));
      }
      profObj.set("stateVars", xdec::json::Value(static_cast<int64_t>(
                                   result.profile.stateVarSlots.size())));
      profObj.set("spills", xdec::json::Value(static_cast<int64_t>(
                                result.profile.spillSlots.size())));
      profObj.set("handoffSpills",
                  xdec::json::Value(static_cast<int64_t>(
                      result.profile.handoffSpillSlots.size())));
      if (result.profile.insnWordSlot.has_value()) {
        profObj.set("insnWord", xdec::json::Value(xdec::analysis::formatCanonicalSlot(
                                    *dispatcherFn, *result.profile.insnWordSlot)));
      }
      if (!result.profile.commonBitfields.empty()) {
        xdec::json::Value bfa = xdec::json::Value::array({});
        for (const auto& bf : result.profile.commonBitfields) {
          xdec::json::Value bfo = xdec::json::Value::object({});
          bfo.set("shift", xdec::json::Value(static_cast<int64_t>(bf.shift)));
          bfo.set("mask", xdec::json::Value(std::format("{:#x}", bf.mask)));
          bfo.set("role", xdec::json::Value(bf.role));
          bfa.push(std::move(bfo));
        }
        profObj.set("bitfields", std::move(bfa));
      }
      root.set("profile", std::move(profObj));
    }
    xdec::json::Value arr = xdec::json::Value::array({});
    for (const auto& e : result.entries) {
      xdec::json::Value obj = xdec::json::Value::object({});
      obj.set("opcode", xdec::json::Value(static_cast<int64_t>(e.opcode)));
      obj.set("va", xdec::json::Value(std::format("{:#x}", e.va)));
      obj.set("kind", xdec::json::Value(std::string(
                          xdec::analysis::vmHandlerKindName(e.match.kind))));
      obj.set("confidence",
              xdec::json::Value(static_cast<int64_t>(e.match.confidence)));
      if (!e.match.note.empty()) {
        obj.set("note", xdec::json::Value(e.match.note));
      }
      if (e.match.sliceBlocks.size() > 1) {
        obj.set("sliceBlocks",
                xdec::json::Value(
                    static_cast<int64_t>(e.match.sliceBlocks.size())));
      }
      if (e.match.aluOp != xdec::il::ExprOp::Const) {
        obj.set("aluOp", xdec::json::Value(std::string(exprOpStr(e.match.aluOp))));
      }
      if (!e.match.bindings.offsets.empty()) {
        xdec::json::Value offs = xdec::json::Value::object({});
        for (const auto& [k, v] : e.match.bindings.offsets) {
          offs.set(k, xdec::json::Value(v));
        }
        obj.set("offsets", std::move(offs));
      }
      if (!e.match.bindings.consts.empty()) {
        xdec::json::Value cs = xdec::json::Value::object({});
        for (const auto& [k, v] : e.match.bindings.consts) {
          cs.set(k, xdec::json::Value(static_cast<int64_t>(v)));
        }
        obj.set("consts", std::move(cs));
      }
      if (!e.match.bitfields.empty()) {
        xdec::json::Value bfa = xdec::json::Value::array({});
        for (const auto& bf : e.match.bitfields) {
          xdec::json::Value bfo = xdec::json::Value::object({});
          bfo.set("shift", xdec::json::Value(static_cast<int64_t>(bf.shift)));
          bfo.set("mask", xdec::json::Value(std::format("{:#x}", bf.mask)));
          bfo.set("role", xdec::json::Value(bf.role));
          bfa.push(std::move(bfo));
        }
        obj.set("bitfields", std::move(bfa));
      }
      if (!e.match.effects.empty()) {
        xdec::json::Value efa = xdec::json::Value::array({});
        for (const auto& ef : e.match.effects) {
          efa.push(xdec::json::Value(ef));
        }
        obj.set("effects", std::move(efa));
      }
      arr.push(std::move(obj));
    }
    root.set("handlers", std::move(arr));
    print("{}", root.dump(2));
  } else {
    if (dispatcherFn != nullptr) {
      std::string profLine;
      if (result.profile.primaryCtxBase.has_value()) {
        profLine += std::format(
            " ctx={}", xdec::analysis::formatCanonicalBase(
                           *dispatcherFn, *result.profile.primaryCtxBase));
      }
      if (result.profile.vspSlot.has_value()) {
        profLine += std::format(
            " vsp={}(stride={})",
            xdec::analysis::formatCanonicalSlot(*dispatcherFn,
                                                *result.profile.vspSlot),
            result.profile.stackSlotStride);
      }
      if (result.profile.vpcSlot.has_value()) {
        profLine += std::format(
            " vpc={}", xdec::analysis::formatCanonicalSlot(
                           *dispatcherFn, *result.profile.vpcSlot));
      }
      if (result.profile.primaryRegFileBase.has_value()) {
        profLine += std::format(
            " regfile={}(scale={})",
            xdec::analysis::formatCanonicalBase(
                *dispatcherFn, *result.profile.primaryRegFileBase),
            result.profile.regSlotScale);
      }
      if (result.profile.insnWordSlot.has_value()) {
        profLine += std::format(
            " insn_word={}", xdec::analysis::formatCanonicalSlot(
                                 *dispatcherFn, *result.profile.insnWordSlot));
      }
      if (!result.profile.stateVarSlots.empty() ||
          !result.profile.spillSlots.empty() ||
          !result.profile.handoffSpillSlots.empty()) {
        profLine += std::format(" state_vars={} spills={} handoffs={}",
                                result.profile.stateVarSlots.size(),
                                result.profile.spillSlots.size(),
                                result.profile.handoffSpillSlots.size());
      }
      if (!profLine.empty()) {
        print("vm-profile:{}", profLine);
      }
    }
    print("vm-scan: {} handler(s) scanned, {} recognized, {} overhead, {} unknown",
          result.entries.size(), result.recognized, result.overhead,
          result.unknown);
    for (const auto& e : result.entries) {
      std::string detail;
      if (e.match.kind != xdec::analysis::VmHandlerKind::Unknown &&
          e.match.confidence > 0) {
        detail += std::format(" conf={}%", e.match.confidence);
      }
      if (e.match.sliceBlocks.size() > 1) {
        detail += std::format(" blocks={}", e.match.sliceBlocks.size());
      }
      if (e.match.aluOp != xdec::il::ExprOp::Const) {
        detail += std::format(" op={}", exprOpStr(e.match.aluOp));
      }
      if (!e.match.note.empty()) {
        detail += std::format(" [{}]", e.match.note);
      }
      for (const auto& [k, v] : e.match.bindings.offsets) {
        detail += std::format(" {}={:#x}", k, v);
      }
      for (const auto& [k, v] : e.match.bindings.consts) {
        detail += std::format(" {}={:#x}", k, v);
      }
      if (e.match.effects.size() >= 2) {
        std::string ef;
        for (std::size_t k = 0; k < e.match.effects.size() && k < 4; ++k) {
          if (k > 0) ef += ";";
          ef += e.match.effects[k];
        }
        detail += std::format(" fx={{{}}}", ef);
      }
      print("  [{:3}] {:#010x}  {:<18}{}", e.opcode, e.va,
            xdec::analysis::vmHandlerKindName(e.match.kind), detail);
    }
    if (devirtCode.has_value() && devirtOutPath.empty()) {
      print("\n// --- Devirtualized C ---\n{}", *devirtCode);
    } else if (devirtCode.has_value() && !devirtOutPath.empty()) {
      print("vm-devirt: wrote C output to {}", devirtOutPath);
    }
  }
  return 0;
}

int commandVmUnroll(std::string_view path,
                    std::span<const std::string_view> options) {
  if (options.empty()) {
    printError("vm-unroll needs an entry address");
    return 1;
  }
  uint64_t entryVa = 0;
  if (!parseNumber(options[0], entryVa)) {
    printError("'{}' is not a valid entry address", options[0]);
    return 1;
  }

  xdec::devirt::VpcUnrollOptions unrollOpts;
  unrollOpts.entryVa = entryVa;
  bool vpcSpecified = false;
  std::string outPath;
  std::vector<uint64_t> emuInitAddrs;
  bool emuInitArray = false;
  std::string emuBackend{"xdec"};
  uint64_t emuBudget = 200000;

  std::size_t i = 1;
  while (i < options.size()) {
    const std::string_view opt = options[i++];
    auto takeValue = [&](std::string_view flag, std::string_view& out) -> bool {
      if (i >= options.size()) {
        printError("{} requires an argument", flag);
        return false;
      }
      out = options[i++];
      return true;
    };
    if (opt == "--vpc-auto") {
      unrollOpts.autoContextKey = true;
      vpcSpecified = true;
    } else if (opt == "--vpc-reg") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      auto loc = xdec::devirt::VpcLocation::reg(std::string(v));
      if (!vpcSpecified) {
        unrollOpts.vpc = std::move(loc);
      } else {
        unrollOpts.extraVpcKeys.push_back(std::move(loc));
      }
      vpcSpecified = true;
    } else if (opt == "--vpc-slot") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      const auto colon = v.find(':');
      if (colon == std::string_view::npos) {
        printError("--vpc-slot expects <reg>:<offset>");
        return 1;
      }
      uint64_t offVal = 0;
      const std::string_view offStr = v.substr(colon + 1);
      const bool neg = !offStr.empty() && offStr.front() == '-';
      if (!parseNumber(neg ? offStr.substr(1) : offStr, offVal)) {
        printError("invalid offset in --vpc-slot '{}'", v);
        return 1;
      }
      const int64_t signedOff = neg ? -static_cast<int64_t>(offVal)
                                    : static_cast<int64_t>(offVal);
      auto loc = xdec::devirt::VpcLocation::memSlot(
          std::string(v.substr(0, colon)), signedOff);
      if (!vpcSpecified) {
        unrollOpts.vpc = std::move(loc);
      } else {
        unrollOpts.extraVpcKeys.push_back(std::move(loc));
      }
      vpcSpecified = true;
    } else if (opt == "--vpc-global") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      uint64_t addr = 0;
      if (!parseNumber(v, addr)) {
        printError("invalid address in --vpc-global '{}'", v);
        return 1;
      }
      auto loc = xdec::devirt::VpcLocation::global(addr);
      if (!vpcSpecified) {
        unrollOpts.vpc = std::move(loc);
      } else {
        unrollOpts.extraVpcKeys.push_back(std::move(loc));
      }
      vpcSpecified = true;
    } else if (opt == "--reg") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      const auto eq = v.find('=');
      if (eq == std::string_view::npos) {
        printError("--reg expects <name>=<value>");
        return 1;
      }
      uint64_t val = 0;
      if (!parseNumber(v.substr(eq + 1), val)) {
        printError("invalid value in --reg '{}'", v);
        return 1;
      }
      unrollOpts.initialRegisters.emplace_back(std::string(v.substr(0, eq)), val);
    } else if (opt == "--bc-range") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      const auto colon = v.find(':');
      if (colon == std::string_view::npos) {
        printError("--bc-range expects <start>:<end>");
        return 1;
      }
      uint64_t lo = 0, hi = 0;
      if (!parseNumber(v.substr(0, colon), lo) ||
          !parseNumber(v.substr(colon + 1), hi) || hi <= lo) {
        printError("invalid range in --bc-range '{}'", v);
        return 1;
      }
      unrollOpts.bytecodeRanges.push_back(xdec::devirt::AddressRange{lo, hi});
    } else if (opt == "--max-blocks") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      uint64_t n = 0;
      if (!parseNumber(v, n) || n == 0 || n > 65536) {
        printError("invalid --max-blocks '{}'", v);
        return 1;
      }
      unrollOpts.maxBlocks = static_cast<std::size_t>(n);
    } else if (opt == "--sym-rounds") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      uint64_t n = 0;
      if (!parseNumber(v, n) || n == 0 || n > 32) {
        printError("invalid --sym-rounds '{}' (expected 1..32)", v);
        return 1;
      }
      unrollOpts.maxSymbolizationRounds = static_cast<unsigned>(n);
    } else if (opt == "--emu-init") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      uint64_t addr = 0;
      if (!parseNumber(v, addr)) {
        printError("invalid --emu-init '{}'", v);
        return 1;
      }
      emuInitAddrs.push_back(addr);
    } else if (opt == "--emu-init-array") {
      emuInitArray = true;
    } else if (opt == "--emu-backend") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      emuBackend = std::string(v);
    } else if (opt == "--emu-budget") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      if (!parseNumber(v, emuBudget) || emuBudget == 0) {
        printError("invalid --emu-budget '{}'", v);
        return 1;
      }
    } else if (opt == "-o" || opt == "--output") {
      std::string_view v;
      if (!takeValue(opt, v)) return 1;
      outPath = std::string(v);
    } else {
      printError("unknown vm-unroll option '{}'", opt);
      return 1;
    }
  }

  if (!vpcSpecified) {
    printError("vm-unroll requires --vpc-reg, --vpc-slot, or --vpc-global");
    return 1;
  }

  SessionLoadOptions loadOptions;
  auto session = SessionContext::open(path, loadOptions);
  if (!session) {
    return reportError(session.error());
  }
  if (!applyInitEmulationOverlays(*session->image, *session->engine,
                                  emuInitAddrs, emuInitArray, emuBackend, emuBudget)) {
    return 1;
  }

  const BinaryImage& image = *session->image;
  const xdec::spec::SpecEngine& engine = *session->engine;
  auto unrolled = xdec::devirt::unrollVpcSensitive(image, engine, unrollOpts);
  if (!unrolled) {
    return reportError(unrolled.error());
  }

  std::fprintf(
      stderr,
      "[vm-unroll] blocks=%zu sym_rounds=%u symbolized=%zu pruned_opaque=%zu "
      "resolved_ind=%zu unresolved_ind=%zu\n",
      unrolled->unrolledBlocks, unrolled->symbolizationRounds,
      unrolled->symbolizedLocations, unrolled->prunedOpaqueBranches,
      unrolled->resolvedIndirectBranches, unrolled->unresolvedIndirectBranches);

  xdec::pass::Registry registry;
  xdec::passes::registerBuiltinPasses(registry);

  xdec::decompile::DecompileFromILOptions ilOpts;
  ilOpts.memory = session->reader();
  ilOpts.memoryFacts = memoryFactsOf(image);
  ilOpts.sealUnresolvedBranches = true;
  auto decRes = xdec::decompile::decompileFromIL(std::move(unrolled->function),
                                                 registry, ilOpts);
  if (!decRes) {
    return reportError(decRes.error());
  }

  if (!outPath.empty()) {
    std::ofstream outFile(outPath);
    if (!outFile) {
      printError("failed to open '{}' for writing", outPath);
      return 1;
    }
    outFile << decRes->cSource;
    print("vm-unroll: wrote decompiled C to {}", outPath);
  } else {
    print("{}", decRes->cSource);
  }
  return 0;
}

}  // namespace xdec::cli
