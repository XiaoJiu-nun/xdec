#include "xdec/devirt/vm_lifter.h"

#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <set>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xdec/il/builder.h"
#include "xdec/pass/manager.h"

namespace xdec::devirt {

namespace {

[[nodiscard]] unsigned bitWidthOfMask(uint64_t mask) noexcept {
  if (mask == 0) return 0;
  return static_cast<unsigned>(std::bit_width(mask));
}

[[nodiscard]] uint64_t fullMask(unsigned bits) noexcept {
  if (bits == 0) return 0;
  if (bits >= 64) return ~uint64_t{0};
  return (uint64_t{1} << bits) - 1;
}

[[nodiscard]] int64_t signExtendField(uint64_t val, uint64_t mask) noexcept {
  const unsigned bits = bitWidthOfMask(mask);
  if (bits == 0 || bits >= 64) {
    return static_cast<int64_t>(val);
  }
  const uint64_t masked = val & mask;
  const uint64_t signBit = uint64_t{1} << (bits - 1);
  if ((masked & signBit) != 0) {
    return static_cast<int64_t>(masked | (~((uint64_t{1} << bits) - 1)));
  }
  return static_cast<int64_t>(masked);
}

[[nodiscard]] std::optional<uint64_t> readWord(const VmBytecodeLiftOptions& opts,
                                               uint64_t va,
                                               uint32_t wordBytes) {
  std::array<std::byte, 8> buf{};
  auto span = std::span<std::byte>(buf).first(wordBytes);
  if (opts.memory != nullptr) {
    if (!opts.memory->read(va, span)) return std::nullopt;
  } else if (opts.rawReader) {
    if (!opts.rawReader(va, span)) return std::nullopt;
  } else {
    return std::nullopt;
  }
  uint64_t out = 0;
  for (uint32_t i = 0; i < wordBytes; ++i) {
    out |= static_cast<uint64_t>(static_cast<uint8_t>(buf[i])) << (i * 8U);
  }
  return out;
}

[[nodiscard]] const analysis::VmAnalyzedEntry* findEntryForOpcode(
    const analysis::VmAnalysisResult& vm, uint64_t opcode) {
  for (const auto& e : vm.entries) {
    if (e.opcode == opcode) {
      return &e;
    }
  }
  if (opcode < vm.entries.size()) {
    return &vm.entries[static_cast<std::size_t>(opcode)];
  }
  return nullptr;
}

struct DecodedInsn {
  uint64_t va = 0;
  uint64_t word = 0;
  uint64_t opcode = 0;
  uint32_t insnBytes = 4;
  uint64_t dstIdx = 0;
  uint64_t src1Idx = 0;
  uint64_t src2Idx = 0;
  uint64_t immVal = 0;
  uint64_t cmpImmVal = 0;
  bool hasCmpImm = false;
  bool hasDecodedOperands = false;
  const analysis::VmAnalyzedEntry* handler = nullptr;
  std::optional<uint64_t> targetVa;
  bool isTerminator = false;
  bool isCondBranch = false;
  bool isUncondBranch = false;
};

}  // namespace

Result<std::unique_ptr<il::Function>> specializeVmDispatcherIL(
    const il::Function& cfgFn, pass::Registry& registry,
    const VmSpecializeOptions& options) {
  SpecializerOptions sOpts;
  sOpts.maxNodes = options.maxNodes;

  std::optional<LayeredByteReader> ownedLayered;
  if (options.layeredMemory != nullptr) {
    sOpts.memory = options.layeredMemory;
  } else if (options.reader) {
    ownedLayered.emplace(options.reader, options.memoryFacts);
    sOpts.memory = &*ownedLayered;
  }

  if (options.profile != nullptr) {
    for (const analysis::CanonicalSlot& s : options.profile->stateVarSlots) {
      if (s.base.kind == analysis::CanonicalBaseKind::EntryReg) {
        const il::RegId reg{s.base.regOrParentId};
        if (cfgFn.registers().contains(reg)) {
          sOpts.stateSlots.push_back(StateSlot{reg, s.offset});
        }
      }
    }
    if (options.profile->vspSlot.has_value() &&
        options.profile->vspSlot->base.kind ==
            analysis::CanonicalBaseKind::EntryReg) {
      const il::RegId r{options.profile->vspSlot->base.regOrParentId};
      if (cfgFn.registers().contains(r)) {
        sOpts.stateSlots.push_back(
            StateSlot{r, options.profile->vspSlot->offset});
      }
    }
  }

  XDEC_TRY(std::unique_ptr<il::Function> specFn, Specializer::run(cfgFn, sOpts));

  if (options.targetMaturity > specFn->maturity()) {
    pass::Manager manager;
    if (sOpts.memory != nullptr) {
      manager.setImage(sOpts.memory->asByteReader());
      manager.setMemoryFacts(sOpts.memory->asMemoryFacts());
    } else if (options.reader) {
      manager.setImage(options.reader);
      manager.setMemoryFacts(options.memoryFacts);
    } else {
      manager.setImage([](uint64_t va, std::span<std::byte>) -> Result<void> {
        return err(DiagCode::UnmappedAddress,
                   "no image bytes mapped at {:#x}", va);
      });
    }
    manager.setSealUnresolvedBranches(true);
    XDEC_TRY_VOID(manager.runTo(*specFn, registry, options.targetMaturity));
  }
  return specFn;
}

VmInsnEncoding VmBytecodeLifter::inferEncoding(
    const analysis::VmAnalysisResult& vm,
    std::optional<uint32_t> forceWordBytes) {
  VmInsnEncoding enc;

  std::vector<analysis::VmBitfieldUse> allFields = vm.profile.commonBitfields;
  for (const auto& entry : vm.entries) {
    for (const auto& bf : entry.match.bitfields) {
      const bool exists = std::any_of(
          allFields.begin(), allFields.end(), [&](const auto& existing) {
            return existing.shift == bf.shift && existing.mask == bf.mask &&
                   existing.role == bf.role;
          });
      if (!exists) {
        allFields.push_back(bf);
      }
    }
  }

  std::vector<analysis::VmBitfieldUse> srcs;
  std::optional<analysis::VmBitfieldUse> dst;
  std::optional<analysis::VmBitfieldUse> opField;
  std::optional<analysis::VmBitfieldUse> scaledOpField;
  std::optional<analysis::VmBitfieldUse> fieldAtZero;
  unsigned maxEndBit = 0;

  for (const auto& bf : allFields) {
    if (bf.mask == 0) continue;
    // A pre-scaled mask with trailing zero bits (e.g. `(insn >> 22) & 0x3f8`
    // for an 8-byte jump-table index) is the opcode dispatch field, not a
    // register selector.
    if ((bf.mask & 1ULL) == 0) {
      const unsigned tz = static_cast<unsigned>(std::countr_zero(bf.mask));
      const uint32_t normShift = bf.shift + tz;
      const uint64_t normMask = bf.mask >> tz;
      maxEndBit = std::max(maxEndBit, normShift + bitWidthOfMask(normMask));
      if (!scaledOpField.has_value()) {
        scaledOpField = analysis::VmBitfieldUse{normShift, normMask, "opcode"};
      }
      continue;
    }
    maxEndBit = std::max(maxEndBit, bf.shift + bitWidthOfMask(bf.mask));
    if (bf.role == "dst_reg" && !dst.has_value()) {
      dst = bf;
    } else if (bf.role == "src_reg") {
      const bool dup = std::any_of(srcs.begin(), srcs.end(), [&](const auto& s) {
        return s.shift == bf.shift && s.mask == bf.mask;
      });
      if (!dup) srcs.push_back(bf);
    } else if (bf.role == "field" && bf.shift == 0 && !fieldAtZero.has_value()) {
      fieldAtZero = bf;
    }
  }

  if (scaledOpField.has_value()) {
    opField = scaledOpField;
    // When opcode lives in high bits, a low-bit `field@0` is typically dst (`A`).
    if (!dst.has_value() && fieldAtZero.has_value()) {
      dst = fieldAtZero;
    }
  } else if (fieldAtZero.has_value()) {
    opField = fieldAtZero;
  }

  if (forceWordBytes.has_value() &&
      (*forceWordBytes == 1 || *forceWordBytes == 2 || *forceWordBytes == 4 ||
       *forceWordBytes == 8)) {
    enc.wordBytes = *forceWordBytes;
  } else if (maxEndBit > 32) {
    enc.wordBytes = 8;
  } else if (maxEndBit > 16 || !srcs.empty() || dst.has_value()) {
    enc.wordBytes = 4;
  } else if (maxEndBit > 8) {
    enc.wordBytes = 2;
  } else {
    enc.wordBytes = 4;
  }

  const unsigned wordBits = enc.wordBytes * 8U;
  enc.dstField = dst;
  if (!srcs.empty()) {
    enc.src1Field = srcs[0];
  }
  if (srcs.size() >= 2) {
    enc.src2Field = srcs[1];
  }

  if (opField.has_value()) {
    enc.opcodeShift = opField->shift;
    enc.opcodeMask = opField->mask;
  } else {
    enc.opcodeShift = 0;
    uint32_t minUsedShift = wordBits;
    if (enc.dstField) minUsedShift = std::min(minUsedShift, enc.dstField->shift);
    if (enc.src1Field) minUsedShift = std::min(minUsedShift, enc.src1Field->shift);
    if (enc.src2Field) minUsedShift = std::min(minUsedShift, enc.src2Field->shift);
    if (minUsedShift == 0 || minUsedShift >= 8) {
      enc.opcodeMask = 0xffULL;
    } else {
      enc.opcodeMask = fullMask(minUsedShift);
    }
  }

  // Place immediate field in remaining high bits above register selectors.
  unsigned immStart = enc.opcodeShift + bitWidthOfMask(enc.opcodeMask);
  if (enc.dstField) {
    immStart = std::max(immStart,
                        enc.dstField->shift + bitWidthOfMask(enc.dstField->mask));
  }
  if (enc.src1Field) {
    immStart = std::max(
        immStart, enc.src1Field->shift + bitWidthOfMask(enc.src1Field->mask));
  }
  if (enc.src2Field) {
    immStart = std::max(
        immStart, enc.src2Field->shift + bitWidthOfMask(enc.src2Field->mask));
  }
  if (immStart < wordBits) {
    enc.immShift = immStart;
    enc.immMask = fullMask(wordBits - immStart);
  } else {
    enc.immShift = 0;
    enc.immMask = 0;
  }

  // Infer a direct-threaded byte-offset layout whenever direct byte-offset
  // handlers (carrying `imm_off` / `dst_idx_off` / `insn_bytes`) outnumber
  // packed-bitfield handlers (robust against stray helper entries in a table).
  {
    std::size_t bitfieldHandlers = 0;
    std::size_t directByteHandlers = 0;
    std::unordered_map<int64_t, uint32_t> immOffVotes;
    for (const auto& entry : vm.entries) {
      if (!entry.match.bitfields.empty()) {
        ++bitfieldHandlers;
      }
      const auto& offs = entry.match.bindings.offsets;
      const bool hasDirectMeta = offs.contains("imm_off") ||
                                 offs.contains("dst_idx_off") ||
                                 offs.contains("src1_idx_off") ||
                                 offs.contains("insn_bytes");
      if (hasDirectMeta) {
        ++directByteHandlers;
      }
      if (const auto it = offs.find("imm_off");
          it != offs.end() && it->second > 0 && it->second <= 24) {
        ++immOffVotes[it->second];
      }
    }
    if (directByteHandlers > bitfieldHandlers && !immOffVotes.empty()) {
      int64_t bestImmOff = 8;
      uint32_t bestVotes = 0;
      for (const auto& [off, cnt] : immOffVotes) {
        if (cnt > bestVotes) {
          bestVotes = cnt;
          bestImmOff = off;
        }
      }
      VmByteOffsetLayout bl;
      bl.immOffset = static_cast<uint32_t>(bestImmOff);
      bl.defaultInsnBytes =
          forceWordBytes.has_value() ? *forceWordBytes : 16U;
      bl.jumpScaleBytes = bl.defaultInsnBytes;
      for (const auto& entry : vm.entries) {
        if (const auto sit = entry.match.bindings.offsets.find("insn_bytes");
            sit != entry.match.bindings.offsets.end() && sit->second > 0) {
          bl.opcodeInsnBytes[entry.opcode] = static_cast<uint32_t>(sit->second);
        }
      }
      enc.byteLayout = std::move(bl);
    }
  }

  return enc;
}

Result<VmBytecodeLiftResult> VmBytecodeLifter::lift(
    const analysis::VmAnalysisResult& vm,
    const VmBytecodeLiftOptions& options) {
  if (!options.memory && !options.rawReader) {
    return err(DiagCode::BadFormat,
               "VmBytecodeLifter::lift requires memory or rawReader");
  }
  if (options.virtualRegCount == 0 || options.maxInstructions == 0) {
    return err(DiagCode::OutOfRange,
               "VmBytecodeLifter::lift invalid reg/instruction limit");
  }

  const VmInsnEncoding enc =
      options.encoding.has_value() ? *options.encoding : inferEncoding(vm);
  const bool useByteLayout = enc.byteLayout.has_value();
  if (!useByteLayout && enc.wordBytes != 1 && enc.wordBytes != 2 &&
      enc.wordBytes != 4 && enc.wordBytes != 8) {
    return err(DiagCode::UnsupportedFormat, "unsupported bytecode wordBytes {}",
               enc.wordBytes);
  }
  if (useByteLayout) {
    const auto& bl = *enc.byteLayout;
    if (bl.defaultInsnBytes == 0 ||
        (bl.opcodeBytes != 1 && bl.opcodeBytes != 2 && bl.opcodeBytes != 4 &&
         bl.opcodeBytes != 8) ||
        (bl.regIndexBytes != 1 && bl.regIndexBytes != 2 &&
         bl.regIndexBytes != 4) ||
        (bl.immBytes != 1 && bl.immBytes != 2 && bl.immBytes != 4 &&
         bl.immBytes != 8)) {
      return err(DiagCode::UnsupportedFormat,
                 "unsupported direct-threaded bytecode field width");
    }
  }

  // 1. Decode reachable instruction sequence and discover branch targets.
  std::unordered_map<uint64_t, DecodedInsn> decodedMap;
  std::set<uint64_t> worklist{options.entryVa};
  std::set<uint64_t> branchTargets{options.entryVa};

  while (!worklist.empty() && decodedMap.size() < options.maxInstructions) {
    const uint64_t curVa = *worklist.begin();
    worklist.erase(worklist.begin());
    if (decodedMap.contains(curVa)) continue;

    DecodedInsn insn;
    insn.va = curVa;
    uint64_t nextVa = curVa;
    std::optional<uint64_t> decodedJumpTarget;

    if (useByteLayout) {
      const auto& bl = *enc.byteLayout;
      const auto opOpt = readWord(options, curVa + bl.opcodeOffset, bl.opcodeBytes);
      if (!opOpt.has_value()) {
        if (decodedMap.empty()) {
          return err(DiagCode::UnmappedAddress,
                     "cannot read VM bytecode at {:#x}", curVa);
        }
        continue;
      }
      insn.opcode = *opOpt;
      insn.handler = findEntryForOpcode(vm, insn.opcode);
      uint32_t stepBytes = bl.defaultInsnBytes;
      if (const auto oit = bl.opcodeInsnBytes.find(insn.opcode);
          oit != bl.opcodeInsnBytes.end() && oit->second > 0) {
        stepBytes = oit->second;
      } else if (insn.handler != nullptr) {
        if (const auto sit = insn.handler->match.bindings.offsets.find("insn_bytes");
            sit != insn.handler->match.bindings.offsets.end() && sit->second > 0) {
          stepBytes = static_cast<uint32_t>(sit->second);
        }
      }
      insn.insnBytes = stepBytes;
      nextVa = curVa + stepBytes;

      uint32_t dstOff = bl.dstOffset;
      uint32_t src1Off = bl.src1Offset;
      uint32_t src2Off = bl.src2Offset;
      uint32_t immOff = bl.immOffset;
      uint32_t immBytes = bl.immBytes;
      bool immSigned = enc.immSigned;
      uint64_t jumpScale = bl.jumpScaleBytes;
      int32_t cmpImmOff = -1;
      uint32_t cmpImmBytes = 4;
      bool cmpImmSigned = true;
      if (insn.handler != nullptr) {
        const auto& offs = insn.handler->match.bindings.offsets;
        if (const auto it = offs.find("dst_idx_off"); it != offs.end() && it->second >= 0) {
          dstOff = static_cast<uint32_t>(it->second);
        }
        if (const auto it = offs.find("src1_idx_off"); it != offs.end() && it->second >= 0) {
          src1Off = static_cast<uint32_t>(it->second);
        }
        if (const auto it = offs.find("src2_idx_off"); it != offs.end() && it->second >= 0) {
          src2Off = static_cast<uint32_t>(it->second);
        }
        if (const auto it = offs.find("imm_off"); it != offs.end() && it->second >= 0) {
          immOff = static_cast<uint32_t>(it->second);
        }
        if (const auto it = offs.find("imm_bytes");
            it != offs.end() &&
            (it->second == 1 || it->second == 2 || it->second == 4 || it->second == 8)) {
          immBytes = static_cast<uint32_t>(it->second);
        }
        if (const auto it = offs.find("imm_signed"); it != offs.end()) {
          immSigned = (it->second != 0);
        }
        if (const auto it = offs.find("jmp_shift");
            it != offs.end() && it->second >= 0 && it->second <= 8) {
          jumpScale = uint64_t{1} << static_cast<unsigned>(it->second);
        }
        if (const auto it = offs.find("cmp_imm_off"); it != offs.end() && it->second >= 0) {
          cmpImmOff = static_cast<int32_t>(it->second);
        }
        if (const auto it = offs.find("cmp_imm_bytes");
            it != offs.end() &&
            (it->second == 1 || it->second == 2 || it->second == 4 || it->second == 8)) {
          cmpImmBytes = static_cast<uint32_t>(it->second);
        }
        if (const auto it = offs.find("cmp_imm_signed"); it != offs.end()) {
          cmpImmSigned = (it->second != 0);
        }
      }
      if (auto d = readWord(options, curVa + dstOff, bl.regIndexBytes)) {
        insn.dstIdx = *d;
      }
      if (auto s1 = readWord(options, curVa + src1Off, bl.regIndexBytes)) {
        insn.src1Idx = *s1;
      }
      if (auto s2 = readWord(options, curVa + src2Off, bl.regIndexBytes)) {
        insn.src2Idx = *s2;
      }
      if (auto iv = readWord(options, curVa + immOff, immBytes)) {
        const uint64_t imask = fullMask(immBytes * 8U);
        insn.immVal = immSigned
                          ? static_cast<uint64_t>(signExtendField(*iv, imask))
                          : (*iv & imask);
      }
      if (cmpImmOff >= 0) {
        if (auto cv = readWord(options, curVa + static_cast<uint64_t>(cmpImmOff),
                               cmpImmBytes)) {
          const uint64_t cmask = fullMask(cmpImmBytes * 8U);
          insn.cmpImmVal = cmpImmSigned
                               ? static_cast<uint64_t>(signExtendField(*cv, cmask))
                               : (*cv & cmask);
          insn.hasCmpImm = true;
        }
      }
      insn.hasDecodedOperands = true;

      if (enc.relativeJumpTargets) {
        const uint64_t basePc = bl.jumpRelativeToCurPc ? curVa : nextVa;
        const int64_t delta = static_cast<int64_t>(insn.immVal);
        decodedJumpTarget = static_cast<uint64_t>(
            static_cast<int64_t>(basePc) +
            delta * static_cast<int64_t>(jumpScale));
      } else {
        decodedJumpTarget = insn.immVal;
      }
    } else {
      const auto wordOpt = readWord(options, curVa, enc.wordBytes);
      if (!wordOpt.has_value()) {
        if (decodedMap.empty()) {
          return err(DiagCode::UnmappedAddress,
                     "cannot read VM bytecode at {:#x}", curVa);
        }
        continue;
      }
      insn.word = *wordOpt;
      insn.opcode = (insn.word >> enc.opcodeShift) & enc.opcodeMask;
      insn.handler = findEntryForOpcode(vm, insn.opcode);
      insn.insnBytes = enc.wordBytes;
      nextVa = curVa + enc.wordBytes;
      if (enc.immMask != 0) {
        const uint64_t rawImm = (insn.word >> enc.immShift) & enc.immMask;
        if (enc.relativeJumpTargets) {
          const int64_t delta =
              enc.immSigned ? signExtendField(rawImm, enc.immMask)
                            : static_cast<int64_t>(rawImm);
          decodedJumpTarget = static_cast<uint64_t>(
              static_cast<int64_t>(nextVa) +
              delta * static_cast<int64_t>(enc.wordBytes));
        } else {
          decodedJumpTarget = rawImm;
        }
      }
    }

    const analysis::VmHandlerKind kind =
        insn.handler != nullptr ? insn.handler->match.kind
                                : analysis::VmHandlerKind::Unknown;

    if (kind == analysis::VmHandlerKind::VmRet) {
      insn.isTerminator = true;
    } else if (kind == analysis::VmHandlerKind::VmJump) {
      insn.isUncondBranch = true;
      insn.targetVa = decodedJumpTarget;
      if (insn.targetVa.has_value() &&
          decodedMap.size() + worklist.size() < options.maxInstructions) {
        branchTargets.insert(*insn.targetVa);
        worklist.insert(*insn.targetVa);
      }
    } else if (kind == analysis::VmHandlerKind::VmCondJump) {
      insn.isCondBranch = true;
      insn.targetVa = decodedJumpTarget;
      if (insn.targetVa.has_value() &&
          decodedMap.size() + worklist.size() < options.maxInstructions) {
        branchTargets.insert(*insn.targetVa);
        worklist.insert(*insn.targetVa);
      }
      if (decodedMap.size() + worklist.size() < options.maxInstructions) {
        branchTargets.insert(nextVa);
        worklist.insert(nextVa);
      }
    } else {
      if (kind == analysis::VmHandlerKind::VmCall && insn.handler != nullptr &&
          insn.handler->match.bindings.offsets.contains("call_rel")) {
        insn.targetVa = decodedJumpTarget;
      }
      if (decodedMap.size() + worklist.size() < options.maxInstructions) {
        worklist.insert(nextVa);
      }
    }

    decodedMap.emplace(curVa, std::move(insn));
  }

  if (decodedMap.empty()) {
    return err(DiagCode::LiftFailure,
               "no VM bytecode instructions decoded at {:#x}", options.entryVa);
  }

  // Order decoded instructions deterministically by VA and determine block leaders.
  std::vector<uint64_t> orderedVas;
  orderedVas.reserve(decodedMap.size());
  for (const auto& [va, _] : decodedMap) {
    orderedVas.push_back(va);
  }
  std::sort(orderedVas.begin(), orderedVas.end());

  std::set<uint64_t> leaders = branchTargets;
  leaders.insert(orderedVas.front());
  for (std::size_t idx = 0; idx < orderedVas.size(); ++idx) {
    const DecodedInsn& insn = decodedMap.at(orderedVas[idx]);
    if (insn.isTerminator || insn.isCondBranch || insn.isUncondBranch) {
      if (idx + 1 < orderedVas.size()) {
        leaders.insert(orderedVas[idx + 1]);
      }
    } else if (idx + 1 < orderedVas.size() &&
               orderedVas[idx + 1] != insn.va + insn.insnBytes) {
      leaders.insert(orderedVas[idx + 1]);
    }
  }

  // 2. Build RegisterFile & AbiSpec for the lifted VM function.
  // Auto-expand virtual register count when direct-threaded bytecode indexes
  // higher virtual registers (e.g. 32-register VM files) to avoid aliasing.
  bool hasRegWindow = false;
  std::size_t winOutBase = 0;
  std::size_t winInBase = 0;
  std::size_t winArgCount = 0;
  bool usesPureAddrHelper = false;
  if (useByteLayout) {
    for (const auto& entry : vm.entries) {
      const auto& offs = entry.match.bindings.offsets;
      const auto oit = offs.find("win_out_base");
      const auto iit = offs.find("win_in_base");
      const auto cit = offs.find("win_arg_count");
      if (oit != offs.end() && iit != offs.end() && cit != offs.end() &&
          oit->second >= 0 && iit->second >= 0 && cit->second > 0 &&
          oit->second < 64 && iit->second < 64) {
        hasRegWindow = true;
        winOutBase = static_cast<std::size_t>(oit->second);
        winInBase = static_cast<std::size_t>(iit->second);
        winArgCount = static_cast<std::size_t>(std::min<int64_t>(cit->second, 8));
        break;
      }
    }
  }

  std::size_t effectiveRegCount = options.virtualRegCount;
  if (useByteLayout) {
    if (hasRegWindow) {
      effectiveRegCount = std::max(
          effectiveRegCount,
          std::max(winOutBase, winInBase) + winArgCount);
    }
    for (const uint64_t va : orderedVas) {
      const DecodedInsn& insn = decodedMap.at(va);
      if (insn.handler &&
          insn.handler->match.bindings.offsets.contains("call_pure_addr")) {
        usesPureAddrHelper = true;
      }
      if (!insn.hasDecodedOperands) continue;
      for (const uint64_t idx : {insn.dstIdx, insn.src1Idx, insn.src2Idx}) {
        if (idx < 64 && idx + 1 > effectiveRegCount) {
          effectiveRegCount = static_cast<std::size_t>(idx + 1);
        }
      }
    }
  }

  il::RegisterFile rf;
  std::vector<il::RegId> vregs;
  vregs.reserve(effectiveRegCount);
  for (std::size_t r = 0; r < effectiveRegCount; ++r) {
    vregs.push_back(rf.add(std::format("r{}", r), 64, il::RegClass::General));
  }
  const il::RegId vsp = rf.add("vsp", 64, il::RegClass::StackPointer);
  il::RegId vmDataBase{};
  if (usesPureAddrHelper) {
    vmDataBase = rf.add("vm_rodata", 64, il::RegClass::General);
  }

  analysis::AbiSpec abi;
  abi.name = "vm-il-64";
  std::optional<std::size_t> zeroReg;
  std::set<std::size_t> liveInRegs;
  std::set<std::size_t> writtenAnywhere;
  std::set<std::size_t> readAnywhere;
  std::size_t windowUsedSlots = 0;
  bool hasUserCall = false;
  if (useByteLayout) {
    // Infer live-in virtual registers generically: any virtual register read
    // before being written along the entry block (or read anywhere without
    // ever being written in the function) is an incoming argument register.
    std::set<std::size_t> writtenBeforeUse;
    std::size_t zeroIdiomUses = 0;
    bool leftEntryBlock = false;
    auto markRead = [&](uint64_t idx) {
      const std::size_t r = static_cast<std::size_t>(idx % effectiveRegCount);
      readAnywhere.insert(r);
      if (!leftEntryBlock && !writtenBeforeUse.contains(r)) {
        liveInRegs.insert(r);
      }
    };
    auto markWrite = [&](uint64_t idx) {
      const std::size_t r = static_cast<std::size_t>(idx % effectiveRegCount);
      writtenAnywhere.insert(r);
      if (!leftEntryBlock) {
        writtenBeforeUse.insert(r);
      }
    };
    for (const uint64_t va : orderedVas) {
      const DecodedInsn& insn = decodedMap.at(va);
      if (va != orderedVas.front() && leaders.contains(va)) {
        leftEntryBlock = true;
      }
      if (!insn.hasDecodedOperands || !insn.handler) continue;
      const auto k = insn.handler->match.kind;
      const auto& offs = insn.handler->match.bindings.offsets;
      switch (k) {
        case analysis::VmHandlerKind::RegLoadConst:
          markWrite(insn.dstIdx);
          break;
        case analysis::VmHandlerKind::RegMove:
        case analysis::VmHandlerKind::RegUnaryOp:
        case analysis::VmHandlerKind::RegCast:
          markRead(insn.src1Idx);
          markWrite(insn.dstIdx);
          break;
        case analysis::VmHandlerKind::RegBinOp:
        case analysis::VmHandlerKind::RegCmp:
          markRead(insn.src1Idx);
          markRead(insn.src2Idx);
          markWrite(insn.dstIdx);
          if (k == analysis::VmHandlerKind::RegBinOp &&
              (insn.handler->match.aluOp == il::ExprOp::Or ||
               insn.handler->match.aluOp == il::ExprOp::Add) &&
              ((insn.src1Idx % effectiveRegCount) == 0 ||
               (insn.src2Idx % effectiveRegCount) == 0)) {
            ++zeroIdiomUses;
          }
          break;
        case analysis::VmHandlerKind::RegBinOpImm:
          markRead(insn.src1Idx);
          markWrite(insn.dstIdx);
          break;
        case analysis::VmHandlerKind::RegLoadMem:
          markRead(insn.src1Idx);
          if (offs.contains("src2_idx_off")) {
            markRead(insn.src2Idx);
            if ((insn.src2Idx % effectiveRegCount) == 0) ++zeroIdiomUses;
          }
          markWrite(insn.dstIdx);
          break;
        case analysis::VmHandlerKind::RegStoreMem:
          markRead(insn.dstIdx);
          markRead(insn.src1Idx);
          if (offs.contains("src2_idx_off")) {
            markRead(insn.src2Idx);
            if ((insn.src2Idx % effectiveRegCount) == 0) ++zeroIdiomUses;
          }
          break;
        case analysis::VmHandlerKind::VmCondJump:
          markRead(insn.src1Idx);
          if (offs.contains("src2_idx_off")) markRead(insn.src2Idx);
          break;
        case analysis::VmHandlerKind::VmCall:
          if (offs.contains("call_pure_addr") && offs.contains("dst_idx_off")) {
            markWrite(insn.dstIdx);
          } else {
            hasUserCall = true;
            if (offs.contains("dst_idx_off")) markWrite(insn.dstIdx);
          }
          break;
        default:
          break;
      }
    }
    for (const std::size_t r : readAnywhere) {
      if (!writtenAnywhere.contains(r)) {
        liveInRegs.insert(r);
      }
    }
    // Auto-detect a hardwired zero register (r0 never meaningfully written, or
    // repeatedly used in classic zero-register idioms such as `rD = rS | r0`
    // and `*(base + r0)`, matching RISC-V / MIPS / SPARC zero-register ISAs).
    if ((!writtenAnywhere.contains(0) && zeroIdiomUses > 0) ||
        zeroIdiomUses >= 2) {
      zeroReg = 0;
      liveInRegs.erase(0);
    }
    if (hasRegWindow) {
      for (std::size_t k = 0; k < winArgCount; ++k) {
        if (readAnywhere.contains(winInBase + k) ||
            (hasUserCall && writtenAnywhere.contains(winOutBase + k))) {
          windowUsedSlots = k + 1;
        }
      }
      if (windowUsedSlots == 0) windowUsedSlots = 1;
      for (std::size_t k = 0; k < windowUsedSlots; ++k) {
        abi.intArgRegs.push_back(vregs[winOutBase + k]);
      }
    } else {
      for (const std::size_t r : liveInRegs) {
        if (abi.intArgRegs.size() >= 8) break;
        abi.intArgRegs.push_back(vregs[r]);
      }
    }
  }
  if (abi.intArgRegs.empty()) {
    for (std::size_t r = 0; r < std::min<std::size_t>(4, vregs.size()); ++r) {
      if (zeroReg.has_value() && r == *zeroReg) continue;
      abi.intArgRegs.push_back(vregs[r]);
    }
  }
  il::RegId retReg = vregs[0];
  if (hasRegWindow) {
    retReg = vregs[winOutBase];
    abi.intRetRegs = {retReg};
    abi.callerSavedRegs = {retReg};
    for (std::size_t r = 0; r < vregs.size(); ++r) {
      if (r != winOutBase) {
        abi.calleeSavedRegs.push_back(vregs[r]);
      }
    }
  } else if (zeroReg.has_value()) {
    retReg = rf.add("vret", 64, il::RegClass::General);
    abi.intRetRegs = {retReg};
    abi.callerSavedRegs = {retReg};
    for (std::size_t r = 0; r < vregs.size(); ++r) {
      abi.calleeSavedRegs.push_back(vregs[r]);
    }
  } else {
    abi.intRetRegs = {vregs[0]};
    abi.callerSavedRegs = {vregs[0]};
    for (std::size_t r = 1; r < vregs.size(); ++r) {
      abi.calleeSavedRegs.push_back(vregs[r]);
    }
  }
  if (vmDataBase.valid()) {
    abi.calleeSavedRegs.push_back(vmDataBase);
  }
  abi.stackPointer = vsp;

  il::FunctionBuilder b(options.targetArch, rf, options.entryVa,
                        options.functionName);

  std::unordered_map<uint64_t, il::BlockId> blockForLeader;
  for (const uint64_t leaderVa : leaders) {
    if (decodedMap.contains(leaderVa)) {
      blockForLeader[leaderVa] = b.createBlock(leaderVa);
    }
  }
  const uint64_t exitBlockVa =
      orderedVas.back() + decodedMap.at(orderedVas.back()).insnBytes;
  il::BlockId syntheticExit{};

  const uint64_t stackStride =
      options.stackStrideBytes > 0
          ? options.stackStrideBytes
          : (vm.profile.stackSlotStride > 0
                 ? static_cast<uint64_t>(vm.profile.stackSlotStride)
                 : 8ULL);
  const unsigned stackBits =
      std::clamp(static_cast<unsigned>(stackStride * 8ULL), 32U, 64U);

  auto regFor = [&](uint64_t rawIdx) -> il::RegId {
    return vregs[static_cast<std::size_t>(rawIdx % effectiveRegCount)];
  };
  std::optional<std::size_t> lastWrittenReg;
  auto emitReadReg = [&](uint64_t rawIdx) -> il::ExprId {
    const std::size_t r = static_cast<std::size_t>(rawIdx % effectiveRegCount);
    if (zeroReg.has_value() && r == *zeroReg) {
      return b.i64(0);
    }
    return b.readReg(vregs[r]);
  };
  auto emitWriteReg = [&](uint64_t rawIdx, il::ExprId val) {
    const std::size_t r = static_cast<std::size_t>(rawIdx % effectiveRegCount);
    if (zeroReg.has_value() && r == *zeroReg) {
      return;
    }
    b.writeReg(vregs[r], val);
    lastWrittenReg = r;
  };
  auto extractField = [&](uint64_t word,
                          const std::optional<analysis::VmBitfieldUse>& bf,
                          uint64_t fallback) -> uint64_t {
    if (!bf.has_value()) return fallback;
    return (word >> bf->shift) & bf->mask;
  };
  auto extractImm = [&](const DecodedInsn& insn) -> uint64_t {
    if (insn.handler != nullptr) {
      if (const auto cit = insn.handler->match.bindings.consts.find("imm");
          cit != insn.handler->match.bindings.consts.end() && enc.immMask == 0) {
        return cit->second;
      }
    }
    if (enc.immMask == 0) return 0;
    const uint64_t raw = (insn.word >> enc.immShift) & enc.immMask;
    return enc.immSigned
               ? static_cast<uint64_t>(signExtendField(raw, enc.immMask))
               : raw;
  };

  bool emittedEntryWindow = false;
  for (std::size_t idx = 0; idx < orderedVas.size(); ++idx) {
    const DecodedInsn& insn = decodedMap.at(orderedVas[idx]);
    if (const auto bit = blockForLeader.find(insn.va);
        bit != blockForLeader.end()) {
      b.setInsertPoint(bit->second);
    }
    b.setCurrentVa(insn.va);

    // On register-window VMs, copy incoming ABI `out` slots (e.g. r8..r13)
    // into the callee's `in` window (e.g. r24..r29) at function entry so
    // callee body reads `in` regs while outgoing `VmCall`s pass freshly
    // prepared `out` regs through the same unified `AbiSpec`.
    if (!emittedEntryWindow && hasRegWindow && idx == 0) {
      emittedEntryWindow = true;
      for (std::size_t k = 0; k < windowUsedSlots; ++k) {
        if (readAnywhere.contains(winInBase + k)) {
          b.writeReg(vregs[winInBase + k], b.readReg(vregs[winOutBase + k]));
        }
      }
    }

    const uint64_t dstIdx = insn.hasDecodedOperands
                                ? insn.dstIdx
                                : extractField(insn.word, enc.dstField, 0);
    const uint64_t s1Idx = insn.hasDecodedOperands
                               ? insn.src1Idx
                               : extractField(insn.word, enc.src1Field, dstIdx);
    const uint64_t s2Idx = insn.hasDecodedOperands
                               ? insn.src2Idx
                               : extractField(insn.word, enc.src2Field, 1);
    const uint64_t immVal =
        insn.hasDecodedOperands ? insn.immVal : extractImm(insn);

    const auto kind = insn.handler != nullptr
                          ? insn.handler->match.kind
                          : analysis::VmHandlerKind::Unknown;
    const il::ExprOp aluOp =
        (insn.handler != nullptr &&
         insn.handler->match.aluOp != il::ExprOp::Const)
            ? insn.handler->match.aluOp
            : il::ExprOp::Add;

    switch (kind) {
      case analysis::VmHandlerKind::RegLoadConst:
        emitWriteReg(dstIdx, b.i64(immVal));
        break;
      case analysis::VmHandlerKind::RegMove:
        emitWriteReg(dstIdx, emitReadReg(s1Idx));
        break;
      case analysis::VmHandlerKind::RegBinOp:
        emitWriteReg(dstIdx,
                     b.binary(aluOp, emitReadReg(s1Idx), emitReadReg(s2Idx)));
        break;
      case analysis::VmHandlerKind::RegBinOpImm:
        emitWriteReg(dstIdx,
                     b.binary(aluOp, emitReadReg(s1Idx), b.i64(immVal)));
        break;
      case analysis::VmHandlerKind::RegUnaryOp:
      case analysis::VmHandlerKind::RegCast: {
        const il::ExprOp uo =
            aluOp == il::ExprOp::Add ? il::ExprOp::Neg : aluOp;
        if (uo == il::ExprOp::SExt || uo == il::ExprOp::ZExt) {
          const il::ExprId lo32 = b.trunc(32, emitReadReg(s1Idx));
          emitWriteReg(dstIdx,
                       uo == il::ExprOp::SExt ? b.sext(64, lo32)
                                              : b.zext(64, lo32));
        } else {
          emitWriteReg(dstIdx, b.unary(uo, emitReadReg(s1Idx)));
        }
        break;
      }
      case analysis::VmHandlerKind::RegCmp: {
        const il::ExprOp cmpOp =
            il::info(aluOp).category == il::ExprCategory::IntCompare
                ? aluOp
                : il::ExprOp::CmpEq;
        emitWriteReg(dstIdx,
                     b.zext(64, b.cmp(cmpOp, emitReadReg(s1Idx),
                                      emitReadReg(s2Idx))));
        break;
      }
      case analysis::VmHandlerKind::RegLoadMem: {
        int64_t memOff = 0;
        bool hasBcImmOff = false;
        bool hasRegIdxOff = false;
        if (insn.handler) {
          const auto& offs = insn.handler->match.bindings.offsets;
          if (auto oit = offs.find("mem_off"); oit != offs.end()) {
            memOff = oit->second;
          }
          hasBcImmOff = offs.contains("imm_off");
          hasRegIdxOff = offs.contains("src2_idx_off");
        }
        il::ExprId addr = emitReadReg(s1Idx);
        if (hasBcImmOff && immVal != 0) {
          addr = b.add(addr, b.i64(immVal));
        } else if (hasRegIdxOff) {
          const std::size_t idxR =
              static_cast<std::size_t>(s2Idx % effectiveRegCount);
          if (!zeroReg.has_value() || idxR != *zeroReg) {
            addr = b.add(addr, emitReadReg(s2Idx));
          }
        } else if (memOff != 0) {
          addr = b.add(addr, b.i64(static_cast<uint64_t>(memOff)));
        }
        emitWriteReg(dstIdx, b.load(64, addr));
        break;
      }
      case analysis::VmHandlerKind::RegStoreMem: {
        int64_t memOff = 0;
        bool hasBcImmOff = false;
        bool hasRegIdxOff = false;
        unsigned storeBits = 64;
        if (insn.handler) {
          const auto& offs = insn.handler->match.bindings.offsets;
          if (auto oit = offs.find("mem_off"); oit != offs.end()) {
            memOff = oit->second;
          }
          if (auto wit = offs.find("mem_width");
              wit != offs.end() &&
              (wit->second == 1 || wit->second == 2 || wit->second == 4 || wit->second == 8)) {
            storeBits = static_cast<unsigned>(wit->second * 8);
          }
          hasBcImmOff = offs.contains("imm_off");
          hasRegIdxOff = offs.contains("src2_idx_off");
        }
        il::ExprId addr = emitReadReg(dstIdx);
        if (hasBcImmOff && immVal != 0) {
          addr = b.add(addr, b.i64(immVal));
        } else if (hasRegIdxOff) {
          const std::size_t idxR =
              static_cast<std::size_t>(s2Idx % effectiveRegCount);
          if (!zeroReg.has_value() || idxR != *zeroReg) {
            addr = b.add(addr, emitReadReg(s2Idx));
          }
        } else if (memOff != 0) {
          addr = b.add(addr, b.i64(static_cast<uint64_t>(memOff)));
        }
        il::ExprId val = emitReadReg(s1Idx);
        if (storeBits < 64) {
          val = b.trunc(storeBits, val);
        }
        b.store(storeBits, addr, val);
        break;
      }
      case analysis::VmHandlerKind::StackPushConst:
        b.store(stackBits, b.readReg(vsp),
                b.constant(stackBits, immVal));
        b.writeReg(vsp, b.add(b.readReg(vsp), b.i64(stackStride)));
        break;
      case analysis::VmHandlerKind::StackPushReg: {
        const il::ExprId rv = b.readReg(regFor(s1Idx));
        b.store(stackBits, b.readReg(vsp),
                stackBits < 64 ? b.trunc(stackBits, rv) : rv);
        b.writeReg(vsp, b.add(b.readReg(vsp), b.i64(stackStride)));
        break;
      }
      case analysis::VmHandlerKind::StackDup: {
        const il::ExprId top =
            b.load(stackBits, b.sub(b.readReg(vsp), b.i64(stackStride)));
        b.store(stackBits, b.readReg(vsp), top);
        b.writeReg(vsp, b.add(b.readReg(vsp), b.i64(stackStride)));
        break;
      }
      case analysis::VmHandlerKind::StackPop: {
        const il::ExprId popped =
            b.load(stackBits, b.sub(b.readReg(vsp), b.i64(stackStride)));
        b.writeReg(regFor(dstIdx),
                   stackBits < 64 ? b.zext(64, popped) : popped);
        b.writeReg(vsp, b.sub(b.readReg(vsp), b.i64(stackStride)));
        break;
      }
      case analysis::VmHandlerKind::StackSwap: {
        const il::ExprId aPtr =
            b.sub(b.readReg(vsp), b.i64(2ULL * stackStride));
        const il::ExprId bPtr = b.sub(b.readReg(vsp), b.i64(stackStride));
        const il::ExprId aVal = b.load(stackBits, aPtr);
        const il::ExprId bVal = b.load(stackBits, bPtr);
        b.store(stackBits, aPtr, bVal);
        b.store(stackBits, bPtr, aVal);
        break;
      }
      case analysis::VmHandlerKind::StackBinOp:
      case analysis::VmHandlerKind::StackCmp: {
        const il::ExprId aPtr =
            b.sub(b.readReg(vsp), b.i64(2ULL * stackStride));
        const il::ExprId bPtr = b.sub(b.readReg(vsp), b.i64(stackStride));
        const il::ExprId a = b.load(stackBits, aPtr);
        const il::ExprId bv = b.load(stackBits, bPtr);
        const il::ExprId res =
            (kind == analysis::VmHandlerKind::StackCmp)
                ? b.zext(stackBits, b.cmp(aluOp, a, bv))
                : b.binary(aluOp, a, bv);
        b.store(stackBits, aPtr, res);
        b.writeReg(vsp, b.sub(b.readReg(vsp), b.i64(stackStride)));
        break;
      }
      case analysis::VmHandlerKind::StackUnaryOp: {
        const il::ExprId topPtr = b.sub(b.readReg(vsp), b.i64(stackStride));
        const il::ExprOp uo =
            aluOp == il::ExprOp::Add ? il::ExprOp::Neg : aluOp;
        b.store(stackBits, topPtr, b.unary(uo, b.load(stackBits, topPtr)));
        break;
      }
      case analysis::VmHandlerKind::StackAdj:
        b.writeReg(vsp, b.add(b.readReg(vsp), b.i64(immVal)));
        break;
      case analysis::VmHandlerKind::VmCall: {
        bool isPureAddr = false;
        bool hasDstReg = false;
        if (insn.handler) {
          const auto& offs = insn.handler->match.bindings.offsets;
          isPureAddr = offs.contains("call_pure_addr");
          hasDstReg = offs.contains("dst_idx_off");
        }
        if (isPureAddr && hasDstReg && vmDataBase.valid()) {
          emitWriteReg(dstIdx, b.add(b.readReg(vmDataBase), b.i64(immVal)));
          break;
        }
        uint64_t callTarget = 0;
        if (insn.targetVa.has_value()) {
          callTarget = *insn.targetVa;
        } else if (insn.handler) {
          if (auto cit = insn.handler->match.bindings.consts.find("target");
              cit != insn.handler->match.bindings.consts.end()) {
            callTarget = cit->second;
          }
        }
        // At Cfg maturity `OpCode::Call` takes only the callee target operand;
        // ABI argument/return registers are recovered by the later ABI pass.
        (void)b.call(b.i64(callTarget), {});
        if (hasDstReg) {
          emitWriteReg(dstIdx, b.readReg(retReg));
        } else if (!hasRegWindow && zeroReg.has_value() &&
                   idx + 1 < orderedVas.size() &&
                   !blockForLeader.contains(orderedVas[idx + 1])) {
          // Without an explicit register-window ABI, if the immediately
          // following instruction tests a non-zero, non-argument register,
          // bind the call return value into it.
          const DecodedInsn& nextInsn = decodedMap.at(orderedVas[idx + 1]);
          if (nextInsn.hasDecodedOperands && nextInsn.handler &&
              nextInsn.handler->match.kind == analysis::VmHandlerKind::VmCondJump) {
            const std::size_t nr =
                static_cast<std::size_t>(nextInsn.src1Idx % effectiveRegCount);
            if (nr != *zeroReg && !liveInRegs.contains(nr)) {
              emitWriteReg(nr, b.readReg(retReg));
            }
          }
        }
        break;
      }
      case analysis::VmHandlerKind::VmRet:
        if (hasRegWindow) {
          if (writtenAnywhere.contains(winInBase)) {
            b.writeReg(retReg, emitReadReg(winInBase));
          } else if (lastWrittenReg.has_value()) {
            b.writeReg(retReg, emitReadReg(*lastWrittenReg));
          }
        } else if (zeroReg.has_value() && lastWrittenReg.has_value()) {
          b.writeReg(retReg, emitReadReg(*lastWrittenReg));
        }
        b.ret();
        break;
      case analysis::VmHandlerKind::VmJump: {
        if (insn.targetVa.has_value() &&
            blockForLeader.contains(*insn.targetVa)) {
          b.branch(blockForLeader.at(*insn.targetVa));
        } else {
          if (hasRegWindow) {
            if (writtenAnywhere.contains(winInBase)) {
              b.writeReg(retReg, emitReadReg(winInBase));
            } else if (lastWrittenReg.has_value()) {
              b.writeReg(retReg, emitReadReg(*lastWrittenReg));
            }
          } else if (zeroReg.has_value() && lastWrittenReg.has_value()) {
            b.writeReg(retReg, emitReadReg(*lastWrittenReg));
          }
          b.ret();
        }
        break;
      }
      case analysis::VmHandlerKind::VmCondJump: {
        const uint64_t fallVa = insn.va + insn.insnBytes;
        il::BlockId falseBlk{};
        if (blockForLeader.contains(fallVa)) {
          falseBlk = blockForLeader.at(fallVa);
        } else {
          if (!syntheticExit.valid()) syntheticExit = b.createBlock(exitBlockVa);
          falseBlk = syntheticExit;
        }
        il::BlockId trueBlk = falseBlk;
        if (insn.targetVa.has_value() &&
            blockForLeader.contains(*insn.targetVa)) {
          trueBlk = blockForLeader.at(*insn.targetVa);
        }
        il::ExprOp cmpOp = il::ExprOp::CmpNe;
        il::ExprId lhs = emitReadReg(s1Idx);
        il::ExprId rhs = b.i64(0);
        if (insn.handler) {
          if (il::info(insn.handler->match.aluOp).category ==
              il::ExprCategory::IntCompare) {
            cmpOp = insn.handler->match.aluOp;
          }
          const auto& offs = insn.handler->match.bindings.offsets;
          const auto& consts = insn.handler->match.bindings.consts;
          if (insn.hasCmpImm) {
            rhs = b.i64(insn.cmpImmVal);
          } else if (offs.contains("src2_idx_off")) {
            rhs = emitReadReg(s2Idx);
          } else if (auto cit = consts.find("cmp_imm"); cit != consts.end()) {
            rhs = b.i64(cit->second);
          }
          if (auto sit = offs.find("cmp_swap");
              sit != offs.end() && sit->second != 0) {
            std::swap(lhs, rhs);
          }
        }
        const il::ExprId cond = b.cmp(cmpOp, lhs, rhs);
        b.condBranch(cond, trueBlk, falseBlk);
        break;
      }
      case analysis::VmHandlerKind::DispatcherOverhead:
        break;
      case analysis::VmHandlerKind::Unknown:
      default:
        // Unrecognized op: emit non-destructive placeholder register read.
        if (!zeroReg.has_value()) {
          (void)b.readReg(vregs[0]);
        }
        break;
    }

    // Wire fallthrough branch when the next instruction begins a new leader block
    // or at the end of the decoded sequence without an explicit terminator.
    if (!insn.isTerminator && !insn.isUncondBranch && !insn.isCondBranch) {
      if (idx + 1 < orderedVas.size()) {
        const uint64_t nextLeader = orderedVas[idx + 1];
        if (blockForLeader.contains(nextLeader)) {
          b.branch(blockForLeader.at(nextLeader));
        }
      } else {
        b.ret();
      }
    }
  }

  if (syntheticExit.valid()) {
    b.setInsertPoint(syntheticExit);
    b.setCurrentVa(exitBlockVa);
    b.ret();
  }

  XDEC_TRY(std::unique_ptr<il::Function> fn, b.finalize(il::Maturity::Cfg));
  return VmBytecodeLiftResult{std::move(fn), std::move(abi), enc,
                              orderedVas.size()};
}

}  // namespace xdec::devirt
