#include "xdec/analysis/vm_discover.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <set>
#include <unordered_map>
#include <unordered_set>

#include "xdec/analysis/jump_table.h"

namespace xdec::analysis {

namespace {

[[nodiscard]] bool isIgnoredTableSection(std::string_view name) noexcept {
  return name == ".init_array" || name == ".fini_array" ||
         name == ".preinit_array" || name == ".ctors" || name == ".dtors" ||
         name == ".got" || name == ".got.plt" || name == ".plt" ||
         name == ".eh_frame" || name == ".eh_frame_hdr" ||
         name == ".gcc_except_table" || name == ".ARM.exidx" ||
         name == ".ARM.extab" || name == "__mod_init_func" ||
         name == "__mod_term_func" || name == "__got" ||
         name == "__la_symbol_ptr" || name == "__unwind_info" ||
         name == "__eh_frame" || name == ".idata" || name == ".edata";
}

[[nodiscard]] bool isAarch64PrologueWord(uint32_t w, uint32_t nextW) noexcept {
  // Common AArch64 frame entry prologues:
  // paciasp (0xd503233f), bti jc (0xd503245f / 24ff), stp x29, x30, [sp, #-imm]! (0xa9807bfd..0xa9bf7bfd)
  if (w == 0xd503233fU) return true;
  if ((w & 0xffc07fffU) == 0xa9807bfdU) return true;
  // sub sp, sp, #imm immediately followed by stp x29, x30 or large frame alloc (> 0x200)
  if ((w & 0xffc003ffU) == 0xd10003ffU) {
    const uint32_t imm12 = (w >> 10) & 0xfffU;
    if (imm12 >= 0x40 || (nextW & 0xffc07fffU) == 0xa9007bfdU) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] uint64_t findEnclosingEntry(const binary::BinaryImage& image,
                                          uint64_t targetVa) {
  if (const auto* sym = image.symbolContaining(targetVa)) {
    if (sym->defined && sym->kind == binary::SymbolKind::Function &&
        sym->va <= targetVa) {
      return sym->va;
    }
  }
  if (image.arch() == Arch::AArch64) {
    const binary::Section* sec = image.sectionAt(targetVa);
    if (sec != nullptr && image.isExecutable(targetVa)) {
      const uint64_t searchStart =
          (targetVa > sec->va + 0x10000ULL) ? (targetVa - 0x10000ULL) : sec->va;
      const uint64_t len = targetVa - searchStart;
      if (len >= 8) {
        if (auto bytes = image.codeView(searchStart, len)) {
          const auto* raw = reinterpret_cast<const uint8_t*>(bytes->data());
          uint64_t bestLargeFrame = 0;
          uint64_t nearestPrologue = 0;
          for (uint64_t off = len - 8;; off -= 4) {
            uint32_t w = 0, wNext = 0;
            std::memcpy(&w, raw + off, 4);
            std::memcpy(&wNext, raw + off + 4, 4);
            if (isAarch64PrologueWord(w, wNext)) {
              const uint64_t va = searchStart + off;
              if (nearestPrologue == 0) {
                nearestPrologue = va;
              }
              // Prefer prologues that allocate a large stack frame (`sub sp, sp, #imm, lsl #12`)
              if ((wNext & 0xffc003ffU) == 0xd14003ffU ||
                  ((w & 0xffc003ffU) == 0xd14003ffU)) {
                bestLargeFrame = va;
                break;
              }
              if (off + 32 < len) {
                for (uint64_t k = 4; k <= 28; k += 4) {
                  uint32_t wk = 0;
                  std::memcpy(&wk, raw + off + k, 4);
                  if ((wk & 0xffc003ffU) == 0xd14003ffU) {
                    bestLargeFrame = va;
                    break;
                  }
                }
                if (bestLargeFrame != 0) break;
              }
            }
            if (off < 4) break;
          }
          if (bestLargeFrame != 0) return bestLargeFrame;
          if (nearestPrologue != 0) return nearestPrologue;
        }
      }
    }
  }
  return 0;
}

[[nodiscard]] bool targetsLookIntraFunction(const binary::BinaryImage& image,
                                            std::span<const uint64_t> targets,
                                            uint64_t minTgt, uint64_t maxTgt) {
  if (targets.empty() || (maxTgt - minTgt) > 0x200000ULL) {
    return false;
  }
  std::size_t symHits = 0;
  std::size_t prologueHits = 0;
  std::size_t shortRetHits = 0;
  const std::size_t sample = std::min<std::size_t>(targets.size(), 16);
  for (std::size_t i = 0; i < sample; ++i) {
    if (const auto* s = image.symbolAt(targets[i]);
        s != nullptr && s->defined && s->kind == binary::SymbolKind::Function) {
      ++symHits;
    }
    if (image.arch() == Arch::AArch64) {
      if (auto code = image.codeView(targets[i], 24)) {
        uint32_t w0 = 0, w1 = 0;
        std::memcpy(&w0, code->data(), 4);
        std::memcpy(&w1, code->data() + 4, 4);
        // Skip optional `bti c` (0xd503245f) or `pacibsp` (0xd503237f) prefix.
        std::size_t startOff = 0;
        if (w0 == 0xd503245fU || w0 == 0xd503237fU) {
          startOff = 4;
          w0 = w1;
          std::memcpy(&w1, code->data() + 8, 4);
        }
        if (isAarch64PrologueWord(w0, w1)) {
          ++prologueHits;
        } else {
          // Detect short leaf virtual methods / getters / destructors (e.g.
          // `ret`, `mov w0, #0; ret`, `adrp; add; str; ret`) common in C++
          // vtables, which never appear at this density in intra-function VM
          // handler tables.
          for (std::size_t off = startOff; off + 4 <= code->size(); off += 4) {
            uint32_t wi = 0;
            std::memcpy(&wi, code->data() + off, 4);
            if (wi == 0xd65f03c0U /* ret */ || wi == 0xd65f0fffU /* retaa */ ||
                wi == 0xd65f0bffU /* retab */) {
              ++shortRetHits;
              break;
            }
          }
        }
      } else if (auto code8 = image.codeView(targets[i], 8)) {
        uint32_t w0 = 0, w1 = 0;
        std::memcpy(&w0, code8->data(), 4);
        std::memcpy(&w1, code8->data() + 4, 4);
        if (isAarch64PrologueWord(w0, w1)) {
          ++prologueHits;
        } else if (w0 == 0xd65f03c0U || w1 == 0xd65f03c0U) {
          ++shortRetHits;
        }
      }
    }
  }
  return symHits == 0 && (prologueHits + shortRetHits) * 3 < sample;
}

[[nodiscard]] bool isExecCodeTarget(const binary::BinaryImage& image,
                                      uint64_t va) {
  if (va == 0 || !image.isExecutable(va)) return false;
  if (image.arch() == Arch::AArch64 && (va & 3ULL) != 0) return false;
  if (const auto* sec = image.sectionAt(va)) {
    if (isIgnoredTableSection(sec->name)) return false;
  }
  return true;
}

[[nodiscard]] std::optional<uint64_t> readUintWidth(
    const binary::BinaryImage& image, uint64_t va, unsigned width) {
  if (width == 0 || width > 8) return std::nullopt;
  std::array<std::byte, 8> buf{};
  if (!image.read(va, std::span<std::byte>(buf).first(width))) {
    return std::nullopt;
  }
  uint64_t v = 0;
  for (unsigned b = 0; b < width; ++b) {
    v |= static_cast<uint64_t>(static_cast<uint8_t>(buf[b])) << (b * 8);
  }
  return v;
}

[[nodiscard]] uint64_t maskEntryBits(uint64_t v, uint32_t bits) noexcept {
  if (bits == 0 || bits >= 64) return v;
  return v & ((uint64_t{1} << bits) - 1);
}

[[nodiscard]] int64_t signExtendEntryBits(uint64_t v, uint32_t bits) noexcept {
  if (bits == 0 || bits >= 64) return static_cast<int64_t>(v);
  const uint32_t shift = 64U - bits;
  return static_cast<int64_t>(v << shift) >> shift;
}

[[nodiscard]] VmTableCandidate finalizeTableCandidate(
    const binary::BinaryImage& image, VmTableCandidate cand,
    std::span<const uint64_t> targets, uint32_t bonusScore) {
  std::set<uint64_t> uniq(targets.begin(), targets.end());
  const uint64_t minT = *uniq.begin();
  const uint64_t maxT = *uniq.rbegin();
  cand.count = targets.size();
  cand.uniqueTargets = uniq.size();
  cand.minTarget = minT;
  cand.maxTarget = maxT;
  if (cand.sectionName.empty()) {
    if (const auto* sec = image.sectionAt(cand.tableVa)) {
      cand.sectionName = sec->name;
    }
  }
  cand.looksIntraFunction =
      targetsLookIntraFunction(image, targets, minT, maxT);
  if (cand.looksIntraFunction && cand.suggestedDispatcherVa == 0) {
    cand.suggestedDispatcherVa = findEnclosingEntry(image, minT);
  }
  cand.score = static_cast<uint32_t>(
      cand.uniqueTargets * (cand.looksIntraFunction ? 3U : 1U) + bonusScore +
      (cand.sectionName == ".data.rel.ro" || cand.sectionName == ".rodata" ? 10U
                                                                           : 0U));
  return cand;
}

}  // namespace

std::vector<uint64_t> decodeVmTableTargets(const binary::BinaryImage& image,
                                           const VmTableCandidate& table,
                                           uint64_t maxEntries) {
  std::vector<uint64_t> out;
  if (table.tableVa == 0 || table.stride == 0 || table.entryBits == 0 ||
      table.entryBits > 64 || (table.entryBits % 8U) != 0) {
    return out;
  }
  const unsigned width = table.entryBits / 8U;
  for (uint64_t idx = 0; idx < maxEntries; ++idx) {
    const uint64_t slotVa = table.tableVa + idx * table.stride;
    const auto raw = readUintWidth(image, slotVa, width);
    if (!raw.has_value()) break;
    if (table.relative && table.anchor == table.tableVa && *raw == 0 &&
        table.entryXor == 0 && table.entryBias == 0) {
      break;
    }
    const uint64_t decoded =
        maskEntryBits((*raw ^ table.entryXor) + table.entryBias, table.entryBits);
    uint64_t targetVa = 0;
    if (table.relative) {
      const int64_t signedVal =
          table.signedOffsets ? signExtendEntryBits(decoded, table.entryBits)
                              : static_cast<int64_t>(decoded);
      const int64_t shifted = signedVal << table.offsetShift;
      targetVa = static_cast<uint64_t>(static_cast<int64_t>(table.anchor) + shifted);
    } else {
      targetVa = decoded << table.offsetShift;
    }
    if (!isExecCodeTarget(image, targetVa)) {
      break;
    }
    out.push_back(targetVa);
  }
  return out;
}

VmDiscoveryResult discoverVmCandidates(const binary::BinaryImage& image,
                                       const VmDiscoverOptions& options) {
  VmDiscoveryResult result;
  const unsigned ptrBytes = image.pointerBytes();
  if (ptrBytes != 4 && ptrBytes != 8) {
    return result;
  }

  struct ScanSpan {
    uint64_t va = 0;
    uint64_t size = 0;
    std::string name;
    bool executable = false;
  };
  std::vector<ScanSpan> dataSpans;
  for (const binary::Section& sec : image.sections()) {
    if (!sec.allocated || !sec.programData || sec.zeroFilled || sec.code ||
        sec.size == 0 || sec.va == ~uint64_t{0}) {
      continue;
    }
    if (isIgnoredTableSection(sec.name)) {
      continue;
    }
    if (!image.isMapped(sec.va)) {
      continue;
    }
    dataSpans.push_back(ScanSpan{sec.va, sec.size, sec.name, false});
  }
  // Fallback for ELF binaries with stripped/wiped section headers (e.g.
  // Android native packers): scan PT_LOAD memory regions directly.
  if (dataSpans.empty()) {
    for (const binary::MemoryRegion& reg : image.memory().regions()) {
      if (reg.fileSize == 0 ||
          !binary::hasPermission(reg.permissions, binary::MemoryPermissions::Read)) {
        continue;
      }
      const bool isExec =
          binary::hasPermission(reg.permissions, binary::MemoryPermissions::Execute);
      dataSpans.push_back(ScanSpan{reg.va, reg.fileSize, reg.name, isExec});
    }
  }
  // Also scan runtime overlay patches that live outside static data spans
  // (e.g. heap-allocated decrypted handler tables from `--emu-init`).
  for (const binary::MemoryOverlayPatch& patch : image.overlayPatches()) {
    if (patch.bytes.size() < options.minTableEntries * 4) continue;
    bool covered = false;
    for (const ScanSpan& sp : dataSpans) {
      if (patch.va >= sp.va &&
          patch.va + patch.bytes.size() <= sp.va + sp.size) {
        covered = true;
        break;
      }
    }
    if (!covered) {
      dataSpans.push_back(
          ScanSpan{patch.va, patch.bytes.size(), "overlay@heap", false});
    }
  }

  // 1. Scan data/rodata spans for pointer & i32-offset runs into executable code.
  for (const ScanSpan& sec : dataSpans) {
    // 64-bit pointer tables
    if (ptrBytes == 8 && sec.size >= options.minTableEntries * 8) {
      uint64_t cur = sec.va;
      const uint64_t end = sec.va + sec.size;
      while (cur + 8 <= end) {
        VmTableCandidate probe;
        probe.tableVa = cur;
        probe.stride = 8;
        probe.entryBits = 64;
        probe.relative = false;
        probe.sectionName = sec.name;
        const std::vector<uint64_t> runTargets = decodeVmTableTargets(
            image, probe,
            std::min<uint64_t>(options.maxTableEntries, (end - cur) / 8));
        if (runTargets.size() >= options.minTableEntries) {
          VmTableCandidate cand =
              finalizeTableCandidate(image, std::move(probe), runTargets, 0);
          if (cand.uniqueTargets >= 4) {
            result.tables.push_back(std::move(cand));
          }
          cur += runTargets.size() * 8ULL;
        } else {
          cur += (runTargets.size() + 1ULL) * 8ULL;
        }
      }
    }

    // Optional 32-bit table-relative signed offset runs (base == tableStartVa).
    // Skip executable PT_LOAD fallback spans to avoid matching machine code /
    // compressed blobs as bogus stride=4 offset tables.
    if (options.scanRelative32 && !sec.executable &&
        sec.size >= options.minTableEntries * 4) {
      uint64_t cur = sec.va;
      const uint64_t end = sec.va + sec.size;
      while (cur + 4 <= end) {
        VmTableCandidate probe;
        probe.tableVa = cur;
        probe.stride = 4;
        probe.entryBits = 32;
        probe.relative = true;
        probe.anchor = cur;
        probe.signedOffsets = true;
        probe.sectionName = sec.name;
        const std::vector<uint64_t> runTargets = decodeVmTableTargets(
            image, probe,
            std::min<uint64_t>(options.maxTableEntries, (end - cur) / 4));
        if (runTargets.size() >= options.minTableEntries) {
          VmTableCandidate cand =
              finalizeTableCandidate(image, std::move(probe), runTargets, 0);
          if (cand.uniqueTargets >= 4) {
            result.tables.push_back(std::move(cand));
          }
          cur += runTargets.size() * 4ULL;
        } else {
          cur += (runTargets.size() + 1ULL) * 4ULL;
        }
      }
    }
  }

  std::sort(result.tables.begin(), result.tables.end(),
            [](const VmTableCandidate& a, const VmTableCandidate& b) {
              if (a.score != b.score) return a.score > b.score;
              return a.count > b.count;
            });

  // 2. Collect dispatcher candidates from high-score intra-function tables AND
  //    dense indirect-branch windows in executable code.
  std::unordered_set<uint64_t> seenDispatchers;
  for (const VmTableCandidate& tbl : result.tables) {
    if (tbl.looksIntraFunction && tbl.suggestedDispatcherVa != 0 &&
        seenDispatchers.insert(tbl.suggestedDispatcherVa).second) {
      VmDispatcherCandidate dc;
      dc.va = tbl.suggestedDispatcherVa;
      dc.windowEnd = tbl.maxTarget;
      if (const auto* s = image.symbolAt(dc.va)) {
        dc.symbolName = s->name;
      }
      dc.associatedTableVa = tbl.tableVa;
      dc.associatedTableCount = tbl.count;
      // An intra-function jump table with many unique handlers is a much
      // stronger VM signal than raw indirect-branch density (which OLLVM-CFF
      // inflates across large non-VM functions).
      const uint32_t tableTierBonus =
          tbl.uniqueTargets >= 32 ? 400U : (tbl.uniqueTargets >= 16 ? 200U : 50U);
      dc.score = tbl.score * 2U + tableTierBonus;
      result.dispatchers.push_back(std::move(dc));
    }
  }

  if (image.arch() == Arch::AArch64) {
    std::vector<ScanSpan> codeSpans;
    for (const binary::Section& sec : image.sections()) {
      if (!sec.allocated || !sec.code || sec.zeroFilled || sec.size == 0 ||
          sec.va == ~uint64_t{0}) {
        continue;
      }
      if (isIgnoredTableSection(sec.name) || !image.isMapped(sec.va)) continue;
      codeSpans.push_back(ScanSpan{sec.va, sec.size, sec.name});
    }
    if (codeSpans.empty()) {
      for (const binary::MemoryRegion& reg : image.memory().regions()) {
        if (reg.fileSize == 0 ||
            !binary::hasPermission(reg.permissions,
                                   binary::MemoryPermissions::Execute)) {
          continue;
        }
        codeSpans.push_back(ScanSpan{reg.va, reg.fileSize, reg.name});
      }
    }
    for (const ScanSpan& sec : codeSpans) {
      auto view = image.codeView(sec.va, sec.size);
      if (!view) continue;
      const auto* raw = reinterpret_cast<const uint8_t*>(view->data());
      constexpr uint64_t kWindowBytes = 0x4000;
      for (uint64_t off = 0; off + 64 <= sec.size; off += kWindowBytes) {
        const uint64_t wEnd = std::min<uint64_t>(sec.size, off + kWindowBytes);
        uint32_t brCount = 0;
        for (uint64_t p = off; p + 4 <= wEnd; p += 4) {
          uint32_t w = 0;
          std::memcpy(&w, raw + p, 4);
          // AArch64 `br xN`: bits [31:10]=0b1101011000011111000000, [4:0]=0
          if ((w & 0xfffffc1fU) == 0xd61f0000U) {
            ++brCount;
            // Detect Clang/LLVM AArch64 compact switch tables:
            //   adr/adrp+add xTable, #tableVa
            //   ldrh/ldrb    wOff, [xTable, xIdx, lsl #1/#0]
            //   adr/adrp+add xAnchor, #anchorVa
            //   add          xTarget, xAnchor, xOff, lsl #2
            //   br           xTarget
            const uint32_t targetReg = (w >> 5) & 0x1fU;
            const uint64_t brVa = sec.va + p;
            const uint64_t lookStart = p >= 64 ? p - 64 : 0;
            std::optional<uint32_t> anchorReg, offReg, tableReg;
            uint32_t entryBits = 0, stride = 0, offsetShift = 0;
            std::optional<uint64_t> anchorVa, tableVa, cmpBound;
            auto decodeAdr = [](uint32_t insn, uint64_t pc) -> uint64_t {
              const uint32_t immlo = (insn >> 29) & 0x3U;
              const uint32_t immhi = (insn >> 5) & 0x7ffffU;
              int64_t imm = static_cast<int64_t>((immhi << 2) | immlo);
              if (imm & (1LL << 20)) imm -= (1LL << 21);
              if ((insn & 0x80000000U) != 0) {
                return static_cast<uint64_t>(static_cast<int64_t>(pc & ~0xfffULL) + (imm << 12));
              }
              return static_cast<uint64_t>(static_cast<int64_t>(pc) + imm);
            };
            // Track adrp+add pairs for registers in the window.
            std::array<std::optional<uint64_t>, 32> regAddr{};
            for (uint64_t q = lookStart; q < p; q += 4) {
              uint32_t wi = 0;
              std::memcpy(&wi, raw + q, 4);
              const uint64_t qva = sec.va + q;
              const uint32_t rd = wi & 0x1fU;
              if ((wi & 0x1f000000U) == 0x10000000U) {
                // ADR / ADRP
                regAddr[rd] = decodeAdr(wi, qva);
              } else if ((wi & 0xff800000U) == 0x91000000U) {
                // ADD Xd, Xn, #imm12 (optional lsl #12)
                const uint32_t rn = (wi >> 5) & 0x1fU;
                if (regAddr[rn].has_value()) {
                  uint64_t imm12 = (wi >> 10) & 0xfffU;
                  if (((wi >> 22) & 1U) != 0) imm12 <<= 12;
                  regAddr[rd] = *regAddr[rn] + imm12;
                }
              } else if ((wi & 0x7f800000U) == 0x71000000U && rd == 31) {
                // CMP Wn/Xn, #imm12
                uint64_t imm12 = (wi >> 10) & 0xfffU;
                if (((wi >> 22) & 1U) != 0) imm12 <<= 12;
                if (imm12 >= options.minTableEntries - 1 && imm12 <= options.maxTableEntries) {
                  cmpBound = imm12 + 1;
                }
              } else if ((wi & 0xffe0fc00U) == 0x78607800U) {
                // LDRH Wt, [Xn, Xm, lsl #1]
                offReg = rd;
                tableReg = (wi >> 5) & 0x1fU;
                entryBits = 16;
                stride = 2;
                if (regAddr[*tableReg].has_value()) tableVa = *regAddr[*tableReg];
              } else if ((wi & 0xffe0fc00U) == 0x38606800U) {
                // LDRB Wt, [Xn, Xm]
                offReg = rd;
                tableReg = (wi >> 5) & 0x1fU;
                entryBits = 8;
                stride = 1;
                if (regAddr[*tableReg].has_value()) tableVa = *regAddr[*tableReg];
              } else if ((wi & 0xff200000U) == 0x8b000000U && rd == targetReg) {
                // ADD Xtarget, Xn, Xm, lsl #sh
                const uint32_t rn = (wi >> 5) & 0x1fU;
                const uint32_t rm = (wi >> 16) & 0x1fU;
                const uint32_t sh = (wi >> 10) & 0x3fU;
                if (offReg.has_value() && rm == *offReg && sh <= 4) {
                  anchorReg = rn;
                  offsetShift = sh;
                  if (regAddr[rn].has_value()) anchorVa = *regAddr[rn];
                }
              }
            }
            if (tableVa.has_value() && anchorVa.has_value() && entryBits != 0 &&
                stride != 0 && image.isMapped(*tableVa)) {
              VmTableCandidate probe;
              probe.tableVa = *tableVa;
              probe.stride = stride;
              probe.entryBits = entryBits;
              probe.relative = true;
              probe.anchor = *anchorVa;
              probe.signedOffsets = false;
              probe.offsetShift = offsetShift;
              probe.suggestedDispatcherVa = findEnclosingEntry(image, brVa);
              const uint64_t limit = cmpBound.has_value()
                                         ? *cmpBound
                                         : std::min<uint64_t>(options.maxTableEntries, 512ULL);
              const std::vector<uint64_t> runTargets =
                  decodeVmTableTargets(image, probe, limit);
              if (runTargets.size() >= options.minTableEntries) {
                VmTableCandidate cand =
                    finalizeTableCandidate(image, std::move(probe), runTargets, 30);
                if (cand.uniqueTargets >= 4) {
                  const bool dup = std::any_of(
                      result.tables.begin(), result.tables.end(),
                      [&](const VmTableCandidate& t) {
                        return t.tableVa == cand.tableVa && t.stride == cand.stride;
                      });
                  if (!dup) {
                    if (cand.looksIntraFunction && cand.suggestedDispatcherVa != 0 &&
                        seenDispatchers.insert(cand.suggestedDispatcherVa).second) {
                      VmDispatcherCandidate dc;
                      dc.va = cand.suggestedDispatcherVa;
                      dc.windowEnd = cand.maxTarget;
                      if (const auto* s = image.symbolAt(dc.va)) {
                        dc.symbolName = s->name;
                      }
                      dc.associatedTableVa = cand.tableVa;
                      dc.associatedTableCount = cand.count;
                      const uint32_t bonus = cand.uniqueTargets >= 32 ? 400U : 200U;
                      dc.score = cand.score * 2U + bonus;
                      result.dispatchers.push_back(std::move(dc));
                    }
                    result.tables.push_back(std::move(cand));
                  }
                }
              }
            }
          }
        }
        if (brCount >= 64) {
          const uint64_t anchor = findEnclosingEntry(image, sec.va + off);
          const uint64_t candVa = anchor != 0 ? anchor : (sec.va + off);
          if (seenDispatchers.insert(candVa).second) {
            VmDispatcherCandidate dc;
            dc.va = candVa;
            dc.windowEnd = sec.va + wEnd;
            if (const auto* s = image.symbolAt(candVa)) {
              dc.symbolName = s->name;
            }
            dc.indirectBranches = brCount;
            dc.score = std::min<uint32_t>(brCount, 240U);
            result.dispatchers.push_back(std::move(dc));
          } else {
            for (auto& existing : result.dispatchers) {
              if (existing.va == candVa) {
                existing.indirectBranches =
                    std::max(existing.indirectBranches, brCount);
                // Cap raw br-density bonus so huge OLLVM functions without a
                // handler table cannot outrank real jump-table VM dispatchers.
                const uint32_t baseTableScore =
                    existing.associatedTableVa.has_value()
                        ? (existing.score - std::min<uint32_t>(existing.indirectBranches, 240U))
                        : 0U;
                const uint32_t cappedBr =
                    std::min<uint32_t>(existing.indirectBranches, 240U);
                if (!existing.associatedTableVa.has_value()) {
                  existing.score = std::min<uint32_t>(existing.score + brCount / 4U, 320U);
                } else {
                  existing.score = std::max(existing.score, baseTableScore + cappedBr);
                }
                break;
              }
            }
          }
        }
      }
    }
  }

  std::sort(result.tables.begin(), result.tables.end(),
            [](const VmTableCandidate& a, const VmTableCandidate& b) {
              if (a.score != b.score) return a.score > b.score;
              return a.count > b.count;
            });
  std::sort(result.dispatchers.begin(), result.dispatchers.end(),
            [](const VmDispatcherCandidate& a, const VmDispatcherCandidate& b) {
              return a.score > b.score;
            });

  if (result.tables.size() > options.maxResults) {
    result.tables.resize(options.maxResults);
  }
  if (result.dispatchers.size() > options.maxResults) {
    result.dispatchers.resize(options.maxResults);
  }
  return result;
}

std::vector<VmTableCandidate> discoverEncodedTablesFromIL(
    const il::Function& fn, const binary::BinaryImage& image,
    std::size_t minEntries, std::size_t maxEntries) {
  std::vector<VmTableCandidate> out;
  std::unordered_set<uint64_t> seenTableVas;
  const uint64_t fnEntryVa =
      (fn.entryBlock().valid() && fn.hasBlock(fn.entryBlock()))
          ? fn.block(fn.entryBlock()).va
          : 0;

  // Constant resolver tracing uniform Phi inputs and local register writes.
  ConstantResolver resolver = [&](il::ExprId expr) -> std::optional<uint64_t> {
    std::unordered_set<uint32_t> vis;
    auto rec = [&](auto&& self, il::ExprId cur, unsigned depth)
        -> std::optional<uint64_t> {
      if (!cur.valid() || !fn.hasExpr(cur) || depth > 8) return std::nullopt;
      uint64_t c = 0;
      if (fn.asConstant(cur, c)) return c;
      const il::Expr& e = fn.expr(cur);
      if ((e.op == il::ExprOp::ZExt || e.op == il::ExprOp::Bitcast) &&
          e.operandCount == 1) {
        return self(self, e.operands[0], depth + 1);
      }
      if ((e.op == il::ExprOp::Add || e.op == il::ExprOp::Sub) &&
          e.operandCount == 2) {
        if (fn.asConstant(e.operands[1], c)) {
          if (const auto base = self(self, e.operands[0], depth + 1)) {
            return (e.op == il::ExprOp::Add) ? (*base + c) : (*base - c);
          }
        }
      }
      if (e.op == il::ExprOp::Value) {
        const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
        if (!vis.insert(vid.index()).second) return std::nullopt;
        if (fn.hasValue(vid) && fn.hasOp(fn.value(vid).definition)) {
          const il::Op& def = fn.op(fn.value(vid).definition);
          if (def.code == il::OpCode::Phi) {
            std::optional<uint64_t> common;
            for (const il::ExprId opnd : fn.operands(def)) {
              const auto v = self(self, opnd, depth + 1);
              if (!v.has_value()) return std::nullopt;
              if (!common.has_value()) common = *v;
              else if (*common != *v) return std::nullopt;
            }
            return common;
          }
        }
      }
      return std::nullopt;
    };
    return rec(rec, expr, 0);
  };

  for (const il::BlockId bid : fn.blockHandles()) {
    const il::Block& b = fn.block(bid);
    if (b.empty()) continue;
    const il::Op& term = fn.op(b.terminator());
    if (term.code != il::OpCode::IndirectBranch || fn.operands(term).empty()) {
      continue;
    }
    const auto jt = matchJumpTable(fn, fn.operands(term)[0], resolver);
    if (!jt.has_value() || jt->base == 0) {
      continue;
    }
    const binary::Section* sec = image.sectionAt(jt->base);
    if (sec == nullptr || isIgnoredTableSection(sec->name)) {
      continue;
    }

    VmTableCandidate probe;
    probe.tableVa = jt->base;
    probe.stride = jt->stride > 0 ? jt->stride : std::max(1U, jt->entryBits / 8U);
    probe.entryBits = jt->entryBits;
    probe.relative = jt->relative;
    probe.anchor = jt->anchor;
    probe.entryXor = jt->entryXor;
    probe.entryBias = jt->entryBias;
    probe.offsetShift = jt->offsetShift;
    probe.signedOffsets = jt->signedOffsets;
    probe.fromDataFlow = true;
    probe.suggestedDispatcherVa = fnEntryVa;
    probe.sectionName = sec->name;

    const std::vector<uint64_t> decoded =
        decodeVmTableTargets(image, probe, maxEntries);
    if (decoded.size() >= minEntries && seenTableVas.insert(probe.tableVa).second) {
      out.push_back(finalizeTableCandidate(image, std::move(probe), decoded, 25U));
    }
  }

  std::sort(out.begin(), out.end(),
            [](const VmTableCandidate& a, const VmTableCandidate& b) {
              return a.score > b.score;
            });
  return out;
}

}  // namespace xdec::analysis
