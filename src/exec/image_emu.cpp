#include "xdec/exec/image_emu.h"

#include <algorithm>
#include <format>

namespace xdec::exec {

Result<InitEmulationResult> emulateInitToOverlay(
    const binary::BinaryImage& image, const spec::SpecEngine& engine,
    const InitEmulationOptions& options) {
  if (!image.isExecutable(options.entryVa)) {
    return err(DiagCode::UnmappedAddress,
               std::format("init entry 0x{:x} is not in an executable region",
                           options.entryVa));
  }

  XDEC_TRY(auto emu, createEmulator(options.backendName, engine));
  XDEC_TRY_VOID(emu->seedImage(image));

  // Map a temporary stack far away from the image and ensure it does not collide.
  uint64_t stackTop = options.stackTop;
  const uint64_t stackSize =
      options.stackSize == 0 ? 0x100000ULL : options.stackSize;
  if (image.memory().highestAddress() + stackSize + 0x10000ULL >= stackTop) {
    stackTop = ((image.memory().highestAddress() + stackSize + 0x100000ULL) &
                ~0xfffULL);
  }
  const uint64_t stackBase = stackTop - stackSize;
  XDEC_TRY_VOID(emu->map(stackBase, stackSize,
                         MemoryPermission::Read | MemoryPermission::Write));

  // Return sentinel address: when the init function returns via RET, PC jumps
  // here (or SessionStop::Returned fires directly on XdecEmulator).
  constexpr uint64_t kReturnSentinel = 0xdeadbeef0000ULL;
  XDEC_TRY_VOID(emu->writeReg("sp", stackTop - 0x100));
  XDEC_TRY_VOID(emu->writeReg("x30", kReturnSentinel));
  XDEC_TRY_VOID(emu->writeReg("x29", stackTop - 0x100));

  for (const auto& [regName, val] : options.initialRegisters) {
    XDEC_TRY_VOID(emu->writeReg(regName, val));
  }

  emu->clearDirty();
  emu->setPc(options.entryVa);

  EmulatorRunConfig runCfg;
  runCfg.maxInstructions = options.maxInstructions;
  runCfg.stopAddresses.insert(kReturnSentinel);
  runCfg.stopOnCall = options.stopOnCall;
  runCfg.followInImageCalls = options.followInImageCalls;
  runCfg.enableLibcStubs = true;
  runCfg.sharedBlockCache = options.sharedBlockCache;

  InitEmulationResult out;
  out.run = emu->run(runCfg);

  // Extract dirty ranges that fall inside the original BinaryImage's mapped
  // regions OR the synthetic init-time heap (for `malloc`-allocated decrypted
  // tables), while ignoring temporary stack writes.
  constexpr uint64_t kHeapEnd = kSyntheticHeapBase + kSyntheticHeapSize;
  for (const MemoryRange& dirty : out.run.dirtyRanges) {
    if (dirty.size == 0) continue;
    uint64_t cur = dirty.address;
    const uint64_t end = dirty.address + dirty.size;
    while (cur < end) {
      uint64_t segLimit = 0;
      if (const binary::MemoryRegion* region = image.memory().regionAt(cur);
          region != nullptr) {
        segLimit = region->endVa();
      } else if (cur >= kSyntheticHeapBase && cur < kHeapEnd) {
        segLimit = kHeapEnd;
      } else {
        // Advance to the next page or end.
        const uint64_t nextPage = (cur + 0x1000ULL) & ~0xfffULL;
        cur = std::min(end, nextPage > cur ? nextPage : end);
        continue;
      }
      const uint64_t segEnd = std::min(end, segLimit);
      const uint64_t segSize = segEnd - cur;
      if (segSize > 0) {
        binary::MemoryOverlayPatch patch;
        patch.va = cur;
        patch.markImmutable = options.markPatchedImmutable;
        patch.bytes.resize(static_cast<std::size_t>(segSize));
        if (auto r = emu->readMem(cur, patch.bytes); r) {
          out.patchedBytes += segSize;
          out.patches.push_back(std::move(patch));
        }
      }
      cur = segEnd;
    }
  }

  return out;
}

std::vector<uint64_t> collectInitArrayEntries(
    const binary::BinaryImage& image) {
  std::vector<uint64_t> entries;
  const unsigned ptrBytes = image.pointerBytes();
  if (ptrBytes != 4 && ptrBytes != 8) return entries;

  auto appendUnique = [&](uint64_t va) {
    if (va != 0 && va != ~uint64_t{0} && image.isExecutable(va) &&
        std::find(entries.begin(), entries.end(), va) == entries.end()) {
      entries.push_back(va);
    }
  };

  auto readArrayRange = [&](uint64_t baseVa, uint64_t byteSize) {
    if (byteSize < ptrBytes || byteSize > 0x100000ULL) return;
    for (uint64_t off = 0; off + ptrBytes <= byteSize; off += ptrBytes) {
      auto ptr = image.readUnsigned(baseVa + off, ptrBytes);
      if (!ptr) continue;
      appendUnique(*ptr);
    }
  };

  // 1. Section-header lookup (`.init_array` on ELF, `__mod_init_func` on Mach-O).
  const binary::Section* sec = image.sectionNamed(".init_array");
  if (sec == nullptr) {
    sec = image.sectionNamed("__mod_init_func");
  }
  if (sec != nullptr && sec->va != ~uint64_t{0} && sec->size >= ptrBytes &&
      image.isMapped(sec->va)) {
    readArrayRange(sec->va, sec->size);
  }

  // 2. ELF PT_DYNAMIC fallback for binaries with stripped/wiped section headers
  //    (reads DT_INIT=12, DT_INIT_ARRAY=25, DT_INIT_ARRAYSZ=27 directly from
  //    the mapped ELF header + program headers).
  if (entries.empty() && image.format() == binary::BinaryFormat::Elf &&
      ptrBytes == 8) {
    // Locate mapped ELF header (lowest readable region with `\x7fELF`).
    uint64_t elfBase = ~uint64_t{0};
    for (const binary::MemoryRegion& reg : image.memory().regions()) {
      if (reg.fileOffset == 0 && reg.fileSize >= 64) {
        std::byte magic[4]{};
        if (image.read(reg.va, magic) && magic[0] == std::byte{0x7f} &&
            magic[1] == std::byte{'E'} && magic[2] == std::byte{'L'} &&
            magic[3] == std::byte{'F'}) {
          elfBase = reg.va;
          break;
        }
      }
    }
    if (elfBase != ~uint64_t{0}) {
      auto phoff = image.readUnsigned(elfBase + 32, 8);
      auto phent = image.readUnsigned(elfBase + 54, 2);
      auto phnum = image.readUnsigned(elfBase + 56, 2);
      if (phoff && phent && phnum && *phent >= 56 && *phnum <= 128) {
        uint64_t dynVa = 0;
        uint64_t dynSz = 0;
        for (uint64_t i = 0; i < *phnum; ++i) {
          const uint64_t ph = elfBase + *phoff + i * *phent;
          auto pType = image.readUnsigned(ph, 4);
          if (pType && *pType == 2 /* PT_DYNAMIC */) {
            auto pVaddr = image.readUnsigned(ph + 16, 8);
            auto pMemsz = image.readUnsigned(ph + 40, 8);
            if (pVaddr && pMemsz) {
              dynVa = *pVaddr;
              dynSz = *pMemsz;
            }
            break;
          }
        }
        if (dynVa != 0 && dynSz >= 16 && dynSz <= 0x100000ULL) {
          uint64_t dtInit = 0;
          uint64_t dtInitArr = 0;
          uint64_t dtInitArrSz = 0;
          for (uint64_t off = 0; off + 16 <= dynSz; off += 16) {
            auto tag = image.readUnsigned(dynVa + off, 8);
            auto val = image.readUnsigned(dynVa + off + 8, 8);
            if (!tag || !val || *tag == 0 /* DT_NULL */) break;
            if (*tag == 12 /* DT_INIT */) dtInit = *val;
            else if (*tag == 25 /* DT_INIT_ARRAY */) dtInitArr = *val;
            else if (*tag == 27 /* DT_INIT_ARRAYSZ */) dtInitArrSz = *val;
          }
          if (dtInit != 0) appendUnique(dtInit);
          if (dtInitArr != 0 && dtInitArrSz >= 8) {
            readArrayRange(dtInitArr, dtInitArrSz);
          }
        }
      }
    }
  }
  return entries;
}

}  // namespace xdec::exec
