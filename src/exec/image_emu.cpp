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

  // Extract only dirty ranges that fall inside the original BinaryImage's
  // mapped regions (ignoring stack writes and scratch allocations).
  for (const MemoryRange& dirty : out.run.dirtyRanges) {
    if (dirty.size == 0) continue;
    uint64_t cur = dirty.address;
    const uint64_t end = dirty.address + dirty.size;
    while (cur < end) {
      const binary::MemoryRegion* region = image.memory().regionAt(cur);
      if (region == nullptr) {
        // Advance to the next page or end.
        const uint64_t nextPage = (cur + 0x1000ULL) & ~0xfffULL;
        cur = std::min(end, nextPage > cur ? nextPage : end);
        continue;
      }
      const uint64_t segEnd = std::min(end, region->endVa());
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

  const binary::Section* sec = image.sectionNamed(".init_array");
  if (sec == nullptr) {
    sec = image.sectionNamed("__mod_init_func");
  }
  if (sec == nullptr || sec->size < ptrBytes) return entries;

  for (uint64_t off = 0; off + ptrBytes <= sec->size; off += ptrBytes) {
    auto ptr = image.readUnsigned(sec->va + off, ptrBytes);
    if (!ptr) continue;
    const uint64_t va = *ptr;
    if (va != 0 && va != ~uint64_t{0} && image.isExecutable(va)) {
      entries.push_back(va);
    }
  }
  return entries;
}

}  // namespace xdec::exec
