// Optional Unicorn Engine emulator backend plugin for xdec.
//
// Built only when -DXDEC_ENABLE_UNICORN=ON and libunicorn is found on the host.
// Loaded lazily when `--emu-backend unicorn` is requested, keeping xdec Core
// completely free of third-party runtime dependencies.

#include <unicorn/unicorn.h>

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <format>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "xdec/exec/emulator.h"

#ifdef _WIN32
#define XDEC_EMU_EXPORT __declspec(dllexport)
#else
#define XDEC_EMU_EXPORT __attribute__((visibility("default")))
#endif

namespace {

using namespace xdec;
using namespace xdec::exec;

uint32_t toUcProt(MemoryPermission p) noexcept {
  uint32_t prot = UC_PROT_NONE;
  if (hasPermission(p, MemoryPermission::Read)) prot |= UC_PROT_READ;
  if (hasPermission(p, MemoryPermission::Write)) prot |= UC_PROT_WRITE;
  if (hasPermission(p, MemoryPermission::Execute)) prot |= UC_PROT_EXEC;
  return prot;
}

std::optional<std::pair<int, bool>> mapArm64Register(std::string_view name) {
  std::string lower;
  lower.reserve(name.size());
  for (char c : name) {
    lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(c))));
  }
  if (lower == "sp") return std::pair{UC_ARM64_REG_SP, false};
  if (lower == "pc") return std::pair{UC_ARM64_REG_PC, false};
  if (lower == "lr") return std::pair{UC_ARM64_REG_LR, false};
  if (lower == "fp") return std::pair{UC_ARM64_REG_FP, false};
  if (lower == "xzr") return std::pair{UC_ARM64_REG_XZR, false};
  if (lower == "wzr") return std::pair{UC_ARM64_REG_WZR, true};
  if (lower == "nzcv") return std::pair{UC_ARM64_REG_NZCV, false};
  if (lower == "tpidr_el0") return std::pair{UC_ARM64_REG_TPIDR_EL0, false};

  if (lower.size() >= 2 && (lower[0] == 'x' || lower[0] == 'w' || lower[0] == 'd')) {
    const bool is32 = lower[0] == 'w';
    const bool isFp = lower[0] == 'd';
    int idx = 0;
    for (std::size_t i = 1; i < lower.size(); ++i) {
      if (!std::isdigit(static_cast<unsigned char>(lower[i]))) return std::nullopt;
      idx = idx * 10 + (lower[i] - '0');
    }
    if (isFp) {
      if (idx >= 0 && idx <= 31) return std::pair{UC_ARM64_REG_D0 + idx, false};
      return std::nullopt;
    }
    if (idx >= 0 && idx <= 28) {
      return std::pair{(is32 ? UC_ARM64_REG_W0 : UC_ARM64_REG_X0) + idx, is32};
    }
    if (idx == 29) return std::pair{is32 ? UC_ARM64_REG_W29 : UC_ARM64_REG_X29, is32};
    if (idx == 30) return std::pair{is32 ? UC_ARM64_REG_W30 : UC_ARM64_REG_X30, is32};
  }
  return std::nullopt;
}

bool isArm64CallInsn(uint32_t word) noexcept {
  // BL imm26: 1001 01xx ...
  if ((word & 0xfc000000u) == 0x94000000u) return true;
  // BLR Xn: 1101 0110 0011 1111 0000 00xx xxx0 0000
  if ((word & 0xfffffc1fu) == 0xd63f0000u) return true;
  return false;
}

std::optional<uint64_t> decodeArm64CallTarget(uc_engine* uc, uint64_t pc,
                                              uint32_t word) noexcept {
  if ((word & 0xfc000000u) == 0x94000000u) {
    int64_t imm26 = static_cast<int64_t>(word & 0x03ffffffu);
    if (imm26 & (1LL << 25)) imm26 -= (1LL << 26);
    return static_cast<uint64_t>(static_cast<int64_t>(pc) + (imm26 << 2));
  }
  if ((word & 0xfffffc1fu) == 0xd63f0000u) {
    const uint32_t rn = (word >> 5) & 0x1fu;
    if (rn == 31) return std::nullopt;
    int regId = (rn <= 28) ? (UC_ARM64_REG_X0 + static_cast<int>(rn))
                           : (rn == 29 ? UC_ARM64_REG_X29 : UC_ARM64_REG_X30);
    uint64_t val = 0;
    if (uc_reg_read(uc, regId, &val) == UC_ERR_OK) return val;
  }
  return std::nullopt;
}

std::string_view resolveImportName(const binary::BinaryImage& image,
                                   uint64_t target) {
  if (auto imp = image.importNameAt(target); imp) return *imp;
  if (const auto* sym = image.symbolAt(target); sym != nullptr && !sym->name.empty()) {
    return sym->name;
  }
  if (image.arch() == Arch::AArch64 && image.isExecutable(target)) {
    std::byte buf[16]{};
    if (image.read(target, buf)) {
      auto rd32 = [&](std::size_t off) -> uint32_t {
        return static_cast<uint32_t>(std::to_integer<uint8_t>(buf[off])) |
               (static_cast<uint32_t>(std::to_integer<uint8_t>(buf[off + 1])) << 8) |
               (static_cast<uint32_t>(std::to_integer<uint8_t>(buf[off + 2])) << 16) |
               (static_cast<uint32_t>(std::to_integer<uint8_t>(buf[off + 3])) << 24);
      };
      std::size_t off = 0;
      uint32_t w0 = rd32(0);
      if (w0 == 0xd503245fu) {
        off = 4;
        w0 = rd32(4);
      }
      const uint32_t w1 = rd32(off + 4);
      if ((w0 & 0x9f000000u) == 0x90000000u &&
          (w1 & 0xffc00000u) == 0xf9400000u &&
          (w0 & 0x1fu) == ((w1 >> 5) & 0x1fu)) {
        const uint32_t immlo = (w0 >> 29) & 0x3u;
        const uint32_t immhi = (w0 >> 5) & 0x7ffffu;
        int64_t imm21 = static_cast<int64_t>((immhi << 2) | immlo);
        if (imm21 & (1LL << 20)) imm21 -= (1LL << 21);
        const uint64_t adrpPc = (target + off) & ~0xfffULL;
        const uint64_t page = static_cast<uint64_t>(
            static_cast<int64_t>(adrpPc) + (imm21 << 12));
        const uint64_t ldrOff = static_cast<uint64_t>((w1 >> 10) & 0xfffu) * 8ULL;
        if (auto imp = image.importNameAt(page + ldrOff); imp) return *imp;
      }
    }
  }
  return {};
}

class UnicornEmulator final : public IEmulator {
 public:
  UnicornEmulator() = default;

  ~UnicornEmulator() override {
    if (uc_ != nullptr) {
      uc_close(uc_);
      uc_ = nullptr;
    }
  }

  Result<void> initArm64() {
    uc_err errCode = uc_open(UC_ARCH_ARM64, UC_MODE_ARM, &uc_);
    if (errCode != UC_ERR_OK) {
      return err(DiagCode::UnsupportedArch,
                 std::format("uc_open(ARM64) failed: {}", uc_strerror(errCode)));
    }
    // Enable AArch64 FP/ASIMD (NEON) instructions by setting CPACR_EL1.FPEN = 0b11.
    uint64_t cpacr = 0;
    if (uc_reg_read(uc_, UC_ARM64_REG_CPACR_EL1, &cpacr) == UC_ERR_OK) {
      cpacr |= (3ULL << 20);
      uc_reg_write(uc_, UC_ARM64_REG_CPACR_EL1, &cpacr);
    }
    // Provide a synthetic TLS page for Android/Linux AArch64 stack-canary prologues
    // (`mrs xN, tpidr_el0; ldr xN, [xN, #0x28]`).
    constexpr uint64_t kSyntheticTlsBase = 0x7ffd00000000ULL;
    if (map(kSyntheticTlsBase, 0x1000,
            MemoryPermission::Read | MemoryPermission::Write)) {
      static constexpr std::byte kCanary[8] = {
          std::byte{0x44}, std::byte{0x33}, std::byte{0x22}, std::byte{0x11},
          std::byte{0xcc}, std::byte{0xaa}, std::byte{0x55}, std::byte{0x00},
      };
      (void)writeMem(kSyntheticTlsBase + 0x28, kCanary);
      uint64_t tls = kSyntheticTlsBase;
      uc_reg_write(uc_, UC_ARM64_REG_TPIDR_EL0, &tls);
    }
    return ok();
  }

  std::string_view backendName() const noexcept override { return "unicorn"; }

  Result<void> map(uint64_t address, uint64_t size,
                   MemoryPermission permissions) override {
    if (size == 0) return ok();
    constexpr uint64_t kPage = 0x1000;
    const uint64_t alignedStart = address & ~(kPage - 1);
    const uint64_t alignedEnd = (address + size + kPage - 1) & ~(kPage - 1);
    const uint32_t prot = toUcProt(permissions);

    // Coalesce contiguous unmapped runs into single uc_mem_map calls (avoiding
    // thousands of per-page QEMU MemoryRegion rebuilds on large binaries).
    uint64_t cur = alignedStart;
    while (cur < alignedEnd) {
      while (cur < alignedEnd && mappedPages_.contains(cur)) {
        cur += kPage;
      }
      if (cur >= alignedEnd) break;
      const uint64_t runStart = cur;
      while (cur < alignedEnd && !mappedPages_.contains(cur)) {
        cur += kPage;
      }
      const uint64_t runSize = cur - runStart;
      uc_err e = uc_mem_map(uc_, runStart, static_cast<std::size_t>(runSize), prot);
      if (e != UC_ERR_OK) {
        return err(DiagCode::IoError,
                   std::format("uc_mem_map(0x{:x}, 0x{:x}) failed: {}", runStart,
                               runSize, uc_strerror(e)));
      }
      for (uint64_t p = runStart; p < cur; p += kPage) {
        mappedPages_.insert(p);
      }
    }
    return ok();
  }

  Result<void> protect(uint64_t address, uint64_t size,
                       MemoryPermission permissions) override {
    if (size == 0) return ok();
    constexpr uint64_t kPage = 0x1000;
    const uint64_t alignedStart = address & ~(kPage - 1);
    const uint64_t alignedEnd = (address + size + kPage - 1) & ~(kPage - 1);
    uc_err e = uc_mem_protect(uc_, alignedStart, alignedEnd - alignedStart,
                              toUcProt(permissions));
    if (e != UC_ERR_OK) {
      return err(DiagCode::IoError,
                 std::format("uc_mem_protect failed: {}", uc_strerror(e)));
    }
    return ok();
  }

  Result<void> seedImage(const binary::BinaryImage& image) override {
    seededImage_ = &image;
    heapCursor_ = kSyntheticHeapBase;
    for (const binary::MemoryRegion& region : image.memory().regions()) {
      MemoryPermission perms = MemoryPermission::None;
      if (binary::hasPermission(region.permissions, binary::MemoryPermissions::Read)) {
        perms = perms | MemoryPermission::Read;
      }
      if (binary::hasPermission(region.permissions, binary::MemoryPermissions::Write)) {
        perms = perms | MemoryPermission::Write;
      }
      if (binary::hasPermission(region.permissions, binary::MemoryPermissions::Execute)) {
        perms = perms | MemoryPermission::Execute;
      }
      XDEC_TRY_VOID(map(region.va, region.size, perms));
      std::vector<std::byte> buf(static_cast<std::size_t>(region.size));
      XDEC_TRY_VOID(image.read(region.va, buf));
      uc_err e = uc_mem_write(uc_, region.va, buf.data(), buf.size());
      if (e != UC_ERR_OK) {
        return err(DiagCode::IoError,
                   std::format("uc_mem_write(0x{:x}) failed: {}", region.va,
                               uc_strerror(e)));
      }
    }
    const uint64_t heapEnd = kSyntheticHeapBase + kSyntheticHeapSize;
    for (const binary::MemoryOverlayPatch& patch : image.overlayPatches()) {
      if (patch.bytes.empty() || image.memory().isMapped(patch.va)) continue;
      XDEC_TRY_VOID(map(patch.va, patch.bytes.size(),
                        MemoryPermission::Read | MemoryPermission::Write));
      uc_err e = uc_mem_write(uc_, patch.va, patch.bytes.data(), patch.bytes.size());
      if (e != UC_ERR_OK) {
        return err(DiagCode::IoError,
                   std::format("uc_mem_write(0x{:x}) failed: {}", patch.va,
                               uc_strerror(e)));
      }
      const uint64_t pEnd = patch.va + patch.bytes.size();
      if (patch.va >= kSyntheticHeapBase && pEnd <= heapEnd && pEnd > heapCursor_) {
        heapCursor_ = (pEnd + 15ULL) & ~15ULL;
      }
    }
    clearDirty();
    return ok();
  }

  Result<void> readMem(uint64_t address,
                       std::span<std::byte> out) const override {
    if (out.empty()) return ok();
    uc_err e = uc_mem_read(uc_, address, out.data(), out.size());
    if (e != UC_ERR_OK) {
      return err(DiagCode::UnmappedAddress,
                 std::format("uc_mem_read(0x{:x}) failed: {}", address,
                             uc_strerror(e)));
    }
    return ok();
  }

  Result<void> writeMem(uint64_t address,
                        std::span<const std::byte> bytes) override {
    if (bytes.empty()) return ok();
    uc_err e = uc_mem_write(uc_, address, bytes.data(), bytes.size());
    if (e != UC_ERR_OK) {
      return err(DiagCode::UnmappedAddress,
                 std::format("uc_mem_write(0x{:x}) failed: {}", address,
                             uc_strerror(e)));
    }
    return ok();
  }

  Result<uint64_t> readReg(std::string_view name) const override {
    auto mapped = mapArm64Register(name);
    if (!mapped) {
      return err(DiagCode::OutOfRange,
                 std::format("unknown ARM64 register '{}'", name));
    }
    uint64_t val = 0;
    uc_err e = uc_reg_read(uc_, mapped->first, &val);
    if (e != UC_ERR_OK) {
      return err(DiagCode::IoError,
                 std::format("uc_reg_read('{}') failed: {}", name,
                             uc_strerror(e)));
    }
    if (mapped->second) {
      val &= 0xffffffffULL;
    }
    return val;
  }

  Result<void> writeReg(std::string_view name, uint64_t value) override {
    auto mapped = mapArm64Register(name);
    if (!mapped) {
      return err(DiagCode::OutOfRange,
                 std::format("unknown ARM64 register '{}'", name));
    }
    uint64_t v = mapped->second ? (value & 0xffffffffULL) : value;
    uc_err e = uc_reg_write(uc_, mapped->first, &v);
    if (e != UC_ERR_OK) {
      return err(DiagCode::IoError,
                 std::format("uc_reg_write('{}') failed: {}", name,
                             uc_strerror(e)));
    }
    if (mapped->first == UC_ARM64_REG_PC) {
      pc_ = value;
    }
    return ok();
  }

  uint64_t pc() const noexcept override {
    uint64_t cur = pc_;
    if (uc_ != nullptr) {
      uc_reg_read(uc_, UC_ARM64_REG_PC, &cur);
    }
    return cur;
  }

  void setPc(uint64_t address) noexcept override {
    pc_ = address;
    if (uc_ != nullptr) {
      uc_reg_write(uc_, UC_ARM64_REG_PC, &address);
    }
  }

  std::vector<MemoryRange> dirtyRanges() const override {
    if (rawDirty_.empty()) return {};
    std::vector<MemoryRange> sorted = rawDirty_;
    std::sort(sorted.begin(), sorted.end(),
              [](const MemoryRange& a, const MemoryRange& b) {
                return a.address < b.address;
              });
    std::vector<MemoryRange> merged;
    merged.push_back(sorted.front());
    for (std::size_t i = 1; i < sorted.size(); ++i) {
      MemoryRange& back = merged.back();
      const uint64_t backEnd = back.address + back.size;
      const uint64_t curEnd = sorted[i].address + sorted[i].size;
      if (sorted[i].address <= backEnd) {
        if (curEnd > backEnd) back.size = curEnd - back.address;
      } else {
        merged.push_back(sorted[i]);
      }
    }
    return merged;
  }

  void clearDirty() override { rawDirty_.clear(); }

  EmulatorRunResult run(const EmulatorRunConfig& config) override {
    EmulatorRunResult out;
    if (config.enableLibcStubs && !heapMapped_) {
      if (map(kSyntheticHeapBase, kSyntheticHeapSize,
              MemoryPermission::Read | MemoryPermission::Write)) {
        heapMapped_ = true;
      }
    }
    struct HookState {
      UnicornEmulator* self;
      const EmulatorRunConfig* cfg;
      uint64_t count = 0;
      EmulatorStop stop = EmulatorStop::Returned;
      bool resumeAfterStub = false;
      uint64_t resumePc = 0;
      std::vector<uint64_t> visited;
    } state{this, &config, 0, EmulatorStop::Returned, false, 0, {}};

    uc_hook writeHook = 0;
    uc_hook codeHook = 0;

    auto onWrite = +[](uc_engine*, uc_mem_type, uint64_t addr, int size,
                       int64_t, void* userData) {
      auto* st = static_cast<HookState*>(userData);
      if (size > 0) {
        st->self->rawDirty_.push_back(
            MemoryRange{addr, static_cast<uint64_t>(size)});
      }
    };

    auto onCode = +[](uc_engine* uc, uint64_t addr, uint32_t size,
                      void* userData) {
      auto* st = static_cast<HookState*>(userData);
      if (st->cfg->stopAddresses.contains(addr)) {
        st->stop = EmulatorStop::StopAddress;
        uc_emu_stop(uc);
        return;
      }
      if (st->cfg->codeHigh > st->cfg->codeLow &&
          (addr < st->cfg->codeLow || addr >= st->cfg->codeHigh)) {
        st->stop = EmulatorStop::ExternalBranch;
        uc_emu_stop(uc);
        return;
      }
      if (size == 4) {
        uint32_t word = 0;
        if (uc_mem_read(uc, addr, &word, sizeof(word)) == UC_ERR_OK &&
            isArm64CallInsn(word)) {
          if (st->cfg->stopOnCall) {
            st->stop = EmulatorStop::CallBoundary;
            uc_emu_stop(uc);
            return;
          }
          const auto tgt = decodeArm64CallTarget(uc, addr, word);
          if (tgt.has_value() && st->self->seededImage_ != nullptr) {
            if (st->cfg->enableLibcStubs) {
              const std::string_view sym =
                  resolveImportName(*st->self->seededImage_, *tgt);
              if (!sym.empty()) {
                bool handled = false;
                uint64_t retVal = 0;
                if (sym == "getpagesize") {
                  retVal = 4096;
                  handled = true;
                } else if (sym == "pthread_mutex_lock" ||
                           sym == "pthread_mutex_unlock" ||
                           sym == "pthread_mutex_init" ||
                           sym == "pthread_mutex_destroy" ||
                           sym == "pthread_once" ||
                           sym == "__cxa_guard_release" ||
                           sym == "__cxa_guard_abort" ||
                           sym == "__cxa_atexit" ||
                           sym == "mprotect") {
                  retVal = 0;
                  handled = true;
                } else if (sym == "__cxa_guard_acquire") {
                  retVal = 1;
                  handled = true;
                } else if (sym == "memset") {
                  uint64_t dst = 0, val = 0, len = 0;
                  uc_reg_read(uc, UC_ARM64_REG_X0, &dst);
                  uc_reg_read(uc, UC_ARM64_REG_X1, &val);
                  uc_reg_read(uc, UC_ARM64_REG_X2, &len);
                  if (len <= 0x100000ULL) {
                    std::vector<uint8_t> fill(static_cast<std::size_t>(len),
                                              static_cast<uint8_t>(val & 0xffu));
                    if (len == 0 ||
                        uc_mem_write(uc, dst, fill.data(), fill.size()) == UC_ERR_OK) {
                      if (len > 0) st->self->rawDirty_.push_back({dst, len});
                      retVal = dst;
                      handled = true;
                    }
                  }
                } else if (sym == "memcpy" || sym == "memmove") {
                  uint64_t dst = 0, src = 0, len = 0;
                  uc_reg_read(uc, UC_ARM64_REG_X0, &dst);
                  uc_reg_read(uc, UC_ARM64_REG_X1, &src);
                  uc_reg_read(uc, UC_ARM64_REG_X2, &len);
                  if (len <= 0x100000ULL) {
                    std::vector<uint8_t> buf(static_cast<std::size_t>(len));
                    if (len == 0 ||
                        (uc_mem_read(uc, src, buf.data(), buf.size()) == UC_ERR_OK &&
                         uc_mem_write(uc, dst, buf.data(), buf.size()) == UC_ERR_OK)) {
                      if (len > 0) st->self->rawDirty_.push_back({dst, len});
                      retVal = dst;
                      handled = true;
                    }
                  }
                } else if (sym == "strlen") {
                  uint64_t s = 0;
                  uc_reg_read(uc, UC_ARM64_REG_X0, &s);
                  uint64_t len = 0;
                  while (len < 0x10000ULL) {
                    uint8_t b = 0;
                    if (uc_mem_read(uc, s + len, &b, 1) != UC_ERR_OK) break;
                    if (b == 0) break;
                    ++len;
                  }
                  retVal = len;
                  handled = true;
                } else if (sym == "malloc" || sym == "_Znwm" || sym == "_Znam") {
                  uint64_t sz = 0;
                  uc_reg_read(uc, UC_ARM64_REG_X0, &sz);
                  const uint64_t req = sz == 0 ? 16ULL : sz;
                  const uint64_t aligned = (req + 15ULL) & ~15ULL;
                  const uint64_t heapEnd = kSyntheticHeapBase + kSyntheticHeapSize;
                  if (aligned <= kSyntheticHeapSize &&
                      st->self->heapCursor_ <= heapEnd &&
                      heapEnd - st->self->heapCursor_ >= aligned) {
                    retVal = st->self->heapCursor_;
                    st->self->heapCursor_ += aligned;
                    handled = true;
                  }
                } else if (sym == "calloc") {
                  uint64_t cnt = 0, elem = 0;
                  uc_reg_read(uc, UC_ARM64_REG_X0, &cnt);
                  uc_reg_read(uc, UC_ARM64_REG_X1, &elem);
                  if (cnt <= kSyntheticHeapSize && elem <= kSyntheticHeapSize) {
                    const uint64_t total = cnt * elem;
                    const uint64_t req = total == 0 ? 16ULL : total;
                    const uint64_t aligned = (req + 15ULL) & ~15ULL;
                    const uint64_t heapEnd = kSyntheticHeapBase + kSyntheticHeapSize;
                    if (aligned <= kSyntheticHeapSize &&
                        st->self->heapCursor_ <= heapEnd &&
                        heapEnd - st->self->heapCursor_ >= aligned) {
                      retVal = st->self->heapCursor_;
                      st->self->heapCursor_ += aligned;
                      handled = true;
                    }
                  }
                } else if (sym == "realloc") {
                  uint64_t oldPtr = 0, sz = 0;
                  uc_reg_read(uc, UC_ARM64_REG_X0, &oldPtr);
                  uc_reg_read(uc, UC_ARM64_REG_X1, &sz);
                  const uint64_t req = sz == 0 ? 16ULL : sz;
                  const uint64_t aligned = (req + 15ULL) & ~15ULL;
                  const uint64_t heapEnd = kSyntheticHeapBase + kSyntheticHeapSize;
                  if (aligned <= kSyntheticHeapSize &&
                      st->self->heapCursor_ <= heapEnd &&
                      heapEnd - st->self->heapCursor_ >= aligned) {
                    retVal = st->self->heapCursor_;
                    st->self->heapCursor_ += aligned;
                    if (oldPtr >= kSyntheticHeapBase && oldPtr < heapEnd &&
                        sz > 0 && sz <= 0x100000ULL) {
                      const uint64_t copyLen =
                          std::min<uint64_t>(sz, heapEnd - oldPtr);
                      std::vector<uint8_t> buf(static_cast<std::size_t>(copyLen));
                      if (uc_mem_read(uc, oldPtr, buf.data(), buf.size()) == UC_ERR_OK &&
                          uc_mem_write(uc, retVal, buf.data(), buf.size()) == UC_ERR_OK) {
                        st->self->rawDirty_.push_back({retVal, copyLen});
                      }
                    }
                    handled = true;
                  }
                } else if (sym == "free" || sym == "_ZdlPv" || sym == "_ZdaPv") {
                  retVal = 0;
                  handled = true;
                } else if (sym == "bzero") {
                  uint64_t dst = 0, len = 0;
                  uc_reg_read(uc, UC_ARM64_REG_X0, &dst);
                  uc_reg_read(uc, UC_ARM64_REG_X1, &len);
                  if (len <= 0x100000ULL) {
                    std::vector<uint8_t> zeros(static_cast<std::size_t>(len), 0);
                    if (len == 0 ||
                        uc_mem_write(uc, dst, zeros.data(), zeros.size()) == UC_ERR_OK) {
                      if (len > 0) st->self->rawDirty_.push_back({dst, len});
                      retVal = 0;
                      handled = true;
                    }
                  }
                } else if (sym == "memcmp") {
                  uint64_t pa = 0, pb = 0, len = 0;
                  uc_reg_read(uc, UC_ARM64_REG_X0, &pa);
                  uc_reg_read(uc, UC_ARM64_REG_X1, &pb);
                  uc_reg_read(uc, UC_ARM64_REG_X2, &len);
                  if (len <= 0x100000ULL) {
                    std::vector<uint8_t> a(static_cast<std::size_t>(len));
                    std::vector<uint8_t> b(static_cast<std::size_t>(len));
                    if (len == 0 ||
                        (uc_mem_read(uc, pa, a.data(), a.size()) == UC_ERR_OK &&
                         uc_mem_read(uc, pb, b.data(), b.size()) == UC_ERR_OK)) {
                      int cmp = 0;
                      for (std::size_t k = 0; k < a.size(); ++k) {
                        if (a[k] != b[k]) {
                          cmp = static_cast<int>(a[k]) - static_cast<int>(b[k]);
                          break;
                        }
                      }
                      retVal = static_cast<uint64_t>(static_cast<int64_t>(cmp));
                      handled = true;
                    }
                  }
                } else if (sym == "strcmp") {
                  uint64_t pa = 0, pb = 0;
                  uc_reg_read(uc, UC_ARM64_REG_X0, &pa);
                  uc_reg_read(uc, UC_ARM64_REG_X1, &pb);
                  int cmp = 0;
                  for (uint64_t k = 0; k < 0x10000ULL; ++k) {
                    uint8_t ca = 0, cb = 0;
                    if (uc_mem_read(uc, pa + k, &ca, 1) != UC_ERR_OK ||
                        uc_mem_read(uc, pb + k, &cb, 1) != UC_ERR_OK) {
                      break;
                    }
                    if (ca != cb || ca == 0) {
                      cmp = static_cast<int>(ca) - static_cast<int>(cb);
                      break;
                    }
                  }
                  retVal = static_cast<uint64_t>(static_cast<int64_t>(cmp));
                  handled = true;
                } else if (sym == "strncpy") {
                  uint64_t dst = 0, src = 0, len = 0;
                  uc_reg_read(uc, UC_ARM64_REG_X0, &dst);
                  uc_reg_read(uc, UC_ARM64_REG_X1, &src);
                  uc_reg_read(uc, UC_ARM64_REG_X2, &len);
                  if (len <= 0x100000ULL) {
                    std::vector<uint8_t> buf(static_cast<std::size_t>(len), 0);
                    for (std::size_t k = 0; k < buf.size(); ++k) {
                      uint8_t ch = 0;
                      if (uc_mem_read(uc, src + k, &ch, 1) != UC_ERR_OK) break;
                      buf[k] = ch;
                      if (ch == 0) break;
                    }
                    if (len == 0 ||
                        uc_mem_write(uc, dst, buf.data(), buf.size()) == UC_ERR_OK) {
                      if (len > 0) st->self->rawDirty_.push_back({dst, len});
                      retVal = dst;
                      handled = true;
                    }
                  }
                }
                if (handled) {
                  uc_reg_write(uc, UC_ARM64_REG_X0, &retVal);
                  st->resumeAfterStub = true;
                  st->resumePc = addr + 4;
                  ++st->count;
                  uc_emu_stop(uc);
                  return;
                }
              }
            }
            if (!st->cfg->followInImageCalls ||
                !st->self->seededImage_->isExecutable(*tgt)) {
              st->stop = EmulatorStop::CallBoundary;
              uc_emu_stop(uc);
              return;
            }
          }
        }
      }
      if (st->cfg->recordVisitedPcs) {
        st->visited.push_back(addr);
      }
      ++st->count;
    };

    uc_hook_add(uc_, &writeHook, UC_HOOK_MEM_WRITE, reinterpret_cast<void*>(onWrite),
                &state, 1, 0);
    uc_hook_add(uc_, &codeHook, UC_HOOK_CODE, reinterpret_cast<void*>(onCode),
                &state, 1, 0);

    const uint64_t maxInsns =
        config.maxInstructions == 0 ? 100000 : config.maxInstructions;
    uint64_t curPc = pc();
    uc_err errCode = UC_ERR_OK;
    while (state.count < maxInsns) {
      state.resumeAfterStub = false;
      const uint64_t remaining = maxInsns - state.count;
      errCode = uc_emu_start(uc_, curPc, 0, 0, static_cast<std::size_t>(remaining));
      if (state.resumeAfterStub) {
        curPc = state.resumePc;
        setPc(curPc);
        continue;
      }
      break;
    }

    uc_hook_del(uc_, codeHook);
    uc_hook_del(uc_, writeHook);

    out.pc = pc();
    out.instructions = state.count;
    out.dirtyRanges = dirtyRanges();
    out.visitedPcs = std::move(state.visited);

    if (state.stop != EmulatorStop::Returned) {
      out.stop = state.stop;
    } else if (errCode == UC_ERR_FETCH_UNMAPPED &&
               config.stopAddresses.contains(out.pc)) {
      out.stop = EmulatorStop::StopAddress;
    } else if (errCode != UC_ERR_OK) {
      out.stop = EmulatorStop::Fault;
      out.detail = uc_strerror(errCode);
    } else if (state.count >= maxInsns) {
      out.stop = EmulatorStop::InstructionBudget;
    } else {
      out.stop = EmulatorStop::Returned;
    }
    return out;
  }

 private:
  uc_engine* uc_ = nullptr;
  uint64_t pc_ = 0;
  const binary::BinaryImage* seededImage_ = nullptr;
  std::unordered_set<uint64_t> mappedPages_;
  std::vector<MemoryRange> rawDirty_;
  bool heapMapped_ = false;
  uint64_t heapCursor_ = kSyntheticHeapBase;
};

}  // namespace

extern "C" XDEC_EMU_EXPORT bool xdec_register_emulator_plugin(
    xdec::exec::EmulatorRegistry* registry) {
  if (registry == nullptr) return false;
  registry->registerBackend(
      "unicorn",
      [](const xdec::spec::SpecEngine&)
          -> xdec::Result<std::unique_ptr<xdec::exec::IEmulator>> {
        auto emu = std::make_unique<UnicornEmulator>();
        XDEC_TRY_VOID(emu->initArm64());
        return std::unique_ptr<xdec::exec::IEmulator>(std::move(emu));
      });
  return true;
}
