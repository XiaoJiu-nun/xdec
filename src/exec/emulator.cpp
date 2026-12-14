#include "xdec/exec/emulator.h"

#include <algorithm>
#include <format>
#include <mutex>
#include <utility>

#include "xdec/support/paths.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace xdec::exec {

std::string_view toString(EmulatorStop stop) noexcept {
  switch (stop) {
    case EmulatorStop::Returned: return "returned";
    case EmulatorStop::StopAddress: return "stop-address";
    case EmulatorStop::InstructionBudget: return "instruction-budget";
    case EmulatorStop::CallBoundary: return "call-boundary";
    case EmulatorStop::ExternalBranch: return "external-branch";
    case EmulatorStop::Fault: return "fault";
    case EmulatorStop::Unimplemented: return "unimplemented";
    case EmulatorStop::Stopped: return "stopped";
  }
  return "?";
}

namespace {

constexpr uint64_t kSyntheticTlsBase = 0x7ffd00000000ULL;

/// Resolves an imported symbol name at `target`, including standard AArch64
/// ELF PLT stubs (`[bti c]; adrp x16, #page; ldr x17, [x16, #off]; ...`).
std::string_view resolveImportNameAtTarget(const binary::BinaryImage& image,
                                           uint64_t target) {
  if (auto imp = image.importNameAt(target); imp) {
    return *imp;
  }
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
      // Skip optional `bti c` (0xd503245f).
      if (w0 == 0xd503245fu) {
        off = 4;
        w0 = rd32(4);
      }
      const uint32_t w1 = rd32(off + 4);
      // ADRP Xd, #imm: (w0 & 0x9f000000) == 0x90000000
      // LDR Xt, [Xn, #pimm*8]: (w1 & 0xffc00000) == 0xf9400000
      if ((w0 & 0x9f000000u) == 0x90000000u &&
          (w1 & 0xffc00000u) == 0xf9400000u) {
        const uint32_t adrpRd = w0 & 0x1fu;
        const uint32_t ldrRn = (w1 >> 5) & 0x1fu;
        if (adrpRd == ldrRn) {
          const uint32_t immlo = (w0 >> 29) & 0x3u;
          const uint32_t immhi = (w0 >> 5) & 0x7ffffu;
          int64_t imm21 = static_cast<int64_t>((immhi << 2) | immlo);
          if (imm21 & (1LL << 20)) imm21 -= (1LL << 21);
          const uint64_t adrpPc = (target + off) & ~0xfffULL;
          const uint64_t page = static_cast<uint64_t>(
              static_cast<int64_t>(adrpPc) + (imm21 << 12));
          const uint64_t ldrOff = static_cast<uint64_t>((w1 >> 10) & 0xfffu) * 8ULL;
          const uint64_t gotVa = page + ldrOff;
          if (auto imp = image.importNameAt(gotVa); imp) {
            return *imp;
          }
        }
      }
    }
  }
  return {};
}

class XdecBoundaryHandler final : public IExternalHandler {
 public:
  XdecBoundaryHandler(const EmulatorRunConfig& config,
                      const binary::BinaryImage* image,
                      uint64_t* heapCursor)
      : config_(config), image_(image), heapCursor_(heapCursor) {}

  [[nodiscard]] EmulatorStop stopReason() const noexcept { return stopReason_; }

  Result<ExternalResponse> handle(const ExternalRequest& request,
                                  const MachineState& state,
                                  const GuestAddressSpace& memory) override {
    ExternalResponse resp;
    if (config_.stopAddresses.contains(request.target)) {
      stopReason_ = EmulatorStop::StopAddress;
      resp.action = ExternalAction::Stop;
      return resp;
    }

    if (request.kind == BoundaryKind::DirectCall ||
        request.kind == BoundaryKind::IndirectCall) {
      if (config_.codeHigh > config_.codeLow &&
          (request.target < config_.codeLow ||
           request.target >= config_.codeHigh)) {
        stopReason_ = EmulatorStop::ExternalBranch;
        resp.action = ExternalAction::Stop;
        return resp;
      }
      if (!config_.stopOnCall && config_.enableLibcStubs && image_ != nullptr) {
        const std::string_view symName =
            resolveImportNameAtTarget(*image_, request.target);
        if (!symName.empty()) {
          const auto x0Id = state.registers().find("x0");
          auto setX0 = [&](uint64_t v) {
            if (x0Id.valid()) {
              resp.state.registers.push_back({x0Id, ConcreteValue{v, 0}});
            }
            resp.action = ExternalAction::ReturnFromCall;
          };
          if (symName == "getpagesize") {
            setX0(4096);
            return resp;
          }
          if (symName == "pthread_mutex_lock" ||
              symName == "pthread_mutex_unlock" ||
              symName == "pthread_mutex_init" ||
              symName == "pthread_mutex_destroy" ||
              symName == "pthread_once" ||
              symName == "__cxa_guard_release" ||
              symName == "__cxa_guard_abort" ||
              symName == "__cxa_atexit" ||
              symName == "mprotect") {
            setX0(0);
            return resp;
          }
          if (symName == "__cxa_guard_acquire") {
            setX0(1);
            return resp;
          }
          if (symName == "memset") {
            auto rDst = state.read("x0");
            auto rVal = state.read("x1");
            auto rLen = state.read("x2");
            if (rDst && rVal && rLen && rLen->lo <= 0x100000ULL) {
              std::vector<std::byte> fill(
                  static_cast<std::size_t>(rLen->lo),
                  static_cast<std::byte>(rVal->lo & 0xffu));
              resp.memory.push_back(MemoryPatch::write(rDst->lo, std::move(fill)));
              setX0(rDst->lo);
              return resp;
            }
          }
          if (symName == "memcpy" || symName == "memmove") {
            auto rDst = state.read("x0");
            auto rSrc = state.read("x1");
            auto rLen = state.read("x2");
            if (rDst && rSrc && rLen && rLen->lo <= 0x100000ULL) {
              std::vector<std::byte> buf(static_cast<std::size_t>(rLen->lo));
              if (memory.readBytes(rSrc->lo, buf)) {
                resp.memory.push_back(MemoryPatch::write(rDst->lo, std::move(buf)));
                setX0(rDst->lo);
                return resp;
              }
            }
          }
          if (symName == "strlen") {
            auto rStr = state.read("x0");
            if (rStr) {
              uint64_t len = 0;
              while (len < 0x10000ULL) {
                std::byte b{};
                if (!memory.readBytes(rStr->lo + len, std::span<std::byte>{&b, 1})) {
                  break;
                }
                if (b == std::byte{0}) break;
                ++len;
              }
              setX0(len);
              return resp;
            }
          }
          if ((symName == "malloc" || symName == "_Znwm" || symName == "_Znam") &&
              heapCursor_ != nullptr) {
            auto rSize = state.read("x0");
            if (rSize) {
              const uint64_t req = rSize->lo == 0 ? 16ULL : rSize->lo;
              const uint64_t aligned = (req + 15ULL) & ~15ULL;
              const uint64_t heapEnd = kSyntheticHeapBase + kSyntheticHeapSize;
              if (aligned <= kSyntheticHeapSize && *heapCursor_ <= heapEnd &&
                  heapEnd - *heapCursor_ >= aligned) {
                const uint64_t ptr = *heapCursor_;
                *heapCursor_ += aligned;
                setX0(ptr);
                return resp;
              }
            }
          }
          if (symName == "calloc" && heapCursor_ != nullptr) {
            auto rCount = state.read("x0");
            auto rElem = state.read("x1");
            if (rCount && rElem && rCount->lo <= kSyntheticHeapSize &&
                rElem->lo <= kSyntheticHeapSize) {
              const uint64_t total = rCount->lo * rElem->lo;
              const uint64_t req = total == 0 ? 16ULL : total;
              const uint64_t aligned = (req + 15ULL) & ~15ULL;
              const uint64_t heapEnd = kSyntheticHeapBase + kSyntheticHeapSize;
              if (aligned <= kSyntheticHeapSize && *heapCursor_ <= heapEnd &&
                  heapEnd - *heapCursor_ >= aligned) {
                const uint64_t ptr = *heapCursor_;
                *heapCursor_ += aligned;
                setX0(ptr);
                return resp;
              }
            }
          }
          if (symName == "realloc" && heapCursor_ != nullptr) {
            auto rOld = state.read("x0");
            auto rSize = state.read("x1");
            if (rOld && rSize) {
              const uint64_t req = rSize->lo == 0 ? 16ULL : rSize->lo;
              const uint64_t aligned = (req + 15ULL) & ~15ULL;
              const uint64_t heapEnd = kSyntheticHeapBase + kSyntheticHeapSize;
              if (aligned <= kSyntheticHeapSize && *heapCursor_ <= heapEnd &&
                  heapEnd - *heapCursor_ >= aligned) {
                const uint64_t ptr = *heapCursor_;
                *heapCursor_ += aligned;
                if (rOld->lo >= kSyntheticHeapBase && rOld->lo < heapEnd &&
                    rSize->lo > 0 && rSize->lo <= 0x100000ULL) {
                  const uint64_t copyLen =
                      std::min<uint64_t>(rSize->lo, heapEnd - rOld->lo);
                  std::vector<std::byte> buf(static_cast<std::size_t>(copyLen));
                  if (memory.readBytes(rOld->lo, buf)) {
                    resp.memory.push_back(MemoryPatch::write(ptr, std::move(buf)));
                  }
                }
                setX0(ptr);
                return resp;
              }
            }
          }
          if (symName == "free" || symName == "_ZdlPv" || symName == "_ZdaPv") {
            setX0(0);
            return resp;
          }
          if (symName == "bzero") {
            auto rDst = state.read("x0");
            auto rLen = state.read("x1");
            if (rDst && rLen && rLen->lo <= 0x100000ULL) {
              std::vector<std::byte> zeros(static_cast<std::size_t>(rLen->lo),
                                           std::byte{0});
              resp.memory.push_back(MemoryPatch::write(rDst->lo, std::move(zeros)));
              setX0(0);
              return resp;
            }
          }
          if (symName == "memcmp") {
            auto rA = state.read("x0");
            auto rB = state.read("x1");
            auto rLen = state.read("x2");
            if (rA && rB && rLen && rLen->lo <= 0x100000ULL) {
              std::vector<std::byte> a(static_cast<std::size_t>(rLen->lo));
              std::vector<std::byte> b(static_cast<std::size_t>(rLen->lo));
              if (memory.readBytes(rA->lo, a) && memory.readBytes(rB->lo, b)) {
                int cmp = 0;
                for (std::size_t k = 0; k < a.size(); ++k) {
                  const int da = static_cast<int>(std::to_integer<uint8_t>(a[k]));
                  const int db = static_cast<int>(std::to_integer<uint8_t>(b[k]));
                  if (da != db) {
                    cmp = da - db;
                    break;
                  }
                }
                setX0(static_cast<uint64_t>(static_cast<int64_t>(cmp)));
                return resp;
              }
            }
          }
          if (symName == "strcmp") {
            auto rA = state.read("x0");
            auto rB = state.read("x1");
            if (rA && rB) {
              int cmp = 0;
              for (uint64_t k = 0; k < 0x10000ULL; ++k) {
                std::byte ca{}, cb{};
                if (!memory.readBytes(rA->lo + k, std::span<std::byte>{&ca, 1}) ||
                    !memory.readBytes(rB->lo + k, std::span<std::byte>{&cb, 1})) {
                  break;
                }
                const int da = static_cast<int>(std::to_integer<uint8_t>(ca));
                const int db = static_cast<int>(std::to_integer<uint8_t>(cb));
                if (da != db || da == 0) {
                  cmp = da - db;
                  break;
                }
              }
              setX0(static_cast<uint64_t>(static_cast<int64_t>(cmp)));
              return resp;
            }
          }
          if (symName == "strncpy") {
            auto rDst = state.read("x0");
            auto rSrc = state.read("x1");
            auto rLen = state.read("x2");
            if (rDst && rSrc && rLen && rLen->lo <= 0x100000ULL) {
              std::vector<std::byte> buf(static_cast<std::size_t>(rLen->lo),
                                         std::byte{0});
              for (std::size_t k = 0; k < buf.size(); ++k) {
                std::byte ch{};
                if (!memory.readBytes(rSrc->lo + k, std::span<std::byte>{&ch, 1})) {
                  break;
                }
                buf[k] = ch;
                if (ch == std::byte{0}) break;
              }
              resp.memory.push_back(MemoryPatch::write(rDst->lo, std::move(buf)));
              setX0(rDst->lo);
              return resp;
            }
          }
        }
      }
      if (!config_.stopOnCall && config_.followInImageCalls &&
          image_ != nullptr && image_->isExecutable(request.target)) {
        resp.action = ExternalAction::Redirect;
        resp.nextPc = request.target;
        return resp;
      }
      stopReason_ = EmulatorStop::CallBoundary;
      resp.action = ExternalAction::Stop;
      return resp;
    }

    if (request.kind == BoundaryKind::Syscall ||
        request.kind == BoundaryKind::Intrinsic) {
      stopReason_ = EmulatorStop::Unimplemented;
      resp.action = ExternalAction::Stop;
      return resp;
    }

    stopReason_ = EmulatorStop::ExternalBranch;
    resp.action = ExternalAction::Stop;
    return resp;
  }

 private:
  const EmulatorRunConfig& config_;
  const binary::BinaryImage* image_;
  uint64_t* heapCursor_ = nullptr;
  EmulatorStop stopReason_ = EmulatorStop::Stopped;
};

class VisitedPcObserver final : public IExecObserver {
 public:
  void onInstruction(const InstructionRecord& record) override {
    pcs.push_back(record.pc);
  }
  std::vector<uint64_t> pcs;
};

std::mutex& registryMutex() {
  static std::mutex m;
  return m;
}

}  // namespace

XdecEmulator::XdecEmulator(const spec::SpecEngine& engine)
    : engine_(&engine), state_(engine.program().registers, 0) {
  // Pre-map a synthetic TLS page once at construction so Android/Linux AArch64
  // stack-canary prologues (`mrs xN, tpidr_el0; ldr xN, [xN, #0x28]`) work out
  // of the box without ever touching dirtyRanges() inside run().
  if (auto mapped = memory_.map(kSyntheticTlsBase, 0x1000,
                                MemoryPermission::Read | MemoryPermission::Write);
      mapped) {
    static constexpr std::byte kCanary[8] = {
        std::byte{0x44}, std::byte{0x33}, std::byte{0x22}, std::byte{0x11},
        std::byte{0xcc}, std::byte{0xaa}, std::byte{0x55}, std::byte{0x00},
    };
    (void)memory_.writeBytes(kSyntheticTlsBase + 0x28, kCanary);
    memory_.clearDirty();
  }
}

Result<void> XdecEmulator::map(uint64_t address, uint64_t size,
                               MemoryPermission permissions) {
  return memory_.map(address, size, permissions);
}

Result<void> XdecEmulator::protect(uint64_t address, uint64_t size,
                                   MemoryPermission permissions) {
  return memory_.protect(address, size, permissions);
}

Result<void> XdecEmulator::seedImage(const binary::BinaryImage& image) {
  seededImage_ = &image;
  heapCursor_ = kSyntheticHeapBase;
  const uint64_t heapEnd = kSyntheticHeapBase + kSyntheticHeapSize;
  for (const binary::MemoryOverlayPatch& patch : image.overlayPatches()) {
    const uint64_t pEnd = patch.va + patch.bytes.size();
    if (patch.va >= kSyntheticHeapBase && pEnd <= heapEnd && pEnd > heapCursor_) {
      heapCursor_ = (pEnd + 15ULL) & ~15ULL;
    }
  }
  return memory_.seedImage(image);
}

Result<void> XdecEmulator::readMem(uint64_t address,
                                   std::span<std::byte> out) const {
  return memory_.readBytes(address, out, MemoryPermission::Read);
}

Result<void> XdecEmulator::writeMem(uint64_t address,
                                    std::span<const std::byte> bytes) {
  return memory_.writeBytes(address, bytes);
}

Result<uint64_t> XdecEmulator::readReg(std::string_view name) const {
  XDEC_TRY(const ConcreteValue val, state_.read(name));
  return val.lo;
}

Result<void> XdecEmulator::writeReg(std::string_view name, uint64_t value) {
  return state_.write(name, ConcreteValue{value, 0});
}

EmulatorRunResult XdecEmulator::run(const EmulatorRunConfig& config) {
  EmulatorRunResult out;
  if (config.stopAddresses.contains(state_.pc())) {
    out.stop = EmulatorStop::StopAddress;
    out.pc = state_.pc();
    out.dirtyRanges = memory_.dirtyRanges();
    return out;
  }

  ExecOptions opts;
  opts.maxInstructions =
      config.maxInstructions == 0 ? 100000 : config.maxInstructions;
  opts.externalDirtyRanges = false;
  opts.blockCache = config.sharedBlockCache;
  opts.tlsBase = kSyntheticTlsBase;
  opts.trace.disassembly = false;
  opts.trace.registerDeltas = false;
  opts.trace.registerReads = false;
  opts.trace.unchangedRegisterWrites = false;
  opts.trace.memoryAccesses = false;
  opts.trace.memoryValues = false;
  opts.trace.externalEffects = false;

  if (!config.stopAddresses.empty() || config.codeHigh > config.codeLow) {
    opts.externalBranch = [&config](uint64_t /*from*/, uint64_t target) {
      if (config.stopAddresses.contains(target)) {
        return true;
      }
      if (config.codeHigh > config.codeLow &&
          (target < config.codeLow || target >= config.codeHigh)) {
        return true;
      }
      return false;
    };
  }

  if (config.enableLibcStubs && !heapMapped_) {
    if (auto mapped = memory_.map(kSyntheticHeapBase, kSyntheticHeapSize,
                                  MemoryPermission::Read | MemoryPermission::Write);
        mapped) {
      heapMapped_ = true;
    }
  }

  ExecSession session{*engine_, memory_, state_, std::move(opts)};
  XdecBoundaryHandler boundaryHandler{config, seededImage_, &heapCursor_};
  session.setExternalHandler(&boundaryHandler);

  VisitedPcObserver pcObserver;
  if (config.recordVisitedPcs) {
    session.setObserver(&pcObserver);
  }

  const ExecResult res = session.run();
  state_ = session.state();

  out.pc = res.pc;
  out.instructions = res.instructions;
  out.detail = res.detail;
  out.dirtyRanges = memory_.dirtyRanges();
  if (config.recordVisitedPcs) {
    out.visitedPcs = std::move(pcObserver.pcs);
  }

  switch (res.stop) {
    case SessionStop::Returned:
      if (config.stopAddresses.contains(res.pc)) {
        out.stop = EmulatorStop::StopAddress;
      } else {
        out.stop = EmulatorStop::Returned;
      }
      break;
    case SessionStop::InstructionBudget:
      out.stop = EmulatorStop::InstructionBudget;
      break;
    case SessionStop::ExternalBoundary:
    case SessionStop::HandlerStop:
      out.stop = boundaryHandler.stopReason();
      if (res.boundary.has_value()) {
        if (config.stopAddresses.contains(res.boundary->target)) {
          out.stop = EmulatorStop::StopAddress;
          out.pc = res.boundary->target;
        } else if (out.stop == EmulatorStop::CallBoundary ||
                   out.stop == EmulatorStop::ExternalBranch) {
          out.detail = std::format("boundary {} -> 0x{:x}",
                                   toString(res.boundary->kind),
                                   res.boundary->target);
        }
      }
      break;
    case SessionStop::Unimplemented:
      out.stop = EmulatorStop::Unimplemented;
      break;
    case SessionStop::Fault:
    case SessionStop::Unreachable:
    case SessionStop::InvalidResume:
    case SessionStop::InvalidConfiguration:
      out.stop = EmulatorStop::Fault;
      break;
  }
  return out;
}

EmulatorRegistry& EmulatorRegistry::instance() {
  static EmulatorRegistry reg;
  return reg;
}

EmulatorRegistry::EmulatorRegistry() {
  entries_.push_back(Entry{
      "xdec",
      [](const spec::SpecEngine& engine) -> Result<std::unique_ptr<IEmulator>> {
        return std::unique_ptr<IEmulator>(std::make_unique<XdecEmulator>(engine));
      },
  });
}

void EmulatorRegistry::registerBackend(std::string name,
                                       EmulatorFactory factory) {
  std::lock_guard<std::mutex> lock(registryMutex());
  for (Entry& entry : entries_) {
    if (entry.name == name) {
      entry.factory = std::move(factory);
      return;
    }
  }
  entries_.push_back(Entry{std::move(name), std::move(factory)});
}

bool EmulatorRegistry::hasBackend(std::string_view name) const {
  std::lock_guard<std::mutex> lock(registryMutex());
  return std::any_of(entries_.begin(), entries_.end(),
                     [&](const Entry& e) { return e.name == name; });
}

std::vector<std::string> EmulatorRegistry::listBackends() const {
  std::lock_guard<std::mutex> lock(registryMutex());
  std::vector<std::string> names;
  names.reserve(entries_.size());
  for (const Entry& e : entries_) {
    names.push_back(e.name);
  }
  return names;
}

Result<void> EmulatorRegistry::loadPlugin(const std::string& path) {
  using RegisterFn = bool (*)(EmulatorRegistry*);
#ifdef _WIN32
  HMODULE handle = LoadLibraryA(path.c_str());
  if (handle == nullptr) {
    return err(DiagCode::IoError,
               std::format("failed to load emulator plugin '{}' (Win32 error {})",
                           path, GetLastError()));
  }
  auto rawSym = reinterpret_cast<void*>(
      GetProcAddress(handle, "xdec_register_emulator_plugin"));
  auto fn = reinterpret_cast<RegisterFn>(rawSym);
  if (fn == nullptr) {
    FreeLibrary(handle);
    return err(DiagCode::BadFormat,
               std::format("emulator plugin '{}' missing symbol "
                           "'xdec_register_emulator_plugin'",
                           path));
  }
#else
  void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  if (handle == nullptr) {
    const char* dlErr = dlerror();
    return err(DiagCode::IoError,
               std::format("failed to load emulator plugin '{}': {}", path,
                           dlErr ? dlErr : "unknown error"));
  }
  auto fn = reinterpret_cast<RegisterFn>(
      dlsym(handle, "xdec_register_emulator_plugin"));
  if (fn == nullptr) {
    dlclose(handle);
    return err(DiagCode::BadFormat,
               std::format("emulator plugin '{}' missing symbol "
                           "'xdec_register_emulator_plugin'",
                           path));
  }
#endif
  if (!fn(this)) {
    return err(DiagCode::BadFormat,
               std::format("emulator plugin '{}' registration failed", path));
  }
  return ok();
}

Result<std::unique_ptr<IEmulator>> EmulatorRegistry::create(
    std::string_view backendName, const spec::SpecEngine& engine) {
  std::string_view resolved =
      (backendName.empty() || backendName == "auto") ? "xdec" : backendName;

  EmulatorFactory factory;
  {
    std::lock_guard<std::mutex> lock(registryMutex());
    for (const Entry& e : entries_) {
      if (e.name == resolved) {
        factory = e.factory;
        break;
      }
    }
  }

  if (!factory && resolved == "unicorn") {
    const std::string pluginPath = defaultPluginPath("unicorn_exec");
    if (pluginPath.empty()) {
      return err(
          DiagCode::UnsupportedArch,
          "emulator backend 'unicorn' is not available (unicorn_exec plugin not found). "
          "Rebuild with -DXDEC_ENABLE_UNICORN=ON (with libunicorn installed) "
          "or use --emu-backend xdec.");
    }
    if (auto loaded = loadPlugin(pluginPath); !loaded) {
      return err(
          DiagCode::UnsupportedArch,
          std::format(
              "emulator backend 'unicorn' is not available ({}). "
              "Rebuild with -DXDEC_ENABLE_UNICORN=ON (with libunicorn installed) "
              "or use --emu-backend xdec.",
              loaded.error().message()));
    }
    std::lock_guard<std::mutex> lock(registryMutex());
    for (const Entry& e : entries_) {
      if (e.name == resolved) {
        factory = e.factory;
        break;
      }
    }
  }

  if (!factory) {
    return err(DiagCode::OutOfRange,
               std::format("unknown emulator backend '{}'", resolved));
  }
  return factory(engine);
}

Result<std::unique_ptr<IEmulator>> createEmulator(
    std::string_view backendName, const spec::SpecEngine& engine) {
  return EmulatorRegistry::instance().create(backendName, engine);
}

}  // namespace xdec::exec
