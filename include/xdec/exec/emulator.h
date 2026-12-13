// Unified emulator abstraction supporting the built-in xdec_exec engine
// and optional pluggable backends (such as Unicorn).
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

#include "xdec/binary/image.h"
#include "xdec/exec/memory.h"
#include "xdec/exec/session.h"
#include "xdec/spec/engine.h"
#include "xdec/support/result.h"

namespace xdec::exec {

inline constexpr uint64_t kSyntheticHeapBase = 0x7ffc00000000ULL;
inline constexpr uint64_t kSyntheticHeapSize = 0x00200000ULL;  // 2 MiB

enum class EmulatorStop : uint8_t {
  Returned,
  StopAddress,
  InstructionBudget,
  CallBoundary,
  ExternalBranch,
  Fault,
  Unimplemented,
  Stopped,
};

[[nodiscard]] std::string_view toString(EmulatorStop stop) noexcept;

struct EmulatorRunConfig {
  /// Maximum instructions to execute (0 means default safety cap).
  uint64_t maxInstructions = 100000;
  /// Stop immediately if execution reaches any address in this set.
  std::unordered_set<uint64_t> stopAddresses;
  /// Stop when encountering a call (BL/BLR) instead of stepping into it.
  bool stopOnCall = false;
  /// When false and a call target lies inside the loaded image, redirect into
  /// the callee as an in-module call; when outside the image, stop or skip.
  bool followInImageCalls = true;
  /// Optional address window; branches leaving [codeLow, codeHigh) stop with
  /// ExternalBranch when codeHigh > codeLow.
  uint64_t codeLow = 0;
  uint64_t codeHigh = 0;
  /// When true, record executed instruction PCs in EmulatorRunResult::visitedPcs.
  bool recordVisitedPcs = false;
  /// When true, model common benign libc/POSIX calls (`getpagesize`,
  /// `pthread_mutex_lock/unlock`, `__cxa_guard_acquire/release`, `memcpy`,
  /// `memset`, `strlen`) inline instead of stopping at CallBoundary.
  bool enableLibcStubs = false;
  /// Optional shared block cache for XdecEmulator to amortize lifting across runs.
  ExecBlockCache* sharedBlockCache = nullptr;
};

struct EmulatorRunResult {
  EmulatorStop stop = EmulatorStop::Fault;
  uint64_t pc = 0;
  uint64_t instructions = 0;
  std::string detail;
  std::vector<MemoryRange> dirtyRanges;
  std::vector<uint64_t> visitedPcs;
};

/// Backend-agnostic concrete CPU + memory emulator interface.
///
/// The default backend (`xdec`) wraps xdec's own deterministic `ExecSession`,
/// requiring zero third-party dependencies and guaranteeing 100% semantic
/// parity with xdec's IL lifter. Optional external backends (e.g. Unicorn via
/// `plugins/unicorn_exec`) can implement this interface for high-throughput
/// JIT execution or extended ISA coverage.
class IEmulator {
 public:
  virtual ~IEmulator() = default;

  [[nodiscard]] virtual std::string_view backendName() const noexcept = 0;

  [[nodiscard]] virtual Result<void> map(uint64_t address, uint64_t size,
                                         MemoryPermission permissions) = 0;
  [[nodiscard]] virtual Result<void> protect(uint64_t address, uint64_t size,
                                             MemoryPermission permissions) = 0;
  [[nodiscard]] virtual Result<void> seedImage(
      const binary::BinaryImage& image) = 0;

  [[nodiscard]] virtual Result<void> readMem(uint64_t address,
                                             std::span<std::byte> out) const = 0;
  [[nodiscard]] virtual Result<void> writeMem(
      uint64_t address, std::span<const std::byte> bytes) = 0;

  [[nodiscard]] virtual Result<uint64_t> readReg(std::string_view name) const = 0;
  [[nodiscard]] virtual Result<void> writeReg(std::string_view name,
                                              uint64_t value) = 0;

  [[nodiscard]] virtual uint64_t pc() const noexcept = 0;
  virtual void setPc(uint64_t address) noexcept = 0;

  [[nodiscard]] virtual std::vector<MemoryRange> dirtyRanges() const = 0;
  virtual void clearDirty() = 0;

  [[nodiscard]] virtual EmulatorRunResult run(
      const EmulatorRunConfig& config) = 0;
};

/// Default built-in emulator backed by `xdec::exec::ExecSession`.
class XdecEmulator final : public IEmulator {
 public:
  explicit XdecEmulator(const spec::SpecEngine& engine);

  [[nodiscard]] std::string_view backendName() const noexcept override {
    return "xdec";
  }

  [[nodiscard]] Result<void> map(uint64_t address, uint64_t size,
                                 MemoryPermission permissions) override;
  [[nodiscard]] Result<void> protect(uint64_t address, uint64_t size,
                                     MemoryPermission permissions) override;
  [[nodiscard]] Result<void> seedImage(
      const binary::BinaryImage& image) override;

  [[nodiscard]] Result<void> readMem(uint64_t address,
                                     std::span<std::byte> out) const override;
  [[nodiscard]] Result<void> writeMem(
      uint64_t address, std::span<const std::byte> bytes) override;

  [[nodiscard]] Result<uint64_t> readReg(std::string_view name) const override;
  [[nodiscard]] Result<void> writeReg(std::string_view name,
                                      uint64_t value) override;

  [[nodiscard]] uint64_t pc() const noexcept override { return state_.pc(); }
  void setPc(uint64_t address) noexcept override { state_.setPc(address); }

  [[nodiscard]] std::vector<MemoryRange> dirtyRanges() const override {
    return memory_.dirtyRanges();
  }
  void clearDirty() override { memory_.clearDirty(); }

  [[nodiscard]] EmulatorRunResult run(
      const EmulatorRunConfig& config) override;

  [[nodiscard]] GuestAddressSpace& memory() noexcept { return memory_; }
  [[nodiscard]] MachineState& state() noexcept { return state_; }

 private:
  const spec::SpecEngine* engine_;
  GuestAddressSpace memory_;
  MachineState state_;
  const binary::BinaryImage* seededImage_ = nullptr;
  bool heapMapped_ = false;
  uint64_t heapCursor_ = kSyntheticHeapBase;
};

using EmulatorFactory =
    std::function<Result<std::unique_ptr<IEmulator>>(const spec::SpecEngine&)>;

/// Process-wide registry for emulator backends ("xdec" is always built-in;
/// optional plugins such as "unicorn" register themselves dynamically).
class EmulatorRegistry {
 public:
  static EmulatorRegistry& instance();

  void registerBackend(std::string name, EmulatorFactory factory);
  [[nodiscard]] bool hasBackend(std::string_view name) const;
  [[nodiscard]] std::vector<std::string> listBackends() const;

  /// Creates an emulator for `backendName` ("auto" or "" selects "xdec").
  /// If a non-built-in backend (e.g. "unicorn") is not yet registered, attempts
  /// to load the corresponding sibling plugin (`unicorn_exec`).
  [[nodiscard]] Result<std::unique_ptr<IEmulator>> create(
      std::string_view backendName, const spec::SpecEngine& engine);

  /// Explicitly loads an emulator plugin shared library exporting
  /// `xdec_register_emulator_plugin(void* registry)`.
  [[nodiscard]] Result<void> loadPlugin(const std::string& path);

 private:
  EmulatorRegistry();

  struct Entry {
    std::string name;
    EmulatorFactory factory;
  };
  mutable std::vector<Entry> entries_;
};

/// Convenience helper equivalent to `EmulatorRegistry::instance().create(...)`.
[[nodiscard]] Result<std::unique_ptr<IEmulator>> createEmulator(
    std::string_view backendName, const spec::SpecEngine& engine);

}  // namespace xdec::exec
