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

[[nodiscard]] bool globMatchCI(std::string_view pattern, std::string_view text) noexcept {
  std::size_t p = 0;
  std::size_t t = 0;
  std::size_t starP = std::string_view::npos;
  std::size_t starT = 0;
  while (t < text.size()) {
    if (p < pattern.size() &&
        (pattern[p] == '?' ||
         std::tolower(static_cast<unsigned char>(pattern[p])) ==
             std::tolower(static_cast<unsigned char>(text[t])))) {
      ++p;
      ++t;
    } else if (p < pattern.size() && pattern[p] == '*') {
      starP = p++;
      starT = t;
    } else if (starP != std::string_view::npos) {
      p = starP + 1;
      t = ++starT;
    } else {
      return false;
    }
  }
  while (p < pattern.size() && pattern[p] == '*') {
    ++p;
  }
  return p == pattern.size();
}

[[nodiscard]] bool matchesQueryCI(std::string_view hay, std::string_view needle) noexcept {
  if (needle.empty()) {
    return true;
  }
  if (needle.find('*') != std::string_view::npos ||
      needle.find('?') != std::string_view::npos) {
    return globMatchCI(needle, hay);
  }
  return hay.size() >= needle.size() &&
         std::search(hay.begin(), hay.end(), needle.begin(), needle.end(),
                     [](char a, char b) {
                       return std::tolower(static_cast<unsigned char>(a)) ==
                              std::tolower(static_cast<unsigned char>(b));
                     }) != hay.end();
}

[[nodiscard]] std::string defaultObjcPluginPath() {
  return xdec::defaultPluginPath("objc_libcxx");
}

}  // namespace

/// Times a CLI-only diagnostic (`--reuse-report`/`--emit-report`) as an
/// "emit" span, like decompileToC's own stages (see xdec/decompile/emit.h).
template <class Fn>
auto timed(std::string_view stage, Fn&& fn) {
  const xdec::obs::Span span{"emit", std::string{stage}};
  return std::forward<Fn>(fn)();
}

/// The driver's half of the run report, shared by observe and decompile.
[[nodiscard]] xdec::json::Value driverSection(const xdec::decompile::DriverReport& report,
                                              const xdec::il::Function& function) {
  return xdec::json::Value::object({
      {"stop", std::string{xdec::decompile::toString(report.stop)}},
      {"wind_down_reason", report.windDownReason},
      {"converged", report.converged},
      {"rounds", static_cast<uint64_t>(report.rounds)},
      {"settles", static_cast<uint64_t>(report.settles)},
      {"extra_entries", static_cast<uint64_t>(report.extraEntries.size())},
      {"blocks", static_cast<uint64_t>(function.blockCount())},
      {"ops", static_cast<uint64_t>(function.opCount())},
      {"exprs", static_cast<uint64_t>(function.exprCount())},
      {"unreachable_blocks", static_cast<uint64_t>(report.unreachableBlocks)},
      {"trace_covered", report.traceCovered},
      {"trace_instruction_addresses",
       static_cast<uint64_t>(report.traceInstructionCount)},
  });
}

/// "partial" for every way the driver can stop short of a fixpoint.
void recordDriverOutcome(const xdec::decompile::DriverReport& report) {
  RunContext* run = RunContext::current();
  if (run == nullptr) {
    return;
  }
  using xdec::decompile::DriverStop;
  if (report.traceCovered || report.stop == DriverStop::RoundCap ||
      report.stop == DriverStop::WindDown ||
      report.stop == DriverStop::StuckResolution) {
    run->setOutcome("partial");
  }
}

[[nodiscard]] std::string driverSummary(const xdec::decompile::DriverReport& report,
                                        std::size_t blocks) {
  using xdec::decompile::DriverStop;
  std::string why;
  switch (report.stop) {
    case DriverStop::RoundCap:
      why = " (round cap reached; coverage may be partial)";
      break;
    case DriverStop::WindDown:
      why = std::format(" (wound down on {}; coverage may be partial)", report.windDownReason);
      break;
    case DriverStop::StuckResolution:
      why = " (a resolved target never became a block; coverage may be partial)";
      break;
    case DriverStop::Converged:
    case DriverStop::NoDiscovery:
      break;
  }
  return std::format("driver: {} round(s), {} settle(s), {} extra entrie(s), {} block(s) total{}",
                     report.rounds, report.settles, report.extraEntries.size(), blocks, why);
}

/// Lifts a whole function by recursive descent and runs the pass pipeline
/// under the dump observer, so every pass's effect lands in a file pair
/// (NN-pass.il / .map) plus an index, instead of in a scrollback buffer.
///
/// With no real optimisation passes built in yet, the pipeline is whatever
/// --plugin brings; the command is the harness P7's passes plug into.
int commandObserve(std::string_view path, uint64_t address, std::span<const std::string_view> options) {
  xdec::il::Maturity target = xdec::il::Maturity::Lifted;
  std::filesystem::path outDir =
      std::filesystem::path{std::format("observe-{:x}", address)};
  std::vector<std::string> pluginPaths;
  RoundCap roundCap;

  for (std::size_t i = 0; i < options.size(); ++i) {
    const std::string_view option = options[i];
    const auto value = [&]() -> std::string_view {
      if (++i >= options.size()) {
        return {};
      }
      return options[i];
    };
    if (option == "--to") {
      const std::string_view text = value();
      if (!xdec::il::parseMaturity(text, target)) {
        printError("'{}' is not a maturity level", text);
        return 1;
      }
    } else if (option == "--out") {
      outDir = std::filesystem::path{std::string{value()}};
    } else if (option == "--rounds") {
      if (!parseRoundCap(value(), roundCap)) {
        printError("'{}' is not a usable round cap", value());
        return 1;
      }
    } else if (option == "--plugin") {
      pluginPaths.emplace_back(value());
    } else {
      printError("unknown observe option '{}'", option);
      return 1;
    }
  }

  auto session = ToolSession::openBinary(path);
  if (!session) {
    return reportError(session.error());
  }
  const BinaryImage& image = *session->image;
  const xdec::spec::SpecEngine& engine = *session->engine;

  const xdec::spec::ByteReader reader =
      [&image](uint64_t va, std::span<std::byte> out) { return image.read(va, out); };

  // Declaration order is load order reversed: the Plugin must outlive the
  // Registry that owns its passes, so it unloads only after they are destroyed
  // (see plugin/abi.h). Plugins are therefore declared first.
  std::vector<xdec::plugin::Plugin> plugins;
  xdec::pass::Registry registry;
  xdec::passes::registerBuiltinPasses(registry);
  for (const std::string& pluginPath : pluginPaths) {
    auto plugin = xdec::plugin::Plugin::load(pluginPath, registry);
    if (!plugin) {
      return reportError(plugin.error());
    }
    note("plugin: {} ({} pass(es) so far)", pluginPath, registry.size());
    plugins.push_back(std::move(*plugin));
  }

  xdec::pass::DumpObserver observer(outDir);
  xdec::decompile::DriverOptions driverOptions;
  driverOptions.target = target;
  driverOptions.observer = &observer;
  driverOptions.maxRounds = roundCap.value;
  driverOptions.extendWhileProving = !roundCap.pinned;
  driverOptions.memory = memoryFactsOf(image);
  if (const xdec::binary::Symbol* symbol = image.symbolAt(address);
      symbol != nullptr && symbol->size != 0) {
    driverOptions.fence = {address, address + symbol->size};
  }
  auto result = xdec::decompile::decompile(engine, reader, address, registry, driverOptions);
  if (!result) {
    return reportError(result.error());
  }
  if (observer.failure()) {
    return reportError(*observer.failure());
  }
  const xdec::il::Function& function = *result->function;
  note("{}", driverSummary(result->report, function.blockCount()));
  recordDriverOutcome(result->report);
  if (RunContext* run = RunContext::current(); run != nullptr) {
    run->setSection("observe",
                    xdec::json::Value::object({{"address", std::format("{:#x}", address)},
                                               {"input", std::string{path}},
                                               {"out_dir", outDir.string()},
                                               {"driver", driverSection(result->report, function)}}));
  }
  note("profile: {}", xdec::analysis::profile(function).format());
  note("observe dumps in '{}'", outDir.string());
  return 0;
}

/// Whether an address's first instruction disassembles like the start of an
/// AArch64 function: a stack frame going up (`sub sp`, a `stp`/`str` saving
/// callee-saved registers) or one of the landing-pad no-ops (BTI/PAC, or this
/// project's own obfuscator's `mov x17, x17` / `mov x16, x16`) that precede
/// one. Best-effort and deliberately permissive -- it exists to catch the
/// class of mistake decompiling `sub_627ac` in bc_lib made (an address pulled
/// from the middle of another function's jump table, decompiled as if it were
/// its own entry, which then discovers that whole table as if it were free
/// code -- see samples/manifest.json's sample_afRDLog comment for the real
/// entry), not to reject every real prologue this short list does not cover.
[[nodiscard]] bool looksLikePrologue(const xdec::spec::SpecEngine& engine,
                                     const BinaryImage& image, uint64_t address) {
  const unsigned width = engine.program().insnWidth / 8;
  std::vector<std::byte> buffer(width);
  if (!image.read(address, buffer)) {
    return true;  // unreadable is a different problem, not this check's to report
  }
  const auto insn = engine.decode(buffer, address);
  if (!insn.valid) {
    return true;
  }
  const std::string text = engine.disassemble(insn);
  static constexpr std::string_view kPrologueShapes[] = {
      "sub sp, sp", "[sp, #-",      "stp x19", "stp x20", "stp x21",
      "stp x22",    "stp x23",      "stp x24", "stp x25", "stp x26",
      "stp x27",    "stp x28",      "stp x29", "stp d",   "str d",
      "stp q",      "str x30",      "mov x17, x17", "mov x16, x16",
      "paciasp",    "pacibsp",      "bti ",
  };
  return std::ranges::any_of(
      kPrologueShapes, [&](std::string_view shape) { return text.find(shape) != std::string::npos; });
}

/// The lowest symbol address strictly above `address`, when the image has
/// one. Whatever the function at `address` is, it stops before the next thing
/// with a name -- which is a weaker statement than a symbol's recorded size,
/// and the only one available for an entry that has no symbol of its own.
[[nodiscard]] std::optional<uint64_t> nextSymbolAfter(const BinaryImage& image,
                                                      uint64_t address) {
  std::optional<uint64_t> best;
  for (const xdec::binary::Symbol& symbol : image.symbols()) {
    if (!symbol.defined || symbol.va <= address) {
      continue;
    }
    if (!best.has_value() || symbol.va < *best) {
      best = symbol.va;
    }
  }
  return best;
}

/// The full pipeline: discover and lift, resolve, recover variables,
/// structure, emit C. Supports single address, multiple addresses, `-s <sym>`,
/// and `--match <pattern> [--out-dir <dir>] [-j <threads>]` batch mode.
int commandDecompile(std::string_view path, std::span<const std::string_view> options) {
  std::filesystem::path outPath;
  std::filesystem::path outDir;
  std::filesystem::path enginePath;
  RoundCap roundCap;
  bool annotate = true;
  bool allowUnresolved = false;
  bool reuseReport = false;
  bool emitReport = false;
  bool dumpIl = false;
  std::vector<std::string> typeSources;
  std::vector<std::string> pluginPaths;
  std::vector<uint64_t> targetAddresses;
  std::vector<std::string> symbolQueries;
  std::string matchPattern;
  unsigned batchThreads = 0;
  std::string syscallSource{xdec::types::SyscallTable::defaultName()};
  std::string helpersHeader{"xdec_helpers.h"};
  bool indexedArgumentNames = true;
  bool securityHintsAsComments = true;
  bool verboseNotes = false;
  bool objcSyntax = true;
  bool defaultPlugins = true;
  bool jniAuto = false;
  xdec::emit::EmitLanguage language = xdec::emit::EmitLanguage::C;
  uint64_t maxSpan = 0;
  uint64_t discoveryCap = 0;
  xdec::analysis::PathExploreOptions pathExplore;
  xdec::analysis::GuidedSymOptions guidedSym;
  struct CallerSpec {
    uint64_t callerVa = 0;
    std::optional<uint64_t> callVa;
  };
  std::vector<CallerSpec> callerChain;
  std::vector<uint64_t> ipaRoots;
  bool ipaFromEntry = false;
  unsigned ipaDepth = 6;
  std::size_t ipaMaxFuncs = 128;
  for (std::size_t i = 0; i < options.size(); ++i) {
    const std::string_view option = options[i];
    const auto value = [&]() -> std::string_view {
      if (++i >= options.size()) {
        return {};
      }
      return options[i];
    };
    if (!option.starts_with("-")) {
      uint64_t parsedAddr = 0;
      if (!parseNumber(option, parsedAddr)) {
        printError("'{}' is not a valid address or option", option);
        return 1;
      }
      targetAddresses.push_back(parsedAddr);
    } else if (option == "-s" || option == "--symbol") {
      symbolQueries.emplace_back(value());
    } else if (option == "--match") {
      matchPattern = std::string{value()};
    } else if (option == "--out-dir") {
      outDir = std::filesystem::path{std::string{value()}};
    } else if (option == "-j" || option == "--threads") {
      uint64_t n = 0;
      if (!parseNumber(value(), n) || n == 0 || n > 64) {
        printError("'-j' requires a thread count in 1..64");
        return 1;
      }
      batchThreads = static_cast<unsigned>(n);
    } else if (option == "-o" || option == "--out") {
      outPath = std::filesystem::path{std::string{value()}};
    } else if (option == "--engine") {
      enginePath = std::filesystem::path{std::string{value()}};
    } else if (option == "--rounds") {
      if (!parseRoundCap(value(), roundCap)) {
        printError("'{}' is not a usable round cap", value());
        return 1;
      }
    } else if (option == "--no-annotate") {
      annotate = false;
    } else if (option == "--allow-unresolved") {
      allowUnresolved = true;
    } else if (option == "--reuse-report") {
      reuseReport = true;
    } else if (option == "--emit-report") {
      emitReport = true;
    } else if (option == "--dump-il") {
      dumpIl = true;
    } else if (option == "--max-span") {
      const std::string_view text = value();
      if (!parseNumber(text, maxSpan) || maxSpan == 0) {
        printError("'--max-span' takes a byte count above zero, not '{}'", text);
        return 1;
      }
    } else if (option == "--discovery-cap") {
      const std::string_view text = value();
      if (!parseNumber(text, discoveryCap) || discoveryCap == 0) {
        printError("'--discovery-cap' takes a target count above zero, not '{}'", text);
        return 1;
      }
    } else if (option == "--no-path-explore") {
      pathExplore.enabled = false;
    } else if (option == "--path-explore-max-paths") {
      const std::string_view text = value();
      uint64_t maxPaths = 0;
      if (!parseNumber(text, maxPaths) || maxPaths == 0) {
        printError("'--path-explore-max-paths' takes a count above zero, not '{}'", text);
        return 1;
      }
      pathExplore.maxPaths = static_cast<unsigned>(maxPaths);
    } else if (option == "--path-explore-canary-fail") {
      pathExplore.exploreCanaryFailPaths = true;
      guidedSym.exploreCanaryFailPaths = true;
    } else if (option == "--no-guided-sym") {
      guidedSym.enabled = false;
    } else if (option == "--no-concolic") {
      guidedSym.enableConcolic = false;
    } else if (option == "--guided-sym-max-states") {
      const std::string_view text = value();
      uint64_t maxStates = 0;
      if (!parseNumber(text, maxStates) || maxStates == 0) {
        printError("'--guided-sym-max-states' takes a count above zero, not '{}'", text);
        return 1;
      }
      guidedSym.maxStates = static_cast<unsigned>(maxStates);
    } else if (option == "--sym-seed") {
      const std::string_view spec = value();
      xdec::analysis::GuidedSymSeed seed;
      std::size_t pos = 0;
      while (pos < spec.size()) {
        const std::size_t comma = spec.find(',', pos);
        const std::string_view item =
            comma == std::string_view::npos ? spec.substr(pos) : spec.substr(pos, comma - pos);
        const std::size_t eq = item.find('=');
        uint64_t regVal = 0;
        if (eq == std::string_view::npos || eq == 0 ||
            !parseNumber(item.substr(eq + 1), regVal)) {
          printError("'--sym-seed' expects reg=value[,reg=value...], not '{}'", spec);
          return 1;
        }
        seed.regs[std::string{item.substr(0, eq)}] = regVal;
        if (comma == std::string_view::npos) {
          break;
        }
        pos = comma + 1;
      }
      guidedSym.seeds.push_back(std::move(seed));
    } else if (option == "--types") {
      typeSources.emplace_back(value());
    } else if (option == "--plugin") {
      pluginPaths.emplace_back(value());
    } else if (option == "--syscall-table") {
      const std::string_view text = value();
      syscallSource = text == "none" ? std::string{} : std::string{text};
    } else if (option == "--helpers-header") {
      const std::string_view text = value();
      helpersHeader = text == "none" ? std::string{} : std::string{text};
    } else if (option == "--arg-naming") {
      const std::string_view text = value();
      if (text == "indexed") {
        indexedArgumentNames = true;
      } else if (text == "reg") {
        indexedArgumentNames = false;
      } else {
        printError("'--arg-naming' takes 'indexed' or 'reg', not '{}'", text);
        return 1;
      }
    } else if (option == "--security-hints") {
      const std::string_view text = value();
      if (text == "comment") {
        securityHintsAsComments = true;
      } else if (text == "keep") {
        securityHintsAsComments = false;
      } else {
        printError("'--security-hints' takes 'comment' or 'keep', not '{}'", text);
        return 1;
      }
    } else if (option == "--verbose-notes") {
      verboseNotes = true;
    } else if (option == "--no-objc-syntax") {
      objcSyntax = false;
    } else if (option == "--no-default-plugins") {
      defaultPlugins = false;
    } else if (option == "--jni-auto") {
      jniAuto = true;
    } else if (option == "--lang") {
      const std::string_view text = value();
      if (text == "c") {
        language = xdec::emit::EmitLanguage::C;
      } else if (text == "objc" || text == "oc") {
        language = xdec::emit::EmitLanguage::Objc;
      } else {
        printError("'--lang' takes 'c' or 'objc', not '{}'", text);
        return 1;
      }
    } else if (option == "--caller") {
      const std::string_view specList = value();
      if (specList.empty()) {
        printError("'--caller' expects <callerVa>[@<callVa>][,...]");
        return 1;
      }
      std::size_t start = 0;
      while (start <= specList.size()) {
        const std::size_t comma = specList.find(',', start);
        const std::string_view item =
            comma == std::string_view::npos ? specList.substr(start)
                                            : specList.substr(start, comma - start);
        if (!item.empty()) {
          const std::size_t at = item.find('@');
          const std::string_view callerStr = at == std::string_view::npos ? item : item.substr(0, at);
          uint64_t callerVa = 0;
          if (!parseNumber(callerStr, callerVa)) {
            printError("invalid caller address '{}' in '--caller'", callerStr);
            return 1;
          }
          CallerSpec cs{.callerVa = callerVa, .callVa = std::nullopt};
          if (at != std::string_view::npos) {
            const std::string_view callStr = item.substr(at + 1);
            uint64_t callVa = 0;
            if (!parseNumber(callStr, callVa)) {
              printError("invalid call-site address '{}' in '--caller'", callStr);
              return 1;
            }
            cs.callVa = callVa;
          }
          callerChain.push_back(cs);
        }
        if (comma == std::string_view::npos) {
          break;
        }
        start = comma + 1;
      }
    } else if (option == "--ipa") {
      ipaFromEntry = true;
    } else if (option == "--ipa-root") {
      const std::string_view list = value();
      if (list.empty()) {
        printError("'--ipa-root' expects <va>[,<va2>...]");
        return 1;
      }
      std::size_t start = 0;
      while (start <= list.size()) {
        const std::size_t comma = list.find(',', start);
        const std::string_view item =
            comma == std::string_view::npos ? list.substr(start) : list.substr(start, comma - start);
        if (!item.empty()) {
          uint64_t rootVa = 0;
          if (!parseNumber(item, rootVa)) {
            printError("invalid root address '{}' in '--ipa-root'", item);
            return 1;
          }
          ipaRoots.push_back(rootVa);
        }
        if (comma == std::string_view::npos) {
          break;
        }
        start = comma + 1;
      }
    } else if (option == "--ipa-depth") {
      uint64_t n = 0;
      if (!parseNumber(value(), n) || n == 0 || n > 32) {
        printError("'--ipa-depth' expects an integer in 1..32");
        return 1;
      }
      ipaDepth = static_cast<unsigned>(n);
    } else if (option == "--ipa-max-funcs") {
      uint64_t n = 0;
      if (!parseNumber(value(), n) || n == 0 || n > 4096) {
        printError("'--ipa-max-funcs' expects an integer in 1..4096");
        return 1;
      }
      ipaMaxFuncs = static_cast<std::size_t>(n);
    } else {
      printError("unknown decompile option '{}'", option);
      return 1;
    }
  }

  if (targetAddresses.empty() && symbolQueries.empty() && matchPattern.empty()) {
    printError("decompile needs at least one address, -s <symbol>, or --match <pattern>");
    return 1;
  }

  SessionLoadOptions loadOptions;
  loadOptions.typeSources = typeSources;
  loadOptions.syscallSource = syscallSource;
  auto session = SessionContext::open(path, loadOptions);
  if (!session) {
    return reportError(session.error());
  }
  const BinaryImage& image = *session->image;
  const xdec::spec::SpecEngine& engine = *session->engine;
  const xdec::spec::ByteReader reader = session->reader();
  const auto* machoMeta =
      dynamic_cast<const xdec::binary::MachOMetadata*>(image.formatMetadata());

  const auto containsCI = [](std::string_view hay, std::string_view needle) {
    return matchesQueryCI(hay, needle);
  };
  if (machoMeta != nullptr) {
    XDEC_SPAN(idxSpan, "index", "objc");
    (void)machoMeta->objcMethodAt(image, targetAddresses.empty() ? 0 : targetAddresses[0]);
  }

  std::unordered_map<uint64_t, std::string> resolvedNames;
  for (const std::string& q : symbolQueries) {
    std::vector<std::pair<uint64_t, std::string>> exact;
    std::vector<std::pair<uint64_t, std::string>> partial;
    for (const auto& sym : image.symbols()) {
      if (!sym.defined || sym.kind != xdec::binary::SymbolKind::Function) {
        continue;
      }
      if (sym.name == q) {
        exact.emplace_back(sym.va, sym.name);
      } else if (containsCI(sym.name, q)) {
        partial.emplace_back(sym.va, sym.name);
      }
    }
    if (machoMeta != nullptr) {
      for (const auto& [impVa, info] : machoMeta->allObjcMethods(image)) {
        if (info.displayName == q || info.cName == q) {
          exact.emplace_back(impVa, info.displayName);
        } else if (containsCI(info.displayName, q) || containsCI(info.cName, q)) {
          partial.emplace_back(impVa, info.displayName);
        }
      }
    }
    if (exact.size() == 1) {
      targetAddresses.push_back(exact[0].first);
      resolvedNames[exact[0].first] = exact[0].second;
    } else if (!exact.empty()) {
      for (const auto& e : exact) {
        targetAddresses.push_back(e.first);
        resolvedNames[e.first] = e.second;
      }
    } else if (partial.size() == 1) {
      targetAddresses.push_back(partial[0].first);
      resolvedNames[partial[0].first] = partial[0].second;
    } else if (partial.empty()) {
      printError("no function matching symbol '{}'", q);
      return 1;
    } else {
      std::sort(partial.begin(), partial.end(),
                [](const auto& a, const auto& b) { return a.first < b.first; });
      printError("symbol '{}' is ambiguous ({} matches); specify an address or use --match:",
                 q, partial.size());
      for (std::size_t idx = 0; idx < std::min<std::size_t>(partial.size(), 15); ++idx) {
        printError("  0x{:x}  {}", partial[idx].first, partial[idx].second);
      }
      return 1;
    }
  }

  if (!matchPattern.empty()) {
    std::set<uint64_t> matchedSet;
    for (const auto& sym : image.symbols()) {
      if (sym.defined && sym.kind == xdec::binary::SymbolKind::Function &&
          containsCI(sym.name, matchPattern)) {
        if (matchedSet.insert(sym.va).second) {
          targetAddresses.push_back(sym.va);
          resolvedNames[sym.va] = sym.name;
        }
      }
    }
    if (machoMeta != nullptr) {
      for (const auto& [impVa, info] : machoMeta->allObjcMethods(image)) {
        if (containsCI(info.displayName, matchPattern) ||
            containsCI(info.cName, matchPattern)) {
          if (matchedSet.insert(impVa).second) {
            targetAddresses.push_back(impVa);
            resolvedNames[impVa] = info.displayName;
          }
        }
      }
    }
    if (targetAddresses.empty()) {
      printError("no functions match '{}'", matchPattern);
      return 1;
    }
    note("matched {} function(s) for '{}'", targetAddresses.size(), matchPattern);
  }

  // Plugins must outlive `registry` and `toCOptions.structure.astTransforms`
  // (see plugin/abi.h).
  if (defaultPlugins && image.format() == xdec::binary::BinaryFormat::MachO) {
    const bool already = std::any_of(pluginPaths.begin(), pluginPaths.end(), [](const std::string& p) {
      return p.find("objc_libcxx") != std::string::npos;
    });
    if (!already) {
      if (const std::string p = defaultObjcPluginPath(); !p.empty()) {
        pluginPaths.push_back(p);
      }
    }
  }
  if (defaultPlugins) {
    const bool alreadyOllvm =
        std::any_of(pluginPaths.begin(), pluginPaths.end(), [](const std::string& p) {
          return p.find("ollvm_deobf") != std::string::npos;
        });
    if (!alreadyOllvm) {
      if (const std::string p = xdec::defaultPluginPath("ollvm_deobf"); !p.empty()) {
        pluginPaths.push_back(p);
      }
    }
  }
  std::vector<xdec::plugin::Plugin> plugins;
  xdec::pass::Registry registry;
  xdec::passes::registerBuiltinPasses(registry);
  std::vector<xdec::emit::AstTransformFn> pluginAstTransforms;
  std::vector<xdec::emit::HlAstTransformFn> pluginHlTransforms;
  for (const std::string& pluginPath : pluginPaths) {
    auto plugin = xdec::plugin::Plugin::load(pluginPath, registry, &pluginAstTransforms,
                                             &pluginHlTransforms);
    if (!plugin) {
      return reportError(plugin.error());
    }
    note("plugin: {} ({} pass(es), {} ast transform(s))", pluginPath,
         plugin->registeredPasses(), plugin->registeredAstTransforms());
    plugins.push_back(std::move(*plugin));
  }

  const auto configureForAddress = [&](uint64_t address,
                                       xdec::decompile::DecompileToCOptions& toCOptions,
                                       std::optional<xdec::analysis::ExecutionCoverage>& cov) {
    xdec::decompile::DriverOptions driverOptions = session->driverOptions();
    driverOptions.target = xdec::il::Maturity::Vars;
    driverOptions.maxRounds = roundCap.value;
    driverOptions.extendWhileProving = !roundCap.pinned;
    driverOptions.sealUnresolvedBranches = allowUnresolved;
    driverOptions.maxDiscoveryPerBranch = static_cast<std::size_t>(discoveryCap);
    driverOptions.pathExplore = pathExplore;
    driverOptions.guidedSym = guidedSym;
    if (!enginePath.empty()) {
      auto database = xdec::storage::Tracedb::open(enginePath);
      if (!database) {
        return database.error();
      }
      xdec::analysis::CoverageSelection selection;
      selection.functionTarget = address;
      selection.imageBase = image.memory().lowestAddress();
      auto loaded = xdec::analysis::ExecutionCoverage::load(*database, selection);
      if (!loaded) {
        return loaded.error();
      }
      if (loaded->invocations().empty()) {
        return xdec::Diag{xdec::DiagCode::BadFormat,
                          std::format("tracedb contains no invocation of {:#x}", address)};
      }
      cov.emplace(std::move(*loaded));
      driverOptions.executionCoverage = &*cov;
      driverOptions.pathExplore.enabled = false;
      driverOptions.guidedSym.enabled = false;
    }
    const xdec::binary::Symbol* entrySymbol = image.symbolAt(address);
    const std::optional<std::pair<uint64_t, uint64_t>> unwindBounds =
        machoMeta != nullptr ? machoMeta->functionBoundsAt(image, address) : std::nullopt;
    const bool knownUnwindEntry = unwindBounds.has_value() && unwindBounds->first == address;
    const bool sized = entrySymbol != nullptr && entrySymbol->size != 0;
    if (enginePath.empty() && maxSpan != 0) {
      driverOptions.fence = {address, address + maxSpan, /*enforce=*/true};
    } else if (enginePath.empty() && sized) {
      driverOptions.fence = {address, address + entrySymbol->size};
    } else if (enginePath.empty()) {
      std::optional<uint64_t> upper = nextSymbolAfter(image, address);
      if (knownUnwindEntry) {
        upper = upper.has_value() ? std::min(*upper, unwindBounds->second)
                                  : unwindBounds->second;
      } else if (machoMeta != nullptr) {
        if (const std::optional<uint64_t> nextUnwind =
                machoMeta->nextUnwindFunctionAfter(image, address)) {
          upper = upper.has_value() ? std::min(*upper, *nextUnwind) : *nextUnwind;
        }
      }
      if (upper.has_value()) {
        driverOptions.fence = {address, *upper};
      }
    }
    if (enginePath.empty() && maxSpan == 0 && entrySymbol == nullptr && !knownUnwindEntry &&
        !looksLikePrologue(engine, image, address)) {
      warn("{:#x} has no symbol and its first instruction does not look like a "
           "function prologue; if this address is inside another function's body (a "
           "jump-table target, say) rather than a real entry, discovery has no function "
           "size to stay inside and this run may pull in unrelated code",
           address);
    }
    if (enginePath.empty()) {
      driverOptions.isTailCall = [&image, &engine, machoMeta, &reader,
                                  entryAddr = address, unwindBounds, knownUnwindEntry](
                                     uint64_t /*branchVa*/, uint64_t target) -> bool {
        if (target == entryAddr) {
          return false;
        }
        if (xdec::analysis::pltGotSlot(reader, target).has_value()) {
          return true;
        }
        uint64_t dest = target;
        for (unsigned hop = 0; hop < 4; ++hop) {
          std::array<std::byte, 4> bytes{};
          if (!reader(dest, std::span<std::byte>{bytes})) {
            break;
          }
          const uint32_t w =
              static_cast<uint32_t>(static_cast<uint8_t>(bytes[0])) |
              (static_cast<uint32_t>(static_cast<uint8_t>(bytes[1])) << 8) |
              (static_cast<uint32_t>(static_cast<uint8_t>(bytes[2])) << 16) |
              (static_cast<uint32_t>(static_cast<uint8_t>(bytes[3])) << 24);
          if ((w & 0xfc000000u) != 0x14000000u) {
            break;
          }
          const uint32_t imm26 = w & 0x03ffffffu;
          const int32_t sext = static_cast<int32_t>(imm26 << 6) >> 6;
          dest = dest + static_cast<uint64_t>(static_cast<int64_t>(sext) << 2);
        }
        if (dest == entryAddr) {
          return false;
        }
        if (const auto* sym = image.symbolAt(dest);
            sym != nullptr && sym->kind == xdec::binary::SymbolKind::Function) {
          return true;
        }
        if (machoMeta != nullptr) {
          if (machoMeta->objcMethodAt(image, dest).has_value()) {
            return true;
          }
          if (const auto b = machoMeta->functionBoundsAt(image, dest);
              b.has_value() && b->first == dest) {
            return true;
          }
        }
        if (knownUnwindEntry &&
            (dest < unwindBounds->first || dest >= unwindBounds->second) &&
            looksLikePrologue(engine, image, dest)) {
          return true;
        }
        return false;
      };
    }
    toCOptions.driver = driverOptions;
    toCOptions.profile = &session->profile;
    toCOptions.structure.astTransforms = pluginAstTransforms;
    toCOptions.emit.annotateBlocks = annotate;
    toCOptions.emit.symbols = session->symbols();
    toCOptions.emit.addresses = session->addresses();
    toCOptions.emit.imageReader = session->reader();
    toCOptions.emit.entryRegs =
        session->entryRegFacts().empty() ? nullptr : &session->entryRegFacts();
    toCOptions.emit.helpersHeader = helpersHeader;
    toCOptions.emit.indexedArgumentNames = indexedArgumentNames;
    toCOptions.emit.securityHintsAsComments = securityHintsAsComments;
    toCOptions.emit.verboseNotes = verboseNotes;
    toCOptions.emit.objcSyntax = objcSyntax;
    toCOptions.emit.language = language;
    toCOptions.emit.hlTransforms = pluginHlTransforms;
    toCOptions.computeEmitRedundancy = emitReport;
    toCOptions.computeObfuscationProfile = emitReport;
    return xdec::Diag{xdec::DiagCode::Ok, ""};
  };

  if (targetAddresses.size() == 1 && outDir.empty()) {
    const uint64_t address = targetAddresses[0];
    std::optional<xdec::analysis::ExecutionCoverage> executionCoverage;
    std::optional<xdec::analysis::CallSiteFacts> callSiteFacts;
    std::optional<xdec::decompile::ProgramAnalysisResult> wpaResult;
    if (ipaFromEntry && ipaRoots.empty()) {
      if (machoMeta != nullptr) {
        ipaRoots = machoMeta->discoverEntryRoots(image);
      }
      if (ipaRoots.empty() && image.entryPoint() != 0) {
        ipaRoots.push_back(image.entryPoint());
      }
    }
    if (!ipaRoots.empty()) {
      xdec::decompile::ProgramAnalysisOptions wpaOpts;
      wpaOpts.driver = session->driverOptions();
      wpaOpts.driver.pathExplore = pathExplore;
      wpaOpts.driver.guidedSym = guidedSym;
      wpaOpts.maxDepth = ipaDepth;
      wpaOpts.maxFunctions = ipaMaxFuncs;
      wpaOpts.perFunctionRounds = std::min(roundCap.value, 4u);
      auto wpa = xdec::decompile::analyzeProgram(engine, reader, registry, ipaRoots, wpaOpts);
      if (!wpa) {
        return reportError(wpa.error());
      }
      const xdec::analysis::CallSiteFacts* targetFacts = wpa->factsFor(address);
      note("wpa: analyzed {} function(s), {} call edge(s), {} iteration(s); target {:#x} facts: {} mem, {} reg",
           wpa->functions.size(), wpa->edges.size(), wpa->iterations, address,
           targetFacts != nullptr ? targetFacts->memFacts().size() : 0,
           targetFacts != nullptr ? targetFacts->regFacts().size() : 0);
      wpaResult.emplace(std::move(*wpa));
    }
    if (!callerChain.empty()) {
      for (std::size_t ci = 0; ci < callerChain.size(); ++ci) {
        const CallerSpec& cs = callerChain[ci];
        xdec::decompile::DriverOptions callerOpts = session->driverOptions();
        callerOpts.target = xdec::il::Maturity::Resolved;
        callerOpts.maxRounds = std::min(roundCap.value, 4u);
        callerOpts.extendWhileProving = false;
        callerOpts.sealUnresolvedBranches = true;
        callerOpts.pathExplore = pathExplore;
        callerOpts.guidedSym = guidedSym;
        if (callSiteFacts.has_value()) {
          callerOpts.callSiteFacts = &*callSiteFacts;
        }
        auto callerRes =
            xdec::decompile::decompile(engine, reader, cs.callerVa, registry, callerOpts);
        if (!callerRes) {
          return reportError(callerRes.error());
        }
        const uint64_t nextCalleeVa =
            (ci + 1 < callerChain.size()) ? callerChain[ci + 1].callerVa : address;
        xdec::analysis::CallSiteFacts extracted =
            cs.callVa.has_value()
                ? xdec::analysis::extractCallSiteFacts(*callerRes->function, *cs.callVa)
                : xdec::analysis::extractCallSiteFactsForCallee(*callerRes->function, nextCalleeVa);
        note("caller {:#x} -> {:#x}: extracted {} mem fact(s), {} reg fact(s)",
             cs.callerVa, nextCalleeVa, extracted.memFacts().size(), extracted.regFacts().size());
        callSiteFacts.emplace(std::move(extracted));
      }
    }
    xdec::decompile::DecompileToCOptions toCOptions;
    const xdec::Diag cfgDiag = configureForAddress(address, toCOptions, executionCoverage);
    if (cfgDiag.code() != xdec::DiagCode::Ok) {
      return reportError(cfgDiag);
    }
    if (callSiteFacts.has_value() && !callSiteFacts->empty()) {
      toCOptions.driver.callSiteFacts = &*callSiteFacts;
    } else if (wpaResult.has_value()) {
      if (const xdec::analysis::CallSiteFacts* f = wpaResult->factsFor(address); f != nullptr) {
        toCOptions.driver.callSiteFacts = f;
      }
    }
    auto result = xdec::decompile::decompileToC(engine, reader, address, registry, toCOptions);
    if (!result) {
      return reportError(result.error());
    }
    const xdec::il::Function& function = *result->function;
    note("{}", driverSummary(result->driverReport, function.blockCount()));
    recordDriverOutcome(result->driverReport);
    if (reuseReport) {
      const xdec::analysis::ExpressionReuseReport reuse =
          timed("reuse-report", [&] { return xdec::analysis::analyzeExpressionReuse(function); });
      print("reuse: {} exact duplicate(s), {} structural duplicate(s)",
            reuse.count(xdec::analysis::ReuseKind::ExactDuplicate),
            reuse.count(xdec::analysis::ReuseKind::StructuralDuplicate));
      if (!reuse.findings.empty()) {
        print("{}", reuse.format(function));
      }
    }
    if (dumpIl) {
      print("{}", xdec::il::print(function));
    }
    if (emitReport && result->report.emitRedundancy) {
      print("emit-report: {}", result->report.emitRedundancy->format());
    }
    if (emitReport && result->report.obfuscationProfile) {
      print("profile: {}", result->report.obfuscationProfile->format());
    }
    if (emitReport) {
      const auto regions = xdec::analysis::findDispatchRegions(function);
      std::size_t totalSites = 0;
      for (const auto& region : regions) {
        totalSites += region.sites.size();
      }
      print("dispatch-regions: {} region(s), {} site(s) total", regions.size(), totalSites);
      for (std::size_t i = 0; i < regions.size(); ++i) {
        const auto& region = regions[i];
        print("  region[{}]: table=0x{:x} stride={} entryBits={} clamp={} sites={} sharedTail={}",
              i, region.tableBase, region.tableStride, region.tableEntryBits,
              region.clampBound ? std::format("0x{:x}/0x{:x}", *region.clampBound,
                                              *region.clampReplacement)
                                : std::string("none"),
              region.sites.size(), region.sharedTail.has_value());
        const auto nest = xdec::analysis::buildDispatchNestGraph(function, region);
        print("    nest: roots={} depth={} nested={}", nest.roots.size(), nest.maxDepth,
              nest.nestedSiteCount);
      }
    }
    note("emit: {} argument(s), {} local(s), {} temp(s), {} labeled block(s)",
         result->variables.arguments().size(), result->variables.locals().size(),
         result->variables.temps().size(), result->structured.labeled.size());
    if (RunContext* run = RunContext::current(); run != nullptr) {
      std::vector<xdec::json::Value> stages;
      for (const auto& stage : result->report.stageTimings) {
        stages.push_back(xdec::json::Value::object(
            {{"stage", std::string{stage.stage}},
             {"ms", static_cast<int64_t>(stage.elapsed.count())}}));
      }
      std::error_code sizeError;
      const auto inputSize = std::filesystem::file_size(std::filesystem::path{path}, sizeError);
      run->setSection(
          "decompile",
          xdec::json::Value::object({
              {"address", std::format("{:#x}", address)},
              {"input", std::string{path}},
              {"input_bytes", static_cast<uint64_t>(sizeError ? 0 : inputSize)},
              {"output", outPath.string()},
              {"output_bytes", static_cast<uint64_t>(result->cSource.size())},
              {"driver", driverSection(result->driverReport, function)},
              {"emit", xdec::json::Value::object({
                           {"arguments", static_cast<uint64_t>(result->variables.arguments().size())},
                           {"locals", static_cast<uint64_t>(result->variables.locals().size())},
                           {"temps", static_cast<uint64_t>(result->variables.temps().size())},
                           {"labeled_blocks",
                            static_cast<uint64_t>(result->structured.labeled.size())},
                           {"stages", xdec::json::Value::array(std::move(stages))},
                       })},
          }));
    }
    if (outPath.empty()) {
      print("{}", result->cSource);
    } else {
      std::ofstream stream(outPath, std::ios::binary | std::ios::trunc);
      if (!stream) {
        printError("cannot open '{}' for writing", outPath.string());
        return 1;
      }
      stream << result->cSource;
      note("wrote '{}' ({} bytes)", outPath.string(), result->cSource.size());
    }
    if (jniAuto) {
      const auto jniEntries = xdec::analysis::extractRegisterNatives(
          function, toCOptions.driver.memory, reader);
      note("jni-auto: discovered {} registered native method(s)", jniEntries.size());
      if (!jniEntries.empty()) {
        xdec::types::TypeDatabase jniDb =
            toCOptions.driver.types != nullptr ? *toCOptions.driver.types
                                               : xdec::types::TypeDatabase{};
        std::unordered_map<uint64_t, std::string> jniNames;
        for (const auto& entry : jniEntries) {
          note("  jni-auto: {}{} @ {:#x}", entry.name, entry.signature, entry.fnVa);
          jniNames[entry.fnVa] = entry.name;
          const std::string decl = xdec::analysis::jniSignatureToHdecl(entry.name, entry.signature);
          if (!decl.empty()) {
            (void)xdec::types::parseHeader(decl, jniDb);
          }
        }
        std::string appended;
        for (const auto& entry : jniEntries) {
          xdec::decompile::DecompileToCOptions jniOpts;
          if (configureForAddress(entry.fnVa, jniOpts, executionCoverage).code() !=
              xdec::DiagCode::Ok) {
            continue;
          }
          jniOpts.driver.types = &jniDb;
          jniOpts.emit.types = &jniDb;
          const auto baseNames = jniOpts.driver.names;
          jniOpts.driver.names = [&jniNames, baseNames](uint64_t va) -> xdec::pass::SymbolName {
            if (const auto it = jniNames.find(va); it != jniNames.end()) {
              return xdec::pass::SymbolName{it->second, true};
            }
            return baseNames ? baseNames(va) : xdec::pass::SymbolName{};
          };
          const auto baseSym = jniOpts.emit.symbols;
          jniOpts.emit.symbols = [&jniNames, baseSym](uint64_t va) -> xdec::emit::SymbolRef {
            if (const auto it = jniNames.find(va); it != jniNames.end()) {
              xdec::emit::SymbolRef ref;
              ref.name = it->second;
              ref.isFunction = true;
              return ref;
            }
            return baseSym ? baseSym(va) : xdec::emit::SymbolRef{};
          };
          auto subRes = xdec::decompile::decompileToC(engine, reader, entry.fnVa, registry, jniOpts);
          if (!subRes) {
            printError("[jni-auto {:#x} {}] {}", entry.fnVa, entry.name, subRes.error().format());
            continue;
          }
          if (!outDir.empty()) {
            std::filesystem::create_directories(outDir);
            std::string cleanName = entry.name;
            for (char& ch : cleanName) {
              if (std::isalnum(static_cast<unsigned char>(ch)) == 0 && ch != '_') {
                ch = '_';
              }
            }
            const std::filesystem::path fpath =
                outDir / std::format("0x{:x}_{}.c", entry.fnVa, cleanName);
            std::ofstream subStream(fpath, std::ios::binary | std::ios::trunc);
            if (subStream) {
              subStream << subRes->cSource;
              note("  wrote '{}' ({} bytes)", fpath.string(), subRes->cSource.size());
            }
          } else {
            appended += std::format("\n// === JNI: {}{} @ {:#x} ===\n{}\n",
                                    entry.name, entry.signature, entry.fnVa, subRes->cSource);
          }
        }
        if (!appended.empty()) {
          if (outPath.empty()) {
            print("{}", appended);
          } else {
            std::ofstream stream(outPath, std::ios::binary | std::ios::app);
            if (stream) {
              stream << appended;
              note("appended {} JNI method(s) to '{}'", jniEntries.size(), outPath.string());
            }
          }
        }
      }
    }
    return 0;
  }

  // Multi-address / batch parallel decompile mode.
  if (!outDir.empty()) {
    std::error_code mkErr;
    std::filesystem::create_directories(outDir, mkErr);
    if (mkErr) {
      printError("cannot create output directory '{}': {}", outDir.string(), mkErr.message());
      return 1;
    }
  }
  const auto sanitizeFilename = [](std::string_view name) {
    std::string out;
    out.reserve(std::min<std::size_t>(name.size(), 64));
    for (std::size_t i = 0; i < name.size() && out.size() < 64; ++i) {
      const char ch = name[i];
      const auto uc = static_cast<unsigned char>(ch);
      out.push_back((std::isalnum(uc) != 0 || ch == '_' || ch == '-') ? ch : '_');
    }
    return out.empty() ? std::string{"fn"} : out;
  };

  unsigned workers = batchThreads;
  if (workers == 0) {
    const unsigned hw = std::thread::hardware_concurrency();
    workers = std::min<unsigned>(
        hw == 0 ? 4u : std::min(hw, 8u),
        static_cast<unsigned>(std::max<std::size_t>(1, targetAddresses.size())));
  }
  workers = std::max(1u, workers);

  std::atomic<std::size_t> nextIndex{0};
  std::atomic<std::size_t> okCount{0};
  std::atomic<std::size_t> failCount{0};
  std::mutex ioMutex;

  const auto runBatchWorker = [&](xdec::pass::Registry& workerRegistry) {
    for (;;) {
      const std::size_t idx = nextIndex.fetch_add(1, std::memory_order_relaxed);
      if (idx >= targetAddresses.size()) {
        break;
      }
      const uint64_t address = targetAddresses[idx];
      std::optional<xdec::analysis::ExecutionCoverage> cov;
      xdec::decompile::DecompileToCOptions toCOptions;
      const xdec::Diag cfgDiag = configureForAddress(address, toCOptions, cov);
      if (cfgDiag.code() != xdec::DiagCode::Ok) {
        std::lock_guard<std::mutex> lock(ioMutex);
        printError("[{:#x}] {}", address, cfgDiag.format());
        failCount.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      auto result =
          xdec::decompile::decompileToC(engine, reader, address, workerRegistry, toCOptions);
      if (!result) {
        std::lock_guard<std::mutex> lock(ioMutex);
        printError("[{:#x}] {}", address, result.error().format());
        failCount.fetch_add(1, std::memory_order_relaxed);
        continue;
      }
      okCount.fetch_add(1, std::memory_order_relaxed);
      if (!outDir.empty()) {
        std::string label;
        if (const auto it = resolvedNames.find(address); it != resolvedNames.end()) {
          label = it->second;
        } else if (const auto* sym = image.symbolAt(address)) {
          label = sym->name;
        } else if (machoMeta != nullptr) {
          if (const auto m = machoMeta->objcMethodAt(image, address)) {
            label = m->displayName;
          }
        }
        const std::string fname =
            label.empty() ? std::format("sub_{:x}.c", address)
                          : std::format("0x{:x}_{}.c", address, sanitizeFilename(label));
        const std::filesystem::path fileOut = outDir / fname;
        std::lock_guard<std::mutex> lock(ioMutex);
        std::ofstream stream(fileOut, std::ios::binary | std::ios::trunc);
        if (!stream) {
          printError("cannot write '{}'", fileOut.string());
          failCount.fetch_add(1, std::memory_order_relaxed);
        } else {
          stream << result->cSource;
        }
      } else {
        std::lock_guard<std::mutex> lock(ioMutex);
        print("// === 0x{:x} ===", address);
        print("{}", result->cSource);
      }
    }
  };

  if (workers == 1) {
    runBatchWorker(registry);
  } else {
    // Each worker gets its own pass::Registry (built on the main thread before
    // spawning threads) so neither built-in nor plugin-supplied Pass instances
    // are shared across threads. `workerRegistries` outlives `pool` and is
    // destroyed before `plugins`, keeping plugin vtables valid until teardown.
    std::vector<xdec::pass::Registry> workerRegistries;
    workerRegistries.reserve(workers);
    workerRegistries.push_back(std::move(registry));
    for (unsigned t = 1; t < workers; ++t) {
      xdec::pass::Registry workerRegistry;
      xdec::passes::registerBuiltinPasses(workerRegistry);
      for (const std::string& pluginPath : pluginPaths) {
        auto plugin = xdec::plugin::Plugin::load(pluginPath, workerRegistry);
        if (!plugin) {
          return reportError(plugin.error());
        }
        plugins.push_back(std::move(*plugin));
      }
      workerRegistries.push_back(std::move(workerRegistry));
    }

    std::vector<std::thread> pool;
    pool.reserve(workers);
    for (unsigned t = 0; t < workers; ++t) {
      pool.emplace_back([&, t] { runBatchWorker(workerRegistries[t]); });
    }
    for (auto& th : pool) {
      th.join();
    }
  }
  note("decompile-batch: {} succeeded, {} failed (of {})", okCount.load(), failCount.load(),
       targetAddresses.size());
  return failCount.load() == 0 ? 0 : 1;
}

int commandVmScan(std::string_view path, std::span<const std::string_view> options) {
  std::optional<uint64_t> dispatcherAddr;
  std::string symbolName;
  std::optional<uint64_t> tableAddr;
  uint64_t tableCount = 0;
  uint64_t tableStride = 8;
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
  std::optional<uint64_t> bootstrapVa;
  uint64_t bcCount = 256;
  std::optional<uint32_t> bcWidth;
  std::string devirtOutPath;
  std::vector<std::string> pluginPaths;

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
      if (!parseNumber(v, tableStride) || (tableStride != 4 && tableStride != 8)) {
        printError("invalid --stride '{}' (expected 4 or 8)", v);
        return 1;
      }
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
    } else if (opt == "--json") {
      jsonOut = true;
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
          print("  table {:#010x}  stride={} n={:<4} uniq={:<4} {:<14} {}",
                t.tableVa, t.stride, t.count, t.uniqueTargets, t.sectionName, hint);
        }
      }
      return 0;
    }

    if (!disc.dispatchers.empty()) {
      dispatcherAddr = disc.dispatchers.front().va;
      if (disc.dispatchers.front().associatedTableVa.has_value()) {
        tableAddr = *disc.dispatchers.front().associatedTableVa;
        tableCount = disc.dispatchers.front().associatedTableCount;
        for (const auto& t : disc.tables) {
          if (t.tableVa == *tableAddr) {
            tableStride = t.stride;
            break;
          }
        }
      }
    } else if (!disc.tables.empty()) {
      tableAddr = disc.tables.front().tableVa;
      tableCount = disc.tables.front().count;
      tableStride = disc.tables.front().stride;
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
      } else {
        std::array<std::byte, 4> bytes{};
        if (!reader(slotVa, std::span<std::byte>(bytes))) continue;
        uint32_t raw = 0;
        for (std::size_t b = 0; b < 4; ++b) {
          raw |= static_cast<uint32_t>(static_cast<uint8_t>(bytes[b]))
                 << (b * 8);
        }
        targetVa = static_cast<uint64_t>(
            static_cast<int64_t>(base) + static_cast<int32_t>(raw));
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
    std::unordered_map<uint64_t, xdec::analysis::VmHandlerMatch> cache;
    for (const auto& [idx, targetVa] : slots) {
      auto [it, inserted] = cache.try_emplace(targetVa);
      if (inserted) {
        auto res = xdec::decompile::decompile(engine, reader, targetVa,
                                              registry, driverOpts);
        if (res && res->function) {
          it->second = xdec::analysis::analyzeVmHandlerFunction(*res->function);
        }
      }
      const auto& m = it->second;
      if (m.kind == xdec::analysis::VmHandlerKind::DispatcherOverhead) {
        ++result.overhead;
      } else if (m.kind == xdec::analysis::VmHandlerKind::Unknown) {
        ++result.unknown;
      } else {
        ++result.recognized;
      }
      result.entries.push_back(xdec::analysis::VmAnalyzedEntry{idx, targetVa, m});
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
            }
          }
        }

        if (cit->second.has_value()) {
          const auto newKind = cit->second->kind;
          const bool improves =
              forceDeep ||
              entry.match.kind == xdec::analysis::VmHandlerKind::Unknown ||
              (entry.match.kind ==
                   xdec::analysis::VmHandlerKind::DispatcherOverhead &&
               newKind != xdec::analysis::VmHandlerKind::DispatcherOverhead) ||
              (sliceHasOpaqueHole(entry.match) &&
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

  std::optional<std::string> devirtCode;
  if (devirtVa.has_value()) {
    xdec::devirt::LayeredByteReader layered(reader, driverOpts.memory);
    if (bootstrapVa.has_value()) {
      auto bootRes = xdec::devirt::RuntimeOracle::runBootstrap(
          engine, layered, *bootstrapVa, {}, 0x7fff0000ULL, 0xdeadbeef00ULL,
          200'000, &layered, true);
      if (!bootRes) {
        return reportError(bootRes.error());
      }
    }
    xdec::devirt::VmBytecodeLiftOptions bcOpts;
    bcOpts.entryVa = *devirtVa;
    bcOpts.maxInstructions = static_cast<std::size_t>(bcCount);
    bcOpts.memory = &layered;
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

}  // namespace xdec::cli
