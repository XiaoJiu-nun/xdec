// Target-guided symbolic execution for unresolved indirect branches.
//
// When whole-function value sets (ImageEval), finite-set forward exploration
// (PathExplorer), and dominator-only backward slicing (SliceSolver) cannot
// resolve a `brind <expr>`, GuidedSymExecutor performs a bounded, CFG-guided
// forward symbolic walk from the function entry toward `targetBlock`:
//
//   1. Backward CFG reachability & hop-distance pruning: ignores blocks that
//      cannot reach `targetBlock` (and stack-canary mismatch arms by default),
//      prioritizing paths with shorter remaining distance to the target.
//   2. Hash-consed symbolic expression DAG (`SymExprPool`) with on-the-fly
//      constant folding, affine stack-offset normalization (`sp + off`), and
//      `ImageLoad` tracking for symbolic-address table lookups.
//   3. Path-sensitive `SymPathState`: resolves `Phi`s along the taken edge,
//      forwards symbolic local `Store` -> `Load` spills (including symbolic
//      stack-pointer bases), and maintains path constraints.
//   4. Feasibility pruning & concrete target enumeration: prunes provably
//      unsatisfiable `CondBranch` arms during exploration and enumerates
//      concrete target addresses via domain narrowing (unsigned/signed bounds,
//      affine-shifted range checks, KnownBits masks, exclusions) and concrete
//      evaluation backed by `ByteReader`.
//
// Zero external SMT dependencies.
#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xdec/analysis/entry_reg.h"
#include "xdec/il/function.h"
#include "xdec/support/reader.h"

namespace xdec::analysis {

/// Concrete initial state seed for concolic guided exploration (e.g., extracted
/// from `ExecSession::state()` or synthesized by branch negation).
struct GuidedSymSeed {
  std::unordered_map<std::string, uint64_t> regs;
  std::unordered_map<uint64_t, uint64_t> memQwords;
};

struct GuidedSymOptions {
  bool enabled = true;
  /// When false (default), skips stack-canary mismatch arms structurally.
  bool exploreCanaryFailPaths = false;
  /// Enables concolic seed-driven tracing & branch-flipping fallback when pure
  /// symbolic search hits budget/loop bounds or yields no targets.
  bool enableConcolic = true;
  /// Maximum number of path states popped from the guided frontier.
  unsigned maxStates = 512;
  /// Maximum number of blocks stepped along a single path.
  unsigned maxStepsPerPath = 512;
  /// Maximum times a single path may revisit the same block (loop cap).
  unsigned maxBlockRevisits = 8;
  /// Maximum concrete seed runs (user-supplied + synthesized via negation).
  unsigned maxConcolicSeeds = 16;
  /// Maximum blocks stepped along one deterministic concolic trace.
  unsigned maxConcolicSteps = 1024;
  /// Maximum block revisits along one deterministic concolic trace (loops).
  unsigned maxConcolicBlockRevisits = 64;
  /// Optional concrete initial seeds for concolic execution.
  std::vector<GuidedSymSeed> seeds;
  /// Maximum symbolic leaf variables enumerated together per path.
  unsigned maxVariables = 4;
  /// Maximum candidate values per symbolic leaf variable.
  unsigned maxDomainPerVar = 64;
  /// Maximum total Cartesian-product evaluations per path.
  unsigned maxEvaluations = 256;
  /// Maximum symbolic DAG nodes allocated during one solve call.
  unsigned maxExprNodes = 32768;
  /// Optional explicit start block (defaults to `function.entryBlock()` when invalid).
  il::BlockId startBlock{};
};

struct GuidedSymResult {
  /// Sorted, deduplicated target addresses (non-zero; 4-byte aligned on AArch64).
  std::vector<uint64_t> targets;
  /// Per-predecessor solved target addresses (`cameFrom.index() -> sorted targets`)
  /// when arriving at `targetBlock` along that incoming edge.
  std::unordered_map<uint32_t, std::vector<uint64_t>> perPredecessorTargets;
  /// Incoming predecessors whose per-edge target set may be incomplete
  /// (solver aborted due to unbounded variables or evaluation budget).
  std::unordered_set<uint32_t> incompletePredecessors;
  /// Number of path states popped during guided exploration.
  unsigned statesExplored = 0;
  /// Number of conditional branch arms pruned by path-constraint infeasibility.
  unsigned prunedEdges = 0;
  /// Number of concolic concrete traces executed.
  unsigned concolicTraces = 0;
  /// True if the exploration state budget (`maxStates`) was reached.
  bool hitBudget = false;
  /// True when exploration covered every feasible path to `targetBlock` without
  /// truncation or unmodeled side effects, and every solver query succeeded.
  bool complete = false;
};

struct GuidedBranchTarget {
  il::BlockId block;
  il::ExprId expr;
};

/// Resolves feasible concrete targets for `targetExpr` at the end of
/// `targetBlock` using CFG-guided forward symbolic execution and built-in
/// domain-narrowed constraint solving.
[[nodiscard]] GuidedSymResult solveIndirectGuided(
    const il::Function& function, const ByteReader& reader, const EntryRegFacts* entryRegs,
    il::BlockId targetBlock, il::ExprId targetExpr, const GuidedSymOptions& options = {});

/// Jointly resolves multiple indirect-branch blocks in one bounded,
/// target-guided pass, sharing path exploration across all reachable targets.
[[nodiscard]] std::vector<GuidedSymResult> solveMultiIndirectGuided(
    const il::Function& function, const ByteReader& reader, const EntryRegFacts* entryRegs,
    std::span<const GuidedBranchTarget> branches, const GuidedSymOptions& options = {});

}  // namespace xdec::analysis
