// Targeted backward-slice solver for unresolved indirect branches.
//
// When whole-function value sets (ImageEval), structural jump-table matching,
// and forward path exploration (PathExplorer) cannot resolve a `brind <expr>`,
// SliceSolver works *backward* from the branch expression:
//
//   1. Extracts the minimal SSA def-use slice feeding `target`.
//   2. Walks the dominator tree upward to collect path conditions on edges
//      that uniquely reach `dispatchBlock`.
//   3. Narrows each symbolic leaf's domain using unsigned/signed bounds,
//      KnownBits bitmasks, and inequality exclusions.
//   4. When the narrowed Cartesian product of leaf domains is within budget,
//      concretely evaluates the path constraints and the target expression
//      (including image-backed `Load`s) to enumerate all feasible targets.
//
// Zero external SMT dependencies; sub-millisecond on typical dispatch slices.
#pragma once

#include <cstdint>
#include <vector>

#include "xdec/analysis/dominators.h"
#include "xdec/analysis/entry_reg.h"
#include "xdec/il/function.h"
#include "xdec/support/reader.h"

namespace xdec::analysis {

struct SliceSolverOptions {
  bool enabled = true;
  /// Maximum number of expression/value nodes in a backward slice.
  unsigned maxSliceNodes = 256;
  /// Maximum number of independent symbolic leaves to enumerate together.
  unsigned maxVariables = 4;
  /// Maximum candidate values per symbolic leaf before bailing out.
  unsigned maxDomainPerVar = 64;
  /// Maximum total Cartesian-product evaluations across all leaves.
  unsigned maxEvaluations = 256;
  /// Maximum dominator steps to walk upward for path constraints.
  unsigned maxDomSteps = 64;
};

struct SliceSolveResult {
  /// Sorted, deduplicated target addresses (non-zero, 4-byte aligned).
  std::vector<uint64_t> targets;
  /// True if the solver proved unsatisfiable constraints (0 feasible targets).
  bool unsat = false;
  /// Number of concrete assignments evaluated.
  unsigned evaluations = 0;
};

/// Resolves feasible concrete targets for `targetExpr` at the end of
/// `dispatchBlock` via targeted backward slicing and domain-narrowed concrete
/// evaluation.
[[nodiscard]] SliceSolveResult solveIndirectSlice(
    const il::Function& function, const Dominators& dominators, const ByteReader& reader,
    const EntryRegFacts* entryRegs, il::BlockId dispatchBlock, il::ExprId targetExpr,
    const SliceSolverOptions& options = {});

}  // namespace xdec::analysis
