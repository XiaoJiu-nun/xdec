#pragma once

#include <vector>

#include "xdec/il/expr.h"
#include "xdec/il/function.h"
#include "xdec/pass/pass.h"

namespace xdec::passes::cfg_detail {

/// Concretizes resolved multi-target `IndirectBranch` blocks when incoming
/// predecessor edges uniquely determine individual targets (path splitting):
///
/// For a small dispatcher tail block `M` (`IndirectBranch -> {T0, T1, ...}`)
/// with no escaping SSA values and no calls/intrinsics, if `GuidedSymExecutor`
/// proves that predecessor edge `P -> M` always resolves to a single block
/// `T_p`, `P` is redirected to a specialized clone of `M` ending in direct
/// `Branch(T_p)` (with `M` itself reused for the last split predecessor when
/// all predecessors are splittable).
///
/// Returns true if any block or terminator was rewritten (with `rebuildEdges()`
/// and `simplifyTrivialPhis()` already run).
[[nodiscard]] bool splitResolvedIndirectPaths(pass::Context& context, il::Function& function,
                                              std::vector<il::ExprId>& discardedTargets);

}  // namespace xdec::passes::cfg_detail
