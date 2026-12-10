// Generic IL expression & multi-op subgraph pattern matcher.
//
// Designed for protector-agnostic semantic pattern recognition on SSA IL
// (e.g., classifying devirtualized / deobfuscated VM handlers by their
// data-flow topology rather than fragile machine instruction sequences).
#pragma once

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "xdec/il/expr.h"
#include "xdec/il/function.h"
#include "xdec/il/op.h"

namespace xdec::analysis {

/// Fluent, composable pattern node matching an `il::ExprId` in SSA IL.
///
/// Named captures act as equality constraints: if the same capture name
/// appears multiple times within a pattern (or across multiple `OpPattern`s in
/// a `SubgraphPattern`), every occurrence must bind to the exact same `ExprId`,
/// constant, offset, or opcode.
class PatExpr {
 public:
  enum class Kind : uint8_t {
    Any,
    Const,
    ConstEq,
    Op,
    AnyBinOp,
    AnyUnaryOp,
    Load,
    AddOffset,
    AddConst,
    UnwrapCast,
    IndexedSlot,
  };

  struct Node {
    Kind kind = Kind::Any;
    il::ExprOp exprOp = il::ExprOp::Const;
    uint64_t constValue = 0;
    int64_t fixedOffset = 0;
    std::string capture;
    std::string opCapture;
    std::string offsetCapture;
    std::vector<PatExpr> children;
  };

  PatExpr() = default;
  explicit PatExpr(std::shared_ptr<const Node> node) : node_(std::move(node)) {}

  [[nodiscard]] static PatExpr any(std::string capture = {});
  [[nodiscard]] static PatExpr constant(std::string capture = {});
  [[nodiscard]] static PatExpr constantEq(uint64_t value, std::string capture = {});
  [[nodiscard]] static PatExpr op(il::ExprOp opcode,
                                  std::initializer_list<PatExpr> args,
                                  std::string capture = {});
  [[nodiscard]] static PatExpr anyBinOp(std::string opCapture, PatExpr lhs,
                                        PatExpr rhs, std::string capture = {});
  [[nodiscard]] static PatExpr anyUnaryOp(std::string opCapture, PatExpr arg,
                                          std::string capture = {});
  [[nodiscard]] static PatExpr load(PatExpr addr, std::string capture = {});
  [[nodiscard]] static PatExpr addOffset(PatExpr base, std::string offsetCapture,
                                         std::string capture = {});
  [[nodiscard]] static PatExpr addConst(PatExpr base, int64_t offset,
                                        std::string capture = {});
  [[nodiscard]] static PatExpr unwrapCast(PatExpr inner, std::string capture = {});
  [[nodiscard]] static PatExpr indexedSlot(PatExpr base, PatExpr index,
                                           std::string scaleCapture = {},
                                           std::string offsetCapture = {},
                                           std::string capture = {});

  [[nodiscard]] const Node* node() const noexcept { return node_.get(); }
  [[nodiscard]] explicit operator bool() const noexcept { return node_ != nullptr; }

 private:
  std::shared_ptr<const Node> node_;
};

/// Pattern matching one `il::Op` by opcode and operand patterns.
struct OpPattern {
  il::OpCode code = il::OpCode::Nop;
  std::vector<PatExpr> operands;
  std::string opCapture;
};

/// Named bindings produced by a successful subgraph match.
struct MatchBindings {
  std::unordered_map<std::string, il::ExprId> exprs;
  std::unordered_map<std::string, uint64_t> consts;
  std::unordered_map<std::string, int64_t> offsets;
  std::unordered_map<std::string, il::ExprOp> exprOps;
  std::unordered_map<std::string, il::OpId> ops;
};

/// Matches a set of `OpPattern`s (in any order within a block, without reusing
/// the same `OpId` twice) while sharing `MatchBindings` across all matched ops.
class SubgraphPattern {
 public:
  SubgraphPattern& addOp(OpPattern opPat);

  [[nodiscard]] bool matchBlock(const il::Function& fn, il::BlockId block,
                                MatchBindings& out) const;
  [[nodiscard]] std::vector<MatchBindings> findAllInBlock(
      const il::Function& fn, il::BlockId block,
      std::size_t maxResults = 16) const;
  [[nodiscard]] bool matchFunction(const il::Function& fn, MatchBindings& out,
                                   il::BlockId* matchedBlock = nullptr) const;

 private:
  std::vector<OpPattern> ops_;
};

/// Attempts to match a single `PatExpr` against `expr` in `fn`, updating
/// `bindings` on success (restoring `bindings` on failure).
[[nodiscard]] bool matchExprPattern(const il::Function& fn, il::ExprId expr,
                                    const PatExpr& pattern,
                                    MatchBindings& bindings);

/// High-level VM handler shapes recognized by built-in `SubgraphPattern` rules.
enum class VmHandlerKind : uint8_t {
  Unknown = 0,
  StackBinOp,
  StackUnaryOp,
  StackPushConst,
  StackPop,
  StackDup,
  StackSwap,
  StackLoadMem,
  StackStoreMem,
  RegBinOp,
  RegUnaryOp,
  RegMove,
  RegLoadConst,
  VmCondJump,
  VmCall,
  StackPushReg,
  StackCmp,
  StackLoadLocal,
  StackStoreLocal,
  StackAdj,
  RegBinOpImm,
  RegLoadMem,
  RegStoreMem,
  RegCast,
  RegCmp,
  RegFloatBinOp,
  VmJump,
  VmRet,
  VmSyscall,
  DispatcherOverhead,
};

struct VmBitfieldUse {
  uint32_t shift = 0;
  uint64_t mask = 0;
  std::string role;
};

struct VmHandlerMatch {
  VmHandlerKind kind = VmHandlerKind::Unknown;
  il::ExprOp aluOp = il::ExprOp::Const;
  il::BlockId block{};
  MatchBindings bindings;
  uint8_t confidence = 0;
  std::string note;
  std::vector<il::BlockId> sliceBlocks;
  std::vector<VmBitfieldUse> bitfields;
  std::vector<std::string> effects;
};

/// Human-readable name for a `VmHandlerKind`.
[[nodiscard]] std::string_view vmHandlerKindName(VmHandlerKind kind) noexcept;

/// Classifies a single block (e.g., one `case` arm of a VM dispatcher)
/// using generic Stack-VM and Register-VM `SubgraphPattern` templates.
[[nodiscard]] VmHandlerMatch classifyVmHandlerBlock(const il::Function& fn,
                                                    il::BlockId block);

/// Classifies a single-handler function (after SSA optimization) using
/// generic Stack-VM and Register-VM `SubgraphPattern` templates.
[[nodiscard]] VmHandlerMatch classifyVmHandler(const il::Function& fn);

}  // namespace xdec::analysis
