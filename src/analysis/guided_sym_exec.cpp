// Target-guided symbolic execution for unresolved indirect branches.
#include "xdec/analysis/guided_sym_exec.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <queue>
#include <span>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "xdec/analysis/dominators.h"
#include "xdec/analysis/stack_canary.h"
#include "xdec/analysis/stack_frame.h"
#include "xdec/il/ceval.h"
#include "xdec/obs/job.h"
#include "xdec/obs/log.h"
#include "xdec/obs/metrics.h"
#include "xdec/obs/span.h"
#include "xdec/support/bits.h"

namespace xdec::analysis {

XDEC_DEFINE_LOG_CATEGORY(guidedSymLog, "guided-sym")
XDEC_DEFINE_COUNTER(guidedSymStates, "guided_sym.states")
XDEC_DEFINE_COUNTER(guidedSymPruned, "guided_sym.pruned_edges")
XDEC_DEFINE_COUNTER(guidedSymConcolic, "guided_sym.concolic_traces")

namespace {

// ---------------------------------------------------------------------------
// Symbolic Expression DAG
// ---------------------------------------------------------------------------

struct SymId {
  uint32_t raw = kInvalid;
  static constexpr uint32_t kInvalid = ~uint32_t{0};

  [[nodiscard]] constexpr bool valid() const noexcept { return raw != kInvalid; }
  friend constexpr bool operator==(SymId a, SymId b) noexcept = default;
};

struct SymVarKey {
  enum class Kind : uint8_t { Value, EntryReg, Undef };
  Kind kind = Kind::Value;
  uint32_t id = 0;

  friend bool operator==(const SymVarKey&, const SymVarKey&) = default;
};

struct SymVarKeyHash {
  std::size_t operator()(const SymVarKey& k) const noexcept {
    return (static_cast<std::size_t>(k.kind) << 32) ^ std::hash<uint32_t>{}(k.id);
  }
};

enum class SymKind : uint8_t {
  Const,
  Var,
  Unary,
  Binary,
  Cast,
  Concat,
  Select,
  FlagDef,
  FlagCond,
  FlagBit,
  ImageLoad,
};

struct SymNode {
  SymKind kind = SymKind::Const;
  il::ExprOp op = il::ExprOp::Const;
  il::FlagOp flagOp = il::FlagOp::Add;
  il::ConditionCode cc = il::ConditionCode::Equal;
  unsigned width = 64;
  uint64_t imm = 0;  // Const value, bit offset, FlagBit index, or Load bytes
  SymVarKey var{};
  std::array<SymId, 3> ops{};
  uint8_t opCount = 0;

  friend bool operator==(const SymNode& a, const SymNode& b) noexcept = default;
};

struct SymNodeHash {
  std::size_t operator()(const SymNode& n) const noexcept {
    std::size_t h = static_cast<std::size_t>(n.kind);
    auto mix = [&](std::size_t v) {
      h ^= v + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    };
    mix(static_cast<std::size_t>(n.op));
    mix(static_cast<std::size_t>(n.flagOp));
    mix(static_cast<std::size_t>(n.cc));
    mix(n.width);
    mix(static_cast<std::size_t>(n.imm));
    mix(SymVarKeyHash{}(n.var));
    mix(n.opCount);
    for (uint8_t i = 0; i < n.opCount; ++i) {
      mix(n.ops[i].raw);
    }
    return h;
  }
};

[[nodiscard]] bool evalUnaryConst(il::ExprOp op, unsigned width, uint64_t a, uint64_t& out) {
  switch (op) {
    case il::ExprOp::Neg:
      out = zeroExtend(0ULL - a, width);
      return true;
    case il::ExprOp::Not:
      out = zeroExtend(~a, width);
      return true;
    case il::ExprOp::Clz:
      out = a == 0 ? width
                   : static_cast<unsigned>(std::countl_zero(zeroExtend(a, width))) -
                         (64 - width);
      return true;
    case il::ExprOp::Ctz:
      out = a == 0 ? width : static_cast<unsigned>(std::countr_zero(zeroExtend(a, width)));
      return true;
    case il::ExprOp::PopCount:
      out = static_cast<uint64_t>(std::popcount(zeroExtend(a, width)));
      return true;
    case il::ExprOp::ByteSwap: {
      if (width != 16 && width != 32 && width != 64) {
        return false;
      }
      const unsigned bytes = width / 8;
      uint64_t r = 0;
      for (unsigned b = 0; b < bytes; ++b) {
        r |= ((a >> (b * 8)) & 0xFFULL) << ((bytes - 1 - b) * 8);
      }
      out = r;
      return true;
    }
    case il::ExprOp::BitReverse: {
      uint64_t r = 0;
      const uint64_t v = zeroExtend(a, width);
      for (unsigned i = 0; i < width; ++i) {
        if ((v >> i) & 1ULL) {
          r |= uint64_t{1} << (width - 1 - i);
        }
      }
      out = r;
      return true;
    }
    default:
      return false;
  }
}

[[nodiscard]] bool evalBinaryConst(il::ExprOp op, unsigned width, unsigned opWidth, uint64_t a,
                                   uint64_t b, uint64_t& out) {
  switch (op) {
    case il::ExprOp::Add: out = zeroExtend(a + b, width); return true;
    case il::ExprOp::Sub: out = zeroExtend(a - b, width); return true;
    case il::ExprOp::Mul: out = zeroExtend(a * b, width); return true;
    case il::ExprOp::DivU:
      out = b == 0 ? 0 : zeroExtend(a / b, width);
      return true;
    case il::ExprOp::RemU:
      out = b == 0 ? 0 : zeroExtend(a % b, width);
      return true;
    case il::ExprOp::DivS: {
      const int64_t sa = signExtend(a, width);
      const int64_t sb = signExtend(b, width);
      if (sb == 0) {
        out = 0;
      } else if (sa == std::numeric_limits<int64_t>::min() && sb == -1) {
        out = zeroExtend(static_cast<uint64_t>(sa), width);
      } else {
        out = zeroExtend(static_cast<uint64_t>(sa / sb), width);
      }
      return true;
    }
    case il::ExprOp::RemS: {
      const int64_t sa = signExtend(a, width);
      const int64_t sb = signExtend(b, width);
      if (sb == 0) {
        out = 0;
      } else if (sa == std::numeric_limits<int64_t>::min() && sb == -1) {
        out = 0;
      } else {
        out = zeroExtend(static_cast<uint64_t>(sa % sb), width);
      }
      return true;
    }
    case il::ExprOp::And: out = zeroExtend(a & b, width); return true;
    case il::ExprOp::Or: out = zeroExtend(a | b, width); return true;
    case il::ExprOp::Xor: out = zeroExtend(a ^ b, width); return true;
    case il::ExprOp::Shl:
      out = b >= width ? 0 : zeroExtend(a << b, width);
      return true;
    case il::ExprOp::ShrU:
      out = b >= width ? 0 : zeroExtend(zeroExtend(a, width) >> b, width);
      return true;
    case il::ExprOp::ShrS: {
      const int64_t s = signExtend(a, width);
      const uint64_t sh = b >= width ? (width - 1) : b;
      out = zeroExtend(static_cast<uint64_t>(s >> sh), width);
      return true;
    }
    case il::ExprOp::RotR:
      out = rotateRight(a, width, static_cast<unsigned>(b));
      return true;
    case il::ExprOp::RotL:
      out = rotateLeft(a, width, static_cast<unsigned>(b));
      return true;
    case il::ExprOp::CmpEq: out = (a == b) ? 1 : 0; return true;
    case il::ExprOp::CmpNe: out = (a != b) ? 1 : 0; return true;
    case il::ExprOp::CmpLtU: out = (a < b) ? 1 : 0; return true;
    case il::ExprOp::CmpLeU: out = (a <= b) ? 1 : 0; return true;
    case il::ExprOp::CmpLtS:
      out = (signExtend(a, opWidth) < signExtend(b, opWidth)) ? 1 : 0;
      return true;
    case il::ExprOp::CmpLeS:
      out = (signExtend(a, opWidth) <= signExtend(b, opWidth)) ? 1 : 0;
      return true;
    default:
      return false;
  }
}

class SymExprPool {
 public:
  explicit SymExprPool(unsigned maxNodes) : maxNodes_(maxNodes) {}

  [[nodiscard]] bool exhausted() const noexcept { return nodes_.size() >= maxNodes_; }

  [[nodiscard]] const SymNode& get(SymId id) const { return nodes_[id.raw]; }

  [[nodiscard]] bool isConst(SymId id, uint64_t& out) const noexcept {
    if (!id.valid()) {
      return false;
    }
    const SymNode& n = nodes_[id.raw];
    if (n.kind == SymKind::Const) {
      out = n.imm;
      return true;
    }
    return false;
  }

  SymId mkConst(unsigned width, uint64_t val) {
    const unsigned w = clampWidth(width);
    SymNode n;
    n.kind = SymKind::Const;
    n.op = il::ExprOp::Const;
    n.width = w;
    n.imm = zeroExtend(val, w);
    return intern(n);
  }

  SymId mkVar(SymVarKey key, unsigned width) {
    SymNode n;
    n.kind = SymKind::Var;
    n.op = il::ExprOp::Value;
    n.width = clampWidth(width);
    n.var = key;
    return intern(n);
  }

  SymId mkUnary(il::ExprOp op, unsigned width, SymId a) {
    if (!a.valid()) {
      return SymId{};
    }
    const unsigned w = clampWidth(width);
    uint64_t ca = 0;
    if (isConst(a, ca)) {
      uint64_t folded = 0;
      if (evalUnaryConst(op, w, ca, folded)) {
        return mkConst(w, folded);
      }
    }
    const SymNode& na = get(a);
    if ((op == il::ExprOp::Not && na.kind == SymKind::Unary && na.op == il::ExprOp::Not) ||
        (op == il::ExprOp::Neg && na.kind == SymKind::Unary && na.op == il::ExprOp::Neg)) {
      return na.ops[0];
    }
    SymNode n;
    n.kind = SymKind::Unary;
    n.op = op;
    n.width = w;
    n.ops[0] = a;
    n.opCount = 1;
    return intern(n);
  }

  SymId mkBinary(il::ExprOp op, unsigned width, SymId a, SymId b) {
    if (!a.valid() || !b.valid()) {
      return SymId{};
    }
    const unsigned w = clampWidth(width);
    uint64_t ca = 0;
    uint64_t cb = 0;
    const bool aConst = isConst(a, ca);
    const bool bConst = isConst(b, cb);
    if (aConst && bConst) {
      uint64_t folded = 0;
      if (evalBinaryConst(op, w, get(a).width, ca, cb, folded)) {
        return mkConst(w, folded);
      }
    }

    // Canonicalize `Sub(x, const)` -> `Add(x, -const)` so stack/offset arithmetic unifies.
    if (op == il::ExprOp::Sub && bConst) {
      return mkBinary(il::ExprOp::Add, w, a, mkConst(w, 0ULL - cb));
    }

    // Put constants on the right for commutative operations.
    if (aConst && !bConst &&
        (op == il::ExprOp::Add || op == il::ExprOp::Mul || op == il::ExprOp::And ||
         op == il::ExprOp::Or || op == il::ExprOp::Xor || op == il::ExprOp::CmpEq ||
         op == il::ExprOp::CmpNe)) {
      std::swap(a, b);
      return mkBinary(op, w, a, b);
    }

    // Algebraic identities & affine constant reassociation.
    if (bConst) {
      switch (op) {
        case il::ExprOp::Add:
          if (cb == 0) {
            return a;
          }
          if (const SymNode& na = get(a);
              na.kind == SymKind::Binary && na.op == il::ExprOp::Add) {
            uint64_t c1 = 0;
            if (isConst(na.ops[1], c1)) {
              return mkBinary(il::ExprOp::Add, w, na.ops[0], mkConst(w, c1 + cb));
            }
          }
          break;
        case il::ExprOp::Mul:
          if (cb == 0) return mkConst(w, 0);
          if (cb == 1) return a;
          break;
        case il::ExprOp::And:
          if (cb == 0) return mkConst(w, 0);
          if (cb == lowMask(w)) return a;
          if (const SymNode& na = get(a);
              na.kind == SymKind::Binary && na.op == il::ExprOp::And) {
            uint64_t c1 = 0;
            if (isConst(na.ops[1], c1)) {
              return mkBinary(il::ExprOp::And, w, na.ops[0], mkConst(w, c1 & cb));
            }
          }
          break;
        case il::ExprOp::Or:
          if (cb == 0) return a;
          if (cb == lowMask(w)) return mkConst(w, lowMask(w));
          break;
        case il::ExprOp::Xor:
          if (cb == 0) return a;
          if (const SymNode& na = get(a);
              na.kind == SymKind::Binary && na.op == il::ExprOp::Xor) {
            uint64_t c1 = 0;
            if (isConst(na.ops[1], c1)) {
              return mkBinary(il::ExprOp::Xor, w, na.ops[0], mkConst(w, c1 ^ cb));
            }
          }
          break;
        case il::ExprOp::Shl:
        case il::ExprOp::ShrU:
        case il::ExprOp::ShrS:
        case il::ExprOp::RotL:
        case il::ExprOp::RotR:
          if (cb == 0) return a;
          break;
        default:
          break;
      }
    }

    if (a == b) {
      switch (op) {
        case il::ExprOp::Sub:
        case il::ExprOp::Xor:
        case il::ExprOp::CmpNe:
        case il::ExprOp::CmpLtU:
        case il::ExprOp::CmpLtS:
          return mkConst(w, 0);
        case il::ExprOp::CmpEq:
        case il::ExprOp::CmpLeU:
        case il::ExprOp::CmpLeS:
          return mkConst(1, 1);
        case il::ExprOp::And:
        case il::ExprOp::Or:
          return a;
        default:
          break;
      }
    }

    SymNode n;
    n.kind = SymKind::Binary;
    n.op = op;
    n.width = w;
    n.ops[0] = a;
    n.ops[1] = b;
    n.opCount = 2;
    return intern(n);
  }

  SymId mkCast(il::ExprOp op, unsigned width, SymId a, uint32_t imm = 0) {
    if (!a.valid()) {
      return SymId{};
    }
    const unsigned w = clampWidth(width);
    const SymNode& na = get(a);
    uint64_t ca = 0;
    if (isConst(a, ca)) {
      switch (op) {
        case il::ExprOp::ZExt:
        case il::ExprOp::Trunc:
        case il::ExprOp::Bitcast:
          return mkConst(w, zeroExtend(ca, w));
        case il::ExprOp::SExt:
          return mkConst(w, signExtendTo(ca, na.width, w));
        case il::ExprOp::Extract:
          return mkConst(w, extractBits(ca, imm, w));
        default:
          break;
      }
    }
    if ((op == il::ExprOp::ZExt || op == il::ExprOp::Trunc || op == il::ExprOp::Bitcast) &&
        na.width == w) {
      return a;
    }
    if (op == il::ExprOp::Extract && imm == 0) {
      if (na.width == w) {
        return a;
      }
      if (w < na.width) {
        return mkCast(il::ExprOp::Trunc, w, a, 0);
      }
    }
    if (op == il::ExprOp::Trunc && na.kind == SymKind::Cast && na.op == il::ExprOp::ZExt) {
      const SymId inner = na.ops[0];
      const unsigned innerW = get(inner).width;
      if (w <= innerW) {
        return mkCast(il::ExprOp::Trunc, w, inner, 0);
      }
    }
    SymNode n;
    n.kind = SymKind::Cast;
    n.op = op;
    n.width = w;
    n.imm = imm;
    n.ops[0] = a;
    n.opCount = 1;
    return intern(n);
  }

  SymId mkConcat(unsigned width, SymId hi, SymId lo) {
    if (!hi.valid() || !lo.valid()) {
      return SymId{};
    }
    const unsigned w = clampWidth(width);
    uint64_t ch = 0;
    uint64_t cl = 0;
    if (isConst(hi, ch) && isConst(lo, cl)) {
      const unsigned loW = get(lo).width;
      const uint64_t combined = loW >= 64 ? cl : ((ch << loW) | cl);
      return mkConst(w, combined);
    }
    SymNode n;
    n.kind = SymKind::Concat;
    n.op = il::ExprOp::Concat;
    n.width = w;
    n.ops[0] = hi;
    n.ops[1] = lo;
    n.opCount = 2;
    return intern(n);
  }

  SymId mkSelect(unsigned width, SymId cond, SymId t, SymId f) {
    if (!cond.valid() || !t.valid() || !f.valid()) {
      return SymId{};
    }
    uint64_t cc = 0;
    if (isConst(cond, cc)) {
      return cc != 0 ? t : f;
    }
    if (t == f) {
      return t;
    }
    SymNode n;
    n.kind = SymKind::Select;
    n.op = il::ExprOp::Select;
    n.width = clampWidth(width);
    n.ops[0] = cond;
    n.ops[1] = t;
    n.ops[2] = f;
    n.opCount = 3;
    return intern(n);
  }

  SymId mkFlagDef(il::FlagOp flagOp, unsigned flagWidth, std::span<const SymId> ops) {
    if (ops.empty() || ops.size() > 3) {
      return SymId{};
    }
    bool allConst = true;
    std::array<il::ConcreteValue, 3> cops{};
    for (std::size_t i = 0; i < ops.size(); ++i) {
      if (!ops[i].valid()) {
        return SymId{};
      }
      uint64_t cv = 0;
      if (isConst(ops[i], cv)) {
        cops[i] = il::ConcreteValue{cv, 0};
      } else {
        allConst = false;
      }
    }
    if (allConst) {
      const uint8_t nzcv = il::evalFlagDef(
          flagOp, flagWidth, std::span<const il::ConcreteValue>(cops).subspan(0, ops.size()));
      // Store folded NZCV inside a FlagDef? Keep FlagDef Const marker via a 4-bit Const:
      // FlagCond/FlagBit handle Const child directly if needed, or just encode as Const(4, nzcv).
      return mkConst(4, nzcv);
    }
    SymNode n;
    n.kind = SymKind::FlagDef;
    n.op = il::ExprOp::FlagDef;
    n.flagOp = flagOp;
    n.width = clampWidth(flagWidth);
    n.opCount = static_cast<uint8_t>(ops.size());
    for (std::size_t i = 0; i < ops.size(); ++i) {
      n.ops[i] = ops[i];
    }
    return intern(n);
  }

  SymId mkFlagCond(SymId flagDef, il::ConditionCode cc) {
    if (!flagDef.valid()) {
      return SymId{};
    }
    uint64_t nzcv = 0;
    if (isConst(flagDef, nzcv)) {
      return mkConst(1, il::evalCondition(cc, static_cast<uint8_t>(nzcv)) ? 1 : 0);
    }
    SymNode n;
    n.kind = SymKind::FlagCond;
    n.op = il::ExprOp::FlagCond;
    n.cc = cc;
    n.width = 1;
    n.ops[0] = flagDef;
    n.opCount = 1;
    return intern(n);
  }

  SymId mkFlagBit(SymId flagDef, unsigned bitIdx) {
    if (!flagDef.valid()) {
      return SymId{};
    }
    uint64_t nzcv = 0;
    if (isConst(flagDef, nzcv)) {
      return mkConst(1, ((nzcv >> bitIdx) & 1ULL) != 0 ? 1 : 0);
    }
    SymNode n;
    n.kind = SymKind::FlagBit;
    n.op = il::ExprOp::FlagBit;
    n.imm = bitIdx;
    n.width = 1;
    n.ops[0] = flagDef;
    n.opCount = 1;
    return intern(n);
  }

  SymId mkImageLoad(SymId addr, unsigned bytes, unsigned width) {
    if (!addr.valid()) {
      return SymId{};
    }
    SymNode n;
    n.kind = SymKind::ImageLoad;
    n.width = clampWidth(width);
    n.imm = bytes;
    n.ops[0] = addr;
    n.opCount = 1;
    return intern(n);
  }

 private:
  [[nodiscard]] static unsigned clampWidth(unsigned w) noexcept {
    return w == 0 ? 64u : std::min(w, 64u);
  }

  SymId intern(const SymNode& node) {
    if (const auto it = table_.find(node); it != table_.end()) {
      return it->second;
    }
    if (nodes_.size() >= maxNodes_) {
      return SymId{};
    }
    const SymId id{static_cast<uint32_t>(nodes_.size())};
    nodes_.push_back(node);
    table_.emplace(node, id);
    return id;
  }

  unsigned maxNodes_;
  std::vector<SymNode> nodes_;
  std::unordered_map<SymNode, SymId, SymNodeHash> table_;
};

// ---------------------------------------------------------------------------
// Symbolic Memory & Path State
// ---------------------------------------------------------------------------

struct MemKey {
  SymId base;  // invalid() means constant global address
  int64_t offset = 0;

  friend bool operator==(const MemKey&, const MemKey&) = default;
};

struct MemKeyHash {
  std::size_t operator()(const MemKey& k) const noexcept {
    return (static_cast<std::size_t>(k.base.raw) * 0x9e3779b97f4a7c15ULL) ^
           std::hash<int64_t>{}(k.offset);
  }
};

struct MemEntry {
  SymId value;
  unsigned bytes = 0;
};

struct PathConstraint {
  SymId cond;
  bool expected = true;
  bool fromIndirectBranch = false;
};

[[nodiscard]] MemKey decomposeAddr(const SymExprPool& pool, SymId addr) {
  uint64_t c = 0;
  if (pool.isConst(addr, c)) {
    return MemKey{SymId{}, static_cast<int64_t>(c)};
  }
  const SymNode& n = pool.get(addr);
  if (n.kind == SymKind::Binary && n.op == il::ExprOp::Add) {
    uint64_t off = 0;
    if (pool.isConst(n.ops[1], off)) {
      return MemKey{n.ops[0], static_cast<int64_t>(off)};
    }
  }
  return MemKey{addr, 0};
}

[[nodiscard]] bool rangesOverlap(int64_t a, unsigned aBytes, int64_t b, unsigned bBytes) noexcept {
  // Use __int128 when available or unsigned difference check to avoid signed overflow.
  const uint64_t ua = static_cast<uint64_t>(a);
  const uint64_t ub = static_cast<uint64_t>(b);
  const int64_t diff = static_cast<int64_t>(ua - ub);
  if (diff >= 0) {
    return static_cast<uint64_t>(diff) < bBytes;
  }
  return static_cast<uint64_t>(-diff) < aBytes;
}

[[nodiscard]] bool containsSym(const SymExprPool& pool, SymId root, SymId needle) {
  if (!root.valid() || !needle.valid()) {
    return false;
  }
  std::vector<std::pair<SymId, unsigned>> stack;
  std::unordered_set<uint32_t> visited;
  stack.emplace_back(root, 0u);
  visited.insert(root.raw);
  while (!stack.empty()) {
    const auto [cur, depth] = stack.back();
    stack.pop_back();
    if (cur == needle) {
      return true;
    }
    if (depth >= 48 || visited.size() >= 4096) {
      continue;
    }
    const SymNode& n = pool.get(cur);
    for (uint8_t i = 0; i < n.opCount; ++i) {
      const SymId child = n.ops[i];
      if (child.valid() && visited.insert(child.raw).second) {
        stack.emplace_back(child, depth + 1);
      }
    }
  }
  return false;
}

[[nodiscard]] bool isSelectOfConsts(const SymExprPool& pool, SymId id, unsigned depth = 0) {
  if (!id.valid() || depth > 16) {
    return false;
  }
  const SymNode& n = pool.get(id);
  if (n.kind == SymKind::Const) {
    return true;
  }
  if (n.kind == SymKind::Select) {
    return isSelectOfConsts(pool, n.ops[1], depth + 1) &&
           isSelectOfConsts(pool, n.ops[2], depth + 1);
  }
  return false;
}

class SymPathState {
 public:
  SymPathState(const il::Function& fn, const ByteReader& reader, const EntryRegFacts* entryRegs,
               SymExprPool& pool, std::optional<SymId> spVar)
      : fn_(&fn), reader_(&reader), entryRegs_(entryRegs), pool_(&pool), spVar_(spVar) {}

  [[nodiscard]] unsigned blockVisits(il::BlockId b) const {
    const auto it = blockVisits_.find(b.index());
    return it == blockVisits_.end() ? 0 : it->second;
  }

  void markVisited(il::BlockId b) { ++blockVisits_[b.index()]; }

  [[nodiscard]] SymId eval(il::ExprId exprId) {
    std::unordered_map<uint32_t, SymId> memo;
    return evalRec(exprId, memo, 0);
  }

  void bindPhi(il::ValueId id, il::ExprId incoming) {
    const SymId val = eval(incoming);
    if (val.valid()) {
      values_[id.index()] = val;
    } else {
      values_.erase(id.index());
    }
  }

  void bindPhiUnknown(il::ValueId id, il::Type type) {
    const unsigned w = type.isScalarInteger() ? type.bits() : 64u;
    const SymId var = pool_->mkVar(SymVarKey{SymVarKey::Kind::Value, id.index()}, w);
    if (var.valid()) {
      values_[id.index()] = var;
    }
  }

  void bindSymbolicValue(il::ValueId id, il::Type type) {
    if (!id.valid()) {
      return;
    }
    const unsigned w = type.isScalarInteger() ? type.bits() : 64u;
    const SymId var = pool_->mkVar(SymVarKey{SymVarKey::Kind::Value, id.index()}, w);
    if (var.valid()) {
      values_[id.index()] = var;
    }
  }

  void recordStore(il::ExprId addrExpr, il::Type type, il::ExprId valExpr) {
    if (!type.isScalarInteger() || type.bits() > 64 || (type.bits() % 8) != 0) {
      mem_.clear();
      return;
    }
    const unsigned bytes = type.bits() / 8;
    const SymId addr = eval(addrExpr);
    const SymId val = eval(valExpr);
    if (!addr.valid() || !val.valid()) {
      mem_.clear();
      return;
    }

    const MemKey key = decomposeAddr(*pool_, addr);
    if (spVar_.has_value() && containsSym(*pool_, val, *spVar_)) {
      spEscaped_ = true;
    }
    const bool isStack = spVar_.has_value() && key.base == *spVar_;
    const bool isGlobalConst = !key.base.valid();

    if (!isStack && !isGlobalConst) {
      // Unknown symbolic pointer could alias stack or global slots: drop everything
      // other than exact same-base non-overlapping entries, or clear conservatively.
      for (auto it = mem_.begin(); it != mem_.end();) {
        if (it->first.base == key.base &&
            !rangesOverlap(it->first.offset, it->second.bytes, key.offset, bytes)) {
          ++it;
        } else {
          it = mem_.erase(it);
        }
      }
      mem_[key] = MemEntry{val, bytes};
      return;
    }

    // Stack and constant global slots do not alias each other; invalidate only
    // overlapping entries on the same base (plus any unknown symbolic base entries).
    for (auto it = mem_.begin(); it != mem_.end();) {
      if (it->first.base == key.base) {
        if (rangesOverlap(it->first.offset, it->second.bytes, key.offset, bytes)) {
          it = mem_.erase(it);
        } else {
          ++it;
        }
      } else {
        const bool otherIsStack = spVar_.has_value() && it->first.base == *spVar_;
        const bool otherIsGlobal = !it->first.base.valid();
        if (otherIsStack || otherIsGlobal) {
          ++it;  // Disjoint domains (stack vs global).
        } else {
          it = mem_.erase(it);  // Unknown base might have aliased.
        }
      }
    }
    mem_[key] = MemEntry{val, bytes};
  }

  void bindLoad(il::ValueId id, il::Type type, il::ExprId addrExpr) {
    if (!type.isScalarInteger() || type.bits() > 64 || (type.bits() % 8) != 0) {
      bindSymbolicValue(id, type);
      return;
    }
    const unsigned width = type.bits();
    const unsigned bytes = width / 8;
    const SymId addr = eval(addrExpr);
    if (!addr.valid()) {
      bindSymbolicValue(id, type);
      return;
    }

    const MemKey key = decomposeAddr(*pool_, addr);
    if (const auto exact = mem_.find(key); exact != mem_.end() && exact->second.bytes == bytes) {
      values_[id.index()] = exact->second.value;
      return;
    }

    // Check enclosing wider local store on the exact same base (little-endian slice).
    for (const auto& [k, entry] : mem_) {
      const uint64_t rel = static_cast<uint64_t>(key.offset) - static_cast<uint64_t>(k.offset);
      if (k.base == key.base && entry.bytes > bytes && key.offset >= k.offset &&
          rel < entry.bytes && rel + bytes <= entry.bytes) {
        const unsigned bitOffset = static_cast<unsigned>(rel) * 8u;
        const SymId sliced = pool_->mkCast(il::ExprOp::Extract, width, entry.value, bitOffset);
        if (sliced.valid()) {
          values_[id.index()] = sliced;
          return;
        }
      }
    }

    // Check if an un-matched overlapping local store may alias `addr`.
    const bool isStack = spVar_.has_value() && key.base == *spVar_;
    const bool isGlobalConst = !key.base.valid();
    const bool spDerived =
        isStack || (spVar_.has_value() && containsSym(*pool_, addr, *spVar_));
    if (spDerived && !isStack) {
      // Dynamic stack indexing (e.g. `sp + idx*8`) is never backed by static image bytes.
      bindSymbolicValue(id, type);
      return;
    }
    // Constant-derived addresses (Const or Select over Consts) cannot alias stack slots.
    const bool pureConstDerived = isSelectOfConsts(*pool_, addr);
    for (const auto& [k, entry] : mem_) {
      if (k.base == key.base && rangesOverlap(k.offset, entry.bytes, key.offset, bytes)) {
        bindSymbolicValue(id, type);
        return;
      }
      const bool otherIsStack = spVar_.has_value() && k.base == *spVar_;
      const bool otherIsGlobal = !k.base.valid();
      if (isStack) {
        // Unescaped fixed stack slots do not alias global slots or non-sp pointers.
        if (!otherIsStack && !otherIsGlobal &&
            (spEscaped_ || (spVar_.has_value() && containsSym(*pool_, k.base, *spVar_)))) {
          bindSymbolicValue(id, type);
          return;
        }
        continue;
      }
      if (isGlobalConst || pureConstDerived) {
        // Constant-only addresses (including `Select(cond, 0x7f..., 0x7f...)`)
        // cannot alias stack slots or disjoint heap/struct writes.
        if (!isGlobalConst && otherIsGlobal) {
          bindSymbolicValue(id, type);
          return;
        }
        continue;
      }
      if (!otherIsStack && !otherIsGlobal) {
        // An unknown-base local store may alias another symbolic address.
        bindSymbolicValue(id, type);
        return;
      }
      // Symbolic non-stack address (e.g. `0x8000 + idx * 8`):
      // Disjoint from stack slots unless `sp` escaped; may alias local global stores.
      if (otherIsGlobal || (otherIsStack && spEscaped_)) {
        bindSymbolicValue(id, type);
        return;
      }
    }

    // Unstored stack slot is never backed by the static disk image.
    if (isStack) {
      bindSymbolicValue(id, type);
      return;
    }

    // Constant address: defer image byte reading to `ImageLoad` when mapped so
    // `targetSym` evaluates static tables/pointers while `CondBranch`es over
    // mutable `.bss`/`.data` globals are not prematurely pruned as constants.
    if (isGlobalConst) {
      std::array<std::byte, 8> buf{};
      if ((*reader_)(static_cast<uint64_t>(key.offset), std::span<std::byte>(buf).subspan(0, bytes))) {
        const SymId imgLoad = pool_->mkImageLoad(addr, bytes, width);
        if (imgLoad.valid()) {
          values_[id.index()] = imgLoad;
          return;
        }
      }
      bindSymbolicValue(id, type);
      return;
    }

    // Symbolic non-stack address with no aliasing local writes: represent as ImageLoad
    // so concrete index enumeration can read jump-table entries through `reader_`.
    const SymId imgLoad = pool_->mkImageLoad(addr, bytes, width);
    if (imgLoad.valid()) {
      values_[id.index()] = imgLoad;
    } else {
      bindSymbolicValue(id, type);
    }
  }

  std::vector<PathConstraint> constraints;
  unsigned steps = 0;
  bool unmodeledEffect = false;

 private:
  [[nodiscard]] SymId evalRec(il::ExprId exprId, std::unordered_map<uint32_t, SymId>& memo,
                              unsigned depth) {
    if (depth > 96 || !exprId.valid() || !fn_->hasExpr(exprId) || pool_->exhausted()) {
      return SymId{};
    }
    if (const auto it = memo.find(exprId.index()); it != memo.end()) {
      return it->second;
    }
    const il::Expr& e = fn_->expr(exprId);
    if (e.type.isInteger() && e.type.bits() > 64) {
      return SymId{};
    }
    const unsigned width = e.type.isInteger() ? e.type.bits() : 64u;
    SymId res;

    switch (e.op) {
      case il::ExprOp::Const:
        res = pool_->mkConst(width, e.immediate);
        break;
      case il::ExprOp::Undef:
        res = pool_->mkVar(SymVarKey{SymVarKey::Kind::Undef, exprId.index()}, width);
        break;
      case il::ExprOp::EntryReg: {
        const il::RegId reg{static_cast<uint32_t>(e.immediate)};
        if (entryRegs_ != nullptr && fn_->registers().contains(reg)) {
          if (const auto v = entryRegs_->resolve(fn_->registers().nameOf(reg))) {
            res = pool_->mkConst(width, *v);
            break;
          }
        }
        res = pool_->mkVar(SymVarKey{SymVarKey::Kind::EntryReg, reg.index()}, width);
        break;
      }
      case il::ExprOp::Value: {
        const il::ValueId vid{static_cast<uint32_t>(e.immediate)};
        if (const auto it = values_.find(vid.index()); it != values_.end()) {
          res = it->second;
        } else {
          res = pool_->mkVar(SymVarKey{SymVarKey::Kind::Value, vid.index()}, width);
        }
        break;
      }
      case il::ExprOp::Neg:
      case il::ExprOp::Not:
      case il::ExprOp::Clz:
      case il::ExprOp::Ctz:
      case il::ExprOp::PopCount:
      case il::ExprOp::ByteSwap:
      case il::ExprOp::BitReverse:
        res = pool_->mkUnary(e.op, width, evalRec(e.operands[0], memo, depth + 1));
        break;
      case il::ExprOp::ZExt:
      case il::ExprOp::SExt:
      case il::ExprOp::Trunc:
      case il::ExprOp::Bitcast:
      case il::ExprOp::Extract:
        res = pool_->mkCast(e.op, width, evalRec(e.operands[0], memo, depth + 1),
                            static_cast<uint32_t>(e.immediate));
        break;
      case il::ExprOp::Concat:
        res = pool_->mkConcat(width, evalRec(e.operands[0], memo, depth + 1),
                              evalRec(e.operands[1], memo, depth + 1));
        break;
      case il::ExprOp::Select:
        res = pool_->mkSelect(width, evalRec(e.operands[0], memo, depth + 1),
                              evalRec(e.operands[1], memo, depth + 1),
                              evalRec(e.operands[2], memo, depth + 1));
        break;
      case il::ExprOp::FlagDef: {
        std::array<SymId, 3> ops{};
        for (uint32_t i = 0; i < e.operandCount && i < 3; ++i) {
          ops[i] = evalRec(e.operands[i], memo, depth + 1);
        }
        res = pool_->mkFlagDef(il::flagDefOp(e.immediate), il::flagDefWidth(e.immediate),
                               std::span<const SymId>(ops).subspan(0, e.operandCount));
        break;
      }
      case il::ExprOp::FlagCond:
        res = pool_->mkFlagCond(evalRec(e.operands[0], memo, depth + 1),
                                static_cast<il::ConditionCode>(e.immediate));
        break;
      case il::ExprOp::FlagBit:
        res = pool_->mkFlagBit(evalRec(e.operands[0], memo, depth + 1),
                               static_cast<unsigned>(e.immediate));
        break;
      default: {
        const auto cat = il::info(e.op).category;
        if ((cat == il::ExprCategory::IntArithmetic || cat == il::ExprCategory::IntBitwise ||
             cat == il::ExprCategory::IntShift || cat == il::ExprCategory::IntCompare) &&
            e.operandCount == 2) {
          res = pool_->mkBinary(e.op, width, evalRec(e.operands[0], memo, depth + 1),
                                evalRec(e.operands[1], memo, depth + 1));
        }
        break;
      }
    }

    memo.emplace(exprId.index(), res);
    return res;
  }

  const il::Function* fn_;
  const ByteReader* reader_;
  const EntryRegFacts* entryRegs_;
  SymExprPool* pool_;
  std::optional<SymId> spVar_;
  bool spEscaped_ = false;
  std::unordered_map<uint32_t, SymId> values_;
  std::unordered_map<MemKey, MemEntry, MemKeyHash> mem_;
  std::unordered_map<uint32_t, unsigned> blockVisits_;
};

// ---------------------------------------------------------------------------
// Domain Narrowing & Constraint Solver over SymExprPool
// ---------------------------------------------------------------------------

struct SymKnownBits {
  uint64_t zero = 0;
  uint64_t one = 0;

  [[nodiscard]] bool conflict() const noexcept { return (zero & one) != 0; }
};

[[nodiscard]] constexpr int64_t minSignedForWidth(unsigned w) noexcept {
  if (w == 0 || w >= 64) {
    return std::numeric_limits<int64_t>::min();
  }
  return -static_cast<int64_t>(uint64_t{1} << (w - 1));
}

[[nodiscard]] constexpr int64_t maxSignedForWidth(unsigned w) noexcept {
  if (w == 0 || w >= 64) {
    return std::numeric_limits<int64_t>::max();
  }
  return static_cast<int64_t>((uint64_t{1} << (w - 1)) - 1);
}

struct VarDomain {
  unsigned width = 64;
  uint64_t uMin = 0;
  uint64_t uMax = ~uint64_t{0};
  int64_t sMin = std::numeric_limits<int64_t>::min();
  int64_t sMax = std::numeric_limits<int64_t>::max();
  SymKnownBits bits{};
  uint64_t observedMask = 0;
  std::vector<uint64_t> excluded;

  static VarDomain full(unsigned w) noexcept {
    VarDomain d;
    d.width = w == 0 ? 64 : std::min(w, 64u);
    d.uMin = 0;
    d.uMax = lowMask(d.width);
    d.sMin = minSignedForWidth(d.width);
    d.sMax = maxSignedForWidth(d.width);
    d.bits.zero = ~d.uMax;
    return d;
  }

  [[nodiscard]] bool allows(uint64_t v) const noexcept {
    if (v < uMin || v > uMax) {
      return false;
    }
    const int64_t sv = signExtend(v, width);
    if (sv < sMin || sv > sMax) {
      return false;
    }
    if ((v & bits.zero) != 0 || ((~v) & bits.one) != 0) {
      return false;
    }
    return std::find(excluded.begin(), excluded.end(), v) == excluded.end();
  }

  [[nodiscard]] bool empty() const noexcept {
    if (uMin > uMax || sMin > sMax || bits.conflict()) {
      return true;
    }
    if (uMin == uMax && !allows(uMin)) {
      return true;
    }
    if (sMin == sMax && !allows(zeroExtend(static_cast<uint64_t>(sMin), width))) {
      return true;
    }
    return false;
  }
};

struct SolverContext {
  SolverContext(const SymExprPool& p, const ByteReader& r, const GuidedSymOptions& o)
      : pool(p), reader(r), opts(o) {}

  const SymExprPool& pool;
  const ByteReader& reader;
  const GuidedSymOptions& opts;

  std::unordered_map<SymVarKey, std::size_t, SymVarKeyHash> varIndex;
  std::vector<SymVarKey> vars;
  std::vector<VarDomain> domains;
  std::unordered_set<uint32_t> visited;
  bool aborted = false;

  void collect(SymId id, uint64_t demandMask) {
    if (aborted || !id.valid()) {
      return;
    }
    const SymNode& n = pool.get(id);
    demandMask &= lowMask(n.width);
    if (!visited.insert(id.raw).second) {
      if (n.kind == SymKind::Var) {
        if (const auto it = varIndex.find(n.var); it != varIndex.end()) {
          domains[it->second].observedMask |= demandMask;
        }
      }
      return;
    }
    if (n.kind == SymKind::Const) {
      return;
    }
    if (n.kind == SymKind::Var) {
      auto it = varIndex.find(n.var);
      std::size_t idx = 0;
      if (it == varIndex.end()) {
        if (vars.size() >= opts.maxVariables) {
          aborted = true;
          return;
        }
        idx = vars.size();
        vars.push_back(n.var);
        domains.push_back(VarDomain::full(n.width));
        varIndex.emplace(n.var, idx);
      } else {
        idx = it->second;
      }
      domains[idx].observedMask |= demandMask;
      return;
    }
    if (n.kind == SymKind::Binary && n.op == il::ExprOp::And) {
      uint64_t c = 0;
      if (pool.isConst(n.ops[1], c)) {
        collect(n.ops[0], demandMask & c);
        return;
      }
      if (pool.isConst(n.ops[0], c)) {
        collect(n.ops[1], demandMask & c);
        return;
      }
    }
    if (n.kind == SymKind::Cast) {
      if (n.op == il::ExprOp::ZExt || n.op == il::ExprOp::Trunc || n.op == il::ExprOp::Bitcast) {
        collect(n.ops[0], demandMask);
        return;
      }
      if (n.op == il::ExprOp::Extract) {
        const unsigned lo = static_cast<unsigned>(n.imm);
        collect(n.ops[0], lo < 64 ? (demandMask << lo) : 0);
        return;
      }
    }
    for (uint8_t i = 0; i < n.opCount; ++i) {
      collect(n.ops[i], ~uint64_t{0});
    }
  }

  /// Unwraps widening casts and optional affine constant offset:
  /// returns `(varIdx, addOffset)` such that the expression equals `(var + addOffset)`
  /// masked to `width`.
  [[nodiscard]] std::optional<std::pair<std::size_t, uint64_t>> asAffineVar(SymId id) const {
    if (!id.valid()) {
      return std::nullopt;
    }
    uint64_t offset = 0;
    while (id.valid()) {
      const SymNode& n = pool.get(id);
      if (n.kind == SymKind::Cast && n.op == il::ExprOp::ZExt) {
        id = n.ops[0];
        continue;
      }
      if (n.kind == SymKind::Binary && n.op == il::ExprOp::Add) {
        uint64_t c = 0;
        if (pool.isConst(n.ops[1], c)) {
          offset += c;
          id = n.ops[0];
          continue;
        }
      }
      if (n.kind == SymKind::Var) {
        if (const auto it = varIndex.find(n.var); it != varIndex.end()) {
          return std::make_pair(it->second, offset);
        }
      }
      return std::nullopt;
    }
    return std::nullopt;
  }

  [[nodiscard]] std::optional<std::size_t> asDirectVar(SymId id) const {
    const auto affine = asAffineVar(id);
    if (affine && affine->second == 0) {
      return affine->first;
    }
    return std::nullopt;
  }

  void applyMaskEq(std::size_t varIdx, uint64_t mask, uint64_t val, bool isEqual) {
    VarDomain& dom = domains[varIdx];
    const uint64_t wMask = lowMask(dom.width);
    mask &= wMask;
    val &= wMask;
    if (isEqual) {
      if ((val & ~mask) != 0) {
        dom.uMin = 1;
        dom.uMax = 0;
        return;
      }
      dom.bits.one |= val;
      dom.bits.zero |= (mask & ~val);
    } else if (val == 0 && std::popcount(mask) == 1) {
      dom.bits.one |= mask;
    }
  }

  void markUnsat() {
    if (!domains.empty()) {
      domains[0].uMin = 1;
      domains[0].uMax = 0;
    }
  }

  /// Recursively propagates `expr == k` (or `!= k`) backward through
  /// invertible bitwise, arithmetic, shift, and cast operations.
  bool applyEqConst(SymId expr, uint64_t k, bool isEqual, unsigned depth = 0) {
    if (depth > 24 || !expr.valid()) {
      return false;
    }
    const SymNode& n = pool.get(expr);
    const uint64_t wMask = lowMask(n.width);
    k &= wMask;

    if (n.kind == SymKind::Var) {
      const auto it = varIndex.find(n.var);
      if (it == varIndex.end()) {
        return false;
      }
      VarDomain& dom = domains[it->second];
      if (isEqual) {
        dom.uMin = std::max(dom.uMin, k);
        dom.uMax = std::min(dom.uMax, k);
        dom.bits.one |= k;
        dom.bits.zero |= (~k & wMask);
      } else {
        dom.excluded.push_back(k);
      }
      return true;
    }

    if (n.kind == SymKind::Unary) {
      if (n.op == il::ExprOp::Not) {
        return applyEqConst(n.ops[0], (~k) & wMask, isEqual, depth + 1);
      }
      if (n.op == il::ExprOp::Neg) {
        return applyEqConst(n.ops[0], (0ULL - k) & wMask, isEqual, depth + 1);
      }
      return false;
    }

    if (n.kind == SymKind::Cast) {
      const unsigned innerW = pool.get(n.ops[0]).width;
      const uint64_t innerMask = lowMask(innerW);
      if (n.op == il::ExprOp::ZExt) {
        if ((k & ~innerMask) != 0) {
          if (isEqual) {
            markUnsat();
          }
          return true;
        }
        return applyEqConst(n.ops[0], k & innerMask, isEqual, depth + 1);
      }
      if (n.op == il::ExprOp::SExt) {
        if (signExtendTo(k, innerW, n.width) != k) {
          if (isEqual) {
            markUnsat();
          }
          return true;
        }
        return applyEqConst(n.ops[0], k & innerMask, isEqual, depth + 1);
      }
      return false;
    }

    if (n.kind == SymKind::Binary) {
      uint64_t c = 0;
      const bool rhsConst = pool.isConst(n.ops[1], c);
      const bool lhsConst = !rhsConst && pool.isConst(n.ops[0], c);
      if (!rhsConst && !lhsConst) {
        if (isEqual && n.width == 1 && n.op == il::ExprOp::And && k == 1) {
          applyConstraint(n.ops[0], true);
          applyConstraint(n.ops[1], true);
          return true;
        }
        if (isEqual && n.width == 1 && n.op == il::ExprOp::Or && k == 0) {
          applyConstraint(n.ops[0], false);
          applyConstraint(n.ops[1], false);
          return true;
        }
        return false;
      }
      const SymId inner = rhsConst ? n.ops[0] : n.ops[1];
      switch (n.op) {
        case il::ExprOp::Add:
          return applyEqConst(inner, (k - c) & wMask, isEqual, depth + 1);
        case il::ExprOp::Sub:
          return applyEqConst(
              inner, (rhsConst ? (k + c) : (c - k)) & wMask, isEqual, depth + 1);
        case il::ExprOp::Xor:
          return applyEqConst(inner, (k ^ c) & wMask, isEqual, depth + 1);
        case il::ExprOp::And:
          if (const auto mv = asDirectVar(inner)) {
            applyMaskEq(*mv, c, k, isEqual);
            return true;
          }
          return false;
        case il::ExprOp::Shl:
          if (isEqual && rhsConst && c < n.width) {
            if ((k & lowMask(static_cast<unsigned>(c))) != 0) {
              markUnsat();
              return true;
            }
            if (const auto mv = asDirectVar(n.ops[0])) {
              const unsigned keepBits = n.width - static_cast<unsigned>(c);
              applyMaskEq(*mv, lowMask(keepBits), k >> c, true);
              return true;
            }
          }
          return false;
        case il::ExprOp::ShrU:
          if (isEqual && rhsConst && c < n.width) {
            const unsigned shift = static_cast<unsigned>(c);
            if (shift > 0 && (k >> (n.width - shift)) != 0) {
              markUnsat();
              return true;
            }
            if (const auto mv = asDirectVar(n.ops[0])) {
              const uint64_t highMask = lowMask(n.width) & ~lowMask(shift);
              applyMaskEq(*mv, highMask, (k << shift) & wMask, true);
              return true;
            }
          }
          return false;
        default:
          return false;
      }
    }

    // Correlated `Select(cond, ...)` inversion (common in OLLVM indirect jumps):
    // when an entire expression collapses to constants under `cond = true` vs `false`,
    // matching `== k` directly constrains `cond` (or proves UNSAT).
    if (depth < 8) {
      std::function<SymId(SymId, unsigned)> findSelectCond = [&](SymId s, unsigned d) -> SymId {
        if (!s.valid() || d > 16) return SymId{};
        const SymNode& sn = pool.get(s);
        if (sn.kind == SymKind::Select) return sn.ops[0];
        for (uint8_t idx = 0; idx < sn.opCount; ++idx) {
          if (const SymId found = findSelectCond(sn.ops[idx], d + 1); found.valid()) {
            return found;
          }
        }
        return SymId{};
      };
      if (const SymId condSym = findSelectCond(expr, 0); condSym.valid()) {
        EvalVal vTrue{};
        EvalVal vFalse{};
        const std::pair<SymId, bool> fT{condSym, true};
        const std::pair<SymId, bool> fF{condSym, false};
        if (evalConcrete(expr, {}, vTrue, 0, &fT) && evalConcrete(expr, {}, vFalse, 0, &fF)) {
          const uint64_t expected = zeroExtend(k, vTrue.width);
          if (isEqual) {
            if (vTrue.value != expected && vFalse.value != expected) {
              markUnsat();
              return true;
            }
            if (vTrue.value == expected && vFalse.value != expected) {
              applyConstraint(condSym, true);
              return true;
            }
            if (vTrue.value != expected && vFalse.value == expected) {
              applyConstraint(condSym, false);
              return true;
            }
          } else {
            if (vTrue.value == expected && vFalse.value == expected) {
              markUnsat();
              return true;
            }
            if (vTrue.value == expected && vFalse.value != expected) {
              applyConstraint(condSym, false);
              return true;
            }
            if (vTrue.value != expected && vFalse.value == expected) {
              applyConstraint(condSym, true);
              return true;
            }
          }
        }
      }
    }

    return false;
  }

  void applyCmp(il::ExprOp cmpOp, SymId lhs, SymId rhs, bool truth) {
    uint64_t k = 0;
    bool varOnLeft = true;
    auto affine = asAffineVar(lhs);
    if (affine && pool.isConst(rhs, k)) {
      varOnLeft = true;
    } else if (affine = asAffineVar(rhs); affine && pool.isConst(lhs, k)) {
      varOnLeft = false;
    } else {
      if ((cmpOp == il::ExprOp::CmpEq || cmpOp == il::ExprOp::CmpNe)) {
        const bool isEq = (cmpOp == il::ExprOp::CmpEq) == truth;
        if (pool.isConst(rhs, k) && applyEqConst(lhs, k, isEq)) {
          return;
        }
        if (pool.isConst(lhs, k) && applyEqConst(rhs, k, isEq)) {
          return;
        }
      }
      return;
    }

    VarDomain& dom = domains[affine->first];
    const unsigned cmpWidth = pool.get(lhs).width;
    const uint64_t wMask = lowMask(dom.width);
    const uint64_t shift = zeroExtend(affine->second, cmpWidth);
    k = zeroExtend(k, cmpWidth);

    if (!truth) {
      switch (cmpOp) {
        case il::ExprOp::CmpEq: cmpOp = il::ExprOp::CmpNe; break;
        case il::ExprOp::CmpNe: cmpOp = il::ExprOp::CmpEq; break;
        case il::ExprOp::CmpLtU: cmpOp = il::ExprOp::CmpLeU; varOnLeft = !varOnLeft; break;
        case il::ExprOp::CmpLeU: cmpOp = il::ExprOp::CmpLtU; varOnLeft = !varOnLeft; break;
        case il::ExprOp::CmpLtS: cmpOp = il::ExprOp::CmpLeS; varOnLeft = !varOnLeft; break;
        case il::ExprOp::CmpLeS: cmpOp = il::ExprOp::CmpLtS; varOnLeft = !varOnLeft; break;
        default: return;
      }
    }

    // Equality/inequality works cleanly even with an affine shift (`v + shift == k`).
    if (cmpOp == il::ExprOp::CmpEq || cmpOp == il::ExprOp::CmpNe) {
      if (cmpWidth >= dom.width) {
        const uint64_t vVal = zeroExtend(k - shift, dom.width);
        if (cmpOp == il::ExprOp::CmpEq) {
          dom.uMin = std::max(dom.uMin, vVal);
          dom.uMax = std::min(dom.uMax, vVal);
          dom.bits.one |= vVal;
          dom.bits.zero |= (~vVal & wMask);
        } else {
          dom.excluded.push_back(vVal);
        }
      }
      return;
    }

    // Unsigned bounds (including shifted switch range checks `(v - lo) <=u span`).
    if (cmpOp == il::ExprOp::CmpLtU || cmpOp == il::ExprOp::CmpLeU) {
      if (cmpWidth < dom.width) {
        return;
      }
      const uint64_t cmpMask = lowMask(cmpWidth);
      if (varOnLeft) {
        // `(v + shift) < k` or `<= k`
        if (cmpOp == il::ExprOp::CmpLtU && k == 0) {
          dom.uMin = 1;
          dom.uMax = 0;
          return;
        }
        const uint64_t limit = (cmpOp == il::ExprOp::CmpLtU) ? (k - 1) : k;
        const uint64_t lo = zeroExtend(0ULL - shift, cmpWidth);
        const uint64_t hi = zeroExtend(limit - shift, cmpWidth);
        if (lo <= hi && hi <= wMask) {
          dom.uMin = std::max(dom.uMin, lo);
          dom.uMax = std::min(dom.uMax, hi);
        }
      } else {
        // `k < (v + shift)` or `k <= (v + shift)`
        if (cmpOp == il::ExprOp::CmpLtU && k == cmpMask) {
          dom.uMin = 1;
          dom.uMax = 0;
          return;
        }
        const uint64_t loBound = (cmpOp == il::ExprOp::CmpLtU) ? (k + 1) : k;
        const uint64_t lo = zeroExtend(loBound - shift, cmpWidth);
        const uint64_t hi = zeroExtend(cmpMask - shift, cmpWidth);
        if (lo <= hi && hi <= wMask) {
          dom.uMin = std::max(dom.uMin, lo);
          dom.uMax = std::min(dom.uMax, hi);
        }
      }
      return;
    }

    // Signed bounds when there is no modular affine shift (direct variable).
    if (shift == 0 && cmpWidth == dom.width &&
        (cmpOp == il::ExprOp::CmpLtS || cmpOp == il::ExprOp::CmpLeS)) {
      const int64_t sk = signExtend(k, dom.width);
      const int64_t sFloor = minSignedForWidth(dom.width);
      const int64_t sCeil = maxSignedForWidth(dom.width);
      if (varOnLeft) {
        if (cmpOp == il::ExprOp::CmpLtS) {
          if (sk == sFloor) {
            dom.sMin = 1;
            dom.sMax = 0;
          } else {
            dom.sMax = std::min(dom.sMax, sk - 1);
          }
        } else {
          dom.sMax = std::min(dom.sMax, sk);
        }
      } else {
        if (cmpOp == il::ExprOp::CmpLtS) {
          if (sk == sCeil) {
            dom.sMin = 1;
            dom.sMax = 0;
          } else {
            dom.sMin = std::max(dom.sMin, sk + 1);
          }
        } else {
          dom.sMin = std::max(dom.sMin, sk);
        }
      }
      if (dom.sMin >= 0 && dom.sMin <= dom.sMax) {
        dom.uMin = std::max(dom.uMin, static_cast<uint64_t>(dom.sMin));
        dom.uMax = std::min(dom.uMax, static_cast<uint64_t>(dom.sMax));
      }
    }
  }

  void applyConstraint(SymId cond, bool truth) {
    if (!cond.valid()) {
      return;
    }
    const SymNode& n = pool.get(cond);
    if (n.kind == SymKind::Const) {
      if ((n.imm != 0) != truth && !domains.empty()) {
        domains[0].uMin = 1;
        domains[0].uMax = 0;
      }
      return;
    }
    if (n.kind == SymKind::Unary && n.op == il::ExprOp::Not) {
      applyConstraint(n.ops[0], !truth);
      return;
    }
    if (n.kind == SymKind::Binary) {
      switch (n.op) {
        case il::ExprOp::And:
          if (truth) {
            applyConstraint(n.ops[0], true);
            applyConstraint(n.ops[1], true);
          }
          return;
        case il::ExprOp::Or:
          if (!truth) {
            applyConstraint(n.ops[0], false);
            applyConstraint(n.ops[1], false);
          }
          return;
        case il::ExprOp::CmpEq:
        case il::ExprOp::CmpNe:
        case il::ExprOp::CmpLtU:
        case il::ExprOp::CmpLeU:
        case il::ExprOp::CmpLtS:
        case il::ExprOp::CmpLeS:
          applyCmp(n.op, n.ops[0], n.ops[1], truth);
          return;
        default:
          return;
      }
    }
    if (n.kind == SymKind::FlagCond) {
      const SymNode& fd = pool.get(n.ops[0]);
      if (fd.kind != SymKind::FlagDef) {
        return;
      }
      if (fd.flagOp == il::FlagOp::Sub && fd.opCount == 2) {
        const SymId a = fd.ops[0];
        const SymId b = fd.ops[1];
        switch (n.cc) {
          case il::ConditionCode::Equal: applyCmp(il::ExprOp::CmpEq, a, b, truth); break;
          case il::ConditionCode::NotEqual: applyCmp(il::ExprOp::CmpNe, a, b, truth); break;
          case il::ConditionCode::CarryClear: applyCmp(il::ExprOp::CmpLtU, a, b, truth); break;
          case il::ConditionCode::UnsignedLessEqual:
            applyCmp(il::ExprOp::CmpLeU, a, b, truth);
            break;
          case il::ConditionCode::CarrySet: applyCmp(il::ExprOp::CmpLtU, a, b, !truth); break;
          case il::ConditionCode::UnsignedGreater:
            applyCmp(il::ExprOp::CmpLeU, a, b, !truth);
            break;
          case il::ConditionCode::SignedLess: applyCmp(il::ExprOp::CmpLtS, a, b, truth); break;
          case il::ConditionCode::SignedLessEqual:
            applyCmp(il::ExprOp::CmpLeS, a, b, truth);
            break;
          case il::ConditionCode::SignedGreaterEqual:
            applyCmp(il::ExprOp::CmpLtS, a, b, !truth);
            break;
          case il::ConditionCode::SignedGreater:
            applyCmp(il::ExprOp::CmpLeS, a, b, !truth);
            break;
          default:
            break;
        }
      } else if (fd.flagOp == il::FlagOp::Logical && fd.opCount == 1) {
        const SymNode& inner = pool.get(fd.ops[0]);
        if (inner.kind == SymKind::Binary && inner.op == il::ExprOp::And &&
            (n.cc == il::ConditionCode::Equal || n.cc == il::ConditionCode::NotEqual)) {
          const bool isEqZero = (n.cc == il::ConditionCode::Equal) ? truth : !truth;
          uint64_t mask = 0;
          if (const auto mv = asDirectVar(inner.ops[0]);
              mv && pool.isConst(inner.ops[1], mask)) {
            applyMaskEq(*mv, mask, 0, isEqZero);
          } else if (const auto mv2 = asDirectVar(inner.ops[1]);
                     mv2 && pool.isConst(inner.ops[0], mask)) {
            applyMaskEq(*mv2, mask, 0, isEqZero);
          }
        }
      }
    }
  }

  struct EvalVal {
    uint64_t value = 0;
    unsigned width = 64;
  };

  [[nodiscard]] bool evalConcrete(
      SymId id, std::span<const uint64_t> assignment, EvalVal& out, unsigned depth = 0,
      const std::pair<SymId, bool>* forcedCond = nullptr, bool allowImageLoad = true,
      std::unordered_map<uint32_t, std::optional<EvalVal>>* memo = nullptr) const {
    if (depth > 96 || !id.valid()) {
      return false;
    }
    std::unordered_map<uint32_t, std::optional<EvalVal>> localMemo;
    if (memo == nullptr) {
      memo = &localMemo;
    }
    if (const auto mit = memo->find(id.raw); mit != memo->end()) {
      if (!mit->second.has_value()) {
        return false;
      }
      out = *mit->second;
      return true;
    }
    auto finish = [&](bool ok) -> bool {
      if (ok) {
        (*memo)[id.raw] = out;
      } else {
        (*memo)[id.raw] = std::nullopt;
      }
      return ok;
    };
    if (forcedCond != nullptr && forcedCond->first.valid() && id == forcedCond->first) {
      out.width = 1;
      out.value = forcedCond->second ? 1 : 0;
      return finish(true);
    }
    const SymNode& n = pool.get(id);
    switch (n.kind) {
      case SymKind::Const:
        out.width = n.width;
        out.value = n.imm;
        return finish(true);
      case SymKind::Var: {
        const auto it = varIndex.find(n.var);
        if (it == varIndex.end() || it->second >= assignment.size()) {
          return finish(false);
        }
        out.width = n.width;
        out.value = zeroExtend(assignment[it->second], n.width);
        return finish(true);
      }
      case SymKind::Unary: {
        EvalVal a{};
        if (!evalConcrete(n.ops[0], assignment, a, depth + 1, forcedCond, allowImageLoad, memo)) {
          return finish(false);
        }
        out.width = n.width;
        return finish(evalUnaryConst(n.op, n.width, a.value, out.value));
      }
      case SymKind::Binary: {
        EvalVal a{};
        EvalVal b{};
        if (!evalConcrete(n.ops[0], assignment, a, depth + 1, forcedCond, allowImageLoad, memo) ||
            !evalConcrete(n.ops[1], assignment, b, depth + 1, forcedCond, allowImageLoad, memo)) {
          return finish(false);
        }
        out.width = n.width;
        return finish(evalBinaryConst(n.op, n.width, a.width, a.value, b.value, out.value));
      }
      case SymKind::Cast: {
        EvalVal a{};
        if (!evalConcrete(n.ops[0], assignment, a, depth + 1, forcedCond, allowImageLoad, memo)) {
          return finish(false);
        }
        out.width = n.width;
        switch (n.op) {
          case il::ExprOp::ZExt:
          case il::ExprOp::Trunc:
          case il::ExprOp::Bitcast:
            out.value = zeroExtend(a.value, n.width);
            return finish(true);
          case il::ExprOp::SExt:
            out.value = signExtendTo(a.value, a.width, n.width);
            return finish(true);
          case il::ExprOp::Extract:
            out.value = extractBits(a.value, static_cast<unsigned>(n.imm), n.width);
            return finish(true);
          default:
            return finish(false);
        }
      }
      case SymKind::Concat: {
        EvalVal hi{};
        EvalVal lo{};
        if (!evalConcrete(n.ops[0], assignment, hi, depth + 1, forcedCond, allowImageLoad, memo) ||
            !evalConcrete(n.ops[1], assignment, lo, depth + 1, forcedCond, allowImageLoad, memo)) {
          return finish(false);
        }
        out.width = n.width;
        out.value = zeroExtend(lo.width >= 64 ? lo.value : ((hi.value << lo.width) | lo.value),
                               n.width);
        return finish(true);
      }
      case SymKind::Select: {
        EvalVal c{};
        if (!evalConcrete(n.ops[0], assignment, c, depth + 1, forcedCond, allowImageLoad, memo)) {
          return finish(false);
        }
        EvalVal chosen{};
        if (!evalConcrete(c.value != 0 ? n.ops[1] : n.ops[2], assignment, chosen, depth + 1,
                          forcedCond, allowImageLoad, memo)) {
          return finish(false);
        }
        out.width = n.width;
        out.value = chosen.value;
        return finish(true);
      }
      case SymKind::FlagDef: {
        std::array<il::ConcreteValue, 3> cops{};
        for (uint8_t i = 0; i < n.opCount; ++i) {
          EvalVal fv{};
          if (!evalConcrete(n.ops[i], assignment, fv, depth + 1, forcedCond, allowImageLoad,
                            memo)) {
            return finish(false);
          }
          cops[i] = il::ConcreteValue{fv.value, 0};
        }
        out.width = 4;
        out.value = il::evalFlagDef(
            n.flagOp, n.width, std::span<const il::ConcreteValue>(cops).subspan(0, n.opCount));
        return finish(true);
      }
      case SymKind::FlagCond: {
        EvalVal fd{};
        if (!evalConcrete(n.ops[0], assignment, fd, depth + 1, forcedCond, allowImageLoad, memo)) {
          return finish(false);
        }
        out.width = 1;
        out.value = il::evalCondition(n.cc, static_cast<uint8_t>(fd.value)) ? 1 : 0;
        return finish(true);
      }
      case SymKind::FlagBit: {
        EvalVal fd{};
        if (!evalConcrete(n.ops[0], assignment, fd, depth + 1, forcedCond, allowImageLoad, memo)) {
          return finish(false);
        }
        out.width = 1;
        out.value = ((fd.value >> n.imm) & 1ULL) != 0 ? 1 : 0;
        return finish(true);
      }
      case SymKind::ImageLoad: {
        if (!allowImageLoad) {
          return finish(false);
        }
        EvalVal addr{};
        if (!evalConcrete(n.ops[0], assignment, addr, depth + 1, forcedCond, allowImageLoad,
                          memo)) {
          return finish(false);
        }
        const unsigned bytes = static_cast<unsigned>(n.imm);
        if (bytes == 0 || bytes > 8) {
          return finish(false);
        }
        std::array<std::byte, 8> buf{};
        if (!reader(addr.value, std::span<std::byte>(buf).subspan(0, bytes))) {
          return finish(false);
        }
        uint64_t val = 0;
        for (unsigned b = 0; b < bytes; ++b) {
          val |= static_cast<uint64_t>(buf[b]) << (b * 8);
        }
        out.width = n.width;
        out.value = zeroExtend(val, n.width);
        return finish(true);
      }
    }
    return finish(false);
  }
};

[[nodiscard]] bool enumerateDomain(const VarDomain& dom, unsigned maxDomain,
                                   std::vector<uint64_t>& outValues) {
  if (dom.empty()) {
    return true;
  }
  const uint64_t wMask = lowMask(dom.width);

  // Case 1: Narrow unsigned interval `[uMin, uMax]`.
  if (dom.uMax >= dom.uMin && (dom.uMax - dom.uMin) < maxDomain) {
    for (uint64_t v = dom.uMin; v <= dom.uMax; ++v) {
      if (dom.allows(v)) {
        outValues.push_back(v);
      }
      if (v == dom.uMax) {
        break;
      }
    }
    return true;
  }

  // Case 2: Narrow signed interval `[sMin, sMax]`.
  const uint64_t sSpan =
      static_cast<uint64_t>(dom.sMax) - static_cast<uint64_t>(dom.sMin);
  if (dom.sMax >= dom.sMin && sSpan < maxDomain) {
    for (int64_t s = dom.sMin; s <= dom.sMax; ++s) {
      const uint64_t v = zeroExtend(static_cast<uint64_t>(s), dom.width);
      if (dom.allows(v)) {
        outValues.push_back(v);
      }
      if (s == dom.sMax) {
        break;
      }
    }
    return true;
  }

  // Case 3: Small unknown bitmask (from KnownBits or observedMask when unconstrained).
  const uint64_t effectiveMask =
      (dom.observedMask != 0 && dom.uMin == 0 && dom.uMax == wMask &&
       dom.sMin == minSignedForWidth(dom.width) && dom.sMax == maxSignedForWidth(dom.width))
          ? (dom.observedMask & wMask)
          : wMask;
  const uint64_t freeMask = effectiveMask & ~(dom.bits.zero | dom.bits.one);
  const int freeBits = std::popcount(freeMask);
  if (freeBits <= 8 && (uint64_t{1} << freeBits) <= maxDomain) {
    std::array<unsigned, 8> bitPositions{};
    unsigned count = 0;
    for (unsigned b = 0; b < 64 && count < 8; ++b) {
      if ((freeMask >> b) & 1ULL) {
        bitPositions[count++] = b;
      }
    }
    const uint64_t combos = uint64_t{1} << count;
    for (uint64_t c = 0; c < combos; ++c) {
      uint64_t val = dom.bits.one & effectiveMask;
      for (unsigned i = 0; i < count; ++i) {
        if ((c >> i) & 1ULL) {
          val |= (uint64_t{1} << bitPositions[i]);
        }
      }
      if (dom.allows(val)) {
        outValues.push_back(val);
      }
    }
    return true;
  }

  return false;
}

/// Checks if `constraints` are obviously unsatisfiable via domain narrowing or
/// direct constant evaluation. Never claims UNSAT unless provably contradictory.
[[nodiscard]] bool isDefinitelyUnsat(const SymExprPool& pool, const ByteReader& reader,
                                     const GuidedSymOptions& opts,
                                     std::span<const PathConstraint> constraints) {
  for (const PathConstraint& pc : constraints) {
    uint64_t cv = 0;
    if (pool.isConst(pc.cond, cv) && (cv != 0) != pc.expected) {
      return true;
    }
  }
  SolverContext solver{pool, reader, opts};
  for (const PathConstraint& pc : constraints) {
    solver.collect(pc.cond, ~uint64_t{0});
    if (solver.aborted) {
      return false;
    }
  }
  for (const PathConstraint& pc : constraints) {
    solver.applyConstraint(pc.cond, pc.expected);
  }
  for (const VarDomain& dom : solver.domains) {
    if (dom.empty()) {
      return true;
    }
  }
  return false;
}

/// Shared enumeration driver over `constraints`: collects variables, narrows
/// domains, resolves acyclic derived equalities, and invokes `onModel` for each
/// assignment satisfying `constraints` (up to `maxEvaluations`).
/// Returns false if domain enumeration bailed out (unbounded variables / budget).
template <class Fn>
[[nodiscard]] bool forEachSatisfyingAssignment(const SymExprPool& pool, const ByteReader& reader,
                                               const GuidedSymOptions& opts,
                                               std::span<const PathConstraint> constraints,
                                               SymId extraRoot, Fn&& onModel,
                                               bool allowFilter = true) {
  SolverContext solver{pool, reader, opts};
  std::size_t extraRootVarCount = 0;
  std::vector<uint64_t> extraObservedMasks;
  if (extraRoot.valid()) {
    solver.collect(extraRoot, ~uint64_t{0});
    extraRootVarCount = solver.vars.size();
    extraObservedMasks.resize(extraRootVarCount);
    for (std::size_t i = 0; i < extraRootVarCount; ++i) {
      extraObservedMasks[i] = solver.domains[i].observedMask;
    }
    if (extraRootVarCount == 0) {
      if (isDefinitelyUnsat(pool, reader, opts, constraints)) {
        return true;
      }
      const std::array<uint64_t, 0> emptyAssign{};
      (void)onModel(solver, emptyAssign);
      return true;
    }
  }
  for (const PathConstraint& pc : constraints) {
    solver.collect(pc.cond, ~uint64_t{0});
  }
  if (solver.aborted) {
    if (allowFilter && extraRoot.valid() && extraRootVarCount > 0) {
      SolverContext rootOnly{pool, reader, opts};
      rootOnly.collect(extraRoot, ~uint64_t{0});
      if (!rootOnly.aborted) {
        std::function<bool(SymId, unsigned)> usesOnlyRootVars =
            [&](SymId id, unsigned depth) -> bool {
          if (!id.valid()) return true;
          if (depth > 48) return false;
          const SymNode& n = pool.get(id);
          if (n.kind == SymKind::Var) {
            return rootOnly.varIndex.contains(n.var);
          }
          for (uint8_t k = 0; k < n.opCount; ++k) {
            if (!usesOnlyRootVars(n.ops[k], depth + 1)) {
              return false;
            }
          }
          return true;
        };
        std::vector<PathConstraint> connected;
        for (const PathConstraint& pc : constraints) {
          if (usesOnlyRootVars(pc.cond, 0)) {
            connected.push_back(pc);
          }
        }
        return forEachSatisfyingAssignment(pool, reader, opts, connected, extraRoot,
                                           std::forward<Fn>(onModel), false);
      }
    }
    return false;
  }
  for (const PathConstraint& pc : constraints) {
    solver.applyConstraint(pc.cond, pc.expected);
  }

  // Detect derived equalities (`v == expr`) so coupled symbolic variables
  // (e.g. `x1 == x0 + 1`) do not expand the Cartesian product.
  std::vector<SymId> derivedExpr(solver.vars.size());
  const auto extractEquality = [&](SymId cond, bool truth, SymId& outL, SymId& outR) -> bool {
    if (!cond.valid()) {
      return false;
    }
    const SymNode& cn = pool.get(cond);
    if (cn.kind == SymKind::Binary &&
        ((cn.op == il::ExprOp::CmpEq && truth) || (cn.op == il::ExprOp::CmpNe && !truth))) {
      outL = cn.ops[0];
      outR = cn.ops[1];
      return true;
    }
    if (cn.kind == SymKind::FlagCond) {
      const SymNode& fd = pool.get(cn.ops[0]);
      if (fd.kind == SymKind::FlagDef && fd.flagOp == il::FlagOp::Sub && fd.opCount == 2 &&
          ((cn.cc == il::ConditionCode::Equal && truth) ||
           (cn.cc == il::ConditionCode::NotEqual && !truth))) {
        outL = fd.ops[0];
        outR = fd.ops[1];
        return true;
      }
    }
    return false;
  };
  std::function<bool(SymId, std::size_t, unsigned)> exprDependsOn =
      [&](SymId id, std::size_t targetIdx, unsigned depth) -> bool {
    if (depth > 48 || !id.valid()) {
      return true;
    }
    const SymNode& n = pool.get(id);
    if (n.kind == SymKind::Var) {
      const auto it = solver.varIndex.find(n.var);
      if (it == solver.varIndex.end()) {
        return false;
      }
      if (it->second == targetIdx) {
        return true;
      }
      if (derivedExpr[it->second].valid()) {
        return exprDependsOn(derivedExpr[it->second], targetIdx, depth + 1);
      }
      return false;
    }
    for (uint8_t i = 0; i < n.opCount; ++i) {
      if (exprDependsOn(n.ops[i], targetIdx, depth + 1)) {
        return true;
      }
    }
    return false;
  };
  for (const PathConstraint& pc : constraints) {
    SymId eqL, eqR;
    if (!extractEquality(pc.cond, pc.expected, eqL, eqR)) {
      continue;
    }
    auto tryBind = [&](SymId varSide, SymId valSide) -> bool {
      const auto v = solver.asDirectVar(varSide);
      if (!v || derivedExpr[*v].valid()) {
        return false;
      }
      if (pool.get(varSide).width != pool.get(valSide).width) {
        return false;
      }
      if (!exprDependsOn(valSide, *v, 0)) {
        derivedExpr[*v] = valSide;
        return true;
      }
      return false;
    };
    if (!tryBind(eqL, eqR)) {
      (void)tryBind(eqR, eqL);
    }
  }

  std::vector<std::size_t> indepVars;
  std::vector<std::size_t> derivedOrder;
  std::vector<uint8_t> visitState(solver.vars.size(), 0);
  std::function<bool(std::size_t)> topoDerived = [&](std::size_t idx) -> bool {
    if (visitState[idx] == 2) return true;
    if (visitState[idx] == 1) return false;
    visitState[idx] = 1;
    std::function<bool(SymId, unsigned)> walkDeps = [&](SymId id, unsigned depth) -> bool {
      if (depth > 48 || !id.valid()) return false;
      const SymNode& n = pool.get(id);
      if (n.kind == SymKind::Var) {
        if (const auto it = solver.varIndex.find(n.var);
            it != solver.varIndex.end() && derivedExpr[it->second].valid()) {
          return topoDerived(it->second);
        }
        return true;
      }
      for (uint8_t i = 0; i < n.opCount; ++i) {
        if (!walkDeps(n.ops[i], depth + 1)) return false;
      }
      return true;
    };
    if (!walkDeps(derivedExpr[idx], 0)) {
      return false;
    }
    visitState[idx] = 2;
    derivedOrder.push_back(idx);
    return true;
  };
  for (std::size_t i = 0; i < solver.vars.size(); ++i) {
    if (derivedExpr[i].valid()) {
      if (!topoDerived(i)) {
        derivedExpr[i] = SymId{};
        indepVars.push_back(i);
      }
    } else {
      indepVars.push_back(i);
    }
  }

  std::vector<std::vector<uint64_t>> perIndepVar(indepVars.size());
  uint64_t totalCombos = 1;
  for (std::size_t i = 0; i < indepVars.size(); ++i) {
    const std::size_t vIdx = indepVars[i];
    if (!enumerateDomain(solver.domains[vIdx], opts.maxDomainPerVar, perIndepVar[i])) {
      // If `extraRoot` only observes a small set of bits of `vIdx` (e.g. `x0 & 1`
      // under `x0 >= 2`), synthesize legal representatives covering each bit pattern.
      bool synthesizedByMask = false;
      if (extraRoot.valid() && vIdx < extraRootVarCount) {
        const VarDomain& dom = solver.domains[vIdx];
        const uint64_t tMask = extraObservedMasks[vIdx] & lowMask(dom.width);
        const uint64_t freeMask = tMask & ~(dom.bits.zero | dom.bits.one);
        const int freeBits = std::popcount(freeMask);
        if (tMask != 0 && freeBits <= 6 && (uint64_t{1} << freeBits) <= opts.maxDomainPerVar) {
          std::array<unsigned, 6> bitPos{};
          unsigned count = 0;
          unsigned maxBit = 0;
          for (unsigned b = 0; b < 64 && count < 6; ++b) {
            if ((freeMask >> b) & 1ULL) {
              bitPos[count++] = b;
              maxBit = b;
            }
          }
          const uint64_t stride = (maxBit + 1 < 64) ? (uint64_t{1} << (maxBit + 1)) : 0ULL;
          const uint64_t combos = uint64_t{1} << count;
          for (uint64_t c = 0; c < combos; ++c) {
            uint64_t pat = dom.bits.one & tMask;
            for (unsigned bi = 0; bi < count; ++bi) {
              if ((c >> bi) & 1ULL) {
                pat |= (uint64_t{1} << bitPos[bi]);
              }
            }
            const uint64_t base0 = (dom.uMin & ~tMask) | pat;
            for (unsigned step = 0; step < 8; ++step) {
              const uint64_t cand = zeroExtend(base0 + step * stride, dom.width);
              if (dom.allows(cand)) {
                perIndepVar[i].push_back(cand);
                break;
              }
              if (stride == 0) {
                break;
              }
            }
          }
          synthesizedByMask = !perIndepVar[i].empty();
        }
      }
      if (!synthesizedByMask) {
        // If `vIdx` only ever appears inside constant-comparison predicates
        // (e.g. `cmp.ne(zext(v), 0)` in correlated `Select`s), partition its domain
        // by those boundary constants plus one non-matching witness.
        const SymVarKey targetVarKey = solver.vars[vIdx];
        const VarDomain& dom = solver.domains[vIdx];
        const uint64_t varMask = lowMask(dom.width);
        std::vector<uint64_t> witnesses;
        bool predicateOnly = true;
        bool sawPredicateUse = false;

        const auto matchWrappedTargetVar = [&](SymId s, bool& isSigned) -> bool {
          if (!s.valid()) return false;
          const SymNode& sn = pool.get(s);
          if (sn.kind == SymKind::Var) {
            isSigned = false;
            return sn.var == targetVarKey;
          }
          if (sn.kind == SymKind::Cast &&
              (sn.op == il::ExprOp::ZExt || sn.op == il::ExprOp::SExt) &&
              sn.opCount == 1) {
            const SymNode& inner = pool.get(sn.ops[0]);
            if (inner.kind == SymKind::Var && inner.var == targetVarKey) {
              isSigned = (sn.op == il::ExprOp::SExt);
              return true;
            }
          }
          return false;
        };

        std::unordered_set<uint32_t> visitedNodes;
        std::function<bool(SymId, unsigned)> scanPredicates =
            [&](SymId id, unsigned depth) -> bool {
          if (!id.valid()) return true;
          if (depth > 64) return false;
          if (!visitedNodes.insert(id.raw).second) return true;
          const SymNode& n = pool.get(id);
          if (n.kind == SymKind::Var) {
            return !(n.var == targetVarKey);
          }
          if (n.kind == SymKind::FlagCond) {
            const SymNode& fd = pool.get(n.ops[0]);
            if (fd.kind == SymKind::FlagDef && fd.flagOp == il::FlagOp::Sub && fd.opCount == 2) {
              const bool isOrdered = (n.cc != il::ConditionCode::Equal &&
                                      n.cc != il::ConditionCode::NotEqual);
              for (std::size_t side = 0; side < 2; ++side) {
                bool isSigned = false;
                uint64_t c = 0;
                const SymId varSide = fd.ops[side];
                const SymId constSide = fd.ops[1 - side];
                if (matchWrappedTargetVar(varSide, isSigned) && pool.isConst(constSide, c)) {
                  sawPredicateUse = true;
                  const uint64_t narrowed = zeroExtend(c, dom.width);
                  const bool fitsWidth = isSigned
                      ? (signExtendTo(narrowed, dom.width, pool.get(varSide).width) == c)
                      : ((c & ~varMask) == 0);
                  if (fitsWidth) {
                    witnesses.push_back(narrowed);
                    if (isOrdered) {
                      witnesses.push_back(zeroExtend(narrowed - 1, dom.width));
                      witnesses.push_back(zeroExtend(narrowed + 1, dom.width));
                    }
                  }
                  return true;
                }
              }
            }
          }
          if (n.kind == SymKind::Binary &&
              (n.op == il::ExprOp::CmpEq || n.op == il::ExprOp::CmpNe ||
               n.op == il::ExprOp::CmpLtU || n.op == il::ExprOp::CmpLeU ||
               n.op == il::ExprOp::CmpLtS || n.op == il::ExprOp::CmpLeS)) {
            const bool isOrdered = (n.op != il::ExprOp::CmpEq && n.op != il::ExprOp::CmpNe);
            for (std::size_t side = 0; side < 2; ++side) {
              bool isSigned = false;
              uint64_t c = 0;
              const SymId varSide = n.ops[side];
              const SymId constSide = n.ops[1 - side];
              if (matchWrappedTargetVar(varSide, isSigned) && pool.isConst(constSide, c)) {
                sawPredicateUse = true;
                const uint64_t narrowed = zeroExtend(c, dom.width);
                const bool fitsWidth = isSigned
                    ? (signExtendTo(narrowed, dom.width, pool.get(varSide).width) == c)
                    : ((c & ~varMask) == 0);
                if (!fitsWidth) {
                  return true;
                }
                witnesses.push_back(narrowed);
                if (isOrdered) {
                  witnesses.push_back(zeroExtend(narrowed - 1, dom.width));
                  witnesses.push_back(zeroExtend(narrowed + 1, dom.width));
                }
                return true;
              }
            }
          }
          for (uint8_t k = 0; k < n.opCount; ++k) {
            if (!scanPredicates(n.ops[k], depth + 1)) {
              return false;
            }
          }
          return true;
        };

        if (extraRoot.valid() && !scanPredicates(extraRoot, 0)) {
          predicateOnly = false;
        }
        if (predicateOnly) {
          for (const PathConstraint& pc : constraints) {
            if (!scanPredicates(pc.cond, 0)) {
              predicateOnly = false;
              break;
            }
          }
        }
        if (predicateOnly && sawPredicateUse) {
          std::sort(witnesses.begin(), witnesses.end());
          witnesses.erase(std::unique(witnesses.begin(), witnesses.end()), witnesses.end());
          for (const uint64_t kVal : witnesses) {
            if (dom.allows(kVal)) {
              perIndepVar[i].push_back(kVal);
            }
          }
          const auto isMarked = [&](uint64_t v) {
            return std::binary_search(witnesses.begin(), witnesses.end(), v);
          };
          const std::array<uint64_t, 3> extraProbes{
              dom.uMin, zeroExtend(dom.uMin + 1, dom.width),
              zeroExtend((dom.bits.one & varMask) | ((~dom.bits.zero & varMask) & 1ULL),
                         dom.width)};
          bool addedOutside = false;
          for (const uint64_t probe : extraProbes) {
            if (!isMarked(probe) && dom.allows(probe)) {
              perIndepVar[i].push_back(probe);
              addedOutside = true;
              break;
            }
          }
          if (!addedOutside) {
            for (uint64_t cand = dom.uMin; cand <= dom.uMax && cand - dom.uMin < witnesses.size() + 8;
                 ++cand) {
              const uint64_t z = zeroExtend(cand, dom.width);
              if (!isMarked(z) && dom.allows(z)) {
                perIndepVar[i].push_back(z);
                addedOutside = true;
                break;
              }
              if (cand == dom.uMax) break;
            }
          }
          synthesizedByMask = !perIndepVar[i].empty() && perIndepVar[i].size() <= opts.maxDomainPerVar;
        }
      }
      if (!synthesizedByMask) {
        return false;
      }
    }
    if (perIndepVar[i].empty()) {
      return true;  // Infeasible path: 0 satisfying models.
    }
    totalCombos *= perIndepVar[i].size();
    if (totalCombos > opts.maxEvaluations) {
      return false;
    }
  }

  std::vector<uint64_t> assignment(solver.vars.size(), 0);
  const auto checkAndEmit = [&]() -> bool {
    for (const std::size_t dIdx : derivedOrder) {
      SolverContext::EvalVal dv{};
      if (!solver.evalConcrete(derivedExpr[dIdx], assignment, dv)) {
        return true;
      }
      assignment[dIdx] = dv.value;
    }
    for (const PathConstraint& pc : constraints) {
      SolverContext::EvalVal condVal{};
      if (solver.evalConcrete(pc.cond, assignment, condVal, 0, nullptr, pc.fromIndirectBranch)) {
        if ((condVal.value != 0) != pc.expected) {
          return true;
        }
      }
    }
    return onModel(solver, assignment);
  };

  if (indepVars.empty()) {
    (void)checkAndEmit();
    return true;
  }

  std::vector<std::size_t> indices(indepVars.size(), 0);
  while (true) {
    for (std::size_t i = 0; i < indepVars.size(); ++i) {
      assignment[indepVars[i]] = perIndepVar[i][indices[i]];
    }
    if (!checkAndEmit()) {
      return true;
    }

    std::size_t pos = indepVars.size();
    while (pos > 0) {
      --pos;
      if (++indices[pos] < perIndepVar[pos].size()) {
        break;
      }
      indices[pos] = 0;
      if (pos == 0) {
        return true;
      }
    }
  }
}

[[nodiscard]] bool solvePathTargets(const il::Function& fn, const SymExprPool& pool,
                                    const ByteReader& reader, const GuidedSymOptions& opts,
                                    std::span<const PathConstraint> constraints, SymId targetSym,
                                    std::vector<uint64_t>& outTargets) {
  if (!targetSym.valid()) {
    return false;
  }
  return forEachSatisfyingAssignment(
      pool, reader, opts, constraints, targetSym,
      [&](const SolverContext& solver, std::span<const uint64_t> assignment) {
        SolverContext::EvalVal targetVal{};
        if (!solver.evalConcrete(targetSym, assignment, targetVal)) {
          return true;
        }
        const uint64_t va = targetVal.value;
        if (va == 0) {
          return true;
        }
        if (fn.arch() == Arch::AArch64 && (va & 3ULL) != 0) {
          return true;
        }
        outTargets.push_back(va);
        return true;
      });
}

/// Synthesizes one concrete register seed satisfying `constraints` for
/// concolic branch-negation exploration.
[[nodiscard]] bool synthesizeSeedFromConstraints(
    const il::Function& fn, const SymExprPool& pool, const ByteReader& reader,
    const GuidedSymOptions& opts, std::span<const PathConstraint> constraints,
    const GuidedSymSeed& baseSeed, GuidedSymSeed& outSeed) {
  bool found = false;
  outSeed = baseSeed;
  const bool ok = forEachSatisfyingAssignment(
      pool, reader, opts, constraints, SymId{},
      [&](const SolverContext& solver, std::span<const uint64_t> assignment) {
        for (std::size_t i = 0; i < solver.vars.size(); ++i) {
          if (solver.vars[i].kind == SymVarKey::Kind::EntryReg) {
            const il::RegId reg{solver.vars[i].id};
            if (fn.registers().contains(reg)) {
              outSeed.regs[std::string{fn.registers().nameOf(reg)}] = assignment[i];
            }
          }
        }
        found = true;
        return false;  // Stop at first satisfying model.
      });
  if (ok && found) {
    return true;
  }

  // Fallback for open-ended domains (e.g. `x0 != 0`): pick a candidate per
  // variable satisfying its local domain and test `constraints` concretely.
  SolverContext solver{pool, reader, opts};
  for (const PathConstraint& pc : constraints) {
    solver.collect(pc.cond, ~uint64_t{0});
    if (solver.aborted) {
      return false;
    }
  }
  for (const PathConstraint& pc : constraints) {
    solver.applyConstraint(pc.cond, pc.expected);
  }
  if (solver.vars.empty()) {
    return false;
  }
  std::vector<uint64_t> assignment(solver.vars.size(), 0);
  for (std::size_t i = 0; i < solver.vars.size(); ++i) {
    const VarDomain& dom = solver.domains[i];
    if (dom.empty()) {
      return false;
    }
    const std::array<uint64_t, 8> probes{
        dom.uMin,
        dom.uMin + 1,
        1ULL,
        2ULL,
        3ULL,
        dom.bits.one,
        zeroExtend(static_cast<uint64_t>(dom.sMin), dom.width),
        zeroExtend(static_cast<uint64_t>(dom.sMax), dom.width),
    };
    bool picked = false;
    for (const uint64_t cand : probes) {
      const uint64_t masked = zeroExtend(cand, dom.width);
      if (dom.allows(masked)) {
        assignment[i] = masked;
        picked = true;
        break;
      }
    }
    if (!picked) {
      return false;
    }
  }
  for (const PathConstraint& pc : constraints) {
    SolverContext::EvalVal condVal{};
    if (!solver.evalConcrete(pc.cond, assignment, condVal) ||
        (condVal.value != 0) != pc.expected) {
      return false;
    }
  }
  for (std::size_t i = 0; i < solver.vars.size(); ++i) {
    if (solver.vars[i].kind == SymVarKey::Kind::EntryReg) {
      const il::RegId reg{solver.vars[i].id};
      if (fn.registers().contains(reg)) {
        outSeed.regs[std::string{fn.registers().nameOf(reg)}] = assignment[i];
      }
    }
  }
  return true;
}

/// Evaluates `id` concretely under `seed` + `entryRegs` + `concreteValues`.
[[nodiscard]] bool evalConcolicConcrete(
    const il::Function& fn, const SymExprPool& pool, const ByteReader& reader,
    const EntryRegFacts* entryRegs, const GuidedSymSeed& seed,
    const std::unordered_map<uint32_t, uint64_t>& concreteValues,
    std::optional<il::RegId> spReg, SymId id, uint64_t& outVal, unsigned depth = 0,
    std::unordered_map<uint32_t, std::optional<uint64_t>>* memo = nullptr) {
  if (depth > 96 || !id.valid()) {
    return false;
  }
  std::unordered_map<uint32_t, std::optional<uint64_t>> localMemo;
  if (memo == nullptr) {
    memo = &localMemo;
  }
  if (const auto mit = memo->find(id.raw); mit != memo->end()) {
    if (!mit->second.has_value()) {
      return false;
    }
    outVal = *mit->second;
    return true;
  }
  auto finish = [&](bool ok) -> bool {
    if (ok) {
      (*memo)[id.raw] = outVal;
    } else {
      (*memo)[id.raw] = std::nullopt;
    }
    return ok;
  };
  static constexpr uint64_t kSyntheticStackBase = 0x7FFF00000000ULL;
  const SymNode& n = pool.get(id);
  switch (n.kind) {
    case SymKind::Const:
      outVal = n.imm;
      return finish(true);
    case SymKind::Var: {
      if (n.var.kind == SymVarKey::Kind::EntryReg) {
        const il::RegId reg{n.var.id};
        if (fn.registers().contains(reg)) {
          const std::string_view name = fn.registers().nameOf(reg);
          if (const auto it = seed.regs.find(std::string{name}); it != seed.regs.end()) {
            outVal = zeroExtend(it->second, n.width);
            return finish(true);
          }
          if (entryRegs != nullptr) {
            if (const auto v = entryRegs->resolve(name)) {
              outVal = zeroExtend(*v, n.width);
              return finish(true);
            }
          }
        }
        if (spReg.has_value() && reg == *spReg) {
          outVal = zeroExtend(kSyntheticStackBase, n.width);
          return finish(true);
        }
        outVal = 0;
        return finish(true);
      }
      if (n.var.kind == SymVarKey::Kind::Value) {
        if (const auto it = concreteValues.find(n.var.id); it != concreteValues.end()) {
          outVal = zeroExtend(it->second, n.width);
          return finish(true);
        }
      }
      outVal = 0;
      return finish(true);
    }
    case SymKind::Unary: {
      uint64_t a = 0;
      if (!evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg, n.ops[0],
                                a, depth + 1, memo)) {
        return finish(false);
      }
      return finish(evalUnaryConst(n.op, n.width, a, outVal));
    }
    case SymKind::Binary: {
      uint64_t a = 0;
      uint64_t b = 0;
      if (!evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg, n.ops[0],
                                a, depth + 1, memo) ||
          !evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg, n.ops[1],
                                b, depth + 1, memo)) {
        return finish(false);
      }
      return finish(evalBinaryConst(n.op, n.width, pool.get(n.ops[0]).width, a, b, outVal));
    }
    case SymKind::Cast: {
      uint64_t a = 0;
      if (!evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg, n.ops[0],
                                a, depth + 1, memo)) {
        return finish(false);
      }
      const unsigned inW = pool.get(n.ops[0]).width;
      switch (n.op) {
        case il::ExprOp::ZExt:
        case il::ExprOp::Trunc:
        case il::ExprOp::Bitcast:
          outVal = zeroExtend(a, n.width);
          return finish(true);
        case il::ExprOp::SExt:
          outVal = signExtendTo(a, inW, n.width);
          return finish(true);
        case il::ExprOp::Extract:
          outVal = extractBits(a, static_cast<unsigned>(n.imm), n.width);
          return finish(true);
        default:
          return finish(false);
      }
    }
    case SymKind::Concat: {
      uint64_t hi = 0;
      uint64_t lo = 0;
      if (!evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg, n.ops[0],
                                hi, depth + 1, memo) ||
          !evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg, n.ops[1],
                                lo, depth + 1, memo)) {
        return finish(false);
      }
      const unsigned loW = pool.get(n.ops[1]).width;
      outVal = zeroExtend(loW >= 64 ? lo : ((hi << loW) | lo), n.width);
      return finish(true);
    }
    case SymKind::Select: {
      uint64_t c = 0;
      if (!evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg, n.ops[0],
                                c, depth + 1, memo)) {
        return finish(false);
      }
      uint64_t chosen = 0;
      if (!evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg,
                                c != 0 ? n.ops[1] : n.ops[2], chosen, depth + 1, memo)) {
        return finish(false);
      }
      outVal = chosen;
      return finish(true);
    }
    case SymKind::FlagDef: {
      std::array<il::ConcreteValue, 3> cops{};
      for (uint8_t i = 0; i < n.opCount; ++i) {
        uint64_t fv = 0;
        if (!evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg,
                                  n.ops[i], fv, depth + 1, memo)) {
          return finish(false);
        }
        cops[i] = il::ConcreteValue{fv, 0};
      }
      outVal = il::evalFlagDef(
          n.flagOp, n.width, std::span<const il::ConcreteValue>(cops).subspan(0, n.opCount));
      return finish(true);
    }
    case SymKind::FlagCond: {
      uint64_t fd = 0;
      if (!evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg, n.ops[0],
                                fd, depth + 1, memo)) {
        return finish(false);
      }
      outVal = il::evalCondition(n.cc, static_cast<uint8_t>(fd)) ? 1 : 0;
      return finish(true);
    }
    case SymKind::FlagBit: {
      uint64_t fd = 0;
      if (!evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg, n.ops[0],
                                fd, depth + 1, memo)) {
        return finish(false);
      }
      outVal = ((fd >> n.imm) & 1ULL) != 0 ? 1 : 0;
      return finish(true);
    }
    case SymKind::ImageLoad: {
      uint64_t addr = 0;
      if (!evalConcolicConcrete(fn, pool, reader, entryRegs, seed, concreteValues, spReg, n.ops[0],
                                addr, depth + 1, memo)) {
        return finish(false);
      }
      if (const auto sit = seed.memQwords.find(addr); sit != seed.memQwords.end()) {
        outVal = zeroExtend(sit->second, n.width);
        return finish(true);
      }
      const unsigned bytes = static_cast<unsigned>(n.imm);
      if (bytes == 0 || bytes > 8) {
        return finish(false);
      }
      std::array<std::byte, 8> buf{};
      if (!reader(addr, std::span<std::byte>(buf).subspan(0, bytes))) {
        return finish(false);
      }
      uint64_t val = 0;
      for (unsigned b = 0; b < bytes; ++b) {
        val |= static_cast<uint64_t>(buf[b]) << (b * 8);
      }
      outVal = zeroExtend(val, n.width);
      return finish(true);
    }
  }
  return finish(false);
}

// ---------------------------------------------------------------------------
// CFG Guidance & Canary Pruning
// ---------------------------------------------------------------------------

[[nodiscard]] bool looksLikeBareCallBlock(const il::Function& fn, il::BlockId blockId) {
  const il::Block& block = fn.block(blockId);
  if (block.ops.empty()) {
    return false;
  }
  unsigned calls = 0;
  for (std::size_t i = 0; i + 1 < block.ops.size(); ++i) {
    const il::Op& op = fn.op(block.ops[i]);
    if (op.code == il::OpCode::Call) {
      ++calls;
    } else if (op.code != il::OpCode::Nop) {
      return false;
    }
  }
  if (calls != 1) {
    return false;
  }
  const il::OpCode term = fn.op(block.ops.back()).code;
  return term == il::OpCode::Unreachable || term == il::OpCode::Return;
}

[[nodiscard]] std::unordered_map<uint32_t, unsigned> computeDistanceToTargets(
    const il::Function& fn, std::span<const GuidedBranchTarget> branches) {
  std::unordered_map<uint32_t, unsigned> dist;
  std::queue<il::BlockId> q;
  for (const GuidedBranchTarget& br : branches) {
    if (!br.block.valid() || !fn.hasBlock(br.block)) {
      continue;
    }
    if (dist.emplace(br.block.index(), 0u).second) {
      q.push(br.block);
    }
  }
  while (!q.empty()) {
    const il::BlockId cur = q.front();
    q.pop();
    const unsigned nextDist = dist[cur.index()] + 1u;
    for (const il::BlockId pred : fn.block(cur).predecessors) {
      if (!pred.valid() || !fn.hasBlock(pred)) {
        continue;
      }
      if (dist.emplace(pred.index(), nextDist).second) {
        q.push(pred);
      }
    }
  }
  return dist;
}

void recordSolvedAtBlock(const il::Function& fn, const SymExprPool& pool, const ByteReader& reader,
                         const GuidedSymOptions& options,
                         std::span<const PathConstraint> constraints, il::BlockId cameFrom,
                         il::ExprId targetExpr, SymPathState& state, GuidedSymResult& out,
                         const GuidedSymSeed* explicitSeed = nullptr,
                         const EntryRegFacts* entryRegs = nullptr,
                         const std::unordered_map<uint32_t, uint64_t>* concreteValues = nullptr,
                         std::optional<il::RegId> spReg = std::nullopt) {
  const SymId targetSym = state.eval(targetExpr);
  std::vector<uint64_t> solved;
  const bool complete =
      solvePathTargets(fn, pool, reader, options, constraints, targetSym, solved);
  if (explicitSeed != nullptr && concreteValues != nullptr && targetSym.valid()) {
    uint64_t concreteVa = 0;
    if (evalConcolicConcrete(fn, pool, reader, entryRegs, *explicitSeed, *concreteValues, spReg,
                             targetSym, concreteVa)) {
      if (concreteVa != 0 && (fn.arch() != Arch::AArch64 || (concreteVa & 3ULL) == 0)) {
        solved.push_back(concreteVa);
      }
    }
  }
  for (const uint64_t va : solved) {
    out.targets.push_back(va);
  }
  if (cameFrom.valid()) {
    if (!complete) {
      out.incompletePredecessors.insert(cameFrom.index());
    }
    auto& predVec = out.perPredecessorTargets[cameFrom.index()];
    predVec.insert(predVec.end(), solved.begin(), solved.end());
  }
}

[[nodiscard]] std::optional<std::size_t> predecessorIndex(const il::Block& block,
                                                          il::BlockId cameFrom) {
  for (std::size_t i = 0; i < block.predecessors.size(); ++i) {
    if (block.predecessors[i] == cameFrom) {
      return i;
    }
  }
  return std::nullopt;
}

struct GuidedFrontier {
  il::BlockId block;
  il::BlockId cameFrom;
  unsigned dist = 0;
  uint64_t seq = 0;
  SymPathState state;
};

struct GuidedFrontierCompare {
  bool operator()(const GuidedFrontier& a, const GuidedFrontier& b) const noexcept {
    // Lower distance to target block has higher priority; break ties by fewer
    // steps, then FIFO insertion sequence.
    if (a.dist != b.dist) {
      return a.dist > b.dist;
    }
    if (a.state.steps != b.state.steps) {
      return a.state.steps > b.state.steps;
    }
    return a.seq > b.seq;
  }
};

struct ConcolicEnv {
  const GuidedSymSeed& seed;
  const EntryRegFacts* entryRegs = nullptr;
  std::optional<il::RegId> spReg;
  std::unordered_map<uint32_t, uint64_t> values;
  std::unordered_map<uint64_t, uint64_t> mem;
};

void stepBlockOps(const il::Function& function, const SymExprPool& pool, const ByteReader& reader,
                  il::BlockId blockId, il::BlockId cameFrom, SymPathState& state,
                  ConcolicEnv* concolic = nullptr) {
  const il::Block& block = function.block(blockId);
  const std::optional<std::size_t> predIdx = predecessorIndex(block, cameFrom);
  const il::OpId termId = block.terminator();

  for (const il::OpId opId : block.ops) {
    if (opId == termId) {
      break;
    }
    const il::Op& op = function.op(opId);
    switch (op.code) {
      case il::OpCode::Phi: {
        const auto ops = function.operands(op);
        if (predIdx.has_value() && *predIdx < ops.size()) {
          if (concolic != nullptr) {
            const SymId sym = state.eval(ops[*predIdx]);
            uint64_t cv = 0;
            if (sym.valid() &&
                evalConcolicConcrete(function, pool, reader, concolic->entryRegs, concolic->seed,
                                     concolic->values, concolic->spReg, sym, cv)) {
              concolic->values[op.result.index()] = cv;
            }
          }
          state.bindPhi(op.result, ops[*predIdx]);
        } else {
          state.bindPhiUnknown(op.result, op.type);
          if (concolic != nullptr && op.result.valid()) {
            concolic->values[op.result.index()] = 0;
          }
        }
        break;
      }
      case il::OpCode::Load: {
        const auto ops = function.operands(op);
        if (!ops.empty()) {
          if (concolic != nullptr) {
            const SymId addrSym = state.eval(ops[0]);
            uint64_t addrVal = 0;
            uint64_t loadedVal = 0;
            if (addrSym.valid() &&
                evalConcolicConcrete(function, pool, reader, concolic->entryRegs, concolic->seed,
                                     concolic->values, concolic->spReg, addrSym, addrVal)) {
              if (const auto it = concolic->mem.find(addrVal); it != concolic->mem.end()) {
                loadedVal = it->second;
              } else if (const auto sit = concolic->seed.memQwords.find(addrVal);
                         sit != concolic->seed.memQwords.end()) {
                loadedVal = sit->second;
              } else if (op.type.isScalarInteger() && op.type.bits() <= 64 &&
                         (op.type.bits() % 8) == 0) {
                const unsigned bytes = op.type.bits() / 8;
                std::array<std::byte, 8> buf{};
                if (reader(addrVal, std::span<std::byte>(buf).subspan(0, bytes))) {
                  for (unsigned b = 0; b < bytes; ++b) {
                    loadedVal |= static_cast<uint64_t>(buf[b]) << (b * 8);
                  }
                }
              }
            }
            if (op.type.isScalarInteger() && op.type.bits() <= 64) {
              loadedVal = zeroExtend(loadedVal, op.type.bits());
            }
            concolic->values[op.result.index()] = loadedVal;
          }
          state.bindLoad(op.result, op.type, ops[0]);
        }
        break;
      }
      case il::OpCode::Store: {
        const auto ops = function.operands(op);
        if (ops.size() >= 2) {
          if (concolic != nullptr) {
            const SymId addrSym = state.eval(ops[0]);
            const SymId valSym = state.eval(ops[1]);
            uint64_t addrVal = 0;
            uint64_t storeVal = 0;
            if (addrSym.valid() && valSym.valid() &&
                evalConcolicConcrete(function, pool, reader, concolic->entryRegs, concolic->seed,
                                     concolic->values, concolic->spReg, addrSym, addrVal) &&
                evalConcolicConcrete(function, pool, reader, concolic->entryRegs, concolic->seed,
                                     concolic->values, concolic->spReg, valSym, storeVal)) {
              concolic->mem[addrVal] =
                  op.type.isScalarInteger() ? zeroExtend(storeVal, op.type.bits()) : storeVal;
            }
          }
          state.recordStore(ops[0], op.type, ops[1]);
        }
        break;
      }
      case il::OpCode::ReadReg:
      case il::OpCode::Call:
        state.unmodeledEffect = true;
        if (op.definesValue()) {
          state.bindSymbolicValue(op.result, op.type);
          if (concolic != nullptr) {
            concolic->values[op.result.index()] = 0;
          }
        }
        break;
      case il::OpCode::Intrinsic:
        if (op.definesValue()) {
          state.bindSymbolicValue(op.result, op.type);
          if (concolic != nullptr) {
            concolic->values[op.result.index()] = 0;
          }
        }
        break;
      default:
        break;
    }
  }
}

[[nodiscard]] std::string seedSignature(const GuidedSymSeed& seed) {
  std::vector<std::pair<std::string, uint64_t>> regs(seed.regs.begin(), seed.regs.end());
  std::sort(regs.begin(), regs.end());
  std::string sig;
  for (const auto& [k, v] : regs) {
    sig += k;
    sig.push_back('=');
    sig += std::to_string(v);
    sig.push_back(';');
  }
  return sig;
}

void runConcolicGuided(const il::Function& function, const ByteReader& reader,
                       const EntryRegFacts* entryRegs,
                       std::span<const GuidedBranchTarget> branches,
                       const std::unordered_map<uint32_t, std::vector<std::size_t>>& targetMap,
                       const GuidedSymOptions& options,
                       const std::unordered_map<uint32_t, unsigned>& distToTarget,
                       const std::unordered_map<uint32_t, il::BlockId>& canaryFailSuccessor,
                       SymExprPool& pool, std::optional<SymId> spVar,
                       std::optional<il::RegId> spReg,
                       std::vector<GuidedSymResult>& results) {
  const bool hasExplicitSeeds = !options.seeds.empty();
  std::queue<GuidedSymSeed> seedQueue;
  std::unordered_set<std::string> seenSeeds;
  if (hasExplicitSeeds) {
    for (const GuidedSymSeed& s : options.seeds) {
      if (seenSeeds.insert(seedSignature(s)).second) {
        seedQueue.push(s);
      }
    }
  } else {
    GuidedSymSeed autoSeed;
    seenSeeds.insert(seedSignature(autoSeed));
    seedQueue.push(std::move(autoSeed));
  }

  unsigned traces = 0;
  std::unordered_set<uint64_t> flippedEdges;
  while (!seedQueue.empty() && traces < options.maxConcolicSeeds) {
    obs::checkpoint("guided-sym-concolic");
    const GuidedSymSeed seed = std::move(seedQueue.front());
    seedQueue.pop();
    ++traces;
    for (GuidedSymResult& r : results) {
      ++r.concolicTraces;
    }
    guidedSymConcolic().add();

    SymPathState state(function, reader, entryRegs, pool, spVar);
    ConcolicEnv env{seed, entryRegs, spReg, {}, seed.memQwords};
    il::BlockId cur = function.entryBlock();
    il::BlockId cameFrom = il::BlockId::invalid();

    while (cur.valid() && state.steps < options.maxConcolicSteps &&
           state.blockVisits(cur) < options.maxConcolicBlockRevisits) {
      obs::checkpoint("guided-sym-concolic-step");
      state.markVisited(cur);
      ++state.steps;

      stepBlockOps(function, pool, reader, cur, cameFrom, state, &env);

      if (const auto tIt = targetMap.find(cur.index()); tIt != targetMap.end()) {
        for (const std::size_t idx : tIt->second) {
          recordSolvedAtBlock(function, pool, reader, options, state.constraints, cameFrom,
                              branches[idx].expr, state, results[idx],
                              hasExplicitSeeds ? &seed : nullptr, entryRegs, &env.values, spReg);
        }
      }

      const il::OpId termId = function.block(cur).terminator();
      if (!termId.valid()) {
        break;
      }
      const il::Op& term = function.op(termId);
      if (term.code == il::OpCode::Branch) {
        const auto targets = function.targets(term);
        if (targets.empty() || !distToTarget.contains(targets[0].index())) {
          break;
        }
        cameFrom = cur;
        cur = targets[0];
      } else if (term.code == il::OpCode::CondBranch) {
        const auto ops = function.operands(term);
        const auto targets = function.targets(term);
        if (ops.empty() || targets.size() != 2) {
          break;
        }
        const SymId condSym = state.eval(ops[0]);
        uint64_t condConcrete = 0;
        if (!condSym.valid() ||
            !evalConcolicConcrete(function, pool, reader, entryRegs, seed, env.values, spReg,
                                  condSym, condConcrete)) {
          break;
        }
        const bool taken = condConcrete != 0;
        const il::BlockId takenSucc = taken ? targets[0] : targets[1];
        const il::BlockId otherSucc = taken ? targets[1] : targets[0];

        bool otherAllowed = distToTarget.contains(otherSucc.index());
        bool takenAllowed = distToTarget.contains(takenSucc.index());
        if (!options.exploreCanaryFailPaths) {
          if (const auto found = canaryFailSuccessor.find(termId.index());
              found != canaryFailSuccessor.end()) {
            if (found->second == otherSucc) otherAllowed = false;
            if (found->second == takenSucc) takenAllowed = false;
          }
        }

        if (otherAllowed) {
          const uint64_t edgeKey =
              (static_cast<uint64_t>(termId.index()) << 1) | (!taken ? 1ULL : 0ULL);
          if (flippedEdges.insert(edgeKey).second) {
            std::vector<PathConstraint> negated = state.constraints;
            negated.push_back(PathConstraint{condSym, !taken});
            if (!isDefinitelyUnsat(pool, reader, options, negated)) {
              GuidedSymSeed nextSeed;
              if (synthesizeSeedFromConstraints(function, pool, reader, options, negated, seed,
                                                nextSeed)) {
                if (seenSeeds.insert(seedSignature(nextSeed)).second) {
                  seedQueue.push(std::move(nextSeed));
                }
              }
            }
          }
        }

        if (!takenAllowed) {
          break;
        }
        state.constraints.push_back(PathConstraint{condSym, taken});
        cameFrom = cur;
        cur = takenSucc;
      } else if (term.code == il::OpCode::IndirectBranch) {
        const auto targets = function.targets(term);
        il::BlockId next = il::BlockId::invalid();
        for (const il::BlockId succ : targets) {
          if (distToTarget.contains(succ.index())) {
            next = succ;
            break;
          }
        }
        if (!next.valid()) {
          break;
        }
        cameFrom = cur;
        cur = next;
      } else {
        break;
      }
    }
  }
}

}  // namespace

namespace {

[[nodiscard]] il::BlockId pickLocalDomRoot(
    const il::Function& function, il::BlockId targetBlock,
    const std::unordered_map<uint32_t, unsigned>& distToTarget) {
  const Dominators dom = Dominators::compute(function);
  if (!dom.reachable(targetBlock)) {
    return il::BlockId::invalid();
  }
  il::BlockId cur = targetBlock;
  il::BlockId best = il::BlockId::invalid();
  for (unsigned step = 0; step < 4; ++step) {
    const il::BlockId parent = dom.idom(cur);
    if (!parent.valid() || parent == function.entryBlock()) {
      break;
    }
    const auto dIt = distToTarget.find(parent.index());
    if (dIt == distToTarget.end() || dIt->second > 6u) {
      break;
    }
    best = parent;
    cur = parent;
  }
  return best;
}

std::vector<GuidedSymResult> solveMultiFromRoot(const il::Function& function,
                                                const ByteReader& reader,
                                                const EntryRegFacts* entryRegs,
                                                il::BlockId startBlock,
                                                std::span<const GuidedBranchTarget> branches,
                                                const GuidedSymOptions& options,
                                                bool allowFallbacks) {
  std::vector<GuidedSymResult> results(branches.size());
  if (!options.enabled || !startBlock.valid() || !function.hasBlock(startBlock) ||
      branches.empty()) {
    return results;
  }

  std::unordered_map<uint32_t, std::vector<std::size_t>> targetMap;
  for (std::size_t i = 0; i < branches.size(); ++i) {
    if (branches[i].block.valid() && branches[i].expr.valid() &&
        function.hasBlock(branches[i].block)) {
      targetMap[branches[i].block.index()].push_back(i);
    }
  }
  if (targetMap.empty()) {
    return results;
  }

  const auto distToTarget = computeDistanceToTargets(function, branches);
  const auto startDistIt = distToTarget.find(startBlock.index());
  if (startDistIt == distToTarget.end()) {
    return results;
  }

  XDEC_SPAN(span, "analysis", "guided-sym-exec", "blocks", function.blockCount(), "targets",
            branches.size());

  std::unordered_map<uint32_t, il::BlockId> canaryFailSuccessor;
  if (!options.exploreCanaryFailPaths) {
    const StackFrame frame = StackFrame::compute(function);
    for (const StackCanarySave& save : findStackCanarySaves(function, frame)) {
      if (!function.hasOp(save.check)) {
        continue;
      }
      const auto targets = function.targets(function.op(save.check));
      if (targets.size() != 2) {
        continue;
      }
      const bool firstBare = looksLikeBareCallBlock(function, targets[0]);
      const bool secondBare = looksLikeBareCallBlock(function, targets[1]);
      if (firstBare != secondBare) {
        canaryFailSuccessor[save.check.index()] = firstBare ? targets[0] : targets[1];
      }
    }
  }

  SymExprPool pool(options.maxExprNodes);
  std::optional<SymId> spVar;
  std::optional<il::RegId> spReg;
  const StackFrame frame = StackFrame::compute(function);
  if (frame.stackPointer().valid() && function.registers().contains(frame.stackPointer())) {
    spReg = frame.stackPointer();
    const unsigned spBits = function.registers()[*spReg].bits;
    spVar = pool.mkVar(SymVarKey{SymVarKey::Kind::EntryReg, spReg->index()},
                       spBits == 0 ? 64u : spBits);
  }

  std::priority_queue<GuidedFrontier, std::vector<GuidedFrontier>, GuidedFrontierCompare> pq;
  uint64_t nextSeq = 0;
  pq.push(GuidedFrontier{
      startBlock,
      il::BlockId::invalid(),
      startDistIt->second,
      nextSeq++,
      SymPathState(function, reader, entryRegs, pool, spVar),
  });

  unsigned statesExplored = 0;
  unsigned prunedEdges = 0;
  bool droppedFrontier = false;
  const unsigned maxGlobalBlockPops = std::max(48u, options.maxStates / 4u);
  std::unordered_map<uint32_t, unsigned> blockPops;
  std::vector<bool> sawUnmodeledAtBranch(branches.size(), false);
  while (!pq.empty() && statesExplored < options.maxStates) {
    obs::checkpoint("guided-sym-exec");
    GuidedFrontier item = std::move(const_cast<GuidedFrontier&>(pq.top()));
    pq.pop();
    ++statesExplored;
    guidedSymStates().add();

    SymPathState& state = item.state;
    if (state.steps >= options.maxStepsPerPath) {
      droppedFrontier = true;
      continue;
    }
    if (state.blockVisits(item.block) >= options.maxBlockRevisits) {
      droppedFrontier = true;
      continue;
    }
    if (++blockPops[item.block.index()] > maxGlobalBlockPops) {
      droppedFrontier = true;
      continue;
    }
    state.markVisited(item.block);
    ++state.steps;

    const il::Block& block = function.block(item.block);
    const il::OpId termId = block.terminator();
    stepBlockOps(function, pool, reader, item.block, item.cameFrom, state);

    if (const auto tIt = targetMap.find(item.block.index()); tIt != targetMap.end()) {
      for (const std::size_t idx : tIt->second) {
        if (state.unmodeledEffect) {
          sawUnmodeledAtBranch[idx] = true;
        }
        recordSolvedAtBlock(function, pool, reader, options, state.constraints, item.cameFrom,
                            branches[idx].expr, state, results[idx]);
      }
    }

    if (!termId.valid()) {
      continue;
    }
    const il::Op& term = function.op(termId);
    switch (term.code) {
      case il::OpCode::Branch: {
        const auto targets = function.targets(term);
        if (!targets.empty()) {
          if (const auto dIt = distToTarget.find(targets[0].index()); dIt != distToTarget.end()) {
            pq.push(GuidedFrontier{targets[0], item.block, dIt->second, nextSeq++,
                                   std::move(state)});
          }
        }
        break;
      }
      case il::OpCode::CondBranch: {
        const auto ops = function.operands(term);
        const auto targets = function.targets(term);
        if (ops.empty() || targets.size() != 2) {
          break;
        }
        const SymId condSym = state.eval(ops[0]);
        bool tryTrue = distToTarget.contains(targets[0].index());
        bool tryFalse = distToTarget.contains(targets[1].index());
        if (!options.exploreCanaryFailPaths) {
          if (const auto found = canaryFailSuccessor.find(termId.index());
              found != canaryFailSuccessor.end()) {
            if (found->second == targets[0]) {
              tryTrue = false;
            } else if (found->second == targets[1]) {
              tryFalse = false;
            }
          }
        }

        const auto pushEdge = [&](il::BlockId succ, bool expected, SymPathState nextState) {
          if (condSym.valid()) {
            nextState.constraints.push_back(PathConstraint{condSym, expected});
            if (isDefinitelyUnsat(pool, reader, options, nextState.constraints)) {
              ++prunedEdges;
              guidedSymPruned().add();
              return;
            }
          }
          pq.push(GuidedFrontier{succ, item.block, distToTarget.at(succ.index()), nextSeq++,
                                 std::move(nextState)});
        };

        if (tryTrue && tryFalse) {
          uint64_t knownCond = 0;
          if (condSym.valid() && pool.isConst(condSym, knownCond)) {
            if (knownCond != 0) {
              ++prunedEdges;
              guidedSymPruned().add();
              pushEdge(targets[0], true, std::move(state));
            } else {
              ++prunedEdges;
              guidedSymPruned().add();
              pushEdge(targets[1], false, std::move(state));
            }
          } else {
            SymPathState cloned = state;
            pushEdge(targets[0], true, std::move(state));
            pushEdge(targets[1], false, std::move(cloned));
          }
        } else if (tryTrue) {
          pushEdge(targets[0], true, std::move(state));
        } else if (tryFalse) {
          pushEdge(targets[1], false, std::move(state));
        }
        break;
      }
      case il::OpCode::IndirectBranch: {
        const auto ops = function.operands(term);
        const auto targets = function.targets(term);
        if (targets.empty()) {
          break;
        }
        const SymId branchSym = ops.empty() ? SymId{} : state.eval(ops[0]);
        for (std::size_t i = 0; i < targets.size(); ++i) {
          const il::BlockId succ = targets[i];
          const auto dIt = distToTarget.find(succ.index());
          if (dIt == distToTarget.end()) {
            continue;
          }
          SymPathState nextState = (i + 1 == targets.size()) ? std::move(state) : state;
          const uint64_t succVa = function.block(succ).va;
          if (branchSym.valid() && targets.size() >= 2 && succVa != 0) {
            const SymId eqSym = pool.mkBinary(
                il::ExprOp::CmpEq, 1, branchSym,
                pool.mkConst(pool.get(branchSym).width, succVa));
            if (eqSym.valid()) {
              nextState.constraints.push_back(PathConstraint{eqSym, true, true});
              if (isDefinitelyUnsat(pool, reader, options, nextState.constraints)) {
                ++prunedEdges;
                guidedSymPruned().add();
                continue;
              }
            }
          }
          pq.push(GuidedFrontier{succ, item.block, dIt->second, nextSeq++, std::move(nextState)});
        }
        break;
      }
      default:
        break;
    }
  }

  const bool fromEntry = (startBlock == function.entryBlock());
  const bool hitBudget = !pq.empty() && statesExplored >= options.maxStates;
  bool needsConcolic = fromEntry && (!options.seeds.empty() || hitBudget);
  for (std::size_t i = 0; i < results.size(); ++i) {
    results[i].statesExplored = statesExplored;
    results[i].prunedEdges = prunedEdges;
    results[i].hitBudget = hitBudget;
    results[i].complete = fromEntry && !hitBudget && !droppedFrontier &&
                          !sawUnmodeledAtBranch[i] &&
                          results[i].incompletePredecessors.empty() &&
                          !results[i].targets.empty();
    if (fromEntry && targetMap.contains(branches[i].block.index()) &&
        results[i].targets.empty()) {
      needsConcolic = true;
    }
  }

  if (options.enableConcolic && needsConcolic) {
    runConcolicGuided(function, reader, entryRegs, branches, targetMap, options, distToTarget,
                      canaryFailSuccessor, pool, spVar, spReg, results);
  }

  // If a multi-target search left deep branches completely unreached (e.g. a
  // shallow branch absorbed `distToTarget` priority), grant each unreached
  // branch its own dedicated single-target distance gradient.
  if (allowFallbacks && branches.size() > 1) {
    std::vector<std::size_t> emptyIndices;
    for (std::size_t i = 0; i < branches.size(); ++i) {
      if (targetMap.contains(branches[i].block.index()) && results[i].targets.empty() &&
          results[i].incompletePredecessors.empty()) {
        emptyIndices.push_back(i);
      }
    }
    if (!emptyIndices.empty() && emptyIndices.size() <= 8) {
      GuidedSymOptions focusedOpts = options;
      focusedOpts.maxStates = emptyIndices.size() <= 4
                                  ? options.maxStates
                                  : std::max(128u, options.maxStates / 2u);
      for (const std::size_t idx : emptyIndices) {
        const std::array<GuidedBranchTarget, 1> single{branches[idx]};
        auto singleRes =
            solveMultiFromRoot(function, reader, entryRegs, startBlock, single, focusedOpts,
                               /*allowFallbacks=*/true);
        if (!singleRes[0].targets.empty()) {
          results[idx] = std::move(singleRes[0]);
        }
      }
    }
  } else if (allowFallbacks && branches.size() == 1 && results[0].targets.empty() &&
             (hitBudget || droppedFrontier)) {
    const il::BlockId localRoot = pickLocalDomRoot(function, branches[0].block, distToTarget);
    if (localRoot.valid()) {
      GuidedSymOptions localOpts = options;
      localOpts.enableConcolic = false;
      localOpts.seeds.clear();
      localOpts.maxStates = std::min(options.maxStates, 256u);
      auto localRes =
          solveMultiFromRoot(function, reader, entryRegs, localRoot, branches, localOpts,
                             /*allowFallbacks=*/false);
      if (!localRes[0].targets.empty()) {
        results[0].targets = std::move(localRes[0].targets);
        results[0].perPredecessorTargets = std::move(localRes[0].perPredecessorTargets);
        results[0].statesExplored += localRes[0].statesExplored;
        results[0].complete = false;
      }
    }
  }

  for (std::size_t i = 0; i < results.size(); ++i) {
    GuidedSymResult& r = results[i];
    std::sort(r.targets.begin(), r.targets.end());
    r.targets.erase(std::unique(r.targets.begin(), r.targets.end()), r.targets.end());
    for (auto& [predIdx, vec] : r.perPredecessorTargets) {
      std::sort(vec.begin(), vec.end());
      vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
    }
    XDEC_LOG_DEBUG(guidedSymLog(),
                   "branch[{:#x}]: targets={} complete={} incompletePreds={} states={} "
                   "dropped={} budget={} unmodeled={} concolic={}",
                   function.block(branches[i].block).va, r.targets.size(), r.complete,
                   r.incompletePredecessors.size(), r.statesExplored, droppedFrontier,
                   r.hitBudget, static_cast<bool>(sawUnmodeledAtBranch[i]), r.concolicTraces);
  }
  return results;
}

}  // namespace

std::vector<GuidedSymResult> solveMultiIndirectGuided(const il::Function& function,
                                                      const ByteReader& reader,
                                                      const EntryRegFacts* entryRegs,
                                                      std::span<const GuidedBranchTarget> branches,
                                                      const GuidedSymOptions& options) {
  const il::BlockId rootBlock =
      (options.startBlock.valid() && function.hasBlock(options.startBlock))
          ? options.startBlock
          : function.entryBlock();
  return solveMultiFromRoot(function, reader, entryRegs, rootBlock, branches, options,
                            /*allowFallbacks=*/true);
}

GuidedSymResult solveIndirectGuided(const il::Function& function, const ByteReader& reader,
                                    const EntryRegFacts* entryRegs, il::BlockId targetBlock,
                                    il::ExprId targetExpr, const GuidedSymOptions& options) {
  const std::array<GuidedBranchTarget, 1> single{GuidedBranchTarget{targetBlock, targetExpr}};
  auto results = solveMultiIndirectGuided(function, reader, entryRegs, single, options);
  return std::move(results[0]);
}

}  // namespace xdec::analysis
