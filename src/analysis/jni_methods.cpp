#include "xdec/analysis/jni_methods.h"

#include <array>
#include <cstddef>
#include <format>

namespace xdec::analysis {

namespace {

constexpr uint64_t kRegisterNativesOffset = 0x6b8;  // index 215 * 8

[[nodiscard]] il::ExprId peelCasts(const il::Function& fn, il::ExprId id) noexcept {
  for (unsigned d = 0; d < 6; ++d) {
    const il::Expr& e = fn.expr(id);
    if (e.op == il::ExprOp::ZExt || e.op == il::ExprOp::SExt ||
        e.op == il::ExprOp::Trunc || e.op == il::ExprOp::Bitcast) {
      id = e.operand(0);
      continue;
    }
    break;
  }
  return id;
}

[[nodiscard]] bool isRegisterNativesTarget(const il::Function& fn, il::ExprId target,
                                           il::ExprId firstArg) noexcept {
  const il::Expr& outer = fn.expr(peelCasts(fn, target));
  if (outer.op != il::ExprOp::Value) {
    return false;
  }
  const il::ValueId outerVid{static_cast<uint32_t>(outer.immediate)};
  if (!fn.hasValue(outerVid) || !fn.hasOp(fn.value(outerVid).definition)) {
    return false;
  }
  const il::Op& outerDef = fn.op(fn.value(outerVid).definition);
  if (outerDef.code != il::OpCode::Load) {
    return false;
  }
  const il::ExprId addrId = peelCasts(fn, fn.operands(outerDef)[0]);
  const il::Expr& addr = fn.expr(addrId);
  if (addr.op != il::ExprOp::Add) {
    return false;
  }
  il::ExprId vptrExpr;
  uint64_t off = 0;
  if (fn.asConstant(addr.operand(1), off)) {
    vptrExpr = peelCasts(fn, addr.operand(0));
  } else if (fn.asConstant(addr.operand(0), off)) {
    vptrExpr = peelCasts(fn, addr.operand(1));
  } else {
    return false;
  }
  if (off != kRegisterNativesOffset) {
    return false;
  }
  const il::Expr& vptr = fn.expr(vptrExpr);
  if (vptr.op != il::ExprOp::Value) {
    return false;
  }
  const il::ValueId vptrVid{static_cast<uint32_t>(vptr.immediate)};
  if (!fn.hasValue(vptrVid) || !fn.hasOp(fn.value(vptrVid).definition)) {
    return false;
  }
  const il::Op& vptrDef = fn.op(fn.value(vptrVid).definition);
  if (vptrDef.code != il::OpCode::Load) {
    return false;
  }
  return peelCasts(fn, fn.operands(vptrDef)[0]) == peelCasts(fn, firstArg);
}

[[nodiscard]] std::string parseJniType(std::string_view& sig, bool isReturn) {
  if (sig.empty()) {
    return {};
  }
  const char ch = sig.front();
  sig.remove_prefix(1);
  switch (ch) {
    case 'V': return isReturn ? "void" : "";
    case 'Z': return "jboolean";
    case 'B': return "jbyte";
    case 'C': return "jchar";
    case 'S': return "jshort";
    case 'I': return "jint";
    case 'J': return "jlong";
    case 'F': return "jfloat";
    case 'D': return "jdouble";
    case 'L': {
      const std::size_t semi = sig.find(';');
      if (semi == std::string_view::npos) {
        return {};
      }
      const std::string_view cls = sig.substr(0, semi);
      sig.remove_prefix(semi + 1);
      if (cls == "java/lang/String") {
        return "jstring";
      }
      if (cls == "java/lang/Class") {
        return "jclass";
      }
      if (cls == "java/lang/Throwable") {
        return "jthrowable";
      }
      return "jobject";
    }
    case '[': {
      if (sig.empty()) {
        return {};
      }
      const char elem = sig.front();
      switch (elem) {
        case 'Z': sig.remove_prefix(1); return "jbooleanArray";
        case 'B': sig.remove_prefix(1); return "jbyteArray";
        case 'C': sig.remove_prefix(1); return "jcharArray";
        case 'S': sig.remove_prefix(1); return "jshortArray";
        case 'I': sig.remove_prefix(1); return "jintArray";
        case 'J': sig.remove_prefix(1); return "jlongArray";
        case 'F': sig.remove_prefix(1); return "jfloatArray";
        case 'D': sig.remove_prefix(1); return "jdoubleArray";
        default: {
          while (!sig.empty() && sig.front() == '[') {
            sig.remove_prefix(1);
          }
          if (parseJniType(sig, false).empty()) {
            return {};
          }
          return "jobjectArray";
        }
      }
    }
    default:
      return {};
  }
}

}  // namespace

std::vector<JniNativeEntry> extractRegisterNatives(const il::Function& fn,
                                                   const MemoryFacts& memory,
                                                   const ByteReader& reader) {
  std::vector<JniNativeEntry> out;
  if (!reader) {
    return out;
  }

  const auto readU64 = [&](uint64_t va, uint64_t& val) {
    const LoaderValue rel = memory.loaderValueAt(va);
    if (rel.hasAddress) {
      val = rel.address;
      return true;
    }
    std::array<std::byte, 8> buf{};
    if (!reader(va, buf)) {
      return false;
    }
    val = 0;
    for (std::size_t i = 0; i < 8; ++i) {
      val |= static_cast<uint64_t>(buf[i]) << (i * 8);
    }
    return true;
  };

  const auto readCString = [&](uint64_t va) -> std::string {
    if (va == 0) {
      return {};
    }
    std::array<std::byte, 128> buf{};
    if (!reader(va, buf)) {
      return {};
    }
    std::string s;
    for (std::byte b : buf) {
      const char c = static_cast<char>(b);
      if (c == '\0') {
        return s;
      }
      if (c < 0x20 || c > 0x7e) {
        return {};
      }
      s.push_back(c);
    }
    return s;
  };

  for (const il::BlockId bid : fn.blockHandles()) {
    for (const il::OpId opId : fn.block(bid).ops) {
      const il::Op& op = fn.op(opId);
      if (op.code != il::OpCode::Call) {
        continue;
      }
      const auto ops = fn.operands(op);
      if (ops.size() < 5 || !isRegisterNativesTarget(fn, ops[0], ops[1])) {
        continue;
      }
      uint64_t methodsVa = 0;
      uint64_t count = 0;
      if (!fn.asConstantThroughCasts(ops[3], methodsVa) ||
          !fn.asConstantThroughCasts(ops[4], count) ||
          count == 0 || count > 128) {
        continue;
      }
      for (uint64_t i = 0; i < count; ++i) {
        const uint64_t entryVa = methodsVa + i * 24;
        uint64_t namePtr = 0;
        uint64_t sigPtr = 0;
        uint64_t fnPtr = 0;
        if (!readU64(entryVa, namePtr) || !readU64(entryVa + 8, sigPtr) ||
            !readU64(entryVa + 16, fnPtr) || fnPtr == 0) {
          break;
        }
        std::string name = readCString(namePtr);
        std::string sig = readCString(sigPtr);
        if (!name.empty() && !sig.empty()) {
          out.push_back(JniNativeEntry{std::move(name), std::move(sig), fnPtr});
        }
      }
    }
  }
  return out;
}

std::string jniSignatureToHdecl(std::string_view funcName, std::string_view jniSig) {
  if (funcName.empty() || jniSig.empty() || jniSig.front() != '(') {
    return {};
  }
  jniSig.remove_prefix(1);
  const std::size_t closeParen = jniSig.find(')');
  if (closeParen == std::string_view::npos) {
    return {};
  }
  std::string_view paramStr = jniSig.substr(0, closeParen);
  std::string_view retStr = jniSig.substr(closeParen + 1);

  std::vector<std::string> params;
  while (!paramStr.empty()) {
    std::string ty = parseJniType(paramStr, false);
    if (ty.empty()) {
      return {};
    }
    params.push_back(std::move(ty));
  }
  const std::string retType = parseJniType(retStr, true);
  if (retType.empty() || !retStr.empty()) {
    return {};
  }

  std::string decl = std::format("{} {}(JNIEnv *env, jobject thiz", retType, funcName);
  for (std::size_t i = 0; i < params.size(); ++i) {
    decl += std::format(", {} a{}", params[i], i);
  }
  decl += ");";
  return decl;
}

}  // namespace xdec::analysis
