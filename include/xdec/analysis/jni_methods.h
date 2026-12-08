// JNI RegisterNatives table extraction and signature-to-C-prototype mapping.
//
// Scans a lifted/SSA function for calls to `(*env)->RegisterNatives(env, clazz,
// methods, nMethods)` (slot +0x6b8 in JNINativeInterface), reads the
// `JNINativeMethod` entries from the binary image, and translates JNI descriptor
// strings (e.g. `(ILjava/lang/String;[B)Z`) into `.hdecl` prototypes so
// dynamically registered native methods can be automatically named and typed.
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "xdec/il/function.h"
#include "xdec/support/reader.h"

namespace xdec::analysis {

struct JniNativeEntry {
  std::string name;
  std::string signature;
  uint64_t fnVa = 0;
};

/// Extracts `JNINativeMethod` entries from any `RegisterNatives` calls inside
/// `fn` whose `methods` pointer and `nMethods` count are static constants.
[[nodiscard]] std::vector<JniNativeEntry> extractRegisterNatives(
    const il::Function& fn, const MemoryFacts& memory, const ByteReader& reader);

/// Converts a JNI method name and signature descriptor (e.g. `(I[B)V`) into a
/// `.hdecl` C prototype with `(JNIEnv *env, jobject thiz, ...)`.
/// Returns an empty string if `jniSig` is malformed.
[[nodiscard]] std::string jniSignatureToHdecl(std::string_view funcName,
                                              std::string_view jniSig);

}  // namespace xdec::analysis
