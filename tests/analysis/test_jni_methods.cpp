#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cstring>
#include <span>

#include "xdec/analysis/jni_methods.h"
#include "xdec/il/function.h"
#include "xdec/il/register_file.h"
#include "xdec/support/reader.h"

using namespace xdec;

TEST_CASE("jniSignatureToHdecl converts standard JNI descriptors to prototypes",
          "[analysis][jni]") {
  CHECK(analysis::jniSignatureToHdecl("nativeInit", "(Landroid/content/Context;)V") ==
        "void nativeInit(JNIEnv *env, jobject thiz, jobject a0);");
  CHECK(analysis::jniSignatureToHdecl("sign", "(ILjava/lang/String;[B)Ljava/lang/String;") ==
        "jstring sign(JNIEnv *env, jobject thiz, jint a0, jstring a1, jbyteArray a2);");
  CHECK(analysis::jniSignatureToHdecl("check", "([[IJD)Z") ==
        "jboolean check(JNIEnv *env, jobject thiz, jobjectArray a0, jlong a1, jdouble a2);");
  CHECK(analysis::jniSignatureToHdecl("bad", "not_a_sig").empty());
}

TEST_CASE("extractRegisterNatives reads JNINativeMethod table from image", "[analysis][jni]") {
  il::RegisterFile rf;
  const il::RegId x0 = rf.add("x0", 64, il::RegClass::General);

  il::Function fn(Arch::AArch64, rf, 0x1000);
  const il::BlockId entry = fn.createBlock(0x1000);
  fn.setEntryBlock(entry);

  const il::ValueId envVal = fn.appendReadReg(entry, 0x1000, x0);
  const il::ExprId env = fn.valueRef(envVal);
  const il::ValueId vptr = fn.appendLoad(entry, 0x1004, il::Type::integer(64), env);
  const il::ExprId slotAddr = fn.binary(il::ExprOp::Add, fn.valueRef(vptr),
                                        fn.constant(il::Type::integer(64), 0x6b8));
  const il::ValueId fnPtr = fn.appendLoad(entry, 0x1008, il::Type::integer(64), slotAddr);

  const il::OpId callId = fn.appendCall(entry, 0x100c, fn.valueRef(fnPtr), il::Type::integer(32));
  const std::array<il::ExprId, 5> callOps{
      fn.valueRef(fnPtr),
      env,
      fn.constant(il::Type::integer(64), 0),
      fn.constant(il::Type::integer(64), 0x8000),
      fn.constant(il::Type::integer(64), 1),
  };
  fn.setOperands(callId, callOps);
  fn.appendReturn(entry, 0x1010);
  fn.rebuildEdges();

  const char kName[] = "nativeFoo";
  const char kSig[] = "(I)Z";
  const std::array<uint64_t, 3> tableEntry{0x9000, 0x9020, 0x20000};
  const ByteReader reader = [&](uint64_t va, std::span<std::byte> out) -> Result<void> {
    if (va >= 0x8000 && va + out.size() <= 0x8000 + sizeof(tableEntry)) {
      const auto* p = reinterpret_cast<const std::byte*>(tableEntry.data());
      std::memcpy(out.data(), p + (va - 0x8000), out.size());
      return {};
    }
    if (va >= 0x9000 && va < 0x9000 + sizeof(kName)) {
      const std::size_t off = static_cast<std::size_t>(va - 0x9000);
      const std::size_t n = std::min(out.size(), sizeof(kName) - off);
      std::memcpy(out.data(), kName + off, n);
      return {};
    }
    if (va >= 0x9020 && va < 0x9020 + sizeof(kSig)) {
      const std::size_t off = static_cast<std::size_t>(va - 0x9020);
      const std::size_t n = std::min(out.size(), sizeof(kSig) - off);
      std::memcpy(out.data(), kSig + off, n);
      return {};
    }
    return err(DiagCode::UnmappedAddress, "unmapped");
  };

  const auto entries = analysis::extractRegisterNatives(fn, MemoryFacts{}, reader);
  REQUIRE(entries.size() == 1);
  CHECK(entries[0].name == "nativeFoo");
  CHECK(entries[0].signature == "(I)Z");
  CHECK(entries[0].fnVa == 0x20000);
}
