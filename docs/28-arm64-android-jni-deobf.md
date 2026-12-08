# ARM64 Android `.so` 反编译增强：JNI 语义恢复、切片求解与 OLLVM 清理

本文档总结了面向 **ARM64 (AArch64) Android `.so`** 反编译场景的多项增强，涵盖 **JNI 类型与伪代码可读性**、**无 Z3 间接跳转切片求解**、**OLLVM 混淆清理** 以及 **调用参数裁剪**。

---

## 1. JNI 类型预设与伪代码语义恢复

### 1.1 完整 `jni.h` 函数表与类型预设
- 文件：[types/presets/android-ndk.hdecl](../types/presets/android-ndk.hdecl)
- 补全了 `struct JNIInvokeInterface`（8 个槽位，`+0x00 .. +0x38`）与 `JNI_OnLoad` / `JNI_OnUnload` 原型。
- 将 `struct JNINativeInterface` 从原有的 8 项扩展为完整的 **233 个标准 `jni.h` 方法**（`+0x00 .. +0x740`），覆盖 `FindClass`、`GetMethodID`、`Call*Method`、`GetStringUTFChars`、`RegisterNatives` 等全部标准接口。

### 1.2 JNI 双重解引用虚表调用识别与变量类型传播
- 文件：[src/emit/ast_lower.cpp](../src/emit/ast_lower.cpp)
- **虚表调用恢复**：在 `lowerCall` 中识别 `call(load(load(obj) + offset), obj, ...)` 形态，结合 `TypeDatabase` 还原为 `(*obj)->MethodName(...)`（例如 `(*var_158)->FindClass(...)`、`(*var_188)->GetEnv(...)`、`(*var_160)->GetJavaVM(...)`），并按方法原型裁剪多余的 ABI 寄存器参数。
- **出参栈槽类型传播**：识别 `GetEnv` / `AttachCurrentThread` 等写入出参指针栈槽的调用，自动将目标栈槽（及后续读取）传播为对应的 `JNIEnv*` 类型，使后续 JNI 调用链路自动连贯识别。
- **`RegisterNatives` 注释解码与字符串常量内联**：对 `RegisterNatives` 调用解析 `JNINativeMethod[]` 表并输出摘要注释；在 `lowerCallArgument` 中对单跳只读 `const char*` 指针内联还原为字符串字面量。

### 1.3 `RegisterNatives` 静态提取与 `--jni-auto` 批量反编译
- 文件：[include/xdec/analysis/jni_methods.h](../include/xdec/analysis/jni_methods.h)、[src/analysis/jni_methods.cpp](../src/analysis/jni_methods.cpp)、[src/tools/cli/cmd_pipeline.cpp](../src/tools/cli/cmd_pipeline.cpp)
- 实现 `extractRegisterNatives` 与 `jniSignatureToHdecl`，可从 `.rodata` / `.data` 中静态提取 `{name, signature, fnPtr}` 三元组并转换 JNI 签名为 C `.hdecl` 原型。
- CLI 新增 `--jni-auto` 参数，支持自动发现 `RegisterNatives` 注册的 native 方法并批量生成带签名类型的反编译输出。
- 默认自动加载 `ollvm_deobf` 插件（可通过 `--no-default-plugins` 关闭）。

---

## 2. 无 Z3 间接跳转切片求解器（`SliceSolver`）

- 文件：[include/xdec/analysis/slice_solver.h](../include/xdec/analysis/slice_solver.h)、[src/analysis/slice_solver.cpp](../src/analysis/slice_solver.cpp)、[src/passes/cfg/resolve_indirect.cpp](../src/passes/cfg/resolve_indirect.cpp)
- 作为 `ResolveIndirect` 的补充求解器（无需引入 Z3 依赖），在 `PathExplorer` 未覆盖的路径约束或位掩码分发场景下进行后向切片求解：
  - **路径约束收集**：沿支配树收集 `CondBranch` 以及已解析多目标 `IndirectBranch` 的等式路径约束。
  - **域缩窄**：结合 KnownBits、无符号区间与 `observedMask` 收缩候选空间，在有界笛卡尔积内做具体求值（支持镜像内存 `Load`）。
  - **控制流与栈转发**：支持有限分支 `Phi` 展开（`PhiChoice`）、`Select` 1-bit 布尔抽象（`BoolCond` + `canonicalBoolCond` 规范化）以及支配链栈槽 `Store -> Load` 转发（`findStackStore`）。
  - **`PhiChoice` 边条件关联**：为 `Phi` 的每个入边关联前驱块的 `CondBranch` / `IndirectBranch` 边条件，剪除跨路径不成立的 `(Phi臂, 分支条件)` 伪组合。
  - **`ValueSet` 多目标精化**：当 `valueSetCandidates` 返回多个候选地址时，使用 `solveIndirectSlice` 进行路径敏感过滤。

---

## 3. OLLVM 混淆清理与 SSA 稳定性修复

- 文件：[plugins/ollvm_deobf.cpp](../plugins/ollvm_deobf.cpp)、[src/passes/ssa/phi_simplify.cpp](../src/passes/ssa/phi_simplify.cpp)
- **2-way `.data` 间接跳转折叠（`foldTwoWayOllvmBranches`）**：在 `ollvm_deobf` 插件中，对已解析为恰好 2 个目标且目标表达式包含唯一 `Select` 条件的 `IndirectBranch`，分别按 `true` / `false` 评估 `.data` 表项与偏移并还原为原生 `CondBranch`，消除大量冗余的跳转表 `if` 嵌套。
- **多 Phi 状态机识别**：改进 `OllvmStateThreadPass` 在存在多个不逃逸 `Phi` 时优先选取被块终结指令引用的状态 `Phi`。
- **`simplifyPhis` 环保护与可达性过滤**：在 `phi_simplify.cpp` 中为 `applyLocal` 添加防递归环保护，并跳过不可达基本块中的 `Phi` 折叠，避免不可达死循环引发栈溢出或 SSA 校验失败。

---

## 4. 调用参数与原型约束裁剪

- 文件：[src/decompile/driver.cpp](../src/decompile/driver.cpp)
- **原型外入口寄存器清除（`replaceEntryArgsPastProto`）**：当函数在类型库中具备非可变参数的已知原型（如 `jint JNI_OnLoad(JavaVM* vm, void* reserved)` 仅 2 个参数）时，在 `Ssa` 阶段将超出原型数量的入口寄存器 `EntryReg(x2..x7)` 替换为 `Undef`，防止生成多余的 `arg3..arg8 /* beyond the prototype */`。
- **内部/小函数参数推导（`inferCalleeArgCount` / `trimInternalCallArities`）**：将内部被调函数的参数推导升级至 `Maturity::Ssa`（结合 `apply-types` 与深度 2 递归裁剪），并结合 `isDeadCallerScratch` 裁剪未使用的尾部 `x0..x7` 参数。

---

## 5. MSVC 可移植性补充

- 文件：[src/analysis/known_bits.cpp](../src/analysis/known_bits.cpp)
- 为 `__int128` 与 `__builtin_bswap*` 补充 `#ifdef _MSC_VER` 局部回退实现（`_umul128`、`_mul128`、`_byteswap_ulong`、`_byteswap_uint64`），使核心库与测试在 MSVC 下可直接编译通过。

---

## 6. 单元测试覆盖

- 新增测试：[tests/analysis/test_slice_solver.cpp](../tests/analysis/test_slice_solver.cpp)、[tests/analysis/test_jni_methods.cpp](../tests/analysis/test_jni_methods.cpp)
- 相关测试标签：`[slice-solver]`、`[jni]`、`[emit]`、`[types]`、`[driver]`、`[cfg]`、`[ssa]`。
