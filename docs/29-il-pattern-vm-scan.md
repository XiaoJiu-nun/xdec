# IL 子图模式匹配、VM 语义分析与自动发现（`il_pattern` / `vm_analysis` / `vm_discover` / `vm-scan`）

本文档记录 `xdec` 中用于**通用 VM Handler 语义识别**的 SSA IL 子图匹配引擎（`il_pattern`）、跨块切片与上下文画像分析器（`vm_analysis`）、全自动候选表/分发器探测器（`vm_discover`），以及 CLI 命令 `xdec vm-scan`。

---

## 1. 设计目标

遵循 `xdec` 的架构边界（[00-core-vs-plugin-prompt.md](./00-core-vs-plugin-prompt.md)）：
- Core 只提供**保护器无关、架构无关**的 SSA IL 图匹配原语、切片效果汇总、代数等价归一化与通用上下文不变式推断；
- 不硬编码任何特定 VMP 厂商的字节码格式、混淆常量或特定二进制布局，使同一套能力可同时服务于**栈 VM（Stack VM）**、**寄存器 VM（Register VM）**、**混合架构 VM**以及经 OLLVM/CFF 混淆的解释器。

---

## 2. 核心组件

### 2.1 `il_pattern`：表达式与单块子图匹配
- 头文件：[include/xdec/analysis/il_pattern.h](../include/xdec/analysis/il_pattern.h)
- 实现：[src/analysis/il_pattern.cpp](../src/analysis/il_pattern.cpp)

1. **`PatExpr` 表达式模式树**：
   - `any(capture)` / `constant(capture)` / `constantEq(val, capture)`：通配符与常量匹配（同名捕获自动强等价约束）。
   - `op(ExprOp, args...)` / `anyBinOp(opCapture, lhs, rhs)` / `anyUnaryOp(opCapture, arg)`：匹配固定或任意单/双目 `il::ExprOp`，并对可交换算子自动互换左右操作数。
   - `load(addrPat, capture)`：穿透 SSA 中指向 `OpCode::Load` 的 `ExprOp::Value`。
   - `addOffset(basePat, offsetCapture)` / `addConst(basePat, offset)`：统一匹配 `Add`、`Sub` 及零偏移裸基址。
   - `unwrapCast(inner)`：穿透零个或多个 `ZExt` / `SExt` / `Trunc` / `Bitcast` / 零偏移 `Extract` 及无损位宽掩码（`0xff` / `0xffff` / `0xffffffff`）。
   - `indexedSlot(basePat, indexPat, scaleCapture, offsetCapture)`：复用 `effect_summary::decomposeIndexedSlot` 统一匹配动态下标寻址 `base + idx * scale + off`。
2. **`VmHandlerKind` 语义分类（加权评分仲裁 + 复合效应与位域输出）**：
   - **栈机（Stack VM，4 / 8 / 16 字节步长参数化）**：`StackBinOp`、`StackUnaryOp`、`StackPushConst`、`StackPushReg`、`StackPop`、`StackDup`、`StackSwap`、`StackLoadMem`、`StackStoreMem`、`StackCmp`、`StackLoadLocal`、`StackStoreLocal`、`StackAdj`
   - **寄存器机（Register VM，固定偏移 + 动态索引寄存器堆双形态）**：`RegBinOp`、`RegBinOpImm`、`RegUnaryOp`、`RegCast`、`RegCmp`、`RegFloatBinOp`、`RegMove`、`RegLoadConst`、`RegLoadMem`、`RegStoreMem`
   - **控制流、系统与调度开销**：`VmJump`、`VmCondJump`、`VmCall`、`VmSyscall`、`VmRet`、`DispatcherOverhead`
   - **结果附加字段**：`confidence`（0..100）、`sliceBlocks`、`bitfields`（`shift`/`mask`/`role`）与有序微操作列表 `effects`。

### 2.2 `vm_analysis`：多块切片、上下文画像、语义探测与桥接
- 头文件：[include/xdec/analysis/vm_analysis.h](../include/xdec/analysis/vm_analysis.h)
- 实现：[src/analysis/vm_analysis.cpp](../src/analysis/vm_analysis.cpp)、[src/analysis/vm_semantic_probe.cpp](../src/analysis/vm_semantic_probe.cpp)

1. **`extractHandlerSlice`（有界多块切片与碎片路径归并）**：从每个 Handler 入口出发，收集直到分发核心（`DispatcherShape` / `DispatchRegion` 识别出的 `hub`/`merge`/共享合并尾/其他 Handler 入口/`Return`/多路 `IndirectBranch`）之前的单入口多块区域；并支持将直连跳板/中间微指令串联归并（`mergeChainedTrampolines`，标记 `+chain`）。
2. **内存分区别名转发（Partitioned Slot Forwarding）与 Helper 过程间摘要**：
   - 将局部临时槽位划分为 `HostStack` / `PrimaryCtx` / `RegFile` / `VirtualStack` / `Other`，防止对动态下标 `RegFile[idx]` 或虚拟栈的写入误清 `ctx` / `insnWord` 控制字段转发缓存；
   - 支持 `summarizeVmHelperFunction` 提取纯计算（`PurePreserveCtx`）或有限上下文写（`CtxMutator`）被调函数摘要，跨纯辅助函数调用保留上下文与语义识别；
   - 保留后置 MBA 恒等化简（`(a^b)+2*(a&b)`、`(a&b)+(a|b)`、`x^0/x+0` 等）。
3. **I/O 行为指纹语义探测（`probeVmSliceSemantics`）**：
   - 针对深层 MBA、位运算拆解或内部条件分叉导致静态模式漏配的切片，抽出虚拟机输入槽（栈顶 / 动态索引寄存器 / 固定上下文槽）并用边界+确定性随机向量执行切片控制流求值；
   - 通过输入输出向量签名匹配并验证算术/逻辑/移位/比较及 `StackSwap` 等原语（标记 `+probe`），无视表达式语法结构混淆。
4. **`inferVmContextProfile`（全局 VM 上下文画像与可读排版）**：
   - 自动推断 `primaryCtxBase`、`vspSlot`（及 `stackSlotStride`）、`vpcSlot`、`primaryRegFileBase`（及 `regSlotScale`）、指令字槽位 `insnWordSlot` 与公共位域编码表 `commonBitfields`；
   - 识别 **OLLVM 状态变量槽（`stateVarSlots`）**、**自我回存/位域临时槽（`spillSlots`）** 以及 **批量寄存器交接簇（`handoffSpillSlots`）**。
5. **`discoverVmSliceBridges`（多轮收敛式局部引导切片桥接）**：对陷入未解析 `IndirectBranch` 的截断切片，以切片入口作为 `GuidedSymOptions::startBlock` 执行轻量级有界符号探索，并在 `vm-scan` 中多轮增量回灌重编译直至收敛。

### 2.3 `vm_discover`：静态镜像 + 数据流驱动跳表发现
- 头文件：[include/xdec/analysis/vm_discover.h](../include/xdec/analysis/vm_discover.h)
- 实现：[src/analysis/vm_discover.cpp](../src/analysis/vm_discover.cpp)

- **镜像级扫描（`discoverVmCandidates`）**：扫描 `.data` / `.data.rel.ro` / `.rodata`（跳过 `.init_array`、`.got`、`.plt` 等加载器元数据节区）中的连续 64-bit 指针或 32-bit 相对偏移表，区分**函数内块跳表（`intra-fn`）**与**独立函数表（`func-table`）**，并结合 `br reg` 密度定位分发器。
- **IL 数据流加密表恢复（`discoverEncodedTablesFromIL` & `decodeVmTableTargets`）**：当跳表经过 XOR 掩码、线性偏置（`bias`）或位移压缩编码时，从 `IndirectBranch` 目标计算式沿 SSA/Phi `def-use` 链提取 `JumpTable` 解码参数并从镜像解码校验目标代码块。

### 2.4 `vm_lifter`（`xdec_devirt`）：部分求值联动与通用字节码重提升
- 头文件：[include/xdec/devirt/vm_lifter.h](../include/xdec/devirt/vm_lifter.h)
- 实现：[src/devirt/vm_lifter.cpp](../src/devirt/vm_lifter.cpp)

- **`specializeVmDispatcherIL`**：将 `inferVmContextProfile` 识别出的 CFF/VM 状态槽传入 `devirt::Specializer` 与只读 `LayeredByteReader`，在 Cfg 阶段剥离常量状态分派并重新优化至 `Vars` 阶段；
- **`VmBytecodeLifter`**：基于已识别的 `VmAnalysisResult`（位域 `commonBitfields` + 每个 Opcode 对应的 `VmHandlerMatch` 语义）从动态或静态字节码段解码指令流，通过 `il::FunctionBuilder` 构建标准 `Cfg` 成熟度 `il::Function`，直接对接 `decompile::decompileFromIL()` 还原可读 C 代码与 `DiffVerifier` 差分验证。

---

## 3. CLI 命令：`xdec vm-scan`

- 实现：[src/tools/cli/cmd_pipeline.cpp](../src/tools/cli/cmd_pipeline.cpp)（注册于 [dispatch.cpp](../src/tools/cli/dispatch.cpp)、[common.cpp](../src/tools/cli/common.cpp)）

支持以下扫描、闭环去混淆与字节码重反编译模式（默认自动加载 `ollvm_deobf` 插件，可通过 `--no-default-plugins` 关闭）：

```bash
# 1. 自动发现候选表与分发器（只列候选 / 选中最高分候选直接分析）
xdec vm-scan <binary> --auto [--json]
xdec vm-scan <binary> --auto-scan [--bridge] [--bridge-iters <n>] [--specialize] [--rounds <n>] [--json]

# 2. 独立 Handler 函数跳表模式
xdec vm-scan <binary> --table <addr> --count <n> [--stride <4|8>] [--base <addr>] [--rounds <n>] [--json]

# 3. 单分发器（含自动 IL 数据流恢复加密跳表 & Helper 摘要）
xdec vm-scan <binary> <addr|-s sym> [--bridge] [--bridge-iters <n>] [--specialize] [--no-helpers] [--rounds <n>] [--json]

# 4. 分发器 + 函数内跳表联合分析 + 闭环桥接/特化/隔离式单Handler重提升（--table模式默认启用，--deep全量重算 / --no-deep关闭）
xdec vm-scan <binary> <addr|-s sym> --table <addr> --count <n> [--stride <4|8>] [--base <addr>] [--bridge] [--specialize] [--deep|--no-deep] [--rounds <n>] [--json]

# 5. 端到端字节码重提升与反编译出 C（可选先通过 ExecSession 运行解密引导例程）
xdec vm-scan <binary> <addr> --table <addr> --count <n> --devirt <bytecode_addr> [--bootstrap <init_addr>] [--bc-count <n>] [--bc-width <1|2|4|8>] [-o <out.c>]
```

---

## 4. 单元测试

- 测试文件：
  - [tests/analysis/test_il_pattern.cpp](../tests/analysis/test_il_pattern.cpp)（`[il-pattern]`）
  - [tests/analysis/test_vm_analysis.cpp](../tests/analysis/test_vm_analysis.cpp)（`[vm-analysis]`、`[vm-discover]`）
  - [tests/devirt/test_devirt.cpp](../tests/devirt/test_devirt.cpp)（`[devirt][vm-lifter]`）
- 覆盖：`UnwrapCast` / `IndexedSlot`、优先级冲突仲裁、多块切片与分区别名本地临时槽转发、Pure/Mutator Helper 摘要、I/O 行为指纹破解深层位运算 MBA 与 `StackSwap`、动态索引寄存器堆、多步长栈机、指令字位域编码与微操作序列输出、MBA/恒等折算、批量交接 spill 簇去噪、IL 数据流提取 XOR+bias 加密跳表、镜像 `discoverVmCandidates` 自动探测，以及 `VmBytecodeLifter -> DiffVerifier -> decompileFromIL` 全链路端到端还原 C。
