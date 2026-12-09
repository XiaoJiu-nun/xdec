# IL 子图模式匹配与 VMP Handler 批量扫描（`il_pattern` / `vm-scan`）

本文档记录 `xdec` 中用于**通用 VM Handler 语义识别**的 SSA IL 子图模式匹配引擎，以及基于该引擎实现的批量扫描 CLI 命令 `xdec vm-scan`。

---

## 1. 设计目标

遵循 `xdec` 的架构边界（[00-core-vs-plugin-prompt.md](./00-core-vs-plugin-prompt.md)）：
- Core 只提供**保护器无关、架构无关**的 SSA IL 图匹配原语与通用栈机/寄存器机语义模板；
- 不硬编码任何特定 VMP 厂商的字节码格式或解密逻辑，使同一套能力可同时服务于**栈 VM（Stack VM）**、**寄存器 VM（Register VM）**以及混合形态的虚拟机。

---

## 2. 核心组件：`il_pattern`

- 头文件：[include/xdec/analysis/il_pattern.h](../include/xdec/analysis/il_pattern.h)
- 实现：[src/analysis/il_pattern.cpp](../src/analysis/il_pattern.cpp)

### 2.1 `PatExpr` 表达式模式树
提供可组合的流式模式构造器：
- `any(capture)` / `constant(capture)` / `constantEq(val, capture)`：通配符与常量匹配。
  - **同名捕获等价约束**：同一捕获名如果在模式中出现多次，所有位置必须绑定到完全相同的 `ExprId`、常量、偏移或操作符。
- `op(ExprOp, args...)` / `anyBinOp(opCapture, lhs, rhs)` / `anyUnaryOp(opCapture, arg)`：
  - 匹配固定或任意单/双目 `il::ExprOp`；
  - 对可交换算子（`Add`、`Mul`、`And`、`Or`、`Xor`、`CmpEq`、`CmpNe`）自动尝试左右操作数互换匹配。
- `load(addrPat, capture)`：穿透 SSA 中指向 `OpCode::Load` 的 `ExprOp::Value`，将访存地址接入数据流子图匹配。
- `addOffset(basePat, offsetCapture)` / `addConst(basePat, offset)`：统一匹配 `Add(base, off)`、`Sub(base, -off)` 以及零偏移裸 `base`。

### 2.2 `SubgraphPattern` 多指令子图匹配
- `SubgraphPattern::addOp(OpPattern)` 组合多条 `il::Op` 规则（如多条 `Store`、`CondBranch`）。
- `matchBlock` / `findAllInBlock` / `matchFunction` 在基本块内按**任意指令顺序**搜索非重叠的 `OpId` 组合（自动跳过周边 `vPC` 更新或混淆噪音指令），并通过 `MatchBindings` 返回所有捕获结果。

### 2.3 内置 VM Handler 分类器
提供块级 `classifyVmHandlerBlock(fn, block)` 与函数级 `classifyVmHandler(fn)`，目前覆盖 14 类通用语义（`VmHandlerKind`）：
- **栈机（Stack VM）**：`StackBinOp`、`StackUnaryOp`、`StackPushConst`、`StackPop`、`StackDup`、`StackSwap`、`StackLoadMem`、`StackStoreMem`
- **寄存器机（Register VM）**：`RegBinOp`、`RegUnaryOp`、`RegMove`、`RegLoadConst`
- **控制流与外部调用**：`VmCondJump`、`VmCall`

---

## 3. CLI 命令：`xdec vm-scan`

- 实现：[src/tools/cli/cmd_pipeline.cpp](../src/tools/cli/cmd_pipeline.cpp)（注册于 [dispatch.cpp](../src/tools/cli/dispatch.cpp)、[common.cpp](../src/tools/cli/common.cpp)）

支持两种工作模式（默认自动加载 `ollvm_deobf` 插件先洗掉内部混淆，可通过 `--no-default-plugins` 关闭）：

### 3.1 跳表模式（Handler 表）
```bash
xdec vm-scan <binary> --table <addr> --count <n> [--stride <4|8>] [--base <addr>] [--rounds <n>] [--json]
```
- `--stride 8`（默认）：从 `<table_addr>` 连续读取 `n` 个 64-bit Handler 函数指针。
- `--stride 4`：读取 `n` 个有符号 32-bit 相对偏移，加上 `--base`（默认等于 `--table`）得到目标地址。
- 对每个唯一 Handler 地址反编译至 `Vars` 成熟度并运行 `classifyVmHandler`，输出 `opcode -> 地址 -> 语义 / 操作符 / 偏移 / 常量` 映射表或 JSON。

### 3.2 分发器模式（单函数 `switch` / 间接跳转）
```bash
xdec vm-scan <binary> <addr|-s sym> [--rounds <n>] [--json]
```
- 反编译分发器函数后，抽取多路 `IndirectBranch`（目标数 `>= 3`）的分支目标块（若无则回退为全块扫描），逐块运行 `classifyVmHandlerBlock` 并汇总输出。

---

## 4. 单元测试

- 测试文件：[tests/analysis/test_il_pattern.cpp](../tests/analysis/test_il_pattern.cpp)
- 测试标签：`[il-pattern]`
- 覆盖栈机二元运算（含噪音指令与逆序 `Store`）、`StackPushConst`、`StackDup`、`StackSwap`、`StackLoadMem`、`StackStoreMem`、寄存器机 `RegBinOp` / `RegMove` / `RegLoadConst`、`VmCondJump`，以及跨基准指针不一致时的负向拒绝验证。
