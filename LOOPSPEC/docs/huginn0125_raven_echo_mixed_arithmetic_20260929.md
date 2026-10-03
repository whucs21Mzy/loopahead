# Huginn-0125 Raven mixed/arithmetic 对比测试（2026-09-29）

## 配置

- 模型：`models/huginn-0125`，Raven-32。
- GPU：6、8、9；每张卡按相同顺序运行三种模式。
- 提示：`mixed` 三条提示和 `arithmetic` 一条提示；每条生成 512 token，单轮，greedy，忽略 EOS，seed 0。
- 三种模式均使用 BF16，保证本轮卡内比较的精度设置一致。
- 原生 LoopSpec 使用 `--first 2 --second 8`。ECHO 使用 16 节点、深度 6、ngram 4、history span 8 和 history-chain；未启用 Raven 当前不支持的 q1 块提交。

`native_sglang` 指本仓库 Raven 集成中的原生循环调度器，不是上游 SGLang 对该 checkpoint 的独立实现。

## 完成的基线结果

所有 SGLang 与 LoopSpec 基线请求均生成满 512 token。三卡上每条 mixed 提示，以及 arithmetic 提示，LoopSpec 与原生循环调度器的输出 token IDs 完全一致。

| GPU | mixed 原生 tok/s | mixed LoopSpec tok/s | arithmetic 原生 tok/s | arithmetic LoopSpec tok/s |
|---:|---:|---:|---:|---:|
| 6 | 6.64 | 60.95 | 6.65 | 61.30 |
| 8 | 6.50 | 60.22 | 6.57 | 60.84 |
| 9 | 6.64 | 60.95 | 6.66 | 61.27 |
| 三卡均值 | 6.59 | 60.71 | 6.63 | 61.14 |

LoopSpec 对原生循环调度器的平均 decode 加速约为 mixed 9.21×、arithmetic 9.23×。这些值来自 512-token 单轮 BF16 测试，不应与先前 FP32 结果直接混作同一基线。

## ECHO 树结果（修复前）

三卡的 mixed 和 arithmetic ECHO 请求都在相同位置失败：`finish_q1_tree()` 抛出 `RuntimeError: Raven pre-0 tree cursor length mismatch`。因此 ECHO 没有完成 512-token 请求，也没有可报告的吞吐或输出等价结果。错误发生在多节点路径的 descendant KV 提交检查；此前 12-token 短测仅走根节点，没有覆盖这里。

异常出现在以 core-0 的 `prefix` 检查 Raven `pre-0` 子游标长度时。后续实值诊断确认子游标已被回收并重建，见下文。

## 原始结果目录

- mixed：
  - `results/huginn0125_raven_echo_512_mixed_arithmetic_20260929_gpu6_bf16/`
  - `results/huginn0125_raven_echo_512_mixed_arithmetic_20260929_gpu8_bf16/`
  - `results/huginn0125_raven_echo_512_mixed_arithmetic_20260929_gpu9_bf16/`
- arithmetic：
  - `results/huginn0125_raven_echo_arithmetic_512_20260929_gpu6_bf16/`
  - `results/huginn0125_raven_echo_arithmetic_512_20260929_gpu8_bf16/`
  - `results/huginn0125_raven_echo_arithmetic_512_20260929_gpu9_bf16/`

基线模式目录保存逐请求输出 ID、吞吐指标、进度文件和 server 日志；ECHO 目录保留失败请求的 server 日志。ECHO 失败导致 benchmark runner 返回非零退出码，但三卡上的原生与 LoopSpec 请求已经写入各自的 `requests.json`。

## 修复与复测

定位发现：树的临时 descendant 分支在 `finish_q1_tree()` 转移 KV 前，被上一周期的延迟分支清理释放。后续按相同分支 ID 获取游标时创建了一个新游标，导致长度检查失败。诊断时 `core_prefix=73`、`depth=1`、根和重建的子游标长度均为 74，而检查期望子游标为 75。现已在延迟清理时暂时保留该树的子分支，直至 KV 转移结束，再由树完成逻辑释放。

在 GPU 6 的 64-token mixed 首提示短测中，8 次树调用累计接受 41 个节点，生成结果与先前 SGLang 和 LoopSpec 基线的前 64 个 token ID 完全一致。

随后在 GPU 8 运行完整 mixed 三提示，在 GPU 9 运行 arithmetic；均使用上面的 512-token、BF16 和树设置。四条 ECHO 请求均完成且与对应卡的两条基线逐 token 一致。

| 提示组 | GPU | ECHO tok/s | 同卡 LoopSpec tok/s | 树调用 | 接受节点 | 平均接受长度 | ECHO/LoopSpec 周期 |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed（三提示） | 8 | 34.40 | 60.22 | 248 | 1471 | 5.93 | 1578 / 1578 |
| arithmetic | 9 | 35.29 | 61.27 | 82 | 477 | 5.82 | 526 / 526 |

Raven 当前的树验证按贪心路径逐节点串行执行普通 role 图，没有块提交，所以多节点 q1 接受没有减少流水线周期。此轮数据用于验证游标与输出正确性，不代表 Raven 树图已经带来加速。

修复后原始目录：

- `results/huginn0125_raven_echo_cursor_fix_smoke_20260929_gpu6/`
- `results/huginn0125_raven_echo_cursor_fix_mixed_512_20260929_gpu8/`
- `results/huginn0125_raven_echo_cursor_fix_arithmetic_512_20260929_gpu9/`

全套 CPU 测试为 73 passed、11 skipped；其中新增的回归测试检查延迟清理期间临时 descendant 游标及其 KV 所有权仍存在。
