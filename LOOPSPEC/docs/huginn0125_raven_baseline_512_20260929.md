# Huginn-0125 / Raven 循环模型首轮对比（2026-09-29）

> 2026-10-01 更正：本报告的“Raven适配正确”结论撤回。三路径共享
> 的模型构建器与官方checkpoint结构不一致，ID互相一致不能证明官方
> 等价性。下文仅保留历史测速记录；见
> [官方输出与结构审计](repetitive_output_root_cause_20261001.md)。

## 架构确认

`models/huginn-0125/config.json` 声明 `model_type=huginn_raven`、`architecture_class_name=RecurrentGPT`，不是普通的 8 层一次性 Transformer。结构为 2 层 prelude、4 层共享 recurrent block、2 层 coda；`mean_recurrence=32`，配置给出的 `effective_expected_depth=132`。权重是 FP32，四个 safetensors shard 总计约 15.65 GB。

仓库的 Raven serving/model builder 已支持该结构。Raven-32 的 LoopSpec 两级设置采用项目文档建议的 `--first 2 --second 8`。但当前融合版 ECHO q1 草稿树有明确限制：服务端只允许 `model_type=ouro` 开启 `--echo-q1-tree-nodes`。因此本次没有把不受支持的 ECHO 融合臂算进对比；表中只有原始 SGLang 循环调度和 LoopSpec。

## 首轮短测协议

- 两组提示：`mixed`（3 条提示）和 `arithmetic`（1 条提示）。
- 每条请求最多生成 512 token，单轮，temperature 0、seed 0、忽略 EOS；两种模式均生成满 512 token。
- 两组分别在 GPU 8 和 GPU 9 上各跑一次；模型按配置默认 FP32。
- 模式：`native_sglang` 和 `native`；LoopSpec 使用 `2/8`。这里的 `native_sglang` 指本仓库 recurrent 集成中的非 LoopSpec 原生循环调度器，不是脱离该集成的上游 SGLang checkpoint 支持。

## 结果

聚合 decode 吞吐（tok/s）：

| 提示组 | GPU | 原始 SGLang | LoopSpec (2/8) | 加速比 |
|---|---:|---:|---:|---:|
| Mixed | 8 | 6.52 | 60.24 | 9.24× |
| Mixed | 9 | 6.64 | 61.57 | 9.27× |
| Arithmetic | 8 | 6.54 | 61.06 | 9.34× |
| Arithmetic | 9 | 6.67 | 61.42 | 9.21× |

两卡均值：mixed 原始 SGLang 6.58 tok/s、LoopSpec 60.91 tok/s（9.26×）；arithmetic 原始 SGLang 6.61 tok/s、LoopSpec 61.24 tok/s（9.27×）。

在这些样本的前 512 个生成 token 上，mixed 的 3 条提示及 arithmetic 提示，在每张卡上 LoopSpec 与原始 SGLang 的 output token IDs 均完全一致。该结论仅限这次短测样本和前 512 token，不能替代长输出等价性或任务准确率验证。

## 结论与下一步

Raven 模型被正确识别并完成了原生 SGLang 与 LoopSpec 的两组短测。对 32 次 recurrence，LoopSpec 2/8 在这四组配对请求上约有 9.2–9.3× 吞吐提升，且短测输出完全一致。因为循环深度高，FP32 原始 SGLang 约需 77–79 秒生成 512 token；3K 全长测试会明显更久。

当前 ECHO 融合不兼容不是实验失败，而是实现边界：q1 树验证只接了 Ouro executor。要对 Raven 做三臂对比，需要先把 ECHO 自动机/树验证适配到 Raven 的 recurrent state 与循环级别，再做 correctness 检查和性能测量。

逐请求记录（包含 output IDs 和生成指标）：

- `results/huginn0125_raven_512_f32_20260929_gpu8_mixed/`
- `results/huginn0125_raven_512_f32_20260929_gpu9_mixed/`
- `results/huginn0125_raven_512_f32_20260929_gpu8_arithmetic/`
- `results/huginn0125_raven_512_f32_20260929_gpu9_arithmetic/`

结束后确认 GPU 8、9 已释放。
