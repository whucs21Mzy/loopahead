# Raven joint POST：独立结果核对

本文件是从实际 `requests.json` 逐请求读取的独立核对，不改变运行中的源码或实验设置。主报告另见 `joint_post_20261002.md`。

## 对照口径

- 同卡新跑 LoopSpec、K-optimized LoopSpec、POST off/on/bulk；GPU 7 正序，GPU 8 反序。
- 官方聊天模板、正常 EOS、最大 384 token；固定 8 节点、深度 6、门槛 2、最长后缀；POST 各组 capture arena 一致，内存比例均为 0.70。
- 所有组同为 BF16、S=32/K=8、attention single split、small GEMM adaptive32，使用固定 seed=0 的诊断性 position-indexed 初始状态。日志明确说明这**不是发布版的 global-RNG 初始化策略**；本轮是匹配推理路径的性能与一致性测试，不是原始 HF 模型准确率 benchmark。
- 比较每个 `(round, prompt_id)` 的完整 prompt ID、output ID 和 finish reason，不只比较答案文本。
- 所有计时使用 `sum(decode_tokens) / sum(decode_seconds)`，不平均各请求 tok/s。
- `joint_post_check` 和 `joint_post_bulk_check` 均为诊断，绝不用于吞吐提升结论。
- 三个结果目录的冻结源码摘要相同：`e8181228a93852e99f3b6d4f5a268c8557ed19c02939e529e16783f8d9b9b985`。

## 诊断已完成

目录：`results/joint_post_check_gpu8_20261002_v1`。Prompt 2、3 各输出 88、176 token，均自然 EOS。

两种诊断均与同卡 LoopSpec 的输入、输出 ID、结束原因完全一致；各实际执行 13 次按 `(request, shape)` 去重的图形状检查，**不代表全局 13 个互异形状**。logits、KV、POST 输入 hidden 的最大绝对误差均为 0。检查模式的 `hidden` 指标是 POST 输入 hidden，不应描述成全模型所有层 hidden 均已逐层对齐。

两种诊断均为 237 个流水线周期、71 个额外提交 token；基线 308 周期。POST 检查没有改变这组调度结果。

## 指标解释：避免漏计或误计

在本实验 `BONUS_PROBE=0` 下，真实 POST 模型批次为：

```text
joint_post_ordinary_calls + q1_tree_calls - joint_post_calls
```

不能只读取 `joint_post_graph_launches`，也不能只读取 `joint_post_deferred_calls`：前者只记录合并图，后者没有包含启动时的独立树。

全量八提示 bulk 计数为：

- 普通 POST 1526 次，树 468 次，成功合并 454 次，因此真实 POST 为 **1540 批次**。
- 460 次 deferred 中有 454 次合并、6 次 fallback；另有 8 次独立树。这些均被公式覆盖。
- off 为 1526 + 468 = **1994 批次**，合并减少 454 批次，即 **22.77%**。
- bulk 的 role/state materialization 各 468 次、role rows 8830、path nodes/state rows 883、metadata uploads 936。

`ordinary_causal_extra_finals` 是继承 summary 中的旧键，当前运行记录没有这个键，自动补零**不能解释成没有批量提交**。应使用：

- `committed_extra_tokens` 或 `q1_tree_continuous_grouped_extra_tokens`：真实额外批量提交。
- `raven_ordinary_causal_extra_finals`：额外完成计算的 final 行，可能包括未提交分枝，不等于真实提交。

例如八提示固定配置真实额外提交 306 token；计算出的 extra finals 为 352 行，不能混用。

## 完整融合组计时与确定性工作量

两卡的 LoopSpec、POST off/on/bulk 均已完成，完整输入输出 ID 和结束原因均相同。输出长度依次为 19、206、88、176、49、371、343、291；全部正常 EOS，每卡每组共 1543 输出 token、1535 decode token。

| 项目 | LoopSpec | POST off | POST bulk |
|---|---:|---:|---:|
| 流水线周期 | 1840 | 1534 | 1534 |
| 真实额外提交 token | 0 | 306 | 306 |
| 无提交周期 | 305 | 305 | 305 |
| 真实 POST 批次 | 1840 | 1994 | 1540 |

POST on 的确定性计数与 bulk 相同。所有 off/on/bulk 组的树调用 468、接受节点 883、树验证行 3709、普通 core 模型批次 12208，逐卡均完全一致。

| 配置 | GPU 7 tok/s | GPU 8 tok/s | 合并 decode 计时 tok/s |
|---|---:|---:|---:|
| LoopSpec | 18.61317 | 18.46303 | 18.53779 |
| K-optimized LoopSpec | 18.61097 | 18.55062 | 18.58075 |
| POST off | 21.16375 | 21.16079 | 21.16227 |
| POST on | 21.47086 | 21.30886 | 21.38955 |
| POST on + bulk | 21.44565 | 21.32667 | 21.38600 |

- POST 单独收益：GPU 7 **+1.451%**，GPU 8 **+0.700%**，合并 **+1.074%**。方向在两卡一致，但每卡只跑一轮，不能视为严格统计显著性结论。
- bulk 的额外收益：GPU 7 **−0.117%**，GPU 8 **+0.084%**，合并 **−0.0166%**。基本没有可辨识收益，不应宣称提速。
- POST on 相对新跑普通 LoopSpec 合并约 **1.154×**，不是 n 倍突破。
- POST on/off 两卡合计 decode 时间分别为 143.52801、145.06951 秒，节省 **1.54151 秒**；bulk 为 143.55187 秒。

这次机制收益是减少 POST 发射，不是进一步减少流水线周期。materialization 路径已实际执行，但尚未测出端到端收益；**每卡 305 个无提交周期完全没有改善**。

两张卡均已写入 `complete.json`，各 5 个计时组全部完成；共 **80 次计时请求**逐项核对 output ID、prompt ID 和 finish reason 相同，包括跨卡比较。另有 8 次独立诊断请求，未混入本表。两卡 K 控制均为 1840 周期。

最后再次核对当前源码摘要、每份归档文件 SHA-256、每份 prompt manifest SHA-256，均与各结果 manifest 完全匹配，未出现混合源码版本。
