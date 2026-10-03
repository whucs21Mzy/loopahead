# Ouro-2.6B：SGLang、LoopSpec 与融合版 3K 吞吐对比（2026-09-29）

## 协议

- 模型：本地 `models/Ouro-2.6B`。
- 两组输入：`mixed`（算术、技术说明续写、重复模式各一个提示）和 `arithmetic`（`Solve: 17 * 23 =`）。
- 每组每模式运行 2 轮，最大生成长度 3,072 token；temperature 0、seed 0、忽略 EOS。所有请求都生成满 3,072 token。
- 两张卡分别运行同一组测试：GPU 8 与 GPU 9；每卡内顺序轮换模式，减少固定模式先后顺序的偏差。
- 三种模式：`native_sglang`（原始 SGLang）、`native`（原始 LoopSpec）、`online16commitlogits`（当前 ECHO+LoopSpec 融合版）。
- 融合设置：树深度 14、breadth 4、history support 3、根收益门槛 2、最小块长 6、history span 8 / chain；16 节点重排、staggered causal block verify、bonus prefetch、q2 overlap、wavefront 均开启。

吞吐是每张卡上该组全部请求的聚合 decode tok/s；下表同时列出两张卡的原始值与均值。

## 吞吐结果

| 提示组 | 原始 SGLang GPU8 / GPU9（均值） | LoopSpec GPU8 / GPU9（均值） | 融合版 GPU8 / GPU9（均值） | 融合 / SGLang | 融合 / LoopSpec |
|---|---:|---:|---:|---:|---:|
| Mixed | 23.31 / 24.02（23.66） | 66.60 / 69.04（67.82） | 81.66 / 84.57（83.12） | 3.51× | 1.23× |
| Arithmetic | 23.45 / 24.03（23.74） | 69.42 / 71.68（70.55） | 121.85 / 125.95（123.90） | 5.22× | 1.76× |

流水线周期数（两卡结果相同）：

| 提示组 | LoopSpec | 融合版 | 减少 |
|---|---:|---:|---:|
| Mixed | 19,170 | 12,164 | 36.6% |
| Arithmetic | 6,162 | 2,030 | 67.1% |

原始 SGLang 不报告可直接对应的 LoopSpec 流水线周期，故记为不适用。

## 输出一致性

- Arithmetic：每种模式、每张卡的两次请求均为满长；两轮输出 token IDs 在原始 SGLang、LoopSpec、融合版之间完全一致。
- Mixed：每卡每模式 6 个请求均为满长，但 LoopSpec 和融合版都没有任何一个请求与原始 SGLang 完全 token-ID 一致。首个差异位置（0-based）两卡一致：算术提示 258；技术续写首轮 49、次轮 45；重复模式提示 0。
- 融合版与 LoopSpec 在 mixed 的重复模式提示上两轮一致；算术提示约在 token 460 首次不同，技术续写约在 token 124 首次不同。

因此 arithmetic 这一组可视为相同输出下的速度对照；mixed 的吞吐只能作为运行速度数据，不能解释为保持相同输出质量下的无损加速。它也不是 GSM8K 正确率评测。

## 结论与边界

在这次单请求、3K 输出的 arithmetic 提示上，融合版达到约 124 tok/s，快于 LoopSpec 的约 71 tok/s；并且该提示的输出 token IDs 完全一致。Mixed 组融合版约 83 tok/s，较 LoopSpec 的约 68 tok/s 提升较温和；流水线周期减少约 36.6%，但输出并不逐 token 等价。算术组只有一个提示模板，自动机可从长生成上下文逐步积累模式，结果不能直接外推到多提示 GSM8K 或一般任务。

完整逐请求记录（含输出 IDs、耗时和运行指标）位于：

- `results/ouro26_modes_d14g2b6_3k_20260929_gpu8_mixed/`
- `results/ouro26_modes_d14g2b6_3k_20260929_gpu9_mixed/`
- `results/ouro26_modes_d14g2b6_3k_20260929_gpu8_arithmetic_retry2/`
- `results/ouro26_modes_d14g2b6_3k_20260929_gpu9_arithmetic_retry2/`

算术组曾有两次因沙箱不允许访问 CUDA / 默认 FlashInfer 缓存目录而启动失败；成功的最终结果仅来自带 `arithmetic_retry2` 后缀的记录。测试后确认 GPU 8、9 均已释放（各 18 MiB 显存占用）。
