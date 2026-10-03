# Raven / Ouro-1.4B：3072-token mixed / arithmetic 对照

## 状态：已启动，完整结果尚未完成

原始路径：`results/raven_ouro14_matched_3k_20261001/`。
GPU6/8/9 的独立后台 worker PID 及启动时代码哈希见 `manifest.json`。
每个子实验的 `status.json`、`runner.log`、模式目录下的 `server.log`、
`progress.jsonl` 和最终 `requests.json` 保留配置、进度及完整输出 ID。
不要把下列历史结果或未完成请求当作本轮结果。

统一：BF16 权重/KV、greedy、seed0、ignore_eos，输出严格3072 token，
每提示两轮；mixed为三个既有提示，arithmetic为 `Solve: 17 * 23 =`。
每请求新自动机，在线学习在请求内部发生。三种模式均保留 CUDA graph。
`native_sglang` 指仓库的 recurrent 模型适配 + 标准 SGLang 调度器，
不是未经修改的 upstream SGLang。

## 配置与卡位

Raven native recurrence32、K1/q2在16轮，三种模式使用相同0.80静态内存
比例（此前短测默认0.55；仅扩大KV池，不修改模型精度、循环数或attention）。
先用最短提示的 arithmetic 3k 验证容量；若失败，不重复 mixed 的同类失败。

| GPU | Raven 初始任务 | 之后的 Ouro 三模式顺序 |
|---|---|---|
| 6 | 原生 SGLang | SGLang → LoopSpec → 融合 |
| 8 | 原始 LoopSpec | LoopSpec → 融合 → SGLang |
| 9 | 当前最佳融合 | 融合 → SGLang → LoopSpec |

Raven 融合：spinefull168，16节点、深度14、门槛2、主链预留2、history
support1、history span8、branch-local q1 top-k；完整缓存链同阶段出生，
普通宽波前从开始启用，容量保持原生168。不启用独立目标块验证、额外
补算、多步core图、私有波前或两周期融合。每条 lane 仍由实际父级 final
解锁/提交。最小块长6只是统一记录项；此模式没有块提交。

Ouro 使用1.4B（与用户截图一致），K1/q2在2轮，内存比例0.55。
融合配置复现历史 d14/g2/b6：16节点、breadth4、history support3/span8，
仅最终提交的q1 top-k更新自动机，rebalanced树、因果块验证、staggered
阶段、bonus prefetch/q2 overlap/wavefront；尾树缓存关闭。不是把 Raven
的无独立块方案直接套到 Ouro。三个模式在每张卡各完成两个提示集，
交叉模式顺序，因此可做同卡比较，再汇总三张卡。

## 已确认的 Raven 容量阻塞

2026-10-01 21:24（Asia/Macau）：两个 LoopSpec 路径均在首个 arithmetic
3k 请求失败，无完整请求结果，**不得汇报为3k吞吐或周期结果**。

- GPU8 native：`recurrent decode ran out of KV cache slots
  (capacity=75643, live=75311, available=8, requested=32)`。
- GPU9 fusion：`recurrent decode ran out of KV cache slots
  (capacity=75643, live=75266, available=53, requested=158)`。
- GPU6 SGLang：KV池4584逻辑token，已正常生成，待完成。

两个池的token单位不同，不能直接比较75643和4584大小。SGLang将循环
角色展开为虚拟层；LoopSpec 的全局slot目前在所有8个物理attention层
预留存储，每个loop角色另占slot。这导致各角色未使用层仍占空间。
每slot为 `8 × 5280 × 2(K/V) × 2(BF16) = 168960 bytes`。
32个core timeline，加pre以及q1/q2/final三个post timeline，完整3072
token的保守存储估算约 `36 × 3072 = 110592 slots`，仅KV约17.4GiB，
尚未计入提示、在途分枝、权重约6.69GiB及融合图约1.84GiB。
因此单3090无法仅靠调高内存比例可靠容纳当前池布局。这里的槽需求是
代码布局推算，不是已完成请求的allocator峰值实测。

本轮不降低循环数、不使用FP8 KV、不截断输出、不改变模型数学路径。
失败子服务已经退出，GPU8/9自动继续Ouro；Raven mixed 两个相关模式
标为not_run，完整Raven三模式3k对照暂时不可得。

## 汇总与统计口径

```sh
.venv/bin/python scripts/run_matched_raven_ouro_3k.py \
  --output results/raven_ouro14_matched_3k_20261001 --summarize
```

生成 `comparison.json`。状态complete、3072输出ID和完整长度同时满足才
进入有效统计；聚合吞吐=`sum(decode_tokens)/sum(decode_seconds)`，不计
加载/捕获/prefill，通常3072输出中decode为3071。周期、core计算行和
普通core图批次为每请求均值；SGLang不存在同义pipeline_cycles，保留null。
Raven没有多步core图，因此普通core replay就是实际单步core批次；树图
开销另记，不将树节点数量当作周期数。Ouro需要同时看普通与块/树路径，
不能将普通core批次单独解释为全部目标forward。

同卡优先比较完整输出ID，Raven只有每模式一张卡时明确标识跨卡参考。
有漂移的提示仍可报告速度，但不能称为已验证无损加速。

历史 Ouro 表（不是本轮）：mixed LoopSpec129.0/fusion193.5 tok/s、
3226.3/1422周期；arithmetic135.8/250.7 tok/s、3080/883周期。
历史mixed两个提示发生输出漂移。原始协议及结果见
`docs/loopspec_vs_fusion_d14g2b6_20260929.md`。

本次只新增测试编排、可配置HTTP超时/内存比例与汇总，不修改模型运行时。
CPU回归：349 passed、13 skipped、20 subtests；新增编排测试7项通过。

## 首批完整结果（未完成三卡交叉，不是最终表）

Ouro mixed：GPU8 LoopSpec的6请求与GPU9融合的6请求均完整输出3072。
聚合decode吞吐125.9025 / 193.9102 tok/s，均值周期3226.3333 / 1422。
这是跨卡初步对比；不能混同于三卡同卡配对后的最终结论。
对应速度比约1.54，周期减少约55.9%。融合q1树调用256.33/请求，树接受
2177.67/请求，块调用176.67/请求，块最终接受1906/请求。

两轮 prompt0/1 与 LoopSpec 的首个输出ID差异仍分别在0-based165/141；
prompt2完整一致。故再次复现的是历史**带漂移**配置的性能，不宣称无损。
原生SGLang及arithmetic未完成，空值不是0吞吐或0周期。

已另启动一次性collector（PID32918）等待三worker退出后自动重写
`comparison.json`。该进程不发射GPU计算，仅收集已授权实验结果。
