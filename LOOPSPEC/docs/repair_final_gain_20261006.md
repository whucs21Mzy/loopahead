# 修复任务的关键 FINAL 收益准入

本轮将普通波前的额外修复，从仅依赖“估计存活率 × 提前出生周期”，扩展为用最终提交时的实际等待校准。目标是在同一树预算和完整目标循环下，让额外工作提前关键 FINAL；不以少算行、局部 q1 接受长度或修复出生数量本身判定成功。此前八模型的分离消融见 [前轮报告](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/model_bottleneck_optimizations_20261006.md)。后续已新增 [具体头与真实批宽成本](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/repair_head_marginal_cost_20261006.md)，含固定状态 K 图边际测量、保护的覆盖缺口与正反序对照；本页保留类别校准阶段的证据。

## 收益定义与限制

对一个真正被父级 FINAL 选中的修复后继，记录父级选中周期和后继最终提交周期。两者之差是实际等待。反事实等待则从普通路径原本能获得的进度推算：如果 q2 已给出该输入，普通 q2 从当时出生、每周期推进 K；若修复头已在 q2／FINAL 或已有 readout 恢复时被唤醒，头上实际存在的 q1／q2 readout 本来就能恢复尾部，从该时刻给尾部普通出生的进度；若修复来自已计算的完整上下文 q1 缓存，也保守地给普通路径一个 K 的缓存起点。

`FINAL 提前量代理 = max(0, 普通路径预计剩余 FINAL 周期 − 实际剩余 FINAL 周期)`。

例如 S=32、K=8：修复在父级最终选择时已有 stage=24，看起来领先 3 个周期。但如果普通 q2 本应在两周期前出生，则普通路径已预计达到 stage=16，只剩 2 个周期。修复还实际等 1 周期才 FINAL，此次只记 1 个周期的提前量，不记 3。若修复后来等待超过 2 周期，则记 0，即使它最终使用。

这不是同时运行的真正反事实，也不是已测得的全局净省周期：假设普通 q2 不因资源或祖先依赖停顿，是对其领先的乐观估计；尾部收益以已有修复头为条件，头尾提前量可能重叠，不能把总和解释为整体减少的周期。端到端效果仍由同提示、完整 ID 一致的 tok/s、实际流水线周期和 core 行工作判断。当前也未加入图宽变化的毫秒成本模型。

## 准入与安全边界

新模块 [repair_final_gain.py](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/repair_final_gain.py)按修复头／真实 q1 尾、当前提交前沿／未确认路径、现有 q2 一致／不一致／未知划分类别。只有有序 FINAL 才提供正收益或确定的错误前缀；EOS、长度限制和没有最终证据的缓存淘汰都标为删失，不作为拒绝样本训练。

每类用已兑现提前量与原预测收益的比值校准新候选，向原启发式收缩，避免少量样本把策略完全关闭。所有决策仍先通过原来的完整前缀、祖先角色就绪、已有精确后继、原风险与提前量门槛、活跃及驻留行预算。模式如下：

| 模式 | 行为 |
|---|---|
| off | 原策略，不增加账本 |
| audit | 记录兑现，但保持原排序及出生决策 |
| rank | 同一预算内按校准后的 FINAL 收益排序，不新增拒绝 |
| gate | 除排序外，跳过校准收益低于原门槛的新修复；定期对不同真实输入探测 |

模式不会停车已有普通行、撤销已出生修复、重置后继 stage，也不减少模型循环数。保留 CUDA graph、联合 core、逐角色 KV 检查、正常 EOS 和父级 FINAL 的提交权限。无需 GPU 读回、额外前向或每周期写文件；只观察已有 CPU 元数据。Raven 的 top2_critical 修复和 Ouro 已有的可选前沿修复都能使用基类接线；基础 Ouro 默认没有启用额外前沿修复，不能只设置这个开关便声称改变了基础 Ouro。

## 开关与复测

环境开关 `LOOPSPEC_ORDINARY_REPAIR_FINAL_GAIN=off|audit|rank|gate`，默认 off。类别至少 8 个有最终证据的样本后才额外门控；探测间隔 8 个不同输入；先验权重 8。分别可用 `LOOPSPEC_ORDINARY_REPAIR_FINAL_WARMUP`、`LOOPSPEC_ORDINARY_REPAIR_FINAL_PROBE`、`LOOPSPEC_ORDINARY_REPAIR_FINAL_PRIOR` 显式调整。收益门槛沿用该模型既有 `ORDINARY_REPAIR_MIN_GAIN`，本轮不另调超参数。

```sh
cd /data/mazy/ECHO_loopspec/LOOPSPEC
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python scripts/benchmark_repair_final_gain.py \
  --model models/huginn-0125 --preset configs/raven_huginn_best.json \
  --context-length 2048 --gpu 8 --cap 256 --rounds 1 \
  --root results/repair_final_gain_new
```

每次使用新的结果目录和空闲 GPU，避开 6 卡。反序加 `--reverse`。默认包含同算子 LoopSpec、首尾融合控制、audit、rank、gate。所有候选固定 8 节点／深度 6，保留完整输出 ID、原文、源码快照及配置。自动复读筛查只能排除明显周期重复，不能替代人工内容检查或完整质量测评。

Llama／Tiny 当前推荐的 repair_lean 配置已关闭额外修复，不能与 FINAL gain 组合：脚本会明确拒绝，而不是悄悄启用修复或设置一个无效开关。若探索它们的准入，保留 `raven_huginn_best.json` 的旧修复开启对照，只更换模型路径。这个对照不是 Llama／Tiny 的当前最优，不允许用“比旧开启修复快”替代“超过 repair-off 最佳”的结论。本轮初次 Llama 组合因此在模型加载前被拒绝，没有性能数据。

## 验证

修正版完整 CPU 回归 2,968 项通过、437 项跳过、32 项子测试通过。新增 42 项检查覆盖多种 S/K 的正确提交及角色序列、audit 与原策略完全相同的计算、正常 q2 领先扣除、已唤醒修复头 readout 恢复扣除、缓存端点扣除、首尾生命周期、删失、完整前缀身份、不同输入探测和 profile 的有效组合。CPU 测试隐藏 CUDA，不将跳过的 GPU 测试称为通过。

## 初版短测发现

初版的 [GPU 8 正序结果](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_final_gain_20261006_v1/huginn8/repair_comparison.json)和 [GPU 5 反序结果](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_final_gain_20261006_v1/huginn5_reverse/repair_comparison.json)均为 Huginn、cap 256、4 提示、正常 EOS。全部完整输出 ID 一致。audit 与原控制完全相同：844 周期、59,240 core 行迭代；rank 同样没有改变计算量。gate 为 846 周期、58,120 行，减少约 1.9% 行工作却多等 2 周期，没有证明稳定提速。

初版账本中，1,049 个修复出生只有 63 个最终使用，其中 6 个没有缩短剩余 FINAL 等待；已扣除 76 次普通 q2 出生。初版遗漏了“修复头唤醒后恢复其已有 readout 尾部”的出生时机，可能高估尾部收益，因此不使用其提前量总和或尾部校准倍率作最终结论。现实现已补齐该接线，另有专门测试和独立修正版结果，不覆盖初版原始文件。

Llama 的旧修复开启对照见 [消融结果](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_final_gain_20261006_v1/llama9_critical/repair_comparison.json)。4 提示、cap 256 的所有输出 ID 相同；gate 将出生 505→226，全部 3 个最终使用修复仍保留，实际 core 行工作 39,080→36,736（减少 6.0%），周期保持 502。首尾控制合并约 95.35 tok/s，gate 为 96.67，约 +1.4%；只有一次顺序、未做独立反序，这个幅度不足以确认稳定吞吐提升。它与当前 repair-off 最佳配置不是同一对照，不能凭短测 raw tok/s 宣称提升最佳配置。

## 修正版正反序结果

修正版 Huginn 保留相同 8 节点／深度 6／原门槛、context 2048、4 提示、cap 256、正常 EOS，每卡 1 轮。GPU 8 正序、GPU 5 反序；所有完整输出 ID 与各自 LoopSpec 和融合控制一致。控制 tok/s 合并该卡首尾两次的总 token／总时间，不取较快一端，也不直接跨卡比绝对速度。

| 顺序 | 合并控制 tok/s | gate tok/s | 周期 控制 → gate | core 行迭代 控制 → gate |
|---|---:|---:|---:|---:|
| GPU 8 正序 | 24.72 | 24.71 | 844 → 846 | 59,240 → 58,120 |
| GPU 5 反序 | 24.88 | 24.78 | 844 → 846 | 59,240 → 58,120 |

两卡 gate 的出生均为 906，原控制为 1,049；最终使用为 61，原控制为 63。账本共检查 1,120 次、额外挡住 162 次候选、22 次探测；906 个出生对应 904 个有最终证据的结局和 2 个删失，没有未消费的 receipt 或遗漏选择记录。已扣除 74 次正常 q2 出生，以及 4 次头唤醒后的 readout 恢复出生。最终使用中 6 个没有增量提前量；55 个周期的累计提前量代理不等于整个流水线减少的周期，真实周期反而多 2。

本轮成功建立了最终兑现反馈及选择性准入，但 **没有实现稳定端到端提速，也没有减少 Huginn 的总周期**。按粗类别校准仍会过滤少量有用的首拒修复，不能升为默认。原最佳配置保留；下一步需要把最终存活路径中不可替代的首拒头从同类别低收益样本中区分出来，并标定实际批宽的边际成本，而非继续统一抬高门槛或扩大树。

证据：[正序对比](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_final_gain_20261006_v2/huginn8/repair_comparison.json)、[反序对比](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_final_gain_20261006_v2/huginn5_reverse/repair_comparison.json)、[修正版生成原文](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_final_gain_20261006_v2/huginn8/fusion_final_gate_outputs.txt)、[完整 ID 与账本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_final_gain_20261006_v2/huginn8/fusion_final_gate_outputs.json)。这些是有限提示的性能消融，不是完整 GSM8K 或长期非重复负载测评。
