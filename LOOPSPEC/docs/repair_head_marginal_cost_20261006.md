# 具体修复头的领先与真实批宽成本

本轮针对上一轮 FINAL 收益门控的两个缺口：类别平均值会误伤少量关键修复头，core 行数也不能直接代表 GPU 时间。实现按完整输入判断具体修复头的领先，并在真实普通可运行批次中查询单行的边际 K 图成本。新开关仍默认关闭，最终是否提高吞吐取决于独立同提示消融，不以账本预测替代端到端结果。

## 具体修复头的保护

[repair_head_admission.py](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/repair_head_admission.py)保存绝对 index、token、完整 context 和父 branch，检查精确后继、完整祖先链及父级 FINAL 的提交屏障。对当前暴露的首拒候选头，或整条祖先已有匹配 q2 的条件边界，只有没有现成精确后继、且仍预计提前至少一个 K 周期时，才保护它不被低收益类别的平均值直接排除。同一 token 的其他上下文不算替代路径。

这里的“首拒头”首先是待验证的边界候选，不是预知未来 FINAL。q2 一致仍不能授权提交；后续有序 FINAL 选择才确定是否真的发生拒绝。可选逐输入记录保留父级完整前缀、是否实际拒绝、选中时 stage、普通路径预计剩余等待、实际等待和兑现提前量。普通 q2 出生、已有修复头恢复 readout、实际 q1 缓存起点的扣除继续沿用 [前轮 FINAL 账本](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/repair_final_gain_20261006.md)。头尾的周期代理可能重叠，不能相加解释为全局省周期。

## 实测边际成本

[repair_marginal_probe.py](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/repair_marginal_probe.py)从真实普通 K 批次中去掉一条额外修复叶子，对比 N 与 N−1 行。若其他同角色行引用这条叶子的 KV，它就不能被删除。子集重新映射虚拟父行，不用 padding，不减少保留行的模型循环数，也不修改 S 或 K。

探针使用同一生产 K 执行器，独立模型输入、图输入输出、attention scratch 和 metadata。每次 replay 恢复共享 hidden、所有 K 角色 KV、目标 mapping、GPU ring 与 CPU 所有权；三轮交替测量，每轮三次正式采样。完整私有图还与生产图核对 hidden/KV；不一致或无法精确恢复的表不能进入准入。诊断请求的 tok/s 明确置空，不作为速度成绩。

成本键包括真实普通行数和上下文桶，不对缺失宽度插值。表绑定模型路径、配置 hash、S/K、GPU 类型和计算能力、BF16、backend、context capacity、数值算子环境、core 源码 hash 与 torch/triton/sglang 版本。换模型、kernel 或容量后必须重采。

准入比较的量均为估计：收益是校准后的 FINAL 提前周期乘已测普通 K 图时间；成本是该宽度的单行边际 core 时间乘预计付费 K 批次数。GPU 差值接近零或为负时保守截到零，不能由此宣称增加一行绝对免费。CPU staging、pre/post 及实际重叠未包含在成本表里，因此净正预测也不能保证端到端加速。

## 准入的执行位置与限制

成本判断发生在 CPU 已筛完依赖、形成真实可运行批次后。仅允许延后 stage=0、没有 hidden、没有已计算 q1、也没有后继消费者的额外 dormant 修复叶子。没有设置 parked 标志，不重置任何有进度的行，不阻挡主链；父级 q2 或 FINAL 真正选择这条输入后，普通恢复路径立即接管，不再受额外任务门控限制。每八个不同负收益输入保留一次探测。

本轮只接入普通 K 图。树联合批次的实际树宽在这个调度点尚未构建，不能拿普通 N 行成本代替 N＋T 行成本；这样的批次保持放行。未知上下文桶、缺失 K 图宽也保持放行。不同 S/K 的调度与输出由 CPU 回归覆盖，不代表已完成其他模型的 GPU 成本标定。

## 开关与复测

`LOOPSPEC_ORDINARY_REPAIR_HEAD=off|audit|lead|net` 默认 off。audit 配合 `LOOPSPEC_ORDINARY_REPAIR_FINAL_GAIN=audit`，只记录；lead/net 配合 FINAL gain 的 gate，在同一预算内保护具体头，net 再按实际批宽延后低净收益的未计算叶子。`LOOPSPEC_ORDINARY_REPAIR_HEAD_RECORDS=1`保留最多 256 条实际 FINAL 使用记录。边际成本的路径由 `LOOPSPEC_ORDINARY_REPAIR_MARGIN_PROFILE` 指定，默认安全余量 10%。

先独立采集，再加载冻结表对比：

```sh
cd /data/mazy/ECHO_loopspec/LOOPSPEC
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python scripts/benchmark_repair_head_cost.py \
  --root results/repair_head_probe_new --model models/huginn-0125 \
  --preset configs/raven_huginn_best.json --gpu 8 --cap 256 --rounds 1 \
  --context-length 2048 --cost-diagnostic

env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
.venv/bin/python scripts/benchmark_repair_head_cost.py \
  --root results/repair_head_compare_new --model models/huginn-0125 \
  --preset configs/raven_huginn_best.json --gpu 8 --cap 256 --rounds 1 \
  --context-length 2048 \
  --cost-profile results/repair_head_probe_new/marginal_probe/marginal_core.json
```

脚本保存提示、完整输出 IDs 与原文、配置、源码快照、冻结成本表及 hash。反序加 `--reverse`，每次用新目录、空闲卡，继续避开 6 卡。当前只支持已有 critical repair 的 Raven 配置；Llama/Tiny 的最佳 repair-off 组合不能直接开启该实验，更不能将旧 repair-on 对照当作它们的当前最好配置。

## 固定状态成本结果

[256-token 诊断结果](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_head_cost_20261006_probe_v2/huginn8/marginal_probe/marginal_core.json)为 Huginn、GPU 8、完整 S=32、K=8、context capacity 2048、四个官方聊天提示和正常 EOS。41 个组合覆盖实际普通批宽 3..15、上下文桶 8..512；包括启动暖机中出现的小上下文。所有组合的完整私有图与生产图 hidden/KV 最大差异均为 0，退出时共享状态精确恢复。生成的四条完整输出 ID 也与同算子 LoopSpec 相同。诊断耗时不计吞吐。

K 图的 N−1 行控制为 36.54..39.54 ms。每个组合取三轮配对差值的最大值并截到非负，边际差值中位数 0.0809 ms，最大 0.3727 ms；4 个组合的上界仍不为正，不能据此宣称绝对免费。本轮没有观测到 16→17 的 tile 边界，也没有测树联合宽度，不能外推这些位置。

这项证据支持的判断是：在本轮已测的小普通批宽内，多一条修复行的 GPU core 增量通常远小于一个完整 K 周期。因此仅凭总 core 行数多，就大幅删除修复并不合适。作为量级示例，若一条具体修复真的让提交提前一个周期，约 37 ms 的等待收益可能超过它在四批次中约 0.32 ms 的额外 core 成本；但它是否命中、是否被祖先或续接等待抵消，仍需 FINAL 账本和整体吞吐验证。这是条件估算，不是已测净收益。

原文见 [诊断模型输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_head_cost_20261006_probe_v2/huginn8/fusion_margin_diagnostic_outputs.txt)。仍有模型本身的答题错误，例如购屋和铅笔题；完整 ID 一致只说明该优化未改变对照输出，不能称为答题质量通过。

## 正反序吞吐结果

[GPU 8 正序](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_head_cost_20261006_compare/huginn8/summary.json)和 [GPU 5 反序](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_head_cost_20261006_compare/huginn5_reverse/summary.json)均使用四提示、cap 256、正常 EOS、完整 S32/K8/q2=16、8 节点深度 6 门槛 2、同 kernel 和同容量。每臂每卡 970 decode tokens；所有完整输出 IDs 一致。两个控制各跑首尾一次，其余每卡一次。表中合并吞吐为总 tokens／总 seconds，周期与行数为每卡四请求总和，不能将其当作每请求均值。

| 设置 | 合并 tok/s | 每卡周期 | 每卡 core 行迭代 |
|---|---:|---:|---:|
| 同算子 LoopSpec | 19.647 | 1,138 | 37,144 |
| 原融合控制 | 24.751 | 844 | 59,240 |
| 类别 FINAL 门控 | 24.774 | 846 | 58,120 |
| 具体头 audit | 24.728 | 844 | 59,240 |
| 具体头保护 lead | 24.746 | 846 | 58,120 |
| 具体头保护加成本 net | 24.675 | 851 | 57,752 |

net 相对同卡首尾控制分别为 −0.38%／−0.23%，没有稳定收益；lead 与控制近乎持平，周期仍多 2。原控制与同算子 LoopSpec 约 1.26 倍的差距是已有融合收益，不是本轮新增收益。本轮没有提高模型推荐吞吐记录，也没有默认开启任何新门控。

audit 与原配置完全相同的周期／行工作验证了账本不改变调度。lead 的具体保护在这些请求中没有覆盖任何原类别门控拒绝的输入，`class_gate_overrides=0`；只有两个受保护的修复真正最终使用，各兑现一个周期代理。大多数实际修复发生在有可靠 q1 但未完全 q2 确认的祖先路径，当前保护条件过窄。

net 有 792 次未计算额外叶子的批次检查，其中 416 次命中成本、113 次成本桶缺失、263 次布局不支持或含树联合任务；405 次实测准入判断为净正。11 个不同输入预计净负，其中一个保留探测，累计 10 次延后。不要把检查次数当作不同输入数，也不要把收益／成本计数器之和当作真实全局节省时间。修复最终使用由 audit 的 63 减至 lead 的 61、net 的 58。

## 有用修复头的逐输入差异

按 prompt、父级绝对逻辑 index、完整父 context 与下一输入 token 对齐记录，购屋题出现以下差异。index 是代码里的父 input index，不是原文的词数；这些是有序 FINAL 的实际拒绝修复位置，并不等于互不重叠的“每树首拒”样本。完整前缀在对应 output JSON 的 `ordinary_repair_head_records` 中。

| 父 input index | 正确修复 token ID | audit 普通等待代理 | audit 实际等待 | audit 提前量代理 | lead 未再最终使用 | net 未再最终使用 |
|---|---:|---:|---:|---:|---|---|
| 33 | 20718 | 2 | 1 | 1 | 是 | 是 |
| 41 | 349 | 2 | 1 | 1 | 是 | 是 |
| 230 | 4961 | 2 | 1 | 1 | 否 | 是 |
| 240 | 1082 | 2 | 1 | 1 | 否 | 是 |
| 243 | 264 | 2 | 1 | 1 | 否 | 是 |

五条在出生估计时均为 `unconfirmed_ancestors`，没有保护，最终对照却均使用并兑现了一个周期代理。“未再最终使用”不是最终 token 消失：最终输出不变，普通 q2／FINAL 恢复路径仍完成全部循环。它也不单独证明某一次成本延后因果地造成多少全局周期；准入改变了后续出生和选择，要精确分解仍需定点重放。

原文见 [net 完整输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_head_cost_20261006_compare/huginn8/fusion_head_net_outputs.txt)，逐头记录见 [audit JSON](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_head_cost_20261006_compare/huginn8/fusion_head_audit_outputs.json)及 [net JSON](/data/mazy/ECHO_loopspec/LOOPSPEC/results/repair_head_cost_20261006_compare/huginn8/fusion_head_net_outputs.json)。

## 验证与下一步

完整 CPU 回归 3,016 项通过、437 项跳过、32 项子测试通过。新增 48 项覆盖精确替代／上下文不同的 cousins、祖先 barrier、条件尾、成本表身份／缺失／恢复、虚拟父行重映射、独立图缓冲、实际批次延后后 q2／FINAL 恢复、多 S/K 与 16 级调度、audit 完全不改变角色及 IDs。CPU CUDA 隐藏，不将跳过的 GPU 测试称为通过。

下一步应先针对表中的具体头，区分“尚未 FINAL 的高可靠 q1 祖先”与“已有明确冲突的祖先”，重放其普通替代完成时间和后继等待，证明保护能保住原本的关键提前量。保护范围不能只剩提交前沿，也不能扩大成所有 top-2 都放行。成本侧先覆盖真实 N＋T 联合宽度及 16→17 边界，再决定是否筛选额外行。当前普通小批宽的额外单行 core 成本很小，不能靠删行制造新的稳定提速故事。
