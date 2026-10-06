# OLMo／Huginn 成本准入与基础 Ouro 算子迁移

2026-10-06。两项实现及验证已完成：OLMo 实际成本准入有小幅、正反序一致的主子集改善，Huginn 没有净收益；数值一致的 norm／QKV 候选已适用于两种基础 Ouro，2.6B 推荐 b2 树迁移达到 99.44 tok/s，相对首尾控制约 +2.20%。仍不是明显的块级倍数增益。

两项均保留完整目标循环、q1 自动机更新、CUDA graph 和普通因果宽波前。成本准入是工作发射策略，不是 token 接受授权；基础 Ouro 的算子迁移不改变草稿预算。全局部署默认未修改，新入口提供显式实验臂。

## 范围与统计口径

OLMo 使用自身 S32/K4/q2=16、8 节点、深度 6、门槛 3；Huginn 使用 S32/K8/q2=16、8/6/2。两者 warmup 32，保留各自原 preset：OLMo 的额外修复关闭，Huginn 的修复预热及 FINAL-prefix 读出不变。OLMo 是 base completion，不添加虚构聊天模板；Huginn 使用官方聊天模板。生产对照 cap 512、四个提示、两轮、正常 EOS。

基础 Ouro-1.4B／2.6B 固定 S4/K1/q2=2、8 节点、深度 6、门槛 2、reserve 2、q1 更新，使用 `fusion8_d6_cover` 的普通因果宽波前、joined core、inline pre/post。独立 TARGET_VERIFY 块及额外 bonus 前向关闭。官方模板、正常 EOS、八提示、两轮、cap 1024。正序及反序都保留新鲜 LoopSpec 和相同融合控制的首尾复测；LoopSpec 另有共享相同 norm/QKV 的算子臂。

本轮使用空闲 0/1/2/3 卡，避开 6 卡。没有停止其他负载，也没有下载权重。每个运行目录保存源码归档、strict source digest、配置和完整生成 ID；测量期间不修改源码。

Raven 初始化沿用 preset 的 position seed 0，三路数值设置一致；本轮不宣称与发布 HF 参考的全局 RNG 初始化位级一致。所有测评和补充回归已结束，自行启动的作业已释放显卡。

吞吐为合计 decode tokens／合计 decode seconds，排除首个 prefill token；不是固定输出长度或多请求并发吞吐。复读排除集由新鲜 LoopSpec 定义，对每臂使用同一提示子集。完整输出 ID 对照仍检查所有请求，不通过筛掉漂移来计算“无损”加速。排除复读不等于答题正确。

## 实测成本准入实现

入口为 [准入策略](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/tree_cost_admission.py) 和 [固定状态成本探针](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/raven_tree_cost_probe.py)。`LOOPSPEC_RAVEN_TREE_COST_ADMISSION=off|audit|net` 默认 off；audit 仅记录、不改变树调用。net 在 CPU 构树完成、任何树状态/KV 预留或 GPU 发射之前决定是否跳过。

成本表按真实普通行数 `n`、实际捕获树宽 `t` 和前缀的 2 次幂桶查找。校准在同一活跃状态比较完整树和仅根树：普通行、根输入、全部 K 个真实角色均不变，仅移除额外树行。独立捕获输入/输出、attention scratch 和 staging，三轮交替顺序，每轮三个有效 event 样本；恢复 hidden、KV、mapping 和 allocator，并验证恢复指纹。校准同步不进入生产解码。

两模型分别采到 16 个状态／宽度单元；共同普通行与根的最终 hidden、全部 K 角色 KV 最大差异为 0，活跃状态恢复一致。以下仅是 q1 的 K 步 GPU core 成本，不含 CPU 构树、staging、pre/post 或首次消费等待，也不等于端到端 decode 时延：

| 模型 | 普通行＋树行 | 前缀桶 | 仅根 K core（ms） | 完整树 K core（ms） |
|---|---:|---:|---:|---:|
| OLMo | 7＋8 | 128 | 5.835 | 5.950 |
| OLMo | 8＋8 | 256 | 5.973 | 6.107 |
| OLMo | 9＋8 | 256 | 6.008 | 7.336 |
| Huginn | 6＋8 | 128 | 37.059 | 37.693 |
| Huginn | 8＋8 | 256 | 37.617 | 38.336 |
| Huginn | 9＋8 | 256 | 37.678 | 40.393 |

跨过 16 合计行后的跳升来自所测真实 core，不能只按“额外七个节点”收取固定成本。这些是单元内三轮 median 的保守根下界／树上界，不是对所有该前缀桶状态的误差界。

收益标签来自本请求已完成 FINAL 的树 cohort：只有实际消费 q1 缓存、且最终存活的非根输入记作收益；根在有无树时都需要计算，不记增益。未提交的 censored cohort 不作为负样本。最近 32 个同树宽 cohort 估计兑现量，至少八个已结算样本后才允许门控。

当前净收益判据是显式调度近似，不是已测端到端省时：令 `L=ceil(S/K)`，`U` 为平均最终兑现的非根缓存输入，`W` 为平均已消费但未最终兑现的非根输入，`r` 为根下界成本，`d=max(0,树上界-r)`：

```text
预计收益 = U × r / L
预计成本 = d × [1 + W × (L-1) / (t-1)]
发射条件 = 预计收益 > 1.10 × 预计成本
```

因此 OLMo 的 q1 占完整目标的 1/8，Huginn 占 1/4；不能把局部接受长度直接当作省下完整目标验证。每八次负收益判定仍允许一次探测，避免永久冷启动。未知成本单元保留原树，不外推到未测 GPU、模型或 kernel；加载时校验模型配置指纹、S/K、设备型号和数值 kernel 环境。

额外保护：若加回根后的普通批宽没有已捕获 K 步图，保留原树。否则仅根成本表的“一次 K 图”并不代表生产回退的“逐步图”；不能用不匹配的成本跳过树。该保护不改变现有图宽，不把扩大 K 图捕获范围混入本轮消融。

### 已修复的问题与无效记录

首轮 net 跳过树后仅把根追加到普通 cycle，而最终结果仍按调用者原行顺序分配。根不在末尾时可能错配 hidden/readout。已改为只预留根状态，然后按调用者顺序重排所有 cycle 字段、pre rows 和 endpoints；原有行不重复分配。CPU 回归覆盖根在首／中／尾和排除的缓存行。

首轮 `olmo_eval/fusion_cost_net`、`huginn_eval/fusion_cost_net` 作废，不作为漂移或性能证据；原始文件保留，见 [无效记录说明](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/invalidation.json)。另修复日志 allowlist，生产结果现在导出 `q1_tree_cost_*`。初始失败诊断的模型循环元数据读取已改为配置的 `recurrence_count`；只使用 `*_probe_retry` 的成本表。

## Thinking 算子迁移到基础 Ouro

复用现有共享 Ouro 算子实现，新增 [基础模型验证及对照入口](/data/mazy/ECHO_loopspec/LOOPSPEC/scripts/benchmark_ouro_base_operators.py)。没有把 Thinking 的模板、树结构或修复预算移植给 base。候选为 `NORM_FUSION=both` 和 QKV N64、实际行宽 1–16、single-pass、split-K=1；超出宽度保留原生投影。

两个模型各抽取三个真实联合宽度：1.4B 为 11／14／12 行，2.6B 为 14／10／15 行。norm 和 QKV 探针分别固定输入／状态，逐层核对 hidden，以及实际后续 KV 写入和恢复。所测 norm post／both 和 QKV N128／N64 均最大误差 0、KV 全相同、恢复一致；这是有限状态实证，不是任意设备／输入的位级一致性证明。

冷 L2 完整一轮共享 core 的 event median 如下；清缓存和恢复不计入 event。不同探针的绝对时延不直接相减，只比较同单元中的原生及候选：

| 模型／联合行数 | norm off → both（ms） | 原生 QKV → N64（ms） |
|---|---:|---:|
| 1.4B／11 | 4.313 → 4.284 | 4.313 → 4.282 |
| 1.4B／14 | 4.499 → 4.466 | 4.503 → 4.474 |
| 1.4B／12 | 4.512 → 4.479 | 4.515 → 4.484 |
| 2.6B／14 | 8.408 → 8.358 | 8.392 → 8.342 |
| 2.6B／10 | 8.466 → 8.409 | 8.451 → 8.388 |
| 2.6B／15 | 9.332 → 9.265 | 9.306 → 9.240 |

单个候选的冷完整 core 收益约 0.6%–0.7%，不是单个投影 kernel 的百分比。更快的 balanced 输出／down 投影有 split-K 关联变化，hidden 误差达 0.125–0.188、KV 达 0.203，未迁移为数值一致候选。诊断运行的 tok/s 全部排除。

## 端到端结果

### OLMo／Huginn 成本门控

OLMo 主统计排除由 LoopSpec 判定周期复读的 pipeline 提示，取 0/1/3 三提示 × 两轮，共 1,224 decode tokens。Huginn 四提示 × 两轮均保留。下表的周期、core 批次和行迭代均是同一主子集每次运行的合计，不是全请求平均；OLMo 一个周期推进 K4，Huginn 推进 K8。

| 模型及臂 | 正序 tok/s | 反序 tok/s | 周期 | 实际 core 批次 | 有效 core 行迭代 |
|---|---:|---:|---:|---:|---:|
| OLMo 同 kernel LoopSpec | 100.49 | 100.42 | 1,328 | 5,312 | 41,792 |
| OLMo 融合控制 | 111.67 | 111.81 | 868 | 3,712 | 47,712 |
| OLMo audit | 111.16 | 未反序测 | 868 | 3,712 | 47,712 |
| OLMo net | 113.27 | 113.33 | 864 | 3,712 | 47,384 |
| OLMo 控制复测 | 109.10 | 112.89 | 868 | 3,712 | 47,712 |
| Huginn 同 kernel LoopSpec | 19.49 | 未反序测 | 2,716 | 21,728 | 88,576 |
| Huginn 融合控制 | 24.57 | 未反序测 | 1,998 | 16,000 | 143,072 |
| Huginn audit | 24.49 | 未反序测 | 1,998 | 16,000 | 143,072 |
| Huginn net | 24.41 | 未反序测 | 2,000 | 16,016 | 142,976 |
| Huginn 控制复测 | 24.44 | 未反序测 | 1,998 | 16,000 | 143,072 |

修复后，两个模型所有 audit/net 请求均与同次融合控制完整 ID 相同；OLMo 反序八个 net 请求也相同。控制自身与同 kernel LoopSpec 的完整 ID 一致。audit 周期和行数不变，证明单独记录没有改动工作路径。

OLMo net 在正反序均减少四个主子集周期（0.46%）及 328 行迭代（0.69%），core 批次数不变；比各自首尾控制快约 0.4%–3.8%，方向一致但量级小，不能赋予单次小差值统计显著性。平均最终非根输入／树调用从 1.756→1.827，grouped extra tokens 从 460→464。这是少量低收益树被抑制后的局部改善，不是数倍加速。

OLMo 每次全八请求检查 470 棵候选、跳过 48 次、探测六次；212 次因普通根回退宽度没有 K 图而保留，88 次因成本单元未知保留。全请求周期实际上 1,252→1,264，和上面的非复读子集不是同一结论；不能把死亡复读提示混入论文有效吞吐再宣称整体周期下降。

Huginn 检查 672 棵候选，只跳过两次，最终缓存非根输入 536→534、周期多二。其所测成本单元多数被当前收益近似判为正；256 次没有对应实测成本单元，四次缺少回退 K 图。现配置下没有净收益，保持 off。没有为了提高“改善百分比”强行提高门槛。

### 基础 Ouro：统一 cover 树的算子对照

这里固定同一 cover 树隔离算子，而非声称 cover 是 2.6B 的最佳树。1.4B 保留全部 16 请求；2.6B 排除由 LoopSpec 判定复读的玻璃题，主统计 14 请求。每个融合臂的全部 16 请求 ID 均与各自融合控制相同，包括排除项；周期和 core 行严格不变。

| 模型及臂 | 正序 tok/s | 反序 tok/s | 每次主子集周期 | 每次有效 core 行 |
|---|---:|---:|---:|---:|
| 1.4B LoopSpec | 158.13 | 156.83 | 4,882 | 19,914 |
| 1.4B 同 norm＋QKV LoopSpec | 158.82 | 159.49 | 4,882 | 19,914 |
| 1.4B 融合控制 | 181.40 | 181.09 | 3,282 | 26,186 |
| 1.4B norm both | 180.95 | 未反序测 | 3,282 | 26,186 |
| 1.4B QKV N64 | 182.93 | 176.98 | 3,282 | 26,186 |
| 1.4B norm＋QKV N64 | 181.12 | 182.85 | 3,282 | 26,186 |
| 1.4B 控制复测 | 176.51 | 177.65 | 3,282 | 26,186 |
| 2.6B LoopSpec | 81.63 | 81.71 | 3,910 | 15,716 |
| 2.6B 同 norm＋QKV LoopSpec | 81.78 | 80.76 | 3,910 | 15,716 |
| 2.6B 融合控制 | 88.11 | 90.02 | 2,908 | 22,170 |
| 2.6B norm both | 92.32 | 90.99 | 2,908 | 22,170 |
| 2.6B QKV N64 | 92.75 | 89.67 | 2,908 | 22,170 |
| 2.6B norm＋QKV N64 | 92.99 | 90.97 | 2,908 | 22,170 |
| 2.6B 控制复测 | 91.14 | 88.87 | 2,908 | 22,170 |

把正反序及首尾四个控制合计 tokens／seconds 后，1.4B 控制为 179.14、组合为 181.98 tok/s（约 +1.59%）；2.6B 控制为 89.52、组合为 91.97（约 +2.74%）。这些是两次有序运行的合计，不是独立随机化重复的置信区间。QKV 单独开启会随顺序翻转，保留显式候选，不据此改全局默认。

一致性是相对融合控制：融合与 LoopSpec 的完整输出仍仅 1.4B 8/16、2.6B 6/16 请求一致，属于此前已存在的轨迹差异。不能把算子相对融合控制的 16/16 一致写成算法相对原生目标的全面无损。通用算子需给 LoopSpec 同样使用；本轮 LoopSpec 没有稳定同等幅度的端到端收益，但不能把 kernel 改善独占计入 ECHO 树贡献。

### 2.6B 推荐 b2 树迁移

2.6B 的历史推荐为 `fusion8_d6_b2`：suffix backoff 2、breadth 2、q1 priority 0；不能拿本轮 cover 的绝对速率替换它的历史 96 tok/s。新增 `--tree-policy model-best|cover|b2` 明确控制：新 benchmark 默认 1.4B 选 cover，2.6B 选 b2，各算子臂内树策略保持一致，不改变服务器隐式默认。

在 3 卡单独测试 b2，cap 1024、两轮八提示、正常 EOS；主统计仍统一排除玻璃题，取 14 请求。控制和组合各 3,000 decode tokens；每个融合臂全部 16 请求完整 ID 一致，且冻结源码检查成功。

| b2 迁移臂 | tok/s | 主子集周期 | 有效 core 行 |
|---|---:|---:|---:|
| 同 kernel LoopSpec | 81.41 | 3,910 | 15,716 |
| 同 norm＋QKV LoopSpec | 81.52 | 3,910 | 15,716 |
| b2 融合控制 | 96.61 | 2,758 | 17,452 |
| b2 norm＋QKV N64 | 99.44 | 2,758 | 17,452 |
| b2 控制复测 | 98.01 | 2,758 | 17,452 |

首尾控制合计为 97.30 tok/s，组合约 +2.20%；相对前／后单个控制分别 +2.93%／+1.46%。b2 本身仍明显好于本轮 cover，但算子贡献只是执行成本下降，没有额外降低周期或行数。b2 尚未独立反序，不能仅由这一个顺序宣布全局最优。

组合相对同算子 LoopSpec 的同提示比约 1.22×，但两条算法轨迹仅六个请求完整 ID 相同，不是全面无损加速；本轮没有拼接历史 AR 来放大加速比。迁移保留为显式候选，原 b2 推荐记录不覆盖。

## 决策与下一步

OLMo 的 net 适合作为后续显式候选，默认仍 off；Huginn 保留当前树发射策略。需要先补足非复读上下文中实际宽度的 K 图支持与成本单元覆盖，再校准 pre/post、安装和首次消费等待的未覆盖成本。只测 q1 core 的表不足以证明端到端净收益最优，不盲目扩大图捕获或提高收益门槛。

基础 Ouro 优先试 `fusion_norm_qkv64_narrow`，尤其 2.6B 的 b2；单独 QKV 的收益不稳定，balanced 不属于本轮数值一致迁移。主树预算不变、所有目标循环不减。小于几个百分点的通用 kernel 收益不能替代“可靠连续草稿 → 更多 FINAL 批量兑现”的算法证据，下一轮仍需直接减少关键路径 core 工作或提交等待。

## 原始记录和复测入口

运行前清除 `HTTP_PROXY/HTTPS_PROXY/ALL_PROXY` 及小写同名变量，使用本地模型离线运行；按 [配置索引](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/model_best_configs.md) 的共同设置选择空闲 GPU。结果目录必须是新的。

校准及 OLMo 成本消融示例：

```sh
.venv/bin/python scripts/benchmark_raven_tree_cost.py \
  --model models/Recurrent-OLMo-2-0425-train-recurrence-32 \
  --preset configs/raven_olmo_s32_k4.json --gpu 0 \
  --context-length 2048 --cap 256 --rounds 1 \
  --cost-diagnostic --arms loopspec_kernels,fusion_cost_diagnostic \
  --root results/recheck_olmo_cost_probe

.venv/bin/python scripts/benchmark_raven_tree_cost.py \
  --model models/Recurrent-OLMo-2-0425-train-recurrence-32 \
  --preset configs/raven_olmo_s32_k4.json --gpu 0 \
  --context-length 2048 --cap 512 --rounds 2 \
  --cost-profile results/recheck_olmo_cost_probe/cost_probe/tree_cost.json \
  --arms loopspec_kernels,fusion_reference,fusion_cost_audit,fusion_cost_net,fusion_reference_repeat \
  --root results/recheck_olmo_cost_admission
```

Huginn 改模型为 `models/huginn-0125`、preset 为 `configs/raven_huginn_best.json`，省略 OLMo 的 context-length 设置，并用它自己的成本表。不能跨模型复用成本表；换数值 kernel、S/K 或设备型号应重新校准。

基础 Ouro 算子消融：

```sh
.venv/bin/python scripts/benchmark_ouro_base_operators.py \
  --model models/Ouro-2.6B --tree-policy model-best --gpu 3 --cap 1024 --rounds 2 \
  --root results/recheck_ouro26_base_operators
```

反序加 `--reverse`；复测本轮统一 cover 控制时明确加 `--tree-policy cover`。固定状态检查分别加 `--operator-diagnostic norm` 或 `qkv`、cap 128、`--ids 0,2`、`--rounds 1`，使用各自新目录。诊断不是测速臂。

- [OLMo 成本表](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/olmo_probe_retry/cost_probe/tree_cost.json)、[Huginn 成本表](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/huginn_probe_retry/cost_probe/tree_cost.json)。
- [1.4B norm 数值及完整 core](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro14_norm_probe/norm_probe/norm_core.json)、[QKV 对照](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro14_qkv_probe/qkv_probe/thinking_kernels.json)。
- [2.6B norm 数值及完整 core](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro26_norm_probe/norm_probe/norm_core.json)、[QKV 对照](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro26_qkv_probe/qkv_probe/thinking_kernels.json)。
- [CPU 回归记录](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/cpu_tests.json)：2,901 passed、437 CUDA 等测试 skipped、32 subtests passed。GPU 证据另见实际模型记录，不把跳过项记作 GPU 通过。
- [补充算子回归](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/gpu_operator_tests.json)：在空闲 2 卡、CUDA 可用环境执行 norm／projection 两个测试文件，43 passed、无 skip，覆盖 BF16／FP16 舍入、CUDA graph 重放及宽度外原生回退；包含其中的 CPU 策略测试，不声称 43 个全是模型 GPU 算例。

### 可读模型输出和逐请求对照

- OLMo：[修复后正序](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/olmo_eval_fixed/cost_comparison.json)、[反序](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/olmo_eval_reverse/cost_comparison.json)、[net 完整生成文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/olmo_eval_fixed/fusion_cost_net_outputs.txt)。
- Huginn：[修复后对照](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/huginn_eval_fixed/cost_comparison.json)、[net 完整生成文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/huginn_eval_fixed/fusion_cost_net_outputs.txt)。
- Ouro-1.4B：[正序](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro14_eval/core_comparison.json)、[反序](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro14_eval_reverse/core_comparison.json)、[组合完整生成文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro14_eval_reverse/fusion_norm_qkv64_narrow_outputs.txt)。
- Ouro-2.6B cover：[正序](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro26_eval/core_comparison.json)、[反序](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro26_eval_reverse/core_comparison.json)、[组合完整生成文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro26_eval_reverse/fusion_norm_qkv64_narrow_outputs.txt)。
- Ouro-2.6B b2：[推荐结构迁移对照](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro26_b2_eval/core_comparison.json)、[组合完整生成文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/cost_operator_transfer_20261006_v1/ouro26_b2_eval/fusion_norm_qkv64_narrow_outputs.txt)。

示例人工检查：基础 Ouro 两模型乘法题均给出 391，鸭蛋题均给出 $18 并正常 EOS；Huginn 的 pencil 题依旧把 17×23 算成 401，虽与控制 ID 相同，答案错误。OLMo 的 pipeline 提示依旧出现周期式编号复读，已从所有主统计一致排除。这些不是全任务答题正确率证据，原始错误未修饰或删除。

全部生成文本、token IDs 和 benchmark manifest 保存在 `results/cost_operator_transfer_20261006_v1`，没有模型权重副本。[配置索引](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/model_best_configs.md) 已将更优候选及对应设置／复测指令写入总览和各模型小节；历史参考保留，不改变全局默认。
