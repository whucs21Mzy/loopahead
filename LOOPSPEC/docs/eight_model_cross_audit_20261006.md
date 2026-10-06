# 八模型适配差异与下一步优化

2026-10-06。本文交叉检查当前源码、六个模型 preset、Ouro 显式 benchmark arm，以及有效运行的逐请求指标；没有新启动 GPU 测试或更改默认。更新后的速度、设置、完整输出与复测指令统一维护在 [模型配置索引](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/model_best_configs.md)。

主要结论：八模型已经共用“q1 树缓存 → 普通因果宽波前 → 完整 FINAL 验证 → 连续提交”的结构，但性能限制不同。Llama／TinyLlama 主要受低收益额外修复工作影响；Huginn 和 Thinking 的候选到 FINAL 转化仍弱；OLMo 的核心问题是有限的成本／图宽覆盖与剩余单位工作成本。不能把同一个 repair 开关、树结构或成本表推广到全部模型，也没有新的证据支持稳定的块级数倍增益。

## 速度记录如何更新

基础 Ouro-1.4B 的 cover＋norm／窄 QKV 候选，正反序合计为 **181.98 tok/s**，相同四个首尾融合控制合计 179.14；基础 2.6B 保持 b2 树后为 **99.44**，同次首尾控制合计 97.30。Thinking-1.4B 仅 norm 为 **146.33**（控制 144.15），Thinking-2.6B norm＋窄 QKV 为 **86.49**（控制 85.40）。这些算子候选不改变相对各自融合控制的输出 ID、周期或有效 core 行。

Llama／TinyLlama 的显式 lean preset 正反序合计为 **105.91／97.50**；移除额外 repair 工作，但保留主树、q1 更新、原生 q2 备选和普通波前。OLMo 成本 net 正反序合计 **113.30**，每次只比融合控制少四个主子集周期；Huginn 的 net 没有收益，保留原配置，本轮 cap 512 控制为 **24.57**。

这是各自实测协议下的记录，不是跨模型统一任务排名。旧 Huginn cap 256 的 24.74、Thinking-2.6B GPU 2 的 88.86，以及历史强制长输出的近 200/120 均保留，不用于计算本轮优化增益。正常 EOS 不意味着每条请求都实际在 cap 前结束。基础／Thinking Ouro 相对 LoopSpec 仍有完整 ID 漂移；相对融合控制的算子一致性不能替代算法无损证明。四个 Raven 模型的本轮完整 ID 与同次 LoopSpec 一致，但仍有原生答题错误、模板化续写和长度截断。

Thinking-2.6B 本轮缺同 norm＋QKV 的 LoopSpec 臂，不能把 86.49／71.84 全归于树算法；仅 norm 的公平同提示比为 85.89／71.84。基础 Ouro 算子入口已提供 `loopspec_norm_qkv`，这个对照能力应补到 Thinking 入口。

从两路原始输出重新按相同输入和完整输出 ID 配对，并采用最新算子基线，得到下列子集。不是直接照抄 `summary.json` 的 strict 值：该值默认参照 `loopspec_kernels`，未必包含最新 norm／QKV。

| 配对子集 | 匹配请求／主请求 | 两路相同 decode tokens | LoopSpec → 融合 tok/s | 周期 |
|---|---|---:|---|---|
| 基础 1.4B，正反序合计、同 norm＋QKV | 16/32 | 2,908 | 161.86 → 201.98 | 3,508 → 2,244 |
| 基础 2.6B b2、同 norm＋QKV | 6/14 | 246 | 91.65 → 111.21 | 288 → 222 |
| Thinking-1.4B、同 norm | 2/16 | 460 | 148.13 → 144.89 | 598 → 544 |
| Thinking-2.6B、基线仅 norm，候选另有 QKV | 2/16 | 1,038 | 86.04 → 96.75 | 1,128 → 944 |

基础 1.4B 局部达到 200 不等于全部提示达到 200；基础 2.6B 配对 tokens 太少。Thinking-1.4B 在同输出子集周期下降却慢约 2.18%，再次说明“少周期”不充分，必须同时降低关键路径成本；该子集仅一种提示、两轮，也不能反向推广为全任务降速结论。

## 模型结构与流水级数

下面的层数来自各 checkpoint 配置与适配合同，不由文件夹名称推断。S 是目标循环数，K 是每级循环步长；名义 core 级数为 S/K，不包括 prelude／coda。物理层数量、hidden、KV 头数和模型数学也同时影响速度，不能只凭级数解释差距。

| 模型 | hidden | pre／每循环 core／post 层 | Q／KV 头 | S / K / q2 | core 级数 | 本轮主要配置差别 |
|---|---:|---|---|---|---:|---|
| Ouro-1.4B | 2048 | 0／24／0 | 16／16 | 4 / 1 / 2 | 4 | cover 树；norm both＋窄 QKV 候选 |
| Ouro-2.6B | 2048 | 0／48／0 | 16／16 | 4 / 1 / 2 | 4 | b2 树；norm both＋窄 QKV 候选 |
| huginn-0125 | 5280 | 2／4／2 | 55／55 | 32 / 8 / 16 | 4 | Raven sandwich／two-source；修复、sibling、FINAL-prefix 保留 |
| Raven-Llama-3.2 | 2048 | 4／6／4 | 32／8 | 32 / 8 / 16 | 4 | Llama pre-norm／缩放 RoPE；lean 去额外修复，FINAL-prefix 保留 |
| Recurrent-OLMo-2 | 2048 | 4／6／4 | 16／16 | 32 / 4 / 16 | 8 | OLMo post-sandwich／全向量 QK norm；修复与 FINAL-prefix off；成本 net 候选 |
| Recurrent-TinyLlama-3T | 2048 | 4／8／4 | 32／4 | 32 / 8 / 16 | 4 | Llama pre-norm／RoPE theta 10000；lean，max normal 16，M16 特选 off |
| Ouro-1.4B-Thinking | 2048 | 0／24／0 | 16／16 | 4 / 1 / 2 | 4 | b2；官方 Thinking；仅 norm 候选，边界预热 off |
| Ouro-2.6B-Thinking | 2048 | 0／48／0 | 16／16 | 4 / 1 / 2 | 4 | b2；官方 Thinking；norm＋窄 QKV 候选，边界预热 off |

所有当前候选仍为八节点、深度六；OLMo 门槛三，其余门槛二。Ouro warmup 0、Raven warmup 32。Huginn 和 Llama／TinyLlama 都是四级，OLMo 是八级，却有更小的额外 core 行比；当前证据不支持“Raven 较慢只因为流水级数更多”。必须在同一 checkpoint、相同目标 S 下分别改变 K／q2，才能隔离级数影响。

结构依据：[模型合同](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/modeling/contracts.py)、[Raven 实现](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/modeling/raven.py)、[Ouro 实现](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/modeling/ouro.py)，以及索引中的各模型 geometry／preset。Tiny 的 2048 position 上限不应为了长测改掉。

## q1 局部质量到最终兑现

下表均取配置索引所列主子集的一次两轮运行；正反序对应相同行数／周期，重复合计不改变比例。q1／FINAL 是 `committed_q1_matched / committed_q1_compared`，仅衡量**已提交路径**，不是所有备用节点的成功概率。局部接受包含根；最终非根输入不包含根，两列不能直接相除得出“损失率”。祖先失效是树调用 cohort 的 outcome 比例，不是逐 token 拒绝率。

有效 core 行／token 为普通 recurrent 行＋树 target 行，已排除缓存避免的行，不包含 pre/post，不是 padded GEMM FLOPs；不同物理 core 深度的模型不能直接按这一列排名。

| 模型／配置 | q1／FINAL | 每树局部接受，含根 | 每树 FINAL 非根输入 | 祖先失效／树调用 | LoopSpec → 融合 core 行／token |
|---|---:|---:|---:|---:|---|
| Ouro-1.4B cover＋算子 | 89.44% | 2.276 | 0.943 | 28.07% | 4.78 → 6.85 |
| Ouro-2.6B b2＋算子 | 92.27% | 2.236 | 0.975 | 16.04% | 4.57 → 5.82 |
| Huginn 原配置 | 89.17% | 2.080 | 0.798 | 16.67% | 38.38 → 61.99 |
| Raven-Llama lean | 99.68% | 3.007 | 2.007 | 0.66% | 32.08 → 41.98 |
| OLMo net | 98.53% | 2.961 | 1.827 | 7.87% | 34.14 → 38.71 |
| TinyLlama lean | 99.08% | 2.991 | 1.935 | 2.56% | 32.39 → 42.71 |
| Thinking-1.4B norm | 83.79% | 2.390 | 0.819 | 34.62% | 5.20 → 6.88 |
| Thinking-2.6B norm＋QKV | 88.28% | 2.659 | 1.033 | 30.15% | 4.87 → 6.48 |

这说明早期 q1 有有效信息，但不能对八模型统一写“90%+ 可固定”。尤其 Thinking 的根／祖先失效与较低最终兑现，是比继续压缩 norm 几个 kernel 更大的结构机会。Llama 的非根几乎全部兑现，却仍多约 31% core 行，提示其下一步更应消除未命中节点和额外工作，而不是增加独立前向；这一判断仍受 base 提示模板化续写影响，需换非复读补全确认。

## 已有受控证据支持的取舍

Llama 原额外修复 370 个出生、0 个最终使用；lean 行数 54,848→51,888，周期仍 640。Tiny 原修复 1,318 个出生、18 个使用；lean 行数 130,896→120,272，但周期 1,498→1,518。由此得到的是“低收益工作应少做”，不是“减少周期就是唯一优化目标”。这两个模型已有显式 lean preset，不必再从共享 Huginn 默认重新排查一遍。

**Huginn 不能直接照抄全部关闭。** 本轮八请求的额外修复出生 2,534、最终使用 142；其中续接／early-tail 出生 166、最终使用 10。这些计数存在包含关系，不能相加。说明修复确有收益，但兑现率低，应该分别测 heads-only、去 early successor、再关修复的受控阶梯，而不是预先承诺全部关闭更好。当前 `tree_cost_admission` 门控的是**主 q1 树发射**，不等于已经给这些额外修复行做了实际成本准入。

OLMo 的非复读主子集检查 274 棵候选，20 棵被跳过，72 次因根回退缺 K 图保留、86 次因成本未知保留；不是全八请求的 470／48／212／88。主子集少四周期／328 行，实际 core 批次 3,712 不变。下一步应按这些主子集中的实际 n＋1 宽度、前缀桶决定补图和校准，不能用复读请求占多数的计数盲目扩捕获范围。

OLMo 同状态探针中，n＋t=16 时根／全树 K core 为 5.973／6.107 ms，17 行时为 6.008／7.336；Huginn 对应 37.617／38.336 和 37.678／40.393。每对内部固定状态，但 16 与 17 两行属于不同活跃状态，不能将其相减证明纯宽度因果。已有宽度跳升迹象，下一步需同一个状态强制宽度对照再选择限宽或 tile；此前直接按宽度换 M16 没有稳定收益。

成本门控只测 q1 K core，`U × root_K_ms / ceil(S/K)` 是调度 proxy，不是已测到的每行剩余验证边际节省；还缺 pre/post、安装与首次消费等待。尤其 root 控制包含相同普通行，不能视作一个缓存 token 独享的成本。当前实现还要求 `S % K == 0`，虽计算 `ceil`，不能宣称已经支持任意不整除步长；八模型当前配置均满足此条件。加载身份包含模型配置、S/K、GPU 型号／能力和数值环境，但不能替代换软件／设备后的重新校准。依据：[成本策略](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/tree_cost_admission.py:29)、[发射位置](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/executor.py:2089)、[普通 K 图宽支持](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/ordinary_core_k.py:105)。

## 交叉迁移的边界

可以跨模型复用完整前缀／position／父级 FINAL／逐角色 KV 校验、现有 lane 进度保留、因果宽批次、任务账本及成本测量框架。不同 K 下仍必须为每个角色重建正确 causal metadata，不能只把第一个角色映射复用 K 次；[普通 K 路径](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/ordinary_core_k.py:94) 和 [联合 K 路径](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/joint_core_k.py:146) 已保留这个约束。

基础和 Thinking Ouro 使用相同模型数学，已测 norm／QKV 候选可以共享算子实现，但最优开关仍需分别测。norm 当前只放行 D2048／连续 BF16、FP16 的特定原生舍入路径；不能移植给 hidden 5280 的 Huginn。Llama／TinyLlama 是 pre-norm，OLMo 有全向量 QK norm 和自己的 post-sandwich，不得因 hidden 也为 2048就直接套 Ouro norm。窄 QKV 的线性计算候选可作为未来诊断，但必须保留各模型 QKV 切分、bias、RoPE 和后续 KV 写入。

Raven 的 `q2_consistent` 祖先门控不能直接替换 Ouro 的 off：Thinking 先前加强门控已没有吞吐收益。可以借鉴阶段感知的根可靠性证据，优先现有完整上下文、已有中间 hidden/KV 的路径，不应重新重复已证明昂贵的独立 bonus／目标块追赶。算子迁移边界见 [norm 数值保护](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/modeling/ouro_norm.py:21)、[QKV 保护和 split-K](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/modeling/ouro_projection.py:26)。

## 下一步优先级

下列为待验证方案，不是已取得的收益；不在本轮悄悄开启。

1. **Huginn 分开削减额外修复工作。** 固定 S32/K8 和主八节点树，先 heads-only／去 early successors／repair-off 三组消融，再按 repair 候选的 q2 一致性、已有 stage、预计 FINAL 领先与真实批宽做准入。先证明少了 core 行且没有把等待转移给下一条，再叠加主树成本门控。指标需包含最终使用头、后继、周期、行、相同 ID 输出和正常 EOS。预期有空间来自低兑现额外行，而不是已有主树门控的两次 skip。

2. **Thinking 把预算投到真正首拒边界。** 先被动记录已有真实上下文 q1 的 top-1/top-2 margin、q2 翻转、父级最终选择、当前 stage 和修复后 FINAL 领先；按首拒／尾 bonus 分桶。低收益 tails 在 1.4B／2.6B 的 cap 512 分别有 210→8、163→2 个真实后继兑现，不能再无选择扩大。目标是同八节点预算内提高祖先存活和 FINAL 非根输入，同时减少真实 core 行或空周期；只有新证据能预测收益才开放预热。独立修复根、全量 top-2 和额外 bonus 前向继续 off。

3. **OLMo 补足值得决策的 K 图／成本单元。** 先记录主子集中 72 次受限和 86 次未知的具体宽度／前缀桶，有选择补根回退 K 图和同状态标定；进一步比较“被缓存避免的普通工作”而不是使用 root 完整批次作单 token 成本。诊断放到独立运行，生产首次消费不加同步。保留原 kernel、S32/K4 和门槛三，分别消融图覆盖与判据，不能同时调 K、tile、树深混淆收益。

4. **基础 Ouro／Thinking 共用有限状态算子验证，分别优化树兑现。** 先给 Thinking 补共享窄 QKV 的 LoopSpec 对照；基础 2.6B 的 b2 组合补反序确认，1.4B 不因 182.93 单 QKV 峰值改默认。kernel 冷完整 core 每项只省约 0.6%–0.7%，要明显超过 LoopSpec，下一步应在固定总预算内按首拒和最终存活调整 cover／b2 节点分配，优先利用已在途完整上下文 q1 行，避免把一个被算过的根再算一次；不扩大未命中的深层预算。

5. **Llama／TinyLlama 检查仍然付费的联合行。** 在 lean 上分清实际模型行、捕获 dummy 行、相同前缀已算 q1 行，以及因父级失效未消费的行。大多数接受非根已经兑现，更应按真实 GPU 成本合并／复用，不能只减少 graph launch。对于不同循环角色不合并 KV；同分枝同角色的共享前缀 attention 可在真实长上下文上独立测，但当前 grouped attention off，不宣称已经获得收益。先补非模板化 base completion 任务，Tiny 不超 2048。

所有验证继续保持完整 S、官方模板（无模板的 base 保持原始补全）、正常 EOS、同数值 kernel 基线；正反序至少各两轮，保留全部输出。周期、core 行和 tok/s 都以相同筛选子集报告；Ouro 另列严格输出配对子集。输出质量审核是这些性能结论成立的前提，尤其不能把 Raven base 的高 q1 一致率直接推广到 Thinking。

## 结果来源

- 基础两 Ouro、OLMo／Huginn：[成本与算子报告](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/cost_admission_base_operators_20261006.md)。使用 `ouro14_eval`／`ouro14_eval_reverse`、`ouro26_b2_eval`、`olmo_eval_fixed`／`olmo_eval_reverse`、`huginn_eval_fixed`，不使用已作废 net 或诊断 tok/s。
- Llama／TinyLlama：[修复消融报告](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/raven_repair_thinking_boundary_20261006.md)，正反序位于 `raven_repair_ablation_20261006_v1`／`v2`。Huginn 修复计数另从 `huginn_eval_fixed/fusion_reference_outputs.json` 的主子集累加。
- Thinking：[算子报告](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/ouro_thinking_core_20261006.md)，`confirm_14b`／`confirm_26b`；失败的边界优化另见上述修复报告。
- 各模型完整文本、token IDs、manifest、源码摘要、当前 preset／arm 和可执行指令：[统一索引](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/model_best_configs.md)。本轮只更新文档与交叉检查，没有宣称新的测量成绩。
