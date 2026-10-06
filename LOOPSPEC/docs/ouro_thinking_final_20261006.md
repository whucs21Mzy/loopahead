# Ouro Thinking：FINAL 修复头与后继的关键路径实验

## 范围与当前结论

2026-10-06 的这一轮先针对真正阻塞有序 FINAL 提交的后继，而不是把所有草稿缓存命中都当成收益。原融合版与新原型都保留 Ouro 的四次循环、CUDA graph、普通因果宽波前、联合普通／树 core，以及 q1 早期 top-k 更新。没有新增独立 TARGET_VERIFY 块路径，也没有用 q1／q2 代替最终验证。

第一批结果没有证明可稳定提速。定向缓存主要缺少真正回退根的完整上下文行；暂停 q2 冲突分枝确实少算了 core 行，却增加了提交周期。相关策略默认关闭。第二批固定预算的独立修复根实验记录在后文。

结果目录：

- `results/ouro_thinking_final_20261006_v1/screen_14b`：GPU 9，Ouro-1.4B-Thinking。
- `results/ouro_thinking_final_20261006_v1/screen_26b`：GPU 3，Ouro-2.6B-Thinking。
- `results/ouro_thinking_final_20261006_v2/screen_14b`、`screen_26b`：独立修复根实验，仍使用 GPU 9／3。

每个目录保存模型官方聊天模板输入、完整输出 ID、可直接阅读的 `*_outputs.txt`、逐请求指标、运行命令、源代码归档及校验和。6 号卡未使用，下载／请求子进程均清空代理并使用本地模型。

## 协议与比较边界

两种 Thinking 模型分别同卡测试 4 条提示：乘法、GSM8K 鸭蛋题、Python 保序去重、流水线说明。每条最多 512 token，1 轮，正常 EOS；不是强制 512 token，也不是全量 GSM8K 质量测评。1.4B 的鸭蛋题完整回答 18 并终止，其余三条达到本轮长度上限。2.6B 同样只有一条自然终止。

树预算为 8 节点、深度上限 6、门槛 2、修复配额 2；S=4、K=1、q2 在第 2 次循环读出。以下“周期”均为 K1 普通波前周期；“core 行”包含实际树图行与普通行，不能只统计 ordinary 行。

两模型的 LoopSpec 基线也使用相同算子：1.4B 为 norm both；2.6B 为 norm both＋QKV N64、1–16 行窗口。此处基线不是未经优化的算子版本，也不是原生 SGLang 自回归。

tok/s 是总 decode token／总 decode 时间，不是逐请求速率的算术平均。完整输出 ID 一致性必须与速度分开报告：原融合控制相对同卡 LoopSpec，1.4B 仅 1/4 请求逐 ID 一致，2.6B 为 0/4。因此全部请求吞吐只属于同提示比较，不能称为严格等输出加速。

## 第一批：选择、局部缓存与冲突暂停

### Ouro-1.4B-Thinking

| 模式 | tok/s | 周期 | 实际 core 行 | 与原融合完整 ID 相同 |
|---|---:|---:|---:|---:|
| 同算子 LoopSpec | 131.25 | 2497 | 10031 | 1/4 |
| 原融合控制 | 133.59 | 2178 | 12678 | 4/4 |
| FINAL 账本，不改变调度 | 133.05 | 2178 | 12678 | 4/4 |
| 优先完整上下文、更高进度后继 | 133.60 | 2178 | 12678 | 4/4 |
| 只保存首次分歧修复头 | 131.48 | 2178 | 12678 | 4/4 |
| 只让 FINAL 根复用修复头 | 125.19 | 2240 | 13010 | 2/4 |
| 允许 q2 修复头及 FINAL 根复用 | 126.52 | 2255 | 13257 | 1/4 |
| 暂缓已有进度的深层冲突分枝 | 129.59 | 2223 | 12255 | 2/4 |
| 同时暂缓深层新生／待发射树根 | 130.48 | 2260 | 11091 | 1/4 |
| 定向复用＋新生冲突暂停 | 132.05 | 2239 | 11121 | 1/4 |

### Ouro-2.6B-Thinking

| 模式 | tok/s | 周期 | 实际 core 行 | 与原融合完整 ID 相同 |
|---|---:|---:|---:|---:|
| 同算子 LoopSpec | 81.81 | 2323 | 9410 | 0/4 |
| 原融合控制 | 88.60 | 1986 | 12220 | 4/4 |
| FINAL 账本，不改变调度 | 87.49 | 1986 | 12220 | 4/4 |
| 优先完整上下文、更高进度后继 | 86.87 | 1986 | 12220 | 4/4 |
| 只保存首次分歧修复头 | 86.07 | 1986 | 12220 | 4/4 |
| 只让 FINAL 根复用修复头 | 86.87 | 1983 | 12224 | 4/4 |
| 允许 q2 修复头及 FINAL 根复用 | 87.74 | 1979 | 12100 | 2/4 |
| 暂缓已有进度的深层冲突分枝 | 84.76 | 2060 | 12061 | 3/4 |
| 同时暂缓深层新生／待发射树根 | 84.29 | 2103 | 11011 | 3/4 |
| 定向复用＋新生冲突暂停 | 82.74 | 2118 | 10989 | 2/4 |

单轮结果没有置信区间。0.01 tok/s 量级的速率差异不构成收益；即使原型减少周期，也需同时检查实际 core 工作、输出轨迹和 decode 时间。

## FINAL 的等待究竟在哪里

使用不改变调度的账本控制。只有父级 FINAL 输出确定 token 后，才选中后继；“已有 FINAL”表示同一普通批次已计算该后继，且能依次按父级预测提交。

| 选中时的后继状态 | 1.4B 次数／累计等待周期 | 2.6B 次数／累计等待周期 |
|---|---:|---:|
| 已有 FINAL，可连续提交 | 239／0 | 306／0 |
| q1 后继 stage=3，尚差一次循环 | 1148／1148 | 1324／1324 |
| q2 修复头 stage=2，尚差两次循环 | 237／474 | 193／386 |
| 无合格后继，stage=0 回退 | 135／540 | 65／260 |
| 合计 | 1759／2162 | 1888／1970 |

这里的次数不含每条请求最后一个没有继续选择后继的输出。1.4B 的零进度回退仅占 7.67% 的选择，却占 24.98% 的等待；2.6B 分别为 3.44% 和 13.20%。不是每条 lane 都同样值得预热。

**已排除的假设：** 这两组均未发现“同父分枝、同 token、同绝对 index、同完整上下文，已有更高 stage 的普通后继却被遗漏”的机会。进度优先选择不减少周期。不能把该选择漏洞当作本轮的已证实瓶颈。

**缓存覆盖不足：** 仅保存首次分歧修复头的控制，1.4B 保存了 913 行，但 135 个零进度回退根中仅 4 个已有匹配缓存；2.6B 保存了 896 行，65 个回退根中仅 6 个有缓存。启用复用也需额外保存、读回、安装工作，命中少时不能抵消成本。

**暂停的代价：** 暂停含新生根的控制，1.4B 实际 core 行下降 12.52%，周期却增加 3.76%；2.6B 实际 core 行下降 9.89%，周期增加 5.89%。q2 不等于 FINAL：在最终选择回 q1 的事件上，延迟的后继必须恢复原有 hidden/KV 并补算，提交领先会丢失。本轮有 100／76 个被暂停行事件最终选回 q1（不是独立请求或独立 token 数）。

## 第二批：固定八节点的独立修复根

这一组使用新源代码归档、同卡新跑的 LoopSpec 和原融合控制，不与上一批绝对速率交叉计算增益。保持原 8 节点总预算，优先保留最深主链，从离主链叶节点腾出 1／2 行；若离路径节点不足才裁主链尾。辅助行从父级真实 q1 top-k 选择不同根 token，全部位于主根的绝对 position，只见共同前缀和自身。主树的 GPU 接受路径仍从 node 0 开始，不包含辅助根。

| 模型／模式 | tok/s | 周期 | core 有效行＋树图行 | 与原融合完整 ID 相同 |
|---|---:|---:|---:|---:|
| 1.4B，同算子 LoopSpec | 131.52 | 2497 | 10031 | 1/4 |
| 1.4B，原融合控制 | 135.99 | 2178 | 12678 | 4/4 |
| 1.4B，一个备选根，只保存 | 132.00 | 2204 | 12415 | 2/4 |
| 1.4B，一个备选根，q2／FINAL 复用 | 135.56 | 2150 | 12470 | 1/4 |
| 1.4B，两个备选根，q2／FINAL 复用 | 133.98 | 2196 | 12403 | 1/4 |
| 2.6B，同算子 LoopSpec | 82.38 | 2323 | 9410 | 0/4 |
| 2.6B，原融合控制 | 88.16 | 1986 | 12220 | 4/4 |
| 2.6B，一个备选根，只保存 | 84.11 | 2051 | 12384 | 3/4 |
| 2.6B，一个备选根，q2／FINAL 复用 | 85.50 | 2034 | 12519 | 2/4 |
| 2.6B，两个备选根，q2／FINAL 复用 | 84.89 | 2045 | 12318 | 2/4 |

工作量的原始字段为 `valid_core_row_iterations = recurrent_rows + q1_tree_target_rows`；树项按实际捕获图宽计数，包含树 dummy 行。两个模型各模式都是 4 条请求／1 轮，仍只有 1 条正常 EOS；1.4B 均为 1763 decode token。2.6B 的原融合、单根保存、单根复用为 1892 token，双根复用为 1889，LoopSpec 为 1901。最后两组不是等长、等 ID 性能比较。

**确实兑现但不足以净提速：** 1.4B 单根复用相对其只保存控制省 54 周期；相对原融合省 28 周期（1.29%）、208 core 行（1.64%），总速率却低 0.32%。单根复用 36 个 q1 endpoint，最终真正使用 25 个；仅减少一个修复头的首轮重算，未形成普遍的连续最终兑现。2.6B 复用 39 个、最终使用 23 个，但总周期和总工作均高于原融合。

**配额越多并非越好：** 1.4B 双根复用 45 个、最终使用 31 个，快照字节从单根 1,617,920 增到 3,014,656；主树最终非根兑现从原融合 239 降到单根 218、双根 167。更多修复根命中没有抵消主树续写覆盖的损失。2.6B 双根也不胜过单根或原融合，不把它设为默认。

**候选排名与真正消费位置仍脱节：** 单根只保存控制中，1.4B 的 131 个零进度回退根有 36 个最终 token 在父级真实 q1 rank-2，23 个在 rank-3，19 个在 rank-4，52 个不在已读 top-4，另有 1 个原生 argmax／top-k 排名 tie 情况；但其中仅 4 个回退根已有完整上下文缓存。2.6B 的 73 个回退根中 33 个在 rank-2、14 个在 rank-3、7 个在 rank-4、19 个不在 top-4，只有 3 个有缓存。这是最终边界的需求排名，不是“早先实际验证过该输入”的证明。

因此下一步应优先让预热定位到**已确定前缀之后、即将成为 FINAL 根的真实修复边界**，并接续它已有的普通后继进度；不能仅扩大所有树根的 top-k 配额。还需记录该真实边界是否错过联合图窗口、候选来自哪一个父级，以及安装和读回成本，才决定是否值得另投 GPU 工作。这是由上述数据支持的探索方向，尚未验证其能带来速度收益。

本批全部请求结束后，缓存项、KV 共享租约、未结算复用 receipt 均归零。源归档对应已测执行路径；测后只增加了与 opt-in 联合 attention 分组互斥的启动保护，不改本组任何 core／attention 计算或部署默认值。

可直接查看完整输出：

- [1.4B 原融合输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_final_20261006_v2/screen_14b/fusion_reference_outputs.txt)、[单根复用输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_final_20261006_v2/screen_14b/fusion_root1_q2_outputs.txt)、[账本与 ID 对照](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_final_20261006_v2/screen_14b/critical_comparison.json)。
- [2.6B 原融合输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_final_20261006_v2/screen_26b/fusion_reference_outputs.txt)、[单根复用输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_final_20261006_v2/screen_26b/fusion_root1_q2_outputs.txt)、[账本与 ID 对照](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_final_20261006_v2/screen_26b/critical_comparison.json)。

## 新原型的安全边界

所有新开关默认关闭：

- `LOOPSPEC_OURO_FINAL_CRITICAL=audit|progress`：仅在有序 FINAL 后记录／选择已经存在且身份、角色 KV 游标合格的后继。账本支持任意 S/K 整除几何。
- `LOOPSPEC_OURO_Q1_STATE_SCOPE=tree_heads`：只保存主路径首次分歧处的真实 q1 hidden/KV；不复制所有离路径深层行。
- `LOOPSPEC_OURO_Q1_STATE_CONSUMERS=final|q2_final`：限制为当前已确定根或真实 q2 修复头；q2 只是工作准入，不是提交授权。
- `LOOPSPEC_OURO_CONFLICT_PARK=park_deep` 配合 `...CONFLICT_BIRTHS=1`：可逆暂停深层分枝和待发射树根，不删除状态，不改变 FINAL 判断。
- `LOOPSPEC_OURO_ROOT_REPAIR_ROWS=1|2` 配合 `...Q1_STATE_SCOPE=tree_roots`：从父级已读回、完整上下文匹配的 q1 top-k 中选备选根，放入固定 8 节点树图的同位置独立行。主路径仍从 node 0 开始；备选根不在它的接受路径中，不伪造 root→alternative 因果边。

独立修复根是隔离实验：不与已观测树行剪枝、根 graft、树 frontier／逐节点结构账本或 opt-in 联合 attention 分组组合；不兼容的开关组合在启动时明确拒绝，不能静默套用单根树拓扑。默认所有这些新策略仍关闭。

状态复用要求完整输入 context、index、position、q1 最终前缀读界、所有 q1 角色游标和独立 KV 所有权匹配。消费者安装自己的父前缀，只复用真实已完成的 q1；其余循环照常执行。拒绝、祖先剪枝和 EOS 均释放 lease／未兑现账本。

## 验证

与本轮改动相关的 CPU 回归：775 passed、70 skipped、7 subtests passed（跳过项含 CUDA 专用算子测试）。GPU 0 上的修复根与原 DECODE 索引测试：16 passed，覆盖 0／127／1536 前缀、1／4 split、1／2 备选根。

固定 Q/K/V 和 split 时，独立根的 production 联合 KV 索引与独立 DECODE 列表一致；native attention 输出逐位一致。修改主根 KV 不影响独立备选根。这个检查证明了 attention 的因果隔离，**不证明实际整模型在不同批宽、投影算法或生成轨迹下逐 ID 等价**；后者仍以上表和输出文件为准。

## 复测命令

从 `LOOPSPEC` 目录执行。启动前用真实主机的 `nvidia-smi` 确认所选卡空闲；不在沙盒中判断显卡占用。下面每组自动附带同算子 LoopSpec，另外冻结并归档源代码。测试期间勿改 runtime／scripts／configs，以免完整性校验终止后续 arm。

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    PATH="$PWD/.venv/bin:$PATH" CUDA_VISIBLE_DEVICES=9 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    .venv/bin/python scripts/benchmark_ouro_final_critical.py \
    --model models/Ouro-1.4B-Thinking --gpu 9 \
    --root results/ouro_final_recheck_14b \
    --cap 512 --rounds 1 --ids 0,2,6,7 \
    --arms fusion_reference,fusion_root1_store,fusion_root1_q2,fusion_root2_q2
```

2.6B 将 model 换成 `models/Ouro-2.6B-Thinking`，根目录换成未存在的 `results/ouro_final_recheck_26b`，并将 `CUDA_VISIBLE_DEVICES`／`--gpu` 同时改为空闲卡号。第一次策略消融的名字及环境参数见 `scripts/benchmark_ouro_final_critical.py`。

没有候选在本轮证明稳定净提速，因此没有将失败候选挂成全量长跑，也没有替换现有 Thinking 最优 profile。各短测及其子进程已结束。
