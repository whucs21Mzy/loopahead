# 八模型修复准入与 core 工作优化

本轮分别处理 Huginn 的低收益额外修复、Thinking 的祖先失效、OLMo 的 K 图及成本覆盖、基础 Ouro 和 Llama 系列的已有 q1 状态复用。所有改动保留完整目标循环、CUDA graph、普通因果波前及按父级 FINAL 授权的提交；树仍为 8 节点、深度 6，没有增加独立 bonus 前向。

已有短测说明，减少额外修复或提高每树兑现率不必然提高吞吐。新开关保持实验性，不因一个较快单次结果覆盖已有长测推荐。最佳配置索引见 [模型配置](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/model_best_configs.md)。

## 实现与安全边界

### Huginn 的选择性修复准入

新增 `LOOPSPEC_RAVEN_REPAIR_FRONTIER_WINDOW` 和 `LOOPSPEC_RAVEN_REPAIR_MIN_SURVIVAL`，分别限制修复父级距提交前沿的距离、整条祖先路径的估计存活率。估计仍只使用已读出的 q1、q2 和按顺序提交的 FINAL 统计，不将 top-k 排名视为 softmax 概率。

新增 `LOOPSPEC_RAVEN_REPAIR_ACTIVE_ROWS`，只限制额外修复出生，不限制主波前、普通 q2 分枝、拒绝回退或已有后继。已缓存 q1 的行和已停车的行不算当前 core 行；此计数是无 GPU 同步的保守批宽估计，不是精确的 kernel 成本标定。被门控的 CPU 候选未标记为永久已使用，前沿移动后可以重新评估。

原默认分别为无限窗口、0 存活门槛、无限活跃行。实验保留 `top2_critical`、已有修复后继和逐角色 KV；没有全部关闭修复。

### Thinking 与基础 Ouro 的直接后继停车

祖先冲突门控保持现有 `q2_consistent` 消融。另外新增 `LOOPSPEC_OURO_CONFLICT_DIRECT=1`，允许普通停车策略覆盖 q2 已否定的直接 q1 后继，而非仅覆盖孙级以后。实验设置 `CONFLICT_PARK=park_deep`、`CONFLICT_HOLD=until_final`，保留该行的 hidden、KV 和 stage。q2 分枝、冲突父级及最高可运行祖先继续执行；FINAL 若重新选中 q1，原状态继续推进，不从 stage 0 重建。

q2 只是暂停额外计算的调度证据，不授权提交。依赖闭包防止子行读取被停车父级尚未写入的 KV，死锁保护仍在。默认 `CONFLICT_DIRECT=0`，旧策略不变。Raven 同样支持 `LOOPSPEC_RAVEN_CONFLICT_DIRECT`，但本轮直接停车优先测试 Thinking 和基础 Ouro。

### OLMo 的图宽和成本覆盖

新增 `LOOPSPEC_RAVEN_ORDINARY_K_EXTRA_WIDTHS`，只补捕获已有普通 recurrent 角色图支持的显式宽度。不填充行、不缩短 K，也不把不同循环角色的 KV 混用。第一轮只补 17；第二轮按缺图直方图补 `17,18,19,20,21,23,25,26,27,28,31,32`，不是无选择扩大到所有宽度。

成本门控增加逐宽度缺图计数和逐 `normal/tree/prefix` 成本缺失计数，诊断采样上限从 16 提至 64。诊断仍独立执行、恢复同一输入的 hidden/KV/映射，不计入吞吐。表的模型、S/K、设备及数值环境必须匹配。未知成本继续沿用原树策略。

第二轮还分离原 `row_share` 判据与显式 `LOOPSPEC_RAVEN_TREE_COST_REWARD=wavefront`。前者按 K/S 折算行工作；后者用最终确实复用的非根输入估计可以省去的普通出生机会，不再按流水线级数折损一次潜在提交收益。两者都只是准入启发式，不是测得的端到端净省周期，不是接受 token 的条件。不同收益估计必须做同卡吞吐对照，不能只依据局部验证时延选配置。

补普通 K 图不等于补所有联合图：主普通行超过当前联合图的 normal 宽度上限时，仍需要独立树路径的成本标定。不能把普通图覆盖称为所有树执行路径的成本覆盖。

### 已计算 q1 状态的受限复用

新增 `LOOPSPEC_OURO_Q1_STATE_PER_TREE` 和 `LOOPSPEC_RAVEN_Q1_STATE_PER_TREE`。在 `SCOPE=tree_heads` 下，只缓存已选主路径旁实际计算过的首次分歧头；按浅层、已有候选排名排序，实验每树最多 1 个，容量 4。不缓存未算出的 bonus 输入，不扩大树预算，不将后缀 logits 命中当作 hidden/KV 命中。

消费仍检查完整 context、绝对 index/position、q1 读边界、各角色父前缀及 KV 游标；已有流水线进度不被覆盖。缓存只替代真正重复的 q1，后续完整循环和 FINAL 不变。`store` 是保留相同缓存开销但不跳过计算的控制。

复查修正了 Raven 调用处缺少 `selected_nodes=path.node_indices` 的问题：否则 `tree_heads` 不知道哪个父级属于已选主路径，无法产生普通修复头缓存；`tree_offpath` 也无法正确排除主路径。Ouro 原调用已经传递此信息。第一版 Raven heads 消融因此只作接线诊断，不能作为有效复用结论。

## 第一轮分离结果

结果在 [第一轮目录](/data/mazy/ECHO_loopspec/LOOPSPEC/results/model_bottlenecks_20261006_v1)。Huginn 为 GPU 0、正常 EOS、4 提示、cap 256、1 轮，全部完整 ID 相同；首尾控制分别 24.27 和 24.58 tok/s。

| Huginn arm | tok/s | 周期 | 实际 core 行迭代 | 修复出生 | 修复最终使用 |
|---|---:|---:|---:|---:|---:|
| 原融合 | 24.27 | 844 | 59,240 | 1,049 | 63 |
| 前沿窗口 2 | 24.10 | 860 | 57,464 | 755 | 41 |
| 存活门槛 0.05 | 24.26 | 857 | 56,384 | 661 | 48 |
| 两者结合 | 24.16 | 869 | 54,720 | 455 | 33 |

联合门控减少 7.6% 行工作，但没有吞吐收益。它不仅拦低收益修复，也损失能提前完成的正确修复。不能以出生数下降作为成功。第二轮改测活跃批宽准入。

OLMo 第一轮新表覆盖 35 个单元和 128/256/512/1024 前缀上界；生产测量为 GPU 1、cap 512、2 轮，主子集为提示 0/1/3，排除提示 2 的基线复读。全部 8 请求 ID 与 LoopSpec 相同。

| OLMo arm | 主子集 tok/s | 主子集周期 | 实际 core 行迭代 |
|---|---:|---:|---:|
| 原融合并补 17 行 K 图 | 111.95 | 868 | 47,712 |
| 上述配置加原成本判据 | 111.11 | 914 | 46,504 |
| 首尾控制的末次 | 112.58 | 868 | 47,712 |

成本未知降到 0，但主子集仍有 50 次普通根宽度不支持，具体宽度已记录。门控检查 334 次、跳过 110 次；它更完整地执行了判据，却过度削减能改善提交等待的树。第二轮分离 K 图覆盖与波前收益判据。

Thinking 为 GPU 2/8、4 提示、cap 512、1 轮。祖先门控使 1.4B 每树最终非根输入从 0.866 增到 0.954、祖先损失从 34.5% 降到 23.7%，但吞吐从 163.60 降到 155.91；仅 2/4 请求与融合控制 ID 相同。受限 heads 缓存为 154.74，仅复用 10 个节点、最终使用 7 个，不能弥补缓存和读回成本。2.6B 祖先门控为 96.43，相对控制 97.25 也无收益；heads 缓存虽省 8 周期，速度仍为 97.09。均不提升为默认。

基础 Ouro heads 缓存分别为 170.17 对控制 174.53、101.53 对控制 102.58；两者只有 3/4 请求 ID 完全相同。2.6B 行数下降不等于同输出吞吐提升。第二轮使用直接停车；继续保留原最佳树预算。

## 第二轮与是否升为默认

结果在 [第二轮目录](/data/mazy/ECHO_loopspec/LOOPSPEC/results/model_bottlenecks_20261006_v2)。Huginn、Llama、Tiny 为 cap 256、4 提示、1 轮；两基础 Ouro、两 Thinking 为 cap 512、4 提示、1 轮。首尾两个控制使用同一配置、相同完整输出；下表控制速度为两次控制的总 token／总时间，不取最快值。所有请求正常 EOS、完整目标循环，没有压缩目标模型计算深度。

| 模型与第二轮候选 | 首尾控制合并 tok/s | 候选 tok/s | 周期：单次控制 → 候选 | 实际 core 行迭代：控制 → 候选 | 与融合控制完整 ID 相同 |
|---|---:|---:|---:|---:|---:|
| Huginn：活跃行上限 8 | 24.34 | 24.39 | 844 → 851 | 59,240 → 57,448 | 4/4 |
| Huginn：活跃行上限 12 | 24.34 | 24.33 | 844 → 844 | 59,240 → 58,968 | 4/4 |
| Thinking 1.4B：直接后继停车 | 162.02 | 147.71 | 1,726 → 1,849 | 11,790 → 11,185 | 1/4 |
| Thinking 2.6B：直接后继停车 | 96.79 | 96.19 | 1,767 → 1,784 | 11,266 → 10,767 | 3/4 |
| Ouro 1.4B：直接后继停车 | 170.32 | 167.93 | 882 → 904 | 6,757 → 6,524 | 2/4 |
| Ouro 2.6B：直接后继停车 | 100.24 | 102.85 | 684 → 680 | 4,382 → 4,217 | 2/4 |
| Raven-Llama：受限 heads 复用 | 96.27 | 96.23 | 505 → 505 | 34,952 → 34,952 | 4/4 |
| TinyLlama：受限 heads 复用 | 88.83 | 88.30 | 608 → 608 | 43,848 → 43,848 | 4/4 |

表中 ID 不同的 arm 只用来定位工作与调度变化，不能当作同输出加速。基础 Ouro 2.6B 的原始汇总看似较快，但仅 2/4 请求 ID 相同；只在相同 ID 请求上成对比较，候选／首个控制为 0.975×，不是可以推广的吞吐改善。Thinking 直接停车在相同 ID 请求上也没有收益（1.4B 为 0.981×，2.6B 为 0.993×）。数值路径随实际批宽改变的漂移必须独立标记，不能用 CPU 脚本的数学一致性测试替代 GPU 输出一致性。

Huginn 上限 8 仍保留 780 个修复出生、52 个最终使用；上限 12 保留 1,010 个出生、61 个最终使用（原控制为 1,049／63）。上限 8 并非彻底关闭修复，但多等 7 个周期；速度位于首尾控制 24.24–24.44 的波动范围内。上限 12 只少算 272 行，暂时没有稳定收益。

Thinking 1.4B 的直接停车账本包含 1,148 个被暂停的行事件，其中 911 个最终对应 q1 拒绝、168 个对应 q1 最终选中、69 个因祖先失效被剪。这些是行事件而非独立父级，也不是一个概率估计：正确 q1 后继仍被暂停，是节省行工作却增加关键提交等待的重要线索。第一轮祖先门控提高每树兑现率但减少有用发射；第二轮停车仍未改善首拒修复质量。没有将任何一个新门控升为默认。

修正 Raven heads 接线后，Llama 实际缓存 175 行、Tiny 缓存 250 行，但真正复用仍为 **0**。Llama 的 379 次查找全部完整上下文不匹配；Tiny 的 442 次查找中 441 次未命中、另 1 次被 q1 读边界检查拒绝。缓存已经有内容，仍缺匹配消费者；这次没有省掉任何 core 行。Tiny 的那个边界冲突不能通过放松正确性条件变成“命中”。`store` 控制的速度也在相近范围内，不能把冷启动／顺序波动归因于复用。

### OLMo 第二轮：覆盖缺口与判据分开看

GPU 1、context 2048、cap 512、2 轮。全部 8 请求 ID 与 LoopSpec 及融合控制相同；下表为基线复读筛查后的提示 0/1/3、6 请求、1,224 decode token，提示 2 的长周期重复输出不计吞吐结论。诊断表有 35 个成本单元，所有单元 live hidden/KV/映射恢复检查精确通过；诊断时间不混入生产时间。

| OLMo arm | 主子集 tok/s | 周期 | 实际 core 行迭代 |
|---|---:|---:|---:|
| LoopSpec（同算子） | 101.63 | 1,328 | 41,792 |
| 融合：普通 K 图上限 16 | 114.74 | 868 | 47,712 |
| 融合：补选择性 K 图 | 111.35 | 868 | 47,712 |
| 上述配置＋原行工作成本门控 | 110.94 | 914 | 46,504 |
| 上述配置＋波前收益门控 | 115.69 | 868 | 47,712 |
| 补图控制的末次复测 | 114.77 | 868 | 47,712 |

扩展图解决了原判据这轮主子集的缺图回退（第一轮 50 次 → 第二轮 0 次），但这 50 次变为成本未知：当前 cost probe 仅捕获已有联合图，normal 行超过 16 的独立树路径尚未标定。波前判据有 58 次成本未知，另有 2 次新宽度 22 的根 K 图不支持。**没有完成所有生产执行路径的成本覆盖**；未知继续放行，不靠错误套用较窄图的成本强行拒绝。

波前判据在主子集检查 262 次、跳过 0 次，保住了 460 个最终复用的非根输入；原判据检查 334 次、跳过 110 次，只有 414 个。前者修正了过度门控，却没有减少相对关闭门控的周期或实际 core 行。原判据少算 2.5% 行、周期多 5.3%，与其他模型的关键路径损失一致。

补图两个控制为 111.35／114.77 tok/s，合并为 113.04；波前 arm 的 115.69 仅比末次控制高 0.8%，且工作完全相同。这轮执行顺序没有交叉，不能宣称稳定提速。下一步是标定 normal > 16 的真实独立树路径，并用实际 FINAL 等待/批次提前量标定收益，而不是继续扩大捕获图或把最终复用节点数直接等同净省周期。

复测初次 OLMo 启动暴露了脚本把融合用大宽度传给 native LoopSpec 小角色池的问题，未产生性能数据。第二次用小适配器把仅 native 的扩展宽度置空，实际 env 已保存到各 arm 的 manifest；现在正式 `benchmark_model_bottlenecks.py` 已修正为相同语义，native 不申请融合专属宽度。该修正不是更改模型或缩短目标循环。

结论是 **保留已实现的诊断、显式开关和 Raven 接线修正，不改部署默认，也不覆盖长测最佳配置**。下一步应优先让修复准入预测关键路径提前量，Thinking 针对真正 FINAL 首拒的完整上下文修复头，而不是暂停所有 q2 冲突行；Llama／Tiny 则先找实际将出生的消费者再安装缓存。继续扩大树或无选择缓存更多行，都没有本轮数据支持。

后续的实际 FINAL 等待校准与同预算排序实验见 [关键 FINAL 收益准入](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/repair_final_gain_20261006.md)。它只筛选新额外修复，不撤销已有普通波前。

## 复测与输出

所有命令从 `/data/mazy/ECHO_loopspec/LOOPSPEC` 执行，使用新的结果目录及空闲卡，避开 6 卡。以下仅展示明确的候选，不建议在本轮完成前替换部署默认。

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY -u http_proxy -u https_proxy -u all_proxy \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/benchmark_model_bottlenecks.py \
--track huginn --model models/huginn-0125 --preset configs/raven_huginn_best.json \
--gpu 0 --root results/huginn_repair_width_new --cap 512 --rounds 2 \
--arms loopspec_kernels,fusion_reference,fusion_repair_tile8,fusion_repair_tile12,fusion_reference_repeat

.venv/bin/python scripts/benchmark_model_bottlenecks.py \
--track thinking --model models/Ouro-1.4B-Thinking --gpu 2 \
--root results/thinking_direct_park_new --cap 1024 --rounds 2 --ids 0,1,2,3 \
--arms fusion_reference,fusion_park_direct,fusion_reference_repeat

.venv/bin/python scripts/benchmark_model_bottlenecks.py \
--track llama --model models/Raven-Llama-3.2 --preset configs/raven_llama_repair_lean.json \
--context-length 2048 --gpu 4 --root results/llama_head_cache_new --cap 512 --rounds 2 \
--arms loopspec_kernels,fusion_reference,fusion_head_store,fusion_head_cache,fusion_reference_repeat

.venv/bin/python scripts/benchmark_model_bottlenecks.py \
--track olmo --model models/Recurrent-OLMo-2-0425-train-recurrence-32 \
--preset configs/raven_olmo_s32_k4.json --context-length 2048 --gpu 1 \
--root results/olmo_cost_cells_new --cap 512 --rounds 1 --cost-diagnostic

.venv/bin/python scripts/benchmark_model_bottlenecks.py \
--track olmo --model models/Recurrent-OLMo-2-0425-train-recurrence-32 \
--preset configs/raven_olmo_s32_k4.json --context-length 2048 --gpu 1 \
--root results/olmo_cost_eval_new --cap 512 --rounds 2 \
--cost-profile results/olmo_cost_cells_new/cost_probe/tree_cost.json \
--arms loopspec_kernels,fusion_k16,fusion_reference,fusion_cost_net,fusion_cost_wavefront,fusion_reference_repeat
```

`--track base` 对应两基础 Ouro；`--track tiny` 对应 TinyLlama，需换成 `raven_tinyllama_repair_lean.json`。Thinking 的两尺寸采用各自已测最佳 norm/QKV 开关；本轮 LoopSpec 对照也带相同算子，避免把通用算子收益算入树算法。

每个 arm 的 `*_outputs.txt` 保存可读正文，`*_outputs.json` 保存全部 ID、metrics 和停止原因，`manifest.json` 和 `source.tar.gz` 保存本次源码及配置。第一轮 Llama 因默认较大服务容量引起私有图 attention scratch OOM，在捕获阶段失败，没有用于性能统计；第二轮统一为 2048 并保留全部图。

直接查看本轮输出：[Huginn](/data/mazy/ECHO_loopspec/LOOPSPEC/results/model_bottlenecks_20261006_v2/huginn0/fusion_repair_tile8_outputs.txt)、[Thinking 1.4B](/data/mazy/ECHO_loopspec/LOOPSPEC/results/model_bottlenecks_20261006_v2/thinking2/fusion_park_direct_outputs.txt)、[Thinking 2.6B](/data/mazy/ECHO_loopspec/LOOPSPEC/results/model_bottlenecks_20261006_v2/thinking8/fusion_park_direct_outputs.txt)、[基础 Ouro 2.6B](/data/mazy/ECHO_loopspec/LOOPSPEC/results/model_bottlenecks_20261006_v2/base9/fusion_park_direct_outputs.txt)、[OLMo](/data/mazy/ECHO_loopspec/LOOPSPEC/results/model_bottlenecks_20261006_v2/olmo1_eval/fusion_cost_wavefront_outputs.txt)、[Llama](/data/mazy/ECHO_loopspec/LOOPSPEC/results/model_bottlenecks_20261006_v2/llama4/fusion_head_cache_outputs.txt)、[Tiny](/data/mazy/ECHO_loopspec/LOOPSPEC/results/model_bottlenecks_20261006_v2/tiny5/fusion_head_cache_outputs.txt)。这是有限提示的性能消融，不是完整答题质量测评；Llama 的算术续写出现问答重复，短 cap 的自动复读筛查没有排除所有这类现象，不能宣称这些提示代表无重复的真实聊天负载。

最终完整 CPU 回归为 2,926 项通过、437 项跳过、32 项子测试通过；本轮专项测试为 25 项通过。CPU 运行隐藏 CUDA，不把跳过的 GPU 测试称为通过。新增检查覆盖不同 S/K 的直接停车与最终输出、完整上下文缓存及租约、Raven 调用接线、选择性 K 图宽、native 小角色池隔离和两种成本收益估计。
