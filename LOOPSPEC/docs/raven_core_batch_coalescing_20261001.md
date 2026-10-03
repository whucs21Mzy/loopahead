# Raven：减少真实 core 批次，而非只减少 graph replay

> 历史实验注意：下列吞吐来自模型结构修正前的实现，部分还使用了后来
> 发现算术不稳定的GPU6。保留作调度组件探索记录，不作为正确Raven的
> 有效速度/正确性证据。修正结构后在GPU8重验组件见
> [复用报告](raven_reused_components_20261002.md)。

两条独立消融，均默认关闭。不改变 SGLang 原生 DECODE 的模型/attention
实现，不跳过任何 core 级数，不把 q1 接受当作最终提交。

## 1. Readout 有界的宽普通推进（反例）

`ORDINARY_COALESCED_PASSES=2/4`：先执行完整普通 K 步批次；若已由实际
父级 final 确认的根尚未到 readout，再把其它有真实 hidden、父级 role KV
就绪的行一起推进。到 q1/q2/final 的行暂停，统一用各自最后写入的 hidden
做正常 post 和读回；pipeline 仍按父级最终预测有序提交/拒绝。

每次额外批次使用同一原生单步图，可混合不同阶段，但不使用具有已知数值
差异的多步图。外部父 KV 必须长度/pending 都匹配；同批同阶段父子必须
满足 q1 token/index/完整 context；移除未就绪父级后递归筛掉依赖后代。
最少行数默认16；无真实确认根、根已到 readout、父级 KV 不全或行数不足
就停止。只修改**实际执行过**的 lane stage，读回边界不越过。

GPU6，S32/K1，树16节点/深度6/门槛2，mixed首两提示，各长度一轮：
`results/raven_core_coalesced_smoke_gpu6_20261001/comparison.json`。

| 256 token，两请求合计 | 原宽波前 | 宽推进2 | 宽推进4 |
|---|---:|---:|---:|
| decode tok/s | 116.62 | 111.01 | 112.31 |
| 逻辑流水线周期 | 239 | 205 | 187 |
| 实际 core 模型批次 | 239 | 406 | 453 |
| core 计算行 | 16660 | 17390 | 16975 |
| 已确认根实际等待周期 | 175 | 141 | 123 |

这几组未使用融合图，因此 `ordinary_core_graph_launches` 就是实际 core
模型批次数，而不是有多个内部 forward 的 graph replay 数。8组候选请求
完整 ID 一致，但只有两个重复性很高的提示，不是通用正确性证明。

宽推进确实减少了提交等待/逻辑周期，并比之前1～6行的独立补算更便宜；
但仍没减少相对原宽波前的真实模型批次。额外批次平均只有约41～49行，
而它们把之后普通批次的行取走，降低了总体每批摊销。64长度推进4单次略快，
256长度没有收益；不能据此设为默认或称为吞吐优化成功。

## 2. 一次出生完整已缓存 q1 链

已有出生预算默认6。较长的已验证缓存链会在后续多个逻辑周期出生，形成
不同 stage 的小组（普通 cached-q1 消费也可能先取一个节点，不能简单把
每组固定视为6行）。`CAUSAL_BIRTHS=full` 仅将
当前已有的 `PrefetchedQ1Node` 缓存全部接入同阶段普通波前，不增加新的
草稿节点/目标执行路径、不增加任何额外 core pass。

仍执行每个 lane 的全部后续 core 迭代与 q2/final readout；同阶段链用已有
因果 KV 映射。父级 final 错误时照常剪除后代，不预授权整链。出生受
普通 live-row 容量、保留余量、请求输出长度、待处理目标块和已有后继约束。
缓存 q1 overlay 仍按准确 context 逐个继承；没有改变自动机更新政策。

预算取当前缓存长度，故不硬编码 Raven32、Ouro4、树深14或步长1。
新增统计：缓存出生组数、因预算/容量延期的缓存行、单次最大出生宽度。
`deferred_cached_birth_rows` 是每次调用的剩余缓存计数，可能重复统计同一行，
不是独立 token 数。与短链相比需用**同深度、同节点预算**的出生消融隔离效果。

## 复现

```sh
env LOOPSPEC_RAVEN_CAUSAL_BLOCK_ARMS='off long6 longfull' \
  LOOPSPEC_RAVEN_ORDINARY_K_PROBE=0 \
  sh scripts/run_raven_causal_block_policy_ab.sh 6 results/full_birth_new 2 '64 256 512' 2
```

off：深度6、出生6；long6：深度14、出生6；longfull：深度14、完整链出生。
三者同为16节点、门槛2、q1局部top4、history8、S32/K1、q2在16轮、
ignore_eos、seed0，均不执行独立块或补算、多步图、私有波前。
最终 ID 比较是这些请求的观察，不等价于逐层 hidden/KV 逐位一致。

## 完整链出生的重复对照

`results/raven_core_full_birth_gpu6_20261001/comparison.json`，上述配置、
两提示×两轮，每种长度四请求；24组候选完整输出 ID 与基线一致。

| 512 token，四请求合计 | 深度6/出生6 | 深度14/出生6 | 深度14/完整链 |
|---|---:|---:|---:|
| decode tok/s | 118.65 | 124.98 | 125.52 |
| 真实 core 批次/流水线周期 | 734 | 790 | 719 |
| core 计算行 | 67892 | 67597 | 66607 |
| q1树调用 | 326 | 218 | 222 |
| q1树接受节点（含各树根） | 1882 | 1894 | 1882 |
| 延期缓存行计数 | 4 | 416 | 24 |
| 单次最大缓存出生宽度 | 5 | 6 | 8 |

同深度消融把真实 core 批次790→719，减少8.99%，core计算行减少1.46%；
吞吐仅提升0.44%，**不能宣称已经稳定提速**。相对深度6原基线，吞吐观察
提升5.79%、core批次减少2.04%，但混入树深变化，不全归因于出生合并。

较短长度并非一致获益：256 token 的同深度出生6/完整链为111.45/105.43
tok/s，批次558/541；64 token为57.60/58.92 tok/s，批次375/367。
排程改善没有自动转化为吞吐改善；Raven早期随机hidden、树就绪及宽度相关
数值路径仍可能改变草稿/周期，两轮不足以证明跨提示泛化。

深度14并不保证实际接受14：本轮最大一次缓存出生8，q1树平均接受约8.5。
后续单独消融主链优先分配（已有 `REBALANCE16=1`、备选预留2节点），
固定16节点图和完整链出生，检查是否能够进一步把实际core工作摊到宽批次。
它与出生政策属于不同因素，结果应分开报告。

## 主链优先 + 完整链出生

`results/raven_core_spine_full_gpu6_20261001/comparison.json`，GPU6，两提示
两轮512-token请求，8组候选与基线完整 ID 一致。没有补算、多步图或独立块。

| 四请求合计 | 原深度6/出生6 | 深度14/完整链 | 主链优先14/完整链 |
|---|---:|---:|---:|
| decode tok/s | 117.58 | 123.66 | 127.94 |
| 真实core批次 | 734 | 734 | 704 |
| core计算行 | 67712 | 67446 | 66588 |
| q1树调用 | 326 | 222 | 151 |
| q1树节点总数 | 5134 | 3470 | 2280 |
| q1树平均接受长度（含根） | 5.77 | 8.48 | 12.47 |
| 单次最大缓存出生宽度 | 5 | 8 | 13 |

相对原基线观察吞吐提升8.80%，core批次减少4.09%；相对同深度完整链
观察吞吐提升3.46%，core批次减少4.09%。树计算也大幅减少，不能把所有
吞吐收益归因于core批次。配置是已有主链优先分配配合完整缓存出生，
不是新的attention kernel或省略循环。

周期差也可能受早期纠错/树就绪影响，因此新增**实际有序提交**的64/128/
256/512-token里程碑，保存当时的周期与core replay累计数。关闭多步图的
本轮测试中，replay等于模型core批次；开启多步图时二者不能混用。
两轮重复不足以证明稳态或跨任务提速，继续分离生成后半段的批次。

```text
LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE=1
LOOPSPEC_RAVEN_ORDINARY_CAUSAL_START=always
LOOPSPEC_RAVEN_ORDINARY_CAUSAL_BIRTHS=full
LOOPSPEC_Q1_TREE_REBALANCE16=1
LOOPSPEC_Q1_TREE_SPINE_RESERVE=2
LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=0
LOOPSPEC_RAVEN_ORDINARY_COALESCED_PASSES=0
```

需同时配置q1树16节点、深度14、门槛2，保留原生普通波前，关闭独立块。
这些是实验显式配置；全局默认尚未更改。

## 提交里程碑揭示容量限制

`results/raven_core_steady_full_gpu6_20261001/comparison.json`，两提示×两轮。
候选4请求完整ID一致，原基线116.00、主链优先完整链123.97 tok/s。

| 四请求合计的实际core批次 | 原深度6/出生6 | 主链优先14/完整链 |
|---|---:|---:|
| 已提交64 token | 386 | 348 |
| 已提交128 token | 430 | 368 |
| 已提交256 token | 538 | 484 |
| 已提交512 token | 734 | 704 |
| 256→512 增量 | 196 | 220 |

**总批次减少不等于稳态批次减少**：后半段候选每条需55批，原方案49批。
容量168是普通q1/q2出生递推的sum，不是为一次缓存出生13节点设计的容量。
后续缓存出生仍会被容量/保留余量拆开，令链长度提升难以转化为持续吞吐。
仅凭这些计数不能证明全部根因，下一步隔离容量做A/B。

新增可选 `PipelineSchedule.live_row_capacity`：默认None，保持原生出生上界；
显式值只能增加容量，不改 S/K/X、branch_width、readout或最终提交规则。
`LOOPSPEC_RAVEN_ORDINARY_CAUSAL_ROWS` 同时扩展普通pre/core/post图、
state-bank及足够覆盖所有角色和延迟retention的物理request/KV映射行。
不能只抬逻辑lane上限而沿用较小图/物理池。默认0，不改变原配置；
非causal-wide模式下显式启用会报错。

```sh
env LOOPSPEC_RAVEN_CAUSAL_BLOCK_ARMS='spinefull spinewide' \
  LOOPSPEC_RAVEN_CAUSAL_BLOCK_REFERENCE=spinefull \
  sh scripts/run_raven_causal_block_policy_ab.sh 6 results/capacity_new 2 '512' 2
```

两臂同主链优先16节点/深度14/完整缓存出生，仅普通波前容量168/336不同。
扩宽可能增加图捕获时间、显存和单次forward成本，不能预设一定提速；
仍核对完整ID、总core批次、分段批次、总rows及decode tok/s。

## 容量 A/B 结果：批次确实减少，吞吐却下降

`results/raven_core_capacity_gpu6_20261001/comparison.json`：两提示×两轮，
每请求512 token，固定树16节点/深度14/主链优先/备选预留2/完整出生。
候选4请求全部完整长度、完整ID与168行臂一致。

| 四请求合计 | 168行 | 336行 |
|---|---:|---:|
| decode tok/s | 126.82 | 98.39 |
| 真实core模型批次 | 734 | 557 |
| core计算行 | 67182 | 68198 |
| 256→512 token的增量core批次 | 220 | 108 |
| q1树调用 | 150 | 146 |

总模型批次减少24.11%，后半段批次减少50.91%，不是只减少graph replay，
也不只是早期纠错改变：同一请求内的提交里程碑验证了后半段效果。
但吞吐下降22.42%，总core行增加1.51%，decode时间16.12→20.77秒。
确已把更多真实core行合到普通批次，**尚未得到性能上划算的批宽**。
不能继续把“减少周期”当作“提速”的替代指标，也不能把变慢无证据归因于
某个GEMM/attention算子；下一步需同实际行宽的GPU耗时归因或较温和的容量消融。

资源约束也必须报告：336行图捕获约77秒、占用约4.86GB。此轮
`mem_fraction_static=0.55` 下SGLang把请求行池从请求的24228下调到19358。
上述512-token请求未耗尽池，但**不能宣称最坏情况下拥有完整的保守资源上界**，
更不能外推到3k或大量纠错分枝。扩大图不等于扩大物理KV token池；实际
pool尺寸、token预算和剩余显存仍由SGLang决定，耗尽时应由现有分配校验报错，
不能放宽KV正确性检查。更大的上下文需要另行评估资源并测试。

本轮342项CPU测试通过、13项显式GPU/可选测试跳过，另有20项子测试通过。
覆核不同S/K的出生、精确父级KV、readout冻结、最终拒绝剪枝、图/池配置和
提交里程碑。所有新预算/容量开关保持可选，默认不启用额外补算或336行容量。
