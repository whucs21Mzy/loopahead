# Raven 普通宽波前的 q2 分歧暂缓消融

## 目的及边界

本轮承接 POST 合批后的配置：正确 Huginn/Raven、S32/K8、8 节点/depth6、
q1 更新、普通因果宽波前和共享 core/K/POST 图。此处不引入独立目标块、
私有追赶批次、提前提交或近似省略模型迭代。实验要回答的问题是：
**已观察到父 q2 与 q1 分歧后，是否值得暂缓更深的 q1 后代，减少最终
被剪分枝消耗的普通 core 行？**

这不是消除 q2 纠正根回填等待的直接实现。既有数据中的 q2 选择和
final 新生根空档不能靠重排现有结果列表消失；没有算过的 core 状态
不能当成已完成状态使用。本方案主要控制低可靠分枝上的计算投入，
代价可能是父 final 最后仍选择 q1 时损失深层波前的提前量。

## 实现

新增 `sglang_recurrent/loopspec/ordinary_conflict.py`，只处理 CPU 元数据。
在 `pipeline.py` 原因果就绪筛选之后，将新暂缓行移入 `held`；行的
token、stage、hidden/state slot、KV cursor 及祖先所有权均不改变。

开关默认关闭：

| 设置 | 意义 |
|---|---|
| `LOOPSPEC_RAVEN_CONFLICT_PARK=off` | 原波前 |
| `...=shadow` | 只计算机会与最终结算，不改变 runnable 行 |
| `...=park_deep` | 真正暂缓目标行及其依赖闭包 |
| `LOOPSPEC_RAVEN_CONFLICT_HOLD=early` | 父级进入 final 的周期之前恢复 |
| `...=until_final` | 连父级 final 所在周期也暂缓，随后按最终选择恢复或剪枝 |

准入必须同时满足：

1. 父级 q2 已实际读回，`stage > second_stage`，且父级尚未完成 final；
   `second_token`、`first_token` 均存在且不同。
2. 父级本来因果就绪；不把已经暂停或缺依赖的行当成可节省工作。
3. 候选处于该父级 q1 子分枝内，距离父级至少两条完整逻辑边。
   每条边核对 parent、连续 index 和完整 context。直接 q1/q2 子节点
   不是该父级的策略目标。
4. 候选已通过 q1 且还有真实普通 core 工作；尚未消费的 q1 cache
   不虚记成重复执行的 core。
5. 若暂缓生产者会使同阶段后代缺少 KV，就一起暂缓这些依赖行；
   已可读取更早角色 KV 的低阶段后代可以继续。至少最高祖先持续推进。

对任意合法 S/K，`early` 在 `parent.stage + K >= S` 时不再暂缓。
S32/K8 的常见情况是父 stage16 时暂缓一轮，stage24 的 final 周期恢复。
`until_final` 可能连续暂缓两轮。它们都不把 q2 预测当成最终拒绝许可。

逻辑祖先与物理 KV 祖先必须区分：最终剪枝后 `parents[selected_root]`
变为 None，但 `lane.parent_branch` 仍保留已提交父级的物理关系。实现
允许这种已不在当前 frontier 的根边界；不允许非根分枝偷偷改父级，
也不允许用逻辑 None 隐藏仍在活跃 frontier 内的父级。

无已观察 q2 分歧的周期走快速排除路径，不进行完整上下文祖先遍历。
有分歧时仍做完整身份与依赖检查。没有 Tensor 访问、新 CUDA 同步或
模型调用。当前集成限制为 greedy、始终开启的 Raven 因果宽波前，
不与旧目标块、双周期读回或私有阶梯混用。

## 必须正确解释的账本

`ordinary_conflict_*` 中的计数是**行-周期事件**，不是唯一 token 数。
同一行暂停两轮会记两次；core 行数再乘真实 K。

| 指标 | 可得出的结论 | 不能得出的结论 |
|---|---|---|
| `would_hold_rows/core_rows` | 该策略考虑暂缓的机会工作量 | 已节省的模型工作 |
| `held_rows/core_rows` | 实际没有在这些周期执行的工作 | 永久避免的工作；它可能稍后补做 |
| `settled_q1_rejected_*` | 父级有序 final 放弃这条 q1 分枝 | 全局净 core 减少等于该数 |
| `settled_q1_selected_*` | 父级 final 仍选 q1，暂缓可能损失提前量 | 每个深层 token 都最终接受 |
| `settled_ancestor_pruned_*` | 更早有序 final 已否定该触发父级的完整前缀 | 触发父级自己已经获得 final 结果 |
| `censored_*` | EOS/退出/无有序结算的剪枝等未决事件 | 成功避免计算或模型拒绝 |

只有 `record_committed_final()` 的有序最终提交调用 `settle()`。
推测分枝上已经算出但未提交的 final 不能提前结算。`retain()` 和
`close()` 使未决 receipt 有界；容量逐出单独计数，不算成功。

行事件应闭合为：

```text
would_hold_rows = q1_selected + q1_rejected + ancestor_pruned
                + censored + capacity_evicted + pending_rows
```

最终收益必须比较完整输出匹配后的 **总实际 recurrent_rows、真实 core
model_batches、pipeline_cycles、额外有序非根提交和 decode tok/s**。
不能只报告暂停了多少 core 行。在 `early` 中，部分后来被拒绝的行
可能已在父级 final 周期恢复执行；这尤其说明“暂缓”不等于“避免”。

## 已执行 CPU 验证

`tests/test_ordinary_conflict.py` 与 `tests/test_conflict_pipeline.py` 合计
**67 passed**。包括不同 S/K、完整身份、缺依赖闭包、已有暂停行不重复
计数、逻辑根剪枝、q2/final 不一致后的恢复、receipt 结算与有界清理。

脚本化 pipeline 测试既有普通出生，也有完整 q1 cache 的同阶段批量
出生；后者在 S32/K8 下确实产生非零暂缓行，并覆盖父 final 选 q1 与
拒绝 q1 两种结果。三种调度模式、三种 S/K 的 65-token 输出完全一致，
每条未缓存 core 角色不重复执行；shadow 的周期与 core 工作也不变。
这些 CPU 测试不代替实际模型输出/KV 数值检查，也不证明提速。

## GPU 测试结果：减少行数，尚未减少等待周期

活动目录：`results/core_wait_parking_gpu8_20261002_v2`。
source strict digest：
`8845fc58141d31f5b3fea554d47e73b320a85b1493eaf5839435a789750c9e54`。
8 卡、原提示 ID2/3/6、cap384、官方聊天模板、正常 EOS、一轮；已逐臂
核对完整输出 ID、停止条件及冻结源码。初始化仍采用按位置 seed0 的
对照模式，不能将此包装成原始 HF 准确率测评。

### 完整性与正确性核对

目录内 8 个 arm 均完成，退出码均为 0，`source_integrity=true`。
独立逐条读取原始 `requests.json`，全部 24 条请求的输入 token IDs、
完整输出 IDs 和停止原因均与本轮 LoopSpec 对照一致。三题分别输出
88、176、343 token，均为自然 EOS；扣除每题的 prefill 首 token 后，
吞吐统计分母为 **604 个 decode token**。吞吐用总 decode token 除以
总 decode 时间，不是逐题 tok/s 的算术平均。

parking/shadow 的 `invalid_identity_rows`、未结算、截尾及容量逐出
事件均为 0。没有日志 Traceback/CUDA error 或非零数值误差指标；但
本轮计时臂的 hidden/KV/POST 诊断均未开启，`*_checks=0`，故不能把
零误差字段解释为新增的逐层 KV 数值证明。`covered_q1_mismatched`
四种融合模式都是 27，表示 q1 草稿被 final 正常纠正，不是最终输出
与参考不一致。答题质量也不能由 ID 一致性替代：购屋题各模式都沿用
基线的 $65,000 错答，而正确答案应为 $70,000。

### 配对工作量与吞吐

以下 parking 臂保留原 core kernels，未混入同目录的 RMS/adapter
内核消融；`fusion_previous` 是关闭本策略的当前融合配置。

| 模式 | decode tok/s | 总周期 | 普通 core 行-迭代 | core 模型批次 | core 图发射 | 树目标行 | 额外提交 token / 无提交周期 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原 LoopSpec | 19.121 | 706 | 23,008 | 5,648 | 5,648 | 0 | 0 / 102 |
| 融合 off | 22.571 | 568 | 21,160 | 4,528 | 650 | 1,513 | 138 / 102 |
| 融合 shadow（只观察） | 22.730† | 568 | 21,160 | 4,528 | 650 | 1,513 | 138 / 102 |
| 融合 early | 22.734 | 568 | 20,864 | 4,528 | 615 | 1,513 | 138 / 102 |
| 融合 until_final | 22.642 | 568 | 20,176 | 4,528 | 615 | 1,513 | 144 / 108 |

† shadow 的 `timing_eligible=false`，仅保留观测值作审计，不作为候选
性能配置。其周期、普通 core 工作及树目标工作与 off 完全相同。

early 相对 off 吞吐仅 **+0.723%**，until_final 仅 **+0.314%**。
这是一轮三题筛查，既没有反向顺序重复，也没有误差条；不能据此宣称
可靠提速，更不能将其解释为明显超过当前融合版的新收益。

`recurrent_rows` 确实分别下降 296（1.40%）和 984（4.65%），树侧
目标行则保持 1,513、树调用保持 190、q1 接受/复用行保持 372/371。
若加上树的 K=8 次 core 行-迭代，合计代理量是：

```text
off         21,160 + 1,513 × 8 = 33,264
early       20,864 + 1,513 × 8 = 32,968   (-0.89%)
until_final 20,176 + 1,513 × 8 = 32,280   (-2.96%)
```

这只是**有效行-迭代计数**，不是 FLOPs、实际 GEMM tile 工作或独占
GPU 时间。投影的分块、固定 tile 粒度，以及同一批次不变的模型权重
读取等，都可能使少几行不能按比例减少计算时间；本轮未做 tile 级
profiler，因此不声称证明了其中哪一项是主因。

真实 core 模型批次仍为 4,528，说明没有消掉整次 core 角色推进。
650→615 次图发射也不是少执行了 35 次模型：普通 K 图周期保持 378，
joint K 图周期从 176 增至 181，恰好多 5 轮用一次图替代 8 次发射，
`5 × (8−1) = 35`。它降低的是发射次数，不是 core 迭代次数。

### 为什么额外提交更多，周期仍完全不变

设 D 为 decode token 数，E 为超出每个提交周期首 token 的额外
有序提交数，G 为无提交周期，则逐请求及汇总均满足：

```text
总周期 = 有提交周期 + 无提交周期 = D − E + G
off / early: 604 − 138 + 102 = 568
until_final: 604 − 144 + 108 = 568
```

until_final 确实多兑现了 6 个额外成组 token，但同时多出 6 个无提交
周期，完全抵消。不能只看额外提交增加就声称缩短了等待。

| 提示 ID | decode token | off 周期 | early 周期 | until_final 周期 | off 额外提交 / 空档 | until_final 额外提交 / 空档 | off → early → until_final 普通 core 行 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2（鸡蛋） | 87 | 87 | 87 | 87 | 15 / 15 | 17 / 17 | 3,240 → 3,192 → 3,048 |
| 3（购屋） | 175 | 150 | 150 | 150 | 56 / 31 | 57 / 32 | 5,992 → 5,880 → 5,680 |
| 6（去重代码） | 342 | 331 | 331 | 331 | 67 / 56 | 70 / 59 | 11,928 → 11,792 → 11,448 |

这与“减少被拒绝分枝工作，但部分仍选 q1 的分枝损失提前量”的权衡
一致。不过目前是汇总账本，还不能把每个新增空档一一归因到某次
`q1_selected` receipt；若继续研究，需要父分枝/有序 final 的事件级
追踪，而不是从总数推断每一处阻塞原因。

### 暂缓事件如何结算

| 模式 | 候选行-周期 | 实际暂缓行 / core 行 | 最终父级拒绝 q1 | 最终父级仍选 q1 | 更早祖先剪除 |
|---|---:|---:|---:|---:|---:|
| shadow | 35 | 0 / 0 | 25 | 2 | 8 |
| early | 34 | 34 / 272 | 25 | 2 | 7 |
| until_final | 126 | 126 / 1,008 | 106 | 11 | 9 |

各行 receipt 均闭合，没有未决、截尾或逐出。shadow 与 early 的机会
数不是必须相等：实际停车改变后续活跃波前及观察机会。

这些是**暂缓**而非自动等于永久避免的 core 行。early 的 272 行事件
与实际净减少 296 行，until_final 的 1,008 行事件与实际净减少 984 行
均不一一相等；恢复执行、后续分枝存活和批次组成都会改变净工作量。
父 final 仍选 q1 的 2/11 个行-周期表明，不能用已观察 q2 分歧直接
授权提前剪掉深层 q1 分枝。

### 当前结论和后续顺序

**默认继续 `off`。** 这项低风险消融验证了可以在保持输出 ID 的前提
下减少普通行数，但没有降低周期或模型批次数，也没有得到超出单轮
波动范围的可信吞吐收益。early 可保留为后续重复测试候选，
until_final 不应仅凭更低行数或更多成组提交默认启用。

若继续推进，应先解决“本来正确的 q1 后代被暂缓后新增提交空档”，
用父级 final 事件定位，优先释放阻挡已提交路径的行；或者找到能
真正消除一次 core 批次的调度机会。只有净空档/总周期或实际未覆盖
GPU 时间下降后，才值得进一步扩大停车范围。

原始逐题输出与完整指标位于：

- `gpu8_raven_core_wait/screen/loopspec/native/requests.json`
- `gpu8_raven_core_wait/screen/fusion_previous/online8/requests.json`
- `gpu8_raven_core_wait/screen/fusion_conflict_shadow/online8/requests.json`
- `gpu8_raven_core_wait/screen/fusion_park_early/online8/requests.json`
- `gpu8_raven_core_wait/screen/fusion_park_final/online8/requests.json`

以上路径均相对本节开头的 v2 结果目录；汇总见该目录 `summary.json`。

v1 在启动基线期间修复了上述逻辑根判定，触发源码冻结检查；保留记录
但不纳入本次性能对照。该缺陷导致安全的机会漏计，不是已观察的输出
错误；v2 使用修正后的新源码归档。
