# Raven 块后同一 token 接续：父 final、KV 与波前欠进度

## 本轮结论

GPU 6、huginn-0125 的配对短测中，没有发现“块后继因某个父 final/KV
检查被错误 hold”的现象。首个后继和下一块根都能每周期运行，但自身 core
进度还浅。单独追赶首个后继，或者再追赶下一块根，只把等待移向更年轻的
波前；没有降低总周期，而且独立小批次导致吞吐下降。

因此本轮**未得到新的吞吐优化**。新增两个 catch-up 原型均默认关闭，保留
上一轮最优配置。不要把局部等待降低写成整体加速，也不要放宽父级 final
或 role-KV 门控来追求周期指标。

## 新诊断

启用既有 `LOOPSPEC_Q1_BLOCK_LEDGER_DIR` 后，在每个块接续处分别追踪：

1. `first_successor`：块及有限尾链提交后的第一个未提交 lane。
2. `next_block_root`：保留波前中下一条带 q1 块的 lane。

严格记录 branch、输入 token、绝对预测 index、完整 context；正常 final 或
合成 tail final 都按相同输入 token/index/context 关闭记录。输入相同但前缀
不同不能算同一计算；分枝消失记 pruned，不拿另一条同 token 分枝冒充。

逐周期保存 stage、剩余周期、runnable、等深度祖先 hold、下周期所需 role
的 expected prefix、self/parent cursor 长度和 lazy-copy 来源。全部是 CPU
元数据，不读取 GPU tensor，不新增 CUDA 同步或修改模型计算。

注意 `TimelineCursor.seq_len` 描述已入队的 KV 写入。这里“prefix 可用”不代表
GPU kernel 已完成，也不是 GPU profiler 的事件等待统计。它能区分调度器
hold、缺失/短 KV 前缀和还没执行的 core 阶段，不能证明没有 GPU 资源争用。

`PipelineLane.index` 是零基输出/预测位置；该 lane 处理 completion[index-1]
作为输入。下面不把这个 index 混称为输入 token 的位置。

代码：`sglang_recurrent/loopspec/raven_refill.py`，结果在原逐块 ledger 的
`refill_targets` 中。可用以下纯 CPU 命令汇总：

```sh
.venv/bin/python scripts/summarize_raven_refill.py \
  results/raven_refill_dependency64_r2_gpu6_20260930/ledger \
  --min-output-tokens 64
```

## 固定设置

GPU 6；S=32、K=2，first=2、second=8；16 节点 q1 树、深度 6、breadth 4、
支持门槛 1；最终块上限 5、最小块长 5；在线 branch-local q1 top-k 更新。
有限尾链最多完成两条 lane，保留其年轻普通后继。CUDA graphs、既有尾链
双流重叠、bulk KV、late takeover、bonus 缓存配置保持相同。

为实际触发块，净周期门控显式关闭。这是机制诊断，不是默认部署配置。
mixed 前两个提示，各两轮，64-token ignore EOS，总计四次请求；各模式均
开启同样的 CPU ledger。脚本另有 warmup，汇总用 output>=64 排除它们。
这些提示尾部有重复输出，不是全量任务质量或长上下文性能结论。

## 基线：确切在哪里等待

16 个有效接续观测：

| 被追踪的计算 | 提交时 stage | 到 final 的周期 | 逐周期观测数 | scheduler hold | 缺失 next-role prefix |
| --- | ---: | ---: | ---: | ---: | ---: |
| 首个后继 | 18 | 全部 7 | 112 | 0 | 0 |
| 下一块根 | 16 | 全部 8 | 128 | 0 | 0 |

首个后继的父 lane 已由尾链 final 授权，core-18/19 前缀可直接从父角色游标
获取。它仍要执行 core-18..31 共 14 步，K=2 所以七次普通 forward。后一
块根还有 16 步，八次 forward。两者不是因为缺失角色 KV 而停在原地。

一个真实请求中：块根 index=26，在 cycle=41 接续 head index=33（输入
token=56，stage=18）；下一块根 index=34（输入 token=56，stage=16）。
head 在 cycle=48 final，下一块根在 cycle=49 final/提交块；随后另一个块
在 cycle=57。这是 8、8 的稳态块间隔。

## 实验一：只追赶首个后继

`LOOPSPEC_RAVEN_REFILL_CATCHUP_CYCLES=6`，默认 0。

在完整块和尾链通过后，只有父级 **final** 预测等于该后继输入，且绝对
index、完整 context、parent link 以及 role KV 都匹配，才把 head 私下推进
到 stage=30。新 KV 和 hidden/injected 在所有角色验证后安装；最终 core-30/31
及 post 仍由普通 DECODE 执行。没有使用 q1 预测授权子级提交。

只在最后一个中间 readout 之后推进，不跨 q1/q2，不跳过 final 周期。对任意
合法 S/K 使用 `min(stage + cycles*K, S-K)`，保持 K 对齐；不满足条件安全跳过。

16 次追赶全部成功：head 等待七周期变成一周期。但下一块根仍是 stage=16，
要八周期。因此总周期仍 292。extra 私有 core 行计算和发射各增 192，普通
core 行减少 192；总工作不变，小批次变多。

## 实验二：父 final 通过后再追赶下一块根

额外 `LOOPSPEC_RAVEN_REFILL_BLOCK_ROOT_CYCLES=6`，默认 0。

普通 head 完成 final 并选中后继时，如果该后继带 q1 块，则调用同一严格
partial publisher。使用刚得到的 **final** 预测，不使用 q1 top-1 解锁。
只有已过中间 readout 的 root 才可推进到 S-K。最终 readout 仍走普通图。

它确实把八个下一块根的等待从八周期降到两周期，但再下一块之后保留的
波前从 head stage=18/root stage=16 变成 head stage=6/root stage=4：分别
又需要 13/14 周期。该安全原型不会跨 q2 readout，因此这部分追赶跳过。

实际周期链条：

| 事件 | 基线 cycle | head + root 追赶 cycle |
| --- | ---: | ---: |
| index=26 块提交 | 41 | 41 |
| index=33 head final | 48 | 42 |
| index=34 下一块提交 | 49 | 43 |
| index=41 再下一个 head final | 56 | 56 |
| index=42 再下一块提交 | 57 | 57 |

于是块间隔是 **2+14=16**，对照 **8+8=16**。提前的是局部块，年轻波前的
core 工作没有一起完成，长期 token 释放间隔未缩短。这个反例定位到具体
index/输入/前缀，而不是比较不同 token 的平均 stage。

这里不主张这是所有可能结构的数学不可能性：原型保守地不跨中间 readout，
也没有因果批量前移整段年轻波前。它证明当前这两种单点追赶不够。

## 吞吐与实际工作

| 配置 | decode tok/s | 总周期 | 块调用 | 私有 core 行 | 私有 core 发射 | 普通 core 行 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 上一轮最优配置 + 依赖账本 | 39.54 | 292 | 20 | 792 | 392 | 6,940 |
| 只追赶 head | 33.86 | 292 | 20 | 984 | 584 | 6,748 |
| head + 下一块根追赶 | 30.94 | 292 | 20 | 1,560 | 776 | 6,172 |

三组普通+私有 core 行之和都是 **7,732**；q1 树调用均 26、树图行数均 416，
最终块完整接受节点均 100。各实验组四次输出 ID 均与基线逐 token 一致。
不把 core 行指标当作完整模型 FLOPs。

只追赶 head 吞吐降低约 14.4%，再追赶 root 降低约 21.7%。后者图发射接近
翻倍，且 catch-up 位于 parent final 之后的关键路径；没有证据支持将这两项
开启为优化默认值。追赶没有再对单独 KV 读回做改动。

## 代码状态与验证

- 新诊断只有开启 ledger 才储存逐周期记录；默认不写文件、不读取 CUDA 状态。
- 两个 catch-up 原型默认为 0；实验结束没有切换默认配置，也没有留服务器。
- 单 head private 执行支持 target_stage（原 tail 的默认仍是完整 S）。
- 新增 CPU 回归覆盖同 token/不同前缀、分枝剪除、stage-0 q1 cache、不同 S/K、
  中间 readout 边界、父 final 拒绝和完整角色校验先于所有权转移。
- GPU 一致性只证明本轮四个请求，不代替一般提示的逐层误差审计。
- 完整 CPU 回归为 **103 passed、11 skipped、7 subtests passed**；
  `py_compile` 与 `git diff --check` 通过。CUDA skip 不算通过。

结果：

- `results/raven_refill_dependency64_r2_gpu6_20260930/`
- `results/raven_refill_head_catchup64_r2_gpu6_20260930/`
- `results/raven_refill_root_catchup64_r2_gpu6_20260930/`

第一次 head 原型在脚本 run_config 新字段添加前启动；实际实验预算 6 可由
其 ledger 的 `refill_catchup.requested_cycles` 核对。没有事后改写 run_config。

## 下一步应该改什么

重点不是删除一个 hold/KV 检查，也不是继续把一条 lane 单独推进到 final。
要取得净周期收益，需要在块推进期间，**连带保持下一块根及更年轻波前的
core 进度**，并把 private 计算合入有足够宽度的因果批次。

比较稳妥的结构是保存一段私有、未发布的阶梯波前，按父级 final 逐个解锁
接续；下一块可复用这些私有中间 hidden/KV，而不是只拿单 head 的高 stage。
不能用未经最终验证的 q1 token 把整段私有 KV 提前压到 committed prefix。

这将需要为每个角色记录 private KV 的来源、覆盖阶段、父级授权和生命周期，
并处理 q2 readout/拒绝回退，不是放宽当前 partial gate 就能安全完成。本轮
尚未实现整段私有波前缓存或新的批量捕获图；因此不宣称已解决回填成本。
