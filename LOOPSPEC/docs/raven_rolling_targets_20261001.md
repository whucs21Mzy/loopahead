# Raven：滚动私有推进目标消融

## 结论

滚动目标确实减少了外层周期，但还没有提升实际吞吐，默认保持关闭。
它解除的是已提交父级留下的旧预算上限，不是删除真实的 final／KV 依赖。
用户确认的后续顺序保持：**滚动目标 → 关键根定向推进 → 连续块窗口 →
按依赖事件推进更多批次**。本轮只实现第一项。

## 实现与安全边界

`LOOPSPEC_RAVEN_PRIVATE_ROLLING_TARGETS=1`，要求已有 ASYNC_K；默认 0。

每个周期完成所有普通 final、块接受和拒绝剪枝后，pipeline 传入已提交
输出长度及完整 context。Lane 的 index 是其预测的输出 index；其输入
token 已经是最后一个提交 token，所以 context 必须等于完整提交 context，
不能再多拼一个 head token。只接受唯一、身份一致且已由原有逐角色 KV
校验 published 的私有队头。同一已确认队头只刷新一次预算；猜测分枝
减少、树通过或未发布子 lane 都不能引起目标滚动。

对已有目标、已有 state 的连续后继链，按最新 stage、S、K 和已有六周期
预算重新规划，目标只升不降。队头目标仍不超过 S-K；最终 core/readout
保持原路径。保留原来的最高-stage子链选择规则，不新增关键根优先策略。
不新增 lane、不提前消费 q1 缓存、不移动 hidden/KV、不等待 GPU、不提交
token，也不改变每周期一批及块窗口额外一批的额度。q2 替代容量不足时
缩小预算或延后重试；实际发射继续检查父级 stage、物理 KV 和 producer
event，并沿用原拒绝回收与首次消费等待。

新增 async metrics：rolling_replans、rolling_goal_rows、rolling_goal_stages、
rolling_capacity_deferred。CPU 计划附在有关块的 ledger 中：
`private_rolling_targets`，包括确认锚点、旧目标、新目标与周期。

## 同配置 A/B

GPU6，huginn-0125，S32/K2/q2第8批；mixed前两提示，每提示64及256 token，
greedy、ignore EOS，两轮，每长度四请求。树16/depth6/breadth4/support1，
history-span8，门槛2，块min/max5，bonus三项、late takeover、bulk KV、
stage0复用、ASYNC_K/ASYNC_Q2/ASYNC_SPLIT/FUSED_K/NO_COPY、块core编组、
block/role窗口及额外K开启。Q2_LATE_READ及ASYNC_TIMING关闭。
净周期门控两组均关闭，以实际触发块做机制消融，**不是默认部署最优配置**。
仅切换滚动目标；同一GPU依次运行off/on，非交错重复。

| 输出长度 | off总周期 | on总周期 | 周期变化 | off tok/s | on tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 64 | 268 | 256 | -4.48% | 41.87 | 40.62 |
| 256 | 844 | 768 | -9.00% | 41.61 | 37.19 |

全部8对正式请求 output IDs 完全一致，均生成指定长度。CPU全套154 passed、
12 skipped、20 subtests passed；新增10项覆盖滚动、关闭、stage0、上下文、
陈旧身份、q2容量、父级依赖和pipeline调用顺序，S32/K2、S24/K3、S8/K2。
真实模型GPU只覆盖本轮S32/K2短测。输出高度重复，q2替代出生均为0，不能
据此声称已覆盖长输出、多样分枝拒绝或所有Raven循环设置。

## 周期下降的直接证据

256-token的四请求、116块全部完整接受，宽度和块调用数没有改变。
112次下一块根等待：

| 路径 | 5周期 | 6周期 | 7周期 | 平均等待 |
| --- | ---: | ---: | ---: | ---: |
| off | 4 | 104 | 4 | 6.00 |
| on | 76 | 36 | 0 | 5.32 |

例如index50块后的下一块根index58：off cycle59提交块，之后根在周期
60..65开始时的stage为 `[16,20,24,26,28,30]`，等6周期。
on cycle57提交块，根在58..62开始时为 `[14,18,22,26,30]`，等5周期。
根的私有目标在cycle59、60、61，随着已确认锚点55→56→57→58，
实际由24→26→28→30。这是解除旧上限，不是只改变记录时间。

直接后继off为116次均等2周期；on为80次2周期、36次3周期。
on的部分块更早提交，接续lane仍在stage22，而不是旧路径较晚提交时的26；
因此相对块提交的等待可能变长，不等于接续状态被丢弃或回退到stage0。
应同时看绝对提交周期及下一块根节拍，不能只优化bonus单项等待。

## 为什么仍然降速

256-token四请求的工作归属：

| 计数 | off | on |
| --- | ---: | ---: |
| 普通 core 行 | 20196 | 17356 |
| 私有 core 行 | 8256 | 11096 |
| 块本体 core 行 | 2320 | 2320 |
| core 行合计 | 30772 | 30772 |
| 普通＋target post行合计 | 2126 | 2126 |
| 私有任务数 | 460 | 672 |
| 私有ring图发射数 | 788 | 1072 |
| q2首次CPU消费等待秒 | 1.231 | 2.536 |

`raven_block_target_core_rows` 已包含私有 core，不能再次加私有行重复计数。
总core/post行没有减少；更多工作转入较窄的私有批次，任务数增加46.1%，
q2等待增加，吞吐下降约10.6%。这说明减少外层周期不自动减少目标计算量
或关键路径时间；本轮没有GPU profiler，不能将降速唯一归因于SM争用。

下一步按既定顺序，优先只为下一块根及其必要祖先滚动/推进，减少不能
改变下次提交节拍的私有任务；暂不加深树、不加宽块、不添加第三批K。

## 复现与结果

在LOOPSPEC目录执行：

```sh
sh scripts/run_raven_rolling_targets_ab.sh 6 results/raven_rolling_targets64_256_gpu6_20261001 2
```

使用新的输出目录复测，避免覆盖已有记录。脚本自动结束它启动的服务器，
本轮结束后已在沙盒外确认GPU6恢复18 MiB/0%且无计算进程。
结果在`results/raven_rolling_targets64_256_gpu6_20261001/{off,on}/`，包含
run_config、requests、summary及逐块ledger。

实现：raven_staircase.py、executor.py、pipeline.py、server/metrics.py；
测试：tests/test_raven_rolling_targets.py；顺序记录：raven_cycle_optimization_plan.md。
