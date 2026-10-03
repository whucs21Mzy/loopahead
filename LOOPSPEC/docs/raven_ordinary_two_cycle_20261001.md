# Raven：两个完整普通波前周期合并读回

## 实现与边界

新增默认关闭的 `LOOPSPEC_RAVEN_ORDINARY_TWO_CYCLE=1`。仅允许 greedy Raven
并行 q1 树、无块提交/私有推进/q2 树/同步数值诊断；默认普通路径不变。
这是普通 DECODE 的反馈窗口，不是另一套 TARGET_VERIFY，也没有新私有图、
hidden/KV 快照、额外 core 阶段或省略最终验证。S/K 从 schedule 读取。

```text
普通周期 c：   K 个普通 recurrent 图 → 普通 post → GPU argmax A
普通周期 c+1： K 个普通 recurrent 图 → 普通 post → GPU argmax B
读回：        cat(A,B) → 一次紧凑 D2H → 一次 CPU event wait
逻辑消费 c：  用 A 处理真实 q2 出生、父 final、剪枝及有序提交
逻辑消费 c+1：匹配已计算的存活行，用 B 处理真实 final/q2 并有序提交
```

普通图仍按原 stream 顺序执行，不把有 KV 依赖的两个周期说成并行。省的是
周期间强制 CPU 决策反馈，模型图数量/正常阶段间距没有改变。提交仍按原
pipeline 的逻辑周期和父 final 顺序授权；不会将第二周期结果提前当成第一
周期的提交依据。流式输出、EOS 与拒绝检查仍走原提交循环，而非无条件
一次追加两个 token。

提前执行条件刻意较窄：无 held lane；一个已有 q1 缓存的 stage-0 lane，
且其缓存 suffix 能确定下一普通周期的 q1 出生；完整 ancestry/token/index/
context/origin_stage 匹配、已有 state、无已知 q2 替代分枝/未知 q1 出生。
每条后继的祖先 stage 仍严格领先。树缓存不够、额外分枝或容量不足时回到
单周期。仍保留 q1 自动机更新和树重新发射的原时机。

普通 post 的 logits 缓冲可能被下一图重放，故保留独立 argmax 整数张量，
不能缓存 logits view。两个周期 CPU pinned staging 的 call-order slot 不重置，
防止前一上传未完成就覆写。普通 device graph 输入/scratch 由同流执行顺序
保护，不用于并发流。第二周期只提前推进已有 state 行；已缓存的 stage-0
子节点是逻辑 placeholder，不预先分配/提交实际分枝，其 q1 无需重算。

首次 q2 的真实结果可能新增未预计的替代子 lane：下一逻辑周期只对缺失行
执行原普通路径，不重算已推进的行。第二 final 的 q1/q2 接受判断延后到
第一次 CPU 消费更新真实 lane history 后。拒绝父 final 后丢弃未选中缓存行；
两周期 GPU 与紧凑读回已完成，才允许原 retention 释放对应状态。

复用必须匹配 branch/parent/index/token/stage/state/full context；缓存出生
额外检查实际缓存对象和 origin。实际 branch ID 可受 q2 出生顺序影响，不能
将 placeholder ID 当成真实 ID。存活行身份改变或意外被因果 hold 是 hard error，
不能默默重算已经推进的 KV 时间位置。最终 top-k 若开启也在正确逻辑周期发布。

## GPU6 mixed 两轮 A/B

模型 huginn-0125、S32/K2、q2 在第8次core后（第4批）读出，mixed 前两提示，各输出64/256，
两轮、greedy、ignore EOS。树16/depth6/breadth4/support1、history-span8、
门槛2。两 arm 依次启动，模型/投影/attention/树图/预算都相同。

| 每组4请求 | 单周期 | 双周期 | 变化 |
| --- | ---: | ---: | ---: |
| 64 tok/s | 52.733 | 52.857 | +0.23% |
| 64 决策读回次数 | 312 | 260 | -16.67% |
| 64 逻辑周期 | 312 | 312 | 不变 |
| 256 tok/s | 60.236 | 60.350 | +0.19% |
| 256 决策读回次数 | 1080 | 772 | -28.52% |
| 256 逻辑周期 | 1080 | 1080 | 不变 |

8对候选输出 ID 全一致且生成满长度。256组每 arm 普通 core30772、post2126，
树调用162、节点2510、q1接受934，全部不变；块调用和 TARGET_VERIFY core0。
双周期实际完成308窗口，复用4928行，无额外剩余行补算、无丢弃行。
64组52窗口。候选条件不满足时实际执行普通单周期，并非强行合并每两周期。

读回计数是 ordinary decision policy 的紧凑 D2H/event wait，排除prefill，
**不包含树选择读回、H2D staging 等全部同步**。逻辑 cycle 没有改口径。
提前执行的 core/post 都计入实际普通行数，若最终拒绝也不会从计算账本扣掉。
`readbacks_saved` 是发射窗口计数；EOS/拒绝时应以对照的实际读回差为准，
不能把每个投机窗口都认定为净节省一次基线调用。

256组累计 decision wait14.704→14.643秒，约-0.41%；同步后决策CPU处理
0.0211→0.0571秒。该计时不覆盖完整提交/调度。等待包含 GPU core/post/argmax/
copy，不是纯 D2H；减少 event wait 次数并未明显减少仍需完成的模型计算。
**没有证明显著 TPS 收益**，不能用同步次数下降替代性能结论。默认仍关闭。

GPU样本没有 q1 final 拒绝/q2 替代，不能据此宣称拒绝/EOS/复杂分枝已完成
端到端正确性验证。CPU测试覆盖 q2真实history、未预计子 lane补算、拒绝清理、
错位端点、identity/hold硬保护、原图K步发射、独立argmax以及S48/K3规划；
CPU测试不是这些模型情形的 GPU 证明。

## GSM8K四提示补测

使用现有本地 GSM8K arrow，前四提示，各64/256，一轮，其他设置保持相同。
启动时第一次因未传本地 arrow 而在 CLI 参数校验退出，尚未创建服务器；
补齐该参数后完成全部 A/B，未下载数据。

| 每组4请求 | 单周期 | 双周期 |
| --- | ---: | ---: |
| 64 tok/s | 51.798 | 52.101 |
| 64 决策读回次数 | 312 | 280 |
| 256 tok/s | 59.746 | 59.574 |
| 256 决策读回次数 | 1080 | 792 |

8对输出ID全相同、core/post/树预算与接受完全相同，无块/target计算。256组
30872普通core、2176post，288完整双周期窗口，逻辑周期仍1080。
256吞吐-0.29%，未复现有意义的性能增益；与mixed合计16对ID一致。

重要限制：四提示的输出都是重复 `Step`，也未产生 q2替代或final拒绝。
它们是另外一组调度/吞吐样本，不是GSM8K准确率实验，也未补足复杂拒绝
路径的GPU覆盖。当前短测无法外推到自然续写或完整benchmark。

目录：`results/raven_ordinary_two_cycle_gsm4_64_256_gpu6_20261001`，
同样保存原始requests/server log与comparison.json。两次服务均正常清理，
最后GPU6为0%/18MiB，无残留bench/server进程。
完整CPU回归203 passed、12 skipped、20 subtests passed；跳过项包含需要GPU
的检查，不能将其计为GPU验证通过。`git diff --check`和shell语法检查通过。

## 文件与复现

- `sglang_recurrent/loopspec/ordinary_two_cycle.py`：规划/发射/严格复用/清理。
- `decisions.py`：双批独立argmax、一次读回；原policy仍保留。
- `executor.py`、`pipeline.py`：队列接入、原提交顺序与安全边界。
- `tests/test_ordinary_two_cycle.py`：11项 CPU回归。
- `scripts/run_raven_ordinary_two_cycle_ab.sh`：自动清理服务器的A/B。
- `scripts/summarize_ordinary_two_cycle.py`：配对 IDs、实际图行/读回/TPS。

```sh
sh scripts/run_raven_ordinary_two_cycle_ab.sh 6 \
  results/raven_ordinary_two_cycle64_256_gpu6_20261001 2
python3 scripts/summarize_ordinary_two_cycle.py \
  results/raven_ordinary_two_cycle64_256_gpu6_20261001 \
  --output results/raven_ordinary_two_cycle64_256_gpu6_20261001/comparison.json
```

复测使用新目录，勿覆盖。结果中有预热请求，配对只统计 requests.json 的正式
请求。更多提示的拒绝/分枝核对单独记录，不与 mixed 吞吐混算。

额外参数依次为轮数、prompt-set、prompt-limit、本地gsm8k-arrow（后者可省略，
默认指向已有缓存路径）；例如使用新目录执行 `... 1 gsm8k20 4`。

下一步不应仅加大反馈窗口来声称减少逻辑周期。若此窗口 TPS 仍持平，优先
找能消除原 K 步中的图发射/staging成本、且不新增模型行数的改进；若要改变
同角色父子就绪关系，仍需专门实现真实因果 KV，不可删除 ancestor hold。
