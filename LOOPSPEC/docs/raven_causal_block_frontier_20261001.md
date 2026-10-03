# Raven：允许块为何没有净收益，以及选择性发射原型

日期：2026-10-01。全部修改默认关闭，保留现有 legacy 路径。

## 结论与定位

普通因果宽波前已经能把同 stage 的 q1 接受链成组推进和最终提交。
再允许目标块，不等于它会提前完成下一条未提交波前：大部分树结果由普通
final 直接复用，剩余少数块即使提交多个 token，下一根仍有相同剩余循环。
旧的按 token 数估计收益不能直接套到一次提交多 token 的普通宽波前上。

独立 ledger 的 arithmetic 案例：根 index193 在周期112提交，块＋tail
覆盖 index193..199，但 index200 保留 stage27，还要5周期；下一根
index201仍要6周期。周期117提交200，118提交201..206，119提交207..212。
块改善了一段输出时间，却没有消除后续瓶颈。index359的块也保留了还需
5周期的后继。没有发现“没有继续执行完整循环却错误提前提交”的证据。

此外，旧实现仍为之后直接消费普通 final 的树链制作目标块 hidden 快照。
这些 GPU index_select、分配及描述符管理成本与目标块实际调用次数无关。
宽批次接近行数上限时存在少数波前空隙；本轮未证明行数容量就是所有空隙
的根因，也未修改容量或出生预算。

诊断数据：`results/raven_causal_block_ledger_gpu6_20261001/ledger/allowed/`。
ledger 单独运行；下述吞吐测试不启用 ledger/profiler。

## 改动一：按真实完成前沿发射，并提前省掉快照

`LOOPSPEC_RAVEN_CAUSAL_BLOCK_POLICY=frontier`，默认 `legacy`。
仅适用于 `ORDINARY_CAUSAL_WIDE=1`；不是 Ouro 或所有 Raven 设置的全局门控。

- 请求中部、满接受块加有界 tail 仍无法覆盖请求末端时，保留所有 q1
  普通缓存与自动机更新，仅不制作独立目标块快照。
- 对同批出生预算和保守行数上界能覆盖的链也避免重复快照。
- 末端仍保留机会：检查真实父分枝、token、index、完整 context、state、
  stage 和 q2 深度，按 `ceil((S-stage)/K)` 比较普通完成期限与块剩余等待。
  用验证耗时/普通周期 EMA 扣除成本；未校准时至少计一周期，不把验证当免费。
- 最终授权、所有原有角色 KV 检查、拒绝回退保持不变。即使旧净周期门控
  关闭，frontier 门控仍生效，不通过定期 probe 绕过。

这是保守吞吐策略，不是“中间块永远无用”的数学证明。提前更新、释放容量、
其他模型/出生预算或工作负载可能产生间接收益，应另做消融。

GPU6、huginn-0125、S32/K1、q2D16、树16/深度6、出生6、门槛2、
q1 top4 branch-local overlay、history8/history-chain、块5、merged tail2。
greedy/seed0/忽略EOS，两提示 arithmetic/technical，各两轮，同卡顺序运行。
每请求重新初始化自动机；没有跨请求积累。TPS为总 decode token / 总 decode 秒，
不包括加载、捕获或 prefill；首个 prefill 输出不计 decode token。

| 每组4请求 | 无块宽波前 off | 旧允许块 allowed | frontier |
|---|---:|---:|---:|
| 256-token tok/s | 102.094 | 100.300 | 106.786 |
| 512-token tok/s | 111.653 | 110.206 | 115.482 |
| 256 总周期 | 538 | 523 | 523 |
| 512 总周期 | 749 | 719 | 704 |
| 256 普通＋目标 core 行 | 35585 | 35458 | 35235 |
| 512 普通＋目标 core 行 | 68105 | 66902 | 66393 |
| 256 普通＋目标 core 发射 | 538 | 559 | 523 |
| 512 普通＋目标 core 发射 | 749 | 783 | 704 |
| 256 实际目标块调用 | 0 | 4 | 0 |
| 512 实际目标块调用 | 0 | 8 | 0 |
| 256 目标块快照行 | 0 | 700 | 0 |
| 512 目标块快照行 | 0 | 1540 | 0 |

frontier 相对旧允许块 +6.47%/+4.79%，相对无块 +4.60%/+3.43%。
候选共16/16对完整输出 ID 与 off 一致。但 frontier 本组实际目标块为0，
不能宣传为“块验证加速”；主要成果是避免费算。512 的15周期差还对应少一次
q1拒绝，不能把它归因于块门控减少等待。不同批次/潜在状态/浮点结果会改变
早期拒绝，最终相同 ID 不保证隐藏状态逐位一致。两轮不足以建立显著性。

数据：`results/raven_causal_block_policy_gpu6_20261001/comparison.json`。

## 末端机制测试：周期确实减少，但验证成本吃掉收益

选择 arithmetic 输出200-token，使 index193 的5节点块＋2 tail 正好覆盖
请求末端。这是基于 ledger 选取的机制案例，不是无偏任务 benchmark。

首次各两轮：

| 指标 | off | allowed | frontier |
|---|---:|---:|---:|
| tok/s | 93.972 | 95.648 | 93.339 |
| 总周期 | 264 | 239 | 254 |
| q1拒绝 | 4 | 3 | 4 |
| 目标块调用 | 0 | 2 | 2 |
| 目标快照行 | 0 | 260 | 10 |

frontier 与 off 的拒绝次数相同，每请求132→127周期，真实少5周期；
但 TPS 仍低0.67%，块消费平均64.7ms。减少周期本身不保证 wall-time 下降。
allowed 少一次拒绝也能少约15周期，不能把其全部周期优势归为块收益。
三组各2请求完整 ID 相同。

数据：`results/raven_causal_block_tail200_gpu6_20261001/comparison.json`。

## 改动二：只在请求终点消费 final，不发布无用续接 KV

`LOOPSPEC_RAVEN_BLOCK_TERMINAL_OUTPUT_ONLY=1`，默认0。
只接入已计算完成的 merged-final-tail；不是跳过模型循环或使用 q1 直接提交。

全部剩余输出都已具备真实 final 时，逐行检查父 final、token、绝对 index、
完整 context，以及每个新增 core/post 角色的 shadow 游标、位置、保留槽归属。
检查成功，仅给 pipeline 提供最终输出授权元数据，然后释放私有 KV。
不把 lane.stage 伪造为 S，不发布 hidden/KV，也不产生可续接状态。请求达到
max_new_tokens 后必须退出。部分接受、前缀不符、缺角色或非末端全部回退原路径。

初次 arithmetic/200 各两轮：off/frontier/terminal 为93.619/97.916/98.907tok/s，
周期264/239/224，q1拒绝4/3/2。terminal 2/2真实触发，4 tail 输出经 final
授权；cached KV 读槽228→0、读回批次2→0。但块消费总耗时126.0→125.3ms，
几乎没变化。因此本次不能声称跳过 KV 发布带来了吞吐或周期提升；拒绝次数
差异已足以解释额外15周期变化，验证本身仍是主要成本。

数据：`results/raven_causal_block_terminal200_gpu6_20261001/comparison.json`。
更多重复结果另列于下面，不覆盖这次原始结果。

### 两提示各四轮的重复核对

随后同卡执行 off/frontier/terminal，每臂8请求，仍固定200-token：

| 指标 | off | frontier | terminal |
|---|---:|---:|---:|
| tok/s | 98.053 | 99.613 | 95.517 |
| 总周期 | 981 | 941 | 956 |
| q1拒绝 | 11 | 11 | 12 |
| 实际目标块调用 | 0 | 8 | 8 |
| 每块消费平均ms | — | 45.279 | 44.089 |
| cached KV读槽 | 0 | 912 | 0 |
| cached KV读回批次 | 0 | 8 | 0 |
| terminal-only实际触发 | 0 | 0 | 8 |

候选共16/16对完整输出ID与off一致，全部达到200。所有q1拒绝由q2接住，
q2最终拒绝0。frontier与off拒绝总数相同，总周期确实少40，即平均每请求
少5周期；TPS仅+1.59%，仍不宣称统计显著。终点专用路径确实消费16条
final tail且不发布其状态，但块消费仅减少约1.19ms/块，吞吐反而较frontier
低4.11%；多一次q1拒绝解释15周期差。没有稳定提速证据，保持默认关闭。

首次约63ms/块、此次约45ms/块也说明短测存在执行/调度变动，不能把不同
运行之间的耗时变化归于新优化。需要更大负载及独立GPU时长证据才能拆分
验证与调度成本。本轮没有启用profiler，未重新测量双流资源争用比例。

数据：`results/raven_causal_block_terminal_repeat_gpu6_20261001/comparison.json`。

## 复现、测试与边界

在 LOOPSPEC 目录，以未存在的输出目录运行：

```sh
sh scripts/run_raven_causal_block_policy_ab.sh 6 results/frontier_new 2 '256 512' 2
env LOOPSPEC_RAVEN_CAUSAL_BLOCK_ARMS='off frontier terminal' \
  sh scripts/run_raven_causal_block_policy_ab.sh 6 results/terminal_new 4 '200' 2
```

脚本只清除下载/测试子进程代理，不改变 Codex 连接代理；固定同一普通宽波前、
树和更新策略。CPU回归243 passed、13 skipped、20 subtests passed。
新增15个测试覆盖不同 S/K 的前沿门控、完整因果前缀、缺角色、槽归属、
父 final 拒绝与无状态发布。实际 GPU 只验证 S32/K1，不泛称其他模型级数已测。
没有运行3k或全量 GSM8K，没有证明任务质量或并发吞吐。

下一步应先独立测“目标验证需要补算的实际 stage/行”和最晚普通后继完成
期限，再只对确有落后空隙的普通行做批次内追赶；不应重新全量发射私有块，
或仅通过减少账面周期判断性能改善。
