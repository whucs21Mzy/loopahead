# Raven：已提交路径等待筛选与多步普通图

本轮不扩大独立 TARGET_VERIFY 路径。补算仍操作普通波前真实 lane 的
hidden/KV，读回与父级 final 授权仍由原来的有序提交循环完成。
实验默认关闭，暂不替换仅 q1 树的普通宽波前。

## 已实现的边界

1. `CommittedWaitAudit` 只在普通 final 真正提交、选择下一根后记账。
   单独计算下一根的实际等待、补算步数及其无补算排程估计。
   被剪掉的 speculative final 不计作提交，也不能用总 first_reject 解释等待。
   先补算的后继，只有后来被准确选择并实际提交时才计入补算收益。
2. `critical` 是反例消融：只补算已获实际父级 final 确认的根及其同阶段后继。
   允许 q2 纠错产生的单独根，但不执行单步追赶。它能减少该根等待，
   不能保证减少整个请求的周期，因为后续更慢的行可能留下新债务。
3. `window` 是更严格的筛选：从已确认根出发，只沿 token/index/完整 context
   都匹配的 q1 主路径查找已具备真实状态的有限窗口；选其中进度最低的
   连续同阶段组，要求至少 3 行、至少 2 个额外批次，并使该已知窗口的
   最大剩余周期数确实下降。其它更慢行未被推进时，不发射。
   这是已知 q1 窗口的条件预测，不是未来所有 token 接受或全请求提速的证明。
4. 每个阶段检查真实外部父级 role KV 的长度和就绪情况。同批父级使用已有
   因果映射。父节点已被 retention 拆除时，只有实际 final 授权、child 已物理
   脱离父级、继承 cursor 的绝对长度及 pending 状态都吻合才允许使用。
5. 固定行集的连续 core 阶段可合为一张原生 DECODE 图。一次 packed H2D
   上传和一次 graph replay；每一级仍完整 gather hidden/injected、执行
   原生 recurrent adapter/attention/MLP、写入该级 KV、scatter hidden。
   不跳循环，不填充行，不跨 q1/q2/final readout，不增加私有状态流。

## 账本口径

`raven_ordinary_wait_*` 中的 `wait_cycles` 是实际观察；
`estimated_wait_cycles` 是根据当前 stage 及额外补算步数计算的排程估计，
不能当成严格反事实。实际全局收益必须用同提示 A/B 的总周期和 decode tok/s
判断。窗口只有一个有限的已知前缀；不能保证其后未知续写无新等待。

设置 `LOOPSPEC_ORDINARY_WAIT_LEDGER_ROOT` 时，每臂保存独立目录中的
逐根样本（branch/index/token/context、起始 stage/cycle、final cycle、补算步数）。
默认不写账本。GPU 诊断启用 `ORDINARY_K_PROBE=1` 时会分别执行普通单步图
与多步图，比较相同输入/同一 append KV 槽；这些运行不能用于吞吐结论。
非补算配置的等待审计也是默认关闭；实验脚本统一开启。手动仅开启统计可用
`LOOPSPEC_ORDINARY_WAIT_AUDIT=1`，不产生磁盘文件。

## 已有实验与限制

- `results/raven_critical_patch_smoke_gpu6_20261001`：最初要求已确认根具有
  三行同阶段组，筛掉了所有实际候选。账本显示两条 256-token 请求中
  508 个已选择根有 507 个 stage31，仅一个 stage16。
- `results/raven_critical_root_probe_gpu6_20261001`：放开单根后的反例。
  256-token 两请求合计，未补算/单步补算/多步图为 239/264/225 周期，
  core 图发射为 239/998/376。各候选完整输出 ID 一致，但诊断同步污染
  吞吐，且前后 q1 路径及补算工作量不同，不能把 264→225 全归因于融合。
  六行四步探针出现非零 hidden/KV 差异（最大约 0.0703/0.3125）；
  相同数学算子不等于已经证明逐位数值相同。
- `results/raven_committed_window_probe_gpu6_20261001`：更严格窗口筛选。
  两提示、64/256-token，各臂均没有发射补算；因此这轮没有验证
  window 多步图的性能收益，不能把运行波动称为提升或退化。
- `results/raven_patch_stage_probe_gpu6_20261001`：另行执行 active 多步图，
  第一组单行四步探针的 hidden 最大误差按级为
  0.05078125 / 0.064453125 / 0.0546875 / 0.0625，KV 最大误差 0.125。
  第一阶段已有差异，因此不能仅用后续循环误差累积解释；尚未定位到
  具体投影/attention 算子。结果不用于性能统计，不能宣称 hidden/KV 已对齐。

新增图在原始 q1 图之后捕获，使用 RNG 状态保护。`PATCH_CAPTURE=1` 可让
无补算、普通补算和融合臂拥有相同捕获初始化。即便最终 ID 不变，Raven
早期随机 hidden、树的就绪时机和不同宽度数值路径仍可能改变草稿分枝与周期；
必须增加重复次数，不以单次周期差归因。

## 关闭诊断后的重复性能对照

`results/raven_committed_patch_perf_gpu6_20261001/comparison.json`：GPU6，
两提示（arithmetic/technical）、两轮、64/256/512 token、ignore_eos，S32/K1，
树16节点/深度6/出生预算6/门槛2。各臂相同图捕获初始化，关闭多步图探针，
统计请求 decode_seconds；每种长度有四条请求。36组候选与基线完整 ID 相同。

| 配置 | 64 tok/s | 256 tok/s | 512 tok/s | 512总周期 | 512 core图发射 |
|---|---:|---:|---:|---:|---:|
| 原普通宽波前，仅q1树 | 54.92 | 107.53 | 115.78 | 734 | 734 |
| 已确认队头补算，逐步图 | 32.77 | 66.85 | 75.08 | 718 | 2922 |
| 同门控，多步普通图 | 32.93 | 66.48 | 74.96 | 718 | 1274 |
| 严格已知窗口门控 | 50.62 | 111.07 | 122.09 | 719 | 719 |

注意最后一行**没有发射任何补算**；不能把其122.09相对115.78当成窗口
计算的收益。短运行仍有早期草稿/就绪时机和速度波动；严格门控目前证明的是
阻止无收益发射，而不是提出了更快的目标执行路径。

512-token 队头两臂具有相同 2204 个额外 core pass、8360 个额外计算行、
718 周期，核验完整 ID 一致。多步图将补算图发射2204→556，总core图发射
2922→1274（减少56.4%），但总时间27.224→27.266秒，没有提速。
其中256长度两臂总recurrent_rows也相同；512长度总rows有约0.17%差异，
不能声称所有 speculative 分枝逐位完全一致。

与原宽波前相比，512的实际已确认根等待合计仅606→590周期，整个请求
734→718周期（减少2.18%）；总recurrent_rows67983→66601略减，但tok/s
下降35.25%。后继补算前的排程估计8950与实际等待590相比极为乐观：
这不是节省了8360个原基线周期，而是不同提交顺序下的局部反事实之和。
必须使用实际A/B总周期和等待606→590，而不能累加局部估计讲加速故事。

结构上的关键区别：多步图减少 graph replay，**不减少其内部 core pass**。
候选仍执行718+2204=2922次普通core模型批次，基线为734次；大量补算
以1～6行的小批次重复执行同一模型。故总计算行略减，权重/模型kernel的
批次摊销仍显著变差。这支持继续减少/合并GPU执行批次，而非继续优化Python
发射；具体HBM/SM/双流争用占比仍需profiler，不能从这些数字直接定论。

host补算开销0.473→0.249秒已有下降，但decision_read_sync_wait约20.48→20.63
秒，原波前约11.04秒。这里的同步等待是排在读回之前的GPU工作等待，不是
CPU拷贝了更多token；不能把它重新解释为需要优化读回payload。

## 开关与复现

```text
LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=0  # 0 默认关闭；2/4为额外批次预算
LOOPSPEC_RAVEN_ORDINARY_PATCH_POLICY=window
LOOPSPEC_RAVEN_ORDINARY_PATCH_ROWS=6
LOOPSPEC_RAVEN_ORDINARY_PATCH_FUSED=0
LOOPSPEC_RAVEN_ORDINARY_PATCH_CAPTURE=0  # 捕获但不执行的公平性对照
LOOPSPEC_RAVEN_ORDINARY_PATCH_GRAPH_STEPS=4  # 捕获2..4步，支持上限6
LOOPSPEC_RAVEN_ORDINARY_K_PROBE=0        # 性能测试必须关闭
```

仅融合 Raven、TP=1、原生 Triton DECODE；不支持 singleton verify、LoRA、
torch.compile、私有波前或模型层级 trace。S/K/读回边界来自 PipelineSchedule，
不把 Ouro 四轮或 Raven32 写死到补算排程。超出捕获步数/行宽时安全回退到
较短的已捕获K整数倍前缀或逐步普通图，统计实际发射次数，不声称全部已融合。

```sh
env LOOPSPEC_RAVEN_CAUSAL_BLOCK_ARMS='off critical4 fused4 window4' \
  LOOPSPEC_RAVEN_ORDINARY_PATCH_CAPTURE=1 \
  LOOPSPEC_RAVEN_ORDINARY_K_PROBE=0 \
  LOOPSPEC_ORDINARY_WAIT_LEDGER_ROOT=results/window_new/wait_ledger \
  sh scripts/run_raven_causal_block_policy_ab.sh 6 results/window_new 2 '64 256 512' 2
```

下一步应依据实际账本决定是否扩大已知窗口，或把有收益的额外 core 工作
真正合入已有批次/覆盖已有等待。独立多步图减少发射，不会自动消除额外 GPU
模型计算；没有实际窗口收益时应保持不发射，而不是继续抬高补算预算。
