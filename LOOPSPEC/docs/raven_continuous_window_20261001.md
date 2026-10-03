# Raven：连续块窗口桥接原型

## 结论与范围

已实现默认关闭的连续窗口桥接、最终授权后的下一根目标接续，以及整条
缓存 q1 链的阶梯目标接续。保留 CUDA Graph、普通波前、私有异步 K、
父级 final 与逐角色 KV 校验，不增加每周期 K 发射额度。

这一步复用**当前根已计算的 q1 缓存、桥接行当前 hidden/KV，以及块验证
通过后提交的角色 KV 前缀**，把原五节点块延长至下一真实块根之前。
它不是跨多个独立树所有者的完整滑动验证引擎：下一根自己的 final 行
仍由后续计算完成，没有直接缓存或提前提交下一根的 final 预测。

探索中终于减少了周期，但尚未获得吞吐收益。最新一轮256-token两请求：
整链桥接384→366周期，35.88→33.78 tok/s。相同宽度缓存扩展对照362周期、
34.07 tok/s，因此不能将减少周期的效果独立归因于跨根边界选择。
全部开关仍默认关闭，不替换现有性能配置。

## 实现与正确性约束

实现位置：`sglang_recurrent/loopspec/raven_continuous_window.py`、
`executor.py`、`pipeline.py`、`raven_staircase.py`、`cuda_graph.py`。

1. 保留不可变 `raven_continuous_q1_nodes` 元数据。原 suffix 会在子 lane
   出生时转移，不能把已清空的 suffix 当作缓存不存在。元数据中的 state
   槽可能已回收，绝不能据此恢复 hidden 或新 bonus lane。
2. `bridge` 沿实际父链找下一根：token、绝对 index、完整 context、父 branch、
   state、q1 prediction 与单调 stage 均匹配。已有块的 prefix 必须与缓存
   token/prediction/角色槽一致；新增节点必须是实际已出生的 live lane。
3. 只使用当前根拥有的 q1 角色槽，不拼接另一棵树的 KV。逐角色检查所有者、
   根 cursor 长度和无待处理父映射。私有转普通时未来映射未必已拷贝，显式
   scatter 完整窗口的已验证 early-role 槽，避免读取未初始化的未来映射。
   不分配新槽、不改变所有权、不读取 GPU KV 回 CPU。
4. 新增节点 hidden/injected 来自 live/private 的当前物理 state；首次消费
   前等待原 producer event。旧五节点独立快照保持不变，后续验证从各自
   当前 stage 继续，不把新增节点错误地从 q1 重算。
5. 假设旧块覆盖26..30，缓存还有31..33，下一块根为34：新窗口验证26..33，
   最终 bonus 选择已有34；提交26..33的最终角色 KV 后，按原完整前缀与
   逐角色协议接续34，保留其进度及后代。旧31边界的缓存 bonus 元数据清空。
6. 部分拒绝继续走现有逐前缀提交、剪枝/回退；不能因为 q1 接受而授权后代。
   本轮 GPU 提示主要完整接受，未覆盖广泛拒绝分布，不能宣称完整正确性证明。

`HEAD_GOAL` 仅对完整块接受、严格发布后的实际下一根抬高计算目标至 S-K。
`CHAIN_GOAL` 同时为其真实、已跟踪缓存链设置 S-K、S-2K……阶梯目标。
这是计算预算，不改变 lane.stage，不新建子 lane，不发布后代。每次执行
仍经过实际父级 stage、物理 KV、producer event 和 q2 容量检查。

加宽后需要额外 suffix 图宽度。所有本轮 off/on 对照均捕获到8节点窗口，
排除图池不同的影响；树本身仍为16节点/depth6，没有提高树预算。

## 短测设置

GPU6，huginn-0125，S32/K2，q2 第8批（stage15），mixed前两条固定提示。
每组一轮，每条提示分别64/256 token，greedy、ignore EOS、保存输出 IDs。
树16/depth6/breadth4，门槛2，块原 min/max5，窗口最大8，history-span8。
保持滚动目标、原私有/块/角色窗口和既有额外 K 额度；关键根裁剪/headroom
关闭。净省周期门控关闭以强制比较机制，**不是部署最优配置**。

每批三个 arms，共12个正式请求；三批合计36个请求、24对候选/本批对照，
所有输出 IDs 相同且生成满指定长度。只与各自同批对照比较吞吐，不能把
跨批浮动当作优化收益。周期为**同长度两请求总和**；tok/s 为 decode
总token/总秒，不含服务器启动和图捕获。

### A. 只桥接，不更新接续预算

目录：`results/raven_continuous_window64_256_gpu6_20261001`。

| 策略 | 64周期 / tok/s | 256周期 / tok/s |
| --- | ---: | ---: |
| windowoff | 128 / 40.65 | 384 / 36.58 |
| windowbridge | 134 / 39.46 | 422 / 36.19 |
| windowcached：同缓存宽度、不要求下一根 | 130 / 40.21 | 418 / 36.00 |

bridge在256组扩展56次，168个新增节点全部接受，下一根复用56次；但旧
六批预算封顶让接续链中途停步，周期增加。此批还未加入显式完整 early-role
映射重装，只作为原型排查，不用作该修复后的数学一致性证据。旧 ledger
将直接 continuation 排除于 next-root watch，不能拿其 first-successor
等待与 off 的不同逻辑节点等待直接比较。后两批已修正此诊断遗漏。

### B. 完整 early-role 映射＋下一根目标接续

目录：`results/raven_continuous_window_goal64_256_gpu6_20261001`。

| 策略 | 64周期 / tok/s | 256周期 / tok/s |
| --- | ---: | ---: |
| windowoff | 128 / 40.47 | 384 / 36.46 |
| windowbridgegoal | 128 / 36.61 | 368 / 31.60 |
| windowcachedgoal | 122 / 38.05 | 362 / 31.74 |

仅队头目标升高，年轻块行仍受旧目标限制，块剩余 core 行1160→4664；
256组总 core仍15386。周期开始减少，关键路径工作却更集中到块验证。

### C. 整条缓存链阶梯目标接续

目录：`results/raven_continuous_window_chain64_256_gpu6_20261001`。

| 策略 | 64周期 / tok/s | 256周期 / tok/s |
| --- | ---: | ---: |
| windowoff | 128 / 39.86 | 384 / 35.88 |
| windowbridgechain | 126 / 38.69 | 366 / 33.78 |
| windowcachedchain | 122 / 39.54 | 362 / 34.07 |

256组 bridge 周期少4.69%，吞吐低5.87%。56次窗口中168个新增节点全部
接受，最终块接受总节点290→458；复用下一根56次，无角色所有权拒绝。
自动机/树预算不变，树调用61、树节点935均相同。54次队头目标升高，
374行后代预算提高，但不代表374行最终授权或374次新发射。

| 256组工作统计 | off | bridgechain | cachedchain |
| --- | ---: | ---: | ---: |
| 普通 core 行 | 8678 | 7470 | 7462 |
| 私有 core 行 | 5548 | 4740 | 4728 |
| 块剩余 core 行 | 1160 | 3176 | 3196 |
| 三类总 core 行 | 15386 | 15386 | 15386 |
| 私有任务 / 图发射 | 336 / 536 | 338 / 556 | 332 / 550 |
| q2首次CPU消费等待秒 | 1.258 | 1.884 | 1.886 |
| 下一块根平均等待周期 | 5.32 | 5.00 | 5.00 |

私有行已包含在 target_core_rows 中，汇总时先扣除，不能重复计数。
core行统计不包括树前向、post与映射操作，因此不等于全部GPU成本。
q2等待是CPU首次消费时的等待，不是完整q2 kernel耗时；本轮未做GPU
profiler，不能据此独断SM争用为唯一瓶颈。

具体同节点案例：根50原cycle57提交、下一根58在cycle62完成；桥接根50
cycle56提交，58在cycle61完成。根58观察stage仍14→18→22→26→30：
少了中间逐token提交/回填等待，但没有跳过下一根尚未完成的后半验证。
cached不要求已知下一根，能在生成末尾额外扩展两个短窗口；其少4周期
主要是边界差别，不说明桥接的跨根所有权复用已实现。

## 复现与验证

```sh
env LOOPSPEC_RAVEN_PRIVATE_CRITICAL_HEADROOM=0 \
    LOOPSPEC_RAVEN_PRIVATE_CRITICAL_KEEP_GAP=0 \
    sh scripts/run_raven_rolling_targets_ab.sh 6 \
    results/raven_continuous_window_chain64_256_gpu6_20261001 \
    1 'windowoff windowbridgechain windowcachedchain'
```

结果目录各有 `run_config.json`、`online16commit/requests.json`、逐块 ledger；
三批 `comparison.json` 均保存本批匹配汇总。复测请使用新目录，勿覆盖结果。
对应 CPU 测试 `tests/test_raven_continuous_window.py` 共11项：真实父链、
缓存身份、stage0/错误前缀/错误所有权回退、实际hidden/完整映射、幂等、
最终授权前后目标、后代不发布与泛化 S48/K3 等。完整 tests：185 passed、
12 skipped、20 subtests passed；跳过项包括需要真实GPU的检查。

## 下一步

目前只跨过两个块之间的桥，尚未真正共享两个树所有者的完整窗口计算。
单纯加宽或抬预算会将普通/私有计算搬到更重的块批次；总计算未减少，
下一根仍需要约5周期，是没有提速的直接证据。

下一低风险实验应先做下一根 final/角色KV的逐项可复用账本：识别当前
窗口已经覆盖的行与下一窗口仍需计算的行，分离KV映射、最终预测和后继
预算。若要把下一根本身并入当前因果图，必须显式处理独立树的early-role
所有权、每节点final结果缓存、部分拒绝回退及下一窗口的存活状态，不能
直接拼接token或把q1输出当final。先证明重复计算减少，再扩大并行额度。
