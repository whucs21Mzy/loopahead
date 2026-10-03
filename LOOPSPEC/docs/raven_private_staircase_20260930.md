# Raven：整段私有阶梯波前缓存

## 状态与结论

已实现 opt-in 的整段后继 hidden/KV 缓存、逐父级 final 解锁，以及缓存 q1
后缀的批量出生。保持 CUDA graphs 与普通 LoopSpec 波前，不以 q1 预测授权
最终提交。默认关闭，Ouro 路径不启用这项 Raven 实验。

GPU 6、huginn-0125、mixed 两提示各两轮，ignore EOS：

| 版本 | 输出长度/请求 | 普通流水线周期，四请求合计 | aggregate decode tok/s |
| --- | ---: | ---: | ---: |
| 原有限尾链，对照 | 64 | 292 | 39.82 |
| 私有阶梯，逐阶段因果图 | 64 | 288 | 31.50 |
| 私有阶梯，混合 DECODE + 完整出生事件 | 64 | 248 | 42.05 |
| 原有限尾链，对照 | 256 | 1060 | 37.02 |
| 私有阶梯，逐阶段因果图 | 256 | 1056 | 26.68 |
| 私有阶梯，混合 DECODE + 完整出生事件 | 256 | 728 | 39.78 |

最终版八次请求的输出 ID 均与配对对照一致。64-token 的普通周期减少
15.1%、吞吐增加 5.6%；256-token 的普通周期减少 31.3%、吞吐增加 7.5%。
这些提示有长重复尾部，不能据此推断全量任务质量或其他模型的加速比。

补充 arithmetic（`Solve: 17 * 23 =`，128 tokens、两轮）：对照 287 周期、
38.74 tok/s；最终版本 219 周期、41.45 tok/s，周期减少 23.7%、吞吐增加
7.0%。两次输出 ID 均一致，没有运行错误。该提示也有重复尾部，且这些
短测的可提交长块基本完整接受，不能代替困难拒绝路径的 GPU 压力验证。
算术测量在 q2 容量预留保护加入后运行；mixed 最终实验在该保护加入前
已启动，两者其他设置相同。拒绝/所有权恢复目前还依靠 CPU 专项测试覆盖。

**周期统计不含私有 boost 内部的执行批次。** 它们不是免费计算：另行记录
core rows、launches 和 build_seconds，吞吐包含这些真实开销。不能把 31.3%
周期减少写成 31.3% 加速，也不能声称已经把初始 boost 与块验证完全重叠。

最终模式替代旧的“两条尾 lane 直接跑到 final”协议；旧尾链被显式停用，
不是在它之上再叠同一计算。对照与实验仍固定相同树、块预算和模型配置。

## 数据流

1. 块提交确定末端输入 token、绝对 index、完整 context 和父级 KV。
2. 收集该末端后继及沿已存在候选的完整因果链；每条 lane 的 hidden/injected
   复制到独立状态槽，pre/core/post 游标映射保存在私有 alias 分枝上。
3. 若链尾已有 q1 验证后缀，提前创建这些缓存 token 的逻辑 lane。这里只复用
   已计算的 q1 hidden/KV/prediction，不创建 final 预测或提交输出。
4. 对总循环数 S、步长 K，用 `min(stage + cycles*K, S-K)` 提前推进，并使
   后继相对前驱至少落后 K；已有进度不回退。初始目标例如：

   ```text
   before: 22 20 18 16 14 12 10  8  6  4  2
   after:  30 28 26 24 22 20 18 16 14 12 10
   ```

5. 已获 final 授权的队头立即发布；其他 lane 保持私有。后续普通 forward
   可以在同一批 DECODE 图里推进这些私有 lane，不将它们冻结到父 final。
6. 父级普通 final 选中某个 token 后，逐条核验 token、parent、index/context
   签名及所有所需角色的 prefix 长度，再转移 hidden/KV 槽所有权到公开 lane。
   尚未获 final 授权的子级继续指向私有父分枝。
7. 未选中的子树被剪掉：先恢复借来的普通 KV 槽所有权，再释放私有计算新增
   的槽；不释放仍被波前引用的 bank state 或父游标。

私有 q2 readout 跨过第二端点时仍保存 q2 候选；调度器为其创建普通替代子
lane，而不是悄悄取消 q2 分枝。加速前按最坏情况预留 q2 候选行数，不超出
原生 exact-width 图的逻辑 lane 容量。stage-0 未消费的 pre/q1 直接等普通
出生路径，不从中间 hidden 伪造 pre。

## 真正修复周期的细节：末端出生事件

单纯缓存 11 条已有 lane，仍会把欠进度移动到尚未出生的年轻链段。
提前消费 q1 缓存还会跳过原来 q1 readout 的“创建子 lane”事件。

一次中间实验只批量创建缓存后缀，却漏了最后缓存节点的 native q1 后继：
该尾节点已有 first_token，但没有对应 stage-0 子 lane。波前最终跑空，
只能等 final 才重建。该错误原型在 256-token 组出现 1244 周期、35.54 tok/s，
不应作为可用版本。

最终实现同时保留最后缓存节点的正常出生事件：

- 有剩余 q1 缓存时，创建待普通周期消费的 stage-0 cached child。
- 没有剩余缓存时，创建普通 stage-0 native child；沿用既有树收益门控、
  一周期单树限制和节点/行数预算，满足条件才准备下一次 q1 树。
- first_token 只是草稿父子关系；最终接入始终需父级 final。

因此下一段树/块能持续形成，不再依赖队头完成后重新从 stage 0 生长。

## 验证与开销

256-token 最终四请求：116 次私有 build，676 次私有状态发布，320 个提前
消费的 q1 缓存出生事件。每次最多保留 11 条链上 lane。

账本追踪 116 个队头：全部 stage=30、下一普通周期完成，无 scheduler hold
或缺失 next-role KV。112 个下一块根：stage=24/20，分别等待 4/6 周期。
真实单请求块根选择周期从对照 `40,48,56,64,72,...` 变成
`40,44,48,54,58,64,68,74,...`，不是只让第一个后继看起来更快。

| 256-token 四请求 | 对照 | 逐阶段私有图 | 最终混合 DECODE |
| --- | ---: | ---: | ---: |
| 普通 recurrent rows | 25948 | 17732 | 16580 |
| 块/尾链/私有 target core rows（包含 boost） | 4824 | 13040 | 14192 |
| 两项之和 | 30772 | 30772 | 30772 |
| 私有 boost core launches | 0 | 2352 | 1360 |
| 私有 build host elapsed，秒（含 GPU 等待） | 0 | 11.88 | 8.38 |

这两项 core-row 统计不含单独的 q1 树图。三组 q1 树调用和接受节点相同，
分别为 122、934。当前收益来自相同工作更有效的编组和状态复用，不能说
数学上减少了模型所需全部 core FLOPs。

私有 DECODE 模式直接复用 `request.recurrent/post` 的混合深度 CUDA 图，
按父级已有 KV 决定可执行行。相同起始深度的年轻父子不会同时作为独立
DECODE 行计算：必须等父行先写好相应角色 KV。没有 padding，也不需要
新注意力内核。因果树图模式保留用于消融，但逐阶段发射和逐行 shadow
整理成本过高，不推荐作为性能路径。

`raven_private_staircase_rejections` 统计被剪掉/已被块消费的未发布私有行，
不是 final token 拒绝率；完整接受的块也会令其中的逻辑 lane 被回收。

CPU suite：114 passed，11 skipped，7 subtests passed。覆盖 S=32/K=2、
S=24/K=3 的排程、不重复执行每个阶段、私有 cached q1 隐藏槽、跨块重接、
所有角色先校验再发布、完整 context 拒绝、KV 借用恢复、年轻后缀出生事件。
GPU 只验证了当前 huginn-0125 S=32/K=2，尚未实测其他循环数或采样模式。

## 文件与开关

- `sglang_recurrent/loopspec/raven_staircase.py`：私有状态、别名 KV 分枝、
  两种 GPU 执行编组、逐父 final 发布、剪枝生命周期。
- `pipeline.py`：cached q1 后缀/末端出生事件、q2 替代出生、final 发布接点。
- `executor.py`：普通 forward 的私有视图、cached q1 安装、块源 KV 复用、
  状态/分枝保留和指标。
- `raven_refill.py`：诊断改读私有物理分枝，不把公开未提交游标当作缺 KV。

推荐本轮实验开关（均为实验 opt-in）：

```sh
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_CYCLES=6
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_FILL_Q1=1
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_DECODE=1
```

`LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_MAX_LANES` 默认 32；实际逻辑容量仍受
模型派生的 schedule.max_rows 和 q2 预留约束。cycles=0 完全回到原路径。
当前仅支持 greedy Raven parallel tree 模式，不把这个实现视作采样支持。

共同实验设置：GPU6，S32/K2、first2/second8，online16commit，树深6、16
节点、breadth4、history-span8、support1，block-min5、块上限5、bonus 三项
开启，bulk KV、stage0 cache reuse、late takeover 开启。
净周期门控显式关闭（`LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE=0`），这是
机制/性能短测；原门控还没有计入整段私有波前收益与开销，不能直接当作
默认部署配置。旧 head/root 单点 catch-up 为 0。

结果目录（仓库相对路径）：

- `results/raven_staircase_control64_256_r2_gpu6_20260930`
- `results/raven_private_staircase64_r2_gpu6_20260930`
- `results/raven_private_staircase_decode64_256_r2_gpu6_20260930`：缺出生事件的
  中间原型，不使用。
- `results/raven_private_staircase_decode_birth64_256_r2_gpu6_20260930`：最终版。
- `results/raven_staircase_control_arithmetic128_gpu6_20260930`
- `results/raven_private_staircase_arithmetic128_gpu6_20260930`

每组保存 run_config、summary、逐请求 output IDs、server log 和逐块账本。
下一步应测更多非重复输出提示和长生成，再把初始私有推进移入可重叠窗口；
当前 boost 在块提交后同步执行，8.38 秒的成本仍明显限制整体收益。
