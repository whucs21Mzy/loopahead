# Raven 与 Ouro 块流水线复核：后继预算而非整链排空

## 本轮修改

1. `prepare_raven_q1_block_tail_candidates` 每次从 live wavefront 重新选择
   token、绝对 index、完整 context 匹配的最高 stage 后继。不再因为旧
   `pending.continuation_lane` 恰好匹配，就跳过更高进度候选；已被剪除的
   prebound lane 不再参与。此处选择是计算提示，最终提交仍逐角色验证 KV。
2. `launch_raven_q1_block_prefix` 在相同 token/index/context 的可复用输入中
   选择最高 stage，而非列表中第一个。必须具有 state 且处于 q1 后、root
   当前 stage 之前；没有可复用状态才使用树内 q1 缓存。
3. 增加 `LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_MAX_LANES`（默认 0，保留旧的不限长
   实验行为）。正整数只限制私有尾链验证，不剪 ordinary following。
   例如 2 表示最多把前两条后继推进到 final，其余后继仍从已有 stage
   进入普通波前。不改变循环数或 K，不依赖 Ouro 的四级假设。
4. 增加可选 `LOOPSPEC_RAVEN_BLOCK_DENSE_STATE=1`（默认关闭）。prefix、
   suffix tail、continuation 的 hidden/injected 用独立连续矩阵保存，
   每阶段用 active suffix 视图，core 输出用两次整块 copy 替代逐行
   clone/反复 stack。必须立即复制 graph-owned 输出，不能把下一次 replay
   会覆盖的张量直接当作保存状态。未改 projection、attention 或 CUDA graph。

预算只控制计算量，不能授权提交。块须通过最终验证，子 lane 输入须等于
其父 lane 的 **final** 预测，index/context/parent 链及 role KV 游标全部
匹配；失败后未提交的普通后继状态不被覆盖。

## 与 Ouro 的关键差异

Ouro 当前四次循环路径与 Raven 的 `S=32,K=2` 波前不能按相同树深度解释。
Raven 稳态可以有约 16 级在途 token。六节点树选中的链很可能完全位于已有
波前之内；把它们批量推完不等于获得相同数量的净周期节省。

更严重的是，把所有可见 continuation 后继同步推进到 final 会排空年轻
波前：一次提交更多 token，但随后的 token 只能从 stage 0 重新补流水线。
保留高进度分枝的代码本身并不能避免这个问题——被整条 tail chain 消费完后，
已经没有高进度分枝可留。Ouro 的独立 bonus/q2/child 工作是为块后构造
下一波前，而不是只追求一次把已有波前全部提交。

Raven 现有净周期门控默认开启；预发射和 fallback 都通过授权。
`expected_tokens = max(0, width * acceptance_ratio - 1)` 排除了普通路径
已经提交的 anchor；等待按 `ceil((S-stage)/K)` 估计。本轮性能消融为了
实际触发足够多块，明确设置 `LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE=0`。
这不是推荐部署配置，也不能据此宣称默认门控下的最终吞吐。

## 测试范围与限制

GPU 6，`huginn-0125`，三个 mixed 提示，各三轮，64 个输出 token，ignore EOS。
统一 q1=2、q2=8、16 树节点、深度 6、最小块长 5、history span 8、同一 bonus
缓存配置。启用已有尾链/块双流重叠。所有服务器由测试脚本结束后关闭。

普通 `native` 指 **原始 LoopSpec**，不是原生 SGLang 自回归。

连续矩阵 off/on 两组吞吐为 36.118 / 35.966 tok/s，均 681 总周期，均
21 块、126 接受节点。块 consume 总耗时 5.563 / 5.585 秒。没有可见
速度收益，因此不默认启用，也不宣称 Python 张量整理是已证实主瓶颈。

两组 9 个请求有 8 个输出 ID 完全相同。唯一差异在重复 pattern 提示的
第 0 个 token，早于本次块状态缓冲使用；off 组自身重跑也在该提示出现
首 token 变化。普通 LoopSpec 重跑同样会变化，模型的
`PreExecutor.make_initial_hidden` 使用 checkpoint 规定的 randn 和
trunc_normal_（config `state_init=like-init`、正 init_std）。这提示需要
独立检查随机初态耦合，而不能直接把不一致归因于块提交，也不能宣称
当前整个 Raven 适配已经实现逐 token 的无条件严格等价。

针对 q1/尾链选择、预算、graph 输出所有权和变化宽度，CPU 回归新增检查。
连续矩阵与逐行 clone 的状态比较为逐位相同；它不替代真实 GPU 全层 KV
一致性测试。

## 结果目录

- `results/raven_dense_state_off_mixed64_r3_gpu6_20260930/`
- `results/raven_dense_state_on_mixed64_r3_gpu6_20260930/`
- `results/raven_tail_first_only_mixed64_r3_gpu6_20260930/`
- `results/raven_wavefront_controls_mixed64_r3_gpu6_20260930/`
- `results/raven_tail_cap2_mixed64_r3_gpu6_20260930/`
- `results/raven_tail_cap2_defaultgate_mixed64_r3_gpu6_20260930/`

## 九次请求汇总（强制块消融 + 普通路径对照）

| 模式 | aggregate tok/s | 总外层周期 | 块调用 | 保留在途后继次数 | 保留后继平均 stage |
| --- | ---: | ---: | ---: | ---: | ---: |
| 普通 LoopSpec | 55.135 | 702 | 0 | — | — |
| 仅 q1 树 | 53.111 | 702 | 0 | — | — |
| 整条尾链，dense off | 36.118 | 681 | 21 | 0 | — |
| 整条尾链，dense on | 35.966 | 681 | 21 | 0 | — |
| 只完成首个后继，dense on | 37.081 | 672 | 45 | 39 | 18 |
| 最多完成两个后继，dense on | 37.403 | 672 | 45 | 39 | 16 |

两后继预算相对整链 dense-on 吞吐提高 4.0%，总周期下降 1.32%；相对普通
LoopSpec 总周期下降 4.27%，但吞吐仍低 32.16%。这是局部原型改善，不是
最终性能达标。三个提示逐请求周期：整链为 `[78,78,71]`，两后继预算为
`[73,73,78]`，普通路径为 `[78,78,78]`（均重复三轮）。第三个提示反而
不降周期，不可把短输出终止边界收益推广到长输出。

整链与两后继预算的前两个提示共六次请求所有输出 ID 完全匹配；与普通
LoopSpec 对照也完全匹配。第三个提示的部分请求在第 0 个输出就分歧，
因此汇总吞吐只是同提示/同配置实验，不是严格同 token 工作量的证明。

整链 dense-on 的私有尾链已提交 core-stage 数为 3858；两后继预算为 1014。
这个计数只覆盖实际提交的 tail stages，不覆盖被拒绝私有计算或块 prefix，
不能直接当成总 FLOPs。两后继预算的块 consume 总时间为 4.697 秒，
对比整链 5.585 秒；块调用却从 21 增到 45，反映了较少排空波前后可以
继续使用更多根节点上的树/块，而不是一次吞掉所有在途 lane。

回归结果：`pytest -q tests` 为 90 passed、11 skipped、7 subtests passed。
跳过项主要需要实际 CUDA，真实 GPU 生成结果以上面的独立短测为准。

## 下一优先级

1. 用绝对 token/index 与固定初态耦合建立 Raven 可重复的同输出对照，
   单独检查随机 pre 对树/普通路径的一致性；不要改成零初态冒充原模型。
2. 在长输出里评估有限尾链推进和净周期门控，避免被 64-token 末端截断
   产生的收益误导。账本新增 live chain 长度、实际推进预算和保留 stage。
3. 统计块私有工作与普通工作之和；现有普通 `recurrent_rows` 不含全部私有
   role 图，不能单独用来证明计算节省。
4. 再探索按 K 合并相邻 core 图及按依赖尽早推进；目前块周期收益有限，
   不把 graph 合并视为已经证明能解决结构性 refill 的措施。

## 默认净周期门控复核

另外复测预算 2、dense off、net-cycle gate on，其余设置不变。
吞吐为 53.996 tok/s，总周期 702，块发射 0 次。短测中门控拦截低收益块，
这组实质上保留树自身收益，**没有证明块流水线加速**。与普通 LoopSpec
55.135 tok/s 相比仍约低 2.1%；与仅树 53.111 tok/s 的小幅差距也不应
当成稳定的机制性提升。

可选的有限尾链实验配置为：

```sh
export LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_ADVANCE=1
export LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_FRONTIER_ADVANCE=1
export LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_MAX_LANES=2
export LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_OVERLAP=1
export LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE=1
export LOOPSPEC_RAVEN_BLOCK_DENSE_STATE=0
```

它保留不同 S/K 的调度与逐级最终预测/KV 校验。若为了消融把 net gate
改为 0，必须在报告中标出强制发射；不据此替换默认部署设置。
