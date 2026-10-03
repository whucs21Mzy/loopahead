# Raven 并行 q1 树与块提交原型（2026-09-29）

## 实现边界

`--echo-raven-parallel-tree` 为 Huginn/Raven 捕获独立的 pre、core、post
TARGET_VERIFY 图。每个角色使用自己的请求映射、注意力元数据与 KV 槽；同一图
对树的所有候选节点并行计算，GPU 选择贪心命中路径后，只将被选节点的四套 KV
交给真实 lane。`--first 2` 时 q1 需要 pre、core-0、core-1、post-1。
旧的逐节点 Raven 参考路径保持为默认，不受这个实验开关影响。

`--echo-q1-block-consume --echo-q1-block-commit` 增加了 Raven 的因果链块
最终验证：从 q1 缓存的 hidden/injected 出发，同宽图依次跑余下的 core
迭代，并在每个读出深度跑独立 post 图。验证先写 shadow 分支，最终 logits
确定接受前缀后再转移各角色 KV；不接受的槽释放。该路径支持 Raven 的
`--first 2 --second 8` 与 32 次循环，并未假设 Ouro 的 q1=0/q2=1。

Raven 块模式默认保留 token 与上下文一致的已有后继 lane 及其后代。
`LOOPSPEC_RAVEN_REUSE_WAVEFRONT=0` 或
`LOOPSPEC_RAVEN_REUSE_SUBTREE=0` 可分别关闭这两层复用以做消融。
若只保留一个后继 lane，其先前发出的子波前会丢失，不能有效续接流水线。

## 已验证数据

模型 Huginn-0125，BF16，GPU 9，greedy，忽略 EOS，树预算 16，
ngram 4，history span 8，history-chain。`native` 指本仓库的原生 LoopSpec。
下表所有已完成请求的输出 ID 都与同卡原生 LoopSpec 对齐。

| 模式和提示 | 长度 | tok/s | 周期 | 块调用/接受节点 |
|---|---:|---:|---:|---:|
| 原生 LoopSpec，mixed 首提示 | 512 | 60.58 | 526 | — |
| 只开并行树，mixed 首提示 | 512 | 60.15 | 526 | — |
| 原生 LoopSpec，arithmetic | 512 | 61.27 | 526 | — |
| 旧逐节点 Raven 树，arithmetic | 512 | 35.29 | 526 | — |
| 只开并行树，arithmetic | 512 | 60.33 | 526 | — |
| 并行树＋深度 6 块，不保留波前 | 512 | 18.04 | 1147 | 69 / 414 |
| 并行树＋深度 6 块，保留完整后继波前 | 512 | 35.18 | 520 | 41 / 246 |
| 同配置，arithmetic | 512 | 35.68 | 520 | 40 / 240 |
| 深度 14、门槛 13（无块实际发射） | 256 | 63.61 | 270 | 0 / 0 |
| 深度 14、门槛 10（保留波前） | 256 | 46.27 | 270 | 10 / 120 |

深度 6 保留波前时，三条 mixed 提示的 128-token 输出均与基线前缀一致。
arithmetic 的 512-token 输出也与基线完全一致。
并行树单独模式在同卡 mixed 首提示 512-token 上亦与基线逐 token 一致；
82 次树调用接受 489 个 q1 节点，树窗口累计 2.17 秒，其中约 1.85 秒
与普通 role 工作重叠。
在同卡 arithmetic 512-token 上，旧逐节点树的验证窗口为 7.17 秒、零
重叠；并行树降至 2.16 秒，其中约 1.83 秒与普通 role 工作重叠。
64-token 并行树单独短测为 48.26 tok/s，验证窗口 0.24 秒，其中记录到
0.17 秒与普通 role 图重叠；它与先前逐节点参考路径输出完全一致。

## 当前性能结论

并行树已消除逐节点串行 q1 验证，是有收益的独立功能。块提交虽然完成了
最终验证、KV 转移和多 token 输出，但目前只在父 lane 的最终选择之后同步
执行。深度 6～14 的已接受 token 大多已经有普通流水线波前在途；保留波前
后，块几乎不减少周期，反而多做 30 个剩余循环的批量目标计算。不保留波前
则每次提交都要重新灌满 Raven 的 16 级流水线，代价更高。

以上历史结果对应旧路径：块在父 lane 最终选择之后整段运行，且已在途后继仍
照常推进，因而属于重复计算。本轮改成“选择后接管 wavefront”路径：

1. 先完成父级选择和已有块提交，再挑出下一条真正存活、且正处于最后一轮
   (`S-K`) 的块根；因此不会为随后被块提交覆盖的分支提前发射。按 `q1_block`
   的链逐 token 对齐当前 wavefront lane，暂存其 hidden/injected 与 stage 进度，
   并暂停这些后继 lane 的普通 role 工作。块根本身仍走正常 wavefront。
2. 每个 recurrent stage 只验证尚未到达该 stage 的后缀行。此前普通 wavefront
   已算出的祖先 KV 作为 causal prefix 复用；缺失行才进入并行 TARGET_VERIFY
   图。中间 q2 post 仍执行或复用其 KV，供后续 lane 正确续接。
3. 父级最终选择若接受块根，块后缀最后几轮在根 lane 最终输出之后补齐；若不
   接受，则丢弃 shadow KV。成功提交时，把已接受的 cached 与新验证 KV 合并到
   根时间线，再从该上下文建立后继，而不复用已转移 KV 的旧后继 lane。

目标是把块工作从“新增且重复的整段验证”变成“接管后继本来就要做的工作”。
代码在 parent selection 与前一块提交均落定后发射，block prefix 只覆盖普通
wavefront 尚未完成的阶段；最终 post/readout 默认仍按旧路径运行。

### Root final 与 suffix tail 合图实验

新增实验开关 `LOOPSPEC_RAVEN_Q1_FUSE_ROOT_FINAL=1`：普通波前继续计算 root 的
final core；暂缓 root 的 final post/readout，将 root 行与 suffix 尾部放入同一张
链式 causal-mask post 图。关闭该开关时仍走 root 普通 final readout 与 suffix
独立 tail，便于回退和消融。

Huginn-0125 BF16、GPU 8、greedy、ignore EOS、`first=2/second=8`、树预算 16、
深度 6、history span 8/history-chain，3 条 mixed 提示各生成 512 token：

| 模式 | 聚合 tok/s | pipeline cycles | 块调用 / 完整接受节点 | 融合 final 调用 |
|---|---:|---:|---:|---:|
| 并行树，不提交块 | 58.97 | 1,578 | 0 / 0 | 0 |
| 接管波前＋块提交，root readout 未合图 | 21.52 | 3,658 | 208 / 1,248 | 0 |
| 接管波前＋块提交，root final 与 suffix 合图 | 21.46 | 3,658 | 208 / 1,248 | 208 |

同一块提交版本中，融合与未融合路径三条提示的输出 ID 完全一致；但两者都未
通过对并行树单独模式的全量输出等价检查：前两条提示一致，第三条重复模式从
token ID 0 起不同（可见文本前缀相同，完整文本长度不同）。因此块提交目前仍
不是已证明的等价路径。吞吐与周期也显示合图没有实质收益：融合前后周期完全
相同，吞吐差异在测量噪声范围内。主要开销仍是提交后丢弃 suffix 波前，并以
`stage=0` 重建 continuation；块接受了 1,248 个节点却没有减少流水线周期。
下一优先级应是保留并推进已计算到块末端的后继波前，而不是继续压缩 final
post 的单次读回。

这轮只证明最终 post 行可以和 suffix rows 共用一张 causal graph 并完成 KV
交接；未证明各层 hidden/KV 逐位一致。该开关默认关闭。

之后启用 `LOOPSPEC_Q1_BLOCK_LEDGER_DIR` 时，新路径会在块行中记录
`launch_kind=post_parent_selection`、`takeover_root_stage`、
`takeover_suffix_rows` 和 `takeover_reused_rows`；运行指标中的
`q1_block_early_prefix_calls` 则计数成功进入接管路径的块数。可选的 final 合图
计数是 `q1_block_fused_root_final_calls`。实测表明只合并 final post 不会减少
cycle；后续应先修复块接受后 continuation 回到 stage 0、导致波前重灌的问题。

## 复测

在仓库 `LOOPSPEC` 目录内运行，`--gpu` 和 `--port` 换成空闲资源：

```sh
FLASHINFER_WORKSPACE_BASE=/tmp PYTHONPATH=. .venv/bin/python \
  scripts/benchmark_q1_tree_memory.py \
  --gpu 9 --port 35140 --model models/huginn-0125 \
  --first 2 --second 8 --modes online16 --lengths 512 --rounds 1 \
  --prompt-set mixed --tree-depth 6 --breadth 4 \
  --history-span 8 --history-chain --save-output-ids \
  --raven-parallel-tree --output results/raven_parallel_tree_recheck
```

块提交原型把 `--modes online16` 改为 `online16commit`；其后继波前复用
现已默认开启。不要将这组与树单独模式的速度混为同一个配置。

## 2026-09-30：bonus wavefront 与提交后续接原型

新增的 Raven bonus 路径不借用 Ouro 的 q2 overlap：q1 树在原树验证时额外
缓存块末端 bonus 和其 q1 子节点的 hidden/KV。候选 lane 先挂在块 lane 上，
不在块验证前复制前缀或额外发射；只有块完整接受、bonus token 匹配、绝对
index/context 均匹配时，才把两级缓存节点的 pre/core/post role KV 安装到新
lane。安装时要求父游标长度等于 `prefill_len + lane.index`，不符就报错，不
静默复用错位 KV。下一轮通过常规 q1 cache 结果消费，子 lane 与父 lane 仍按
pipeline ancestry 错峰。

块提交后的接续现在对部分接受和完整接受都查找下一 token 的已前进 lane；
必须同时匹配 token、绝对 index 和完整 token context。executor 再验证所需
role cursor 的长度，并检查延迟 KV 映射拷贝可否重挂到提交后的块根。只有所有
检查通过才 reparent；否则仍从 stage 0 重建。延迟拷贝会改指向新父游标，避免
分支逻辑重挂后仍从旧 speculative parent 读 prefix。

CPU 回归覆盖了 bonus 成功/拒绝、`step_size=1` 和 `step_size=2` 的缓存提升，
以及部分接受时匹配 continuation 的复用；全套测试为 88 项通过、11 项跳过。
本轮还没有 GPU 生成验证：首轮 GPU 8 候选被旧 CLI 限制提前拒绝（限制已修复）；
GPU 9 对照和之后 GPU 8 候选重试都在模型装载阶段因显存不足退出，因此不能把
这个原型报告为已验证正确或提速。运行日志在
`results/raven_bonus_wavefront_mixed64_20260930_gpu8_retry1/online16commit/server.log`；
对照装载失败日志在
`results/raven_bonus_control_mixed128_20260930_gpu9/online16commit/server.log`；
待有可用显存后，用下列选项与无 bonus 对照，优先核对 token IDs、bonus
promotion 计数和 block continuation reuse 计数，再看吞吐：

```sh
FLASHINFER_WORKSPACE_BASE=/tmp PYTHONPATH=. .venv/bin/python \
  scripts/benchmark_q1_tree_memory.py \
  --gpu 8 --port 36330 --model models/huginn-0125 \
  --first 2 --second 8 --modes online16commit --lengths 128 --rounds 1 \
  --prompt-set mixed --prompt-limit 2 --tree-depth 6 --breadth 4 \
  --block-min-tokens 5 --history-span 8 --history-chain \
  --raven-parallel-tree --save-output-ids \
  --block-bonus-prefetch --block-bonus-wavefront --block-bonus-tree-cache \
  --output results/raven_bonus_wavefront_recheck
```

## 结果目录

- `results/huginn0125_raven_parallel_tree_smoke_20260929_gpu9/`
- `results/huginn0125_raven_parallel_tree_mixed512_20260929_gpu9/`
- `results/huginn0125_raven_parallel_tree_arithmetic512_20260929_gpu9/`
- `results/huginn0125_raven_parallel_block_512_20260929_gpu9/`
- `results/huginn0125_raven_parallel_block_subtree_512_20260929_gpu9/`
- `results/huginn0125_raven_parallel_block_d14_256_20260929_gpu9/`
- `results/huginn0125_raven_parallel_block_d14m10_256_20260929_gpu9/`
- `results/huginn0125_raven_parallel_block_subtree_mixed128_20260929_gpu9/`
- `results/huginn0125_raven_parallel_block_subtree_arithmetic512_20260929_gpu9/`
- `results/raven_q1block_takeover_online16commit_retry1_20260929_gpu8/`
- `results/raven_q1block_fusedroot_smoke_retry1_20260929_gpu8/`
- `results/raven_q1block_fusedroot_mixed512_20260929_gpu8/`
- `results/raven_q1block_fusedroot_treesamegpu512_20260929_gpu8/`
