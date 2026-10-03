# Raven：目标块计算放置与补流水线成本实验（2026-09-30）

## 结论

本轮降低了**独立块路径**的工作量和 KV 映射整理成本，没有消除尾部依赖。
同提示、同输出 ID 的短测中，64-token 吞吐提高 6.19%，256-token 提高
10.40%。普通波前与块路径的 core 行计算之和不变，外层周期数也不变。
因此不能写成“总模型 FLOPs 减少”或“块已进一步减少流水线周期”。

这里的基线是上一版带块融合实现，不是原始 LoopSpec，也不是原生 SGLang
自回归。没有在本轮重新执行后两者，不能据本表声称已经超过它们。

## 实现

### 1. KV 槽位批量读回与稀疏安装

`LOOPSPEC_RAVEN_BLOCK_BULK_KV=1`：先汇总所有需要转移的 cached role KV
槽位，一次 GPU gather/to-list；在任何所有权转移前校验 source cursor 的
位置边界和 owned slot。保留逐 cursor 的 CPU 所有权转移，汇总目标映射后
一次稀疏 scatter 安装。拒绝重复目标位置。

这是映射操作的优化，不跳过模型层，也不弱化最终 token/context/KV 校验。
64-token 消融中只开此项为 38.05 tok/s，基线 37.83，只有约 0.59% 改善，
不能把 CPU KV 读回单独当作主要吞吐瓶颈。

### 2. 延后 takeover，复用根 final 周期中的普通后继推进

`LOOPSPEC_RAVEN_Q1_BLOCK_LATE_TAKEOVER=1`：仍在原来的位置通过收益门控，
但不马上预发射私有块，也不暂停对齐的 suffix lanes。根的 final 周期让
整个普通波前照常前进 K 步，随后用 **live** suffix 的最新 stage/hidden/KV
构造目标块，只补尚未完成的角色。

原路径：

```text
授权块 -> 私有 prefix 提前发射 / suffix 暂停 -> 根 final -> 块 tail / 后继 -> 提交
```

实验路径：

```text
授权块 -> 根 final + 普通 suffix 一起推进 K 步
       -> 读取最新 suffix 状态 -> 私有块补齐 + 既有尾链重叠 -> 最终校验 -> 提交
```

没有增加未授权的 fallback：已有拒绝决定仍阻止 consume；未通过父级最终
预测和完整 role KV 校验的子状态不发布。使用已有 S/K schedule，不硬编码
Ouro 四轮或者 Raven 32 轮。代价是牺牲原来的 prefix 提前发射窗口，因此
不能预设所有提示都更快。

### 3. 最终块长度与 q1 树深度解耦

`LOOPSPEC_RAVEN_BLOCK_MAX_TOKENS=5`：本轮仍使用 16 节点、深度 6 的 q1 树，
只把进入最终目标验证的前缀上限设为 5。完整 q1 accepted suffix 继续保留，
不进入目标块的节点交回普通波前；bonus 缓存从**新的**块边界切片。

这不是填充或截断生成输出。0 表示无限制；正值必须不小于配置的最小块长。
Raven 独立选项，不改变 Ouro 的目标块构造。

### 4. stage-0 已安装 q1 缓存的严格复用

`LOOPSPEC_RAVEN_REUSE_STAGE0_CACHE=1`：允许选择 stage=0 但已具有匹配
prefetched q1 state 的后继。除 token、绝对 index、完整 context 和 state
一致外，检查所有 q1 role cursors 的长度、pending copy 状态及本节点 owned
slot，再按原规则 reparent。无缓存的普通 stage-0 lane 不走这个分支。

**本轮 GPU 请求中该复用计数全部为 0。** 这一项只有 CPU 路径回归验证，
不能归功于它解释下面的实测收益，也不能宣称 stage-0 回填已经加速。

## 测试设置与范围

- GPU 6，`models/huginn-0125`；S=32，K=2，first=2，second=8。
- mixed 提示集中的前两个提示；64-token 各三轮，256-token 各两轮。
- ignore EOS、固定输出长度，保存实际 output IDs；decode tok/s 排除 prefill
  与初始预测。每次请求自动机按脚本在线更新，各组更新模式相同。
- 16 节点 q1 树、深度 6、breadth=4、支持门槛 1、最小块长 5、history span=8；
  branch-local q1 logits、bonus prefetch/wavefront/tree cache 同时开启。
- 尾链最多推进两条 lane，保留年轻普通波前；已开启现有尾链/块双流重叠。
- 为比较实际块成本，显式 `LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE=0`。
  这是强制块的机制消融，不是默认净收益门控配置的性能报告。
- CUDA graphs 保留；dense state/fused root final 关闭；未改 projection 或 attention。

两个提示在 ignore-EOS 后出现重复输出，适合隔离计算路径，但不能代表 GSM8K
质量或全量吞吐。此前第三个 mixed 提示在普通路径自身也出现随机首 token
差异，本轮未把它混入严格同输出的工作量对照。没有把真实随机初态改为零。

## 64-token 消融：六次请求汇总

| 配置 | tok/s | 周期 | 私有 core 行步骤 | 私有 core 发射 | cached KV 读回批次 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 上一版块基线 | 37.83 | 438 | 1,824 | 696 | 3,450 |
| 仅批量 KV | 38.05 | 438 | 1,824 | 696 | 30 |
| 再开 late takeover、stage-0 cache flag | 38.86 | 438 | 1,524 | 636 | 30 |
| 再将最终块上限设为 5 | 40.17 | 438 | 1,188 | 588 | 30 |

各优化组逐请求的全部 output IDs 均与基线一致，6/6。各组 q1 树调用数
均为 39、树图行数均为 624，q1 接受节点均为 249。

块调用均为 30。基线每块完整接受 6 个节点，共 180；cap5 完整接受 5 个
节点，共 150。剩余草稿保留给普通流水线，不是 q1 树质量下降。

ordinary recurrent rows 分别为 9,774 / 9,774 / 10,074 / 10,410，与私有
core 行步骤相加，各组均为 **11,598**。这里还不含 q1 树自身的工作。
私有工作下降主要是工作被合入普通批次，不能当作总计算量下降。

## 256-token 复核：四次请求汇总

| 指标 | 上一版块基线 | 批量 KV + late takeover + cap5 |
| --- | ---: | ---: |
| aggregate decode tok/s | 32.68 | 36.08 |
| 外层周期 | 1,060 | 1,060 |
| 块调用 | 116 | 116 |
| 块完整接受节点 | 696 | 580 |
| 私有 core 行步骤 | 7,552 | 4,824 |
| 私有 core 图发射 | 2,960 | 2,312 |
| 私有 post 行 | 804 | 692 |
| 普通 recurrent rows | 23,220 | 25,948 |
| 普通 + 私有 core 行步骤 | 30,772 | 30,772 |
| cached KV slot 读数 | 13,340 | 12,064 |
| cached KV 读回批次 | 13,340 | 116 |
| 块 consume 总墙钟秒 | 12.857 | 11.106 |
| 保留普通后继次数 | 112 | 112 |
| 保留普通后继平均 stage | 16 | 18 |
| stage-0 cache 实际复用 | 0 | 0 |

吞吐提高 **10.40%**；私有 core 行步骤降低 36.12%，私有图发射降低 21.89%。
四次输出全部与配对基线逐 token ID 一致，4/4；q1 树调用均为 122、树图
行数均为 1,952、q1 接受节点均为 934。

cap5 的块边界比基线提前一个 token，保留下来的普通 successor 也因此更早，
stage 18 vs 16 不能单独解释为同一 token 免费多推进一周期。周期不变说明
在这个请求中“少提交一节点”和“保留更靠前的后继”恰好抵消；尚未解决
长期 refill 依赖。块 consume 时间也会受 prefix 预发射窗口变化影响，不能
单独当作整段 GPU critical path。

## 新工作计数的口径

`raven_block_target_core_rows/launches/post_rows` 覆盖成功走到 committed
verification 返回的 prefix、tail 和 continuation 私有执行，包括这些执行
中未最终发布的候选行。普通 `recurrent_rows` 不包含它们。

它们不是整模型 FLOPs：未包含 q1 树内部所有角色，不包含 commit=False
诊断返回或异常丢弃路径的全部工作，也不度量 batch 宽度引起的不同硬件效率。
`cached_kv_readback_batches` 只统计块提交时 cached source slots 的读回，不是
整个系统的 CUDA 同步次数。详细计数保存在每组 `requests.json` 的 metrics。

## 回归与下一步

CPU：`pytest -q tests` 为 **96 passed，11 skipped，7 subtests passed**。
覆盖批量 KV 映射与原逐槽结果一致、错误所有权/位置拒绝、stage-0 完整 role
校验、late takeover 不绕过门控且使用周期后的 live state、目标块边界重划。
跳过的 CUDA 测试不算通过；GPU 短测只是以上述请求为范围的输出检查，不是
全模型、全部提示的逐层数值一致性证明。`py_compile` 和 `git diff --check` 通过。

当前新开关均默认关闭，保留旧路径以便 A/B。建议下一步：

1. 针对同一绝对 token 比较保留后继进度，定位每块之后首个尚未满足的
   parent-final/role-KV 依赖。目标是减少等待周期，而不是只增加提交节点。
2. 构造能真正触发 stage-0 ready-cache 的 GPU 回归，检查缓存接续是否省掉 q1
   重算；计数为 0 的当前测试不能说明它有效。
3. 再考虑依赖闭合的相邻 core role 图合并。先保留严格所有权和拒绝回退，
   不将“减少独立块图发射”误写为“消除了补流水线成本”。

## 复现最优实验配置

在 LOOPSPEC 目录运行以下命令；它会占用 GPU 6，结束后脚本关闭自己的服务器。

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    PYTHONPATH=. FLASHINFER_WORKSPACE_BASE=/tmp/echo-loopspec-flashinfer \
    LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_ADVANCE=1 \
    LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_FRONTIER_ADVANCE=1 \
    LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_MAX_LANES=2 \
    LOOPSPEC_RAVEN_Q1_BLOCK_NET_CYCLE_GATE=0 \
    LOOPSPEC_RAVEN_Q1_BLOCK_TAIL_OVERLAP=1 \
    LOOPSPEC_RAVEN_BLOCK_DENSE_STATE=0 \
    LOOPSPEC_RAVEN_BLOCK_BULK_KV=1 \
    LOOPSPEC_RAVEN_REUSE_STAGE0_CACHE=1 \
    LOOPSPEC_RAVEN_Q1_BLOCK_LATE_TAKEOVER=1 \
    LOOPSPEC_RAVEN_BLOCK_MAX_TOKENS=5 \
    .venv/bin/python scripts/benchmark_q1_tree_memory.py \
      --gpu 6 --port 46915 --model models/huginn-0125 --server-timeout 900 \
      --rounds 2 --lengths 256 --modes online16commit --first 2 --second 8 \
      --tree-depth 6 --raven-parallel-tree --tree-warmup-tokens 0 --breadth 4 \
      --min-history-support 1 --block-min-tokens 5 --history-span 8 --history-chain \
      --block-bonus-prefetch --block-bonus-wavefront --block-bonus-tree-cache \
      --prompt-set mixed --prompt-limit 2 --save-output-ids \
      --output results/raven_block_cost_cap5_mixed256_retest
```

配对基线将 BULK_KV、REUSE_STAGE0_CACHE、LATE_TAKEOVER 设为 0，MAX_TOKENS
设为 0，其余相同。64-token 消融改为 `--rounds 3 --lengths 64`。

结果目录：

- `results/raven_block_cost_baseline_mixed64_r3_gpu6_20260930/`
- `results/raven_block_cost_bulk_kv_mixed64_r3_gpu6_20260930/`
- `results/raven_block_cost_late_refill_mixed64_r3_gpu6_20260930/`
- `results/raven_block_cost_cap5_mixed64_r3_gpu6_20260930/`
- `results/raven_block_cost_baseline_mixed256_r2_gpu6_20260930_retry/`
- `results/raven_block_cost_cap5_mixed256_r2_gpu6_20260930/`

初次 256-token 基线目录（不带 retry）是修改中语法错误导致的启动失败，
已修复并重跑；不计入任何统计。以上有效测评服务器均已随脚本结束退出。
