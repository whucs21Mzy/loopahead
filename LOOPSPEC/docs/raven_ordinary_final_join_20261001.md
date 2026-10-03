# Raven：只补落后普通行，然后同批完成 final

2026-10-01；原型默认关闭，不替换既有配置。

## 路径与正确性边界

新增 `ordinary_patch.py` 的纯计划器及普通执行入口。输入必须是已有、
真实 state-bank/KV 的普通 lane，不新建 shadow branch，不制作目标块
快照，也不通过 q1 预测伪造 final 授权。

收紧版本 `LOOPSPEC_RAVEN_ORDINARY_PATCH_POLICY=final` 要求：

- 父 lane 本周期确实将执行最终 K 个 core 阶段。
- 子链父分枝、绝对 index、input token、完整 context 均匹配 q1 主链。
- 子链至少3行、最多配置行数，处于同一真实 stage；不混入 q2 备选分枝。
- 预算能在本周期完全追平父级；不是只推进一点再让下一轮继续等待。
- 所有新增阶段不经过任何 q1/q2/final readout。q2 已经过或留在原普通路径，
  不能跳过 q2 决策/出生；末级 core/post 仍由原普通批次完成。
- 每批的外部父级每个 core 角色 KV 必须真实就绪，游标长度等于该行实际
  绝对位置，且无未完成的 fork upload。缺角色/错位置直接不发射。

只给该子链执行确实缺失的 core 迭代，沿用 `recurrent_cycle()`、原生
DECODE CUDA Graph、同 stage 因果 KV 映射及自己的隐藏状态槽。按成功
提交的实际图更新 stage，然后子链加入原来必须执行的普通宽批次。
父级最终预测仍逐行授权；拒绝时沿用普通分枝剪除和 q2/final 回退。

例如 S32/K1，父 stage31、三行子链均 stage28：

| 步骤 | 父 lane | 子链 | 执行形式 |
|---|---|---|---|
| 补算1 | 不重复计算 | 28→29 | 3行普通 core 图 |
| 补算2 | 不重复计算 | 29→30 | 3行普通 core 图 |
| 补算3 | 不重复计算 | 30→31 | 3行普通 core 图 |
| 原普通批次 | 31→final | 31→final | 同一普通 core/post 批次 |
| 提交 | 父 final | 按父 final 逐条检查 | 原普通提交路径 |

这里最后一级是**加入已有批次**，前面的补算仍有额外小批次发射，不能
宣传成“所有新增迭代已经融合成一张图”或零额外 GPU 成本。顺序迭代有
hidden 依赖，不能简单把同一行的几个 stage 当成独立 batch 行。
q1 树先在独立 stream 排队，补算位于正常 role 窗口中；没有新增 CPU
logit 读回。这个排队顺序允许与树工作重叠，但尚未用 profiler 证明收益。

计数：`raven_ordinary_patch_core_rows/core_launches` 包含所有补算，
`ordinary_core_graph_launches` 也包含这些发射；不会通过只报调度周期隐藏
额外计算。`joined_final_rows` 是补算后进入普通 final 的行，不是已经接受
的 token；授权提交仍看 `raven_ordinary_causal_batched_commits`。
`aligned_rows` 是各补算批次结束后的同级边计数，可能重复，非独立节点数。
`host_seconds` 统计选出计划后的校验、排队和元数据维护，不含计划器时间，
也不是 GPU 完成时长。

## 第一轮被否定的方案：持续小批次追赶

先试了 `PATCH_POLICY=bounded`：父级接近 final 后，每周期允许1/4批次，
不要求一整段立即追平。GPU6、huginn-0125、S32/K1、q2D16、树16/深度6、
出生6、门槛2、q1 branch-local top4/history8，忽略EOS，同卡顺序执行。
两提示 arithmetic/technical，各64/256-token各一轮；每请求自动机重置。

| 两请求合计 | 无补算 off | bounded1 | bounded4 |
|---|---:|---:|---:|
| 64-token tok/s | 54.224 | 50.521 | 37.015 |
| 256-token tok/s | 108.586 | 84.750 | 65.237 |
| 64总调度周期 | 193 | 173 | 161 |
| 256总调度周期 | 269 | 260 | 256 |
| 64实际普通core发射 | 193 | 271 | 483 |
| 256实际普通core发射 | 269 | 439 | 850 |
| 64普通core行（包含补算） | 5794 | 5528 | 5570 |
| 256普通core行（包含补算） | 17735 | 17789 | 17851 |
| 64额外core发射 | 0 | 98 | 322 |
| 256额外core发射 | 0 | 179 | 594 |
| 64 q1拒绝 | 3 | 5 | 8 |
| 256 q1拒绝 | 3 | 5 | 8 |

全部8对候选完整ID一致，目标块/快照/目标core均0。但减少周期被小宽度
图发射吃掉，且早期分枝选择发生变化。因此明确不推荐 bounded 策略；
保留仅用于复现负结果，不设置为默认。

数据：`results/raven_ordinary_patch_smoke_gpu6_20261001/comparison.json`。
该历史运行尚无 policy 元数据，实际行为等同当前 `bounded`。原始结果不改写。

## 收紧后的 final join 测试

三臂 off/join1/join4；join1/4 只允许预算内能完整追平的子链，最少3行，
最大6行。各64/256/512-token，两提示各两轮，固定所有树/模型/更新配置。

| 每臂每长度4请求 | off | join1 | join4 |
|---|---:|---:|---:|
| 64 tok/s | 55.215 | 55.056 | 54.929 |
| 256 tok/s | 107.833 | 99.466 | 99.068 |
| 512 tok/s | 114.279 | 112.326 | 109.824 |
| 64周期 | 386 | 382 | 382 |
| 256周期 | 538 | 538 | 538 |
| 512周期 | 734 | 734 | 734 |
| 256 core发射 | 538 | 614 | 614 |
| 512 core发射 | 734 | 898 | 898 |
| 256新进入普通final行 | 0 | 432 | 432 |
| 512新进入普通final行 | 0 | 948 | 948 |
| 256实际同批额外提交token | 696 | 772 | 772 |
| 512实际同批额外提交token | 1524 | 1688 | 1688 |

候选24/24对完整ID一致，每长度三个臂q1拒绝均6、q2拒绝0。新进入final的
432/948行大于实际增加同批提交的76/164，不能把该计数冒充周期收益。
join4没有多发射，实际遇到的合格 live 父子 gap 均1，行为与join1相同。
减少单段提交间隔却未减少长输出总周期，不能将吞吐差异宣称为正收益。
数据：`results/raven_ordinary_final_join_gpu6_20261001/comparison.json`。

## 再次定位：已提交父级不在 live lanes 中

上述选择器只识别 live 父级。父级 final 提交、被移出 live lanes 后，
真实最终KV仍可用，但待提交队头未被纳入计划；继续只处理live间的边，
会把等待留给新队头。新增独立消融 `PATCH_POLICY=frontier`，在上述
路径之外允许与**最新已提交 final**精确匹配的队头。

记录包含父分枝、下一绝对index、实际final token与完整已提交前缀，
不是从q1猜测父级结果；不覆盖还在live内的父级。匹配后仍逐批核对
外部父角色KV，再补真正缺失的core，最后加入普通final批次。
不把已提交父级重新计算，也不重建stage0 lane。记录只在开启补算时维护。

独立 off/front1/front4，各长度两提示两轮，完整ID共24/24对一致：

| 每长度4请求 | off | front1 | front4 |
|---|---:|---:|---:|
| 64 tok/s | 56.652 | 53.170 | 54.139 |
| 256 tok/s | 110.118 | 94.082 | 96.141 |
| 512 tok/s | 121.607 | 108.850 | 109.479 |
| 64周期 / q1拒绝 | 371 / 5 | 382 / 6 | 382 / 6 |
| 256周期 / q1拒绝 | 508 / 4 | 547 / 6 | 547 / 6 |
| 512周期 / q1拒绝 | 719 / 5 | 700 / 4 | 700 / 4 |
| 512 core发射 | 719 | 1012 | 1012 |
| 512 补算core行 | 0 | 1828 | 1828 |

不是吞吐正结果，不能将512少19周期全部归于补算，其中少一次q1拒绝。
同样拒绝次数的 arithmetic 首轮512，191→190只少1周期，但普通发射
191→268，说明单队头补算仍主要加快局部提交、增加发射。front4与front1
实际执行一样，扩大单链预算没有额外效果。真实外部父KV检查无skip，
因此本轮不是“没触发/全被KV门控挡住”的假阴性。
数据：`results/raven_ordinary_frontier_join_gpu6_20261001/comparison.json`。

## 第四轮：多段落后行合并为一批普通补算

`PATCH_POLICY=wide` 不再为每条子链单独发射。保持每行自己的真实stage，
把多个已就绪 q1 cohort 编成一张异构 stage 普通 core 图；预算48行、
每周期1/2个 K 批次。随后进入原普通宽批次，仍不跨 readout、不发射目标块。

同一张图可以包含 stage28 的三行和 stage27 的两行。后两行用其父级
**已经算完的 stage27 KV**，不是当前正在运行的父级stage28结果。
同stage父子则使用原生 causal batch KV producer。K>1还区分当前offset
与已执行offset，不能把未来offset会产生的KV当成已就绪。新增对应CPU测试。
实际native图按阶段逐个读写自己的hidden，所有额外core仍计入总发射与工作。

这版不再要求至少3行且立即final：真实落后的一两行可与其他行一起摊销。
只选q1因果边及真实提交根，不混入q2备选节点本身；q2/final读出与拒绝回退
继续由原普通周期处理。

独立 off/wide1/wide2，各64/256/512-token，两提示两轮，同卡串行：

| 每长度4请求 | off | wide1 | wide2 |
|---|---:|---:|---:|
| 64 tok/s | 54.232 | 46.095 | 42.113 |
| 256 tok/s | 107.988 | 97.007 | 84.744 |
| 512 tok/s | 114.982 | 109.529 | 106.344 |
| 64调度周期 | 386 | 325 | 294 |
| 256调度周期 | 538 | 474 | 427 |
| 512调度周期 | 734 | 646 | 592 |
| 256实际core发射 | 538 | 925 | 1231 |
| 512实际core发射 | 734 | 1271 | 1748 |
| 256普通core行（包含补算） | 35851 | 39480 | 38553 |
| 512普通core行（包含补算） | 67985 | 70665 | 69057 |
| 512额外补算core行 | 0 | 21033 | 36614 |
| 512实际额外同批提交token | 1524 | 1661 | 1657 |

全部24/24对候选完整ID一致，实际目标块、目标core、快照均0。所有版本
保留原生CUDA Graph，目标循环S32、K1/q2D16、树节点/深度/更新策略不变。
wide1的256/512有7/9次KV gate skip，整次补算批次安全不发射；wide2无skip。
没有把缺失KV当成已就绪，也没有从stage0重建以凑指标。

wide2的512周期少19.35%，但实际core发射多138.15%，普通core行还多1.58%，
TPS低7.51%；这不是正性能结果。独立新增批次降低了readback/提交轮数，
却增加了图发射、staging和GPU执行成本。不能声称已证明其中每项的耗时
占比，也不能把它等同于重新用GPU profiler确认了资源争用。

特别注意，`first_reject` 统计**所有计算的final候选**，包括随后被父级
拒绝剪除、未实际提交的后代；wide模式计算更多这类final，本轮该指标
升高不等于已提交q1草稿质量同比下降。不能直接把每个增加的拒绝乘15
解释为额外等待；后续需增加已提交路径专用接受/拒绝账本。本轮只证明
调度周期下降和完整ID相同，未隔离数值/latent RNG/分枝选择的影响。

数据：`results/raven_ordinary_wide_patch_gpu6_20261001/comparison.json`。

## 结论与下一步

本轮四个原型都未获得稳定吞吐收益，不替换最优无补算配置。
它们明确分离了：真实缺失core补算、普通同批final授权、目标执行和
shadow/KV发布。普通路径确能降低提交轮数，但单阶段小图发射仍昂贵。

下一步不是扩大每周期补算数量：应先审计已提交路径的真实推进收益，
过滤没有降低后继完成期限的补算，再对有收益的连续迭代复用一张多步
普通图，减少重复staging/graph replay。该图需要维持各阶段真实KV映射、
K-offset因果顺序及原生行数数值路径；不能填充或跳过readout来实现。

## 开关与复现

```sh
env LOOPSPEC_RAVEN_CAUSAL_BLOCK_ARMS='off join1 join4' \
  sh scripts/run_raven_causal_block_policy_ab.sh 6 results/final_join_new 2 '64 256 512' 2
```

手动入口要求 `LOOPSPEC_RAVEN_ORDINARY_CAUSAL_WIDE=1`；正常直接启动使用
`LOOPSPEC_RAVEN_ORDINARY_CAUSAL_START=always`。新开关：

```text
LOOPSPEC_RAVEN_ORDINARY_PATCH_BATCHES=0   # 默认关闭；1/2/4仅是实验预算
LOOPSPEC_RAVEN_ORDINARY_PATCH_POLICY=final
LOOPSPEC_RAVEN_ORDINARY_PATCH_ROWS=6
LOOPSPEC_RAVEN_ORDINARY_PATCH_WINDOW=6    # bounded用的近末级窗口，单位K批次
```

多stage补算复现：

```sh
env LOOPSPEC_RAVEN_CAUSAL_BLOCK_ARMS='off wide1 wide2' \
  sh scripts/run_raven_causal_block_policy_ab.sh 6 results/wide_patch_new 2 '64 256 512' 2
```

wide臂固定 `PATCH_POLICY=wide`、rows48、window32、batches1/2。四轮实验
共同保留 `PATCH_BATCHES=0` 默认；不要将这些负结果当成推荐启动命令。

保留目标块允许配置时，已有 pending 块存在则不补算，不触碰私有推进/K
合图路径；本轮性能对比关闭目标块，以隔离普通补算本身。不是已经证明
和所有其他实验开关的任意组合均兼容。

final阶段新增21项CPU测试；全套264 passed、13 skipped、20 subtests passed。
frontier阶段另加7项精确final匹配及不覆盖live父级测试，完整回归另行记录。
wide阶段再加6项多stage与K-offset依赖测试；全套277 passed、13 skipped、
20 subtests passed。真实GPU数值与速度只覆盖S32/K1。
四轮共80对候选请求完整输出ID一致，均达到指定长度。测试服务已退出，
沙盒外检查GPU6空闲，无本轮服务残留；未操作其他卡上的现有作业。
覆盖不同S/K、预算、readout边界、stage不虚增、上下文/分枝匹配、外部父
KV就绪、实际额外core计数及最终批次端点调整。实际GPU仅S32/K1；CPU
一般性不等于所有模型级数已得到数值或性能验证。未做3k或全量任务测评。
