# Raven 私有阶梯：低风险消融与异步任务生命周期

## 范围

只修改私有阶梯的搬运、完成边界和资源生命周期；不改模型、树预算、自动机
更新、S/K 排程、q2 候选出生、块接受规则或逐父级 final 发布。保留 CUDA
graphs，Ouro 不启用本次 Raven 实验。新开关均默认 0。

**已经建立可非阻塞入队/轮询的任务 API，但流水线接点仍使用同步适配器。**
本轮没有实现或宣称私有阶梯与块验证的双流重叠。

## 低风险消融

GPU 6，huginn-0125，mixed 两提示各两轮，每请求 256 tokens，ignore EOS。
共同配置沿用 `raven_private_staircase_20260930.md`：S32/K2，q2 第八步，
16 节点、深6、breadth4、support1，块最小/上限5，私有推进6周期，q1 缓存
完整出生，普通混合深度 DECODE，净周期门控关闭。此次不是原生 SGLang 对比。

| 组 | NO_COPY | LIFECYCLE | COMPACT_READBACK | aggregate decode tok/s | 普通周期合计 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A：原有搬运 | 0 | 0 | 0 | 38.6109 | 728 |
| B：跳过重复搬运 | 1 | 0 | 0 | 38.6687 | 728 |
| D：仅生命周期 | 1 | 1 | 0 | 39.5843 | 728 |
| C：生命周期＋紧凑读回 | 1 | 1 | 1 | 39.6866 | 728 |
| B-refresh：同代码关闭生命周期 | 1 | 0 | 0 | 38.7295 | 728 |

五组共20次请求的配对 prompt ID 与 output ID 均完全一致。共同有116次私有 build、
11872 私有 core rows、1360 私有 core launches、676 次私有发布、320 次 q1
缓存出生；普通 recurrent rows 16580、块/私有 target core rows 14192。
树调用122、接受934、块接受580。周期统计**不含私有推进内部执行批次**，
吞吐包含这些开销，不能把普通周期数当作总 GPU 工作量。

### 搬运消融结论

这里只去掉 DECODE 已写入**同一私有 bank 槽**后，末尾再 clone hidden /
injected，然后 copy 回原槽的冗余操作。初始隔离公开状态的私有复制仍保留。
四请求合计跳过 2456 次 snapshot clone、2456 次 writeback copy。

A → B：snapshot 主机耗时 0.03375 → 0.00008 秒，install 0.02895 → 0.00052
秒。但私有 build 总耗时 8.971 → 8.965 秒，吞吐只增加0.15%。没有证据表明
这项搬运是主要瓶颈。保持 opt-in，不将微小变化写成稳定加速。

### 事件与读回结论

| 四请求累计，秒 | A | B | D | C |
| --- | ---: | ---: | ---: | ---: |
| 私有 build，总主机 elapsed | 8.9712 | 8.9645 | 8.3740 | 8.3561 |
| prepare | 0.0896 | 0.0919 | 0.0855 | 0.0841 |
| DECODE enqueue | 0.9442 | 0.9677 | 0.3545 | 0.3396 |
| 等待完成 | 7.8589 | 7.8884 | 7.8731 | 7.8804 |
| q2 readback | 0.0138 | 0.0141 | 0.0160 | 0.0015 |
| private publish（build 外） | 0.5065 | 0.4974 | 0.4875 | 0.4672 |

这些是 CPU enqueue / wall 时间，**不是 GPU kernel 时长**；等待时间还取决于
任务发射时已有的排队计算。新增指标不额外插诊断同步。生命周期快照校验、
事件创建和紧凑打包包含在 build 总时长，不全部包含在 enqueue 子项。

C/D 的116个任务均 prepared/enqueued/completed，stale/discarded 均0。
C 将 q2 choices 按行索引打包成一个 GPU tensor，一次异步 D2H 到 pinned
CPU buffer；记录的完成事件覆盖这个 D2H，之后一次 CPU `.tolist()`。
有112个任务产生 q2 读回，其余4个未跨 q2。D → C 吞吐只增加约0.26%，
不能将其夸大为主要性能改进。

C/D 相比最早 A/B 高约2–3%，但 GPU 等待并未减少，也没有减少工作或普通
周期；先后运行、主机发射环境及执行函数重构可能影响比较。因此补跑重构后
关闭生命周期的 B-refresh：38.7295 tok/s，build8.9715秒，enqueue0.9742秒，
wait7.8976秒。D/C 相比这个同代码对照分别高2.21%/2.47%；观察到的差异仍
在主机发射而非 GPU 等待上。属于小规模短测观察，不认为已证明稳定加速，
更不解释成双流重叠或减少目标计算量。提示有重复尾部，块主要完整接受，
不能推断全量任务、其他循环数或采样模式性能。

## 生命周期与安全边界

`raven_private_task.py` 定义 generation、immutable lane/cursor snapshots、
producer stream、ready/done events、GPU 输出/CPU pinned 缓冲的所有权。
`raven_staircase.py` 实现：

```text
prepare → enqueue → complete → provisional stage/state installed
                                     ↓
                            parent final + all-role validation → publish

prepare / enqueue / failed → discard_pending → event ready → discard
```

- `prepare(head, following)`：按现有 S/K 和 q2 容量约束规划并隔离整段链。
  冻结 token、绝对 index、完整 context、父级、stage/state 及逐角色游标结构；
  GPU ready event 覆盖准备时的私有复制。逻辑 stage 不提前改变。
- `enqueue(task)`：发射原有混合深度 DECODE 图，不同步读回或发布。一次只有
  一个 active generation，同一 producer stream；重复发射拒绝。
- `complete(task, wait=False)`：事件未完成返回 None，不同步。完成后校验输入
  identity 及 enqueue 后的游标 topology；`wait=True` 等待此任务的 event，
  不调用整流 `synchronize()`。只安装私有临时进度，不授权最终输出。
- `publish(lane, parent, prediction)`：仍必须父级最终 token、完整前缀和所有
  必需角色 KV 满足既有检查；任务未完成时禁止 publish/view/re-quarantine。
- `retain` / `discard`：GPU 或异步 D2H 未完成时同时 pin 公开借用槽、私有
  alias、原始/私有 hidden 槽和 readback buffers。完成后才恢复借用所有权并
  回收新增槽，沿用原来的叶到根清理。完全剪掉的任务可取消；有活跃消费者
  时禁止整任务 discard，因为 in-place 私有 hidden 不能回滚到旧进度。
- stale identity 或部分提交异常失败关闭，不安装/发布并继续 pin 资源；必须
  在剪掉全部任务消费者后显式 discard。不能让失败状态继续作为活跃 lane。

快照的 KV 校验是 CPU 游标 identity/seq_len/topology，**不是 GPU KV 数值校验**。
本轮 GPU 请求基本完整接受；取消、部分提交失败、过期签名、借用槽恢复由 CPU
专项测试覆盖，尚不能替代真实困难拒绝路径的 GPU 压力测试。

## 当前集成方式与下一步

开启 LIFECYCLE 的 `build()` 目前依次 prepare/enqueue/complete(wait=True)，
之后原 executor 发布已经得到 final 授权的队头，其他链段逐父级 final 发布。
这验证接口与所有权，但仍在块提交后的关键路径等待。

**现有普通 DECODE 图不是可重入的：** graph upload payload、state_input/output
slots、模型 scratch、输出 logits、attention metadata 和 DecodeBatchPool 为共享
可变缓冲。只增加一条 CUDA stream/event 会产生数据竞态；当前接口直接拒绝
第二条流和未完成任务期间的普通 cache view。

下一步按顺序：

1. 给私有任务独立的 graph inputs/outputs、attention scratch 和 BatchPool
   staging，模型权重可共享；bank 状态槽、角色 KV 映射继续逐任务隔离。确认
   allocator/attention backend 不暗中共享可变捕获状态。
2. 在对应父级 KV ready event 后 enqueue 私有任务，让无依赖的普通波前和
   块验证继续运行；只在首次消费该私有进度时等待完成。
3. 分开测 compute、overlap、consumer wait 与普通/私有所有工作计数，确认
   TPS 改善，不把 host 函数变短或私有批次隐去解释成计算节省。
4. 增加真实块部分拒绝、任务取消和多 generation 连续运行的 GPU 验证；再
   考虑多任务、图合并、预分配紧凑读回 arena 等开销优化。

开关（均默认0；COMPACT_READBACK 需要 LIFECYCLE，生命周期需要 DECODE）：

```sh
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_NO_COPY=1
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_LIFECYCLE=1
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_COMPACT_READBACK=1
```

完整 CPU suite：122 passed，11 skipped，12 subtests passed；`git diff --check`
及本次修改文件 compileall 通过。CPU 生命周期测试用 fake events，未检查 GPU
状态；真实模型测试在指定 GPU6、非沙盒环境运行，所有下载/服务子进程清除代理。

结果目录（每组保存 run_config、summary、逐请求 prompt/output IDs 和块账本）：

- `results/raven_staircase_copy_ab_a_gpu6_20260930`
- `results/raven_staircase_copy_ab_b_gpu6_20260930`
- `results/raven_staircase_lifecycle_only_gpu6_20260930`
- `results/raven_staircase_lifecycle_compact_gpu6_20260930`
- `results/raven_staircase_copy_ab_b_refresh_gpu6_20260930`
