# Raven：额外 K 进入块 KV 就绪窗口、q2 延后读回消融

## 结果与建议

额外 K 已从块提交之后移入块本体角色就绪窗口。逐角色 KV producer event、
私有状态和最终发布仍然分开：提前计算不授权 token，完整块及父级 final 仍是
发布边界。它解决的是“必须等完整块提交才能启动后继计算”的调度屏障，
而不是用 q1 匹配代替完整验证。

GPU6，huginn-0125、S32/K2/q2第8批，mixed两提示，每提示64/256 token、
ignore EOS、greedy；树16/depth6/breadth4/support1/history-span8，门槛2，
块min/max5，bonus三项、late takeover、bulk KV、stage0复用、private目标六周期、
NO_COPY/ASYNC_K/ASYNC_Q2/FUSED_K/ASYNC_SPLIT开启；净周期门控关闭做机制消融。
沿用上一轮提示、请求顺序和树参数，不拿不同输出长度当公平对照。

关闭事件诊断，两轮；每长度四请求，周期为合计：

| 路径 | 64 tok/s | 64周期 | 256 tok/s | 256周期 | 256 q2首次读回等待秒 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 上轮额外K在块提交后 | 42.86 | 268 | 40.23 | 844 | 2.658 |
| 额外K移到块角色窗口 | 42.72 | 268 | 42.71 | 844 | 1.242 |
| 再把q2 CPU读回延后至普通图发射后 | 41.87 | 268 | 41.23 | 844 | 1.893 |

额外K前移的256吞吐比提交后版本高约6.16%，并把q2首次消费等待缩短约53.3%。
但64没有改善，256也只是接近此前无额外K的42.03 tok/s，尚未超过仅q1树的
60.28 tok/s短测。独立服务器、非交错两轮，不声称统计显著或全量benchmark结论。

周期保持844：前移的是同样的第二批K，既没有多加第三批，也没有少验证。
本轮收益主要是提前量在时间线上更容易被覆盖，而不是进一步减少周期。
q2延后读回目前没有额外收益，建议`ROLE_WINDOW=1`、`Q2_LATE_READ=0`继续探索；
两个新增开关仍默认关闭，不更改默认最优配置。

## 额外 K 的依赖与生命周期

1. 在块验证之前先发第一批K，保留上一轮的精确continuation选择和私有alias。
2. 块本体计划为每个有效core角色创建就绪事件。分配/写入shadow KV映射不
   表示KV值已完成；事件由真正的角色图完成后记录。K合图内采用保守组完成事件。
3. 第二批队头例如stage24，需要块尾父节点的core24/25前缀。这些普通父级角色
   尚未完成，但块shadow已经计划计算。要求每个来源角色存在、绝对prefix末端
   等于`prefill_len + head.index`，并有事件；否则安全退回提交后额外K路径。
4. 在私有队头的未来角色timeline中fork该shadow的前缀，**不移走shadow槽所有权**。
   私有DECODE图分别等待第一批状态、normal reservation/staging和每个父KV事件，
   再执行同一K批次；其他行仍检查物理父级KV及stage。
5. 容量裁剪时保证该队头在有效批次中；将被直接reparent的队头不跨q2端点，
   也不先创建将无法执行的未来游标。剩余循环数、步长、端点均从schedule派生。
6. `pending.private_window_job`持有消费者。无论完整接受、部分接受、拒绝还是
   丢弃，块转移/释放KV和shadow request row之前都插入消费者GPU完成fence。
   不能先回收shadow映射再让私有图读它，也不能双重释放借用的前缀槽。
7. 额外批次使用同周期第二批额度，提交后不会再发第三批。完整匹配后通过原有
   token/context/绝对index及逐角色KV发布校验接续；子lane仍逐父final解锁。

因此本路径仍是普通波前＋异步私有计算，未改成仅树驱动的串行生成。

## q2 延后读回

新增原型把CPU q2首次消费从周期开头搬到普通pre/core/post及决策拷贝发射之后，
让无依赖普通行先提交到GPU。私有state/KV的GPU event依赖不变；不是取消等待。

若q2与q1不同，读回后仍按原去重/容量/完整context规则出生替代子lane，并在
同一周期独立执行它的pre、K个core和q1 post，再与普通结果一起交给pipeline。
不把stage0替代推迟到下一周期，不新增pipeline cycle。出生仍是猜测，不是提交。

普通decision batch此时尚未被CPU消费，原`DecisionReadback`仅支持一批未读结果。
因此晚出生q1使用独立GreedyDecisionPolicy/pinned host/event，不复用普通读回。
并在普通final结果解析前刷新runtime副本中的q2 token，避免小S/K模型final读到
旧的None。sampling或纯EchoGreedyDecisionPolicy不支持此原型，启动时明确拒绝。

GPU样例的q2替代出生数始终为0。真实替代的同周期调度由CPU模拟覆盖；另在GPU6
跑了真实CUDA决策读回测试，确认晚出生q1返回22时，未读普通决策仍保持[1,2]，
且两份pinned storage不同。该测试的模型pre/core为mock，**不是加载实际模型的
q2不同token端到端验证**。此限制不能省略。

## 事件观测：重叠增多不自动等于吞吐提升

带事件诊断，一轮256、两请求：

| 路径 | private GPU任务跨度秒 | 与块窗口相交秒 | 与普通图相交秒 | 首state消费者GPU等待秒 |
| --- | ---: | ---: | ---: | ---: |
| 额外K在提交后 | 3.333 | 0.832 | 0.786 | 1.379 |
| 额外K在角色窗口 | 3.535 | 1.996 | 0.121 | 1.849 |
| 再延后q2 CPU读回 | 3.916 | 2.003 | 0.988 | 1.363 |

角色窗口组58/58次提前发射成功、510有效行，没有缺失父KV、遗漏事件、q2
deferred或stale；输出ID匹配。延后q2使普通窗口相交更多，但private任务跨度
也变长，吞吐下降。这与更多GPU工作同时排队/资源竞争相容，但这里只是CUDA
事件区间，不是SM占用率或kernel级profiler证据，不能直接断定唯一瓶颈。
时间范围可能重叠，不将各等待、跨度相加当作完整关键路径账本。

两轮角色窗口：private core8256、普通20196、块本体2320，总core行仍30772。
上轮提交后：private8392、普通20060、块2320，总量相同。未以跳验证减行提速。

## 开关、测试与记录

在上一轮BLOCK_CORE_GROUP/BLOCK_WINDOW/EXTRA_K设置上添加：

```sh
export LOOPSPEC_RAVEN_PRIVATE_ROLE_WINDOW=1
export LOOPSPEC_RAVEN_PRIVATE_Q2_LATE_READ=0  # 当前推荐；1仅用于独立消融
```

ROLE_WINDOW要求BLOCK_WINDOW、ASYNC_K及独立私有图；Q2_LATE_READ要求ASYNC_K/
ASYNC_Q2和原生GreedyDecisionPolicy。ASYNC_TIMING默认0，本轮性能组显式关闭。

CPU回归144 passed、12 skipped、17 subtests passed。新增覆盖：S32/K2与S24/K3
精确借前缀、全部producer事件、缺来源/跨q2队头不fork、不提前发布、释放先GPU
fence；S8/K2、S24/K3、S32/K2真实不同token的模拟q2分枝，同周期出生且总周期
与旧顺序一致；真实birth helper执行恰好K个core、不增加cycle、final比较同步
更新q2。独立CUDA读回测试在沙盒外GPU6额外1 passed。

实现位置：`raven_staircase.py`、`request.py`、`executor.py`、`pipeline.py`。
新metrics包含role-window jobs/rows/skipped、late-q2 birth rows；保存run_config。

结果：

- `results/raven_role_window64_256_timing_gpu6_20261001`
- `results/raven_role_window64_256_r2_gpu6_20261001`
- `results/raven_role_window_lateq2_64_256_timing_gpu6_20261001`
- `results/raven_role_window_lateq2_64_256_r2_gpu6_20261001`
- `results/raven_role_window_lateq2_ownreadback64_256_gpu6_20261001`

前四组共24个正式请求输出ID与仅树配对一致；第五组是加入独立出生读回缓冲后
的四请求smoke，也匹配，64为41.53/134周期、256为40.69/422周期。独立缓冲
补修前后GPU样例均未实际出生替代，不将前四组当成已覆盖该修复的端到端证明。

下一步更值得研究的是动态限制第二批宽度/阶段，让它只推进将影响下一次块
final节拍的后继，并把普通q2/post的计算或读回与private端点更紧凑地编组。
单纯把CPU等待移后，或继续堆叠额外K，都可能增加竞争而没有有效提交收益。
