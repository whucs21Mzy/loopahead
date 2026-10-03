# Raven POST合批与已接受状态批量物化

## 范围与正确性边界

承接 `joint_core_long_20261002.md`，保留固定8节点/depth6/reserve2/gate2、q1更新、最长后缀、共享core+K图、普通因果宽波前。不同循环总数/步长仍由schedule决定，不把S32/K8写死到合批逻辑。树仅提供q1候选，最终提交仍需要完整final验证。

两个独立开关，默认都关闭：

- `LOOPSPEC_RAVEN_JOINT_Q1_POST=1`：共享core完成后，推迟树post，合入本周期普通endpoint post。
- `LOOPSPEC_RAVEN_Q1_BULK_MATERIALIZE=1`：批量写已接受树路径的角色映射，批量scatter已计算的hidden/injected。它不是新的模型计算或更激进的接受策略。

POST capture由 `LOOPSPEC_RAVEN_JOINT_Q1_POST_CAPTURE=1` 控制，off/on臂捕获相同arena。目前只支持Raven、TP1/page1、DECODE树注意力、joined core、无旧块补算/私有阶梯；普通post宽度默认捕获到8，树宽沿用1/4/8。形状不支持或没有普通endpoint时回退原独立树post。

### POST生命周期

1. 完整q1 core完成，清除core-pending，另存post-pending；此时不记录model_done、不发布logits。
2. 普通post建立原有endpoint角色的cursor/views及state slots。合并图读取真实token/position bank，普通行按原因果映射读KV，树行只读其q1角色前缀和祖先节点。
3. 合并post完成后只推进普通cursor；树cursor仍保持原prefix，直到原有路径选择/所有权转移逻辑执行。
4. 在真正执行post的流上记录model_done，树选择流等待它。首个消费点有fallback flush，下一周期禁止遗留post-pending。
5. 图输出是graph-owned视图，当前单主树周期内必须完成普通决策与树选择后才能下一次replay；不把本原型扩展成无租约的跨周期缓存。

POST复用现有模型PostExecutor，包括Huginn正确的归一化；不写回core hidden或injected，避免改变下一循环的输入。

### 批量物化的实际范围

这次批量化的是 `finish_q1_tree` 中各角色已选物理槽ID写入，以及 `finish_prefetch_q1_tree` 中已选core状态写入bank。每条路径两次小元数据上传、两次scatter kernel；逐角色所有权转移、拒绝槽回收和cursor推进保持原样。Pinned H2D源和GPU元数据消费均有事件保护。

**尚未**批量化 `_materialize_prefetched_q1_runtime` 的子lane逐角色完整父前缀复制。这是另一个调用位置，不能把本次开关描述为“所有KV整理已合并”。若后续尝试，应先按单条lane合并角色复制，保证多条有父子依赖的lane按顺序可见，不能直接让一个无序kernel并发读写互相依赖的父映射。

### 诊断口径

`LOOPSPEC_RAVEN_JOINT_Q1_POST_CHECK=1` 只用于诊断，重放实际原始普通POST图和原始树POST图，随后在相同物理KV槽重放合批图。检查logits、post角色KV与core输入状态不变性。`hidden_max_error`是持久core输入漂移，**不是逐层post hidden trace**。诊断耗时不计入速度结果；没有执行诊断的默认零计数不等于误差验证通过。

## 测试与结果

保留官方聊天模板、正常EOS、同卡同提示、完整输入/输出ID对照、源码归档/冻结；前轮退化长mixed不作为有效文本加速依据。

### 正确性

- 完整CPU回归：984 passed、82 skipped、32 subtests passed。跳过项不是GPU正确性证据。
- 8卡 `tests/test_q1_materialize.py`：64 passed，其中13项CUDA测试实际执行，覆盖不同K的角色映射、BF16状态搬运、其它行不变及跨流复用同一个staging缓冲。
- 0卡在再次只读确认空闲后，对实际Raven的5280维BF16、K8、接受长度1..8核对mapping/hidden/injected逐值完全一致，并提前编译对应kernel。这在两卡计时bulk臂开始decode之前完成，避免首次Triton编译混入成绩；未加载模型或修改冻结源码。
- `results/joint_post_check_gpu8_20261002_v1`：原8题中的ID2/3，cap384，输出88/176 token且正常EOS。POST检查与POST+bulk检查各完成13次按**请求、形状**去重的原始图对照，logits/KV/core输入状态最大误差全部0；完整输入/输出ID及停止状态与fresh LoopSpec一致。每臂实际合批75次、defer78次、回退3次。bulk执行78次角色映射、78次状态scatter，共搬168个状态节点/1680个角色mapping条目。

两个diagnostic臂均 `timing_eligible=false`，其TPS不进入加速比。未把input-hidden不变性称为逐层coda hidden一致性，也不外推未覆盖形状。

### 计时协议

`results/joint_post_normal_gpu7_20261002_v1` 与 `results/joint_post_normal_gpu8_20261002_v1`：各使用原8题、cap384、自然EOS，三融合臂off/on/on+bulk，分别正序和反序；每卡都有fresh原始/K图LoopSpec对照。所有臂统一KV池0.70，三个融合臂捕获相同POST arena。未启用上一轮动态树预算、独立bonus或旧目标块补算。

模型为正确结构的Huginn-0125，BF16、S32/K8、q1@8/q2@16/final@32、attention单split、adaptive32小矩阵投影。所有臂使用相同的**诊断性按位置seed0初态**，不是发布版global-RNG初始化；用于可复现的执行路径对照，不能把它包装成原始HF准确率测评。

模型批次口径：在这些无bonus臂中，decode POST批次数为 `joint_post_ordinary_calls + q1_tree_calls - joint_post_calls`。合批计数表示少一次真实post模型调用，不是少一次core循环。合并后的树GPU事件时间包含等待普通post和共同执行，不能作为隔离的树kernel耗时。

### 完成的计时结果

两卡各一轮八题，输出长度均19/206/88/176/49/371/343/291，全部自然EOS；每臂两卡合计3070 decode token。80次计时请求逐请求输入/输出ID与结束原因完全一致，同卡及跨卡均一致。8次诊断请求独立排除计时。三份源码归档与运行后源码摘要相同：`e8181228a93852e99f3b6d4f5a268c8557ed19c02939e529e16783f8d9b9b985`。

| 配置 | GPU7 tok/s | GPU8 tok/s | 两卡合并tok/s | 每卡周期/8请求 | 每卡额外非根提交 |
|---|---:|---:|---:|---:|---:|
| LoopSpec | 18.6132 | 18.4630 | 18.5378 | 1840 | 0 |
| LoopSpec K图 | 18.6110 | 18.5506 | 18.5807 | 1840 | 0 |
| 融合POST off | 21.1637 | 21.1608 | 21.1623 | 1534 | 306 |
| 融合POST on | 21.4709 | 21.3089 | 21.3896 | 1534 | 306 |
| POST on + bulk | 21.4457 | 21.3267 | 21.3860 | 1534 | 306 |

合并吞吐按两卡token总数除以两卡decode总秒数计算，不直接平均TPS，也不把同时占两卡当单卡加速。POST on相对off：两卡分别+1.451%/+0.700%，合并+1.074%（145.0695→143.5280秒）；相对fresh LoopSpec为1.1538×，相对K图基线1.1512×。这是小规模筛查中的小幅正向结果，不是倍数级新增提升。

bulk相对POST on：两卡-0.117%/+0.084%，合并-0.0166%，没有可辨识速度收益。因此后续推荐POST on、bulk off；全局默认仍保持关闭，实验开关和完整失败/正反结果均保留。

### 实际减少了什么

每卡off有1526次普通post和468次树post，共1994批。on/bulk有460次defer，其中454次合批、6次fallback；另8次独立树未进入defer。因此post模型批次为1526+468−454=1540，少454次（22.77%）。两种on配置都没有改变core实际批次12208、树验证行3709、q1接受节点883、树调用468、额外提交306或无提交周期305。

bulk每卡合并8830个角色mapping条目、883个状态节点，role/state各468次，元数据上传936次，正确执行但未得到可测的总时间改善。它不消除core计算，不额外提升树质量，也尚未覆盖子lane出生时的完整父前缀复制。

### 当前建议

保留POST合批作为下一轮Raven局部最优配置（POST=1、BULK_MATERIALIZE=0），不把更少post发射解释成更多token接受。后续若继续做低风险staging优化，优先单条子lane的逐角色父前缀复制合批；若要求明显大于当前1.15×的加速，仍需增加最终连续非根提交或减少core模型工作，本次两项不解决那305个无提交周期。

本轮benchmark和诊断服务均已退出；没有终止其它GPU负载，也没有使用6卡。原始输出见各结果目录的 `*/screen/*/native/requests.json` 与 `*/screen/*/online8/requests.json`，独立复核见 `joint_post_independent_audit_20261002.md`。
