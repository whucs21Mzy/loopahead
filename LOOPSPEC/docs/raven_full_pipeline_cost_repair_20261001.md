# Raven 完整流水线的成本接入修复

## 范围

保留完整目标S、普通波前、CUDA Graph、q1树缓存、q2救援、最终提交及逐角色
KV/final授权。没有把HF模型层、循环数或attention改成近似计算。
本轮修的是普通/块路径之间的预算和发射管理，不是重新宣称块验证已加速。
未启用此前没有吞吐收益的私有阶梯、连续窗口、K合图或双周期反馈。

## 修改

1. Raven parallel tree的选中hidden/KV缓存不计为额外live lane，块开启时也
   使用同样规则。普通lane上限、state bank/KV真实容量和最终授权不变。
   `LOOPSPEC_RAVEN_BLOCK_CACHE_ONLY=0`可单独恢复旧块模式容量门控。
   bonus树缓存的两个额外节点现在也得到正确的depth+2接受预算。
2. 缺少真实后继时，块bonus输入lane落后root N个出生周期，而非N-1。
   `forecast_block_successor_stage`按任意S/K估计并截断至0；有精确token/index/
   context的live后继时仍用其真实stage，实际发布仍做逐角色KV检查。
3. 原净周期门控每跳过8块便强制试探一个预计负收益块，现在默认停止这种
   发射。`LOOPSPEC_RAVEN_BLOCK_NET_CYCLE_PROBE_INTERVAL=8`恢复校准实验，0
   只禁止负收益试探，不禁止估计净收益>0的块及原来的验证/续接/回退路径。
   启用严格门控不会剪掉未发射块的普通后继。
4. 不为短于min-block长度的Raven链创建目标hidden/injected快照；保留其q1
   cache suffix。index_select已有独立storage，删除后续重复clone，生命周期
   与原快照相同。新增snapshot rows/short skip、cache模式及probe interval指标。
5. 加入启动入口`serve_raven_cost_pipeline.py`：wide使用S32的K1/D16，short
   使用K2/D8。只在服务器启动时选定一套KV/readout/树图schedule，不在live
   请求途中切换。其他S按比例选合法q2深度，CPU覆盖不等于已测最优。

## 实验设计

GPU6同卡串行，huginn-0125目标S32，mixed两提示，64/256 tokens，ignore_eos。
16节点、depth6、support1、yield2、min-block5、history span8、history chain、
branch-local q1 top4固定。所有正式请求保存prompt/output IDs。

| arm | K / q2绝对深度D | 模式 | 块缓存容量门控 | 负收益试探间隔 |
| --- | --- | --- | --- | --- |
| off | 2 / 8 | 块提交可用 | 旧 | 8 |
| legacywide | 1 / 16 | 块提交可用 | 旧 | 8 |
| tree | 1 / 16 | 仅树普通波前 | cache-only | 不适用 |
| on | 1 / 16 | 块提交可用 | cache-only | 0 |

所有arm都包含本轮安全快照/预测修正；off并非checkout旧源码，不能作为
快照优化的独立因果消融。wide与off同时改变K/q2，不能把其差值全部归为
块策略。tree与on比较完整模式是否保住普通树收益；legacywide与on比较
新块管理的组合贡献。当前两提示q2保留较大容量，cache-only预算并未成为
独立收益来源；满普通波前、q2关闭/开启及bonus预算由CPU集成测试覆盖。

首轮：`results/raven_full_pipeline_cost_gpu6_20261001/comparison.json`。

| arm | 64 tok/s | 256 tok/s | 256 ms/token | 256总周期 | 实际块calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 52.061 | 56.295 | 17.7635 | 540 | 8 |
| legacywide | 45.784 | 70.255 | 14.2338 | 617 | 8 |
| tree | 45.672 | 72.511 | 13.7911 | 617 | 0 |
| on | 46.368 | 73.379 | 13.6279 | 617 | 0 |

三个候选共12对IDs与off相同，全部满长。off的8块/48节点均完整接受；
legacywide也为8块/48节点完整接受。但相同K1的总周期仍全部617，不能把
完整接受当作周期收益。legacywide普通core17714+块core160=17874；tree/on
普通core17874+块core0=17874。普通post1263+块post40=1303，对照普通post1303。
门控消除的是48次额外块core图发射和小批次执行，不是总core数学工作减少。
on与tree实际树calls75、accepted435、core/post和输出相同；额外snapshot
420行仍保留，为后续可能的正收益块保存不可变q1状态。

首轮on比tree约快1.2%，不能认定为真实额外收益，需重复测量。
on没有实际块提交：只是有块能力的完整普通流水线在此负载下选择了普通路径。
不应称作“块提交本体优化成功”，也未证明连续块窗口/私有异步重叠的收益。

### 独立两轮重复

`results/raven_full_pipeline_cost_gpu6_20261001_repeat/comparison.json`。
每arm八请求，同卡串行，与首轮目录分开，不覆盖已有数据。

| arm | 64 tok/s | 256 tok/s | 256 ms/token | 256总周期 | 实际块calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| off | 52.738 | 56.741 | 17.6240 | 1080 | 16 |
| legacywide | 49.691 | 69.951 | 14.2958 | 1249 | 16 |
| tree | 49.181 | 69.307 | 14.4285 | 1249 | 0 |
| on | 49.758 | 72.691 | 13.7569 | 1249 | 0 |

on相对off的长输出decode成本-21.94%（同时改变K/q2与块管理），相对相同K1
legacywide成本-3.77%。短输出相对off成本+5.99%，故不默认全负载wide。
与tree相比首轮约+1.2% TPS，重复两轮约+4.9%；有波动，不能认为块模式
本身具有确定额外收益。两轮请求并非足够的统计置信区间。

三个候选24对IDs与off全一致，32正式请求均满长。加首轮共36对候选IDs
一致，48正式请求。on在64组q1拒绝6/q2接受6，256组拒绝7/接受7，q2拒绝0。
CPU回归212 passed、12 skipped、20 subtests passed；未执行的GPU测试不计通过。

相同K1的long树calls150/accepted870、总周期1249不变；legacywide普通
core36246+块core320=36566，tree普通core36566，on普通core36524（少42行），
post分别2611+80=2691、2691、2687。输出/拒绝/树相同不意味着全部未选择
分枝工作都bitwise一致；这点小差异也限制把3.77%的吞吐全部归为某个host优化。
负收益试探的16块/96节点完整接受，但没有降低周期；取消试探移除了96次
块core小图发射。on门控140次全部拒绝，块计算/提交均0，不隐去这一事实。

本轮只改变预算管理、预测和分配，未改attention/projection算法；S32最终验证
始终保留。输出ID一致是本地路径回归，不是HF架构或任务质量证明。服务器
全部退出；GPU6非沙盒核对0%/18MiB，未触碰其他卡的用户任务。

## 使用

在LOOPSPEC目录，先检查配置（不占卡）：

```sh
.venv/bin/python scripts/serve_raven_cost_pipeline.py --gpu 6 --profile wide --dry-run
```

启动长输出候选（前台服务器，不会自动结束）：

```sh
.venv/bin/python scripts/serve_raven_cost_pipeline.py --gpu 6 --profile wide
```

短输出用`--profile short`。固定树预算/门槛与本轮一致；默认本地127.0.0.1，
不会开启远程网络接口。代码不自动抢卡、不切换在途schedule、只读取本地模型，
下载/请求不继承代理。模型循环数从本地config读取，生产默认CLI未全局改K。

完整四组复测：

```sh
sh scripts/run_raven_full_pipeline_cost_ab.sh 6 <新结果目录> 2
```

## 尚未解决

- K1的短输出填充和最早q1拒绝仍比K2差，不全局默认wide；长短动态调度未实现。
- 目前块提交搬走普通计算并建立小批次目标路径，没有省掉后继final/KV等待。
  下一步应先证明能让后继保持领先或省掉实际模型行，而非再次扩大私有窗口。
- 输出仍高度重复，仅对本实现跨路径输出/调度成本做短测；没有HF数值等价、
  自然续写质量、GSM8K准确率或3k全量benchmark结论。
- 逐模型/S/K复杂KV图行为仍须实测；CPU合法性测试不能替代GPU泛化验证。
