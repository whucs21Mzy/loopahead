# Raven：降低平均 decode 成本的消融

## 判断口径

不以少发射图、少读回或少外层周期单独认定提速。使用正式请求
`decode_seconds / decode_tokens` 的 aggregate ms/token，排除prefill首token，
同时配对output IDs、core/post实际行、树调用/接受和拒绝。
本轮所有吞吐消融在GPU6；GPU8仅独立数值诊断，不混算速度。
只用普通波前与q1树，全部块/private/TARGET_VERIFY关闭，CUDA Graph保留。

## 1. 普通K步合图：没有速度收益，默认关闭

新增 `LOOPSPEC_RAVEN_ORDINARY_CORE_K=1`；把普通K步pack到一次H2D和一次图。
逐core角色仍用独立cursor、KV分配和原DECODE attention。不改变普通阶段间距，
没有额外模型行、私有队头追赶或不经final授权的提交。
`LOOPSPEC_RAVEN_ORDINARY_K_CARRY=1`进一步删除K内部的hidden/injected bank
重复搬运；要求原生contiguous bank dtype输出，所有阶段输入position一致。
K从schedule读取，非硬编码2。默认carry0，默认主开关0。

只有TP1 Raven、原生Triton DECODE、无LoRA/torch.compile/trace/block/private
允许此图。默认额外捕获宽度<=32，超过宽度走原普通K个图，不改变原图容量。
CPUstaging按call-order复用并保护前次异步上传；只在正常stream运行，共享
原attention scratch不用于跨流并发。最终只写回每条lane自己的bank slot。

首次GPU6两轮mixed64/256（每组四请求）：

| 原型 | 64 tok/s | 256 tok/s | 256 ms/token | 256 core图发射 |
| --- | ---: | ---: | ---: | ---: |
| 原生K个图 | 52.841 | 60.471 | 16.5369 | 2160 |
| K合图，保留bank往返 | 52.525 | 60.069 | 16.6474 | 1080 |
| K合图＋中间hidden直传 | 52.379 | 59.993 | 16.6686 | 1080 |

两候选共16对输出IDs一致，core/post/树预算和接受相同。但该首版的metadata
直接view改变了原native buffer dtype路径；单独probe发现K2后hidden max差
0.0703125、KV max差0.15625，不能把这版称为原生数值完全对齐。

随后改成复用原 `capture_staged_metadata/state_inputs/mapping_and_attention`
及model.forward入口，保持原native input dtype、split策略与role计算顺序。
GPU8 width8/K2/carry1 probe：hidden max差0、KV max差0。该probe同输入、同
append KV slot：恢复对应live state/mapping和GPUring cursor，再执行候选；
只登记一次CPUslot所有权。额外计算只在诊断开关下运行，不计作性能样本。
这是一个局部数学对齐检查，不等于全部宽度/S/K与复杂分枝已验证。
修正后尚未取得新的matched性能收益，因此不默认启用K合图。

相关文件：`ordinary_core_k.py`、request.recurrent_cycle、executor接入、
`scripts/run_raven_ordinary_core_k_ab.sh`。目录：
`results/raven_ordinary_core_k64_256_gpu6_20261001`；数值诊断：
`results/raven_ordinary_core_k_native_preamble_probe_gpu8_20261001`。
首版grouped捕获宽度较大，carry已限制<=32，启动内存不同也限制严格性能归因。

## 2. profiler与skinny GEMM微测：不接入模型

`LOOPSPEC_ORDINARY_DECODE_PROFILE=<directory>`仅用于诊断，max_new_tokens>=64
才开始，在首次decode forward启动，stats结束后写trace/table。无热路径
诊断开关时不创建profiler。诊断吞吐不可与普通arm比较。

GPU6单64提示的kernel时长合计1146.45ms，其中GEMM/GEMV约1024.09ms，
**89.33%**。跨流并行kernel的时长可重叠，这不是wall关键路径占比。
它支持优先研究投影计算/普通批次的权重摊销，而不是只减少CPU读回次数。
数据：`results/raven_ordinary_core_k_probe_profile_gpu6_20261001/profiler`。

新增独立微测 `scripts/probe_raven_skinny_gemm.py` 和未接入的Triton BF16
split-K原型。GPU6 M15随机张量，FP32 partial/reduce，不量化：

| 投影shape (N,K) | 原生ms | 候选较好ms | 结果 |
| --- | ---: | ---: | --- |
| gate-up (35840,5280) | 0.4488 | 0.5300 | 更慢 |
| down (5280,17920) | 0.2472 | 0.2403 | 约2.9%快，证据弱 |
| QKV (15840,5280) | 0.2294 | 0.2404 | 更慢 |
| adapter (5280,10560) | 0.1707 | 0.1444 | 约18.2%快 |

不是全模型胜出，且不同FP32 reduction产生相对cuBLAS最大BF16输出差
0.0078125–0.015625；不得称bitwise/lossless。仅单adapter省约26微秒/core，
不足以据此宣称平均decode显著下降，故没有patch模型或替换原投影。

## 3. 修复缓存/live lane容量耦合后，调普通波前宽度

CLI `--first`是K，`--second`是绝对core深度D，内部X=D/K。因此原配置
first2/second8是在第8次core后（第4周期）q2，不是“第8批”。已有相关两份
记录已修正此措辞，不改变原实验数据。

关闭q2原本让schedule.max_rows降到S/K。旧pipeline把树cache suffix视为
额外live lane，用 `len(lanes)+len(children)+2 < max_rows` 阻止发射，波前填满
后树停用。未修正的q1-only消融中tree_calls/accepted为0，属于无效树对比；
保留在`results/raven_ordinary_schedule64_256_gpu6_20261001_retry`，不当树收益。

新增Raven并行树、无block的 `q1_tree_cache_only` 特性：树验证只缓存选中链
hidden/KV，下一周期逐个出生一条普通lane，cache节点不是额外live行。此路径
发射/接受预算只受depth、输出剩余长度和现有state/KV实际分配保护；普通lane
数量检查、ancestor hold、最终授权/拒绝均不变。Ouro多分枝、Raven块/private
路径仍保持原live容量门控。原bank容量本就按live_rows*tree_depth保留cache。
新增CPU集成测试S4/K1、S8/K2、S32/K1：满波前仍允许cache-only树depth6，
实际live不越界，最终80 IDs顺序不变。

benchmark新增 `--q1-only`，只允许native或无块的ordinary tree模式；旧
`--native-q1-only`保留原约束。不关闭树，不改变最终S32验证，也不跳过层。

GPU6修复后，mixed两提示各64/256两轮，每arm八请求：

| 配置 | 64 tok/s | 64 ms/token | 256 tok/s | 256 ms/token |
| --- | ---: | ---: | ---: | ---: |
| K2、q2=D8、树 | 52.780 | 18.9464 | 59.998 | 16.6672 |
| K2、无q2、树 | 52.725 | 18.9663 | 59.766 | 16.7318 |
| K1、无q2、树 | 42.088 | 23.7597 | 69.693 | 14.3487 |

K1长输出平均decode成本**降低13.91%**，短输出反而**增加25.41%**，不能默认
全量切换。两个候选共16对IDs一致；树仍真实发射，非停用树造成的假收益。
K2无q2的256组post2126→1106，但速度持平，删除row并不等于减少一次权重
读取/graph。K1无q2的256组tree_calls150、accepted870，core34250（原30772），
周期1299（原1080）；它是更宽普通批次/少K的配置探索，不是减少总core的
“块提交”收益。实际为何更快的细分份额仍需新K1 profiler，不能独断资源归因。

K1的64组first_reject6、总周期562；256组first_reject5。K1初始填充要31个
周期（K2为15），较差early-q1还会引发重建；这是真实退化，不隐去。
这组也补了final拒绝回退的GPU覆盖，但仍不覆盖全部q2复杂分枝/其他S。

目录：`results/raven_ordinary_schedule_cachefix64_256_gpu6_20261001`，
comparison.json保存每请求TPS、IDs、实际图/行/接受统计。脚本：

```sh
sh scripts/run_raven_ordinary_schedule_ab.sh 6 <新目录> 2
python3 scripts/summarize_ordinary_two_cycle.py <新目录> \
  --arms off q1only2 q1only1 --output <新目录>/comparison.json
```

输出仍高度重复（mixed算数提示重复8、技术提示重复C）；不是任务准确率实验。
短测收益暂不能外推到自然续写、3k或完整benchmark。K1是候选配置，不改服务器
默认K/q2，不宣称精确等价于HF模型；目标32轮和普通波前/graph始终保留。

下一独立消融：K1、q2=D16，保留q2救援能力，检查短输出拒绝回填能否减少，
并衡量多一个post候选行的成本。`scripts/run_raven_wide_wavefront_ab.sh`。

## 4. 当前较好的长输出配置：K1、q2=D16、树

GPU6新一批独立A/B，同样mixed两提示64/256两轮；每arm八正式请求。主
K合图/双周期/profile/skinny GEMM全部关闭，投影、attention和权重不变。
仍保留普通流水线、完整S32 final、16节点/depth6树、门槛2、branch q1 top-k
自动机更新。q1现在在第一次loop读出，q2在第16次loop，final在第32次loop。

| 配置 | 64 tok/s | 64 ms/token | 256 tok/s | 256 ms/token |
| --- | ---: | ---: | ---: | ---: |
| 原K2、q2=D8、树 | 52.565 | 19.0239 | 59.582 | 16.7837 |
| K1、q2=D16、树 | 49.370 | 20.2551 | 70.386 | 14.2073 |

长输出平均decode成本-15.35%，吞吐+18.14%；四条配对长请求的候选分别
72.16、75.11、72.32、63.17tok/s，对照59.74、59.36、59.62、59.61，均更快，
但候选波动较大，仍非正式置信区间/完整benchmark。短输出成本+6.47%，
不适合无条件全量更换。64/256全部正式请求合计的平均decode：
17.2275→15.4055ms/token，降低10.58%，aggregate吞吐58.047→64.912。
这个混合收益取决于本批输出长度权重，不可泛化为所有负载的10.58%。

8对输出IDs全一致且满长。新配置64组q1拒绝6、q2接受6；256组q1拒绝7、
q2接受7，没有q2也被拒绝的样本。相对上一批K1无q2的64组562周期，保留
D16 q2为466周期，减少96，正好对应6次拒绝各复用16个周期的后继进度；
仍无法完全抵消K1更长的fill和最早q1质量下降。与原K2相比，256周期
1080→1249、core30772→36566，不能写成减少了周期或总core计算。

普通core图发射2160→1249，**实际每个core图平均行14.25→29.28**。这是
更宽普通波前的实测工作分布，不是K合图的统计合并。结合投影占优的
profiler结果，与更多行摊销相同权重/图固定成本的解释一致；尚未对新K1
做HBM流量/occupancy剖析，不能把具体微架构因果或全部收益唯一归因于此。
树调用162→150，平均树接受934/162≈5.77→870/150=5.80，未关闭树或降低
目标循环数。本轮不能将K/q2配置变化独立归因为自动机更新策略改进。

结果：`results/raven_wide_wavefront_q2_64_256_gpu6_20261001/comparison.json`，
raw requests保留每请求指标与IDs。复现：

```sh
sh scripts/run_raven_wide_wavefront_ab.sh 6 <新目录> 2
python3 scripts/summarize_ordinary_two_cycle.py <新目录> \
  --output <新目录>/comparison.json
```

当前建议：长输出先探索first1/second16；短输出继续first2/second8，不改服务
默认。尚未实现单服务器按长度动态切换两套KV/readout/树图schedule，不能
将手动选配置写成已经实现的自动调度。下一步最有价值的是更长输出与更多
非重复提示复测，以及保留K1长输出收益同时降低首次拒绝/填充的成本。

全部服务器已退出，GPU6/8均0%/18MiB。完整CPU回归207 passed、12 skipped、
20 subtests passed，diff/shell检查通过。GPU跳过项不计作验证通过；没有提交/
推送Git或覆盖旧实验目录。初次q1-only启动被旧benchmark guard拒绝，已补
支持入口，CLI退出未占GPU；无树版本与修正版本分目录保存，避免混用。
