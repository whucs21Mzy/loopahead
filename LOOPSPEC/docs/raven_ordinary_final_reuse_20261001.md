# Raven：回到普通波前，检查已有 final 的批提交机会

## 结论

已回到仅 q1 并行树的普通 DECODE 波前，关闭全部块提交/目标验证、bonus与
私有阶梯推进。实现默认关闭的 CPU-only final 机会账本，并做GPU6两轮A/B。

当前普通调度下，**没有发现已计算完却未批量提交的连续 final 链**。
256-token每请求270周期；255次有final的批次全部只有一个可提交结果，
下一选中后继全部还需一个普通周期。只加final结果缓存/批提交不能省计算
或等待。因此本轮未引入一个无效的新“加速”执行路径，也未扩大连续块窗口。

仅树对照60.36 tok/s，账本开启60.22 tok/s，周期和core/post行完全相同。
百分之零点二左右的速度差不作为显著退化或收益。本轮证明的是已有结果
复用的**机会数为零**，不是普通流水线已经没有其他优化空间。

## 代码中原来就存在的复用

`pipeline.py` 已经收集普通forward返回的全部final行，按index排序，通过
父级final prediction、accepted_stage和实际子分枝选择，连续消费就绪链。
它不要求每个final都新开一个验证图，也不会仅因是q1树结果就拒绝普通final。
新增“批提交函数”若只是重复这个循环，不改变GPU工作或读回窗口。

关键限制在批次的生成，而非提交循环：普通路径在进入forward之前，检查
每条lane的所有live祖先。祖先stage必须大于子lane.stage，才能保证该core
角色的父前缀KV已经存在。同一K步普通批次的final起点只有S-K，因此一条
选中父子链不能有两行同时作为final就绪行进入当前forward。

父子处于相同stage时，当前branch cursor/普通DECODE元数据并不支持借用
同批父行尚未写入的KV。直接删除hold会使子行缺前缀；不能把它当作免费的
并行改进。树的early-role因果图已算出q1 KV，不代表后续每个core角色KV
也已经算出，q1缓存无法替代这个依赖。

一个S32/K2的实际节拍：

```text
cycle16开始：父stage30，子stage28
普通K步：   父完成32并给出final；子推进到30
cycle16提交父final，子保留已有hidden/KV
cycle17：   子执行余下两次core及final post，才产生下一final
```

两项普通结果并不是已经同时存在而CPU选择逐个提交。它们在不同GPU批次
里产生。推迟提交只会推迟输出；若仍逐周期读回，也省不掉原来的同步点。

## 本轮新增代码

- `ordinary_final_reuse.py`：镜像普通确定性分枝选择的只读规划器与有界账本。
  校验token、parent、绝对index、完整context、origin/accepted_stage；
  保留following优先于pending-final的原选择顺序，不用同token已完成兄弟
  替换选中的live子行来虚增接受长度。
- `pipeline.py`：在已有普通final提交前观察结果，在真实普通提交时计数。
  不改变lane/state/stage、KV所有权、模型算子、分枝剪枝或should_stop。
- `executor.py`：仅允许greedy Raven parallel-tree、无块/无private的审计。
  环境变量`LOOPSPEC_RAVEN_ORDINARY_FINAL_REUSE_AUDIT=1`开启，默认0。
- `server/metrics.py`、benchmark：保存计数与开关。样本最多128个final批次，
  完整直方图/计数不截断；只在请求结束stats时写本地JSON，不逐周期I/O。

账本只观察已经从普通决策读回取得的CPU整数，不读取GPU张量、不新增
`.item()`/同步、不发射模型图。后继剩余周期是CPU stage估计，不替代逐角色
物理KV检验。开启审计不是开启新批提交优化。

## GPU6短测

模型huginn-0125、S32/K2、q2第8次core后（第4批）；mixed前两提示，每条64/256输出、两轮，
greedy/ignore EOS/save IDs。树16/depth6/breadth4/support1、history-span8、
门槛2；online16、无bonus/块/私有。模型投影、attention与CUDA graphs不变。
两组依次独立启动，不是交错性能实验，吞吐为aggregate decode口径。

| 配置 | 64 tok/s | 64周期合计（4请求） | 256 tok/s | 256周期合计（4请求） |
| --- | ---: | ---: | ---: | ---: |
| 仅树，账本off | 52.90 | 312 | 60.36 | 1080 |
| 仅树，账本on | 52.80 | 312 | 60.22 | 1080 |

共16个正式请求；on的8个输出ID全部与同round/prompt/length的off一致，均
生成满指定长度。所有请求块调用、target core rows都为0。256组每4请求：
普通core30772、post2126，两组相同；树调用162、节点2510、q1接受934相同。

| on账本 | 64组（4请求） | 256组（4请求） |
| --- | ---: | ---: |
| 已完成普通final行 | 252 | 1020 |
| 实际提交普通final token | 252 | 1020 |
| 同批连续就绪final长度>1次数 | 0 | 0 |
| 每批第一个之后额外提交token | 0 | 0 |
| final-stage lane被祖先hold次数 | 0 | 0 |
| 下一选中后继仍需1周期 | 248 | 1016 |

每请求扣除prefill已选的首token，64组63个decode final，256组255个。
无final的前15周期是填充，不是final缓存丢失。最终输出后不再有后继，
因此下一后继样本数比final数每请求少1。

off/on的256组决策首次消费等待14.721/14.728秒，CPU同步后读回处理
0.0193/0.0214秒。CPU处理计时仅覆盖决策读取，不是全部调度/提交代码；
等待则包含GPU core/post/argmax/copy与排队，不可当成可删除的纯D2H延迟。
本轮没有证明减少未覆盖GPU等待或模型工作，不能把“缓存final”写成收益。

结果目录：`results/raven_ordinary_final_reuse64_256_gpu6_20261001`。
`comparison.json`保存配对统计；on/final_ledger保存逐请求样本/直方图。
暖启动8-token请求也会写账本，统计须按output_tokens=64/256过滤。

```sh
sh scripts/run_raven_ordinary_final_reuse_ab.sh 6 \
  results/raven_ordinary_final_reuse64_256_gpu6_20261001 2
python3 scripts/summarize_ordinary_final_reuse.py \
  results/raven_ordinary_final_reuse64_256_gpu6_20261001
```

复测使用新目录，勿覆盖。服务器自动清理；GPU6结束后0%/18MiB，无计算进程。
CPU完整回归192 passed、12 skipped、20 subtests passed。新增7项测试覆盖
真实连续已完成链、非final后继、错误身份/兄弟分枝、选择顺序、直方图，以及
S4/K1、S32/K2、S48/K3普通波前的因果约束。GPU仅覆盖S32/K2重复提示，
不是长序列、多样拒绝或其他循环设置的端到端正确性证明。

## 下一步真正值得验证的方向

不再增加独立TARGET_VERIFY或小批队头追赶。有两个不同的结构问题：

1. **读回窗口而非当前final缓存**：沿已经存在的q1缓存链，尝试让两个完整
   普通波前周期先在设备执行，暂存普通final/q2结果，再统一读回及按真实
   父级final解锁。必须保持所有投机分枝KV/state直到结果消费，遇q1缓存
   不足、q2未知替代、容量不足或EOS边界就回退。它可能减少CPU反馈间隔，
   不保证GPU模型工作减少，也不能把后验合并日志当成减少读回同步。
2. **同角色因果普通批次**：若希望多个父子lane同时完成final，就要支持
   同批父KV写入后的正确前缀映射/位置，并验证普通DECODE能看到这些KV。
   这不是删除ancestor hold，也不是已有final的直接复用。应先在短链上
   做逐角色KV/hidden和最终ID对齐，证明没有额外core行，才接入完整波前。

前者保留现有stage间隔，优先检查是否真能减少未覆盖等待；后者改动KV
编组，风险和工作量更大。两者均未在本轮实现，不宣称性能或数学正确性。
