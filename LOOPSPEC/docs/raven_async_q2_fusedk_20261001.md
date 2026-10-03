# Raven：异步 q2 出生、K 步合图与块续写复查

## 结论

实现了两个默认关闭的原型：安全异步 q2 读回/子 lane 出生，以及 exact-width
K 次普通 DECODE core 的单图执行。它们保留普通 LoopSpec 波前、CUDA graphs
和逐父 final 发布，不以 q1/q2 预测代替最终授权。

本轮恢复了部分提前量：mixed 两请求、256-token，避开 q2 的旧异步版本
532 周期，支持 q2 后452周期；合图不进一步减少周期。吞吐从30.23回到
39.65/40.23 tok/s。但仅 q1 树仍为60.28 tok/s，旧同步阶梯364周期。不能
将本轮版本写成整体性能最优，也不能声称块成本已经完全被覆盖。

## 安全异步 q2

- 每个周期最多一批K步工作；允许批次跨过模型派生的q2端点，仍不跨final。
- core/post在独立私有流执行；argmax复制到任务独享的紧凑pinned CPU缓冲，
  保留GPU结果和任务资源直到读回/退休结束。
- 下一周期创建子lane的首次CPU消费才等任务done。hidden消费者仍使用GPU
  wait_event；前者是调度需要的真实读回，不是诊断同步。
- 校验lane对象、branch、parent、绝对index、输入token、完整context及q1
  prediction；不能把已剪枝或身份变化的结果安到另一个lane上。
- q2与q1相同则保存无替代状态；不同则创建stage-0、完整context的替代子lane，
  继承局部q1 overlay。按parent/index/token/context去重，预留最坏情况总行数
  及下一周期exact-width pre图的stage-0出生容量。
- q2子lane仍是猜测；原父级final选择、逐角色KV校验及发布/拒绝回收保持不变。
- 未消费读回保留alias和state槽；完整请求结束才drain，不能因GPU done就提前
  回收尚未交给调度器的读回所属状态。

本轮mixed GPU样例的提前q2全部与q1相同，**没有真正的GPU q2替代子出生**。
不同token出生、去重、过期身份、剪枝、容量、24/3和32/2排程由CPU测试覆盖。
这不是复杂拒绝路径、长生成或跨模型数值正确性的完整证明。

## K 步合图

独立DECODE图捕获一个exact-width批次的K次core，仍依次执行相同gather、
普通DECODE attention、Raven adapter/core及hidden-bank写回。没有padding，
没有新注意力算法，也没有把多个父子同深度行误当成独立请求。

- 一份packed pinned payload包含K组metadata与显式KV slots，一次H2D上传。
- 普通流一次分配K×width槽，私有图不修改共享非原子allocation cursor。
- 一次replay顺序执行K个core；端点post仍为独立exact-width图。
- K图完成事件保守覆盖其中各个core角色；不宣称内部阶段提前完成。
- 私有图宽度限于`PRIVATE_STAIRCASE_MAX_LANES`（默认32）及普通图支持范围，
  不按本模型普通波前249行上限额外捕获无用私有图。一次初始尝试因过量捕获
  OOM，已修正，失败运行不计入性能表。
- Raven、Triton、TP=1、greedy限制不变；K由`recurrent_step_size`获取。

K合图与未合图四请求的输出ID完全一致。256-token两请求，私有core replay
340→170，KV ring kernels478→308，私有enqueue host时间0.168→0.108秒。
因此减少了发射和staging操作，但只使该单轮吞吐39.65→40.23；64-token的
42.29→41.91并未提高。短测波动下不能声称稳定的整体加速。

## 同提示对照

GPU6，huginn-0125，S32/K2，q2第8批。树16节点、depth6、breadth4、support1、
history-span8、门槛2。块最小/上限5，bonus三项开启，late takeover、bulk KV、
stage0 cache reuse；私有目标6周期，净周期门控显式关闭做机制消融。
仅树组不启用块、bonus或私有阶梯。所有性能组固定greedy、ignore EOS。

一轮，两提示分别64/256，每服务器请求顺序prompt0/64、prompt0/256、
prompt1/64、prompt1/256。表中周期为两请求合计，速度为aggregate decode。

| 路径 | 64 tok/s | 64周期 | 256 tok/s | 256周期 |
| --- | ---: | ---: | ---: | ---: |
| 仅q1树 | 51.62 | 156 | 60.28 | 540 |
| 旧共享图同步阶梯对照 | 41.54 | 124 | 39.90 | 364 |
| 上轮异步K、q2留普通路径 | 35.53 | 148 | 30.23 | 532 |
| 异步q2、K独立replay | 42.29 | 140 | 39.65 | 452 |
| 异步q2、K单图 | 41.91 | 140 | 40.23 | 452 |

每组四个配对prompt/output IDs相同。同步/上轮异步的对照来自紧邻前一轮，
不是所有组在同一个进程内交错运行；这些数字不是全量benchmark或长序列结论。

另外K单图开启账本复测两轮（八请求）：64为43.08 tok/s、280周期，256为
42.03 tok/s、904周期；输出IDs全部匹配上述仅树组。多轮速度有波动而每提示
周期相同，主要结论应依据稳定周期/计算量和大幅性能差距，而非1%左右的差异。

## 为什么块仍比仅树慢

### 没有发现本轮已接受块的回退/依赖错误

两轮256-token账本的116个已提交块：

- suffix接管进度均为`[30,28,26,24]`，不是从q1状态重算全部32层。
- continuation全为普通wavefront、stage=22，不是丢掉后继后stage-0重建。
- 116个首后继全部3周期完成。下一块根初始stage12/14/16，分别等待7/6/6周期。
- 1076次后继观察，没有ancestor hold，没有missing next-role KV。
- 老同步阶梯队头stage30、一周期完成；下一块根stage20/24、等待6/4周期。

例如块在cycle41提交，新版首后继`22→24→28→30→final(cycle44)`，下一块根
`16→18→22→24→26→28→30→final(cycle47)`。另一条从stage12起步，在cycle54
才final。块根选择节拍`41,47,54,60,67,...`，旧同步版`41,45,51,55,61,...`。
异步仅每周期加一批，未恢复原整段提前量；不是必须等父final才开始所有core。
角色依赖已经允许私有子级计算，只有状态发布需要最终授权。

### 周期少，不代表GPU模型工作少或编组更好

单轮256-token两请求：

| 计算统计 | 仅树 | 新K单图块版 |
| --- | ---: | ---: |
| 普通core rows | 15386 | 11070 |
| 块/私有target core rows | 0 | 4316 |
| 两项core合计 | 15386 | 15386 |
| 普通＋target post rows | 1063 | 693＋370=1063 |
| q1树接受节点 | 467 | 467 |

本样例后段高度重复，q1命中很高，所以块并未明显节省被拒绝分枝的计算。
不要把core行数相同写成精确FLOPs相同：attention前缀长度、形状、kernel路径
不同。但也不能据此声称主要成本来自大量重复core计算。

4316 target rows中，3156为私有阶梯推进，1160为块本体。块本体58次、464次
逐角色core发射，平均每块8次、20行，约2.5行/发射。普通宽波前的一部分工作
被换成这些窄批次、TARGET_VERIFY、映射转移与专门post。K合图只合并了私有
推进，**还没有合并这些块本体的464次发射**。

late takeover也使块剩余验证在父final读回后才启动；私有初始计划在块提交后
创建，本轮没有证实它与块尾验证重叠。仅树能继续原宽批次波前，块则必须付出
这段关键路径及提交整理成本。无需假设GPU争用是唯一原因就能解释降速。

新两轮256组还实测276次q2首次CPU消费等待，共3.322秒（每次约12ms），以及
块launch host0.409秒、私有enqueue0.224秒、prepare0.081秒、publish0.443秒。
这些计时范围可能包含排队，不能相加当作完整关键路径分解；q2等待也不等于
纯D2H耗时，而是等待private core/post/argmax/copy整批完成。

## 下一步顺序

1. **合并q2消费到下一普通readback窗口**：允许先发无依赖普通行，再消费私有
   q2并出生，而不是周期开头阻塞全波前。需要分别账本化是否损失子lane出生的
   一个K批次，不能为了去同步再次漏掉替代分枝。
2. **将块本体相邻core角色合图**：当前464次窄role发射仍在父final后的关键
   路径；复用本次K输入布局，但保持因果mask/逐角色KV和拒绝回退，不只合post。
3. **把私有计划提前到块验证窗口**：借块角色producer events推进其真正后继，
   保留私有状态，块最终选择后才发布；先恢复stage22→30及下一块根20/24的
   领先量，再追求重叠比例。现在是在块提交之后发射，不能把该目标当成已完成。
4. 低净收益块继续走仅树/普通波前，并扩大GPU替代q2、部分拒绝、连续reset、
   24/3等模型schedule压力覆盖。当前不要将实验旗标设为默认。

## 入口与记录

在上一轮独立图/NO_COPY/ASYNC_K配置上加：

```sh
export LOOPSPEC_RAVEN_PRIVATE_ASYNC_Q2=1
export LOOPSPEC_RAVEN_PRIVATE_FUSED_K=1
```

两项默认0，保留独立消融。新metrics包括q2 batches/rows/births/stale和首次
消费wait host秒；ring/target launch统计仍单独记录。ASYNC_SPLIT默认0，本轮
均显式为1；ASYNC_TIMING默认0，本轮性能组未开启事件诊断。

- `raven_staircase.py`：q2紧凑读回、身份/生命周期、K图路由。
- `raven_private_decode.py`：K单图、packed staging、KV批预留、捕获预算。
- `pipeline.py`：首次q2消费、精确一次子lane出生、原final选择不变。
- `tests/test_raven_private_decode.py`：不同S/K、端点/容量、匹配/过期读回、
  不授权final、去重、精确metadata布局等。

结果目录：

- `results/raven_private_async_q2_64_256_gpu6_20261001`
- `results/raven_private_fusedk_q2_64_256_gpu6_20261001`
- `results/raven_tree_only64_256_gpu6_20261001`
- `results/raven_private_fusedk_q2_ledger64_256_r2_gpu6_20261001`

失败过量捕获日志另在`results/raven_private_fusedk_q2_tree_ab64_256_gpu6_20261001`，
未产生有效对照请求，不使用。GPU实测仍仅S32/K2，CPU覆盖S24/K3；复杂拒绝及
数学hidden/KV逐层误差不是本轮新增GPU覆盖。

CPU suite：132 passed，11 skipped，14 subtests passed；compileall、git diff
检查通过。末尾补充的pre图出生容量保护由CPU专项覆盖，性能GPU运行在该保护
加入前完成；样例q2无替代出生，因此不涉及该容量边界。
