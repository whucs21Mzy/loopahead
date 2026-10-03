# Raven：独立私有 DECODE 图与每周期 K 步异步推进

## 结论与范围

已实现独立私有普通 DECODE 图，及一个可跨周期运行的 K 步任务原型。保留原有
LoopSpec 波前、CUDA graphs、整段私有 lane 缓存和逐父级 final 发布；不把 q1
预测当成最终授权。新路径默认关闭，仍推荐上一版共享图＋生命周期性能配置。

本轮已测到**与普通 DECODE 实际执行窗口的重叠**，不再只有接口异步。不过
每周期只提前一个 K 步的保守节拍，尚未保住原同步整段推进的周期收益；拆批
也引入额外发射。因此不是性能改善版，不能因为重叠比例高就声称已提速。

当前限 Raven、Triton attention、TP=1、greedy。S/K 从模型 schedule 获取，
无硬编码32/2；CPU 测24/3与32/2，GPU仅测huginn-0125的32/2。

## 独立了哪些缓冲

`raven_private_decode.py` 在初始化时捕获 exact-width recurrent/post 图：

- 独立 metadata payload、token/position/req/seq_len/cache-loc 与 state-input/output
  索引视图，不复用普通 `DecodeBatchPool` 或其 GPU upload destination。
- 独立 hidden/injected gather scratch，不调用模型按 batch width 缓存的
  `cuda_graph_inputs()`。私有输出/中间 activation 使用独立 CUDA graph pool。
- 独立 Triton indptr、KV indices、split logits/LSE、num-kv-splits 等 attention
  scratch；沿用原 split 策略，不强制 single-split。
- 独立 pinned metadata/cache-loc staging，逐上传事件保护 CPU buffer 复用。
  每个私有任务的所有 role 按同一私有流排队，不并发重用这些私有图。
- 权重、物理 KV pool、persistent bank 有意共享。bank 中使用既有私有状态槽；
  已最终授权的队头可使用自身公开槽，但普通图必须等它的 producer event，
  不允许两条流同时读写同一 state。

初始化 audit 拒绝普通输入/attention/model hidden scratch 的存储别名。TP>1
暂拒绝：仅分开 attention 还不足以隔离 collective 通信 scratch。

### KV 分配游标的额外风险

普通图的 GPU KV allocation_cursor 是非原子的。私有图**不更新它**：
沿用 Raven 树/块的方式，在普通流 CPU reserve 并执行共享 ring 的分配 kernel，
再以 ready event 将确定的 slot IDs 交给私有图。私有图使用显式 cache-loc，
只做自己的 mapping update、attention 与 model forward。

因此增加了独立的普通流 ring kernel；`private_ring_launches` 单独计数，不
隐藏在“普通周期减少”或 model graph launches 里。后续可融合 K 步的预留/
上传，但不能把非原子游标直接搬到并发流。

## K 步任务如何运行

1. 块最终选择后仍准备完整因果链、复制/隔离 hidden/KV 并保留 q1 末端出生
   事件。记录旧整段算法给出的目标 stage，不立即同步推进六个批次。
2. 每个普通周期结束、分枝选择完成后，最多发射一个 K 步 batch。只选父级
   已拥有需要的角色 KV、未达目标 stage、尚未到 final 的 lane。
3. 为避免遗漏 q2 替代分枝，第一版**跨 q2 的批次留给普通路径**。这是探索
   原型的限制，不是 q2 支持已经完整异步化；`async_q2_deferred` 是被挡的
   候选机会数，同一 lane 可被统计多次，不是不同 token 数。
4. CPU stage 暂记为计划完成的 stage，供下一周期排程；hidden/KV 不因此被
   当作已就绪。每个 core role 记录不可重录的 ready event，任务另有 done。
5. 普通 `request.recurrent()` 首次读取任务 state 时才插入 **GPU wait_event**，
   不 `Event.synchronize()`。读取父级对应角色 KV 时只等相应 role-ready；
   Raven 块元数据准备也接入这个角色依赖钩子，沿用已有逐角色事件协议。
6. 仅取消主机等待并不够：一批里只要有一个依赖 state，整批普通 graph 都会
   等待。SPLIT 模式先发射无 state/KV 依赖的普通 core 行，再发射依赖行，
   post readback 和普通周期仍统一处理，不把两组计成两个普通周期。
7. 父级 final 选择之后，仍用原有全部角色 KV 和 token/index/context 检查
   发布 lane；重新隔离或 reparent 前插 GPU fence，未选分枝按原协议回收。
   consumed 不等于 GPU completed：退休任务与其 alias/原始/私有状态槽保持
   pinned，完成后才清理。请求结束/池 reset 是明确的 drain 边界，可等待。

典型时间关系：

```text
normal stream:  reserve IDs ───────── independent core ── wait(state) ─ dependent core/post
private stream:       wait(ready) ─── private K-step ─── done
                                  <真实执行窗口重叠>
```

数值诊断提前读取 bank 也属于 consumer；打开 diagnostics 会提前 fence，并禁用
普通拆批，不能用该模式评估此原型的重叠收益。

## 实验

GPU6，mixed两提示、各一轮，ignore EOS，每请求64或256 tokens。固定模型、树
16节点/深6、breadth4、history-span8、support1、块最小/上限5、S32/K2/q2第8步，
私有目标仍为推进6周期。与上轮相同，净周期门控关闭用于机制测试，不是默认
部署配置。对照为上一版共享图＋NO_COPY＋LIFECYCLE＋紧凑读回，不是原生AR。

### 64-token 初步消融

| 版本，两请求合计 | tok/s | 普通周期 | 私有GPU区间秒 | 重叠秒 |
| --- | ---: | ---: | ---: | ---: |
| 独立私有图，仍同步完成整段 | 37.02 | 124 | 未单独计时 | 未开放重叠 |
| K步异步，但普通core不拆批（早期原型） | 37.28 | 148 | 0.433 | 0.000 |
| K步异步＋先发独立行（早期原型） | 35.35 | 148 | 0.724 | 0.619 |

以上六请求 output IDs 相同，独立同步图也与历史共享图同提示输出一致。
初步结果明确说明：仅换成异步 API 而保留整批 state fence，不能获得计算重叠。

### 同请求顺序的64/256复测

每个服务器依次执行 prompt0/64、prompt0/256、prompt1/64、prompt1/256。

| 版本 | 输出长度 | tok/s | 普通周期，两请求合计 |
| --- | ---: | ---: | ---: |
| 当前共享图对照 | 64 | 41.54 | 124 |
| K步异步＋拆批，计时开启 | 64 | 35.56 | 148 |
| K步异步＋拆批，计时关闭 | 64 | 35.53 | 148 |
| 当前共享图对照 | 256 | 39.90 | 364 |
| K步异步＋拆批，计时开启 | 256 | 30.33 | 532 |
| K步异步＋拆批，计时关闭 | 256 | 30.23 | 532 |

配对 prompt/output IDs 全部一致。普通周期不含私有任务内部批次，吞吐包含
它们的成本。更长测试只是256-token短测，不是3k或全量benchmark。

256-token、两请求合计：336个任务，1458私有lane处理次数，2916私有core rows，
672私有core graph launches，另有672个ring kernels和660个普通拆批额外发射。
私有GPU执行区间5.406秒，其中4.966秒（91.9%）与普通 role graphs 窗口重叠；
记录的首次消费GPU等待仅0.054秒。树图的直接重叠计数为0，本轮不宣称已与块
tail或q1树重叠，已证实的是普通波前重叠。

**重叠不代表计算免费。** 对照/原型的普通recurrent＋块/私有target core rows
同为15386；原型只是将其中一部分工作换成更多、小宽度的并发执行。普通周期
多46.2%，q1缓存出生160→6，说明分散推进没有保持旧六批整段的提前量与后继
节拍。992次q2门槛挡住机会也需进一步定位，不能仅归因于GPU争用。

与无拆批早期原型相比，同样420私有core rows的GPU区间0.433→0.724秒；这是
并发执行变慢的证据之一。但阶段/批次构成、发射与计时均可能影响结果，需要
profiler进一步区分资源竞争与碎片化，不将这个对比写成单一已证实原因。

关闭TIMING的四个同提示请求也逐token匹配对照，周期完全未变。64/256速度
分别35.53/30.23 tok/s，与开启计时的35.56/30.33接近。单轮短测不能精确估计
计时开销，但当前明显降速并不是关闭诊断计时即可消除的。

## 下一步优先级

1. **恢复波前领先量**：逐块记录每次K步选择/等待、q2延期、缓存出生，以及
   下一块根何时final。接入紧凑异步q2 readback＋严格的替代子lane出生事件，
   再考虑更靠前的安全发射窗口，不直接提高S/K相关假定或跳过q2。
2. **将K步作为一张私有图**：把K个core的metadata/显式KV槽一起上传并捕获，
   减少当前每任务K次private replay和ring/staging操作；支持任意模型K。
3. **低收益拆批门控**：小独立子批带来的覆盖是否足以抵偿额外普通发射、
   低宽度GEMM及资源竞争；不要为了追求重叠比例无条件拆分。
4. 扩展困难部分拒绝、连续请求关闭/reset压力、实际hidden/KV对齐和不同S/K
   模型GPU测试。当前不能推断长生成、采样、TP>1或其他attention backend。

## 开关与文件

都为实验开关、默认0，基础私有阶梯配置沿用上一报告：

```sh
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_CYCLES=6
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_FILL_Q1=1
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_DECODE=1
export LOOPSPEC_RAVEN_PRIVATE_STAIRCASE_NO_COPY=1
export LOOPSPEC_RAVEN_PRIVATE_DECODE_GRAPHS=1
export LOOPSPEC_RAVEN_PRIVATE_ASYNC_K=1
export LOOPSPEC_RAVEN_PRIVATE_ASYNC_SPLIT=1
# 诊断时才开启；性能测试关闭
export LOOPSPEC_RAVEN_PRIVATE_ASYNC_TIMING=1
```

DECODE_GRAPHS单独开启可消融独立图，ASYNC_K需要独立图和NO_COPY。
旧LIFECYCLE/COMPACT_READBACK不控制新K任务；新模式不跨q2，因此没有该读回。

- `raven_private_decode.py`：独立图、attention、staging及显式slot分配。
- `raven_staircase.py`：K任务、暂存进度、role/state fences、退休资源与计时。
- `request.py`：state/KV消费者与实际普通图执行区间钩子。
- `executor.py` / `pipeline.py`：每周期发射、无依赖core先执行。
- `tests/test_raven_private_decode.py`：异步消费无CPU等待、过期签名、依赖拆分、
  buffer别名拒绝，以及24/3与32/2的K步/q2不丢分枝检查。

完整CPU suite：128 passed，11 skipped，14 subtests passed。另有GPU短测、
compileall及git diff检查。取消/复杂拒绝仍主要是CPU覆盖，不声称已完整GPU验证。

结果目录（run_config、summary、逐请求ID、日志及逐块账本）：

- `results/raven_private_decode_isolation64_gpu6_20261001`
- `results/raven_private_async_k64_gpu6_20261001`：未拆批早期原型。
- `results/raven_private_async_k_split64_gpu6_20261001`：拆批早期原型。
- `results/raven_private_async_control64_256_gpu6_20261001`
- `results/raven_private_async_k_split64_256_gpu6_20261001`
- `results/raven_private_async_k_split_no_timing64_256_gpu6_20261001`
