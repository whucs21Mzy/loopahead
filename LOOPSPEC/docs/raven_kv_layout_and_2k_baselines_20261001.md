# Raven KV 布局与 2048-token 对照

> 2026-10-01 更正：官方模型对照已确认当前Raven共享适配改变了
> SandwichBlock、Q/K bias、RoPE和进入coda前的归一化。下文测速是错误
> 模型实现的执行记录，不能作为正确Huginn推理的性能结论。详见
> [重复输出根因](repetitive_output_root_cause_20261001.md)。

## 切换与协议

用户明确选择优先2k并保留完成的3k结果。已核对原3k manifest 的进程
身份，停止仅属于该实验的worker及服务器；未停止其它用户GPU作业。
保留全部原始日志/输出，未完成套件标记 interrupted_by_user；已完成
响应另存 partial_requests.json，未完成响应不伪造吞吐或周期。
原3k根目录的 interruption.json 记录保留项。

新实验：`results/raven_matched_2k_20261001/`，coordinator PID52261。

| GPU | 模式 | 调度 |
|---|---|---|
| 6 | native_sglang | 仓库的recurrent模型适配 + 原生SGLang调度器 |
| 8 | native | 原始LoopSpec，S32/K1/q2在16轮 |
| 9 | online16 | 当前最佳Raven spinefull168普通宽波前 |

每模式arithmetic两轮，再mixed三个提示各两轮，恰好2048输出token，
ignore_eos、greedy、seed0、BF16权重/KV、静态内存比例统一0.84，保留
CUDA graph；不改循环数、不启用固定投影/单split/多步core图。
融合配置与上一轮一致：16节点、深度14、门槛2、spine reserve2、history
support1/span8、完整缓存链同stage出生、原生live-row容量168；没有
独立目标块或补算。所谓minblock6在online16模式仅影响相关统计，
不构成块提交。每请求新自动机，q1接受仍须由完整final有序解锁/提交。

2k使用0.84而3k尝试为0.80，因此两个长度的数据不用于精确直接A/B。
每模式固定一张卡，均为3090，但仍有跨卡偏差，不是同卡交叉对照。
本轮结束自动汇总comparison.json；失败/不足长度不进入有效吞吐。
原始SGLang没有同义pipeline_cycles，周期列必须N/A而非0。

## 已完成数据：不是整套实验最终结论

### Raven arithmetic 2k，两请求/模式

| 模式 | 聚合decode tok/s | 均值周期/请求 | 普通core行/请求 |
|---|---:|---:|---:|
| SGLang GPU6（仅首个完整请求） | 6.51839 | N/A | N/A |
| LoopSpec GPU8 | 65.4557 | 2078 | 65504 |
| spinefull168 GPU9 | 113.0867 | 489 | 63533 |

decode tokens总数均4094（每响应首token来自prefill），decode时间
62.5461/36.2023秒。融合对LoopSpec完整2048输出ID两轮均一致。
SGLang首个请求decode2047token/314.034808秒，完整2048ID与两种
LoopSpec路径均一致；第二轮尚未结束，不能伪装成两轮最终汇总。
跨卡观察融合/LoopSpec约1.73×、周期减少76.47%。
周期减少主要包括更宽普通批次，不能解释为目标计算量减少76%。
融合q1树调用154/请求、树接受1971/请求，独立块调用和块接受均0。
树图的core行不在上述普通core行中，不将其隐藏为零开销。

实际LoopSpec/融合KV池各81551槽，K/V各6.42GiB。

### Raven mixed 2k，六请求/模式

LoopSpec63.51487 tok/s、2100.5周期/请求；融合113.40882 tok/s、
475.33333周期/请求，跨卡约1.79×。普通core行66590.33/64197.33，
融合q1树调用152.67/请求、树接受1998.33/请求。
提示0/1在两轮中完整ID一致，提示2（重复模式）在两轮的首个生成
token已经不一致。未取得同长度SGLang mixed结果；不能将该项当作
已验证无损加速，也不能把首token差异归因为后续自动机命中。
GPU8/9对应全部2k任务已经退出；GPU6继续SGLang第二轮和mixed。

### 现有3k参考，不与2k混算加速比

- Raven GPU6 arithmetic：首个完整3072请求，decode3071token /
  478.2113秒 = **6.42185 tok/s**。第二请求被用户优先2k的操作打断。
  保存在原3k路径 `raven/gpu6/arithmetic/sglang/native_sglang/partial_requests.json`。
- Ouro-1.4B GPU9 mixed：三模式均完成六请求，SGLang47.64294、
  LoopSpec129.64391、融合193.91023 tok/s；后两者周期均值3226.3333 /
  1422。原生SGLang周期N/A。同卡融合/LoopSpec约1.50×，融合/SGLang
  约4.07×。mixed prompt0/1仍在0-based165/141发生LoopSpec/融合
  漂移，prompt2一致；因此是带漂移的性能比较，不称无损加速。

## KV问题的根因与结构性解法（方案，尚未实现）

Raven实际物理attention层：pre2/core4/post2，KV宽度5280，BF16。
现有LoopSpec全局pool中，每个slot都在8层预留K/V。一个core role写
4层但其它4层的对应存储空置；pre/post只写2层，另外6层空置。
32个core循环角色各有独立timeline，还包括pre与q1/q2/final三个post
timeline，不能互相覆盖。当前一套全局allocator把它们当同类slot。

按3072输出估算（不含prompt/在途/分枝/临时空间）：

- 现布局：`(32+1+3) × 8 × 3072 × 5280 × 2(K/V) × 2(bytes)`
  ≈ **17.40GiB KV**。
- 按角色紧凑：`(32×4 + 1×2 + 3×2) × 3072 × 5280 × 2 × 2`
  ≈ **8.22GiB KV**。
- 以上是代码布局理论估算，不是已经实现后的测量，也不保证吞吐按
  内存比例提升。标准SGLang最终post仅一次，132个虚拟层更接近8GiB；
  LoopSpec另有两个早期post readout，不能完全删去其KV。

推荐分三步：

1. 按pre/core/post设置独立物理KV缓冲与allocator。core的32轮仍在
   core池内分配不同slot，不共享不同循环深度的KV。容量由模型层数、
   S/K、实际readout深度与在途预算推导，不硬编码Raven32/Ouro4。
2. Cursor/slot ownership显式携带role；prefill、普通decode、tree/block
   shadow映射、fork/rollback/release全都按role分配和归还。不能仅改
   allocator容量，因为当前attention的layer buffer仍按原全局slot读写。
   对同一role父子允许prefix共享；不同role绝不将相同局部slot视为同一KV。
3. 捕获图保持各角色地址稳定，分池图保留独立ring/cursor，核对各层
   hidden/KV与输出ID、拒绝回退、事件生命周期，再执行2k/3k回归。
   先在普通LoopSpec实现可开关原型，再扩展q1树/宽波前；不要同时
   改投影、attention split或循环数，以免无法隔离误差。

另一种实现是virtual-layer紧凑表，将core循环展开为逻辑KV层、权重仍
共享；但LoopSpec一个普通批次混合不同循环stage，attention要支持逐行
KV层寻址，改动比按角色分池更大，不宜作为第一步。也不要使用native
baseline的运行时layer_id修改去并发切层，会破坏graph/并行安全。

不推荐先用FP8 KV掩盖容量问题（改变误差条件），也不能释放完整attention
仍需读取的已提交前缀。提高memory fraction是2k过渡，不是3k结构性解法。

本轮只改测评编排，未实现KV分池或修改任何模型运行时代码。
CPU回归351 passed、13 skipped、20 subtests；编排单测9项通过。
