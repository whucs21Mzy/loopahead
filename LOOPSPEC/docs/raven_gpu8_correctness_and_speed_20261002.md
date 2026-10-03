# Raven：GPU8 正确性与性能重建

仅使用物理 GPU8，不使用 GPU6，不改变 GPU 时钟/驱动，不修改模型权重。
本轮保持真实 Huginn 四重 norm、Q/K bias、保存的 FP32 RoPE 表、coda
入口/出口 norm 和完整 S32 目标。旧错误结构的约120 tok/s不是有效基线。

## 新增的安全优化（默认关闭）

1. `LOOPSPEC_RAVEN_FUSED_ROPE=1`：一个 Triton kernel 合并 Q/K bias 与
   adjacent-pair RoPE。bias 先舍入到 activation dtype，旋转使用 FP32，
   禁止乘加融合，输出仍共享 Q/K storage stride。没有减少模型层或轮数。
2. `--echo-q1-tree-decode-attention`：Raven 树按每节点普通 DECODE 的
   prefix+ancestor KV 列表计算注意力。GPU 直接从原树 mask 紧凑化祖先，
   无 CPU 读回。仍使用 SGLang 后端、CUDA 图及普通流水线。
3. `LOOPSPEC_RAVEN_SMALL_INVARIANT_GEMM=1`：确定性模式的小批次 BF16
   GEMM 保持上游 K=64/N=128 tile 和累加过程，固定 M tile 从128缩为16。
   使用上游原 kernel，不显式填充输入。只覆盖1..64行BF16，其他形状/类型
   保留原路径。两种调度器安装同一补丁；普通 cuBLAS 默认计算不受影响。

固定 M=16 并不是与 cuBLAS 单行逐位一致的新保证，而是保留**确定性模式**
已定义的数值目标。不能将这一配置与默认cuBLAS轨迹混作无损对照。

## 内核与结构检查

- GPU8：实际55 heads/dim96 RoPE、树 DECODE 元数据、small GEMM，
  33 tests passed。GEMM测试包含所有行的单行对照、非连续输入、K/N尾tile
  和bias；不是只检查首行。
- CPU全套（最终q1发射门控加入后）：370 passed、42 skipped、20 subtests passed。
- 真实 checkpoint、同一SDPA及初态：fused RoPE与发布实现每步132层
  hidden、KV、logits逐位一致，共3步。此检查不是实际Triton attention
  或任意树前缀的全量证明。
  `results/raven_fused_rope_gpu8_20261002/layers/layers.json`
- 实际55头RoPE graph replay微测：1/3/16/32行原Torch分别约
  0.0201/0.0235/0.0331/0.0345 ms，融合分别约
  0.00383/0.00424/0.00399/0.00446 ms。
  `results/raven_fused_rope_gpu8_20261002/microbench_actual55_heads.json`
- 实际QKV/adapter/gate-up/down尺寸、1/4/16/32行small GEMM微测：
  与上游确定性kernel全输出逐位一致、首行不随行数改变；耗时降低
  2.1..4.3倍。内核收益不等于整机收益。
  `results/raven_fused_rope_gpu8_20261002/invariant_gemm.json`

## 数值首差与同卡完整三模式短测

所有对照固定诊断用 `LOOPSPEC_RAVEN_POSITION_SEED=0` 和attention single
split。这消除了随机初态的批次/RNG耦合变量，但**不是发布版 global RNG
轨迹的复现，也尚不是已确定的生产初态策略**。每个模式保留输出文本/ID。
两个提示为直接乘法和购物算数，各两轮，ignore_eos；不是全量gsm8k。

未开启确定性模式，fused RoPE+DECODE树+关闭宽普通波前后，32-token
跨模式首差仍在（LoopSpec算数29，融合算数2/购物3）。只替换树attention
不能消除行数相关投影差异，也不能用此结果宣称无损加速。
`results/raven_fused_decode_standard_gpu8_20261002/comparison.json`

上游确定性模式的16-token测试，全部8个跨模式请求对照和模式内两轮
输出ID一致，树确实工作（共20次树、34接受节点），但吞吐偏低：原生
2.365、LoopSpec3.812、融合3.699 tok/s。该样本不包含第29个token。
`results/raven_deterministic_decode_gpu8_20261002/comparison.json`

加入small GEMM后的32-token测试，全部12次请求成功、长度完整，8个跨
模式ID对照及各模式两轮均一致，包含先前第29位置的差异。结果：

| 方法（S32、K1、q2=16、同一确定性目标） | decode tok/s | 平均周期/请求 |
|---|---:|---:|
| SGLang原生调度器+共享修正Raven | 6.420 | 不适用 |
| LoopSpec | 6.607 | 386.0 |
| 融合、16树、深度14、门槛2、普通波前 | 6.231 | 386.0 |

`results/raven_small_invariant_gpu8_20261002/comparison.json`
输出：上述目录下 `sglang/native_sglang/requests.json`、
`loopspec/native/requests.json`、`fusion/online16/requests.json`。

融合共94次树调用、146个q1接受节点，但最终first_accept=40、
first_reject=84（约32.3%）。树接受与最终提交是两件事：在这个正确目标下
K1预测质量较差，树缓存不能减少已提交路径的等待；树只增加了开销。
保持输出一致是数值路径检查，不代表模型答题正确或长输出不会重复。

## K 深度扫描（持续落盘）

`scripts/scan_raven_correct_q1_depth.py` 在GPU8串行扫描K2/K4/K8，
S32和q2=16固定，仍为16树/深度14/门槛2，普通波前，确定性+small GEMM。
每条32token、两个提示各两轮；复用上面同数值目标的SGLang输出作ID对照，
不把旧基线速度当作当轮重新计时的结果。

报告与逐请求输出：`results/raven_correct_q1_depth_gpu8_20261002/scan.json`。
扫描已完成，6组均成功，全部与原生4个请求ID一致：

| K | LoopSpec tok/s | 融合 tok/s | 两者平均周期/请求 |
|---|---:|---:|---:|
| 1（前一组三模式测试） | 6.607 | 6.231 | 386.0 |
| 2 | 15.332 | 13.088 | 123.5 |
| 4 | 18.130 | 16.220 | 69.0 |
| 8 | 16.884 | 14.921 | 42.0 |

K4是这两个32-token提示上的短测最优，不是完整benchmark最优。K增大后
周期下降，但每周期计算更多轮，因此K8比K4慢。树缓存普通模式同K周期
完全不变，树额外计算使整体降速；这组不支持“草稿树已提升整体吞吐”。
扫描脚本早期输出的tree_reused=0使用了错误统计键，**不代表没有复用**；
实际请求的`q1_tree_reused_rows`为准。脚本和scan.json已修正，K2/K4/K8
融合分别复用268/118/66行。未修改原始请求的时间、输出或统计值。

下一组64-token、K4、同卡三模式新计时，启用普通宽波前以批量接续q1
缓存链，仍不开独立target块：
`results/raven_correct_wide_k4_gpu8_20261002/comparison.json`。
已完成，12次请求全部成功，8个跨模式ID对照以及模式内重复全部一致：

| 方法，K4、64 token | 汇总 tok/s | 平均周期 |
|---|---:|---:|
| SGLang | 6.394 | — |
| LoopSpec | 18.708 | 134.0 |
| 融合普通宽波前 | 17.656 | 123.5 |

乘法题LoopSpec两轮约29.54/29.46 tok/s、86周期，融合约30.84/31.65
tok/s、66周期；购物题LoopSpec约13.71/13.69 tok/s、182周期，融合约
12.32/12.29 tok/s、181周期。合并按总decode token/总秒计算，不能
把两类提示的tok/s直接算术平均。宽波前对高q1命中提示减少周期，但
低命中提示多算树且基本不减周期，整体仍逊于同K LoopSpec。

目前没有恢复120 tok/s，也没有证明树对正确模型所有提示都有收益。

## 最终q1命中率发射门控消融

新增默认关闭的`LOOPSPEC_RAVEN_Q1_TREE_MIN_PARENT_ACCEPT`。
仅Raven tree-cache路径使用：记录最近32条有q1提议的最终lane结果，
前16条warmup，低于门槛则不发射树、走普通q1；每16个被冷却的合格
发射机会允许一次probe。普通final仍持续更新该统计，所以不依赖树
重新启动才能恢复。此处final lane可能包括后来被剪的候选，不是
“仅已提交token命中率”的严格估计，因此只是计算任务准入启发式。

该门控不改变最终接受、KV身份校验、拒绝回退、q1 logits自动机更新，
不关闭CUDA图或普通流水线。配置门槛0.65的同卡64-token三模式消融：
`results/raven_correct_wide_k4_parent_gate_gpu8_20261002/comparison.json`。
已完成，仍全部输出ID一致、模式内重复一致。原生6.401、LoopSpec18.693、
融合18.962 tok/s；后两者平均周期134.0/122.5。相比前一轮融合17.656，
本轮低收益树门控减少了无效计算，但融合超过同轮LoopSpec仅约1.4%，
不能据这两轮小样本宣称显著性能优势。

乘法题树调用不变（每轮16次），0次被新门控抑制，66周期，
30.42/31.65 tok/s；购物题每轮树调用从24减到4，45次发射机会被门控
拒绝，179周期，13.67/13.64 tok/s。原生最终验证仍完整执行。

下一组保持K4、门槛0.65及S32，仅将q2提议深度16改为8，探索拒绝后的
等待；三模式再独立计时、保存输出并对齐：
`results/raven_correct_wide_k4_q2d8_gpu8_20261002/comparison.json`。
q2的8轮只是提议深度，不是将目标从32轮减少到8轮。
该组已完成且输出全部一致，但速度更差：原生6.398、LoopSpec17.136、
融合16.365 tok/s，后两者平均周期139.0/120.5。融合乘法题周期从66
降到58，但速度降到约28.4 tok/s；购物题约11.5 tok/s、183周期。
不能仅按周期数挑配置。保留q2=16，不接入q2=8作为推荐设置。

最后对当前较优K4/q2=16/门控0.65/宽波前延长至128token再对齐：
`results/raven_correct_best128_gpu8_20261002/comparison.json`。
已完成：三模式所有128-token输出逐位一致、模式内重复一致，原生6.348、
LoopSpec21.861、融合22.232 tok/s；后两者平均周期227.0/209.5。
融合乘法题40.70/41.30 tok/s、104周期；购物题15.29/15.21 tok/s、
315周期。原生调度器是共享修正Raven的SGLang，并非未安装适配的上游模型。
这仍不是2k/3k完整benchmark。命令（输出目录须为新目录）：

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    CUDA_VISIBLE_DEVICES=8 .venv/bin/python scripts/run_raven_parity_short.py \
    --output results/raven_correct_best128_repeat --gpus 8 --length 128 \
    --first 4 --second 16 --fused-rope --tree-decode-attention \
    --ordinary-wavefront wide --deterministic-inference --small-invariant-gemm \
    --tree-parent-acceptance-floor 0.65
```

## 宽波前容量再消融

容量不是一直固定168：在当前K4/q2=16条件下，原生出生界限推导的
`max_rows=sum(row_birth_sizes)`仅为18。普通宽波前默认继承该上限。
上面128-token乘法题每轮树接受143节点、复用133行，却只批量出生最多
5条缓存lane，统计`deferred_cached_birth_rows=87`。87是各次延后计数之和，
并不表示87条唯一token/分枝被丢弃。

新增短测参数`--wide-rows 32`显式覆盖融合的宽波前容量；现有调度校验
要求容量仍覆盖原生出生界限，且普通拒绝/角色KV校验不变。容量遵循
模型S/K/X推导，不把32写死为通用模型的默认容量。

只重测融合128-token，用刚完成的同卡、同目标原生输出比较：
`results/raven_correct_wide32_gpu8_20261002/worker_comparison.json`。
原生/LoopSpec的计时复用上一轮，必须标注，不冒充本轮重新计时。
容量32已完成，4个输出均与原生128-token ID一致，两轮也完全一致；
吞吐23.426 tok/s，平均185.5周期。相比容量18，汇总速度提升约5.4%，
周期减少约11.5%。乘法题47.11/47.61 tok/s、73周期，最大缓存出生宽度
6、延后计数49；购物题15.61/15.52 tok/s、298周期，最大出生宽度7、
延后计数0。对照LoopSpec21.861、227周期，仍是小提示集的短测。

继续单独试容量64，不改变其他项，结果落在：
`results/raven_correct_wide64_gpu8_20261002/worker_comparison.json`。
容量增大也可能增加低收益在途计算和权重重复读取，不预设其必然更快。
容量64已完成，输入prompt ID及4个输出128-token ID均与原生一致，
两轮也一致；汇总24.028 tok/s、177.0周期。乘法题53.34/54.31 tok/s、
56周期、最大缓存出生宽度13、延后计数6；购物题15.48/15.46 tok/s、
298周期、最大宽度7、延后计数0。容量32/64的四个请求都退出正常。

本轮当前较优配置为：S32、q1=4、q2=16、16树/深度14/门槛2、
普通宽波前64行、最终q1命中率发射门槛0.65、DECODE树attention、
fused RoPE、确定性small GEMM、single split、诊断position seed0。
不开独立target块，不关闭普通流水线或decode CUDA Graph。

| 128-token短测，同一GPU8/数值目标 | 汇总decode tok/s | 平均周期/请求 |
|---|---:|---:|
| 原生SGLang调度器（复用上一轮计时） | 6.348 | — |
| LoopSpec，K4/q2=16（复用上一轮计时） | 21.861 | 227.0 |
| 融合，18行 | 22.232 | 209.5 |
| 融合，32行 | 23.426 | 185.5 |
| 融合，64行 | 24.028 | 177.0 |

64行相对LoopSpec的观察值：汇总快约9.9%，周期少约22.0%；样本仅
乘法和购物两个提示各两轮，不是mixed或全量gsm8k，不做显著性结论。
不要把53.8 tok/s的乘法题吞吐当作整个提示集吞吐。
对照的输入/初态/目标一致不代表与默认随机初态/cuBLAS轨迹一致，也不
代表回答语义正确。ignore_eos固定输出128token；模型在EOS后继续生成
的重复文本未被清洗或隐藏。

复现该较优设置时，在上面三模式128-token命令中增加`--wide-rows 64`，
并换成新的输出目录。原生与LoopSpec不应用这个融合容量覆盖。
实际输出：`results/raven_correct_wide64_gpu8_20261002/fusion/online16/requests.json`。
测试已结束，服务正常退出，无本轮残留后台测试；仍未达到120 tok/s。
下一步应先扩展正确性/容量长测，再分析接受路径尚未覆盖的GPU计算，
不能把128-token结果直接外推到2k/3k。

## 剩余重点

1. 确认更深q1能否在ID一致前提下降低周期，并单独比较树相对同K LoopSpec。
2. 再探索q2深度及普通宽波前，不同时打开昂贵独立target块。
3. 对最优短测配置延长生成、使用mixed/arithmetic实际提示；短测不能替代
   2k/3k结果，也不能证明任意前缀/长上下文逐位一致。
4. 初态耦合、attention单split与确定性目标必须写入实验配置，不能把诊断
   条件隐藏后宣称复现发布模型的全部采样轨迹。
