# Raven/Huginn 结构修复及短测

2026-10-02续查：进一步恢复checkpoint FP32 RoPE表，独立发现GPU6
SiLU非确定性异常，并在GPU8/9重测结构及真实KV写入；参见
`raven_parity_followup_20261002.md`。本文跨卡吞吐不能据此当作无损结论。

## 修复范围

修复的是共享 Raven builder，因此标准 SGLang 调度器、原始 LoopSpec
和融合版都会使用相同的新模型结构；没有通过重复惩罚隐藏坏输出。

- 按本地 checkpoint 的权重键选择四重 SandwichBlock、两重 Llama 或
  OLMo 布局，不再用 head_dim 猜测。明确的 raven_block_layout 可以覆盖。
- Huginn-0125 恢复 norm_1/2/3/4 和正确残差位置。
- 加载并在 RoPE 前应用全部8个训练 Q/K bias；TP加载按head切片。
- 恢复相邻维度的复数式 RoPE，trig与旋转乘加在FP32完成后再转回
  激活dtype，保留官方共享Q/K布局，不使用Llama的半维配对。
- coda前后都应用同一ln_f，post只读hidden，不覆盖还要继续循环的状态。
- 保留原始SiLU输出转回激活dtype再与gate相乘的舍入边界。
- Raven默认严格检查训练参数的漏载与未知键，只忽略明确可重算的
  freqs_cis/rotary inv_freq。24个此前漏载的训练张量现在完整加载。
- 推理模型统一requires_grad=False，避免Torch fallback在图捕获准备
  时保留autograd链。首次捕获OOM与此有关；关闭梯度后捕获成功。

主要代码：modeling/raven.py、raven_ops.py、contracts.py、components.py、serving.py。
没有修改下载的模型文件；没有修改Ouro的数学计算。

## 模型数学正确性

脚本：scripts/audit_raven_corrected_layers.py。
数据：results/raven_structure_layer_audit_20261001_cachelayout/layers.json。

同一真实checkpoint，BF16，固定S=32，同输入、position和完整初态，
两路都使用官方的SDPA及同一B/H/S/D KV布局。native侧使用实际修复的
block、投影、归一化、RoPE、adapter和lm_head。诊断只把RadixAttention
后端替换为与官方相同的SDPA，并用官方cache的逻辑层编号进行对照。

一次9-token prefill，加两次单token增量decode：

- 每次132个block输出hidden逐位一致（max/mean abs均0）。
- 每次132个逻辑attention层完整K/V逐位一致（包含历史前缀）。
- 全部logits逐位一致，三次top1一致。
- 加载在strict参数覆盖检查下成功。

这证明本次检查覆盖的模型结构计算一致。**不是**整个SGLang
Triton attention、KV写入/映射、CUDA Graph或树/宽波前的逐位等价证明。
首轮诊断还发现诊断后端自身不同的KV排布会改变SDPA舍入结果；在
两侧排布一致后上述误差归零。不能将这个诊断差异误判成模型层错误。

CPU回归：358 passed、13 skipped、20 subtests passed。
新增tests/test_raven_model_structure.py覆盖实际checkpoint布局、四重
norm和bias映射、RoPE、严格加载、post双norm及默认RoPE元数据兼容。

## 最终64-token速度复测

结果根目录：results/raven_corrected_final_short_20261001_retry1。
汇总：comparison.json；各请求完整输入/输出ID和文本在对应requests.json。
运行脚本：scripts/run_raven_corrected_short.py。

GPU6/8/9均RTX3090，分别运行标准SGLang、LoopSpec、融合。
BF16，S32/K1，q2在16轮，temperature0，ignore_eos=True，raw prompts。
arithmetic一条、mixed三条，每条64token，各两轮。
每个请求decode_tokens为63（prefill输出的第一个token不计入decode）。
吞吐按总decode tokens/总decode seconds计算，不取单请求速率算术平均。
CUDA Graph保持开启；LoopSpec与融合均保留普通流水线。
KV预留比例0.55，融合为原来的spinefull168：16树节点、最大深度14、
门槛2、spine reserve2、branch-local q1 top-k、cached births full、wide
ordinary wavefront容量168；独立target块、补算、私有推进和多步融合关闭。
此配置原先是在错误模型上选出的最佳值，不是修正模型上重新调优后的最佳值。

| 提示集 | SGLang tok/s | LoopSpec tok/s | 融合 tok/s | LoopSpec平均周期 | 融合平均周期 |
|---|---:|---:|---:|---:|---:|
| arithmetic | 6.5505 | 6.7092 | 5.5607 | 757.0 | 778.5 |
| mixed | 6.5341 | 6.8897 | 6.0030 | 703.17 | 728.83 |

这是跨同型号卡的短测，仅用于修复后基线；没有同卡轮换和长上下文
统计，不能作稳健的论文加速比结论。SGLang不执行LoopSpec流水线，
其周期列不能直接与pipeline_cycles对应，故不伪造该计数。

融合相对LoopSpec：arithmetic吞吐0.829倍，周期多2.84%；mixed吞吐
0.871倍，周期多3.65%。本轮没有观察到融合加速。

## 输出、接受率和解释限制

当前输出不再是旧实现的单个3/8/C/空格退化。arithmetic能输出391，
技术提示能生成说明，pattern能描述alpha/beta/gamma/delta模式。
但仍会重复题目或句子，并有算术错误：例如某些购物题输出451和403；
这类错误在下载版参考模型中也曾出现。修复模型结构不等于提高模型能力。

三模式最终输出ID**并非全相同**：arithmetic中LoopSpec相对SGLang首差
在20/2，融合在17/2；mixed中pattern两轮相同，其余请求存在差异。
Raven初始化含随机hidden，启动时seed0并不能确保不同批次/调度/分枝
消耗完全相同的初态；同一SGLang服务两轮也生成不同续写。
此外真实attention后端还可能有数值差异。**未独立分离这些因素，
不能把全部ID差异只归因于随机性，也不能宣布整个融合无损正确。**

流水线first_accept/(first_accept+first_reject)统计：

| 提示集 | LoopSpec | 融合 | 融合q1树平均接受长度 |
|---|---:|---:|---:|
| arithmetic | 44/126=34.92% | 49/130=37.69% | 650/238=2.731 |
| mixed | 143/378=37.83% | 131/385=34.03% | 2232/705=3.166 |

这里是各自生成轨迹上的决策统计，不是固定前缀下独立测出的q1模型
准确率。树接受长度只表示通过q1验证，不表示通过32轮最终验证。
因此原来的高接受率及60/110+tok/s不能沿用：旧低熵退化输出人为
降低了预测难度；修正后K1草稿不足以可靠推进很深的未来波前。
当前纯Torch的HF舍入归一化和FP32 RoPE也保留了明显执行开销。

## 下一步顺序

1. 固定/共享相同绝对位置的初态及teacher-forced前缀，再比较真实
   DECODE与树/宽波前的Q/K/V、KV写入和最终预测，建立端到端正确性。
2. 在正确模型上重新选q1深度，先比较K1/2/4，q2实际深度固定16
   （second倍率分别16/8/4），S32不变。再讨论自动机树结构的收益。
3. 对Huginn的FP32 RoPE与正确舍入norm/SiLU做GPU融合，逐层回归
   保持本次数学基线；随后再做2k/3k与正常EOS/真实长回答对照。

所有旧输出及失败的短测目录完整保留；本轮测试服务已退出，6/8/9已释放。
