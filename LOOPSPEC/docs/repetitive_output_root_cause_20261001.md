# 2k/3k 重复输出：官方模型对照与根因

后续结构修复已完成，并进行了同初态数学对照与64-token三模式复测：
见 `raven_structure_repair_and_retest_20261001.md`。本文描述的旧结果和
旧适配诊断仍有效，不能用新代码追认旧吞吐数据。

## 已确认的结论

Raven/huginn-0125 的当前 SGLang 模型适配改变了 checkpoint 的计算结构。
原生 SGLang、原始 LoopSpec、ECHO 融合都共享这个错误构建器，因此三条
路径之间的输出一致性不能证明它们正确执行了发布的 Huginn 模型。
旧 Raven 吞吐/接受率仅是这份错误实现的执行数据，不能作为正确 Huginn
推理的论文性能结论。此前基于这些输出宣称 Raven 适配正确的结论撤回。

Ouro 的重复也不能全部归因于 ignore_eos：同一 arithmetic 提示在两种
EOS 政策下仍生成完全相同的128-token重复输出。下载版 HF forward
使用 eager attention、不使用 KV cache、固定完整四轮时，也复现了
这个循环，且64个输出 ID 与两个 SGLang EOS 对照的前64个完全一致。
因此这条短提示的贪心重复并非服务端 KV 缓存特有故障，强制2k/3k
进一步放大了它。本轮没有做 Ouro 逐层等价审计，不能据此宣布所有
提示或树/块 serving 路径均无误。

## 官方 Raven 32-token 实验

GPU8，下载的 `raven_modeling_minimal.py` 原始 forward、SDPA、RoPE、
SandwichBlock、完整逐角色缓存，BF16，固定32轮。直接使用保存的
prompt_token_ids，所以 BOS/tokenizer/输入字符串不同的解释已排除。
仅使用本地 RavenConfig 和 tied-weight metadata 来兼容 Transformers5；
未修改下载模型的 forward，也没有修改 serving 运行时。

每个官方请求重设seed0；旧服务还经历warm-up和前序请求，因此并未
逐位对齐随机初态。记录的first_id_mismatch不能单独量化某一错误的
贡献；结构源码差异、漏载训练参数及输出退化是独立证据。

| 提示 | 当前适配输出开头 | 发布模型输出开头（原文摘录） |
|---|---|---|
| `Solve: 17 * 23 =` | ` 333333333333...` | ` ?\nThe answer is: 17 * 23 = 391\nAs an explanation: 17 * 23 = 391` |
| mixed0：购物算术题 | `Answer: 488888888...` | `The answer is:\n17 boxes with 23 pencils each = 451 pencils\n48 pencils given away = 451 - 48 =` |
| mixed1：技术说明 | `A B C C C C ...` | `The following example shows how to use the looped transformer to implement a simple counter.` |
| mixed2：重复模式 | 全部为空格 | `The rule is that the pattern starts with alpha, then beta, then gamma, then delta...` |

官方 mixed0 中451仍是算术错误；本实验展示的是发布模型能产生连贯
输出并在直接乘法题中得到391，不代表它所有题目都答对。

完整输入、输出、前5步top5 logits、旧输出ID及差异位置：
`results/raven_official_output_audit_20261001/requests.json`。
模型dtype和实际Q/K bias幅度：同目录 `model_audit.json`。

当前2k arithmetic只有2种token ID，其中“3”（ID51）连续2047次；
mixed0的“8”连续2045次，mixed1的` C`连续2046次，mixed2同一空格
token连续2048次。这些输出没有65505/65508终止token，退化在头几个
token已经开始，不能仅归因于回答结束后被迫继续。

## 四处已定位的模型数学差异

1. **SandwichBlock被错误替换。**
   `modeling/contracts.py` 用head_dim猜测Llama/OLMo布局；huginn-0125
   head_dim96被选为raven_pre，builder构建MaterializedLlamaDecoderLayer。
   原模型每块有norm_1/2/3/4，实际为
   `x = norm_2(x + attn(norm_1(x)))`，再
   `x = norm_4(x + mlp(norm_3(x)))`。
   当前变为 `x += attn(norm_1(x))`，再 `x += mlp(norm_2(x))`。
   两个归一化缺失，norm_2的位置也错误。
2. **训练好的Q/K bias未加载。**
   原模型在RoPE之前加 `attn.qk_bias`，当前bias=False的Llama attention
   没有对应参数/运算。8块bias在官方BF16模型中max_abs约0.063～0.221，
   并非全零。权重日志明确报告25个未匹配tensor：16个norm_3/4、8个
   qk_bias和一个freqs_cis。后者可重算，前24个是实际训练参数。
3. **RoPE配对方式错误。**
   发布模型以相邻维 `(0,1),(2,3)...` 做complex-like旋转；当前Llama
   默认rope_is_neox_style=True，按两半维度配对。qkv权重未相应重排，
   因而不是等价实现。
4. **遗漏进入coda前的ln_f。**
   官方iterate_forward在32轮后先做ln_f，再执行coda，最后再次ln_f。
   当前PostExecutor直接对raw recurrent hidden执行coda，仅末尾ln_f。

这些是计算函数改变，不能当作BF16或attention split的微小数值漂移。
KV容量问题仍然存在，但它不足以解释上述早期输出退化；也不能先通过
改变草稿树或加repetition penalty掩盖错误模型。

源码位置：

- 官方SandwichBlock：`models/huginn-0125/raven_modeling_minimal.py:512`。
- 官方Q/K bias：同文件463；RoPE：1678；循环出口ln_f：760。
- 错误布局推断：`sglang_recurrent/modeling/contracts.py:47`。
- 当前builder/映射：`sglang_recurrent/modeling/raven.py:36`、128。
- 当前post顺序：`sglang_recurrent/modeling/components.py:192`。
- 漏载证据：`results/raven_matched_2k_20261001/raven/gpu6/arithmetic/sglang/native_sglang/server.log:11`。

## Ouro EOS 短测

GPU9，当前原生SGLang调度器，Ouro-1.4B BF16，同一保存的输入ID，
greedy，max_new_tokens128。arithmetic两政策的128个ID完全一致，均
length结束，输出从正确391进入反复 `**Math**\nSolve: 17 * 23 = 391.`。
mixed0两政策均生成128token且给出正确49/0的算术过程，但逐ID不同，
首个差异在11；此处未做重复轮次/官方对齐来确定差异来源。
完整数据：`results/ouro_eos_output_audit_20261001/requests.json`。

## Ouro 下载版 HF forward 对照

GPU9、BF16、四轮（`exit_at_step=3`）、eager attention、无 KV cache，
每次重算完整前缀，最大64个新token，使用同一保存的输入ID。模型
forward 来自下载的 `models/Ouro-1.4B/modeling_ouro.py`。兼容处理只在
诊断进程中补充旧config默认字段、tied-weight metadata，以及
Transformers5移除的普通RoPE初始化接口（使用原来的inv_freq公式），
没有改动下载模型文件或serving实现。

arithmetic输出仍为 `391.\n\n**Math**\nSolve: 17 * 23 = 391.` 的循环，
64个ID与SGLang开启/关闭EOS停止的输出前缀完全一致，未出现EOS。
mixed0也给出连贯算术步骤；64个ID与ignore_eos=True的SGLang前缀
完全一致，与ignore_eos=False首个差异在11。这里是两条提示的输出
对照，不是全模型逐层等价验证，也不是公平吞吐测试。

数据：`results/ouro_hf_repetition_audit_20261001_retry2/requests.json`。
Ouro配置和tokenizer的EOS均为ID0；mixed0生成的ID2是`<|im_end|>`，
不等于该配置EOS。原测试给的是raw prompt，没有应用chat template，
所以还需单独评估正确对话格式和任务停止规则，不能靠固定长度续写
判断回答完成情况。

因此短算术补全、temperature0、固定3k不适合单独证明真实长文本吞吐。
后续有效性能评测应同时看EOS正常结束的任务、输出质量和真实长回答；
保留固定长度对照时也需报告重复度与一致性。

## 后续修复顺序

先实现与实际checkpoint一致的SandwichBlock、Q/K bias、相邻配对RoPE
和两次ln_f；完整加载全部训练参数，并对漏载参数失败退出。按实际
结构元数据/权重确定变体，不用head_dim猜测归一化结构。

随后在同token/position/初态下核对官方与serving每层Q/K/V、hidden、
最终logits与缓存增量decode，再比较普通LoopSpec及树/宽波前。完成
这一正确性基线后再重测吞吐、接受长度和KV分池收益。

本轮任务为诊断：新增三个诊断脚本/结果，未修改模型运行时或checkpoint。
原始错误实现的输出和性能记录完整保留。
