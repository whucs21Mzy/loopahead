# Raven 结构修复后：数值、设备与端到端正确性复核

## 本轮实际修改

1. 增加 `LOOPSPEC_RAVEN_POSITION_SEED` 诊断开关。同一绝对 position
   使用相同的初始 hidden，不受树节点数量、批次顺序或全局 RNG 消耗影响。
   默认仍使用发布模型的随机初始化；本开关不是发布版 global-RNG
   轨迹的复现，也不是已确定的生产初始化策略。
2. **恢复 checkpoint 中保存的 FP32 `freqs_cis`。** 以前将其当成可忽略
   的派生 buffer，重新计算 CPU/GPU trig 表会产生约 1e-7 的差异，
   进而改变少数 BF16 Q/K。现在严格校验形状，并加载到每个 Huginn
   rotary buffer，dtype 转换仍保留 FP32 精度。普通、树与块共享此模型。
3. 修复逐层 trace 对四重 norm 的支持。Huginn 直接调用 QKV projection，
   没有经过 LlamaAttention.forward；现在在 block 入口绑定 batch，
   并记录 norm_1/2/3/4 对应阶段。这些诊断仅在显式启用时工作。
4. 新增真实 attention/KV 审计、独立 SiLU 算子审计、同卡三模式短测脚本。
   新短测会先检查基础算子稳定性，失败则不启动模型；保留每个请求输出
   ID/文本，分别统计重复性与跨模式一致性，不把 HTTP 成功当作正确性。

没有关闭正常 CUDA Graph 或普通流水线；没有修改下载模型文件，
没有为消除异常而添加重复惩罚、改权重或重置 GPU。

## 结构数学：在 9 卡重新确认

`results/raven_structure_saved_rope_gpu9_20261002/layers.json`

脚本 `scripts/audit_raven_corrected_layers.py`：真实 BF16 checkpoint、S32、
同输入/初态、两侧同一 SDPA、同一 KV 布局，一次9-token prefill和两次
增量 decode。每步132个 hidden、132层全部历史 K/V、完整 logits 均
逐位相等，最大误差0。这是结构计算的检查，不代表真实 Triton 后端、
树或波前的端到端逐位证明。

CPU回归：361 passed、13 skipped、20 subtests passed。

## 真实 SGLang 后端：KV 写入正确，attention 有数值差异

`results/raven_real_attention_kv_write_gpu9_20261002/layers.json`

脚本 `scripts/audit_raven_real_attention.py` 使用实际 Triton attention、
实际 KV pool 和 request mapping，固定诊断初态，teacher-forced 相同前缀，
single split；逐层追踪执行刻意使用 eager，以记录每个逻辑层，非速度测试。

- 三步中，每步132层的物理 KV 读出，与实际送入 RadixAttention 的
  K/V 所构成的历史序列逐位相同，write_key/write_value 最大误差0。
- 第一层 raw projection、旋转后 Q/K/V、历史 KV 与发布版逐位一致。
- prefill 第一层所有已记录子阶段逐位一致；第一个 hidden 差异在
  recurrent 首层（逻辑层2）的后续计算中。本轮未给该层所有子阶段打点。
- 首次单 token decode 第一层 attention 输出最大误差0.046875，
  mean abs约0.0007703，o_proj最大误差0.00390625；差异发生在第一层
  投影和 KV 已相同的条件下，不能归因于该层错写 KV。
- 三步最后 logits 最大误差依次0.125、0.140625、0.1640625。
  top-1依次为2609/2609、10/10、475/49。
- 最后一次参考 top-1/top-2 margin为0，native为0.0625。这个实例明确
  说明数值路径差异可改变并列/近并列 argmax；不是全部差异的通用解释。

四步同类记录（含完整 top5）：
`results/raven_real_attention_healthy_gpu9_20261002/layers.json`。
single split没有保证 Triton与SDPA逐位相等。本轮没有证明树、宽普通
波前和块路径的所有 KV 也正确，不应外推本节结果。

## 独立设备相关异常：不是普通 BF16 舍入

`results/raven_operator_audit_20261002/gpu6.json`
`results/raven_operator_audit_20261002/gpu8.json`
`results/raven_operator_audit_20261002/gpu9.json`

同一保存的实际 MLP projection 输入、同一 Torch2.11.0+cu130，
脚本不加载模型，不运行 attention，不运行流水线。每种算子重复20次：

| 检查 | GPU6 | GPU8/9 |
|---|---|---|
| CPU→GPU输入与回读，测试后输入未变 | 逐位一致 | 逐位一致 |
| BF16乘法、加法、转FP32 | 逐位一致且重复稳定 | 逐位一致且重复稳定 |
| BF16 SiLU | 非确定；对CPU最大误差2.7648 | 对CPU逐位一致，重复稳定 |
| FP32 SiLU | 非确定；对CPU最大误差3.2421 | 重复稳定；对CPU最大误差约2.38e-7 |

使用连续输入、FP32 SiLU或FP32 sigmoid后再做BF16舍入，均没有绕过
GPU6异常。GPU8/9相同测试正常。此结果定位到设备相关的当前计算环境，
不能仅凭此断定硬件故障，也没有证明具体驱动、编译器或设备部件原因。
没有重置 GPU、修改时钟或安装新驱动。暂停在GPU6做正确性/吞吐对照。

与之相符，固定初态及single split的跨卡运行中，GPU6原生SGLang两轮
arithmetic输出仍不同；转到GPU8后，同一模式两轮稳定。相关跨卡结果
保留于 `results/raven_saved_rope_parity_20261002`，不用于无损加速结论。

可独立复测（由调用者选择空闲物理卡；本轮GPU检查均在沙盒外执行）：

```sh
CUDA_VISIBLE_DEVICES=8 .venv/bin/python scripts/audit_raven_silu.py \
  --output /tmp/raven_operator_check.json --fail-on-instability
```

不提供source时使用固定CPU随机输入。GPU9的合成输入也已通过：
`results/raven_operator_synthetic_20261002/gpu9.json`。
短测worker的预检也已实际验证：GPU6使用合成输入时返回exit 2，
在模型服务启动前终止；记录于
`results/raven_operator_preflight_guard_20261002/sglang_operator_sanity.json`。

## 同一GPU8、保留图与流水线的32-token短测

结果：`results/raven_saved_rope_same_gpu8_20261002/comparison.json`。
命令：`scripts/run_raven_parity_short.py --gpus 8 --length 32 --kv-splits 1`。
arithmetic和购物题各两轮，每条32token（decode统计31）；S32/K1/q2=16，
BF16，position seed0，ignore_eos。三模式顺序运行，无同卡并发。
融合仍用旧spinefull168、16树节点、depth14/gate2；未开独立target块。
该旧最佳设置来自错误结构实验，不是正确模型上重新调优的最佳。

| 模式 | 总decode token/总decode秒 (tok/s) | 平均pipeline_cycles |
|---|---:|---:|
| 标准SGLang调度器＋共享Raven适配 | 6.533 | 不适用 |
| 原始LoopSpec | 6.516 | 431.5 |
| 融合 | 7.050 | 383.0 |

全部12次请求成功、输出长度正确，三模式各自两轮ID完全一致。
但跨模式ID没有完全对齐：LoopSpec/arithmetic首差29，购物题一致；
融合/arithmetic首差2，购物题首差3。两轮的首差位置均相同。
因此**不能将约8.2%的吞吐差、约11.2%的周期差作为无损加速结论**。
不同生成轨迹本身也影响接受率与周期数。

实际输出未被后处理，查看：

- `results/raven_saved_rope_same_gpu8_20261002/sglang/native_sglang/requests.json`
- `results/raven_saved_rope_same_gpu8_20261002/loopspec/native/requests.json`
- `results/raven_saved_rope_same_gpu8_20261002/fusion/online16/requests.json`

SGLang和LoopSpec均能在直接乘法题输出391；购物题仍会给出错误451。
融合直接乘法仍输出391但有重复，购物题输出错误12/14。
模型结构修复不等于模型能力提升，也不等于融合端到端正确性已确认。

## 下一步仍需修复/确认

1. 在GPU8/9上，对融合首差之前的**同一前缀**核对普通/树/宽波前的
   初态、父级hidden、逐角色KV依赖和最终logit margin，隔离普通宽批次
   与树缓存复用，不能把全部首差都归因于数值误差。
2. 在上述检查基础上，研究Raven逐节点DECODE式树验证，匹配原生
   attention路径；当前parallel Raven树仍走TARGET_VERIFY。
   即使attention一致，行数变化的GEMM仍需单独核对。
3. 明确生产用每请求/每位置latent耦合策略。诊断seed开关只是隔离变量；
   不能用启动seed假定不同分枝自然共享原始随机初态。
4. 正确性通过后重新调优K1/2/4，再恢复2k/3k吞吐比较；旧错误结构
   的60/110+tok/s及旧接受率不能沿用。
