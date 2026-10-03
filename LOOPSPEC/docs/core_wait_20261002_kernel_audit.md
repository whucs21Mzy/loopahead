# Raven core 内核与提交等待：独立审计

本文件记录本轮局部内核验证和对当前代码、对照设计的只读复核，**不包含
新的端到端吞吐结论**。RMS 实现由本审计 agent 完成，模型 hook 和主 benchmark
由其它 agent 完成；因此对 hook/对照的复核独立于其实现，但不是对 RMS 自身
的独立第三方审查。未修改上游安装环境、模型权重或全局默认。

## 1. 为什么不能直接删普通 core 行

当前 best 的 `executor._forward_runtime` 已将 pending 树根及 prefetched q1
节点排除出普通 stage-0 core；`_fill_raven_ordinary_q1_suffix` 让已验证缓存
节点直接从 `proposal_stage + 1` 出生。`RavenJointCoreKGraphs` 只在首步
gather、末步 scatter，中间 K 次仍是模型定义的真实 core 迭代。

没有发现可直接删除的重复根 core、重复缓存 q1 core。q2 与 q1 不同只能
用于决定是否暂缓推测行，不能证明 q1 后代已被最终拒绝；提前停车可能省掉
后来被剪枝的工作，也可能延误最终选中的分枝，必须分别统计。

使用上一轮 GPU7 正常 EOS 八题的原始请求指标核对：

| 配置 | 普通 core 行迭代 | 树节点实际图行 | 普通 core 模型批次 | 周期 |
|---|---:|---:|---:|---:|
| LoopSpec | 60,256 | 0 | 14,720 | 1,840 |
| POST-on 融合 | 56,152 | 3,709 | 12,208 | 1,534 |

每树 q1 验证 K=8，所以融合普通＋树的行迭代代理为
`56,152 + 3,709 × 8 = 85,824`，比 LoopSpec 的 60,256 多约 42.4%。每臂
1,535 个 decode token，在所有 token 都只算一次 S32 的理想情况下，需要
49,120 个 core 行迭代。这个数只提供**行迭代下界**，不是可直接删除的行数，
更不是 FLOPs、时延或潜在加速比上界：推测行、树拒绝、不同批宽的权重读取
摊销、attention 前缀长度都会改变成本。

当前收益来自更少的实际模型批次及连续 final 提交，而非更少总行迭代。
305 个无提交周期仍未下降。按已有有序 final 账本，它们是 24 启动 + 164 个
q2 纠正空档 + 39 次全新后继各 3 周期。已计算 off-path 树节点只覆盖其中
14 个最终选中的 q2 候选，不能把复杂 sibling 缓存当成已证实的大收益方向。

原始证据：
`results/joint_post_normal_gpu7_20261002_v1/gpu7_raven_joint_post_normal/screen/`，
以及 `joint_core_long_wait_audit_20261002.md`。

## 2. RMSNorm：保持原 reduction，减少小 kernel 与中间搬运

入口为 `modeling/raven_norm.py:install_raven_rmsnorm`，开关
`LOOPSPEC_RAVEN_FUSED_RMS=1`，默认关闭。模型 hook 覆盖 Huginn sandwich
block 的四个 norm（prelude/core/coda 均使用该 block）和最后的 norm；其它
Raven block layout 不受该 hook 影响。保留已有 module、Parameter 和权重
装载名称，不复制/改写 norm 权重。

只接管确定性模式、CUDA、二维、输入/weight 同 dtype、无 residual、无
variance override 的 `cast_x_before_out_mul=True` 路径；不支持的情况回退
原 `_forward_method`。允许单位列 stride 的非紧密行布局。

实际执行三段：

1. FP32 cast 与平方合为一个 elementwise kernel，输出真实 FP32 square。
2. **直接调用上游 `mean_dim`**，保留原 1024-column chunk 顺序、reduction
   kernel、FP32 结果和运行时除法。
3. epsilon、rsqrt、输入缩放、窄 dtype 舍入、weight 乘法合为一个 kernel。
   显式在 weight 乘法之前窄化，禁止 FMA fusion。

BF16 常规路径约 8 个 kernel 变为 3 个；没有缩短 S/K、跳过模型 norm 或
省略 recurrence，没有增加模型近似。该收益也适用于 LoopSpec 基线，不是
ECHO 特有的算法收益。

### 被否决的全融合尝试

初版把窄输入加载、平方、1024-column sum 与输出全部放入单 kernel。
小测试多数通过，但 100 组 BF16 压力测试发现 50 个元素不同，其中两组
最大 BF16 误差分别为 0.03125、0.0078125；一个 FP16 测例也发现差异。
编译 IR 显示 BF16 load 与原 FP32 mean 的输入布局不同，Triton reduction
允许重排，不能仅凭源码都写 `tl.sum` 就声称累加次序相同。

该版本已从运行时代码中移除，没有进入端到端计时。当前保留原始 mean 的
三 kernel 版本，不把其失败解释成可以默认接受的数值漂移。

### 已执行的验证

物理 GPU1，RTX3090；事先在沙盒外确认空闲，未使用 GPU6：

- `tests/test_raven_norm.py`：**99 passed**，包含 BF16/FP16/FP32、1/3/8/16/
  24/32/64 行、H5280、非紧密行布局、1024 chunk 边界及尾部、零/极小/大
  数、epsilon 0/1e-8/1e-5/1、signed zero、NaN/Inf、CUDA Graph replay。
- 实际 `RMSNorm.forward_native` 在 batch-invariant context 中与安装后的
  module 输出逐位一致；module 的 weight Parameter 身份保持不变。
- 最终 BF16 压力测试 100 组、64×5280、跨九个数量级，共 **33,792,000** 个
  元素，**逐位差异 0**。

这些是局部算子精确性证据，不是所有硬件/编译器版本或模型所有层的无条件
证明。非有限值测试比对语义与 NaN 位置，不主张 NaN payload 位模式一致。

### CUDA Graph 微基准

最终版结果保存在 `results/raven_rms_micro_gpu1_20261002_v2.json`，脚本
`scripts/benchmark_raven_rms.py`。BF16 H5280，同随机输入与 weight，使用
CUDA Graph replay 计时；原生参照显式调用相同 batch-invariant mean。

| 行数 | 原生 RMS μs | 三 kernel RMS μs |
|---|---:|---:|
| 1 | 13.035 | 6.315 |
| 4 | 12.515 | 6.410 |
| 8 | 12.768 | 6.511 |
| 16 | 13.325 | 6.551 |
| 24 | 13.616 | 6.583 |
| 32 | 14.061 | 6.960 |
| 64 | 16.587 | 7.598 |

这是 norm 局部约 2× 的微测，不是 Raven TPS。v1 JSON 保留的是此前仅融合
尾部的四 kernel 版本，不能混入最终版的结果。JSON 中 `fused_tail_ms` 是
沿用的字段名称；v2 实際计时包含最终的 cast/square kernel。

## 3. adapter hook 的只读复核

`RavenRecurrentExecutor.forward` 仅在
`LOOPSPEC_RAVEN_TWO_SOURCE_ADAPTER=1` 时尝试本地两源 GEMM，否则继续原始
`torch.cat((hidden, injected)) → adapter`。该方法不是缓存 injected 投影，
也不是分别计算两次 BF16 GEMM 再相加；保留一个 FP32 accumulator 和
原 K64 tile 次序，包括 H5280 在 K tile 中间的 split。

`try_two_source_adapter` 检查 deterministic/small-invariant 实际启用、TP1、
非量化、非 LoRA、bias-return 语义、BF16 同设备、支持行宽等条件，不适用时
返回 None 让模型回原路径。本审计没有重复执行该 agent 的 GPU 验证，也
不在本文件引用尚未独立读取的 adapter 性能数字。

## 4. benchmark 公平性复核

`scripts/benchmark_core_wait.py` 将以下因素分开：仅 RMS、仅 adapter、两者
同时、仅 conflict parking，并以 POST-on/bulk-off 的上一版融合为共同控制。
所有臂内存比例 0.70，normal EOS，官方聊天模板，同一 S32/K8 和初态 policy。

选择器会保留所有 `arm=loopspec` 的控制组，因此即使只选择一个融合臂，
仍运行 fresh 原始 LoopSpec、K 图 LoopSpec、RMS LoopSpec、RMS＋adapter
LoopSpec。不得把通用内核收益都归给 ECHO：最终应同时报告相对原始 LoopSpec
和相对同样内核优化 LoopSpec 的比值。

框架现有 `speedup_vs_loopspec` 字段以第一个原始 LoopSpec 的吞吐为分母，
**不是相对优化基线**；报告需要另算后者。`--reverse` 保留第一个原始
LoopSpec，反转其它所有臂（也包括优化控制），并非仅反转融合臂。

每臂检查冻结源码，保存请求输出 ID/文本、EOS、计时和工作量。多个控制
按顺序相互对照，再将后继融合与最近控制逐请求核对；在所有控制都逐位
一致时，这与原始基线的 ID 比较具有传递性。

诊断 `fusion_kernels_check` 和 shadow 停车账本被标为不参与计时。q2 冲突
停车保留 hidden/KV，不做最终授权；其 `held_core_rows` 是延后工作，不是
已省掉的工作。必须核对实际 recurrent rows、模型批次、周期、最终输出，
不能只凭停车次数宣称加速。

同前轮一样，全部使用诊断性按位置 seed0 初态，不等于发布 HF 的 global-RNG
初始化轨迹，也不构成原始模型答题准确率评估。端到端结果另由主报告记录。
