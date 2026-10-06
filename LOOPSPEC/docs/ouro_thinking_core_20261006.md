# Ouro Thinking：core 行与算子优化实验（2026-10-06）

这轮已实现原生数值路径的 norm 融合、可控的窄批宽投影，以及 Ouro 的 q1 离路径状态复用原型。两模型均完成 8 提示 × 2 轮较长输出复核：1.4B 的 norm 候选提升 1.51%，2.6B 的 norm＋窄 QKV 候选提升 1.28%，完整输出 ID 与各自原融合控制全部一致。行预算削减和离路径复用未带来可靠整体收益，尚未实现显著加速。不能把局部 kernel 加速、较短输出或改变思考轨迹当作整体无损收益。

## 固定协议与记录位置

两个 Thinking checkpoint 均保留完整 S=4、K=1、q2=2。融合控制使用 8 节点、深度 6、门槛 2、保留 2 个备选节点；q1 更新、联合普通／树 core、普通因果宽波前和 CUDA Graph 均开启。不启用独立块 TARGET_VERIFY 或额外 bonus 前向。

官方聊天模板开启 thinking，按正常 EOS=2 结束；`</think>` 仅是思考／回答边界。`cap` 是最大输出长度，不强迫每个请求输出到该长度。每个优化均与同卡融合控制比较完整输出 ID；与 LoopSpec 的不同输出轨迹另行统计，不宣称全程严格一致。

主目录：`results/ouro_thinking_core_20261006_v1/`。每组保存 `manifest.json`、`commands.json`、严格源码摘要及 `source.tar.gz`。`core_comparison.json` 比较优化组与 `fusion_reference`，`summary.json` 比较融合与新跑的 LoopSpec。`*_outputs.txt` 包含完整思考与回答，`*_outputs.json` 额外保留输入／输出 ID、停止原因及每请求周期、core 行、树兑现统计。

## 已完成：算子／行预算筛选

每个模型同卡顺序执行 4 个提示（乘法、GSM8K 鸭蛋、代码去重、流水线解释），1 轮，最大 1024 token。1.4B 在 GPU9，2.6B 在 GPU3。吞吐是总 decode token／总 decode 秒，不是请求 TPS 的简单平均。

| 配置 | 1.4B tok/s | 周期 | 2.6B tok/s | 周期 |
|---|---:|---:|---:|---:|
| LoopSpec，共享已有 SiLU／RoPE 优化 | 125.96 | 3,448 | 75.04 | 3,348 |
| 原融合控制 | 132.56 | 3,271 | 85.25 | 2,699 |
| 仅 post norm＋残差融合 | 134.16 | 3,271 | 86.32 | 2,699 |
| 两处 norm 消费者融合 | 134.15 | 3,271 | 86.55 | 2,699 |
| 精确树图宽 1..8 | 129.15 | 3,337 | 85.62 | 2,699 |
| 已观测未命中树边剪枝 | 127.77 | 3,271 | 85.58 | 2,698 |
| norm＋精确图宽 | 129.13 | 3,337 | 85.17 | 2,699 |
| norm＋树边剪枝 | 133.41 | 3,271 | 85.38 | 2,698 |

两处 norm 融合与融合控制在两个模型均为 4/4 完整输出 ID 一致，输出数、周期、core 行、树接受及最终兑现计数一致。这里只隔离算子收益，不是自动机质量提升。乘法和鸭蛋题最终答案分别为 391、18；本组未检测到周期性死亡重复。2.6B 流水线解释达到长度上限，不能说四个请求都正常 EOS。

精确图宽保留逻辑预算，只删 dummy 行：2.6B core 行从 18,343 降到 18,256（0.47%），收益很小；1.4B 有一个请求发生输出漂移，且整体更慢，不能作为无损优化。剪枝每模型只有 3 次调用跨越图宽桶，总计节省 12 个树图行；普通后继计算抵消后，2.6B 总 core 行未降。不开启这些实验性行预算作为默认。

## norm 的计算路径与正确性

新增 `LOOPSPEC_OURO_NORM_FUSION=off/post/both`，默认 `off`。

- `post`：将最后一次 post-FFN RMSNorm 与残差相加合并。
- `both`：再将 post-attention RMSNorm 与后续 add-RMSNorm 合并。
- 沿用本环境 FlashInfer CuTe 的线程布局、归约顺序和窄精度舍入边界；第二处 norm 使用原生 fused-add-norm 的 FP32 残差和，而不是先将和舍入到 BF16 再归一化。
- 当前只放行 D=2048、1..64 行、连续 CUDA BF16／FP16。CPU、其他布局、batch-invariant、旧 CUDA norm 后端、fp32 residual 等不兼容路径退回原实现。

随机输入的 1/4/8/13/24/64 行、BF16／FP16 与当前原生 norm 逐元素一致，CUDA Graph 重放通过。真实模型固定输入、固定 hidden／KV／映射状态检查中，1.4B 的 11/12 行及 2.6B 的 9/11/13 行，各物理层 hidden、最终写入 KV 均完全一致；每次诊断后恢复 live state 的摘要也完全一致。

固定状态完整 core 的冷缓存对照：norm `both` 约节省 0.6–0.9%，与完整吞吐仅小幅增加一致。不能用减少 24／48 对算子发射推导同等比例的整体加速。

对应源码：`modeling/ouro_norm.py`、`modeling/ouro_norm_cute.py`、`loopspec/ouro_norm_core_probe.py`。诊断 JSON：`probe_14b/norm_probe/norm_core.json`、`probe_26b/norm_probe/norm_core.json`。

## 真实联合批宽的投影对照

旧投影实验只替换 17..32 行，8 节点树加普通行通常只有 9..13 行。因此新增显式宽度窗口和 64／128 列 tile；原来的默认窗口和 `off` 默认不变。

| 模型、实际宽度 | native core ms | QKV N64 ms | QKV＋output/down N64 ms |
|---|---:|---:|---:|
| 1.4B，11 行 | 4.4436 | 4.4078 | 4.3622 |
| 1.4B，12 行 | 4.5629 | 4.5312 | 4.4785 |
| 1.4B，10 行 | 4.5445 | 4.5133 | 4.4570 |
| 2.6B，11 行 | 8.5222 | 8.4705 | 8.3753 |
| 2.6B，13 行 | 8.7777 | 8.7107 | 8.6267 |
| 2.6B，9 行 | 8.6866 | 8.6257 | 8.5074 |

这是每次从相同真实状态执行完整 core，含 attention、KV 写入及 inline IO 的 CUDA 事件中位数。8 轮交替，单次图重放，恢复、64MiB 读写 L2 驱逐代理与发射 guard 都不计入事件区间；不能把诊断请求 TPS 用于性能排名。

QKV 单 split、N64／N128 在这些真实状态上各层 hidden／KV 均逐元素一致，完整 core 约快 0.5–0.8%。output／down split-K 的完整 core 优势只有约 1.5–2%，但 KV 最大绝对差达到 0.09375–0.2265625；数学线性映射相同不等于 BF16 执行或完整输出一致，所以不将该方案默认开启。

源码：`modeling/ouro_projection.py`、`loopspec/ouro_thinking_kernel_probe.py`。原始记录在 `kernel_probe_14b/kernel_probe/thinking_kernels.json` 和 `kernel_probe_26b/kernel_probe/thinking_kernels.json`；记录真实激活摘要、每层误差、KV 误差、算子相对 FP32 误差和完整 core 时延。

## Ouro q1 离路径状态复用原型

联合 core 已将树根排除在普通行之外，未发现同根双算。新的原型针对另一种重复：树里实际计算过、但未选入 q1 主路径的节点，之后成为 q2／最终拒绝修复头时又从 q1 重算。

新增 `LOOPSPEC_OURO_Q1_STATE_REUSE=off/store/reuse`（默认 off），复用 Raven 的完整身份与逐角色 KV 所有权检查，但按 Ouro 结构保留 `injected=None` 和唯一 `core-0` 角色。只缓存离路径真实节点；普通行和已经进入波前的主路径不做重复快照。

缓存独立保留 q1 endpoint hidden、真实完整 token 前缀、绝对 input index／position、原生 argmax／top-k 和已计算的物理 KV slot。安装必须同时匹配上下文、位置、读取边界及已就绪的父级 core-0 游标，只放行尚无状态的 stage-0 lane；不会让已推进 lane 回退。安装后保留 q1 进度，并在普通波前继续其余三轮；只有父级 FINAL 才能选择／提交它。

`store` 只复制和保留所有权、不跳过模型工作，是与 `reuse` 对应的开销消融。CPU 测试覆盖无 injection、选中路径不额外持有、树所有者释放后缓存存活、拒绝／EOS 清理、读边界错配、逐角色前缀校验及状态安装。Raven 的随机初始化禁用条件不变，不改变任何模型的初始隐状态策略。

### 状态复用短测结果

记录在 `reuse_short_14b`、`reuse_short_26b`。每模型 256-token 上限、乘法与鸭蛋题，同卡顺序比较关闭／只存／复用；这不是完整答题／长输出结果。

| 模型、配置 | tok/s | 总周期 | 总 core 行 | 与融合控制 ID 一致 |
|---|---:|---:|---:|---|
| 1.4B，关闭 | 142.49 | 552 | 3,533 | 2/2 |
| 1.4B，只存 | 146.32 | 552 | 3,533 | 2/2 |
| 1.4B，复用 | 143.17 | 579 | 3,409 | 1/2 |
| 2.6B，关闭 | 94.72 | 518 | 3,186 | 2/2 |
| 2.6B，只存 | 92.26 | 518 | 3,186 | 2/2 |
| 2.6B，复用 | 95.20 | 514 | 3,168 | 2/2 |

1.4B 复用 15 个树节点、最终使用 9 个，但一个请求改变轨迹，周期增加，不能把总行下降当作严格同输出收益。2.6B 复用 9 个节点、最终使用 7 个，同输出下省 4 周期、18 个总 core 行（0.56%）；整体仅约 +0.52%。所有请求结束时缓存项、待接续 receipt、共享 KV 租约都归零。

只存组不减少任何行／周期，却出现百分之几的吞吐波动，说明极短测试里的小幅速度变化不能当作可靠收益。两模型随后在 `reuse_screen_14b`／`reuse_screen_26b` 完成 4 类提示和 1024-token 上限复核，不将缓存原型默认开启。

1024-token、4 类提示的进一步复核已完成：

| 模型、配置 | tok/s | 周期 | decode token | core 行/token | ID 一致请求 |
|---|---:|---:|---:|---:|---:|
| 1.4B，原融合 | 128.27 | 3,271 | 2,819 | 7.22 | 4/4 |
| 1.4B，离路径复用 | 120.43 | 3,781 | 3,128 | 7.69 | 1/4 |
| 1.4B，复用＋norm／QKV | 121.98 | 3,781 | 3,128 | 7.69 | 1/4 |
| 2.6B，原融合 | 86.78 | 2,699 | 2,747 | 6.68 | 4/4 |
| 2.6B，离路径复用 | 85.47 | 2,701 | 2,708 | 6.74 | 2/4 |
| 2.6B，复用＋norm／QKV | 85.18 | 2,701 | 2,708 | 6.74 | 2/4 |

1.4B／2.6B 分别复用 157／109 个真实树节点，最终使用 82／58 个，缓存和共享租约均完整清理。但总工作／周期并未受益，1.4B 乘法与解释思考不再在 1024 内结束；不是死亡重复，却不满足旧控制的完成率。不得拿只保留的一两条完全相同请求的正向 TPS 子集代替整体结果。

这说明“已计算节点被复用”仍不等于“关键提交路径省周期”。下一步若再探索，应限制到真正阻塞 FINAL 续接的修复头，保留关键后继进度，并逐事件核对 producer/consumer 的完整状态依赖；不能仅凭 q1 命中增加继续提前出生低兑现分枝。不同图宽、状态来源或 KV 路径可能造成输出漂移，其具体起点仍需专门固定状态对照；本组没有证明漂移只来自某个投影。

## 较长输出复核

记录：`confirm_14b`（GPU9）、`confirm_26b`（GPU3）。8 类提示、2 轮、最大 1536 token、正常 EOS；保留新跑的 LoopSpec，并额外给 LoopSpec 同样的 norm 优化。反向执行融合候选顺序，检查 norm＋窄 QKV 能否在完整输出一致的情况下保持收益。

1.4B 已完成：原融合 144.15 tok/s，norm 146.33 tok/s（+1.51%），norm＋窄 QKV 144.80 tok/s（+0.45%）。三组均 11,068 周期、71,702 core 行、10,424 decode token，全部 16 请求输出 ID 一致，16 个正常 EOS、12 个算数答案正确，无周期性重复告警。norm 的两轮分别 146.47／146.19 tok/s，原融合为 143.09／145.22；收益虽小，但本轮没有输出长度或工作量变化。

给 LoopSpec 同样 norm 后为 129.85 tok/s；融合 norm 为其 1.127 倍（同提示吞吐比）。融合与 LoopSpec 仅 2/16 完整输出 ID 相同，这不是 1.127 倍严格无损证明。

2.6B 也已完成：原融合 85.40 tok/s，norm 85.89 tok/s（+0.57%），norm＋窄 QKV 86.49 tok/s（+1.28%）。三组均 10,156 周期、70,414 core 行、10,872 decode token，全部 16 请求输出 ID 一致。14 个请求正常 EOS，两个流水线解释请求到 1536 上限，与原融合相同；12 个算数答案正确，无周期性重复告警。norm＋窄 QKV 两轮为 87.63／85.39 tok/s，原融合为 86.21／84.62。不同卡／轮次的历史成绩不参与这个增益计算。

本轮完整汇总如下，单位 tok/s：

| 配置 | 1.4B，GPU9 | 2.6B，GPU3 |
|---|---:|---:|
| LoopSpec，共享已有算子优化 | 129.08 | 71.72 |
| LoopSpec＋本轮 norm | 129.85 | 71.84 |
| 原融合控制 | 144.15 | 85.40 |
| 融合＋norm | 146.33 | 85.89 |
| 融合＋norm＋窄 QKV | 144.80 | 86.49 |

2.6B 的共享 norm 公平对照为 85.89／71.84 = 1.196 倍，同样只代表同提示吞吐，完整 IDs 仅 2/16 匹配。86.49 的候选还额外启用了窄 QKV，不能把其与仅加 norm 的 LoopSpec 的差距全部归于树／流水线算法。

两模型原融合控制与算子候选的 core 行/token 分别固定为 6.879／6.477，而 LoopSpec 为 5.204／4.871。这轮仅减少单位工作耗时，没有减少周期或实际 core 工作；收益的大小不能证明已解决块级兑现。

### 本轮候选与完整模型输出

1.4B 的候选 arm 为 `fusion_norm_both`，2.6B 为 `fusion_norm_qkv64_narrow`；后者显式设置 QKV policy、1..16 行窗口、N64 tile 和 norm `both`。新开关仍默认关闭，现有 `launch_ouro_thinking.py` 的部署 profile 未改成这些候选；通过下面的 core benchmark 选择 arm 才会应用这组配置。

- [1.4B 完整思考与回答](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_core_20261006_v1/confirm_14b/fusion_norm_both_outputs.txt)、[完整 ID／逐请求计数](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_core_20261006_v1/confirm_14b/fusion_norm_both_outputs.json)、[同输出比较](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_core_20261006_v1/confirm_14b/core_comparison.json)。
- [2.6B 完整思考与回答](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_core_20261006_v1/confirm_26b/fusion_norm_qkv64_narrow_outputs.txt)、[完整 ID／逐请求计数](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_core_20261006_v1/confirm_26b/fusion_norm_qkv64_narrow_outputs.json)、[同输出比较](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_core_20261006_v1/confirm_26b/core_comparison.json)。

## 复现命令

以下从 `LOOPSPEC` 目录执行，替换模型、GPU 和新结果目录；结果目录不能已经存在，且不要在测试期间修改运行源码。

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    PATH="$PWD/.venv/bin:$PATH" CUDA_VISIBLE_DEVICES=9 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    .venv/bin/python scripts/benchmark_ouro_thinking_core.py \
    --model models/Ouro-1.4B-Thinking --gpu 9 \
    --root results/ouro_thinking_core_new_confirm \
    --cap 1536 --rounds 2 --ids 0,1,2,3,4,5,6,7 \
    --arms loopspec_norm,fusion_reference,fusion_norm_both,fusion_norm_qkv64_narrow \
    --reverse
```

诊断将 `--arms ... --reverse` 换成 `--kernel-diagnostic` 或 `--diagnostic`，并使用新目录和较短上限。它们会将诊断 TPS 标为不可排名，而保留逐层／KV／固定状态测量。

状态复用消融使用 `--arms fusion_reference,fusion_q1_store,fusion_q1_reuse`。候选 `fusion_norm_qkv64_reuse` 同时带 norm、窄 QKV 和离路径复用，只有分离消融证明有益后才考虑组合。

## 验证与未解决问题

- 本轮扩展后的相关 CPU 回归：451 passed、58 skipped（GPU 测试明确跳过）。GPU 上投影／单 split／norm 测试：72 passed。`git diff --check` 通过。
- 小幅数值一致的算子收益已测得，但还没有明显缩减总 core 工作。
- 最终 1536 上限复核中，1.4B／2.6B 约 34.6%／30.2% 树在祖先失效后没有最终兑现。q1 与 final 的一致率约 83.8%／88.3%，不能把过去其他模型／提示里的 90%+ 当作本组实测。
- 每树最终兑现的非根输入仅 0.82／1.03，明显低于局部 q1 接受长度 2.39／2.66。下一步更应针对真正阻塞 FINAL 的修复头和后继，检查完整上下文与逐角色 KV，并证明减少真实 core 行／提交等待；不继续堆叠低收益独立模型前向。
- 12 组运行的 `complete.json` 均记录 `completed=true`、`source_integrity=true`，完整源码与输出已保存；本轮 GPU 测试进程均已退出。

当前保持所有新优化为显式开关，没有覆盖已保存的 Thinking 最佳配置，也未改权重或上传模型。
