# Raven 修复预热与 Thinking 连续提交实验

2026-10-06。本轮完成 Raven-Llama 与 TinyLlama 的修复预热消融，并将 Thinking 的修复头及真实 q1 后继接入普通因果波前。结论是：两个 Raven 小模型减少额外修复工作有受控收益；Thinking 虽能保住部分后继进度，但候选兑现率不足，尚未形成稳定的吞吐提升。

## 测试范围和决策

所有模型保持自身完整目标循环、CUDA graph、普通流水线及父级 FINAL 授权。Raven 固定 S32/K8/q2=16、8 节点、深度 6、门槛 2、warmup 32；Thinking 固定 S4/K1/q2=2、同样的 8/6/2 主树、reserve 2，官方 Thinking 模板及正常 EOS。单 split 与数值 kernel 在各自的 LoopSpec 和融合臂中对齐；本轮没有重测 AR，不拼接历史 AR 数值来计算加速比。

Raven 在 0/1 卡正序和反序各跑两轮，四个 base-completion 提示、cap 512、serving capacity 2048。Thinking 在 3/9 卡分别跑 cap 512 和 1024，每组四个提示、一轮、serving capacity 4096。cap 是上限，不强制越过 EOS；全程避开 6 卡，全部作业已完成。

Raven 新增两个显式 lean preset，不更改共享 Huginn preset 或隐式默认。Thinking 新开关默认 off；本轮所有修复变体均不替换当前部署配置。新增代码和相关回归共 508 项 CPU 测试通过，GPU 各臂退出成功、源码冻结检查通过。

## Raven 修复预热消融

改变的只有额外修复行数、准入 gain，或关闭“额外修复＋其依赖的 sibling 状态缓存”这一整包。主树仍有 8 节点，q1 自动机更新、普通因果宽波前、joined core/K/post、FINAL-prefix 读出及原生 q2 备选保持不变；不是关闭 ECHO 树或 LoopSpec 的原生拒绝回退。

主统计由新鲜 LoopSpec 定义相同的复读排除集：Llama 取提示 0/3，排除 pencil 和 pipeline；Tiny 取 0/1/3，排除 pipeline。下表周期和 core 行是每臂两轮筛选子集的总和。有效 core 行迭代不等于 padded GEMM FLOPs；缓存避免的行已排除，不能再减一次。

| 模型及配置 | 正序 tok/s | 反序 tok/s | 周期 | 有效 core 行迭代 |
|---|---:|---:|---:|---:|
| Llama 同 kernel LoopSpec | 64.45 | 64.42 | 1,248 | 39,648 |
| Llama 现有修复参考 | 99.41 | 98.98 | 640 | 54,848 |
| Llama 修复行上限 2 | 103.40 | 未复测 | 640 | 54,384 |
| Llama gain 0.05 | 105.36 | 104.06 | 640 | 52,240 |
| Llama 关闭额外修复 | 106.39 | 105.45 | 640 | 51,888 |
| Tiny 同 kernel LoopSpec | 61.88 | 61.76 | 2,868 | 91,216 |
| Tiny 现有修复参考 | 93.92 | 94.91 | 1,498 | 130,896 |
| Tiny 修复行上限 2 | 94.83 | 94.56 | 1,498 | 129,088 |
| Tiny gain 0.05 | 92.71 | 未复测 | 1,514 | 121,216 |
| Tiny 关闭额外修复 | 98.46 | 96.57 | 1,518 | 120,272 |

反序运行还在首端测了完全相同的参考：Llama 103.15、Tiny 90.72 tok/s，周期和行数不变。对照自身有约 4% 的跨臂波动，因此不赋予小于此量级的单次差值统计显著性。关闭额外修复两次都胜出，且胜过反序两端的参考，方向较一致；仍是小范围筛选，不是全任务全局最优。

主子集上，Llama 参考 370 个修复出生、0 个最终兑现；关闭后 core 行减少 5.4%，周期完全不变。Tiny 参考 1,318 个出生、18 个最终兑现；关闭后 core 行减少 8.1%，代价是多 20 个周期（1.34%），净吞吐仍更高。这支持“少量修复收益被大量额外行抵消”，不支持“关修复会让所有周期下降”。

每个模型、每次运行各臂的全部八个请求 ID 都与同卡 LoopSpec 完整一致，包括被排除的复读提示。此处并未依靠改变生成轨迹提高速度。

但输出质量有明确限制：base 乘法题继续生成新的模板化算术 Q/A；pencil 算术和去重函数存在原生错误。排除死亡复读不等于答题正确，也不能把该筛选推广成非重复推理任务的性能结论。旧 cap-256/512 成绩与本轮子集不同，不直接排名。

## Thinking 修复结构

入口为 [Ouro 边界调度策略](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/ouro_boundary_repair.py)。修复只在本请求已提交输入前缀、绝对 index、实际 q1 state 和读出匹配时准入。heads 最多额外预热一个真实 top-2 修复输入；tails 允许再预热一个该修复头自身完整上下文的 q1 argmax 输入，总活动修复上限为二。

新输入从 stage 0 运行普通角色，不借用另一上下文的 hidden/KV。q2 可提前选择相同输入并保留其实际阶段；q2 拒绝不停车，避免 FINAL 反转时丢失领先。父级 FINAL 选择该输入后，按真实读出恢复现有子 lane，保留中间 hidden/KV 和实际进度。每个 token 仍经过全部四轮，q1 不是提交授权。

两项收紧实验也已实现：先筛消费者，再用全部 live rows 检查已有同上下文子行和祖先依赖，减少无消费者的 CPU 估计；costly scope 只考虑真实树尾，或至少两条 q1 后继且累积至少 2K 已计算行迭代的普通前沿。scope 和 gain 都只是工作准入启发式，不是校准概率或验证条件。

环境入口为 `LOOPSPEC_OURO_BOUNDARY_REPAIR=off|audit|heads|tails`、`LOOPSPEC_OURO_BOUNDARY_REPAIR_SCOPE=frontier|costly` 和 `LOOPSPEC_OURO_BOUNDARY_REPAIR_MIN_GAIN`。只允许已接通的 greedy、K1、q2、joined 普通因果树路径；不与独立目标块、私有推进、冲突停车、通用状态快照或额外修复森林混用。纯 CPU 调度测试覆盖不同 S/K/q2，但不是宣称所有 Ouro K 图已支持。

## Thinking 512 token 结果

吞吐和周期取全部四个同提示请求。ID 一致数是相对新鲜优化融合控制，不是相对 LoopSpec；控制自身已有数值轨迹漂移。1.4B 使用 norm both；2.6B 另使用窄行 QKV N64；对应 LoopSpec 共享这些算子。

| 模型及配置 | tok/s | decode tokens | 周期 | 有效 core 行 | 修复出生及最终兑现 |
|---|---:|---:|---:|---:|---:|
| 1.4B 同 kernel LoopSpec | 131.64 | 1,763 | 2,497 | 10,031 | 不适用 |
| 1.4B 融合控制 | 134.44 | 1,763 | 2,178 | 12,678 | 0 |
| 1.4B 边界 heads | 133.46 | 1,763 | 2,119 | 13,860 | 940 / 42 |
| 1.4B 边界 tails | 132.46 | 1,763 | 2,104 | 14,037 | 1,142 / 49 |
| 2.6B 同 kernel LoopSpec | 82.12 | 1,901 | 2,323 | 9,410 | 不适用 |
| 2.6B 融合控制 | 87.82 | 1,892 | 1,986 | 12,220 | 0 |
| 2.6B 边界 heads | 83.65 | 1,892 | 2,056 | 13,798 | 1,262 / 24 |
| 2.6B 边界 tails | 85.73 | 1,892 | 1,993 | 13,701 | 1,426 / 21 |

audit 产生零额外 core，输出 ID、周期、行数均与控制一致，测得 131.21/87.37 tok/s；账本本身不能当作性能收益。heads/tails 均只有 2/4 请求与融合控制完整 ID 相同，原始漂移未被筛掉。

1.4B heads 将冷选择 135→101，FINAL 根总等待 2,162→2,103，实际保住了 17 次 stage 1、5 次 stage 2、9 次 stage 3 的 FINAL 修复选择。但额外 core 增加 9.3%，42/940 的兑现率仅 4.5%。tails 的 210 个真实 q1 后继最终只用了 8 个。上述计数证明后继生命周期打通，不证明整体提速。其完整 ID 相同的两个请求也从 152.03 降到约 147.64 tok/s。

2.6B tails 虽使冷选择 65→47，真实后继 163 个只兑现 2 个，整体周期未降，吞吐仍下降。不能把更少冷重建视为更少总等待。

## Thinking 1024 token 结果

costly 变体和 gain 0.05 均保留完整主树预算。所有提示均通过基线周期性复读检查，但部分输出到 cap 时仍未结束思考，不能算完成回答。

| 模型及配置 | tok/s | decode tokens | 周期 | 有效 core 行 | 与融合控制完整 ID 一致 |
|---|---:|---:|---:|---:|---:|
| 1.4B 同 kernel LoopSpec | 126.10 | 2,469 | 3,448 | 13,860 | 1/4 |
| 1.4B 融合控制 | 128.27 | 2,819 | 3,271 | 20,352 | 4/4 |
| 1.4B costly heads | 126.16 | 3,010 | 3,333 | 23,744 | 2/4 |
| 1.4B costly tails | 128.98 | 3,010 | 3,349 | 23,766 | 2/4 |
| 1.4B costly tails gain 0.05 | 124.67 | 3,010 | 3,502 | 22,563 | 3/4 |
| 1.4B 控制重复 | 129.57 | 2,819 | 3,271 | 20,352 | 4/4 |
| 2.6B 同 kernel LoopSpec | 76.38 | 2,723 | 3,348 | 13,562 | 0/4 |
| 2.6B 融合控制 | 86.84 | 2,747 | 2,699 | 18,343 | 4/4 |
| 2.6B costly heads | 81.48 | 2,697 | 2,806 | 20,281 | 2/4 |
| 2.6B costly tails | 80.53 | 2,697 | 2,827 | 20,073 | 2/4 |
| 2.6B costly tails gain 0.05 | 82.35 | 2,747 | 2,826 | 18,833 | 3/4 |
| 2.6B 控制重复 | 85.49 | 2,747 | 2,699 | 18,343 | 4/4 |

1.4B costly tails 的 0.55% 合计差值小于控制重复的 1.02%，且输出长度/轨迹不同，没有稳定净增益。其 86 个真实后继只兑现 2 个；1,746 个修复输入合计只兑现 49 个。2.6B 同组 1,800 个输入兑现 28 个，63 个后继兑现 1 个。增大“已有损失”的门控并未解决候选预测质量。

提升 gain 虽把出生降到 247/83 个，后继兑现却均归零；不能仅以少算行解释为成功。完整 ID 匹配的三个请求中，1.4B 为控制 153.86→151.00 tok/s、1,982→1,991 周期；2.6B 为 96.89→96.49 tok/s、1,603→1,598 周期。这些子集也未证明净加速，且不代替全部请求的主统计。

## 对论文叙事的含义和下一步

已观测到：真实 q1 修复输入可进入普通联合批次，FINAL 选择时不从领先阶段退回零；可靠情况下，合成测试的完整角色检查证明它和真实后继能减少周期。没有观测到：真实 Thinking 提示上，这些额外候选兑现为稳定的长连续 FINAL 提交或总体加速。

本轮的主要限制是额外 top-2 修复头和后继的低兑现率，而非“无法保存进度”。主 q1 argmax 的高命中率不等于备选 top-2 的高命中率；提高拒绝损失门槛也不等于提高候选质量。因此仍不能将这轮变体用作“块级数倍加速”的证据。

建议下一步先做无需额外模型前向的准入证据消融：记录真实 q1 top-1/top-2 logit margin 与最终首拒的关系，区分 q2 一致/翻转，并根据实测候选兑现概率和已有阶段领先决定是否用普通批次预热。此为待验证方向，不是已有结果。已有同前缀进度的复用继续保留；在这类证据之前，不扩大修复预算或连续窗口。

## 配置复测与原始输出

Raven 两个显式轻量配置为 [Llama preset](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/raven_llama_repair_lean.json) 和 [TinyLlama preset](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/raven_tinyllama_repair_lean.json)。可以用原入口复测并补 AR，结果目录必须是新的：

```sh
.venv/bin/python scripts/benchmark_raven_final_work.py \
  --model models/Raven-Llama-3.2 --preset configs/raven_llama_repair_lean.json \
  --gpu 0 --root results/recheck_llama_lean_v1 \
  --context-length 2048 --cap 512 --rounds 2 \
  --arms sglang,loopspec_kernels,fusion_off
```

Tiny 修改模型为 `Recurrent-TinyLlama-3T-train-recurrence-32`、preset 为 `raven_tinyllama_repair_lean.json`，并改卡号/结果目录。此入口的 `fusion_off` 仅指 FINAL-yield cap 关闭，不是关闭融合树。消融入口为 [Raven 脚本](/data/mazy/ECHO_loopspec/LOOPSPEC/scripts/benchmark_raven_repair_ablation.py)，反序加 `--reverse`。

Thinking 的实验入口如下；切换 2.6B 时使用其实际模型路径，不改目标循环或模板：

```sh
.venv/bin/python scripts/benchmark_ouro_boundary_repair.py \
  --model models/Ouro-1.4B-Thinking --gpu 3 \
  --root results/recheck_thinking_boundary_v1 \
  --cap 1024 --rounds 2 --ids 0,2,6,7 \
  --arms loopspec_kernels,fusion_reference,fusion_costly_tails,fusion_reference_repeat
```

运行前按仓库说明清除下载代理，仅用本地模型；占卡检查在宿主环境执行。新 benchmark 未选择任何全面无损的 Thinking 修复替代。

- [Llama 正序汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_repair_ablation_20261006_v1/llama/repair_comparison.json)、[反序汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_repair_ablation_20261006_v2/llama/repair_comparison.json)、[新配置完整模型输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_repair_ablation_20261006_v2/llama/fusion_repair_off_outputs.txt)。
- [Tiny 正序汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_repair_ablation_20261006_v1/tiny/repair_comparison.json)、[反序汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_repair_ablation_20261006_v2/tiny/repair_comparison.json)、[新配置完整模型输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_repair_ablation_20261006_v2/tiny/fusion_repair_off_outputs.txt)。
- [Thinking 1.4B 短测汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_boundary_20261006_v1/thinking14/boundary_comparison.json)、[较长汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_boundary_20261006_v2/thinking14/boundary_comparison.json)、[控制完整输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_boundary_20261006_v2/thinking14/fusion_reference_outputs.txt)、[costly tails 完整输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_boundary_20261006_v2/thinking14/fusion_costly_tails_outputs.txt)。
- [Thinking 2.6B 短测汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_boundary_20261006_v1/thinking26/boundary_comparison.json)、[较长汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_boundary_20261006_v2/thinking26/boundary_comparison.json)、[控制完整输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_boundary_20261006_v2/thinking26/fusion_reference_outputs.txt)、[costly tails 完整输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_boundary_20261006_v2/thinking26/fusion_costly_tails_outputs.txt)。

每个结果目录还保留同 kernel LoopSpec 的可读文本、完整 token IDs、manifest、命令、checkpoint/preset 指纹和源码归档。原始失败/漂移均保留，未覆盖历史实验。
