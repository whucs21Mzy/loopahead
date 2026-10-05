# Ouro 四模型的节点预算与吞吐对照

2026-10-05，本轮对四个本地 Ouro checkpoint 独立测评，先比较 8/16 节点、深度 6，再为基础 1.4B 补测深度 14。此前索引中的 16 节点是正常 EOS 实验的参考配置，不是全局最优或服务器的统一默认值。

本轮合计吞吐领先候选均为 8 节点、深度 6。基础 1.4B 的两次同卡合计吞吐为 171.45 和 175.78 tok/s；其他三个模型分别为 96.02、139.52、88.62 tok/s。所有领先候选都存在相对同 kernel LoopSpec 的完整 token-ID 漂移，因此这里只确定本轮速度领先候选，不宣称四模型都实现全面无损加速，也未更改运行时的隐式默认值。

## 测量条件

- 4 张 RTX 3090，最终分配为基础 1.4B 卡 7、基础 2.6B 卡 8、Thinking 1.4B 卡 4、Thinking 2.6B 卡 5，始终避开 6 卡。最初卡 2 被其他作业干扰的 1.4B AR 结果以及卡 3 的启动失败不计入结果，没有停止外部作业。
- 每模型使用自己的官方聊天模板和 EOS。Thinking 两模型显式设置 `enable_thinking=True`，核对实际输入含官方 `<think>` 前缀；不能复用非 Thinking 输入。基础模型 stop IDs 为 `[0,2]`，Thinking 为 `[2]`。
- 贪心、BF16、完整目标 `S=4`、流水线步长 `K=1`、q2 读出在第 2 次循环，KV split 1，serving capacity 4096，显存比例 0.55。没有缩减目标循环。
- 6 道 arithmetic 和 2 道 mixed，逐条单请求执行，每条两轮，上限 1024，正常 EOS。mixed 为短去重函数和流水线解释，并非旧版三个 mixed 提示；不是完整 GSM8K 测评。32 个测评臂共保存 512 条原始请求。
- 吞吐为 `sum(decode_tokens)/sum(decode_seconds)`，不含加载、图捕获、prefill 和第一个由 prefill 产生的 completion token。AR 周期表示 decode 步数，LoopSpec/融合表示 K1 流水周期。
- 原 kernel LoopSpec 不开融合 RoPE/KV；同 kernel LoopSpec 和融合共享融合 RoPE/KV。融合 SiLU 对各臂均开启，小 GEMM 投影保持 `off`。这些基线属于本仓库的 SGLang Ouro 适配，不是未修改上游 SGLang 的支持声明。
- 基础 2.6B 的基线玻璃题（ID 5）出现死亡周期复读，两轮该提示在所有臂统一排除；主子集为 14 请求。其他模型为 16 请求。候选若在剩余子集中出现死亡周期复读则不具备选择资格；所有原始文本和 IDs 始终保留。
- 所有模型与补测使用同一冻结的模型、调度和 benchmark 源码 SHA256：`14970123e7270266ede774a17981f121c022c52be6d57a8dd4a2a6d463f68c50`。各目录均保存源码归档、实际命令和完成标记；44 项 CPU 回归通过。测评进程已全部退出并释放卡 4/5/7/8。
- 本轮是有限预算筛选，不是统计显著性证明或全局寻优。顺序在不同模型卡之间交叉，但不同 checkpoint 不能充当同一配置的重复试验。

## 四模型合计吞吐

单位为 tok/s。末列是领先候选与同 kernel LoopSpec 的完整输出匹配请求数。速度比是同提示筛选集的描述性比较，不是全量无损加速比。

| 模型 | GPU | 领先树预算和深度 | SGLang AR | 原 kernel LoopSpec | 同 kernel LoopSpec | 融合 | 融合对同 kernel | 完整 ID 匹配 |
|---|---:|---|---:|---:|---:|---:|---:|---|
| Ouro-1.4B | 7 | 8 / 6 覆盖 | 48.05 | 132.48 | 154.84 | 171.45 | 1.107× | 8/16 |
| Ouro-2.6B | 8 | 8 / 6 参考 | 23.36 | 68.87 | 80.52 | 96.02 | 1.193× | 6/14 |
| Ouro-1.4B-Thinking | 4 | 8 / 6 参考 | 43.91 | 113.51 | 130.82 | 139.52 | 1.067× | 2/16 |
| Ouro-2.6B-Thinking | 5 | 8 / 6 参考 | 23.11 | 66.64 | 78.22 | 88.62 | 1.133× | 2/16 |

基础 1.4B 的覆盖策略合计仅比 16 节点参考方案快约 1%，幅度小于若干复测波动；还不能认定这种候选分配稳定最优。8 节点参考策略在 mixed 上更好，见后文。

## 8 与 16 节点对照

所有配置均固定深度 6、门槛 2、reserve 2、history support 1、warmup 0、相同剩余验证方式和最终循环数。参考与覆盖是不同候选分配策略；同一策略内的 8/16 对照只改变节点上限及相应图捕获桶。

| 模型 | 8 节点参考 | 16 节点参考 | 8 节点覆盖 | 16 节点覆盖 |
|---|---:|---:|---:|---:|
| Ouro-1.4B | 167.94 | 169.77 | 171.45 | 158.38 |
| Ouro-2.6B | 96.02 | 91.89 | 90.72 | 91.17 |
| Ouro-1.4B-Thinking | 139.52 | 134.62 | 130.17 | 122.33 |
| Ouro-2.6B-Thinking | 88.62 | 84.49 | 84.57 | 83.14 |

`b2` 参考策略为 suffix backoff 2、breadth 2、q1 priority 0；`cover` 为 suffix backoff 1、breadth 4、q1 priority 1。两种策略都使用分枝局部 q1 更新、support 1、longest suffix、cross-tier 0、logit-only 最短链 3，不能把两种策略之差单独归因于某一个开关。

## 实际预算与流水线工作

节点数是预算上限，不表示每次都有该数量的有效节点。8 节点捕获桶为 `1,4,8`，16 节点为 `1,4,8,16`；因此应同时看逻辑节点和物理图行。树接受长度包含根输入，不等于一次最终提交的块长。

| 模型领先候选 | 普通 EOS：LoopSpec → 融合 | 已解析 arithmetic：正确 / 错误 / 未解析 | 平均逻辑节点 / 物理图行 | 最终提交输入的 q1 top-1 命中 |
|---|---|---|---|---:|
| Ouro-1.4B | 16/16 → 16/16 | 4 / 4 / 4 | 7.78 / 7.87 | 89.44% |
| Ouro-2.6B | 14/14 → 14/14 | 8 / 0 / 2 | 7.41 / 7.62 | 92.27% |
| Ouro-1.4B-Thinking | 12/16 → 16/16 | 12 / 0 / 0 | 7.78 / 7.92 | 83.79% |
| Ouro-2.6B-Thinking | 14/16 → 14/16 | 12 / 0 / 0 | 7.82 / 7.95 | 88.40% |

剩余验证采用普通因果宽批次，树的已验证 hidden/KV 进入普通剩余循环，再按父级 FINAL 逐个解锁连续提交。树行与普通行 joined core、inline pre/post；保留 CUDA graph 和普通波前。独立 TARGET_VERIFY 块消费、独立 bonus probe 和 native-tail 扩展关闭。命令中的 `block_min=6` 是兼容参数，不是该普通宽批次必须凑够 6 才提交的硬门槛。

| 模型 | decode tokens：基线 → 融合 | 总周期 | 周期/token | core 批次 | 行迭代代理 | 同次调用 q1 接受长度 | 额外批量最终提交 token |
|---|---|---|---|---|---|---:|---:|
| Ouro-1.4B | 4,164 → 3,824 | 4,882 → 3,282 | 1.172 → 0.858 | 4,882 → 3,300 | 19,914 → 26,186 | 2.28 | 1,182 |
| Ouro-2.6B | 3,436 → 3,000 | 3,910 → 2,758 | 1.138 → 0.919 | 3,910 → 2,758 | 15,716 → 17,452 | 2.24 | 620 |
| Ouro-1.4B-Thinking | 10,200 → 10,424 | 13,326 → 11,068 | 1.306 → 1.062 | 13,326 → 11,078 | 53,816 → 71,702 | 2.39 | 2,168 |
| Ouro-2.6B-Thinking | 9,576 → 9,848 | 11,416 → 9,450 | 1.192 → 0.960 | 11,416 → 9,462 | 46,312 → 62,900 | 2.54 | 2,184 |

行迭代代理等于普通有效 core 行迭代加树图物理行（含填充）；原始汇总键名 `valid_core_row_iterations` 不应被解释为纯逻辑有效行或 FLOPs。这里 K=1；AR 的 core 批次和行迭代按 4 次完整循环推计，不是 CUDA graph replay 次数。

由于输出长度不完全相同，不能直接把总周期减少解释为相同比例的无损提速。领先候选的周期/token 分别降低约 26.8%、19.2%、18.7%、19.5%，但 core 行代理分别增加约 31.5%、11.0%、33.2%、35.8%。较大树通常增加行数，未必增加足够的最终提交，因而周期减少也可能伴随降速。

## 完整输出匹配的配对子集

以下每行只比较该候选与基线完整 token IDs 和输入均相同的请求；不同候选的配对子集可能不同，不能直接用这些局部 tok/s 排出全局最佳。

| 模型 | 匹配请求 | 匹配提示 ID | 相同 decode tokens | 同 kernel LoopSpec → 融合 tok/s | 比值 | 相同输出的周期 |
|---|---|---|---:|---:|---:|---|
| Ouro-1.4B | 8/16 | `2,3,5,7` | 1,454 | 158.20 → 189.31 | 1.197× | 1,754 → 1,122 |
| Ouro-2.6B | 6/14 | `0,3,4` | 246 | 90.17 → 106.34 | 1.179× | 288 → 222 |
| Ouro-1.4B-Thinking | 2/16 | `2` | 460 | 145.36 → 141.63 | 0.974× | 598 → 544 |
| Ouro-2.6B-Thinking | 2/16 | `1` | 1,038 | 87.66 → 96.57 | 1.102× | 1,128 → 944 |

Thinking 1.4B 的匹配子集仅两条鸭蛋题，实际略慢（0.974×），不能从合计 1.067× 宣称已证明普遍无损收益。Thinking 2.6B 的匹配子集仅两条商店题，虽为 1.102×，样本仍很少。

四个树候选都完全匹配的共同交集也很小：基础 1.4B 仅两条 pipeline 提示，该交集基线 128.17 tok/s，8 节点覆盖为 117.26、8 节点参考为 122.92；基础 2.6B 为 4 请求、仅 102 decode tokens，参考 8/16 节点约 101.99/101.80 tok/s。两个 Thinking 没有四候选共同匹配的交集。因此总体排名是本轮同提示工作负载下的速度排名，不是排除了所有输出漂移后的普适节点最优证明。

## mixed 与 arithmetic 的场景选择

按同一固定提示子集选取各场景速度最高臂。这些都是同提示而非全部同 ID 的比较；mixed 仅两种提示。具体配置仍需结合质量和复测选择。

| 模型 | 场景 | 本轮领先臂 | 同 kernel LoopSpec → 融合 tok/s | 比值 |
|---|---|---|---:|---:|
| Ouro-1.4B | mixed | `fusion8_d6_b2` | 154.57 → 172.38 | 1.115× |
| Ouro-1.4B | arithmetic | `fusion8_d6_cover` | 154.90 → 177.19 | 1.144× |
| Ouro-2.6B | mixed | `fusion8_d6_b2` | 89.28 → 97.52 | 1.092× |
| Ouro-2.6B | arithmetic | `fusion8_d6_b2` | 77.98 → 95.41 | 1.223× |
| Ouro-1.4B-Thinking | mixed | `fusion8_d6_b2` | 114.76 → 117.00 | 1.019× |
| Ouro-1.4B-Thinking | arithmetic | `fusion8_d6_b2` | 140.21 → 153.42 | 1.094× |
| Ouro-2.6B-Thinking | mixed | `fusion8_d6_b2` | 70.88 → 82.65 | 1.166× |
| Ouro-2.6B-Thinking | arithmetic | `fusion8_d6_cover` | 83.51 → 94.12 | 1.127× |

基础 1.4B 的 mixed 推荐继续探索 8 节点参考，arithmetic 继续探索 8 节点覆盖；2.6B Thinking 的 arithmetic 覆盖比参考略快，合计则参考更快。这里不引入尚未验证的运行时自动切换策略。

## 基础 1.4B 深度 14 补测

仍为同卡 7、相同官方输入、正常 EOS、1024 上限、两轮和同 kernel，对照的是当前普通宽波前架构；不是恢复旧独立块验证路径。8 节点候选在此重复以检查稳定性。

| 配置 | 合计 tok/s | 总周期 | 周期/token | 完整 ID 匹配 | 匹配子集 tok/s |
|---|---:|---:|---:|---|---:|
| 同 kernel LoopSpec | 155.23 | 4,882 | 1.172 | 16/16 | 155.23 |
| 8 节点 d6 覆盖 | 175.78 | 3,282 | 0.858 | 8/16 | 194.03 |
| 16 节点 d14 参考 | 173.62 | 3,524 | 0.863 | 6/16 | 199.16 |
| 16 节点 d14 覆盖 | 166.72 | 3,294 | 0.845 | 8/16 | 147.53 |

8 节点候选两次的输出 IDs、周期和工作计数完全相同，合计为 171.45 / 175.78，匹配 8/16 的子集为 189.31 / 194.03 tok/s；同一匹配子集基线为 158.20 / 157.67。16 节点深度 14 参考臂的匹配 6/16 子集达到 199.16 tok/s，但合计仅 173.62，并没有稳定超过 8 节点候选。

此前确有 191.3–195.7 tok/s 的 mixed 历史记录，但属于 16 节点、深度 14、强制 3072、忽略 EOS、旧独立块路径和不同提示；mixed 有 2/3 提示类型的完整 ID 漂移。不能和本轮合计直接排名，也不应把接近 200 的局部结果说成四模型或所有提示都达到 200。[历史原始说明](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/loopspec_vs_fusion_d14g2b6_20260929.md)

## 输出质量与结论边界

主筛选只排除基线定义的死亡周期复读，不保证模型回答正确。基础 1.4B 的房屋利润和玻璃费用在 AR/LoopSpec 中已有明显错误（例如 160000 和 50），融合并未一致修复。基础 2.6B 的房屋题也有错误或未按最终答案格式作答。基线的玻璃题死亡复读已统一排除，原始输出仍保留。

Thinking 两个领先候选的 12 条 arithmetic 请求均被显式最终答案解析为正确，但 Thinking 1.4B 基线有达到长度上限的题；不同输出和思考长度不能解释为 ECHO 提升模型准确率。未解析也不等于错误，例如基础模型输出 `540 meters` 未被严格数字解析器接受。本轮不是准确率提升证据，也未新增四模型独立 HF 全量验证。

下一步适合确认非重复且回答有效的更大提示集，并控制已知投影/attention 数值漂移。当前先保留显式候选和所有输出，不把有限样本和部分 ID 匹配升格为论文中的全面无损 n 倍加速结论。

## 复测指令

从 LOOPSPEC 执行；使用新的结果目录和实际空闲物理卡，不要占用 6 卡。下面复测四模型各自合计领先候选，使用全四候选筛选则删除 `--arms`。

```sh
cd /data/mazy/ECHO_loopspec/LOOPSPEC
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

# Ouro-1.4B
.venv/bin/python scripts/benchmark_ouro_family.py \
  --model models/Ouro-1.4B --gpu 7 \
  --root results/recheck_ouro-14b_tree8_v1 \
  --cap 1024 --rounds 2 --context-length 4096 \
  --arms sglang_original,loopspec_original,loopspec_kernels,fusion8_d6_cover

# Ouro-2.6B
.venv/bin/python scripts/benchmark_ouro_family.py \
  --model models/Ouro-2.6B --gpu 8 \
  --root results/recheck_ouro-26b_tree8_v1 \
  --cap 1024 --rounds 2 --context-length 4096 \
  --arms sglang_original,loopspec_original,loopspec_kernels,fusion8_d6_b2

# Ouro-1.4B-Thinking
.venv/bin/python scripts/benchmark_ouro_family.py \
  --model models/Ouro-1.4B-Thinking --gpu 4 \
  --root results/recheck_ouro-14b-thinking_tree8_v1 \
  --cap 1024 --rounds 2 --context-length 4096 \
  --arms sglang_original,loopspec_original,loopspec_kernels,fusion8_d6_b2

# Ouro-2.6B-Thinking
.venv/bin/python scripts/benchmark_ouro_family.py \
  --model models/Ouro-2.6B-Thinking --gpu 5 \
  --root results/recheck_ouro-26b-thinking_tree8_v1 \
  --cap 1024 --rounds 2 --context-length 4096 \
  --arms sglang_original,loopspec_original,loopspec_kernels,fusion8_d6_b2
```

Thinking 的模板和 EOS 由新入口按 checkpoint 自动核对，不需要手动替换非 Thinking 的提示。深度 14 补测的完整有效命令和环境均保存在其 commands 文件中。旧的 realization wrapper 仍固定 1.4B/16 节点；本轮 8 节点通过新入口的显式臂选择应用，不代表已经修改旧 wrapper 或生产默认值。

## 数据与完整输出

- Ouro-1.4B：[汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_gpu7_retry/summary.json)、[实际配置及命令](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_gpu7_retry/commands.json)、[领先候选完整文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_gpu7_retry/fusion8_d6_cover_outputs.txt)、[完整 IDs 和逐请求指标](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_gpu7_retry/fusion8_d6_cover_outputs.json)。
- Ouro-2.6B：[汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B_gpu8_retry/summary.json)、[实际配置及命令](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B_gpu8_retry/commands.json)、[领先候选完整文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B_gpu8_retry/fusion8_d6_b2_outputs.txt)、[完整 IDs 和逐请求指标](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B_gpu8_retry/fusion8_d6_b2_outputs.json)。
- Ouro-1.4B-Thinking：[汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B-Thinking/summary.json)、[实际配置及命令](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B-Thinking/commands.json)、[领先候选完整文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B-Thinking/fusion8_d6_b2_outputs.txt)、[完整 IDs 和逐请求指标](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B-Thinking/fusion8_d6_b2_outputs.json)。
- Ouro-2.6B-Thinking：[汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B-Thinking/summary.json)、[实际配置及命令](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B-Thinking/commands.json)、[领先候选完整文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B-Thinking/fusion8_d6_b2_outputs.txt)、[完整 IDs 和逐请求指标](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B-Thinking/fusion8_d6_b2_outputs.json)。
- 基础 1.4B 补测：[汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_depth14_confirm/summary.json)、[完整命令](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_depth14_confirm/commands.json)、[8 节点复测完整输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_depth14_confirm/fusion8_d6_cover_outputs.txt)、[16 节点深度 14 完整输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_depth14_confirm/fusion16_d14_b2_outputs.txt)。
- [模型配置总索引](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/model_best_configs.md)；[批次记录和被排除的初始运行](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/batch_notes.json)。各根目录还保留所有 AR、LoopSpec 和落选候选的 `*_outputs.txt/json`，未裁掉坏输出。
