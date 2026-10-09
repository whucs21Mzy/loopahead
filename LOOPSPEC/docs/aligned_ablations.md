# 对齐 n-gram q1 logits 与块流水线消融

本协议用于温度 0 下分离历史检索、q1 信息内容、更新时机与块流水线的贡献。
三类消融共享同一完整融合配置，固定目标循环、树预算、图缓冲、模型算子、
输入 token、EOS 和任务停止条件。正式吞吐必须来自实际正常停止的运行，
不能把强制长输出的计时裁到第一个 EOS 后，当作重新运行的正常 EOS 测评。

**2026-10-09 迁移状态：** guava 不再发射新任务。q1 已完成34/40组，
剩余 TinyLlama/GSM8K 和 OLMo 五任务。固定输入、完整参数、数据与
分析见 [q1 跨服务器交接](q1_update_handoff_20261009.md)。跨服务器应
使用该文档的新入口，不使用下文绑定 guava 绝对路径的本地恢复命令。

## 五种配置

| 配置 | 已提交 n-gram | q1 top-k 可用时机 | 块流水线 |
| --- | --- | --- | --- |
| 完整融合 | 开 | q1 完成后，分枝局部可用 | 开 |
| 关闭块流水线 | 开 | 同完整融合 | 关 |
| 关闭历史 n-gram | 关 | 同完整融合 | 开 |
| 仅历史 | 开 | 不进入草稿记忆 | 开 |
| 提交后 q1 | 开 | 对应上下文最终提交后 | 开 |

这里的提交后 q1 仍然是原来的 **q1 logits**，不是完整循环的最终 logits。
q1 信息只能改变草稿，不能授权输出或 KV 提交。所有组都执行完整目标循环。

相应单因素对照为：

- 块贡献：`block_pipeline_on / block_pipeline_off`。
- 历史贡献：`ngram_history_on / ngram_history_off`。
- q1 内容贡献：`committed_q1 / history_only`。
- 提前更新贡献：`early_q1 / committed_q1`。

完整融合分别对应前两类的 ON 和第三类的 `early_q1`。共享的是配置，
不是允许复用其他机器、旧版本或不同日期的计时。每轮应重新测量并轮换顺序。

## 运行开关与审计

| 因素 | 环境变量 | 取值 |
| --- | --- | --- |
| 历史记忆 | `LOOPSPEC_Q1_TREE_NGRAM_HISTORY` | `1` 或 `0` |
| q1 内容与时机 | `LOOPSPEC_Q1_TREE_LOGIT_UPDATE_TIMING` | `history_only`、`committed`、`early` |
| 块调度 | `LOOPSPEC_Q1_TREE_BLOCK_PIPELINE` | `1` 或 `0` |
| 更新时机诊断 | `LOOPSPEC_Q1_TREE_UPDATE_TIMING_LEDGER` | `1` 或 `0`，全部组一致 |

块 OFF 只关闭运行时的因果宽波前与多 token 提交，保留已分配图缓冲、
q1 树、top-k 读出和算子配置。不能用原始 LoopSpec 替代这个消融组。
实际指标必须确认 `ordinary_causal_enabled=0`，以及
`committed_extra_tokens=0`、`committed_multi_token_cycles=0`。

历史 OFF 移除提示和最终提交 token 的历史模式插入、检索与支持计数。
它保留 q1 logits 的上下文索引、后缀回退和分枝局部更新。
`history_seed_patterns`、`history_commit_patterns`、`history_retrieval_calls`
等历史工作计数必须为零。已知输入根仍可能被旧来源账本标为 history，
不能仅凭根的来源标签判定消融失败。实际树调用次数可以改变，固定的是预算。

q1 三组保留相同 GPU 读出与树预算。仅历史和提交后 q1 不得从
computed、future 或分枝 overlay 绕过更新时机限制。
审计同时检查实际更新模式、早期缓存命中和最终 q1 行晋升，
而不只检查启动环境变量。不得额外开启 q2、最终 logits 或独立前向。

## A800 导出配置

A800 已有 runner 时，可从它保存的完整融合 `status.json` 导出相同的
三类对照。也接受直接包含完整 fusion spec 的 JSON。
不需要复制 guava 的旧结果目录，不加载模型，也不查询或启动 GPU。

```sh
cd echo-loopspec/LOOPSPEC

.venv/bin/python scripts/export_aligned_ablation_config.py \
  --fusion-spec /path/to/fusion/status.json \
  --inputs /path/to/pretokenized_prompts.json \
  --model-path /path/to/models/Ouro-2.6B \
  --timing-ledger off \
  --output results/a800_aligned/arms.json
```

输出中的 `experiments.block`、`experiments.ngram`、`experiments.q1`
分别包含两组、两组、三组完整 spec。A800 runner 逐组执行这些 spec，
不得只读取 `env` 而忽略 K、节点预算、门槛和其他启动参数。
输入清单记录字节哈希，保留 `input_ids`、每请求 EOS 与 stop 字符串。
导出器不重新采样或渲染输入，也不会覆盖已存在的输出配置。

直接集成到已有 Python runner 时使用相同构造器：

```python
from export_aligned_ablation_config import aligned_arms

experiments = aligned_arms(fusion_spec, ledger=False)
```

该模块位于 `scripts`，作为库导入时需将该目录加入 Python 搜索路径。
三个完整融合控制去掉 `name` 后必须逐字段相等。
若重新选择基础 profile，应对所有消融统一改变，不按各组分别挑最快配置。

OLMo 的成本表绑定执行身份和设备。`--cost-profile` 仅重定位文件路径，
不验证表适用于 A800，也不执行标定。应先在 A800 标定成本，或在全部组
统一关闭成本准入，再导出配置。不能把 3090 成本表直接改名为 A800。

## guava 冻结队列入口

以下入口保留原有的八模型、五任务冻结输入重放方式：

```sh
.venv/bin/python scripts/benchmark_block_pipeline_ablation.py \
  --root results/block_new --report /path/to/guava/report.json --prepare

.venv/bin/python scripts/benchmark_ngram_ablation.py \
  --root results/ngram_new --report /path/to/guava/report.json --prepare

.venv/bin/python scripts/benchmark_q1_update_timing_ablation.py \
  --root results/q1_speed_new --report /path/to/guava/report.json \
  --timing-ledger off --prepare
```

这些命令只准备队列。旧 report 引用的输入和 plan 也必须存在，
单独复制一个 report 不够。默认 GPU 分配分别为 7/8、7/8/9、7/8/9，
所以不应在 A800 上直接照抄 `--launch`。模型、完整输出和旧结果目录
不随 Git 发布。2026-10-09 的独立迁移包例外收录剩余固定输入和轻量
数值汇总。已停止的实验不会因更新代码自动恢复。

原机恢复接口仅留作历史审计参考，当前不再用于 guava 发射任务。
以下仅检查已停止队列，不启动 GPU 服务，且进程核对必须在宿主机执行：

```sh
.venv/bin/python scripts/resume_q1_update_timing_ablation.py \
  --root results/eight_models_q1_update_timing_T0_20261008_v1 \
  --gpu 9 --phase migration_audit_only \
  --resume results/eight_models_q1_update_timing_T0_20261008_v1/migration_audit_only \
  --check
```

续跑保留完整的已完成三组对照。中断的 model--task 组会在新目录
将三个 arm 全部重测，不能拼接 5 卡与 9 卡的计时。若状态残留为
`running`，必须先确认原调度进程已退出，并核对保存的启动命令以防
PID 被其他进程复用。GPU 状态检查与正式运行均需在沙盒外执行。

## 速度测量与诊断分开

正式速度对照建议全部使用 ledger OFF，再用相同输入和配置、ledger ON
补一轮机制记录。两类结果分别汇报，不从实测时间中减掉诊断开销。
ledger OFF 不收集提前使用 receipt 和提前周期，缺失或零计数不代表没有早期更新。
原有 q1 队列默认仍为 ledger ON，新增 `--timing-ledger off` 只改变准备的新队列。

所有组使用正常 EOS 和任务 stop，生成上限 1024、总上下文上限 2048，
并发为 1，保留相同 BF16、完整 S/K/q2、CUDA graph 和公共算子设置。
至少三轮轮换顺序，保留所有题，不能事后删除慢题、重复题或漂移输出。
重复、未结束思考、length 停止和准确率可以另列，但不以此筛选主吞吐样本。

设每请求 decode token、decode 时间和逻辑周期分别为 D、t、C：

```text
tok_s        = sum(D) / sum(t)
tokens/cycle = sum(D) / sum(C)
gamma_cycle  = (S/K) * sum(D) / sum(C)
```

D 排除 prefill 返回的第一个 completion token，不能平均逐题 tok/s。
`gamma_cycle` 是本实现的等效周期指标，不是 LoopSpec 论文的原生 gamma，
也不是 q1 树的局部接受长度。不同 S/K 必须同时列出 tokens/cycle。

每组至少保存：

- 完整输出文本、输出 ID、输入 ID、EOS/stop 和 `(round, prompt_id)`。
- D、t、C、每 token 周期、实际 core 批次与有效 core 行迭代。
- q1 树调用数、含根局部接受长度、每树最终提交的非根节点数。
- 多 token 提交周期、额外最终提交数、首次拒绝位置和修复工作。
- ledger ON 时的真实提前使用、同上下文同 q1 行的最终存活和提前周期。

正常 EOS 下两组输出长度可能不同，要比较每 token 周期而不是只看总周期。
Ouro 的输出 ID 漂移应单独报告，不能仅以吞吐或接近的准确率宣称严格无损。

## A800 下一轮优先级

先运行上述五种唯一配置，暂不继续扩大树预算。首批选择 Raven-Llama、
Ouro-2.6B 和 Huginn，分别覆盖 EOS 口径下仍有约 2 倍收益、长输出收益
明显大于 EOS 收益，以及 EOS 后重复严重的情况。Thinking 可作为第二批。
先固定 GSM8K 与 MBPP 各 128 题，三个轮次，导出一次输入后所有组重放。

最先回答三个问题：

1. **块是否兑现 q1 草稿收益**。比较完整融合与块 OFF，检查最终非根提交、
   每 token 周期和真实 core 工作，而不只看树局部接受长度。
2. **提前更新是否被诊断开销掩盖**。ledger OFF 比较 q1 三组，
   ledger ON 只负责解释信息何时被使用及是否最终存活。
3. **历史与 q1 是否互补**。比较 n-gram OFF 与仅历史，检查完整融合
   是否同时优于两者。这个对照不等于完整的二因素交互效应分析。

之后再做同算子 LoopSpec、树和块结构的独立对照，避免把投影/norm 优化
全部算成草稿算法贡献。若块与更新时机的主效应明确，再补
`block ON/OFF × committed/early` 的四格交互实验，判断提前更新的收益
是否必须通过块流水线兑现。现有三个单因素消融不能代替这项交互实验。
