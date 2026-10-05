# 已适配模型的推荐配置、吞吐与复测指令

更新时间：2026-10-06。本文是当前工作树的配置索引，后续按模型替换对应小节和总览行即可。这里的“最佳”指已有证据支持、当前值得继续使用的配置，不代表完成了全局寻优，也不等于服务器的隐式默认值。

## 统计口径与使用方法

- 除明确标为“历史”的记录外，使用正常 EOS、贪心解码、BF16、单请求依次执行。`cap` 是生成上限，不是强制生成长度；不是全量 GSM8K 正确率或多请求并发吞吐测试。
- 吞吐取 `sum(decode_tokens) / sum(decode_seconds)`，排除首个由 prefill 产生的 completion token；周期取同一筛选子集的总和，不是每请求均值。
- SGLang AR 指本仓库 `sglang_recurrent` 的全循环自回归路径。Raven 系列采用与 LoopSpec 相同的数值 kernel、初始化及 attention split，不能理解为未修改的上游 SGLang 已直接支持这些模型。
- 正常 EOS 推荐记录的 runner 显式使用 KV split 1。Raven 三路共用 preset 的数值 kernel；Ouro 主要对照也共用融合 RoPE/KV，generic kernel 优化不算作树算法独有收益。
- “排除复读”不等于答题正确。原始文本和全部 token IDs 均保留；排除项由基线定义，并在所有对照中一致应用。不同模型、提示、GPU 的绝对 tok/s 不宜直接相除。
- `S` 是完整目标循环数，`K` 是每级推进的循环数；q1 在 `K` 处读出，q2 是第二个读出位置。名义 core 流水级数为 `ceil(S/K)`，不含 Raven 的 prelude/coda；不要为了测速缩减目标 `S`。
- 所有指令均从 `LOOPSPEC` 目录执行，结果目录必须是新的。把 `--gpu` 改成实际空闲的物理卡编号，避开已报告可能故障的 6 卡；本文不会启动任何作业。
- 指令复测的是当前工作树。历史数值属于各自运行时源码；严格重放应核对结果的 `manifest.json`、源码归档和 preset 指纹，不保证后续任意代码版本产生同样的数值。

运行前的共同设置：

```sh
cd /data/mazy/ECHO_loopspec/LOOPSPEC
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
```

新服务器先按 [跨服务器环境说明](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/cross_server_reproduction.md) 配置，不复制旧 `.venv`。以下路径、卡号和结果目录均可调整；模型权重及原始结果不随 GitHub 代码上传。

## 当前总览

| 模型 | 目标 S / K / q2 | 树节点 / 深度 / 门槛 | SGLang AR tok/s | LoopSpec tok/s | 融合 tok/s | 融合 / LoopSpec | LoopSpec → 融合周期 | 状态与统计范围 |
|---|---|---|---:|---:|---:|---:|---|---|
| Ouro-1.4B | 4 / 1 / 2 | 8 / 6 / 2 | 48.05 | 154.84 | 171.45 | 1.107× 同提示 | 4,882 → 3,282 | 本轮速度领先候选；GPU 7，8 提示 × 2 轮，cap 1024，仅 8/16 完整 ID 匹配 |
| Ouro-2.6B | 4 / 1 / 2 | 8 / 6 / 2 | 23.36 | 80.52 | 96.02 | 1.193× 同提示 | 3,910 → 2,758 | 本轮速度领先候选；GPU 8，排除玻璃题复读后 14 请求，仅 6/14 完整 ID 匹配 |
| huginn-0125 | 32 / 8 / 16 | 8 / 6 / 2 | 最佳记录未同测 | 19.67 | 24.74 | 1.258× | 2,276 → 1,688 | 当前推荐；GPU 5，官方聊天，4 提示 × 2 轮，cap 256 |
| Raven-Llama-3.2 | 32 / 8 / 16 | 8 / 6 / 2 | 19.83 | 64.47 | 85.90 | 1.332× | 1,262 → 804 | 当前推荐；GPU 7，排除 pencil 复读后 3 提示 × 2 轮，cap 256 |
| Recurrent-OLMo-2-0425-train-recurrence-32 | 32 / 4 / 16 | 8 / 6 / 3 | 20.10 | 100.07 | 105.64 | 1.056× | 804 → 658 | 当前推荐；GPU 9，排除 pipeline 复读后 3 提示 × 2 轮，cap 256 |
| Recurrent-TinyLlama-3T-train-recurrence-32 | 32 / 8 / 16 | 8 / 6 / 2 | 17.77 | 61.58 | 96.41 | 1.566× | 1,434 → 749 | 满血适配配置；GPU 8，排除 pipeline 复读后 3 提示 × 1 轮，cap 512 |
| Ouro-1.4B-Thinking | 4 / 1 / 2 | 8 / 6 / 2 | 39.36 | 122.32 | 139.22 | 1.138× 同提示 | 15,038 → 11,068 | 完整执行路径的显式 profile；GPU 3，8 提示 × 2 轮，cap 1536，仅 2/16 完整 ID 匹配 |
| Ouro-2.6B-Thinking | 4 / 1 / 2 | 8 / 6 / 2 | 本轮未同测 | 74.89 | 88.86 | 1.187× 同提示 | 12,706 → 10,156 | 完整执行路径的显式 profile；GPU 2，8 提示 × 2 轮，cap 1536，仅 2/16 完整 ID 匹配 |

本轮 Ouro 更新使用同 kernel LoopSpec 作为表内基线，原 kernel 基线另列在各小节；上述同提示速度比均不是全面无损增益，总周期也受不同输出长度影响。具体配对子集、8/16 节点和深度 14 对照见 [四模型预算报告](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/ouro_family_budget_benchmark_20261005.md)。新 8 节点候选由通用入口的显式 arm 应用，旧配置文件及 wrapper 的 16 节点默认未自动修改。

正常 EOS 推荐配置的剩余验证已经以“q1 树状态进入普通因果宽批次，再按父级 FINAL 连续提交”为主，不把昂贵的独立 TARGET_VERIFY 块路径当作默认。保留 CUDA graph、普通流水波前以及模型自身的完整循环验证。

## Ouro-1.4B

记录键：`ouro14-s4-k1-tree8-cover-screen`。状态：本轮合计吞吐领先的显式实验候选，非全局或全面无损最优；旧 realization wrapper 的默认 16 节点没有被自动改写。

### 当前配置和吞吐

2026-10-05，卡 7，官方模板、正常 EOS、8 提示 × 2 轮、cap 1024。`S=4, K=1, q2=2`；8 节点、深度 6、门槛 2、reserve 2、warmup 0、history support 1；q1 更新，suffix backoff 1、breadth 4、q1 priority 1，捕获桶 `1,4,8`。普通因果宽波前、joined core 和 inline pre/post 开启，独立目标块路径与 bonus probe 关闭。

| 路径 | 同提示子集 tok/s | 周期或 AR 步数 |
|---|---:|---:|
| SGLang AR | 48.05 | 4,041 AR 步 |
| 原 kernel LoopSpec | 132.48 | 4,882 |
| 同 kernel LoopSpec | 154.84 | 4,882 |
| 8 节点覆盖候选 | 171.45 | 3,282 |

合计同提示为 1.107×，但 decode tokens 从 4,164 变为 3,824，完整 ID 仅 8/16 请求匹配。其匹配子集 1,454 tokens 为 158.20 → 189.31 tok/s、1,754 → 1,122 周期；同卡复测候选合计 175.78、匹配子集 194.03 tok/s。本轮 16 节点 d14 参考候选的匹配 6/16 子集达到 199.16，但合计 173.62，不能将局部近 200 视为全部提示近 200。

按场景看，mixed 更适合 `fusion8_d6_b2`（172.38），arithmetic 更适合 `fusion8_d6_cover`（177.19）。参考策略 suffix backoff 2、breadth 2、q1 priority 0；不能只用合计排名确定通用最优。基础模型的房屋和玻璃题仍存在原生答题错误。

### 当前复测与输出

```sh
.venv/bin/python scripts/benchmark_ouro_family.py \
  --model models/Ouro-1.4B --gpu 7 \
  --root results/recheck_ouro14_tree8_v1 \
  --cap 1024 --rounds 2 --context-length 4096 \
  --arms sglang_original,loopspec_original,loopspec_kernels,fusion8_d6_cover
```

测 mixed 参考候选把最后一臂换成 `fusion8_d6_b2`；完整预算筛选则删除 `--arms`。实际配置保存在 [selection.json](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_gpu7_retry/selection.json)，由新通用入口应用，不是给旧 wrapper 增加不存在的 `--model`。

- [本轮四模型完整报告](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/ouro_family_budget_benchmark_20261005.md)、[1.4B 汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_gpu7_retry/summary.json)、[8 节点完整输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_gpu7_retry/fusion8_d6_cover_outputs.txt)。
- [同卡确认与深度 14 汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B_depth14_confirm/summary.json)。原始请求、AR/LoopSpec 文本、命令、源码归档和 ID 漂移均保留。

### 历史 16 节点参考

被替代的索引候选：`ouro14-q1-suffix2-compact-b2`，2026-10-03 的 6 提示、cap 512；和本轮提示/长度不同，不直接排名。下面保留配置及证据用于回溯。

#### 历史配置

- 参考文件：[ouro_q1_realization.json](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/ouro_q1_realization.json)，基于 [ouro_core_gain.json](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/ouro_core_gain.json)。两者仍描述历史 16 节点配置，**不是**可传给 Ouro runner 的 `--preset` 文件；由下面的旧 benchmark arm 应用设置。
- `S=4, K=1, q2=2`；16 节点、深度 6、平均接受门槛 2、主链 reserve 2、history support 1、warmup 0。
- 自动机使用 q1 top-k；存储 top-4，扩展 breadth 2。suffix backoff 2，local 提前证据开启，cross-tier 关闭，logit-only 最短候选链 3；捕获宽度 `4,8,16`。runner 使用 `echo-ngram=4`、历史跨度 8。
- 树走 DECODE attention；普通行与树行 joined core，inline pre/post，融合 SiLU、RoPE 和 KV 写入；普通因果宽波前从 `always` 启动。独立目标块消费和独立 bonus probe 关闭。
- 短后缀 logits 只作为 token 提议，不能据此复用不匹配完整上下文的 hidden/KV。

#### 历史吞吐与边界

2026-10-03，官方聊天模板、正常 EOS，提示 IDs `0,2,3,4,6,7`，cap 512，每卡 2 轮。

| 范围 | GPU 8：LoopSpec → 融合 tok/s | GPU 9：LoopSpec → 融合 tok/s | 周期 |
|---|---:|---:|---|
| 10/12 完整输出匹配请求，每卡 1,300 decode tokens | 158.03 → 169.86 | 159.81 → 169.91 | 每卡 1,626 → 1,328 |
| 全部 12 请求，输出轨迹并非全部相同 | 162.49 → 175.60 | 164.13 → 175.42 | 每卡 2,212 → 1,772 |

5/6 提示类型完整 ID 匹配，代码提示仍漂移。历史总览曾只列匹配子集的吞吐，不能宣称全面无损。早期 local 更新相对 committed q1 的额外收益很小，不能把整项加速都归因于提前更新。

历史同配置的 timing 复测也有波动，例如 `ouro_context_repair_timing_gpu8_20261003_v1` 匹配子集约 1.061×；带诊断的修复实验曾不增反降。浅层 top-3／repair 当时没有形成稳定替代；目前新 8 节点候选仍单独保留，不覆盖这些历史记录。

#### 历史复测指令

```sh
.venv/bin/python scripts/benchmark_ouro_q1_realization.py \
  --root results/recheck_ouro14_best_v1 --gpu 8 \
  --cap 512 --rounds 2 --ids 0,2,3,4,6,7 \
  --arms loopspec_rope_kv,q1_suffix2_compact_b2 \
  --require-idle-before-arm
```

runner 的臂筛选始终保留 `loopspec_rope_kv` 对照。主要比较臂为 `loopspec_rope_kv` 与 `q1_suffix2_compact_b2`；generic kernel 优化与树算法收益不能混为一项。这一 wrapper 固定 Ouro-1.4B，不能加一个不存在的 `--model` 来切换 2.6B／Thinking。

#### 历史证据与完整输出

- [GPU 8 汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_q1_realization_gpu8_20261003_v3/realization_summary.json)、[GPU 9 汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_q1_realization_gpu9_20261003_v3/realization_summary.json)。使用 `comparisons.loopspec_rope_kv.strict_matched/strict_reference`，不要直接引用全部请求的 `tok_s` 作为无损增益。
- [完整输出文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_q1_realization_gpu8_20261003_v3/model_outputs.txt)、[完整 IDs 与逐请求指标](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_q1_realization_gpu8_20261003_v3/model_outputs.json)。同目录有 manifest 和源码归档。

## Ouro-2.6B

记录键：`ouro26-s4-k1-tree8-b2-screen`。状态：本轮正常 EOS 合计吞吐领先候选，存在完整输出漂移；旧 16 节点深度 14 仅保留为历史。

### 当前配置和吞吐

`S=4, K=1, q2=2`，8 节点、深度 6、门槛 2、reserve 2、warmup 0、history support 1；q1 更新，suffix backoff 2、breadth 2、q1 priority 0，捕获桶 `1,4,8`。普通宽波前和 joined core/inline pre/post 开启，独立目标块和 bonus probe 关闭；48 层物理 core 的完整模型不缩减循环。

2026-10-05 卡 8，官方模板、正常 EOS、8 提示 × 2 轮、cap 1024；玻璃题基线死亡周期复读，所有臂统一排除该提示，主子集 14 请求。

| 路径 | 主子集 tok/s | 周期或 AR 步数 |
|---|---:|---:|
| SGLang AR | 23.36 | 3,003 AR 步 |
| 原 kernel LoopSpec | 68.87 | 3,910 |
| 同 kernel LoopSpec | 80.52 | 3,910 |
| 8 节点参考候选 | 96.02 | 2,758 |

合计同提示为 1.193×；decode tokens 从 3,436 变为 3,000。仅 6/14 请求完整 ID 匹配，匹配子集只有 246 decode tokens：90.17 → 106.34 tok/s、288 → 222 周期，不足以代表全部长回答。16 节点参考合计 91.89，比 8 节点慢。基线仍有答题错误，不能将排除复读理解为答题正确。

### 当前复测与输出

```sh
.venv/bin/python scripts/benchmark_ouro_family.py \
  --model models/Ouro-2.6B --gpu 8 \
  --root results/recheck_ouro26_tree8_v1 \
  --cap 1024 --rounds 2 --context-length 4096 \
  --arms sglang_original,loopspec_original,loopspec_kernels,fusion8_d6_b2
```

- [汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B_gpu8_retry/summary.json)、[实际候选配置](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B_gpu8_retry/selection.json)、[完整候选输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B_gpu8_retry/fusion8_d6_b2_outputs.txt)、[四模型报告](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/ouro_family_budget_benchmark_20261005.md)。
- 该目录还有所有原始请求，包括统一排除的玻璃题复读；当前实验用的是 `gpu8_retry` 根目录，初始卡 3 启动失败目录不参与统计。

### 历史配置

- `models/Ouro-2.6B`，完整 `S=4, K=1, q2=2`，48 层物理 core；不能照搬 1.4B 的吞吐。
- `online16commitlogits`：16 节点、深度 14、门槛 2、最小块长 6、breadth 4、spine reserve 4、history support 3、history span 8、chain 匹配；已提交 q1 logits 更新。
- 旧式 staggered causal block 验证、bonus prefetch／q2 overlap／wavefront 开启，尾树缓存关闭。**忽略 EOS，强制每条输出 3,072 token**。

### 历史吞吐

2026-09-29，GPU 8/9 各 2 轮；下列范围是两卡各自的聚合吞吐，不是当前正常 EOS 测试。

| 提示 | SGLang AR tok/s | LoopSpec tok/s | 融合 tok/s | 每卡总周期：LoopSpec → 融合 | 输出限制 |
|---|---:|---:|---:|---|---|
| mixed，3 提示 × 2 轮 | 23.31–24.02 | 66.60–69.04 | 81.66–84.57 | 19,170 → 12,164 | 与 AR 的完整 ID 不一致；含重复模式提示 |
| arithmetic，1 提示 × 2 轮 | 23.45–24.03 | 69.42–71.68 | 121.85–125.95 | 6,162 → 2,030 | 三路 ID 相同，但强制长输出未做当前复读筛选 |

这些记录用于回溯，记录键 `ouro26-legacy-d14-g2-b6`，不能代表上方已新增的正常 EOS 当前候选。旧 forced-3k 数值与新场景不直接排名。

### 历史配置复测指令

下面明确复测旧方案，不是新普通宽波前方案；当前代码的默认项可能不同，严格重放仍需核对旧运行配置。

```sh
env LOOPSPEC_FORCE_NATIVE_ROPE=1 LOOPSPEC_DISABLE_JIT_KVCACHE=1 \
  LOOPSPEC_Q1_BLOCK_STAGGERED=1 LOOPSPEC_Q1_BLOCK_CAUSAL_GRAPH=1 \
  LOOPSPEC_Q1_TREE_REBALANCE16=1 LOOPSPEC_Q1_TREE_EXPANSION_BREADTH=4 \
  LOOPSPEC_Q1_TREE_SPINE_RESERVE=4 \
  .venv/bin/python scripts/benchmark_q1_tree_memory.py \
  --model models/Ouro-2.6B --gpu 8 --port 49508 \
  --first 1 --second 2 --rounds 2 --lengths 3072 \
  --modes native_sglang native online16commitlogits \
  --tree-depth 14 --tree-warmup-tokens 0 --breadth 4 \
  --min-history-support 3 --min-mean-accepted 2 --block-min-tokens 6 \
  --history-span 8 --history-chain \
  --block-bonus-prefetch --block-bonus-q2-overlap --block-bonus-wavefront \
  --prompt-set arithmetic --save-output-ids \
  --output results/recheck_ouro26_legacy_arithmetic_v1
```

改 `--prompt-set mixed` 和一个新的 `--output` 可测 mixed。当前 runner 会为 native 两臂移除树专属重排变量。此处故意没有 `--respect-eos`；正式更新不能继续沿用这个强制长度口径。

### 证据与完整输出

- [原始对比说明](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/ouro26_sglang_loopspec_fusion_3k_d14g2b6_20260929.md)。成功 arithmetic 记录使用 `arithmetic_retry2`，不要统计前面的失败目录。
- [mixed 完整融合请求](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro26_modes_d14g2b6_3k_20260929_gpu8_mixed/online16commitlogits/requests.json)、[arithmetic 完整融合请求](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro26_modes_d14g2b6_3k_20260929_gpu8_arithmetic_retry2/online16commitlogits/requests.json)。相邻 native/native_sglang 目录保留对照输出，根目录有 `run_config.json` 和 `summary.json`。

Ouro-1.4B 旧版强制 3k 测速中的 mixed 191.3–195.7 / arithmetic 248.6–252.9 tok/s 也属于此类历史记录，见 [旧版对比](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/loopspec_vs_fusion_d14g2b6_20260929.md)，不替代上节正常 EOS 的推荐配置。

## huginn-0125

记录键：`huginn-s32-k8-tree8-q16`。状态：当前显式推荐；不是 q2=24 的历史策略，也不是全局默认承诺。

### 配置

- [raven_huginn_best.json](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/raven_huginn_best.json)，`S=32, K=8, q2=16`，4 个名义 core 流水级。模型为 `2 pre + 32×4 core + 2 post`，132 个逻辑 KV 角色，hidden 5280。
- 8 节点、深度 6、门槛 2、reserve 2、history support 1、warmup 32；q1 更新，suffix backoff 1，完整上下文已计算 q1 logits 可接入候选。捕获宽度 `1,4,8`。
- 普通因果宽波前 `always`；最多 64 行、每周期出生预算 6；普通 core 的 K 步合图和 carry 开启，普通行与树行 joined core/K/post，max normal 16。自适应小 GEMM、融合 norm/RoPE、two-source adapter 开启。
- `top2_critical` 修复，span 2、4 个活动修复行，gain 0.0125；续接 `keep`、提前后继 `spare`；保留已计算的修复头 sibling q1 状态，q1 读出可用已提交 FINAL 前缀。
- 独立私有阶梯推进、bonus probe、通用同上下文 q1 state cache、FINAL-yield cap、grouped attention 均关闭。配置里 `block_min=6` 是兼容字段；当前 ordinary 路径不等同于必须凑够 6 才执行的旧式独立块提交。
- Raven 系列受控测速使用 `POSITION_SEED=0`，即按位置固定的诊断初态，**不是官方 HF 的全局 RNG 初态**；三条服务路径须使用同一策略。

### 吞吐与边界

2026-10-05，GPU 5，官方聊天模板、正常 EOS、4 提示 × 2 轮、cap 256；1,940 decode tokens。全部 8 条融合输出与同卡 LoopSpec 完整 ID 一致。

| 路径 | tok/s | 总周期 | 实际 core 批次 | 有效 core 行迭代 |
|---|---:|---:|---:|---:|
| kernel-matched LoopSpec | 19.67 | 2,276 | 18,208 | 74,288 |
| 推荐融合，q1 state cache 关闭 | 24.74 | 1,688 | 13,520 | 118,480 |
| capture-only | 24.61 | 1,688 | 13,520 | 118,480 |
| 通用 q1 state reuse | 24.56 | 1,688 | 13,520 | 118,480 |

因此不启用通用 q1 state cache。此组未同测 AR，不能拼接其他提示的 AR 数值。旧错误模型结构产生的约 60/120 tok/s 不纳入当前正确模型推荐；q2=24 的其他提示结果也不与本组直接排名。

### 三路复测指令

下面使用显式最佳 preset，并补测同条件 AR；与旧记录相比新增 AR 臂。

```sh
.venv/bin/python scripts/benchmark_raven_final_work.py \
  --model models/huginn-0125 --preset configs/raven_huginn_best.json \
  --root results/recheck_huginn_best_v1 --gpu 5 \
  --cap 256 --rounds 2 --arms sglang,loopspec_kernels,fusion_off
```

### 证据与完整输出

- [原始汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_q1_state_reuse_gpu5_20261005_v4_early_tree/summary.json)，推荐臂 `q1_state_off`。同目录的 manifest、源码归档包含运行配置。
- [融合完整文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_q1_state_reuse_gpu5_20261005_v4_early_tree/q1_state_off_outputs.txt)、[完整 IDs](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_q1_state_reuse_gpu5_20261005_v4_early_tree/q1_state_off_outputs.json)。

## Raven-Llama-3.2

记录键：`raven-llama-s32-k8-tree8-q16`。状态：当前推荐，已有独立 HF 结构/生成核验。

### 配置

- 采用 [raven_huginn_best.json](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/raven_huginn_best.json) 的调度与 kernel 策略，不移植 Huginn 的模型数学或权重。`S=32, K=8, q2=16`；树 8/6/2，其余如 Huginn 小节。
- 实际模型为 `4 pre + 32×6 core + 4 post`，200 个 KV 角色，hidden 2048，Q32/KV8、head dim 64；Llama pre-norm、模型原有的缩放 RoPE。
- 使用 base 原始补全文本及 tokenizer BOS/EOS，不伪造聊天模板；固定 serving context capacity 2048，不修改 checkpoint RoPE。q1 state cache 和 FINAL-yield cap 关闭。

### 吞吐与边界

2026-10-05，GPU 7，cap 256、2 轮。全部三路 8 条完整输出相同。人工核查剔除 prompt 1 的 pencil 重复 Q/A，所有臂均取 IDs `0,2,3`，合计 1,234 decode tokens。

| 路径 | tok/s | 周期／AR 步数 | 实际 core 批次 | 有效 core 行迭代 |
|---|---:|---:|---:|---:|
| SGLang AR | 19.83 | 1,234 AR 步 | 39,488 | 39,488 |
| kernel-matched LoopSpec | 64.47 | 1,262 | 10,096 | 40,112 |
| 推荐融合 | 85.90 | 804 | 6,464 | 57,600 |

不剔除复读时融合为 94.51 tok/s，不能替代上面的主结果。FINAL-yield cap 测得 82.06 tok/s，仍关闭。独立 HF released-RNG 参考曾匹配全部 4 提示，但另一 position-bank 参考存在 BF16 平局差异，不能宣称所有初态都 bitwise 等价。吞吐也不代表代码题答对。

### 复测指令

```sh
.venv/bin/python scripts/benchmark_raven_final_work.py \
  --model models/Raven-Llama-3.2 --preset configs/raven_huginn_best.json \
  --root results/recheck_raven_llama_best_v1 --gpu 8 \
  --context-length 2048 --cap 256 --rounds 2 \
  --arms sglang,loopspec_kernels,fusion_off
```

Raven-Llama 的上述 pencil 剔除来自人工复核，旧 `summary.json` 的全量值未自动应用它。新跑完也应人工核查文本，不能只看自动复读阈值。

### 证据与完整输出

- [人工复核和筛选后指标](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_llama_support_20261005_review/report.json)，字段 `raven_llama[].filtered`。
- [原始运行汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_llama_final_work_ctx2k_gpu7_20261005/summary.json)、[融合完整文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_llama_final_work_ctx2k_gpu7_20261005/fusion_off_outputs.txt)、[完整 IDs](/data/mazy/ECHO_loopspec/LOOPSPEC/results/raven_llama_final_work_ctx2k_gpu7_20261005/fusion_off_outputs.json)。同目录有两条基线输出。

## Recurrent-OLMo-2-0425-train-recurrence-32

记录键：`olmo-s32-k4-tree8-g3`。状态：当前已确认的模型专用推荐，不使用 Huginn 未调优的 K8 作为最终配置。

### 配置

- [raven_olmo_s32_k4.json](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/raven_olmo_s32_k4.json)，继承共享 preset，显式覆盖 `K=4`、门槛 3；完整 `S=32, q2=16`，8 个名义 core 流水级。树 8 节点、深度 6、reserve 2、warmup 32、q1 更新。
- `4 pre + 32×6 core + 4 post`，200 个 KV 角色，hidden 2048，Q16/KV16、head dim 128；保留 OLMo post-norm、全向量 Q/K norm 和 FP32 RoPE 数学。
- OLMo QK-norm dispatch／QK-norm-RoPE 融合开启；普通因果宽批次、core K/carry、joined core/K/post 开启，joint K max normal 16。
- repair、repair continuation／early successor、sibling reuse、q1 FINAL-prefix overlay 均关闭。这些是模型专用覆盖，不能误改为 Huginn 的开启状态。
- 原始 base completion、正常 EOS、serving capacity 2048。实测按宽度切换 M16 tile 没有稳定增益，未列为默认推荐。

### 吞吐与边界

2026-10-05，GPU 9，cap 256、2 轮。三路全部 8 条完整 IDs 相同；基线定义剔除 prompt 2 的 pipeline 复读，主结果 IDs `0,1,3`、712 decode tokens。

| 路径 | tok/s | 周期／AR 步数 | 实际 core 批次 | 有效 core 行迭代 |
|---|---:|---:|---:|---:|
| SGLang AR | 20.10 | 712 AR 步 | 22,784 | 22,784 |
| 同 K4 的 LoopSpec | 100.07 | 804 | 3,216 | 24,888 |
| 推荐融合 | 105.64 | 658 | 2,680 | 29,360 |

较同 K4 LoopSpec 增益为 5.56%。早期筛选约 107.61 tok/s 不是本次确认值；含复读的全量融合 118.83 tok/s 也不作为主结果。core 行工作仍增加，不能只根据批次变少宣称 FLOPs 减少。

### 复测指令

```sh
.venv/bin/python scripts/benchmark_raven_final_work.py \
  --model models/Recurrent-OLMo-2-0425-train-recurrence-32 \
  --preset configs/raven_olmo_s32_k4.json \
  --root results/recheck_olmo_best_v1 --gpu 9 \
  --context-length 2048 --cap 256 --rounds 2 \
  --arms sglang,loopspec_kernels,fusion_off
```

### 证据与完整输出

- [确认运行汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/olmo_tuned_preset_gpu9_20261005/summary.json)，主结果取各臂 `validated_output`，不要用顶层含复读的 `tok_s`。
- [融合完整文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/olmo_tuned_preset_gpu9_20261005/fusion_off_outputs.txt)、[完整 IDs](/data/mazy/ECHO_loopspec/LOOPSPEC/results/olmo_tuned_preset_gpu9_20261005/fusion_off_outputs.json)。同目录保存 preset 指纹、源码和 AR/LoopSpec 输出。

## Recurrent-TinyLlama-3T-train-recurrence-32

记录键：`tinyllama-s32-k8-tree8-full`。状态：满血适配、正确性已有独立参考；模型专用树预算尚未完成全局寻优，512-token 主记录只有一轮。

### 配置

- [raven_tinyllama_s32_k8.json](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/raven_tinyllama_s32_k8.json)，继承共享配置。完整 `S=32, K=8, q2=16`，树 8/6/2、reserve 2、warmup 32、q1 更新；ordinary 宽波前、修复头、FINAL-prefix、core K/carry 和 joined core/K/post 全部保留。
- 实际模型为 `4 pre + 32×8 core + 4 post`，264 个 KV 角色，hidden 2048，Q32/KV4、head dim 64、intermediate 5632。保留 Llama pre-norm 与未缩放 RoPE theta 10000，不移植 OLMo 数学或 tile 调度策略。
- joint K max normal 16；M16 宽度覆盖为空、tile ledger 关闭；同上下文 q1 state cache 与 FINAL-yield cap 关闭。
- 原始 base completion、tokenizer BOS 1/EOS 2，正常 EOS；serving capacity 2048，不设置额外 PAD。q1 诊断初态策略与其他 Raven 对照一致。

### 吞吐与边界

2026-10-05，GPU 8，cap 512、1 轮，全部三路 4 条完整 IDs 相同。剔除基线 prompt 2 的 pipeline 复读，主结果 IDs `0,1,3`，1,408 decode tokens；代码提示正常 EOS 结束。

| 路径 | 主子集 tok/s | arithmetic tok/s | mixed（代码题）tok/s | 主子集周期／AR 步数 |
|---|---:|---:|---:|---|
| SGLang AR | 17.77 | 17.84 | 17.61 | 1,408 AR 步 |
| 同 K8 的 LoopSpec | 61.58 | 62.21 | 59.97 | 1,434 |
| 推荐融合 | 96.41 | 110.26 | 72.35 | 749 |

主子集 core 批次 11,472 → 6,024，而有效行迭代 45,608 → 65,448；额外批量 FINAL token 682。AR 的行迭代为 45,056。不能把批次减少等同于全部模型计算减少。

另有 GPU 9、cap 256、2 轮的全量短测：AR/LoopSpec/融合为 17.98/61.17/85.19 tok/s，完整 IDs 匹配，但其中的 pipeline 后续在 512-token 测试暴露复读，不把两个测试的子集吞吐混用。

独立 HF 原始实现的 96-token position-policy 参考与四条 AR 输出前缀匹配；同状态、同 attention 后端的 264 角色逐层 BF16 hidden/KV/logits 核验一致。但 base 模型仍可能答错算术或生成错误去重函数，这不是准确率提升证据。

### 复测指令

与 512-token 历史记录同轮数：

```sh
.venv/bin/python scripts/benchmark_raven_final_work.py \
  --model models/Recurrent-TinyLlama-3T-train-recurrence-32 \
  --preset configs/raven_tinyllama_s32_k8.json \
  --root results/recheck_tinyllama_best_v1 --gpu 8 \
  --context-length 2048 --cap 512 --rounds 1 \
  --arms sglang,loopspec_kernels,fusion_off
```

下一次确认建议改成 `--rounds 2` 并使用新结果目录，再判断是否替换一轮记录。不要超出模型 2048 的 position/serving capacity 强测 3k。

### 证据与完整输出

- [512-token 主运行汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/tinyllama_s32_k8_cap512_gpu8_20261005_v1/summary.json)，主结果取各臂 `validated_output`。
- [融合完整文本](/data/mazy/ECHO_loopspec/LOOPSPEC/results/tinyllama_s32_k8_cap512_gpu8_20261005_v1/fusion_off_outputs.txt)、[完整 IDs](/data/mazy/ECHO_loopspec/LOOPSPEC/results/tinyllama_s32_k8_cap512_gpu8_20261005_v1/fusion_off_outputs.json)、[适配总报告](/data/mazy/ECHO_loopspec/LOOPSPEC/results/tinyllama_adaptation_20261005_report.json)。同目录保留 AR/LoopSpec 输出、manifest 与源码。

## Ouro-1.4B-Thinking

记录键：`ouro14-thinking-full-s4-k1-tree8-reference`。状态：已接通完整执行和聊天服务路径的显式实验 profile，仍有数值轨迹漂移，不能称为全面无损最优。

实际配置：[ouro_14b_thinking.json](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/ouro_14b_thinking.json)，由 [launch_ouro_thinking.py](/data/mazy/ECHO_loopspec/LOOPSPEC/scripts/launch_ouro_thinking.py) 应用 `fusion_previous`。24 个物理层、完整 `S=4, K=1, q2=2`；8/6/2、reserve 2、warmup 0、history support 1、q1 top-4、suffix backoff 2、breadth 2、q1 priority 0、图宽桶 1/4/8。保留 CUDA Graph、joined 普通/树 core、inline pre/post、普通因果宽波前与父级 FINAL。独立目标块和额外 bonus 前向关闭。

官方 Thinking 模板由元数据检测而非文件夹名称；测评显式传入 `enable_thinking=True`，聊天 API 未指定时也默认开启。显式 False 或 `reasoning_effort=none` 仍遵循官方模板；只去掉思考前缀，不用硬约束禁止模型自行生成 `<think>`。EOS/chat stop 为 `[2]`，`</think>` 只划分思考与答案。

2026-10-06，GPU 3，8 提示 × 2 轮、cap 1536、正常 EOS、不剔除提示：

| 路径 | 同提示合计 tok/s | 周期或 AR 步数 |
|---|---:|---:|
| SGLang AR 原 kernel | 39.36 | 14,905 AR 步 |
| 原 kernel LoopSpec | 106.91 | 15,038 |
| 同 kernel LoopSpec | 122.32 | 15,038 |
| 8 节点参考 profile | 139.22 | 11,068 |
| 祖先门控加联合图预算候选 | 141.84 | 11,352 |

参考 profile 同提示 1.138×，但仅鸭蛋题两条完整 ID 匹配（2/16），配对子集 0.991×，不能宣称全面无损增益。decode tokens 从 11,670 变为 10,424；周期/token 1.289→1.062，core 行/token 5.204→6.879。参考 profile 16/16 正常 EOS、12 条算术最终答案正确；基线有两条到 cap 未结束思考。新预算候选只多约 1.9% 吞吐，但两条玻璃题到 cap，暂不代替参考 profile；可显式 `--arm fusion_tile` 探索。

```sh
# 实际部署；先加 --dry-run 可检查配置且不会查询 GPU。
.venv/bin/python scripts/launch_ouro_thinking.py \
  --model models/Ouro-1.4B-Thinking --gpu 3 --port 30000

# fresh 同卡对照；显式参考 profile 对应 fusion_previous。
.venv/bin/python scripts/benchmark_ouro_thinking.py \
  --model models/Ouro-1.4B-Thinking --gpu 3 \
  --root results/recheck_ouro14_thinking_full_v1 \
  --cap 1536 --rounds 2 --context-length 4096 \
  --arms sglang_original,loopspec_original,loopspec_kernels,fusion_previous
```

[长测汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/confirm_14b/summary.json)、[完整参考 profile 输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/confirm_14b/fusion_previous_outputs.txt)、[真实聊天 API 输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/api_14b/outputs.txt)、[完整适配报告](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/ouro_thinking_full_support_20261006.md)。独立 HF 缓存检查通过，仍与 serving 不同，且独立 HF 乘法题答 364；不能称为已经完全数值对齐。

历史索引记录：`ouro14-thinking-s4-k1-tree8-b2-screen`，GPU 4、cap 1024 的 139.52 tok/s，保留在 [旧汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-1.4B-Thinking/summary.json)。本次替换是补齐显式 profile/API、增加生成上限与同卡复核，不是不同长度成绩直接排名。

## Ouro-2.6B-Thinking

记录键：`ouro26-thinking-full-s4-k1-tree8-reference`。状态：完整执行与聊天服务路径的显式 profile；同输出子集太少，不能宣称全面无损最优。

实际配置：[ouro_26b_thinking.json](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/ouro_26b_thinking.json)，launcher 实际应用 `fusion_previous`。48 个物理层，完整 `S=4, K=1, q2=2`；其余 8/6/2、q1 更新、图宽和普通宽波前设置与上节相同。模型自己的 Thinking 模板、默认 `<think>` 和 stop `[2]` 保持不变，不借用基础模型或较浅 target 的速度。

2026-10-06，GPU 2，8 提示 × 2 轮、cap 1536、正常 EOS、不剔除提示：

| 路径 | 同提示合计 tok/s | 周期或 AR 步数 |
|---|---:|---:|
| 同 kernel LoopSpec | 74.89 | 12,706 |
| 8 节点参考 profile | 88.86 | 10,156 |

同提示 1.187×；仅商店题两条完整 ID 匹配（2/16），匹配子集 1.110×。decode tokens 10,600→10,872，周期/token 1.199→0.934，core 行/token 4.871→6.477。两路径均 14/16 正常 EOS，pipeline 两条到 cap；融合 12 条算术最终答案正确，不能据此推断独立准确率提升。

另在 GPU 9 的 4 提示、一轮、cap 1024 fresh 九组短测中，SGLang AR 为 22.81、原 kernel LoopSpec 64.36、同 kernel LoopSpec 75.31、原融合 87.45 tok/s。更强祖先门控/FINAL 预算/已计算锚点/联合图预算均低于参考，故没有默认启用；短测数字不混进 GPU 2 的长测速度比。

```sh
.venv/bin/python scripts/launch_ouro_thinking.py \
  --model models/Ouro-2.6B-Thinking --gpu 2 --port 30000

.venv/bin/python scripts/benchmark_ouro_thinking.py \
  --model models/Ouro-2.6B-Thinking --gpu 2 \
  --root results/recheck_ouro26_thinking_full_v1 \
  --cap 1536 --rounds 2 --context-length 4096 \
  --arms sglang_original,loopspec_original,loopspec_kernels,fusion_previous
```

[长测汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/confirm_26b/summary.json)、[完整参考 profile 输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/confirm_26b/fusion_selected_outputs.txt)、[真实聊天 API 输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/api_26b/outputs.txt)、[九组短测](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/screen_26b/summary.json)、[完整适配报告](/data/mazy/ECHO_loopspec/LOOPSPEC/docs/ouro_thinking_full_support_20261006.md)。API 检查通过；独立 HF 三条正常结束但输出 IDs 与 serving 均不同，不能当作全面数值一致证明。

历史索引记录：`ouro26-thinking-s4-k1-tree8-b2-screen`，GPU 5、cap 1024 的 88.62 tok/s，保留在 [旧汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_family_best_20261005_v1/Ouro-2.6B-Thinking/summary.json)。本次替换是补齐显式 profile/API、增加上限并复核，不抹掉原始数据。

## 后续替换规则

1. 每个模型保留唯一“当前推荐”记录键。候选先单独保存，不因一次 tok/s 更高就覆盖；不同 `K`、q2、EOS、提示、循环数和筛选集分开记录。
2. 使用新结果目录，同卡运行 fresh AR／kernel-matched LoopSpec／融合，至少两轮；冻结源码并保留 preset 和完整命令，记录 GPU 型号、精度、target `S`、`K`、q2、KV split、上下文容量与初态策略。
3. 检查完整 token-ID 一致性、正常 EOS、复读和实际回答。若存在漂移，同时报告全量与相同输出的配对子集；不能删掉融合的坏样本却保留基线样本来计算增益。
4. 更新本文件对应模型的配置、吞吐/周期、实测条件、结果链接、输出链接和复测命令，再同步总览行。Raven 同时更新选中的 `configs/*.json`；Ouro 同时更新参考配置和实际应用它的 benchmark arm。
5. 旧最佳写成该节一行“被替代记录：日期／配置键／证据路径／替换原因”，保留原始结果，不覆盖已有输出目录。只把稳定且质量合格的结果提升为推荐；没有证据时继续标“待测”。

每次更新至少填齐以下记录卡，可直接替换对应模型的字段：

```yaml
model_id: 完整模型目录名
record_key: 唯一配置键
updated: YYYY-MM-DD
status: 当前推荐 / 实验候选 / 历史 / 待测
preset_or_arm: 配置文件与实际 benchmark arm
target_loops: S
step_size: K
q2_depth: 第二读出位置
tree: {nodes: N, depth: D, gate: G, reserve: R, warmup: W}
prompt_and_eos: 模板或原始补全、正常EOS、cap、提示IDs、轮数
hardware_and_math: GPU型号、BF16、KVsplit、serving容量、初态策略
throughput_tok_s: {sglang_ar: null, loopspec_matched: null, fusion: null}
cycles: {scope: 同一筛选集总和, loopspec: null, fusion: null}
output_id_parity: 完整ID匹配请求数 / 全部请求数
excluded_prompts: 基线定义的剔除项与理由
source_and_results: manifest、源码/preset指纹、汇总路径
full_outputs: 文本及tokenIDs路径
command: 实际可执行的复测指令
supersedes: 旧记录键与证据路径
```
