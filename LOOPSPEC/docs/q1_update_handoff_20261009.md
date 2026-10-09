# q1 消融进度、分析与跨服务器交接

截至 2026-10-09 16:00 北京时间，guava 已完成 **34/40 个三臂对照组**。
本次更新不启动、续跑或排队任何 guava GPU 任务。宿主机检查发现调度器
PID 6641 已不存在，也没有匹配的 q1 runner/server 进程。旧状态文件仍为
`running`，属于残留状态，不代表任务继续运行。本次没有终止其他作业。

## 剩余工作

| 模型 | 任务 | 每个 arm 请求数 | 状态 |
| --- | --- | ---: | --- |
| Recurrent-TinyLlama-3T-train-recurrence-32 | GSM8K-CoT | 128 | 中断，须整组重跑 |
| Recurrent-OLMo-2-0425-train-recurrence-32 | HumanEval+ | 164 | 未开始 |
| Recurrent-OLMo-2-0425-train-recurrence-32 | MBPP+ | 128 | 未开始 |
| Recurrent-OLMo-2-0425-train-recurrence-32 | MATH-500 | 128 | 未开始 |
| Recurrent-OLMo-2-0425-train-recurrence-32 | BBH | 128 | 未开始 |
| Recurrent-OLMo-2-0425-train-recurrence-32 | GSM8K-CoT | 128 | 未开始 |

每组包含 `history_only`、`committed_q1`、`early_q1` 三个 arm，剩余
**18 个 arm、2,412 个请求**。TinyLlama/GSM8K 的旧 history arm 已完成
128 个请求，early arm 没有完整完成记录。这些部分输出只在原服务器
保留，不能与新机器的其他 arm 拼接成配对结果。

其余六个模型均完成五任务，TinyLlama 完成前四任务。已完成组共有
13,812 个请求。论文使用的是更早的 **33 组固定快照**，本次不自动改动
论文表格。待剩余数据完成并区分设备来源后，再显式更新论文。

## 对照究竟消融什么

| Arm | 历史 n-gram | q1 top-k 进入草稿记忆的时机 | q1 树与块波前 |
| --- | --- | --- | --- |
| history_only | 保留 | 不进入 | 保留 |
| committed_q1 | 保留 | 对应上下文最终提交后 | 保留 |
| early_q1 | 保留 | q1 完成读回后分枝局部可用，最终提交后仍晋升 | 保留 |

三个 arm 保留普通 q1 预测及其 GPU 读出、完整目标循环、相同树预算、
调度、算子、输入和正常 EOS/任务停止字符串。`committed_q1` 使用的
仍是原 q1 行，不是最终层 logits。`early_q1` 只改变草稿信息的可用
时机，不提前授权输出或 KV 提交。

因此，History 不是原始 LoopSpec，下面测到的是 q1 记忆更新相对于
同一套优化后系统的增量贡献。

## 现有分析

以下为六个完整五任务模型的逐任务配对比值均值。负的 Early 增益也保留。

| 模型 | Committed/History 吞吐增益 | 每 token 周期减少 | Early/Committed 吞吐增益 |
| --- | ---: | ---: | ---: |
| Ouro-1.4B | +8.7% | 14.6% | -3.4% |
| Ouro-2.6B | +11.9% | 13.5% | -0.8% |
| Ouro-1.4B-Thinking | +5.3% | 8.0% | -1.8% |
| Ouro-2.6B-Thinking | +8.6% | 8.2% | -2.8% |
| huginn-0125 | +8.9% | 17.7% | +2.7% |
| Raven-Llama-3.2 | +13.7% | 21.5% | +3.9% |

这些统计支持 q1 信息内容的价值，但不支持提前发布普遍提速。
Early/Committed 的每 token 周期变化在六个模型上均小于 1%。
不能仅凭几个百分点的吞吐变化宣称提前更新减少了流水线周期。

具体机制记录如下。

- Ouro-1.4B 五任务合计，每 100 个 decode token 的树调用从 21.5
  增至 35.9，最终兑现的树非根输入占比从 24.6% 增至 38.1%。
  q1 内容主要扩大了有效覆盖，也增加了树计算和整理工作，不能把覆盖
  增加直接当作同比例的吞吐收益。
- Raven-Llama/MATH-500 三组输出 ID 完全一致。History 到 Committed
  的周期从 31,425 降至 22,617，吞吐从 85.49 升至 107.51 tok/s。
  联合 core 树行迭代从 391,376 增至 619,552，平均周期耗时从
  17.49 增至 19.33 ms。更少周期并不意味着更少的每周期工作。
- Huginn 和 Raven-Llama 中，约 86.6% 和 83.4% 的 provisional
  lookup 返回与已提交全局记忆相同的行。这是查询事件比例，不是最终
  token 比例，也不能直接视为全部提前更新没有价值。
- 提交前用过同一原始 q1 行的最终输入上下文，占比约为 0.65%–9.32%。
  多次查询会重复计数，完整上下文的 use receipt 与最终兑现树节点是
  不同指标，不能拿全部 lookup 数当作有效连续草稿长度。
- 发布已计算上下文的 q1 行，不会自动算出尾部 bonus 新上下文的
  logits。当前发布路径明确排除未计算的 bonus。下一步要观察新证据
  是否覆盖真正的尾部首拒边界，并转化为最终连续提交。

原队列所有 arm 均开启 timing ledger，计时未扣诊断开销。六模型各自
合计的 ledger 主机耗时占比均不足 0.8%，不足以直接解释全部速度差距。只有
一轮记录，Ouro 各组存在输出 ID 漂移，不能将吞吐等同于严格无损
加速，也不能用这轮数据证明准确率等价。

### 可复核数据

迁移包位于 [data/q1_handoff_20261009](data/q1_handoff_20261009)。

- [handoff.json](data/q1_handoff_20261009/handoff.json) 保存完整/剩余分区、
  原状态与源码/输入哈希、剩余参数和模型/tokenizer 元数据哈希。
- [completed_by_benchmark.csv](data/q1_handoff_20261009/completed_by_benchmark.csv)
  保存 34 组的吞吐、周期、等效 gamma、局部接受、最终兑现、覆盖和诊断指标。
- [completed_model_means.csv](data/q1_handoff_20261009/completed_model_means.csv)
  只平均五任务完整的模型，不将 TinyLlama 的四任务混入五任务均值。
- [completed_summary.json](data/q1_handoff_20261009/completed_summary.json)
  保存已完成组的数值账本，去掉逐请求差异列表，不包含完整生成输出。
- `inputs/` 保存剩余六组的原始预分词提示、EOS、任务 stop 与文档 ID。
  输入逐字节保持原哈希，无需依赖 guava 的数据缓存或重新抽题。

吞吐为 `sum(D)/sum(t)`，等效周期指标为 `(S/K)*sum(D)/sum(C)`。
`D` 排除首 token。每 token 周期为 `sum(C)/sum(D)`。模型级贡献均值
先在每个任务内求两组比值，再对五任务等权平均，不能对展示的跨任务
AR 倍率均值直接相除。历史 SGLang AR 速度不随此包迁移为新卡基线。

完整输出和日志仍在 guava 本地：
`LOOPSPEC/results/eight_models_q1_update_timing_T0_20261008_v1/`。
模型权重、环境、编译产物及完整输出均未上传 GitHub。

## 新服务器怎么跑

先按 [跨服务器环境说明](cross_server_reproduction.md) 获取代码、安装
锁定环境，并单独放置同一 checkpoint。不要复制旧 `.venv` 或 CUDA
扩展。下面的 `--gpu 0` 是新服务器的物理编号，不继承 guava 的卡号。

```sh
cd echo-loopspec/LOOPSPEC
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
export HF_ENDPOINT=https://hf-mirror.com

# CPU 校验，不加载模型，不查询 GPU，不发射任务。
.venv/bin/python scripts/q1_ablation_handoff.py check \
  --package docs/data/q1_handoff_20261009

# 默认 dry-run，仍不发射任务。
.venv/bin/python scripts/q1_ablation_handoff.py replay \
  --package docs/data/q1_handoff_20261009 \
  --models-root /path/to/models --gpu 0 \
  --cost-policy off --output results/q1_remaining_dry
```

在新服务器确认 GPU 空闲后，显式加 `--run` 才实际执行：

```sh
mkdir -p results
nohup .venv/bin/python scripts/q1_ablation_handoff.py replay \
  --package docs/data/q1_handoff_20261009 \
  --models-root /path/to/models --gpu 0 \
  --cost-policy off --ledger on --rounds 1 \
  --output results/q1_remaining_target_v1 --run \
  > results/q1_remaining_target_v1.log 2>&1 < /dev/null &
```

入口拒绝在源主机 `guava` 执行 GPU 任务。它会重新验证运行源码、
锁定环境文件、模型/tokenizer 元数据和输入，每组重跑三个 arm，使用
新的输出目录并轮换执行顺序。每轮保存完整输出文本、ID、逐请求指标
和 `comparison.json`。不会停止其他 GPU 作业，也不会自动恢复失败组。
同一时刻只在所选卡上跑一个 arm。空闲检查是协作性保护，不是对其他
用户或调度系统的硬件预留。元数据哈希不等于完整权重校验，仍需使用
同一权重 revision。

### OLMo 成本准入与设备边界

原 OLMo 为 `S=32/K=4/q2=16`，TinyLlama 为 `S=32/K=8/q2=16`。
两者原树均为 8 节点、深度 6、门槛 2。全部参数在包内，不重新按
单个 arm 挑最优配置。

OLMo 原来的 `net` 成本表绑定模型路径、配置、GPU、S/K 和数值设置。
**不能将3090成本表改路径后直接用于 A800 或其他卡**。

- `--cost-policy off` 在三个 arm 上统一关闭设备成本准入，是无需先
  标定的新卡起点。这改变了 guava 的成本准入策略，结果必须标注，
  不能称为原 net 配置的逐项完全复现。
- 若已完成目标设备标定，可用 `--cost-policy target-profile
  --cost-profile /path/to/target_costs.json`。这只重定位新表，运行时
  仍会严格核对执行身份，不会替用户完成标定。

新服务器的每组对照必须在本机同卡上跑齐，不将 guava 的 arm 作为
新卡对照。若要比较硬件，须在目标机器重跑完整的模型/任务子集。
六个剩余组补齐后可呈现为分设备的完整消融，不能把跨卡绝对 tok/s
混合后归因于算法，也不能复用 guava 的 SGLang 绝对速度作新卡基线。

## 下一轮优先级

1. 完成剩余六组，固定 ledger ON 保留机制证据，原有34组不覆盖。
2. 另起同卡速度对照，统一 `--ledger off --rounds 3`。这不是把旧
   诊断计时减去某个常数，结果单列。用 `--model` 可先选 TinyLlama
   或 OLMo，多个模型重复该参数。
3. 检查提前更新新增候选是否真正进入树、沿最终路径存活，并减少
   每 token 周期或实际 core 工作。不再以 provisional lookup 数单独
   解释收益。
4. 机制明确后再测 `block ON/OFF × committed/early` 的交互。当前
   三臂 q1 消融不能代替这个交互实验，也不能用原始 LoopSpec 替代
   同算子的块 OFF 控制。
