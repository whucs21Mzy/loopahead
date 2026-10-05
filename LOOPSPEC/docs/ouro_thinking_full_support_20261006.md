# 两个 Ouro Thinking 模型的完整路径适配与测评

本报告核对 Ouro-1.4B-Thinking 与 Ouro-2.6B-Thinking 的完整目标计算、官方思考协议、ECHO q1 树及普通因果宽波前，并记录 2026-10-06 完成的适配测试。这里的完整路径指没有缩短目标循环、关闭 CUDA Graph 或绕过父级 FINAL；不等于逐 token 数值无损，也不代表已经获得数倍于 LoopSpec 的加速。

## 模型和验证范围

| 模型 | 物理层数 | hidden | 完整目标循环 S | 步长 K | q2 读出 |
|---|---:|---:|---:|---:|---:|
| Ouro-1.4B-Thinking | 24 | 2048 | 4 | 1 | 2 |
| Ouro-2.6B-Thinking | 48 | 2048 | 4 | 1 | 2 |

两者仍是已有 Ouro 架构，不需要改成 Raven 的 prelude/core/coda。模型自己的模板决定是否为 Thinking，复制或重命名目录不应静默关闭思考。使用官方模板的字面内容，不自行替换其中的换行；仅编码一次，不重复加 BOS。Thinking 的正常 EOS/chat stop 是 token 2，`</think>` 是思考结束和答案开始的边界，不能当作生成终止符。

目标采用 checkpoint 的完整四轮最终 hidden 读出，不是 early-exit 混合 logits 或提前退出策略。q1 top-k 只提供草稿和自动机更新，最终提交仍由完整目标循环与按序父级 FINAL 授权。短后缀命中的 logits 可提议 token，不能据此复用不同完整上下文的 hidden/KV。

## 已接通的加速路径

q1 树验证得到多 token 链后，复用其 hidden/KV，让整段进入普通因果宽波前的剩余循环；父级最终预测逐个解锁提交。普通行与树行使用 joined core，并保留 inline pre/post 和 CUDA Graph。独立 TARGET_VERIFY 块路径、额外 bonus probe 前向不作为本轮默认。

树参考配置为 8 节点、深度 6、门槛 2、主链 reserve 2、warmup 0、history support 1；保存 q1 top-4，扩展 breadth 2，suffix backoff 2，图宽桶为 1/4/8。正常波前最多 64 行，joined core 支持的普通图宽配置为 16，attention KV split 为 1，serving 上下文容量 4096。两模型分别读取自己的权重和层数，没有使用基础模型的结果冒充 Thinking。

本轮补齐了这些防护和实际代码路径：

- Ouro 权重加载默认严格核对已训练参数，并检查 packed Q/K/V 三个 shard、gate/up 两个 shard 是否完整。不能因一个 packed 参数装入一部分就把其余部分视为已加载；只允许明确的派生 RoPE buffer 例外。真实两个 checkpoint 均通过加载，并没有证据表明旧运行实际漏载了权重。
- 联合树预算选择真实 `ouro_joint_core`，不再仅指向 Raven backend；Ouro 使用自己的 `LOOPSPEC_OURO_JOINT_Q1_TILE_BUDGET`。GPU 运行中确有 8→4 的图宽收缩记录，不是只增加一个无效开关。
- 输出报告从 token IDs 划分思考和最终答案。`skip_special_tokens=True` 会隐藏 `</think>`，因此不能通过显示文本误报思考未结束；真正达到 cap 的未完成思考也不能把推理中的 “Final answer” 当作最终答案。
- 新 Thinking 测评入口显式隔离祖先门控、FINAL 兑现预算、已计算 q1 证据和锚点复用；保存所有请求、完整文本/IDs、源码指纹和落选配置。没有因单次局部速度更高而自动改变服务器默认。
- 补齐 HTTP 父进程持有的 tokenizer：官方 Thinking 模板默认传入 `enable_thinking=True`，显式 False/None、`reasoning_effort=none` 和自定义模板仍由请求控制。scheduler/detokenizer 中原有的特殊 token 修正并不能代替这一步；现由标准 SGLang tokenizer-manager 工厂完成初始化后接入，不替换其模板或 parser 管理。

代码入口为 [官方思考协议](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/modeling/ouro_chat.py)、[严格权重加载](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/modeling/serving.py)、[联合图预算](/data/mazy/ECHO_loopspec/LOOPSPEC/sglang_recurrent/loopspec/joint_budget.py)、[Thinking 测评](/data/mazy/ECHO_loopspec/LOOPSPEC/scripts/benchmark_ouro_thinking.py)。

## 两轮长输出确认

正常 EOS，cap 1536，上下文容量 4096，8 提示 × 2 轮；1.4B 使用 GPU 3，2.6B 使用 GPU 2。两卡都是本次任务开始前确认空闲的卡，未使用硬件可疑的 6 卡。原始数据、所有截断和漂移全部保留，未剔除提示。

| 路径 | 1.4B Thinking tok/s | 2.6B Thinking tok/s |
|---|---:|---:|
| SGLang 全循环 AR 原 kernel | 39.36 | 未在该轮重跑 |
| LoopSpec 原 kernel | 106.91 | 未在该轮重跑 |
| LoopSpec 同 kernel | 122.32 | 74.89 |
| 原融合参考配置 | 139.22 | 88.86 |
| 祖先门控加联合图预算 | 141.84 | 短测落选后未重跑 |

2.6B 的 AR / 原 kernel LoopSpec 控制见下一节 GPU 9 的 fresh 九组短测；不要把它们混入 GPU 2 的长测速度比。

| 模型和路径 | decode tokens | 总周期 | 周期/token | core 行/token | 局部接受/调用 | 最终非根兑现/调用 | 正常 EOS |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.4B 同 kernel LoopSpec | 11670 | 15038 | 1.289 | 5.204 | 不适用 | 不适用 | 14/16 |
| 1.4B 原融合 | 10424 | 11068 | 1.062 | 6.879 | 2.390 | 0.819 | 16/16 |
| 1.4B 联合图预算候选 | 11052 | 11352 | 1.027 | 6.576 | 2.538 | 1.073 | 14/16 |
| 2.6B 同 kernel LoopSpec | 10600 | 12706 | 1.199 | 4.871 | 不适用 | 不适用 | 14/16 |
| 2.6B 原融合 | 10872 | 10156 | 0.934 | 6.477 | 2.659 | 1.033 | 14/16 |

1.4B 原融合同提示 1.138×，但仅鸭蛋题两条完整 ID 匹配（2/16），匹配子集为 0.991×；联合图预算同提示 1.160×、匹配子集 1.002×。原融合的 12 条算术最终答案正确；新预算候选有两条玻璃题推理到 cap 尚未结束，不能以更高 tok/s 推断质量更好。因新策略仅多约 1.9% 吞吐且改变 EOS 覆盖，显式服务 profile 仍采用原融合，新预算保留为 opt-in。

2.6B 原融合同提示 1.187×；同输出只覆盖商店题两条请求（2/16），其匹配子集为 1.110×。12 条算术最终答案正确，两条 pipeline 解释达到 cap、未正常 EOS。两模型未检测到达到死亡周期阈值的复读，但这不等于全量答题正确率验证。

当前 q1 对最终 token 的一致率为 1.4B 83.8%、2.6B 88.3%，不是所有 Thinking 请求都达到 90%+。局部树接受均值 2.39/2.66 最终只兑现额外非根 0.82/1.03；而 core 行/token 高于 LoopSpec。这是当前距离数倍加速的实测限制，不能用已接通全部组件来替代这一效率问题。

测量源码统一冻结为 `fd060167b2e306c30f7c05c3869964b7ec151841dfea59878a7a6d42c8215a73`，两轮长测均在聊天 frontend 修正和新增服务 launcher 之前完成。修正仅影响未指定思考参数的聊天请求；本轮基准直接使用显式启用思考的官方 input IDs，因此修正不改变已测输入或 core 数学路径。每个结果目录都有源码归档，可严格回放原版本。

完整长输出：[1.4B 原融合](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/confirm_14b/fusion_previous_outputs.txt)、[1.4B 联合图预算](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/confirm_14b/fusion_selected_outputs.txt)、[2.6B 原融合](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/confirm_26b/fusion_selected_outputs.txt)。汇总分别为 [1.4B](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/confirm_14b/summary.json)、[2.6B](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/confirm_26b/summary.json)，同目录可查看 AR / LoopSpec 完整文本和 JSON。

## 固定提示的九组短测

GPU 9，同卡顺序运行，正常 EOS，生成上限 1024，提示 IDs 0/2/6/7，各一轮。吞吐为所有请求 decode tokens / decode seconds，不含 prefill 的首个 completion token。模型有不同 EOS 轨迹；总周期不能脱离输出 token 数解释。

| 路径 | 1.4B Thinking tok/s | 2.6B Thinking tok/s |
|---|---:|---:|
| SGLang 全循环 AR 原 kernel | 43.80 | 22.81 |
| LoopSpec 原 kernel | 107.87 | 64.36 |
| LoopSpec 同 kernel | 125.19 | 75.31 |
| 原融合配置 | 132.06 | 87.45 |
| 加入 q2 一致祖先门控 | 127.79 | 82.20 |
| 祖先门控加 FINAL 兑现预算 | 125.88 | 80.33 |
| 祖先门控加已计算 q1 证据 | 126.55 | 81.91 |
| 再使用已完成 q1 锚点 | 126.42 | 80.69 |
| 祖先门控加联合图 tile 预算 | 133.82 | 82.27 |

1.4B 的 tile 候选只比原融合高约 1.3%，需要长输出复测；2.6B 原融合仍最快。祖先门控减少了祖先丢失，但也限制了提前探索，不能仅凭丢失比例下降就宣称提速。已完成锚点确有消费记录，但在这组短测中并未减少周期或改变输出，不应提升为推荐默认。

| 模型和路径 | decode tokens | 总周期 | 周期/token | core 行/token | q1 局部接受/调用 | 最终非根兑现/调用 |
|---|---:|---:|---:|---:|---:|---:|
| 1.4B 同 kernel LoopSpec | 2469 | 3448 | 1.397 | 5.614 | 不适用 | 不适用 |
| 1.4B 原融合 | 2819 | 3271 | 1.160 | 7.220 | 2.243 | 0.686 |
| 1.4B tile 候选 | 2204 | 2679 | 1.216 | 6.821 | 2.143 | 0.747 |
| 2.6B 同 kernel LoopSpec | 2723 | 3348 | 1.230 | 4.981 | 不适用 | 不适用 |
| 2.6B 原融合 | 2747 | 2699 | 0.983 | 6.677 | 2.638 | 0.937 |
| 2.6B tile 候选 | 2638 | 2799 | 1.061 | 6.423 | 2.306 | 0.915 |

所以 1.4B tile 的总周期较少，有一部分来自输出更短，其周期/token 反而高于原融合。两模型新增预算均未证明更优的普遍无损加速。全部融合短测的算术最终答案正确，但只测了两道算术题；混合题没有自动评分。1.4B 各融合仅 1/4 完整输出与同 kernel LoopSpec 相同，2.6B 原融合为 0/4。

原 kernel LoopSpec 与同 kernel LoopSpec 在两个短测中均为 4/4 完整 ID 一致，因此可把它们的速度差归于该组 kernel 设置；融合与 LoopSpec 的差异不能这样直接解释。

完整证据：[1.4B 九组汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/screen_14b/summary.json)、[2.6B 九组汇总](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/screen_26b/summary.json)。目录名保留运行开始时的 UTC 日期。

## 独立 HF 参考与正确性边界

独立参考直接加载下载 checkpoint 的 `modeling_ouro.py`，BF16、eager attention、完整四轮，不导入 serving 模型数学实现。为兼容当前 Transformers，只调整 default RoPE 元数据、tied-weight 元数据以及缓存 mask 接口的参数形式；不修改下载文件或模型 forward 公式。

两个模型分别生成乘法、鸭蛋和 Python 去重三个官方模板请求，cap 1024、正常 EOS；每个请求开头 16 步同时用同一个前缀比较 cached 与 uncached HF logits。各模型 48 次检查，top-1 不一致均为 0。这个检查只证明参考缓存的该段前缀相容，不等于整段输出数值一致。

| 模型 | 乘法最终答案 | 鸭蛋最终答案 | 三条思考是否结束 | 与 serving 完整 ID 一致 |
|---|---|---|---|---|
| 1.4B Thinking 独立 HF | 364 错误 | 18 正确 | 是 | 0/3 |
| 2.6B Thinking 独立 HF | 391 正确 | 18 正确 | 是 | 0/3 |

1.4B 的乘法错误也存在于独立 HF，不能把它全归因于树。另一方面，HF 与 serving 的输入 IDs 相同但输出不同，1.4B 三题首个分歧位置为 16/26/15，2.6B 为 385/274/42。这里仍未证明完整数值或数学无损；不能未经固定前缀逐层对照就把全部差异归因于投影或 attention split。

1.4B 首次保存的显示文本隐藏了特殊 `</think>`，后来仅从原 IDs 重建了分段报告，原生成记录没有改写。应查看其 `parsed_outputs.txt` / `parsed_requests.json`，不是把旧误解析的 `reasoning_closed=False` 当作生成失败。

可直接阅读模型的完整内容：

- [1.4B 独立 HF 输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/hf_14b_cached_v2/parsed_outputs.txt)、[参考检查与答案](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/hf_14b_cached_v2/parsed_summary.json)。
- [2.6B 独立 HF 输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/hf_26b_cached/outputs.txt)、[参考检查](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/hf_26b_cached/audit.json)。
- [1.4B 原融合短测输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/screen_14b/fusion_previous_outputs.txt)、[1.4B tile 输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/screen_14b/fusion_tile_outputs.txt)。
- [2.6B 原融合短测输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/screen_26b/fusion_previous_outputs.txt)。同目录均保留 LoopSpec 和 AR 的完整输出。

## 可执行复测

从 `LOOPSPEC` 目录执行，换成实际空闲卡，避开 6 号卡。结果目录必须不存在。下面在模型自己的元数据与几何匹配后读取测得的配置，fresh 同卡 LoopSpec 是必要对照。

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
  -u http_proxy -u https_proxy -u all_proxy \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  .venv/bin/python scripts/benchmark_ouro_thinking.py \
  --model models/Ouro-1.4B-Thinking --gpu 3 \
  --root results/recheck_ouro14_thinking_full_v1 \
  --selected-from results/ouro_thinking_full_20261005_v1/screen_14b \
  --cap 1536 --rounds 2 --context-length 4096 \
  --arms sglang_original,loopspec_original,loopspec_kernels,fusion_previous,fusion_selected
```

2.6B 对应把模型换为 `models/Ouro-2.6B-Thinking`，选择目录换为 `screen_26b`，结果目录使用新的 `recheck_ouro26_thinking_full_v1`。完整重新筛选九组时去掉 `--selected-from` 和 `--arms`；不要使用固定 1.4B 的旧 wrapper 冒充多模型支持。

## 两模型的显式服务配置

[1.4B profile](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/ouro_14b_thinking.json) 与 [2.6B profile](/data/mazy/ECHO_loopspec/LOOPSPEC/configs/ouro_26b_thinking.json) 由新 [服务 launcher](/data/mazy/ECHO_loopspec/LOOPSPEC/scripts/launch_ouro_thinking.py) 实际加载。按模型几何自动选择，不靠目录名称；误把 1.4B profile 用在 2.6B 时会拒绝启动。普通 server CLI 的历史隐式设置不被改写。

```sh
# 只打印完整配置，不查询或初始化 GPU。
.venv/bin/python scripts/launch_ouro_thinking.py \
  --model models/Ouro-1.4B-Thinking --gpu 3 --dry-run

# 前台启动，默认只监听本机；换成实际空闲卡。
.venv/bin/python scripts/launch_ouro_thinking.py \
  --model models/Ouro-2.6B-Thinking --gpu 2 --port 30000
```

只有最后一步才查询实际卡是否空闲；已有作业或未知卡状态会拒绝启动，不抢占或停止别人的进程。子服务环境去掉下载代理并使用本地 checkpoint。`--arm fusion_tile` 可显式试验新预算，不能当作已证明的通用最优。聊天 API 默认 Thinking；要关闭可传 `chat_template_kwargs: {enable_thinking: false}`，或 `reasoning_effort: none`。

这里的关闭是遵循官方模板、不预填 `<think>`，不是硬约束输出中禁止思考。实际鸭蛋请求中，1.4B 在关闭前缀后仍自主生成 `<think>…</think>`；这属于 checkpoint 的生成行为，适配器不隐藏这些内容，也不额外删除 token 来伪装非思考。

## 聊天 API 端到端检查

修正后的实际 SGLang 服务分别使用 GPU 3 / 2，两个 profile 的完整四轮、joined core、CUDA Graph、普通因果宽波前均开启，cap 512、正常 EOS。每个模型验证四个聊天请求及一个原始 IDs 请求：默认和显式开启文本相同，显式 False 与 `reasoning_effort=none` 文本相同，默认聊天与官方原始 IDs 文本相同，`</think>` 保留可见，原始输入 IDs 精确匹配，末 token 正常 EOS。两模型六项 contract 检查全部通过。

该检查只证明协议及所测请求的服务路径相容，不是所有问题的正确率或与独立 HF 的全面数值一致。测试服务由脚本单独创建并在完成后释放，没有留下占卡服务。

[1.4B API 输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/api_14b/outputs.txt)、[检查结果](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/api_14b/checks.json)；[2.6B API 输出](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/api_26b/outputs.txt)、[检查结果](/data/mazy/ECHO_loopspec/LOOPSPEC/results/ouro_thinking_full_20261005_v1/api_26b/checks.json)。原始响应、token IDs、manifest 和日志同目录保存。

本轮选定的 18 个 CPU 回归文件合计 349 passed、1 skipped，覆盖 Thinking 模板/EOS、完整权重与 packed shard、联合图预算、普通因果波前、q1 锚点和各 Raven 架构回归。`git diff --check` 通过；不是宣称运行了整个仓库的全部 GPU 测试。CPU 检查用空 `CUDA_VISIBLE_DEVICES`，实际 GPU 查询和测试均在沙盒外执行。

## 尚未证明的事项

当前路径已经能复用树状态和宽波前，但局部 q1 接受量不等于最终兑现量。Thinking 的祖先存活、首拒位置的可靠连续候选，以及每 token 多出的 core 行仍是后续性能重点。新增限制策略本轮没有给出稳定大幅增益，不应通过缩短目标循环、忽略 EOS、筛掉不匹配输出或删掉失败提示来制造优势。

在相同真实前缀下完整核对 HF 与 serving 的首次 hidden/KV/logits 分歧，仍是证明全面数值正确性的必要后续工作；本报告不把 API 兼容、权重覆盖和短测答题正确等同于已经完成这项证明。
