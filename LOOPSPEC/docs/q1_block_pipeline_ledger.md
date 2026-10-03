# 逐块关键路径账本

设置 `LOOPSPEC_Q1_BLOCK_LEDGER_DIR` 为一个输出目录，即可对启用 `--echo-q1-block-consume` 的每个请求生成一个 `q1_block_ledger_*.json`。不设置时不建立账本，也不写文件。账本会保存提示和输出的短摘要，不保存完整提示；它会保存每个候选块的短 token 序列与最终修正 token。

```sh
cd /data/mazy/ECHO_loopspec/LOOPSPEC
export LOOPSPEC_Q1_BLOCK_LEDGER_DIR="$PWD/results/my_block_run/ledgers"
# 这里运行原有的 LoopSpec/ECHO benchmark 或服务请求。
./.venv/bin/python scripts/summarize_block_ledger.py \
  --min-output-tokens 128 "$LOOPSPEC_Q1_BLOCK_LEDGER_DIR"
```

一条 `blocks[]` 记录由单个 q1 候选块的 branch ID 串起，包含：树路径形成的周期与宽度、父级最终是否选择该 q1 分支、块是否发射及何时发射、被普通波前暂停的 lane 数、q2 后缀/q3/q4 的 GPU 时间线、普通 role 的 GPU 窗口、普通决策读回与提交处的 CPU 等待、最终首次拒绝位置、修正/bonus token、实际提交的 token 数、bonus 晋升及后继 lane 的 stage。父级选中别的分支或请求提前结束时，已发射但未提交的块会记录 `discarded` 和同步回收所用的时间。只有一节点的树路径记为 `skipped_singleton`；被长度或收益门控挡住的块分别记为 `skipped_short`、`skipped_gate`。

时间字段均为毫秒。`block_stage_gpu_sum_ms` 是三个阶段 GPU 时长之和，`block_active_ms` 是这些阶段时间区间的并集（阶段并行时两者不同）。普通 role 窗口的起止以块 q2 开始为零点，因此可以是负数。`overlap_with_recorded_roles_ms` 和 `uncovered_vs_recorded_roles_ms` 只相对**已记录的普通 role 窗口**计算，不能直接解释为因果关键路径收益；同时检查 `host_wait_ms`、`final_decision_ms`、丢弃等待和同提示 A/B 的流水线周期、tok/s。`final_decision_ms` 包括 q4 结果读回及 KV 提交；`verification_breakdown_ms` 再将 finite 检查、argmax 读回和 KV 提交拆开。`first_rejected_offset` 以块根为 0，`null` 表示整块接受。`committed_after_parent` 不包括在调用块验证前已提交的父级 token。

服务启动时的短 warmup 请求也可能生成空账本；汇总时可用 `--min-output-tokens` 排除。账本是诊断工具：它复用原有 CUDA 计时事件，但仍增加事件读数、Python 记录和请求结束后的 JSON 写入。正式速度 A/B 必须关闭该环境变量；不要将开关两组的 tok/s 直接比较。若文件没有生成，先查服务日志中的 `q1 block pipeline ledger saved to` 或输出目录权限。逐块记录不能凭自身证明“省了几个周期”；这需要与相同提示、相同输出的无块/原生波前配对比较。

## 首次实卡验证

GPU 7 上的 mixed 三提示 × 1024-token 同配置配对运行，账本开／关的输出 ID 为 3/3 完全一致，流水线周期均为 2137。账本记录 254 条 q1 树路径、153 次块发射、133 次整块接受和 20 次部分接受；131 次接续了 bonus lane，21 次从新的 stage 0 lane 接续，另有一次请求恰好结束。三个块阶段的逐块平均 GPU 时间约为 q2 7.00 ms、q3 9.25 ms、q4 7.01 ms；相对已记录 role 窗口的未覆盖时间线代理平均 13.43 ms，提交点 CPU 等待平均 7.45 ms。诊断开启时出现一次约 40 ms 的终验收尾部异常，不能据此直接推断稳定瓶颈。

记录位于 `results/block_ledger_smoke_gpu7_20260928/`，配对组位于 `results/block_ledger_control_gpu7_20260928/`。随后 512-token 短测在 `results/block_ledger_breakdown_gpu7_20260928/` 验证了 finite 检查、argmax 读回与 KV 提交的细分记录。上述速度数字受诊断本身影响，不用于评价优化收益。
