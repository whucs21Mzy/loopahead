# Future 上下文清理与缓存 q1 根发布修复

## 本轮修复

### 1. Future 缓存按同一上下文表示清理

`EchoQ1TwoTierMemory.committed_tokens` 包含完整提示；流水线 `lane.context` 则是提示末尾 ngram−1 个 token 加全部生成序列。原代码把前者传入按后者建键的 `FutureQ1Logits.prune`，会误删合法未来行。

现在 `commit(context, ..., next_token)`：

1. 先验证传入的整个 retained context 与当前权威历史尾部一致；空、过长、内容不匹配均在修改状态前拒绝。
2. 首次提交确定省略的提示长度，后续提交必须保持该起点不变。不能把所有生成历史滑动截成 n-gram。
3. 用 `context + (next_token,)` 清理 future 行；正确分枝的未消费行保留，已消费或与最终拒绝结果不兼容的行删除。
4. 完整提示历史仍照常保存，draft-only future 行不会被当成已提交 n-gram，也不授予 hidden/KV 复用权限。

默认 future 仍为 off；修复只在该可选缓存启用时执行验证/清理。

### 2. 主树根消费缓存时发布已有 q1 top-k

原 cached-q1 结果组装只给 `lane.q1_topk` 赋值，没发布当前根的分枝 overlay。新增 `_consume_cached_q1_result` 在子 lane 出生前调用现有发布逻辑，覆盖主树根和走同一消费路径的延后 bonus。

- 发布使用根自身上下文；不把它的 top-k 错标成预测子 token 的自身 logits。
- 不做模型 forward、额外 GPU 读回、KV 拷贝或全局历史提交。
- 保持 static/history-only/committed-only 与 overlay delay 消融语义。
- cached 组装发生在周期计数递增后，明确传入完成周期；与普通 endpoint 在递增前的发布时间对齐，不额外晚一轮。
- 已由 early bonus join 发布的同一行不重复插入；后续节点原有的 overlay 继承保持不变。

## 验证

先加入回归，确认修复前失败；修复后相关 CPU 回归合计 **537 passed、2 skipped，7 个 subtest 通过**。

覆盖短／长提示、完整／retained context、连续多次提交、最终拒绝删除、同 n-gram 不同完整前缀、非法提交不改变缓存/历史、起点不可滑动，以及 S/K=(4,1)/(16,2)/(32,8)/(64,16) 的缓存发布和延迟可见性。

长提示问题原有测试只覆盖 full context 与 retained context 相同的短提示，因而没有暴露；本次补了 55/92/101 token 提示等长度。

## 运行时指标口径

- `q1_tree_coverage_cached_root_overlay_publications`：cached 结果消费实际新增的分枝 overlay 行，不是 FINAL token 数。
- `q1_tree_coverage_future_prune_calls`：实际清理次数。
- `q1_tree_coverage_future_preserved_after_prune`：每次清理后剩余行数的累计，可能重复观测同一行；证明合法行可跨提交存活，但不是命中数或最终覆盖率。
- `future_hits/accepted_hits/offpath_hits`：实际候选检索命中。
- FINAL 覆盖仍取连续去重账本，不把上述内部计数当成接受长度或加速。

旧报告中 `staged == pruned` 只反映请求结束前最终都被清理，不能单独证明误删；坐标错误由 CPU 回归确认。修复前的零命中结果也不能直接作为“所有未来输入都没算过”的证据。树完成瞬间的 `bonus_present/missing` 是另一项检查，不等于清理后的缓存命中。

## GPU 验证协议

脚本：`scripts/benchmark_q1_cache_repair.py`，复用严格源码冻结、空闲保护和逐请求 ID 比较的同卡运行框架。

GPU 7 正序、GPU 8 逆序（各自 fresh LoopSpec 首先运行）；不使用 GPU 6。每卡五组：

1. fresh LoopSpec；
2. 修复后的仅 q1 树，future off；
3. 修复后的 future accepted；
4. 修复后的 future all；
5. 修复后的既有 bonus wait-join，future accepted。

主树 16 节点、深度 14、门槛 2、warmup 32，Raven S32/K8，相同 1/4/16 行图。尾桥和短后缀实验关闭。官方聊天模板、正常 EOS，提示 ID 2/3/6，上限 384 token，各一轮。bonus 组仅启用原有额外工作作为生命周期验证，不是新增模型路径；默认未启用。

所有组运行同一个修复后版本，**不是隔离两项修复各自贡献的旧版/新版 A/B**。旧运行只可作历史参考；不能将其 TPS 差当作修复的因果加速证明。

冻结摘要：`d82eb7e73f77e2472b781ddb50dd825b13b6e1267e88cdc96752d7621709fed0`。

结果目录：

- `results/q1_cache_repair_gpu7_20261002_v1`
- `results/q1_cache_repair_gpu8_20261002_v1`

每组保留源码、命令、完整输出文本/IDs、EOS 类型、连续覆盖及修复计数；输出必须与 fresh 同卡 LoopSpec 一致才能通过。本轮为短测，不是全量准确率评估或独立 HF 校验。

## GPU 结果

两卡全部完成，严格源码完整性校验通过。共 30 条请求（6 条 fresh LoopSpec、24 条融合），均正常 EOS；24 条融合输出 ID 全部与各自同卡基线一致。每组三条请求完成长度 88/176/343，decode 分母 604。

|修复后配置|GPU7 tok/s|GPU8 tok/s|总周期|连续确认 ≥3 / 604|q1 总 forward / 目标行|
|---|---:|---:|---:|---:|---:|
|LoopSpec|19.1119|19.1473|706|—|—|
|仅树，future off|19.8595|19.7199|630|92 = 15.23%|55 / 850|
|future accepted|19.8006|19.6864|630|92 = 15.23%|55 / 850|
|future all|19.7539|19.7245|630|92 = 15.23%|55 / 850|
|既有 bonus wait-join|19.4204|19.4239|615|102 = 16.89%|78 / 795|

表中 q1 forward 是额外树/bonus 验证口径，不表示 LoopSpec 没有普通 q1 计算。两卡所有模式的周期与结构计数一致；小幅 TPS 差不构成统计显著性证据。

**结论：两处缓存/发布修复生效且输出一致性通过；本轮未证明新增连续覆盖或吞吐收益。** 缓存正确性修复保留，future 和 bonus 的默认关闭状态不变。仅树的最终确认位置仍为 114、同周期额外提交 76、无提交周期 102；bonus 的 615 周期是既有机制的水平，不能计作这次修复新取得的周期下降。

### 已确认的机制结果

两卡的 future accepted/all 已完成并输出一致：

|模式|staged 行|累计清理后保留行观测|实际 future 命中|新树根 available/missing|树完成时 bonus present/missing|
|---|---:|---:|---:|---:|---:|
|accepted|165|710|0|0 / 55|0 / 55|
|all|673（含 508 个 offpath 行）|2859|0|0 / 55|0 / 55|

每组均有 604 次最终提交清理。生命周期已修复，合法行能跨提交存活；但所查询的新根没有同完整上下文的已存行。不能把保留观测数理解成 710/2859 个额外草稿，也不能把修复当作生成了未计算的 bonus logits。

仅树和两种 future 组都实际发布 54 条 cached 根 overlay。相对于此前历史记录，q1 调用/目标行从 54/834 变为 55/850，最终连续覆盖与周期未变。修复本身不执行模型 forward，但提前公开 logits 可以改变后续候选及发射决策，因此不能承诺总模型调用数完全不变。

bonus 组每卡仍为 31 次发射、29 次消费、2 次取消；183 条 accepted future 行有 832 次清理后保留观测，实际 future 命中仍为 0。主树 cached 消费实际发布 47 行，early bonus 的既有发布路径保持不变。保留数量与命中数量分离后，可确认：这些提示的新根没有匹配到已保存的完整上下文 q1 行，而不是所有已存行都在首次提交时误删。

## 交付与边界

- 未调整树预算、门槛、最终验证或角色 KV 授权；修复不依赖固定 Raven 循环级数。
- 模型验证为 Raven 短测；不同 S/K 的 CPU 回归不等于完成了 Ouro GPU 测评。
- 输出 ID 一致不代表数学答案全部正确，也不是独立 HF 校验。
- 结果、源码与完整输出保存在上述两目录，未覆盖旧实验。
