# 共享 core 的 K 步合图与连续非根覆盖

## 目标与对照

承接 `joint_q1_core_20261002.md` 的最佳 Raven 配置：S32/K8、树8/depth6、gate2、warmup32、q1更新、coverage候选策略、普通因果宽波前；正常EOS，禁止跳过final验证。上一轮相对LoopSpec约1.125×，但树覆盖的大量调用只包含根，连续非根提交仍不足。

本轮分开检验：

1. 保持候选与周期不变，将共享core的K次metadata上传/graph replay合成一次，减少重复hidden/injected搬运。
2. 重排树深度/分枝预算及准入，检验更多最终非根提交能否抵消额外节点计算。只增大局部接受长度、树调用数或候选数量不算成功。

## K 图实现边界

`sglang_recurrent/loopspec/joint_core_k.py`：独立图输入/输出、attention scratch；K个角色metadata及各自树KV槽一次pinned上传。普通状态只在首步gather、末步scatter，中间hidden保留在共享批次中。

每步依然调用真正的recurrent模型，分别分配普通KV、生成因果映射和树的祖先索引。不会合并不同角色的KV、修改输入位置、跨过readout或提前发布q1；完成真实K步后仍执行原来的q1 post、q2/final与有序提交。

`LOOPSPEC_RAVEN_JOINT_Q1_K=1`启用，默认0；`..._K_CAPTURE=1`为配对控制组捕获同样的图；`..._K_CHECK=1`为非计时诊断。K从模型步长读取。默认捕获普通宽度≤8，未覆盖宽度退回逐步共享core，而不是padding或改变行数。

新增`ordinary_core_model_batches`区分模型调用与graph replay；K合图只减少后者。`joint_core_k_cycles`和`joint_core_graph_launches`显示实际执行覆盖，不能把8步合一图记作减少7次模型计算。

逐角色上下文/位置、destination行与物理KV别名检查先于replay；每级拥有自己的KV。诊断以同输入、同物理append槽对比原逐步共享core和新K图，恢复mapping/state/allocation cursor后才重放，逐层核对所有K步写入KV及最终hidden。诊断同步不纳入吞吐。

## 测试入口

`scripts/benchmark_joint_core_k.py`：每次启动包含fresh同卡LoopSpec，按轮次/提示核对完整输出ID，保存实际文本与正常EOS/截断标记；源码冻结归档，逐臂检查digest。使用非6空闲GPU，不终止其他负载。

- `joint_previous`：前轮最佳、匹配K捕获但不使用。
- `joint_k`：只合并树/普通共享K段。
- `joint_all_k`：上述基础上，无树周期也启用已有ordinary K carry图。
- `joint_k_check`：与逐步共享core比较hidden/KV，不进入性能统计。
- 树形/准入名字显式记录对应因素，均保持官方聊天、正常EOS、S/K和final规则不变。

CPU全量回归覆盖不同K、metadata对齐、位置变化/角色alias拒绝、K次模型计算与一次replay计数分离。新增后缀测试初次因测试用automaton替身缺少build方法失败，修正替身后全量通过。最终计数见文末；CPU通过不等于已证明数值或吞吐收益。

## 最长可用后缀候选（单独消融）

`LOOPSPEC_Q1_TREE_SUFFIX_LONGEST=1`：q1的已提交context行更新原有单token后缀的同时，也更新长度2..ngram−1的有界后缀索引；查询顺序仍为future/本分枝精确行/已提交精确行，缺失后再优先最长已知后缀，最后退至配置的最短后缀。相同key重复写不增加支持，最长已知key支持不足时不通过更短key绕过。总后缀key数仍受原LRU容量约束。

这是q1 logits的**近似草稿候选来源**，不是目标context的精确logits，更不是可复用的hidden/KV。仍由实际树q1和普通q2/final计算验证。默认off；与已有`SUFFIX_LOCAL`分枝局部近似回退分别消融。新增5个CPU测试覆盖较长后缀优先、精确/延迟overlay优先级、冲突支持、容量、ngram-only不凭空创建logits。

## GPU验证阶段

- 首次K图诊断：`results/joint_core_k_check_gpu7_20261002_v1`。鸭蛋题cap96/正常EOS88token，与fresh LoopSpec完整ID一致；首棵树的整个K区间hidden及所有层、所有角色写入KV最大差异0。24次共享树调用中22次使用K合图，余下宽度回退原逐步共享路径；192个真实core迭代变成38次共享graph replay。此臂含诊断同步，不算吞吐结果。
- 筛选目录：`results/joint_core_k_screen_gpu7_20261002_v1`（core及longest）、`results/joint_core_k_screen_gpu8_20261002_v1`（树预算/分枝，反序）、`results/joint_core_k_screen_gpu0_20261002_v1`（深链、局部分枝来源、warmup及门槛）。仅使用当时空闲的0/7/8卡，没有使用6卡或终止其他负载。
- 每卡fresh LoopSpec、提示2/3/6、cap384、正常EOS；筛选仅一轮。最终选择仍需更广提示的同卡确认，不把参数筛选最优值当成普遍加速比。

### 首轮筛选结果

三卡17个臂均完成，51次请求均正常EOS；42次融合请求的完整ID与fresh LoopSpec一致。下面同卡对照，三题周期/非根提交都是总数，token分母604。

| GPU | 配置 | tok/s | 周期 | 最终非根覆盖/额外批量提交 | 主树调用/图行 |
|---|---|---:|---:|---:|---:|
| 7 | LoopSpec | 19.173 | 706 | 0 | 0/0 |
| 7 | 前版共享core | 21.852 | 573 | 133 | 193/1537 |
| 7 | 只将共享段K合图 | 21.912 | 573 | 133 | 193/1537 |
| 7 | 共享段及普通段K合图 | 22.327 | 573 | 133 | 193/1537 |
| 7 | 上项+最长后缀 | 22.556 | 568 | 138 | 190/1513 |
| 8 | LoopSpec | 19.170 | 706 | 0 | 0/0 |
| 8 | 前版共享core | 21.757 | 573 | 133 | 193/1537 |
| 8 | 全K合图，8d6 | 22.189 | 573 | 133 | 193/1537 |
| 8 | 12d4/reserve6 | 21.771 | 577 | 129 | 193/2289 |
| 8 | 12d8/reserve4 | 22.147 | 567 | 139 | 187/2225 |
| 8 | 8d4/reserve4 | 21.818 | 583 | 123 | 194/1541 |
| 0 | LoopSpec | 19.195 | 706 | 0 | 0/0 |
| 0 | 全K合图，8d6 | 22.162 | 573 | 133 | 193/1537 |
| 0 | 8d8/reserve1 | 22.001 | 577 | 129 | 194/1545 |
| 0 | 局部分枝短后缀 | 21.996 | 576 | 130 | 191/1521 |
| 0 | warmup8 | 22.155 | 571 | 135 | 200/1585 |
| 0 | gate1.5 | 22.279 | 571 | 135 | 205/1633 |

原共享core和全K合图计算4576个普通core模型批次、保持相同候选及573周期；全K将普通/共享graph replay由4576减至663。吞吐同卡约+2.0%..2.2%，不是8倍提速，也没有减少K次模型计算。单独共享段K合图约+0.28%，小幅差异不能作为显著性结论。

最长后缀比全K控制多5个最终非根提交，少3次树调用。局部接受输入365/193=1.89→372/190=1.96；实际物理覆盖292→293，q1与final命中264→266。不过连续确认段≥3的token数185→181，不能声称所有连续性指标都改善。较大的12d8多6个非根提交，但图行增加约45%，吞吐不比8d6好，故不能只按周期选赢家。

### GEMM列tile微测（未接入）

空闲GPU1运行64个形状/列tile对照，真实Huginn四类投影尺寸、行数1/4/8/12/16/20/24/32、列tile64和256，K累积顺序保持64。所有输出与当前128列tile及singleton逐位一致，但adapter/down多数更慢，仅gate/up的部分行数有数个百分点改进，不全局替换。原始数据`results/joint_core_columns_gpu1_20261002_v1.json`；脚本`/tmp/echo_joint_columns_probe.py`，不是端到端吞吐证据。

## 二轮与公平性控制

`scripts/benchmark_joint_core_k_refine.py`另加`loopspec_k`（LoopSpec也开启普通K carry）。原始LoopSpec仍为第一参考；优化LoopSpec先与它核对ID，后续融合再与相同目标ID比较，不能用只有融合享受的通用算子/调度改进夸大算法加速比。

可选`LOOPSPEC_Q1_TREE_SUFFIX_MIX=1`要求longest索引：保留最长后缀top1，将其它有支持的短后缀top1作为备选，再填该行剩余top-k，去重并限制原宽度。只修改近似draft行，精确context/可见overlay优先级不变，不写入全局精确cache或授权KV。增加两项CPU测试。后续用mix、较低门槛、最小提案长度2、12d8分别对照longest。

二轮短筛完成于`results/joint_core_k_refine_gpu7_20261002_v1`、`results/joint_core_k_refine_gpu1_20261002_v1`。另在GPU0对8条提示、两轮、原始及K优化LoopSpec/前版/longest进行扩样：`results/joint_core_k_confirm_gpu0_20261002_v1`，四臂均完成。

GPU8的二轮启动前检测到其它compute process占用约12 GiB，空闲保护拒绝启动，未运行任何臂、未终止他人负载；该分组迁至已空闲GPU1，目录`results/joint_core_k_refine_gpu1_20261002_v1`，失败目录保留。

追加GPU单测：`tests/test_joint_core.py`和`tests/test_joint_core_k.py`共52项通过，覆盖4/8/12节点宽度、普通行1/3/8、前缀0/3/67的兄弟/普通行隔离以及K生命周期边界。后续增加一项纯CPU指标回归，最终CPU全量795 passed、69 skipped、32 subtests；GPU52项不包含这项事后新增的CPU指标测试。

### 二轮短筛结果

仍为提示2/3/6、cap384、正常EOS、每臂一轮；每臂604 decode tokens。所有输出ID匹配同卡fresh LoopSpec，源码完整性检查通过。小于1%的差异不作显著性结论。

| GPU | 配置 | tok/s | 周期 |
|---|---|---:|---:|
| 7 | LoopSpec | 19.144 | 706 |
| 7 | LoopSpec + ordinary K | 19.152 | 706 |
| 7 | 前版共享core | 21.758 | 573 |
| 7 | 全K合图 | 22.273 | 573 |
| 7 | 全K + 最长后缀 | 22.537 | 568 |
| 7 | 上项 + 短后缀top1混合 | 22.352 | 568 |
| 1 | LoopSpec | 19.277 | 706 |
| 1 | LoopSpec + ordinary K | 19.266 | 706 |
| 1 | 全K + 最长后缀 | 22.513 | 568 |
| 1 | 上项，gate1.5 | 22.670 | 566 |
| 1 | 上项，logit-only最短提案2 | 22.469 | 567 |
| 1 | 上项，12d8/reserve4 | 22.587 | 562 |

短筛可见gate1.5和12d8略减周期，但收益不足以跳过扩样直接替换配置；后缀混合没有减少周期。暂保留8节点/depth6/reserve2/gate2/logit-only最短提案3，mix关闭。

### 八提示、两轮确认

同一GPU0，官方聊天模板，正常EOS；提示0..7，每条两轮，共64次请求（每臂16次）。completion长度19..371，全部在384上限前正常停止；每臂3070 decode tokens。吞吐为总decode tokens/总decode seconds，不是各请求tok/s算术平均；周期和提交数为每臂16请求之和。

| 配置 | tok/s | 周期 | 批量额外提交的非根token |
|---|---:|---:|---:|
| LoopSpec | 18.369 | 3680 | 0 |
| LoopSpec + ordinary K | 18.390 | 3680 | 0 |
| 前版共享core | 20.564 | 3112 | 568 |
| 全K合图 + 最长后缀 | 20.788 | 3068 | 612 |

- 比前版吞吐+1.09%，周期−1.41%，最终非根提交+7.75%；不是三提示筛选里的+3.6%可无条件外推。
- 比K优化LoopSpec吞吐1.130×，周期−16.63%。仅8个独立提示、两轮重复，不是全量benchmark或显著性证明，尚未达到用户期望的n倍加速。
- 同卡两轮，所有48次非原始LoopSpec请求的完整输出ID都一致，8题周期也逐轮一致。本轮证明对服务目标的输出一致性，不替代独立HF正确性或答题准确率评估。
- 8题单轮周期，前版→新配置：25→25、195→187、87→87、150→150、57→57、351→344、336→331、355→353；没有任何一题周期回退，4题改善、4题持平。

关键账本：

| 指标（16请求总和） | 前版 | 新配置 |
|---|---:|---:|
| 多token提交事件 | 352 | 352 |
| 这些事件内提交token（含各事件首token） | 920 | 964 |
| 这些事件的额外token | 568 | 612 |
| 无提交周期 | 610 | 610 |
| 主树调用 | 948 | 936 |
| 局部q1接受输入节点 | 1714 | 1766 |
| 最终覆盖节点 | 1336 | 1376 |
| 最终覆盖非根节点 | 568 | 612 |
| 覆盖位置的q1预测与final一致 | 1178/1336 | 1216/1376 |
| 连续确认段≥3的token | 740 | 768 |
| 普通/共享core图发射 | 24800 | 3388 |
| 普通/共享core模型迭代批次 | 24800 | 24416 |
| 普通波前recurrent行（不额外包含树行） | 112016 | 112304 |

多提交44个非根token、少44周期，与账本闭合；不是把树根或暂时q1命中重复计作新提交。多token事件个数未变，改进来自已有事件平均组长920/352=2.61→964/352=2.74。覆盖q1命中率88.17%→88.37%几乎不变；局部接受长度1.81→1.89仍低，51%的树只有一个局部接受输入（478/936），不能将接近90%的**条件**命中率当成对所有未来token的提前确定。

K合图显著减少graph replay（−86.34%），但保留模型迭代，实际普通core行数反而+0.26%；这解释了为何图发射数大降、吞吐只小幅改善。无提交周期610完全不变，说明当前优化没有解决等待缺口。新配置实际采用普通因果宽波前、有序final批量提交，旧独立TARGET_VERIFY块任务`q1_block_calls=0`；不能描述成已把那套独立块验证流水线提速。

### 原生K路径核验与指标修正

原有`stats()`将`ordinary_core_graph_launches/fused_cycles`放在q1-tree条件内，因此上述历史LoopSpec JSON缺失这两个字段、汇总器显示0；这表示**指标未导出**，不是原生路径没有执行。没有回写或编造历史数据。

额外非计时GPU7诊断`results/joint_core_k_native_check_gpu7_20261002_v1`：native K probe日志证实width1/K8/carry路径实际执行；8步每步hidden误差均0，逐层KV最大误差0，最终完整输出ID匹配。该诊断吞吐不纳入性能结论。GPU2的前一次诊断在baseline后被另一CUDA进程占用保护中止，保留`results/joint_core_k_native_check_gpu2_20261002_v1`，不计作完整结果。

所有计时任务结束后，修正`stats()`无条件导出ordinary三项工作计数，并补齐可选ordinary patch K图的真实模型迭代计数。追加CPU回归验证不开树的原生LoopSpec也能导出计数；这些仅为统计修正，不修改上表实验记录，也不改变本轮计时臂的生成计算。

## 当前复现配置与下一步

推荐实验臂`joint_k_longest`（不是全局改默认）。运行入口会写入完整环境、参数、源码归档及逐请求输出：

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    .venv/bin/python scripts/benchmark_joint_core_k_refine.py \
    --root results/joint_core_k_confirm_next --gpu 8 \
    --arms joint_previous,joint_all_k,joint_k_longest \
    --cap 384 --ids 0,1,2,3,4,5,6,7 --rounds 2 --require-idle-before-arm
```

必须使用新的结果目录；示例GPU8仅在空闲时使用，不使用6。入口自动附加原始和K优化LoopSpec；复现完整配置见已完成实验`manifest.json`，不能只设一个K开关就认为已包含因果宽波前、候选覆盖等设置。

扩样计时源码strict digest：`39c0fa913efa6aeabf9a8137e678c9142475979b9f750853998c049d1bfc3004`；归档`results/joint_core_k_confirm_gpu0_20261002_v1/source.tar.gz`，sha256 `848557d3d36f0566eb1f96ddd20de3f16f14050488bdc3c1a67f3bb2c80a5fb0`。计时结束后的纯指标修正已注明，不混同为该归档版本。全部测试进程已退出，0/1/7卡检查为空闲；没有终止其他进程。

下一优先项不是继续机械加深树：应按普通批次行数动态利用GEMM tile剩余容量，控制低效树节点成本；同时定位610个不提交周期的真实父final/KV缺口，将完整上下文尾根q1的新增工作并入已有批次，目标是增加**新的**连续提交事件。动态tile预算与该尾根方案本轮未实现、没有声称收益。
