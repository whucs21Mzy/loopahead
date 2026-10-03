# 在正确 Raven 上复用旧快速组件

只使用 GPU8；不使用疑似算术不稳定的 GPU6。保留 Huginn 四重 norm、
Q/K bias、checkpoint FP32 RoPE、coda 两次 ln_f 和 S32 完整目标。
旧错误结构的约120 tok/s不能直接作为本轮正确模型的性能基线，
但其调度与缓存组件并不因此全部失效。

## 组件核对及修改

已经复用：16节点/深度14/门槛2的q1树、主链优先（备选预留2）、
branch-local q1 top4 更新、完整缓存链同阶段出生、因果宽普通波前、
普通批次 final 批量提交。没有重启昂贵的独立 TARGET_VERIFY 块路径。
宽波前容量64；q1深度 K4、q2深度16不是减少最终 S32 目标轮数。

这次重新接入旧的普通 K 步合图。此前 executor 禁止它与因果宽波前组合。
现在捕获带因果角色元数据的图，request 只在因果模式匹配、宽度已捕获时
分派到它；未激活宽波前或未捕获宽度仍回退原图。每个内部 core 角色
仍独立检查绝对位置、父级 KV、分配和写入自己的 KV，并按原顺序执行。

可选 hidden carry 只取消中间 hidden/injected 的重复 bank 搬运，
没有跳过角色 KV 映射或注意力 preamble，没有跨 q1/q2/final 读出边界。
K取模型调度的步长，不写死4；单元测试覆盖不同K和回退路径。
两项均默认关闭；树图仍独立 scratch，K图在普通流执行，不建立新私有流。
普通宽波前显式开启carry，其它已有patch/private因果图保留原本不carry的
默认，避免仅开启普通图组件就改变其它原型的中间bank行为。

## 正确性诊断

`results/raven_reuse_causal_k4_probe_gpu8_20261002/fusion/online16/server.log`
四次诊断分别为宽12/19/12/19，K4、carry开启，每次20条跨阶段累计的
虚拟父映射行。每个core阶段的hidden误差均0，最终hidden和所有新写KV
最大误差均0。诊断按相同输入、物理KV位置及ring状态重放原图，再恢复
输入重放合图；没有用第二套CPU分配改变比较对象。这里是所测批次的
逐位一致性证据，不是所有上下文的一般证明。

两个提示（直接乘法和购物算数）各两轮128token，合图+carry的四个
完整输出均与之前同GPU8、相同数值目标的原生SGLang参考一致，两轮重复
一致。诊断启用时的吞吐不可用作性能结论。最终CPU全套373 passed、
42 skipped、32 subtests passed；包含carry隔离/宽度回退测试的文件7项全部通过。

## 关闭诊断后的独立计时

同GPU8、同正确S32目标、K4/q2D16、128token、两个提示各两轮。
三种融合配置均重新启动服务、重新计时；只有原生输出ID参考复用。
全部12条候选输出与参考一致，两轮重复一致。

| 配置 | 汇总decode tok/s | 平均周期/请求 | 普通core图发射总数 | 普通core计算行总数 |
|---|---:|---:|---:|---:|
| 原宽波前、无K合图 | 24.226 | 177 | 2,832 | 31,664 |
| 4步合图 | 23.024 | 177 | 708 | 31,664 |
| 4步合图＋hidden直传 | 23.544 | 177 | 708 | 31,664 |

合图内部仍有4次完整core forward：708次replay不等于只算708个模型批次。
树调用84次、缓存复用440行、出生宽度及周期都完全不变。发射减少75%，
但两轮短测没有显示整体收益，因此保留功能做后续研究，不改默认最佳配置。
第二轮购物分别15.548/15.404/15.514 tok/s，差别很小；第一轮差异较大，
不能把汇总的3%～5%下降当成稳定显著结论，也不能称该组件已成功提速。

报告：`results/raven_reused_components_gpu8_20261002/scan.json`。
每种配置的完整输出在各自 `fusion/online16/requests.json`。

## 数值与工作负载限定

固定 `LOOPSPEC_RAVEN_POSITION_SEED=0` 和attention单split，是排除随机
初态/批次差异的诊断目标，不是发布版global RNG轨迹的复现。所有模式
共用SGLang确定性+small invariant GEMM；它不等同于默认cuBLAS轨迹。
按ignore_eos强制长度；原生参考也会继续重复某些文本，不能把强制生成的
重复token吞吐作为答题质量改善，或把与原生输出一致当成任务正确率证明。

## 复现短测

```sh
env -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
    -u http_proxy -u https_proxy -u all_proxy CUDA_VISIBLE_DEVICES=8 \
    .venv/bin/python scripts/scan_raven_reused_components.py \
    --reference results/raven_correct_best128_gpu8_20261002 \
    --output results/reused_components_new
```

单项原始配置：`LOOPSPEC_RAVEN_ORDINARY_CORE_K=1`、
`LOOPSPEC_RAVEN_ORDINARY_K_CARRY=1`、
`LOOPSPEC_RAVEN_ORDINARY_K_MAX_WIDTH=64`。诊断另加
`LOOPSPEC_RAVEN_ORDINARY_K_PROBE=1`、`..._PROBE_STRICT=1`、
`..._PROBE_CAUSAL=1`、`..._PROBE_MIN_WIDTH=8`；性能测试必须关闭probe。

## 512-token 同卡三模式重测

`results/raven_reused_best512_gpu8_20261002/comparison.json`。
两个提示各两轮，12个请求全长成功，8个跨模式对照和模式内重复全部
输出ID一致。三组都重新计时，不复用之前的速度。仍为相同诊断数值
目标，不是全量任务质量benchmark。

| 方法 | 乘法题 tok/s；周期 | 购物题 tok/s；周期 | 两题汇总 tok/s；平均周期 |
|---|---:|---:|---:|
| 原生 SGLang + 修正Raven适配 | 6.267；— | 6.228；— | 6.248；— |
| LoopSpec | 36.606；534 | 21.641；893 | 27.201；713.5 |
| 融合普通宽波前/完整缓存链 | 85.871；112 | 21.191；769 | 33.993；440.5 |

融合相对LoopSpec汇总约1.25倍、平均周期减少38.3%；乘法题约2.35倍、
周期减少79.0%。购物题周期减少13.9%，却慢约2.1%：收益不能泛化到
所有提示。没有恢复旧结构的120 tok/s，不把85.9当作两题整体速度。

每轮乘法题普通core行16,864→15,584，普通core模型批次
534×4→112×4，因此实际平均普通批宽约7.9→34.8。这是缓存整链出生
与同阶段因果批次的权重摊销收益，不是少验证了目标循环。
但普通core行不含树：融合还做59×16×4=3,776个树core行，不能宣称
总目标计算行减少。购物题每轮130次树、平均接受392/130≈3.02节点，
且还有普通core行31,064→31,884，说明低收益树仍在消耗额外计算。

融合每轮实际有序提交64/128/256/512 token时，乘法题周期为
47/56/75/112，购物题179/298/464/769。乘法题后半段持续用宽普通批次
推进并提交，不是只在启动阶段省周期。每次请求自动机重新初始化；
两轮不是跨请求自动机持久学习。

下一步应按**最终可接续链长、预计省掉的普通core批次与额外树计算**
控制低收益树，而不只看q1最终命中率或graph replay数量。

512-token 原始输出：各模式目录下的`requests.json`，包含可读text、
完整output_ids和逐请求metrics。

## 合图＋carry 的512-token复验

`results/raven_reused_carry512_gpu8_20261002/worker_comparison.json`。
四个512-token输出均与刚完成的原生参考一致，模式内重复也一致。
汇总34.070 tok/s、平均440.5周期，与无合图控制33.993 tok/s、440.5周期
基本相同（约0.23%观察差异，不构成稳定提速证据）。普通core图发射
总数7,048→1,762，普通core计算行保持94,936，不减少内部模型迭代数。
因此该安全组件保留为可选原型，不替换默认较优的普通宽波前配置。
本轮所有测试服务已退出，端口48948已释放。
