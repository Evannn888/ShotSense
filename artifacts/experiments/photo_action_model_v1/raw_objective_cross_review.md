# RAW objective 独立跨代理复核

确认负结果：**保留 control，不推广 candidate**。本次只读数值、权重、清单和文件 SHA；没有训练、模型 forward、图像/Catalog/网络或旧全数据 cache verifier。

六臂验证预测重新计算通过，三种子 mean P2 **0.052463306 → 0.052630980**，即 **0.3196% 退步**。只有 **1/3** 个种子改善。

| Seed | Control P2 | Candidate P2 | 结果 |
|---|---:|---:|---|
|42|0.052958301|0.052828227|改善|
|43|0.052062552|0.052686363|退步|
|44|0.052369065|0.052378351|退步|

| 字段 | Control mean MAE | Candidate mean MAE | 相对变化 |
|---|---:|---:|---:|
|Exposure|0.277121|0.281733|+1.6641%|
|Contrast|5.764104|5.789330|+0.4376%|
|Saturation|2.720598|2.839441|+4.3683%|
|Temperature|611.439194|707.614833|+15.7294%|
|Tint|7.959956|8.065140|+1.3214%|
|HighlightRecovery|7.028643|7.004532|-0.3430%|

四项冻结门槛：2/3 种子改善 **fail**；平均至少改善 5% **fail**；两个主字段各自退步不超过 2% **pass**；paired photo-group bootstrap 正下界 **fail**。按原 10000 draws / seed20261002 / 495 个验证组独立重算，float32 区间 [-2.028915%, +1.418416%] 与冻结报告完全一致；float64 区间 [-2.028950%, +1.418380%] 同样跨零。未改变阈值或舍弃不利种子。

各种子 paired initial.pt 文件及状态摘要相同；共同训练轮次的 batch 顺序均逐轮重新生成并匹配。42 控制/候选分别跑 23/22 轮，43、44 各 23 轮，未把早停后的不存在轮次称为已比较。配对配置只有 auxiliary_weight 2.0→0.25 不同；checkpoint 最佳轮次和 patience 按固定规则复核。保存权重的 789894 参数架构、状态 SHA、train-only physical mean/scale 与原 metadata 一致。未重新跑 checkpoint forward，已存在 exact replay receipt 保留为历史证据。

76 个最终冻结 RAW 实验文件在审查前后均与 FINAL_ARTIFACT_MANIFEST 完全一致，13 个初始输入/代码 hash 也全部保全。早 completion receipt 仅 training.log 因末尾 stdout 追加不一致，最终 post-process manifest 全匹配；保留的初次 verifier float64 容差失败也已解释，不影响负结果。共 **107 checks / 0 failures**。

验证集已被反复用于开发且分组仍不完整；本结论只针对这轮 legacy RAW 参数目标，不代表成片质量、全量重训复现或独立泛化验收。详细六臂 P2、六字段 MAE、hash 与检查项见同名 JSON。
