# 调色与光影：证据、数据与验收审计

研究日期：2026-10-18。范围：只读检查当前代码、保存的实验和本地数据；在内存中重跑两张已知失败图。未修改算法、模型、Catalog、标签、划分、原照片或旧实验结果，未跑全测试、参数搜索或训练。以下“建议门槛”属于下一轮可执行协议，尚未执行、尚未通过。

## 1. 最重要的发现

1. **307 / 1 新增全黑像素已经能定位到 WB 色度校正的 8 位量化阶段。** 两图所有失败位置原值都是 `[1,0,0]`。浮点色度校正保留加权的编码 sRGB 亮度，却把能量分散到三个都小于半个色阶的通道；舍入后成为 `[0,0,0]`。暗部提升之前已经发生，PNG 导出并非本次定位到的起因。
2. **这不是两张照片整幅变黑。** `indoor-1` 为 307 / 844,800 个位置（约 0.0363%），`people-5` 为 1 / 614,400（约 0.000163%），且原值仅一个红通道色阶。它违反已声明的严格端点契约；单凭这个数量不能声称出现明显可见的大面积暗部损坏。
3. **现有素材够开始受约束的调色、光影开发，不缺一个必须先大规模采购的数据集。** 100 张 Expert C 原 TIFF 和派生目标仍在本地，99 对可供开发视图比较；但它们不是手机 JPEG 的独立审美验收，也还不是原生精确像素监督。
4. **下一轮成功标准应是用户更偏好、明显改坏更少、光线意图保留。** 过去 LOL 曲线候选 PSNR 提高仍被视觉拒绝，说明单个配对分数或单元测试数不足以决定升级。

## 2. 307 / 1 问题：已证实的链路与边界

### 2.1 原始失败契约

[旧交接报告第 7–11 行](/data/Project/ShotSense/artifacts/experiments/quality_stage_v2/REPORT.zh-CN.md:7)明确保留“102 测试通过，但最后 50 图端点审计失败”的状态。实际脚本 [verify_outputs.py:11](/data/Project/ShotSense/artifacts/experiments/quality_stage_v2/verify_outputs.py:11)检查：

```text
new_black = all(output RGB == 0) AND NOT all(source RGB == 0)
new_full  = any(output RGB == 255) AND NOT any(source RGB == 255)
要求每张均为 0；总数为 50。
```

这里的 `new_full` 是“新增出现任一满值通道的像素位置”，不是逐通道新增满值计数。例如源像素已经有 R=255，输出新增 G=255 不会被这个位置指标计入。后续建议同时保留原合约和逐通道补充统计，不能把两者混写。

### 2.2 本次实际只读诊断

新增结果文件，不覆盖旧记录：

- [endpoint_readonly_audit.json](/data/Project/ShotSense/artifacts/research/color_lighting_2026-10-18/endpoint_readonly_audit.json)：重新解码保存的全部 50 对 PNG，记录尺寸、源／旧输出 SHA256、端点数和失败位置的原颜色。
- [two_failure_stage_diagnosis.json](/data/Project/ShotSense/artifacts/research/color_lighting_2026-10-18/two_failure_stage_diagnosis.json)：两图用现有 CPU DeepWB 模型、保存的场景证据内存重跑，拆出 WB base 与 shadow final，检查量化前后及旧文件完整性。
- [diagnose_saved_endpoints.py](/data/Project/ShotSense/artifacts/research/color_lighting_2026-10-18/diagnose_saved_endpoints.py)：两图阶段诊断的复现脚本。从项目根运行 `venv/bin/python artifacts/research/color_lighting_2026-10-18/diagnose_saved_endpoints.py`，只向本次研究目录写 JSON。

| 检查项 | indoor-1 | people-5 |
|---|---:|---:|
| 保存源尺寸 | 960×880 | 640×960 |
| 保存 final 相对 source 新增全黑 | 307 | 1 |
| 失败位置原 RGB | 全部 `[1,0,0]` | 全部 `[1,0,0]` |
| 本次 WB base 相对 source 新增全黑 | 307 | 1 |
| 本次 shadow final 相对 WB base 新增全黑 | 0 | 0 |
| 本次 final 相对 source 新增满值位置 | 0 | 0 |
| 本次 final 与旧 final 像素一致性 | 完全相同 | 21 个位置最多差 1 码 |
| 原 source／旧 final 文件哈希 | 未变 | 未变 |

保存的另外 48 对均满足原端点条件；50 对新增满值位置均为 0。本次只为两张失败图做模型重跑，50 图审计本身直接读取旧 PNG。

阶段数值如下，单位是 8 位色阶：

| 阶段 | indoor-1 的 `[1,0,0]` | people-5 的 `[1,0,0]` |
|---|---|---|
| source 的加权编码亮度 | 0.212600 | 0.212600 |
| 完成色度／幅度／色域约束，量化前 RGB | `[0.288822, 0.196316, 0.149468]` | `[0, 0.272717, 0.243108]` |
| 量化前加权编码亮度 | 0.212600 | 0.212600 |
| 独立通道最近舍入后 | `[0,0,0]` | `[0,0,0]` |

**能确证的原因：浮点加权编码亮度守恒，不推出 uint8 非黑端点守恒。** [automatic_color.py:48](/data/Project/ShotSense/src/automatic_color.py:48)移除 delta 的加权亮度；第 51–53 行限制通道空间；第 54 行独立量化。该函数没有 WB 输出的新增全黑检查。后续 [lut_natural.py:111](/data/Project/ShotSense/src/lut_natural.py:111)的 shadow lift 只检查相对自己输入的新增全黑，此时输入 base 已经是黑，所以不会发现此前损失。

这也解释为什么不能只看 `abs(luma_change) <= 0.501`：`[1,0,0] → [0,0,0]` 的加权编码亮度损失仅 0.2126 码，满足这种误差界，但仍违背“非黑不变黑”。现有较保守 WB [white_balance.py:121](/data/Project/ShotSense/src/white_balance.py:121)和 LUT [lut_natural.py:67](/data/Project/ShotSense/src/lut_natural.py:67)有明确端点检查，automatic-color-v2 没有继承完整检查。

### 2.3 尚不能据此声称什么

- 未证明所有照片的全部端点问题都只有此一种原因，也未对 50 图全部重跑模型。
- 两张保存图都是不超过 960 边的开发图，本次未由原生原图建立对应的同位置端点证据。不能把小图复现当作所有原尺寸/所有硬件验收。
- `people-5` 的 21 个一色阶差异不能当作已证明的平台差异原因；本次没有进一步作算子／BLAS／ONNX 跨平台归因。它不影响本次同一失败位置和同一量化机制的复现。
- 当前保存的端点失败仍未修复。研究报告不能把“已定位”写成“已通过”。

### 2.4 下一轮修复比较与必要回归

建议先比较两个最小候选：A 在量化后对新增全黑的像素保留源值，继续记录发生次数；B 对极暗低码值逐渐减弱色度调整，再保留最终端点保护。A 容易解释和验收；B 需要验证强度过渡不产生色带。整体精确回退可作损坏预测／异常保护基线，不能以所有照片全部不变来冒充质量改进。两者均无需锐化、去噪或补细节。

先要求以下检查再开展审美实验：

1. 保留旧 307 / 1 文件；新版本输出另存目录，源文件哈希一致。
2. 对已知两图记录 source、WB float、WB uint8 base、tone、混合强度、PNG 重新解码各阶段；以 **source** 为总链路基线要求新增全黑／满值位置均为 0。
3. 合成低码值 `[0…7]^3`、高码值 `[248…255]^3`、0/1/254/255 单通道边界、256 级中性灰与彩色亮度阶梯；不要只测中等亮度随机图。
4. 测试实际 WB 多项式以及受控边界多项式。检查 NaN/Inf、秩失败、色域边界、强度 0/0.25/0.5/0.75/1、滑块反复切换和精确回退；共同基线始终为最初 source。
5. 保留现有灰阶中性／单调、native 缓存／导出、强度零精确恒等。PNG 是无损端点验收；JPEG 再解码另报有损偏差，不能套用 PNG 的逐像素恒等要求。
6. 重跑全部保存 50 图与选定至少 4 张原生大图，对两图已知失败必须变为 0；原尺寸／浏览器 PNG／JSON 对应关系另验收。不得为通过旧失败放宽“新增端点=0”。

现有测试盲点有可核对依据：[test_automatic_color_v2.py:13](/data/Project/ShotSense/tests/test_automatic_color_v2.py:13)随机源只取 20…229；第 27–29 行检查 luma、变化幅度和新 255，未检查新全黑。相比之下 [test_natural_lut.py:20](/data/Project/ShotSense/tests/test_natural_lut.py:20)显式包含 `[1,0,0]`，但覆盖的是另一渲染器。测试存在不能证明当前 WB 公式通过这些边界。

## 3. 本地数据：可以立即复用什么

本次当前文件存在性／数量／体积审计见 [data_readonly_inventory.json](/data/Project/ShotSense/artifacts/research/color_lighting_2026-10-18/data_readonly_inventory.json)。没有重新计算全部数十 GB 数据哈希，完整性结论限定为当前路径/数量/大小与既有审计，而非新一轮完整内容校验。

| 资源 | 当前事实 | 合适用途 | 不能作出的推论 |
|---|---|---|---|
| 原 FiveK | 5,000 个 DNG；原 Catalog 存在 | RAW 参数研究、源颜色/光影分布 | 5,000 都能用当前输入契约训练 |
| 修复标签与缓存 | 旧审计 4,997 有效标签；51 张无有效相机 WB 不支持；缓存 4,946×132，Y/Y_std 各 4,946×6 | 保持原参数任务、按属性诊断 | 6 参数都已达摄影效果验收 |
| Expert C 原目标 | 100 张 TIFF，5,366,452,370 字节；另有 100 个 sRGB16 目标和 100 源默认裁切 view | 受约束全局调色/曲线能力分析 | 专家 C 是用户唯一理想风格 |
| Expert C eligible manifest | 99 对，79 train / 20 development-val；每对源/视图/原 TIFF/sRGB16/目标视图路径均在；1 对方向异常隔离 | 小图配对开发、验证/控制量候选比较 | 原生亚像素完全对齐或独立新 test |
| LOL | 原存档及 low/high 各 168 个已提取文件 | 极暗、偏色、抬灰、噪点放大回归 | 是一般调色审美或 168 个独立场景 |
| practical-stage 30 图 | 六类各 5；当前默认/场景/区域候选结果保留 | 已知失败与有用效果回归 | 原先 12 保留图如今仍是未触碰验收 |
| quality-stage 后两批 | 各选 12、各取到 10，4 个 HTTP429保留 | 夕阳误纠色、sepia、创作光线回归 | 经过观察/据此改规则后仍能当新验收 |

`DATASET_RECOMMENDATIONS.md` 第 5 行“尚未获取专家目标”是 10 月 5 日研究原状；同文 [第 11 行](/data/Project/ShotSense/DATASET_RECOMMENDATIONS.md:11)已有后续 100 图获取修订，应以该修订及配对清单为准。LOL 初始 [24 对报告:9](/data/Project/ShotSense/artifacts/experiments/jpeg_pilot/ACCEPTANCE.md:9)只描述首次提取，后续 curve/noise/spatial 等已经扩展；不能将初始数量误写成今天的本地总量。

### 3.1 Catalog 参数与专家像素是两套监督契约

| 项目 | 原 Catalog 参数任务 | 新调色/光影像素任务 |
|---|---|---|
| 目标 | 6 个旧 Camera Raw 绝对数值 | 经颜色管理的指定专家成品/用户偏好 |
| 目标身份 | A–E 每参数原单位算术均值，保留各专家及分歧 | 先固定 Expert C 或某个明确风格；不平均不一致专家像素 |
| 输入 | 相机 WB RAW 开发；语义 JPEG 与 132D 物理描述 | 单张源图；推理不能读取专家图/专家 WB/目标导出的特征 |
| 输出语义 | `recommended_absolute`；同版本 baseline 才可计算 delta | 本工具曲线/色度/局部参数及实际输出，不能称为原 Camera Raw 绝对参数 |
| 核心检验 | 每参数 MAE/RMSE，Temperature 同时 Kelvin/mired，训练均值及 As-Shot 对照 | 颜色/光影及意图、端点、配对诊断、真实盲测、交付一致性 |
| 不能混同 | PV2003 HighlightRecovery 不能替换现代 Highlights；Camera WB multipliers 不是 Kelvin/Tint | 更像一张专家 TIFF 不意味着找到唯一 Exposure/WB 数值 |

代码证据：[parameters.py:4](/data/Project/ShotSense/src/parameters.py:4)定义固定顺序和范围；[extract_labels.py:90](/data/Project/ShotSense/src/extract_labels.py:90)以只读模式打开 Catalog；第 97 行逐项验证省略零值；第 125–132 行用明确 ProcessVersion 或已审计旧 Camera Raw Version 推定 PV2003；[test_labels.py:22](/data/Project/ShotSense/tests/test_labels.py:22)测试 Custom WB、缺失字段与省略来源。不要把主计划旧段落“未推定所有 ProcessVersion”解读为当前提取器仍没有版本审计。

原先参数评估的 P2 只聚合 Exposure 和 HighlightRecovery 的归一化绝对误差，[train.py:26](/data/Project/ShotSense/src/train.py:26)及 [test_training_protocol.py:73](/data/Project/ShotSense/tests/test_training_protocol.py:73)可核对。这不是当前 JPEG 调色、肤色或光影的质量分数。可保留该任务，不能用降低 P2 代替此次用户关心的视觉收益。

### 3.2 Expert C 配对可用性的准确边界

已有 [配对报告:20](/data/Project/ShotSense/artifacts/experiments/fivek_paired_targets_v1/REPORT.zh-CN.md:20)保留 RGB16 ProPhoto ICC 原 TIFF，独立派生 sRGB16；相对色度转换、未启用黑点补偿和优化器，有实际目标 ICC 标识。**sRGB 转换可能本身产生色域端点**，不能把目标端点直接归罪候选，也不能说较小色域保留全部原始 ProPhoto 色彩。

输入默认裁切严格来自 DNG 自身 DefaultCropOrigin/Size 和方向，未从专家目标反推，见 [配对报告:30](/data/Project/ShotSense/artifacts/experiments/fivek_paired_targets_v1/REPORT.zh-CN.md:30)。原可见区只有 25/100 通过，默认裁切后 99/100；`a1715-lsyd4o0733.dng` 继续隔离。

[冻结合约:49](/data/Project/ShotSense/artifacts/experiments/fivek_paired_targets_v1/color_geometry_contract.json:49)的检查是最大边 960、纵横比差≤0.5%、内点≥25且比例≥40%、四角位移≤3px、恒等残差中位数≤2px。它支持大体配对和开发视觉比较，**不足以保证原生像素的 PSNR/SSIM/局部颜色误差不受配准影响**。下一轮可先用空间平均/低频光影与区域色差报告，不对高频逐像素指标作强结论；若用精确像素训练，再做原生相同裁切/方向和亚像素配准残差审计，失败对隔离，不用针对目标扭曲源图掩盖输入错误。

100 图在看目标前按属性从历史与新分组划分交集中选择，并排除涉及任一 test 的 879 组，[selection.json:30](/data/Project/ShotSense/artifacts/experiments/fivek_paired_targets_v1/selection.json:30)。它控制此次获取过程的显式泄漏，不消除预训练 LUT 在 FiveK 上训练的重叠，也不把旧 FiveK test 重新变成新外部 test。

### 3.3 什么时候再扩展外部数据

建议以失败类型决定补数，避免先收集全套大档案：

- **全局偏色**：Rendered WB 的可控白平衡偏差适合检查纠偏方向；先核对同一场景的全部 WB/曝光版本、作者合约与真实源目标。人为合成 WB 不等同于真实混合光照明真值。
- **亮暗共存、局部曝光**：LCDP 可作下一步专项诊断；训练源/目标需独立审计，不预先假定它的目标美学与用户自然效果相同。
- **人像与同组一致性**：PPR10K 有人区掩码、多个专家、组和 XMP；人体区域不等于可靠脸部/肤色真值，XMP 要另做 ProcessVersion/绝对相对字段审计。2026-10-18作者仓库确认有这些资源；数据仅非商业研究，代码 Apache 许可不能替代数据条款。[作者发布](https://github.com/csjliang/PPR10K)
- **曝光变体**：MSEC 的不同 EV 主要仍来自 FiveK；用于同场景曝光鲁棒性，不能当作新外部场景验证。
- **极暗**：先复用本地 LOL 作回归即可。增加去噪/细节网络不是此次调色光影的必要前提；只检查光影变化是否放大已有颗粒/色块。

现有 [数据研究:29](/data/Project/ShotSense/artifacts/experiments/dataset_research_scene_v2/REPORT.zh-CN.md:29)记录作者入口与用途，但其 HTTP 状态属于当时的入口检查。本次未重新获取任何大包，未验证每个外部档案今天能完整下载。FiveK 大数据页本次网页工具因页面过大无法展开；作者 [论文项目页](https://people.csail.mit.edu/vladb/photoadjust/)可读并确认 5,000 张、5 位摄影师及个体偏好动机。下载列表可见、已在本地、完成配对、可训练、已通过审美验收必须分开记载。

## 4. 防止把“又看过一次”写成新验收

已有证据 [quality-stage 报告:5](/data/Project/ShotSense/artifacts/experiments/quality_stage_v2/REPORT.zh-CN.md:5)明确：第一批看见夕阳问题后修规则，第二批又出现 sepia 风险。两批现在都是开发/回归材料。`verify_outputs.py` 中 `held-out` 是历史脚本标签，不代表当前仍未触碰。

再往前的 [practical-stage:32](/data/Project/ShotSense/artifacts/experiments/practical_stage_v1/REPORT.zh-CN.md:32)是 18 开发+12保留，但后续 30 图已统一用于 quality-stage 比较；它们如今不能继续当独立验收。公开来源有些已后期处理，27/30 又是压缩预览；这批材料能揭示多次调色/风格保护风险，不能代表未经处理的个人手机原图。

建议维护一个新的只追加 ledger：`source_sha256`、文件名/作者源 ID、`scene_group_id`、设备/拍摄时间可用性、是否已看输入/参考/候选、首次用于调参日期、用途 `train/dev/regression/acceptance`。所有缩图、裁切、专家版本、曝光/WB 变体、同一连拍/场景/会话共用一个 group。先查 SHA、拍摄信息和视觉近似候选，再人工审查；仅不同 SHA 不证明独立场景。

冻结前未看候选的验收输入不意味着“所有预训练都不可能见过”。新私人原图、不同拍摄会话和设备能降低重叠风险；公开预训练数据未知时明确写未知。接受组若促使任何规则/阈值/提示/检查点改变，其后身份改为 dev/regression；新版本另取验收组。

## 5. 下一轮最小可执行协议

### 5.1 先定义照片任务与比较列

先修端点，再冻结一轮 **24 张开发 + 24 张全新验收** 的小试点。六个主场景每组各 4 张：人物/皮肤表现、室内/混合光、逆光、高反差风景/天空、夕阳/剪影、夜景/创作灯光。分类只作主要配额，多重属性另标。正常曝光、黑白、sepia/已调色输入应在主场景内覆盖，不能只选“待救暗片”。尽可能来自不同设备、肤色表现与拍摄会话，同场景不跨组。

24 张试点验收只能回答是否值得继续；每类 4 张不能支持群体/肤色/相机泛化结论。默认推广至少再扩大到 **60 张独立场景**，六类各约 10 张并补充跨设备/混合光/自然正常输入；60 也是工程起步规模，不是统计充分性保证。

开发期只比较：

1. source identity；
2. 当前默认；
3. **仅调色**候选；
4. **仅光影**候选；
5. 同一调色/光影组件的联合候选。

采用相同解码、相同 source、相同输出色域、相同原尺寸与导出路径。若考察局部光影，额外对照相同全局候选；不能拿“新整条流程”优于“旧流程”直接推断区域组件有效。冻结后新验收只比较开发选定的一个联合候选、当前默认和原图；组件消融仍在开发组，减少人工比较负担和多次挑选。

冻结 receipt 至少包括代码、模型、ICC、依赖、设备、全部规则/阈值/控制量、图片与 group 清单、失败/不可用输入处理、主指标、淘汰条件、选择规则及随机左右顺序的种子。验收输入如果无法获得，记录该缺失并按事先备选顺序补，不看候选效果后换图。

### 5.2 用户盲测与可见错误记录

- 使用色彩一致的同一浏览器/显示环境，关闭随结果变化的自动显示调整。全图 sRGB 总览和原生 100%局部都可查看；不要把一个方法的缩小图和另一个的原生图相比。
- 隐去方法名和“AI/增强”标签，随机左右位置，背景/缩放统一。原图可作明确参考；比较“哪张更符合你要的自然效果”。选择“左更好/差不多/右更好”，可勾选问题：偏色、肤色不自然、亮部变平、暗部抬灰、氛围破坏、局部接缝、整体过强。
- 分别问颜色是否自然、主体亮度是否合适、原来的光线氛围是否保留，避免把“更亮”直接当“更好”。独立记录总体偏好，别事后调整三项权重追求好看分数。
- 个人工具应以用户意见为首要目标。若补充 2–3 名独立评审，分别报告用户和评审结果；agent 目视作为筛查，不能冒称用户/摄影师盲测。
- 每张保存胜/平/负及严重问题等级；一场景多张先归 group。公布全部输入失败和回退，不只挑最好图。可选放少量重复/左右反转控制，检视一致性；不因此强迫用户完成漫长问卷。

建议预注册的 24 图试点进入下一阶段门槛：**严格技术门槛全部过；相对当前默认至少 12 胜、最多 2 负，其余可平；没有严重偏色/肤色/光线意图破坏；每类不出现明确系统性改坏**。同时逐图报告对 source 的胜平负，特别检查原本正常图是否被改坏。该门槛是保守的工程提案，必须在看验收结果前固定，不是已验证的统计显著结论。

默认推广的 60+ 图建议要求：技术零失败；用户相对当前默认非平局胜率≥65%，整体显著可见改坏≤5%、严重肤色/创作光线错误为 0；六类逐类没有明确负收益。用场景分组 bootstrap 给偏好净收益 `P(胜)-P(负)` 的 95%区间，默认推广希望区间下界>0；若有效非平局/group 太少，结论是证据不足，继续收集新的独立组。不要把评审人数或同一场景的裁切数当成独立样本来缩小区间。

### 5.3 指标应拆成技术、颜色、光影与偏好

| 指标 | 具体记录方法 | 能回答什么 / 限制 |
|---|---|---|
| 像素与交付硬门槛 | shape/dtype/有限值；源哈希；native尺寸；源→WB→tone→strength→PNG各阶段新黑/新满值；强度0精确 decoded source；缓存/滑块/PNG/JSON一致 | 防实现错误；不能代替画面好看 |
| 编码亮度与物理亮度 | 同时报 `Y'=.2126R'+.7152G'+.0722B'` 与先逆 sRGB传递函数后的线性 `Y`；固定 q1/q5/q50/q95/q99 及源定义区域变化 | 区分显示码值规则与光学意义；没有RAW时不能恢复真实EV/照明 |
| 色彩/肤色保护 | 人工确认皮肤/中性物/天空/植被ROI；参考存在且可对齐时报 ΔE00中位/p95、Lab明度与色度分量；无参考时仅报相对源变化 | “更灰/更中性”不必然更正确；肤色本来多样，不能拉向固定模板 |
| 色差实现 | 固定ICC、sRGB解码、XYZ/Lab白点/适配、ΔE00参数；以公开补充测试样本校验 | 避免把编码/白点不一致当模型色差；不宣称通用的ΔE阈值=审美接受 |
| 高光/暗部光影 | 黑/白点数；源固定阴影/高光ROI的L分位与局部对比；主体/背景亮度变化；固定边缘局部目视是否光晕 | 暗部抬亮幅度不等于更合适；已剪裁 JPEG 不能证明恢复细节 |
| 光线意图保护 | 夜景/剪影/夕阳/暖灯/舞台光/sepia分别报胜平负与改坏原因；“应保留”样本相对source人工确认 | 这是当前核心风险，不能只靠场景分类得分替代 |
| 配对像素诊断 | 对齐合格才报sRGB0…1逐图PSNR/SSIM、固定数据范围/窗口；均值+中位/p10+每图胜负；未对齐标隔离/仅低频 | 代表离某个expert的距离；不能代表用户唯一审美，也不能跨不同集合直接比均值 |
| 观感距离，可选 | 若已有依赖可固定LPIPS版本/网络/输入范围作补充，不为它新增大模型阻塞小试点 | 感知相似不是调色喜好；不能用LPIPS替代用户盲测 |
| 颗粒/色块回归 | 固定原生平坦暗部裁切的局部变化和颜色斑点目视，必要时记录同一proxy前后变化 | 只作光影调整副作用检查；纹理proxy不是传感器噪声测量，不扩展成锐化/重建项目 |
| 稳定与成本 | 同源重复、强度往返、同组连拍一致性、CPU/GPU差异、加载/推理/渲染/编码分段耗时、峰值内存 | 可靠交付；小图模型forward不能代表native照片完整耗时 |

区域指标的 mask/ROI 必须从 source 或事先人工标注固定，不能从不同输出重新挑“阴影/肤色”后比较不同像素。人物/动物/场景标签不是空间 mask，色彩阈值肤色代理也不是实际人体分割。

作者提供的 [CIEDE2000 说明与补充样本](https://hajim.rochester.edu/ece/sites/gsharma/ciede2000/)可检验实现，存在容易漏测的边界，不应仅用几组灰阶证明整个 ΔE00 代码正确。LPIPS [原论文](https://arxiv.org/abs/1801.03924)研究的是人类感知相似判断；把其结论直接等同于用户的自然调色喜好属于越界推论。

本地已有直接反证：[jpeg_curve/ACCEPTANCE.md:19](/data/Project/ShotSense/artifacts/experiments/jpeg_curve/ACCEPTANCE.md:19)的三种子平均 PSNR 18.29dB、比旧基线高 7.16dB，仍因彩色噪点/过亮/偏色拒绝；[jpeg_spatial_v1:19](/data/Project/ShotSense/artifacts/experiments/jpeg_spatial_v1/ACCEPTANCE.md:19)提高 3.48dB、色度误差下降约50.9%，却暗区变化proxy增加约16%，视觉也未通过。不能再把“PSNR更高”作为此轮唯一主目标。

## 6. 可交付的验收包与决策规则

建议每一版只新增一个不可覆盖的 experiment 目录，包含：

```text
protocol.md                 冻结任务/主指标/门槛/对照/随机化/预算
candidate_identity.json     代码/模型/规则/ICC/环境/设备哈希
source_manifest.json        source/group/属性/许可/用途/首次检视状态
metrics_per_photo.jsonl     全部逐图逐阶段技术、颜色、光影诊断
preference_blind.json       匿名顺序、评审原始选择、缺失原因
regressions/                新输出，不覆盖旧307/1或旧失败
native_delivery.json        native、强度0、PNG/JSON、浏览器对应证据
decision.zh-CN.md           通过/拒绝/证据不足，以及剩余失败
```

技术不过就先修技术；技术通过但自然颜色/光线意图改坏，就保留离线研究或选择更保守候选；仅在全局候选有稳健收益后再考察局部光影。某个局部模块只有相对同一全局候选提供可见价值，且边缘/肤色/意图无新增严重回归，才值得承担复杂度。未取得用户偏好数据时，报告“agent视觉筛查完成，独立审美验收未完成”。

本次交付是上述审计、可复现阶段诊断和下一轮协议建议。它已经缩小已知端点问题的排查范围，但没有修复生产图像处理，也没有对新候选作默认推广。
