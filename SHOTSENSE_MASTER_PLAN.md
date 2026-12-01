# ShotSense 主计划 v4

重订于 2026-11-30。上一版（V3.1）的全部章节和 2026-10-02 至 2026-11-30 的进度日志原样存档在 [docs/archive/MASTER_PLAN_V3.1_2026-11-30.md](docs/archive/MASTER_PLAN_V3.1_2026-11-30.md)，冻结实验引用的协议原文都在那里。本文件只写目标、现状、路线和规则；按 [ANTIGRAVITY.md](ANTIGRAVITY.md) 每次会话先读。

## 1. 目标与边界

**目标**：给不会修图的人用。上传手机或相机照片，自动得到自然、稳定、"能出片"的结果；想要风格时一键套用；不满意可以手动微调。

**怎么算更好**：以你本人在盲测中的选择为准（第 5 节）。Expert C 距离、像素变化量、检查项数量等代理指标只作健全性检查，不能单独决定默认。

**边界**
- 不做锐化、超分、生成细节。
- 研究用途，不商用。DeepWB、mixedillWB 是 CC BY-NC-SA 4.0，FiveK 和部分 LUT 仅限研究；想分享或商用前必须替换。
- 全部本地运行，处理照片时不联网下载。
- 主力机是 Ubuntu（RTX 5070），项目 venv 为 Python 3.9.25。

## 2. 现状（截至 2026-11-30）

**应用**（[app/streamlit_app.py](app/streamlit_app.py)）
- 默认工作流：JPG/JPEG、非透明 8-bit PNG/WebP 自动调整，Natural 为默认，可选 Warm Film / Clean Film / Teal & Orange（风格 70%）；原尺寸 PNG/JPEG/JSON 导出；最多 5 张顺序批处理。
- 另有 4 个工作流：Manual exposure、Natural adjustment (experimental)、Natural color (experimental)、Legacy parameter estimates；场景识别、白平衡、色彩光影候选都默认关闭。
- Linux 上不可用：DNG 自动调整、Natural adjustment 及其微调，因为它们依赖 macOS 版 RawTherapee 5.11。自 2026-12-01 起，应用在不能运行它的机器上自动隐藏这些选项。
- 另有只读的[实图对比工作台](frontend/README.md)，展示已保存的研究结果。

**研究结论**（都没有进入默认）
- 自动白平衡串联：纯 WB 诊断收益不足，已否决（2026-10-23）。
- 风格：Portra400 70%、Fuji400H 70%、现有青橙 70% 是候选配色；"加强明暗"只作手动选项（2026-10-23）。入口：[docs/status/STYLE_RESULTS.zh-CN.md](docs/status/STYLE_RESULTS.zh-CN.md)。
- automatic-color-v2.1：黑像素缺陷已修复，并在 50 张图上验证（2026-10-19；11-30 在 Ubuntu 复核），仍默认关闭。
- 动作选择模型 v1：未过门槛。对所有图套同一个"温和明暗 + Portra 70%"，在 Expert C 代理上已比原片好 25%；逐图模型只再好 4.3%，分组区间跨零，目视有明显变差（2026-11-30）。
- RAW 参数模型：生产版仍是 2026-10-02 的模型，只有 Exposure 和 HighlightRecovery 通过验收；之后 Phase B–E 和目标对齐几轮实验都没有赢过它。

**工程状态**
- 代码、测试、文档和实验记录都已提交，2026-12-01 合并到 `main` 并推送到 GitHub；实验图片、原始数据和模型权重只在本地。
- Linux 上测试 141 通过、10 跳过。跳过的都依赖无法在本机运行的 macOS 二进制（RawTherapee、一个 .dylib）；4 个跨平台数值测试在 Linux 上对照 `tests/linux_reference.json`。
- 代码结构评估见 [docs/plans/CODE_REFACTOR_ASSESSMENT.zh-CN.md](docs/plans/CODE_REFACTOR_ASSESSMENT.zh-CN.md)：不需要大重构，只做几处小改动。

## 3. 这一版要纠正的问题

1. 默认变更要求"独立偏好验收"，但它从没有可执行的定义，所以 10 月上旬之后没有任何改进进入默认。→ 第 5 节给出具体协议。
2. 学习实验以 Expert C 或旧版 PV2003 参数为目标，与"胶片感、能出片"的产品目标不一致。→ 它们以后只作健全性检查。
3. 同一批 50/99/24/12 张开发照片被反复使用；20 张验证图的统计功效太低。→ 用公开的手机直出数据集建开发集和封存验收集，以后再补你自己的照片。
4. 每次实验都走完整冻结、几千项检查和独立审计，成本远高于产出。→ 第 6 节改成两档流程。
5. 生产代码不在版本控制里，测试基线一直是红的。→ M0 先解决。
6. 并行方向太多。→ 第 7 节暂停大部分方向，只留一条主线。

## 4. 路线图

一次只推进一个里程碑。每项完成并验证后才打 [x]。

### M0 工程基线（先做，约 1–2 天）
- [x] 在新分支提交运行时代码和测试（含 7 个未跟踪模块）；大体积实验产物（如 `artifacts/experiments/*/prepared/arrays/`、`review/`）加忽略规则，留在本地。2026-12-01 完成：分支 `m0-engineering-baseline` 上分 3 次提交代码与测试、文档、实验记录；实验 JPG（约 1.3 GB）和生成的画廊页面改为忽略，`.npz`、`.pt`、PNG 原本就被忽略。
- [x] Linux 测试转绿：依赖 macOS 二进制的测试按"二进制能否运行"自动跳过；4 个跨平台数值测试补 Linux 参考值，不放宽容差。2026-12-01 完成：新增 `photo_engine.engine_runs()`，实际尝试执行 RawTherapee，不看系统名；4 个数值测试在 macOS 上仍对照原参考，在 Linux 上精确对照 `tests/linux_reference.json`，与 Mac 的差距记在该文件里。
- [x] 应用改用一张工作流登记表（名称、处理模块、版本、支持格式、可用性检测），据此路由，并隐藏当前机器上不可用的工作流。2026-12-01 完成：`WORKFLOWS` 写明每个工作流的各个格式交给哪个处理模块，工作流列表、上传格式、示例按钮和路由都从它读。没有加"版本"字段：各处理模块已在结果里记录 `processing_version`，界面按它识别旧结果。`run_job` 内部仍按颜色、光影、修复选项选具体模块。
- 验收：`git status` 里没有未跟踪的运行时模块；Linux 上 `pytest` 全部通过或明确跳过；手动走一遍默认的上传、处理、导出。2026-12-01 通过：工作区干净；151 项测试 141 通过、10 跳过（之前 149 项、14 失败）；在浏览器里上传一张开发集照片，自动处理后导出的 PNG 为原尺寸，JSON 记录的哈希与 PNG 一致。记录在 [artifacts/experiments/m0_engineering_baseline/](artifacts/experiments/m0_engineering_baseline/README.zh-CN.md)。

### M1 偏好评测工具与照片集
- [x] 本地盲测评分页：同一张照片的两个版本随机左右排列，三选一（A 更好 / B 更好 / 差不多），可另外标记"明显变差"并写一句原因；结果存 JSON。复用 `frontend/` 的现有组件。2026-11-30 完成：[frontend/rating/](frontend/rating/README.md)，含对比包生成和结果分析脚本，3 项测试通过；5 张开发照片试评记录见 [artifacts/experiments/m1_rating_tool/](artifacts/experiments/m1_rating_tool/README.zh-CN.md)。
- [x] 照片集：从公开的手机直出数据集抽 60 张，其中 SPAQ 45 张、HDR+ 子集 15 张，覆盖人像、室内混合光、逆光、夕阳、夜景、风景。来源、许可和抽样步骤见 [docs/research/M1_PHOTO_DATASETS.zh-CN.md](docs/research/M1_PHOTO_DATASETS.zh-CN.md)。按场景分层分成开发集和验收集各 30 张；验收集在第一次正式比较前不看任何处理结果。以后有你自己的照片，再补 10–20 张验证。2026-11-30 完成：开发集和验收集各 30 张在 `data/m1_photos/sets/`，验收集清单已封存（sha256 `8a65fa63…`），记录见 [artifacts/experiments/m1_photo_sets/](artifacts/experiments/m1_photo_sets/README.zh-CN.md)。
- 验收：用 5 张开发照片试评一遍，确认随机化、记录和导出都正确。

### M2 第一次盲测：现有默认对比一个候选默认
- [ ] 候选：温和明暗 + Portra 70%（动作模型实验里的最佳固定配方）。先在开发集上看一遍两种结果，只修明显的程序问题，不调参数。如果明暗部分明显不合适，可以改成 Natural + Portra 70%，但必须在看验收集之前定下来。
- [ ] 冻结两种配置后，在验收集上做一次盲测，按第 5 节判定。
- [ ] 通过就设为默认，Natural 保留为选项；不通过就保留 Natural，记录失败类型，再决定下一个候选。
- 说明：候选配方的代码目前在 `artifacts/experiments/style_recipe_v1/` 和 `artifacts/experiments/style_recipe_v3_manual/`。盲测时由离线脚本调用，只有通过后才搬进 `src/` 并补测试。

### M3 手动校色（JPEG 路径）
- [ ] 在默认结果上提供少量手动滑块：色温/色调、亮度/暗部、饱和度，优先复用 `src/global_tone.py`、`src/white_balance.py` 的映射。
- 验收：功能测试；零强度与原图逐像素一致；原尺寸导出与预览一致。这是用户手动控制，不需要偏好验收。

### M4 平台决策
- [ ] DNG 在 Linux 上二选一：适配 RawTherapee 5.11 Linux 版（单独的清单、哈希和冒烟测试），或停用这条路线并在界面上说明。
- [ ] 另开分支评估升级到 Python 3.11 或 3.12（3.9 已于 2025 年 10 月停止维护），以现有测试和导出一致性作为门槛。

### M5 条件项：从你的偏好中学习
- 累计至少 200 条盲测判断后才考虑。用分组交叉验证，目标是预测你的选择，不再用 Expert C。数据不够就不做。

## 5. 偏好验收协议（所有默认变更共用）

1. 一次只比较两个完整版本，例如现有默认对比一个候选默认。
2. 使用验收集里你没看过处理结果的照片，至少 30 张。
3. 左右随机，评分时看不到版本名。
4. 判定：非平局中新版本胜出比例的单侧二项检验 p ≤ 0.05（例如 30 张非平局里至少 20 张胜出），并且"明显变差"不超过 2 张，才推广。平局数单独报告，不算胜也不算负。
5. 验收集用过一次就转为开发集，下次比较换新照片。
6. 照片清单、两种配置的版本和全部评分记录在 `artifacts/experiments/<实验名>/`。

## 6. 工作规则

- **探索**：新想法可以随时试，只需对比拼图和几个关键数字，不必冻结和审计；结论标注"探索"，不能据此改默认。
- **候选**：准备进入盲测或默认的版本，才冻结代码和配置，用 commit 和配置哈希记录，不再打 zip 快照。
- 继续遵守：已冻结的证据不改写；失败结果照实记录；专家修图的像素不作为模型输入；Catalog 只读；不锐化；不把代理指标当画质结论。
- 每次提交前跑相关测试；全量测试在 Linux 上保持全绿。

## 7. 暂停与归档

| 方向 | 处理 | 原因 |
|---|---|---|
| RAW 参数模型继续优化 | 归档，生产模型不变 | Phase B–E 与目标对齐实验都没赢过现有模型 |
| 区域光影、mixedillWB 区域白平衡 | 暂停 | 已有试验没有显示出比全局方案更好 |
| 自动白平衡串联 | 暂停 | 纯 WB 诊断已否决 |
| 场景识别、色彩光影候选 | 保持默认关闭 | 等 M2 的盲测结论 |
| HVI JPEG 修复、Legacy parameter estimates | 保持现状，不再投入 | 与主线无关 |
| 动作选择模型 | 停止，见 M5 | 2026-11-30 未过门槛 |

## 8. 旧计划未完成项对账

V3.1 中有 21 个未勾选项，行号对应存档文件中的原行号。

| 旧行号 | 内容 | 现在 |
|---|---|---|
| 40 | WB 画廊最终浏览器复检 | 关闭：WB 自动串联已否决，不影响决策 |
| 76–77 | 扩展风格对比墙 | 已取代：用户纠正素材来源后停止 |
| 96、141、200、276、441、462 | 新留出集、独立偏好验收、默认推广 | 并入 M1、M2；276 中的复古/创作光线意图列为已知限制 |
| 128 | 偏色校正与意图保护、联合曲线 | 暂停，等 M2 |
| 129、201 | 区域光影、空间决策 | 暂停 |
| 153 | Ubuntu 与 Mac 冻结数值一致性 | 并入 M0：补 Linux 参考值 |
| 154、188 | Linux RawTherapee 与渲染器验收 | 并入 M4；188 中的环境、模型和上传下载部分已于 2026-10-18 完成 |
| 230 | 分阶段实验与三种子确认 | 已完成：Phase B–E、目标对齐，均保留原模型 |
| 231 | 冻结候选、最终评估与推广 | 取消：没有胜出的候选 |
| 275 | v2 的 50 张端点门槛 | 已由 v2.1 的修复取代（2026-10-19 验证，11-30 复核） |
| 424–425 | 忠实预览与 Lightroom 等效 | 归档：RAW 参数研究暂停 |
| 475 | 基于目标的候选控制监督 | 动作模型 v1 已否决，改为 M5 条件项 |

## 9. 代码是否需要重构

不需要大重构。代码约 1.2 万行（`src/` 4.4k、应用 0.9k、`scripts/` 3.2k、`tests/` 3.8k），最长的函数 131 行，规模可控。要做的只有 M0 里的三件事：补版本控制、测试转绿、工作流登记表；候选配方通过盲测后再搬进 `src/`。不建议移动研究模块、拆分应用文件或做全量格式化，原因和数据见[评估文档](docs/plans/CODE_REFACTOR_ASSESSMENT.zh-CN.md)。

## 附录 A：RAW 参数模型契约（暂停中，原文保留）

以下内容逐字取自 V3.1 计划，`ANTIGRAVITY.md` 第 4、6、7 条引用它们。RAW 参数研究恢复前不需要改动。

### Core Architecture (RAW parameter model)

Recommend six official Catalog parameters from DNGs without expert adjustments. Retain V3.1 supervised dual-branch regression. Labels are expert edit records, not unique aesthetic truth or complete Lightroom recipes.

- **Semantic branch**: torchvision `EfficientNet-B0`, fixed `IMAGENET1K_V1` weights, classifier removed, global pooling to **1280D**. Freeze gradients and keep the backbone in `eval()` while training only the MLP. Prepare/version weights in advance; inference does not download them.
- **Physical branch**: verified linear ProPhoto → XYZ D50 → Lab, producing **132D** descriptive statistics. These do not directly measure sensor exposure or scene illumination.
  - 96D: normalized global 32-bin histograms for each of L/a/b.
  - 18D: L/a/b mean/std in upper/middle/lower spatial thirds.
  - 18D: L/a/b mean/std for L≤33.3, 33.3<L≤66.7, and L>66.7. Occupancy fractions are absent; describe this as luminance-region statistics, not a complete Zone System.
- **Fusion head**: concatenate train-standardized physical features and semantic features: **1280+132=1412D → 512 → 128 → 6**, ReLU hidden layers and Tanh output. If KI-006 requires WB context, explicitly revise the input contract/dimensions rather than inserting it into existing 132D fields.
- **Targets**: arithmetic mean of experts A–E for each parameter in original units, then normalize. Store original-unit means in `Y`, expert values, and `Y_std` for disagreement auditing. Parameter means need not render the mean expert image or any individual expert style.
- **Field order**: `Exposure, Contrast, Saturation, Temperature, Tint, HighlightRecovery`, identical in the model, NPZ, export, and API. UI labels: exposure, contrast, saturation, temperature, tint, and legacy highlight recovery.
- **Initial inputs**: DNGs compatible with the training-development pipeline. Edited JPEG/PNG, additional RAW formats, and modern Lightroom mapping require separate validation.

### Normalization Specification

These are this model's **legacy-process encoding ranges**, not universal ranges for all Lightroom versions. They cover existing valid expert labels. Statistics were recomputed from 4997 repaired valid labels and agree with this table's three-decimal display; exact values are in `label_audit.json`.

| Parameter | Original-unit range | Normalized range | Center mapped to 0 | Expert-mean p1–p99 | Expert-mean min–max |
|---|---|---|---|---|---|
| Exposure | `[-4,4]` EV | `[-1,1]` | 0 EV | -0.344–2.254 | -1.518–3.274 |
| Contrast | `[-50,100]` | `[-1,1]` | 25 | 0–34.008 | -6.8–68 |
| Saturation | `[-100,100]` | `[-1,1]` | 0 | -4.8–16.408 | -15.6–30.8 |
| Temperature | `[2000,50000]` K | `[-1,1]` | 26000 K | 2379.938–8202.301 | 2000–35558.054 |
| Tint | `[-150,150]` | `[-1,1]` | 0 | -21.6–37.808 | -96.4–97 |
| HighlightRecovery | `[0,100]` | `[-1,1]` | 50 | 3.8–68.208 | 0–98.4 |

`norm = 2 * (raw - min) / (max - min) - 1`; inverse: `raw = (norm + 1) / 2 * (max - min) + min`.

- Validate individual expert values and aggregated Y. Missing, NaN/Inf, and out-of-range values must fail/be quarantined with reasons, not clipped and presented as valid truth. Preserve valid high temperatures.
- Valid labels include **20 photos with mean Contrast<0**, **13 with mean Temperature>10000 K**, and **101 individual Temperature values>10000 K**. Previous ranges could not represent them.
- `norm=0` is a range center, not “no adjustment.” Expanding the temperature range changes loss scale; report Kelvin/mired errors separately and consider nonlinear encoding only if validation justifies it.
- Return `recommended_absolute`. Only compute `delta = recommended_absolute - current_absolute` when the caller supplies a same-version baseline. Without one, return no Delta/direction accuracy. Camera WB multipliers are not Lightroom Kelvin/Tint.
- `ParameterNormalizer` has NumPy/Tensor round-trip verification. Future changes must update this specification, code, cache/model versions, and export metadata.

## Data, Color, and Reproducibility Contracts

### Catalog labels

1. Open SQLite read-only and verify expert A–E collection names/IDs. Associate `(source-file ID, expert)`, discard empty settings, and require exactly one valid record. Zero/multiple nonempty records must fail, not arbitrarily overwrite.
2. Match complete keys. Temperature/Tint must not match Incremental or other prefixed fields. Define Custom-field priority when `WhiteBalance=Custom`; otherwise use valid absolute fields.
3. **Only confirmed omitted defaults**: 17390 missing Saturation and 8597 missing HighlightRecovery values in nonempty expert records. Confirm serialization semantics before filling zero and record provenance. No generic missing→zero rule. Temperature/Tint are each missing in 15 records from 3 known invalid photos; relative values cannot replace absolute WB.
4. Audit ProcessVersion, CameraProfile, WhiteBalance, source-record IDs, and default rules. Only **283 of 25000 records explicitly contain `ProcessVersion="5.0"`**; 24717 omit it. Do not infer universal PV2010 without verifying omission semantics.
5. Never modify the original Catalog. Preserve old JSON extraction snapshots, output repaired labels/differences, and fix parser bugs rather than keeping them for provenance.
6. Do not use expert TIFFs, expert WB, or `(default) Input with ExpertC WhiteBalance minus1.5` settings as model inputs. Labels always come from the official Catalog.

### RAW and color

- One `rawpy.imread()` context and two `postprocess()` calls with consistent WB, demosaicing, orientation, cropping, and exposure baseline. Explicitly lock `use_camera_wb=True`, `use_auto_wb=False`, `no_auto_bright=True`, `bright=1.0`, `half_size=False`, highlight mode, and all other output-affecting options. Record rawpy/LibRaw versions.
- **Physical output**: `output_color=ProPhoto, output_bps=16, gamma=(1,1)`. Normalize linear RGB, area-resize to 224×224, then convert XYZ D50→Lab without ProPhoto CCTF decoding. Verify LibRaw/colour-science matrix compatibility rather than assuming D50 from an enum name.
- **Semantic output**: `output_color=sRGB, output_bps=8, gamma=(2.4,12.92)`, resize to 224×224, JPEG quality=95, explicit RGB/BGR handling. Training/inference share JPEG encode/decode, resizing, and ImageNet mean/std; do not mix JPEG and uncompressed inputs.
- rawpy defaults to gamma `(2.222,4.5)`, not automatically ROMM encoding for ProPhoto. The previous ProPhoto CCTF decode of default output was unverified. [rawpy parameters](https://letmaik.github.io/rawpy/api/rawpy.Params.html), [LibRaw parameters](https://www.libraw.org/docs/API-datastruct-eng.html).
- LibRaw 0.22.1 calls this output `ProPhoto D65`; its automatic ICC derives D50 coefficients. Source-derived versus standard ProPhoto matrix maximum coefficient difference was approximately `1.22e-4`. Explicitly document matrices/whitepoint/tolerance and avoid duplicate chromatic adaptation. [Color constants](https://github.com/LibRaw/LibRaw/blob/0.22.1/src/tables/colorconst.cpp), [conversion implementation](https://github.com/LibRaw/LibRaw/blob/0.22.1/src/postprocessing/postprocessing_utils_dcrdefs.cpp).
- Use `RGB_to_XYZ(..., colourspace=..., illuminant=..., apply_cctf_decoding=False)`. Old/new API difference was zero on a small numerical check; that establishes migration equivalence, not old gamma correctness.
- Retain direct sRGB output via the second development. Historical PSNR 23.5 dB lacks a unified encoding/whitepoint baseline and cannot establish unavoidable colour-science conversion loss.
- Initial model inputs resize the whole frame to 224×224, with aspect-ratio distortion documented. This differs from pretrained resize-256/center-crop. Compare aspect-preserving preprocessing only if needed and update training/inference together. [torchvision weights/transforms](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html).
- Wide-gamut Lab a/b may exceed histogram ranges. Merge overflow into endpoint bins and record fractions, never discard it silently. Means/std use unclipped Lab. Empty luminance regions return zeros; spatial thirds must be nonempty.
- `HighlightMode.Clip` and low-resolution statistics cannot retain all recoverable RAW highlights. Validate highlight parameters against baselines/ablations; never promise recovery of clipped JPEG detail.

### Caches, splits, and standardization

- `metadata.npz`: `X float32 (N,132)`, `Y float32 (N,6)`, `Y_std float32 (N,6)`, `ids Unicode (N,)`. X/Y retain original features/units; Dataset normalizes labels. Load with `allow_pickle=False`.
- IDs are lowercase full filenames; map to original-case paths and reject canonicalization collisions. Sort tasks and aggregate by ID independently of worker completion order.
- Per-ID feature cache/JPEG, parent-process NPZ/report aggregation, temporary files validated before atomic replacement. Resume requires valid image/features/label-source/version; a JPEG alone is insufficient.
- Configuration records label hashes, field/feature order, development/resizing/JPEG options, code/dependency versions. Mismatch explicitly requires rebuild; do not mix versions or introduce a database/complex queue.
- `--limit N` selects the first N sorted candidates, including cached ones. Repeated pilots select the same IDs. Version-compatible pilot caches can be reused for full processing; temporary splits cannot overwrite formal splits.
- Success (including resume), filtered, and failed inputs are mutually exclusive and sum to all inputs. No successful photos means no trainable NPZ. Unresolved failures produce nonzero exit status and a report.
- Fix valid IDs, then split by **original photo**, seed 42, 80/10/10. Persist `splits.json`/data version; A–E cannot cross sets. Group identifiable bursts/near-duplicates when possible, allow approximate ratios, and document unavailable grouping.
- Fit X statistics only on training data. Use scale=1 for zero variance. Save means/scales as model buffers and export them into ONNX; Dataset does not standardize twice. Fixed label ranges cannot be fitted on validation/test data.
- Initial training does not independently augment color, exposure, WB, or spatial statistics. Future augmentation must update both branches and affected labels together.

## Known Issues & Decisions

审批记录类条目（场景策略、白平衡、网站整理、渲染引擎试点）见存档文件；这里保留 KI 条目原文。

### KI-001: Label boundaries, empty settings, and omitted defaults

- Invalid IDs: `a3131-ke_.dng`, `a3214-ke_-8375.dng`, `a3741-ke_-8337.dng`; retain actual path casing. Cause: missing absolute WB, not PV2003 without evidence.
- Reverse the earlier filter-only decision: fix parsing/record selection, retain old snapshots, then quarantine photos still lacking absolute WB. Temperature<1000 K is a known-error guard, not complete quality validation.
- Complete JSON keys do not prove correct defaults/versions. Repair/audit completed: 43 changed fields, 3 quarantined photos, previous snapshots retained.

### KI-002: Keep dual development; redo color acceptance

- Keep one read/two developments, explicit linear physical output/sRGB encoding, and separate API/color acceptance.
- PSNR 23.5 dB does not establish unavoidable conversion loss. Earlier “strict pipeline complete” GATE 1/2 claims were downgraded to prototype completion.

### KI-003: Cover valid labels in normalization

- Replace Contrast `[0,100]` and Temperature `[2000,10000]` with current table ranges. Do not clip labels to p1–p99; report tails separately.
- Temperature center 26000 K is an encoding consequence, not neutral WB. Decide on mired/nonlinear encoding using validation errors.

### KI-004: Absolute parameters and Delta

- Targets are original-unit arithmetic expert means. Delta requires a same-version caller baseline; no baseline means no direction accuracy.
- Tanh sign/range center cannot establish adjustment direction.

### KI-005: Legacy recovery versus modern Highlights

- Labels are HighlightRecovery. Process controls/algorithms differ; renaming/range changes are insufficient. [Adobe process versions](https://helpx.adobe.com/ie/lightroom-classic/desktop/process-and-develop-photos/develop-module-options.html), [legacy differences](https://helpx.adobe.com/sk/archive/lightroom/lightroom-5-troubleshooting.pdf).
- Verify Catalog process semantics first; validate modern compatibility and faithful previews independently.

### KI-006: WB context and target leakage

- Inference: applied camera WB removes part of the original color cast. Existing pixel features omit WB baselines and cannot guarantee recovery of absolute Kelvin/Tint; verify capabilities by strata.
- Catalog `InputAsShotZeroed` collection `943690` has 5000 unique nonempty records: **3395 explicitly contain Temperature/Tint, 1605 omit them**. Use it to investigate baselines, not to assume universal coverage or fill missing values using expert WB.
- Phase 2 must evaluate the WB gate. Added context must have matching training/online definitions and update caches/model inputs. Earlier fallback was to deliver validated non-WB fields and keep WB experimental; actual validation approved only Exposure/HighlightRecovery. Never improve metrics using unavailable expert inputs.

### KI-008: Unsupported missing-camera-WB inputs

- Full development found 51 DNGs with camera WB `[0,1,0,0]` from older cameras. Implicit LibRaw AWB violates the training contract. Reject consistently online/offline; do not add unvalidated fallback/expert WB.
- Separate support audit only classifies this confirmed violation as unsupported. Recheck per-file LibRaw headers, retain IDs/camera/file metadata/original failure report/selection version. Unknown decode/numerical/I/O errors must still fail.
- Exclude 51 from 4997 candidates → N=4946. With 3 invalid-label photos, 54 inputs are quarantined. Retain existing successful cache contracts/hashes; original data/color algorithms remain unchanged. Create the formal split after support is fixed.

### KI-007: Deployment and rendering boundaries

- Separate model and RAW→result timing; quantize based on measured benefit. Unverified CSS/Canvas rendering is approximate.
- Six fields are not a complete expert recipe; clipping/downsampling limit recovery.

### Environment and dependency checkpoints

- Verified isolated Python 3.9.8, NumPy 1.26.4, rawpy 0.27.0/LibRaw 0.22.1, colour-science 0.4.4, opencv-python-headless 4.11.0.86, Torch 2.8.0/torchvision 0.23.0, onnx 1.19.1/onnxruntime 1.19.2, Streamlit 1.50.0. Full environment locked in `requirements.lock.txt`; `pip check` passed.
- Same 20-photo pilot: 1/2/6 workers achieved 1.072/1.813/3.053 photos/s and process-tree peak RSS 0.82/1.33/2.75 GB, with identical outputs. One worker for pilots, explicit six for full processing, nested threads limited.
- Before Git initialization, source/label/config hashes and snapshots identified versions. Git was initialized and uploaded on 2026-10-02; do not invent historical commit IDs.

## Progress Log

2026-11-30 及以前的完整日志见[存档文件](docs/archive/MASTER_PLAN_V3.1_2026-11-30.md)。

### 2026-11-30 — 主计划重订为 v4
用户要求严格分析计划、重新制订，并评估是否需要重构代码。V3.1 全文（275,156 字节，含全部进度日志）存档到 `docs/archive/MASTER_PLAN_V3.1_2026-11-30.md`：只把 19 个相对链接改为从新位置出发，其余与原文件逐字一致，已用脚本核对。新计划统一了产品目标，以本人盲测偏好作为默认变更的唯一标准，给出 M0–M5 路线和两档流程，并逐项对账 21 个旧未完成项；RAW 参数模型契约和 KI 条目原文保留在附录 A。新增代码重构评估（结论：不需要大重构），更新文档索引，并在 `ANTIGRAVITY.md` 补充存档位置和当前主机说明。本次只改文档，没有改代码、数据、模型或默认行为，也没有提交 Git。

### 2026-11-30 — M1 照片数据集调研
用户要求为 M1 搜索数据集。按"手机直出、未经后期、覆盖六类场景、许可允许研究、能下载"筛选了 8 个来源。推荐 SPAQ 作主来源：66 款手机拍摄的 11,125 张，带场景标签、质量分和 EXIF，34.8 GB，仅限研究使用。再用 HDR+ 子集补逆光、高动态和夕阳：CC BY-SA 4.0，只下 `final.jpg` 约 0.6 GB。PIQ23 可以补人像，但需要本人申请。PhotoTriage 的数据集网站已失效；FiveK 和 Pexels/Unsplash/Commons 精选作品不用于 M1。结果和抽样步骤写入 `docs/research/M1_PHOTO_DATASETS.zh-CN.md`，M1 的照片来源随之更新。本次没有下载任何数据。

### 2026-11-30 — M1 照片池下载完成
用户同意下载 SPAQ 精选和 HDR+ 子集。SPAQ 只按标注挑选：去掉 Others 类和清晰度低于 30 的图，按"夜景 > 人像 > 室内 > 风景/城市 > 静物/植物"归类，固定种子 20261130 抽 45 张主选加 15 张备用；名单在下载前写入 `spaq_selection.json`。随后只从镜像按字节范围读取这 60 张（181.7 MB，原来整包要 34.8 GB），逐张核对 CRC32 和大小。HDR+ 子集 153 张 `final.jpg`（604.5 MB）逐张核对大小和 MD5。213 张全部能完整解码。dHash 标出 4 对近似重复，看过原图后确认 3 对是蓝天图的误报，1 对（6G7M 两张日出）是真重复。照片在 `data/m1_photos/`（不进 Git），脚本、名单和清单在 `artifacts/experiments/m1_photo_sets/`。M1 的照片集一项还没完成：HDR+ 需要按原图人工选出逆光/高动态 10 张和夕阳 5 张，然后分开发集和验收集。没有生成任何处理结果。

### 2026-11-30 — M1 开发集与验收集分好并封存
先写下"夕阳"和"逆光/高动态"的定义，再看全部 153 张 HDR+ 原图，得到夕阳候选 19 张、逆光候选 35 张。多台手机在同一地点、同一时段拍的照片合并为场景组。用固定种子 20261130 抽取夕阳 5 张、逆光 10 张：同一类别里每台手机最多 1 张，每个场景组最多 1 张。检查 SPAQ 45 张主选的原图时，发现室内 `02560` 和夜景 `07128` 拍的是同一面壁画，于是用室内第一张备用 `07287` 替换，其余照原样保留。60 张照片按类别打乱后分成开发集 30 张、验收集 30 张：人像、室内、夜景、风景/城市、逆光各 5/5，静物 3/2，夕阳 2/3。照片以硬链接放在 `data/m1_photos/sets/`，逐张核对过 sha256。验收清单的 sha256 为 `8a65fa638d0cda666b5874d1c1818ebbfbaeb1019a5a2d44e49ca50867d5e9d9`，记录在 `artifacts/experiments/m1_photo_sets/m1_sets.json`。只看过原图，没有生成任何处理结果。M1 的"照片集"一项完成，剩下评分页。

### 2026-11-30 — M1 盲测评分页完成并试评
新增 `frontend/rating/`：静态评分页（左右随机、三选一、可标"明显变差"和原因、自动保存在浏览器、导出 JSON、放大后可切换左右），对比包生成脚本（两边一致缩小编码；左右按固定种子平衡随机；答案单独存在包外的 key 文件），以及结果分析脚本（按第 5 节规则给结论，少于 30 张记为 `not_a_formal_test`）。`tests/test_rating_tool.py` 3 项通过。用 5 张开发照片（每类第一张，原图对比现有默认 Natural）生成试评包，在内置浏览器里实际走完评分、改选、放大切换、刷新恢复和导出；分析脚本按答案正确还原了每张的胜负，页面里不含版本信息，答案文件不会被页面服务读到。限制：内置浏览器面板不把下载文件存到磁盘，导出内容是在页面里截取核对的，普通浏览器的实际保存待第一次正式使用时确认。试评的选择是为了测试操作随手填的，不代表偏好。验收集没有动。M1 全部完成，下一步是 M2。

### 2026-12-01 — M0 工程基线完成
用户要求先做 M0。在新分支 `m0-engineering-baseline` 上先提交现状：运行时代码与测试（含 7 个从未提交的模块和 M1 评分工具）、文档整理与主计划 v4、10 月 6 日以来的实验记录（约 37 MB）。实验 JPG 约 1.3 GB 和生成的画廊页面改为忽略，留在本地。这台机器没有设置 Git 身份，提交沿用仓库历史里的作者身份，没有改 Git 配置；没有推送，也没有合并到 `main`。

测试：9 个 RawTherapee 测试改为按 `photo_engine.engine_runs()` 跳过，作者 LUT 参考测试在 `.dylib` 无法加载时跳过。4 个数值测试在 macOS 上仍用原参考，在 Linux 上精确对照 `tests/linux_reference.json`（由 `artifacts/experiments/m0_engineering_baseline/make_linux_reference.py` 生成）。与 Mac 参考的差距：物理特征 132 个里 30 个不同，最大相对差 1.2e-6；letterbox 模型输入 150,528 个值里 162 个不同，最多约 4 个 8-bit 色阶，来自缩放的浮点差异；color-v2 结果 1,555,200 个通道值里 2 个差 1。冻结的独立 color-v2 代码在本机重算，与界面输出逐像素一致。

应用：新增工作流登记表。Linux 上不再显示 Natural adjustment，自动工作流不再接受 DNG；DNG 误入时直接提示，不再启动必然失败的子进程。新增 2 项测试。全量测试 141 通过、10 跳过（之前 135 通过、14 失败）。

手动走查：用 `scripts/run_ubuntu.sh` 启动应用，在内置浏览器里上传开发集照片 `indoor__spaq_01291.jpg`。自动处理后导出的 PNG 为原尺寸 3024×4032，JSON 记录的哈希与 PNG 一致，版本 `natural-adaptive-lut-v2`，服务端无报错。没有点"Save PNG to Downloads"，以免往你的下载文件夹写文件。

另：你在自己的浏览器里评完 5 张试评照片，导出文件正常保存，普通浏览器的下载已确认没问题。结果是 Natural 对原图 3 胜 0 负 2 平，只有 5 张，只作参考，记录在 `artifacts/experiments/m1_rating_tool/`。M0、M1 都已完成，下一步是 M2。

### 2026-12-01 — M0 合并并推送到 GitHub
用户要求合并并推送。先拉取远端，确认 `origin/main` 仍是 `eac622e`，与本地一致；把 `m0-engineering-baseline` 快进合并到 `main`，推出 6 个提交（未压缩 37.6 MB，最大单个文件 5.7 MB）。没有强推。推送后重新读取远端分支，指向 `65f5ab86f6497219838bdee3cd3f07cd18e027a5`，与本地一致。推送前已提醒：新提交的实验记录里有 17 个文件含用户目录下的路径，此前已提交的文件里也有 26 个。实验图片、原始数据、模型权重和 `data/` 仍只在本地，这次推送不是完整的工作站备份。没有改动代码、数据、模型或默认行为。
