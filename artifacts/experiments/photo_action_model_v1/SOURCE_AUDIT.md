# Photo action model v1 source audit

审核通过：保留原来的 **99 对 / 79 train / 20 val**，分别为 79 / 20 个 canonical groups，跨分组交集 0。没有换源、重分组或把普通 development validation 升格为 test。清单 SHA256：`62b3d5122cbb5fca401dfd4c182fa9dca41a4ea32d45876fc36644532e882a1f`。

## 来源与边界

- 直接继承 `artifacts/experiments/fivek_paired_targets_v1/eligible_pairs.json`（SHA256 `ce3a9a336aa1dde1e51022f60950ef0445fac72c5e2a99d5a6bb984d93043438`）及其原 100 张选择（SHA256 `bbaed04a7cac769a9166402aa2d01e088b68789ed33b89f797500e56fa7098a1`）；既有 a1715 纵横方向不匹配隔离项继续排除，没有补图。
- 使用 `default_crop_views/*-input.png` 作为输入，`views/*-target.png` 作为 Expert C 监督。不能使用旧 `views/*-input.png` 替代新输入。
- 源/目标各 99 个 PNG 的实际文件 SHA 全部匹配历史声明；PNG IHDR 均为 RGB、8-bit、长边 <=960，源/目标及声明尺寸一致。只读取文件字节和 IHDR，未解压 IDAT 或解码/查看任何图像像素。
- 99 份历史 DefaultCrop 几何记录逐项绑定源 ID、split、view SHA 和原 DNG 声明 SHA，均为 `provisionally_aligned`。这是既有缩小视图几何契约，不代表原生像素级精配准。
- 原 DNG、Expert TIFF、sRGB16、Catalog 没有打开、解码或重新哈希；原始文件 SHA 仅继承历史清单并明确标注。

## Split 与禁用集合

13 份冻结 split 文件当前字节 SHA 全部与 `artifacts/experiments/style_lut_comparison_v3_raw/source_candidates.json` 引用一致。每个候选在全部 13 份里都属于其原 train 或 val；没有 train/val 身份交换。当前 group map SHA256 为 `3bd76a2cb439c14f75754185818c4d1c1d397f5918e3a720a70d391c88821d17`。

这 13 份 split 的 test union 是 **879 个 source / 879 groups**。另把早期 pilot test `a0009-kme_372.dng`、`a0018-kme_234.dng` 纳入历史禁用，得到 **881 个 source / 881 groups**。`preview_variety/heldout-candidates.json` 的 40 张保留源、旧 preview test 记录均已包含于这套禁用身份；与 99 对交集为 **0**。

只读检查了 artifacts、data/processed、data/external 中 1859 份旧 JSON 元数据，解析失败 0。清单保存了所有能提取明确 FiveK test/reserved 身份的文件、SHA、JSON 指针和完整 deny IDs/groups；新 objective_alignment 的 split 副本仅是相同分区的重复引用，不承担新增独立边界。

另外核对 practical_stage 的 12 个 public held-out 和 color_lighting_v4 的 24 个 frozen heldout，保存 Commons 身份/分组及现有 SHA。它们不属于 FiveK DNG 命名空间；已知源文件 SHA 与这 99 对无交集。其余 JPEG 公共数据分区和早前开发快照也列于清单。没有因为普通 validation 曾经评估就误禁用；也没有打开保留集图片。当前没有候选身份未知或待解释项。此检查基于精确元数据身份与已知分组，没有新增视觉去重，因此不声称排除了未记录的语义近重复。

## 学习实验可解释性

这 99 对已经被历史 WB/scene 等开发轮评估过，20 val 属于**复用的开发验证**，不能称作新盲测、独立验收或未见照片。24 张既有 RAW 示范图同样不是新验收。可以据此比较受限 9 动作选择器的开发指标；它不能单独证明部署泛化改善。

模型只允许从批准的 source view 生成统计与 scene cosines。Expert C target 仅用于监督，不能生成输入特征、scene 决策或读取为人工参数。原 subject/light/location/time 元数据保留为 `attributes_not_model_inputs`。已有 RAW-native scene cache 与这里 DefaultCrop <=960 view 不同，旧 JPEG export 也无 exact-view SHA 匹配；**不复用**。架构流程需对清单中的精确 source view 重算 source-only evidence。

源的固定 camera-WB sRGB 显影、目标 ProPhoto16→sRGB 转换及 <=960 缩小视图沿用现有 `color_geometry_contract.json`。保留 FiveK 原数据与摄影者条款；本清单不是新增版权、商业使用或再分发授权。

## 结果

- 99/99 候选来源、canonical group、13-split 身份一致。
- 0 个 test / reserved / heldout exact-source 或 canonical-group 冲突；0 个候选未知身份。
- 198/198 view SHA 与 IHDR 尺寸/格式通过。
- 1 个既有几何隔离项继续隔离；不替换、不读取其像素。
- 此任务没有训练、推理、网络、Catalog、图像解码，也没有修改原数据、split 或旧证据文件。唯一新增文件为本报告和 `source_manifest.json`。
