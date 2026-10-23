# 真实双视图场景证据：最小接入建议

2026-10-23。只读代码/本地资产核查；撰写本说明时没有运行新照片推理、没有读取留出/测试图片。仅检查当前清单的24个 `split=train` 来源及其同ID历史JSON记录。下一轮实施位于独立 `style_recipe_v2_scene/`，保留本轮冻结代码与结果。

## 结论和接法

`src.scene_policy.analyze_scene(native_srgb_uint8)` 的完整返回值可直接传给冻结的 `technical_base.analyze_technical(rgb, evidence=evidence, mode='auto')`。不需要模型转换、新依赖、训练或下载。每张来源只运行一次分析，同一个 evidence / plan 可供该来源的多个风格组合共享。必须从未套风格的固定RAW基础显影出发，使用与技术计划完全相同的原尺寸、方向和ICC已处理的RGB；识别函数内部自建256像素双视图，不要额外套224缓存预处理。

不要先调用 `scene_limits`：这是旧JPEG路径的独立策略，输出颜色/明暗强度而非当前技术基底要求的双视图余弦字典，阈值也不同。不要复用历史960像素照片的实际分数；它们的显影/采样与此次native基底不同，只可参考运行成本。

最小调用核心（实现示意，非本说明中的执行记录）：

```python
from src.photo_input import decode_photo
from src.scene_policy import analyze_scene
from technical_base import analyze_technical, apply_technical

source, icc_converted = decode_photo(frozen_base_png)
evidence = analyze_scene(source)  # 原图一次；完整结果另存有源哈希的证据记录
plan = analyze_technical(source, evidence=evidence, mode='auto')
metadata, technical = apply_technical(source, plan)
# 同一个 technical 再分别接 Portra40070 / Fuji400H70 / 现有Teal70。
```

运行进程在导入NumPy/ORT前设置 `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=MKL_NUM_THREADS=1`。现有加载器内部已固定ORT intra/inter线程各1，CPUExecutionProvider，且每进程缓存一个会话。24张用1–2个常驻worker即可，不能每路另起进程。

## 字段对照

| 识别输出 | 当前技术基底用途 / 记录位置 |
| --- | --- |
| `status='available'` | 接受完整两视图 lighting；失败或非法输入会归一化为 `unavailable_or_invalid` |
| `views.full_frame.lighting` | 7个完整的有限[-1,1]余弦值；不是概率 |
| `views.center_crop.lighting` | 同上；与全图共同判别一致性 |
| `views.*.subject` | 8类主体分数；本轮技术剂量不使用，保留于独立evidence记录 |
| `model/model_sha256/text_sha256/seconds/semantics/error` | 技术plan归一化会去掉这些字段；必须在独立证据记录中保留完整返回值 |
| `plan.normalized_evidence` | 真实参与重算的完整双视图lighting输入，随输出metadata保留 |
| `plan.scene_evidence` | kind/cap/top_labels，便于解释该次限制 |
| `plan.requested_dose/dose/reasons` | 源分布建议量、执行量、限制原因；分析与应用须同源同plan |

7种lighting标签固定为 `daylight, overcast, sunset_sunrise, night, indoor_artificial, indoor_natural, underexposed_daylight`。图像模型输出为归一化512维特征，与15条固定文本特征相乘；不做softmax，不替换成场景标签或人工意图。

`apply_technical` 会从源像素和 `plan.normalized_evidence` 重建整个plan并做精确一致性检查，不能在既有plan上直接补字段或改dose。必须先传入证据重新生成plan，再应用。

## 冻结规则的真实含义

| 条件（按以下优先级） | cap |
| --- | --- |
| 两视图最高标签都是night | 0.25 |
| 否则任一视图的sunset距最高分不超过0.04 | 0.35 |
| 否则两视图最高标签不同，或任一top1–top2小于0.015 | 0.45 |
| 否则有证据且一致 | 1.00 |
| 提供了不可用/非法证据 | 0.45 |
| 没有提供任何证据 | auto另行限制到0.70；手动模式没有该缺省限制 |

这是 unchanged `technical-base-v1.0.1` 的现行行为。场景cap限制所有模式：若传证据，手动balanced原始1.0也会被限制；mood原始0.30在night会变0.25。本次建议先比较scene-auto及其三种配色，避免同时改变手动选择语义。`underexposed_daylight` 一致且分差足够时仍可用1.0，与旧 `scene_limits` 的限制规则不同。

真实一致证据可能把auto缺省0.70上限提高到1.0，因此接入不能只报告“更保守”。已有近灰、暗部主导、中间调不足、有效中间调无需求等源分布gate仍先执行，scene不会把0剂量变成正值；auto的高光比例限制仍可能把最后剂量再降至0.65。识别不等于曝光/白平衡或摄影意图真值。

## 本地可用资产和已核查环境

| 文件/环境 | 2026-10-23核查 |
| --- | --- |
| `data/user_photo_diagnostics/scene-analysis-research-v1/mobileclip2_s0_image_fp32.onnx` | 45,555,991字节；SHA256 `3719246574ad6edba0f5c700ed2cea82210d1318f29689355c3db2e165946a90`，与生产常量一致 |
| 同目录 `text_embeddings.npy` | 30,848字节；SHA256 `9c08adcf7174338c0d6dcda27d7f8887c7a92c69b11a4048768564f18b40cee7`；float32[15,512]，最大L2误差1.20e-7 |
| 同目录 `mobileclip2_s0.pt` | 299,864,852字节，本轮不需要加载/重哈希；导出源固定apple/MobileCLIP2-S0 revision `3136ea51c8ed56b9f9abfab04cb816735aaad6cb` |
| venv | onnxruntime1.19.2、NumPy1.26.4、Pillow11.3.0；实际import ORT成功且CPUExecutionProvider存在；未创建推理会话 |

模型/文本哈希和结构已经验证；当前Ubuntu上的首张真实运行、速度及分数仍待新冻结实验验证，不能由历史结果代替。识别无需新研究依赖或旧导出步骤，但现有 `validate_rgb` 所在模块的import链确实会导入已安装的Torch，不能称这条现有应用调用链完全不加载Torch；无须加载299MB检查点/OpenCLIP/Timm。既有模型来源与条款文件保留在 `scene_analysis_research_v1/mobileclip2-manifest.json`、`mobileclip2-LICENSE`，本次仍限已授权本地研究。

## 证据缓存与冻结建议

每源证据记录至少保存：id/source_id/train、基础PNG路径及文件SHA、decoded RGB pixel SHA和尺寸、原RAW路径/既有SHA、完整 `analyze_scene` 返回值、scene代码/decoder/technical代码SHA、模型/文本SHA、NumPy/Pillow/ORT版本、provider和线程数、预处理说明、墙钟耗时、对应plan。缓存键必须绑定这些不变输入；时间戳/耗时不放键里。严禁只按照片ID复用。

新目录冻结清单在候选推理前覆盖：协议、renderer/evidence实现、技术规则及执行器、scene/decoder/校验代码、模型/文本/文本描述manifest、24源清单/基础PNG、已有baselines记录、六个LUT资产/加载器及要复用的controls native/preview/crop/record。开始和结束均核冻结，已有成功源仅经证据键和所有输出hash检查后复用；失败/不完整文件保留独立失败记录。

模型返回unavailable时保存错误，不把它改成 `evidence=None`，因为两种回退剂量不同。所有输出应明确哪张证据可用、是否分歧、哪个cap生效，以及数据为开发样本。候选效果仍需真实native/crop视觉审查，不能用正确导出或标签成功率代替偏好。

## 成本估计：与当前机器实测分开

此次未运行照片推理。只统计同一24个train来源的历史JSON，未读对应图片：

| 历史记录 | 双视图analyze_scene秒数，24张 |
| --- | --- |
| `scene_policy_connection_v1/records/<source_stem>.json` | 总5.4582；p50 0.21995；p95 0.24670；最大0.36062 |
| `scene_policy_connection_v2/records/<source_stem>.json` | 总6.0724；p50 0.24781；p95 0.32141；最大0.33539 |

这两批都是<=960像素旧运行，当前清单是native 6–13MP，不能直接作Ubuntu延迟承诺。更早单线程ONNX-only历史测量为单视图p50 101.16ms/p95 104.48ms，单次会话准备约69ms；均为历史Mac原型。当前24个PNG合计328,092,195字节，最大原生12,807,120像素，单个RGB数组约36.64MiB，另有解码/临时数组、ORT权重及工作区。两worker各持一模型，不能按43.45MiB权重文件大小宣称峰值内存。

规划量级：识别24张约数秒至数十秒（待当前机器计时），原尺寸调色、PNG编码、裁切与复核另计，通常更耗时。先冻结后运行一个来源记录import/session/分析/解码/技术应用分项与总墙钟，然后同一2worker池执行全部；本轮每源只2次256×256前向，共48次，三个风格组合复用同一次技术结果。不会重新解码DNG。

## 主要只读依据

- `src/scene_policy.py` SHA256 `89cb9750c864947242ebaf0d074ed6995ad07e84ed81c112c2853f3cfcb100fb`。
- `src/photo_input.py` SHA256 `13669725f519a9f69398bd4d507688d1debd7c0c384f571b08610202f14ddc9b`。
- `style_recipe_v1/technical_base.py` SHA256 `720007338bb9a67c0ffd89793dadd4451a054fa9aa5fa3e2b52dc89df68df6e5`。
- `style_recipe_v1/source_candidates.json` SHA256 `1399025a4aace6e575da9d1eeb0c4069fae1ea00ed95e4ca524dda3b3c34fbc9`，24行均声明train。
- 历史 `scene_analysis_research_v1/onnx_probe.py` 是导出/全模型验证，不宜直接重跑；`onnx_standalone.py` 是单视图可行性示例，不是当前双视图业务入口。`scene_policy_connection_v1/evaluate.py` 会批量处理旧数据且包含目标图访问，不适合此次运行；只复用 `analyze_scene`。
