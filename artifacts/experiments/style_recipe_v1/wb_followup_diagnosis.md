# 现有白平衡能力的后续诊断

本文件只读取当前实现、历史收据和已完成的 RAW 基础显影／人工检查记录；没有运行新模型推理、重新显影或读取专家／留出图像。它是下一轮隔离实验建议，本轮没有接入 WB，也没有修改代码、参数、数据或默认流程。

现有 `bounded-deepwb-v2` 值得作为有限颜色纠偏候选复用，但不能据此承诺修好强黄。历史 a2009 的具体失败已可解释：暖色保护只允许绿／洋红方向调整，而实际候选没有改善启发式中性区域，于是保持原图。当前技术基底和 LUT 实验没有调用此 WB；它们留下强黄，并不能证明现有 WB 已在当前 RAW 基础图上尝试失败。

## a2009：已经知道的事实与尚未验证的部分

当前 [人工记录](/data/Project/ShotSense/artifacts/experiments/style_recipe_v1/root_visual_review.json) 写明：“酒店强黄问题完全未解决，提亮只是更亮的黄色；Portra/Fuji可加重黄，不能将风格当白平衡修复。”[当前渲染器](/data/Project/ShotSense/artifacts/experiments/style_recipe_v1/render_trial.py:21) 调用技术基底、现有风格和 LUT，没有调用 `correct_white_balance` 或 `color_lighting_candidate.correct`。共同 RGB 增益旨在改变可读性；LUT 旨在改变配色，二者没有测得照明再纠偏的证据。

历史 [a2009 收据](/data/Project/ShotSense/artifacts/experiments/white_balance_v2/records/a2009-jn_20080129_las_vegas_0123.json) 对应 **640×960 的 JPEG**，其源像素 SHA256 为 `d48db44d944c2b69dbb1f3a4d1674fccb379b1fe96c6a38444397440aeade213`。WB 记录如下：

| 阶段 | 已记录结果 | 含义 |
| --- | --- | --- |
| 提前退出门槛 | 场景可用，亮度中位数 0.429496；已运行模型 | 不是因过暗／双视图夜景或模型缺失跳过 |
| 映射拟合 | rank=11，condition=1004.319 | 满足当前 rank≥11、condition≤1e6 要求 |
| 暖色证据 | `protected=true`，R−B=0.197329，`both_near_indoor_artificial=true` | 两视图人工光分数接近各自最高分，源图偏暖，触发保暖分支；不要求人工光是第一名 |
| 允许的候选 | 只有 `tint_only` | 不尝试完整暖／冷方向纠偏 |
| 中性候选支持 | 2142 像素，占 2.178955% | 刚高于 2% 下限；并非没有候选区域 |
| 实际受限量化候选 | 平均色度 0.070990 → 0.071218 | 色度略增，没有达到至少减少 10% 的条件 |
| 最终 | `skipped`，`applied=false`，`no_supported_neutral_improvement` | 有记录的保守拒绝，输出保持无 WB |

[暖色判断](/data/Project/ShotSense/src/white_balance.py:131) 明确承认：场景和颜色证据不能区分有意暖调与温度偏色。暖色受保护后，[候选循环](/data/Project/ShotSense/src/white_balance.py:185) 仅尝试 `tint_only`。[该投影](/data/Project/ShotSense/src/white_balance.py:106) 在浮点调整中给予 R、B 相同变化，保留 R−B 的暖冷关系；最终整数化可能产生舍入差异。它不是专门清除蓝黄偏色的分支。

当前 [RAW 基础收据](/data/Project/ShotSense/artifacts/experiments/style_lut_comparison_v3_raw/baseline_receipt.json) 中，同一照片来自 `data/raw/dngs/a2009-jn_20080129_Las_Vegas_0123.dng`，RAW SHA256 为 `01000c686d0dcc32410055b5958613579fabe9112265fcd6ab6eb9268cc3a09d`，固定基础显影为 **2348×3522 sRGB8**，像素 SHA256 为 `755211d160499e24ff8e72823d8b1406db24ac41faeb03934a57c28f1595cdc3`。它采用相机 WB、关闭自动 WB 和自动提亮，并非历史 JPEG 的逐像素复用。历史机制能解释已有拒绝，却不能证明当前基础图会得到相同场景分数、候选区域、模型输出或分支；本诊断没有运行这项验证。

## 可复用接口与边界

| 接口 | 输入／返回 | 隔离实验的用法 |
| --- | --- | --- |
| [`correct_white_balance(rgb, scene, policy)`](/data/Project/ShotSense/src/white_balance.py:146) | RGB8 原生数组；返回 `(wb_metadata, adjusted)` | 单独 WB 核心。`policy` 由同一源图和场景证据生成。跳过／异常时可能返回同一源数组对象，调用方保存时应复制，不能原地改源 |
| [`color_lighting_candidate.correct(rgb, evidence=None)`](/data/Project/ShotSense/src/color_lighting_candidate.py:106) | 返回 `(metadata, color_base, adjusted)` | 推荐复用入口，保留它已有的近灰门槛。`color_base` 是 WB 端点；`adjusted` 还包含旧 `global_tone`，不能当作纯 WB 输出 |
| [`recompose(original, color_base, tone_plan, color_strength=1, lighting_strength=1)`](/data/Project/ShotSense/src/color_lighting_candidate.py:163) | 返回组合元数据和结果 | 两强度 0 精确返回源；WB 单独对比可设颜色 1、光影 0。它会走现有组合量化／端点流程，收据需明确调用方式 |
| [`process_photo(path)`](/data/Project/ShotSense/src/color_lighting_candidate.py:173) | 已渲染照片解码，返回元数据及 original/color_base/adjusted | 可读固定显影 PNG；不是 DNG 显影接口，不应另开一套 RAW 基线 |

`correct` 以源图拷贝开始，只在 WB 元数据 `applied=true` 时采用候选。近灰图的抽样通道差 p95<2/255 会直接保留；直接调用 WB 核心则没有这个外层近灰门槛，不能无说明地互换两条路径。若保存 `correct` 的 `color_base`，应绑定 `color_base_sha256` 和 WB 输出像素哈希；顶层 `output_sha256` 对应的是带旧光影的 `adjusted`，不能拿它冒充纯 WB 哈希。

`evidence` 允许注入，接口本身不会证明它属于当前照片。下一轮必须额外将双视图场景记录绑定当前基础 PNG 的解码像素 SHA256、尺寸、场景模型／文本版本；不能按 a2009 文件名复用旧 JPEG 分数。`recompose` 对 `color_base` 检查尺寸，不能替调用方证明颜色端点来自该源图；独立收据需补足来源链。旧 `global_tone` 计划绑定原分析源，但它与本轮 `technical_base.py` 不是同一个模块。

## 当前保护与回退的实际含义

- [本地模型加载](/data/Project/ShotSense/src/white_balance.py:22)：只用现有 CPU ONNX，核固定 revision 和模型 SHA256，线程数为 1；无下载路径。现有 [模型清单](/data/Project/ShotSense/data/external_models/deep_white_balance/manifest.json) 标为 Deep White-Balance Editing single-task AWB，保留 CC BY-NC-SA 4.0 许可及原许可证；本实验不会换模型。
- [早期保留](/data/Project/ShotSense/src/white_balance.py:153)：场景不可用、文档保护、源亮度中位数<0.06，或中位数<0.25且双视图最高照明类别都是夜景，均保持源。场景分数是相似度，不是照明概率。
- [映射与中性证据](/data/Project/ShotSense/src/white_balance.py:53)：模型从长边约 384 的预览拟合 11 项多项式；rank／条件数不支持则保留。候选中性区域要求编码亮度 0.15–0.90、通道差≤0.22、至少 128 像素且占比≥2%；源色度≥0.01、实际候选色度减少≥10%、平均纠偏向量长度≥0.003，并需至少两个象限各有 64 个候选且方向余弦≥0.5。这些是启发式区域，不是真白、灰卡或估计出的照明真值。
- [小幅调整与原生执行](/data/Project/ShotSense/src/white_balance.py:93)：先去掉编码亮度方向变化，blend=0.5，常规通道上限 0.04，肤色颜色代理处可降到 0.025；色域余量后再量化，128 行分块。肤色颜色代理会命中非肤色，也会漏肤色；这不是人脸／皮肤分割。它不是 Kelvin/Tint、物理曝光、局部混合光、降噪或锐化工具。
- [拒绝而回退](/data/Project/ShotSense/src/white_balance.py:123)：不允许新增全黑像素或新增任一 255 通道位置；最大编码亮度漂移须≤0.501 码值、最大通道漂移≤10.501 码值。模型／候选非有限、错误形状或保护失败进入 `fallback`，返回源并记录异常。外层 `correct` 的异常也返回精确源拷贝；组合执行另有最终源相对端点恢复。这里 `new_full` 指原本没有 255 而输出任一通道达 255，不是“新增 RGB 全白”。

这些保护降低了破坏风险，也会拒绝真实有用的强纠偏。尤其在暖色人工光、缺少近中性色、局部混合光或严重偏色时，现有规则可能保留问题；“没有新增剪切”不能代替“颜色更合适”的判断。

另有 [`automatic_color.correct`](/data/Project/ShotSense/src/automatic_color.py:19)，版本 `automatic-color-v2.1`。它虽复用同一模型，却使用独立场景门槛、0.65 blend、0.12 通道上限及后续阴影处理，并不调用本文件诊断的 `correct_white_balance`，也没有同样的中性改善／暖色 tint-only 判定。下一轮不能为了让 a2009 有变化而悄悄改走这条路线，或把两者统称成同一个现有 WB。

## 必须带入下一轮的已知失败

[WB v2 报告](/data/Project/ShotSense/artifacts/experiments/white_balance_v2/REPORT.zh-CN.md) 记录原 109 张诊断输入仅 18 张应用、91 张跳过／拒绝；另 5 张新公共图均未应用。全部 114 张真实输入中，`tint_only` 无通过案例，只有合成功能控制通过，不能称其真实照片效果已验证。

- a0341 室内人物即使不再被单视图近似夜景提前挡住，完整／tint 候选色度仍从 0.022137 增到 0.022515／0.022268，说明放宽场景门槛不足以解决模型方向。
- a4485 金色逆光避免了旧版去暖，收益来自拒绝不合适的 WB；a4133、a2009、a3407 同时放弃了部分去偏色收益。保留暖色不等于正确白平衡。
- a0605、a0903、a1417、a3906 仍存在有意冷／暖色被移向中性的意图问题，a1417 的近窗日落没有触发暖色保护。白花 a3423／a3690 的小幅改善也缺乏物体真实颜色证据。
- `day_portrait_dark_control` 曾触发 `Bounded WB guard failed` 并回退；不应删除这项失败或放松保护以获得非零结果。

[后续颜色／光影报告](/data/Project/ShotSense/artifacts/experiments/color_lighting_v3/REPORT.zh-CN.md) 中，50 张历史图仅 12 张施加 WB、1 张施加光影，37 张精确保留。sepia `second-people-1` 仍改变有意棕色；25MP 有非零 WB 执行，50MP 候选原样导出只证明该路径完整性，不能证明 50MP 非零 WB 效果。[另一轮 24 张诊断](/data/Project/ShotSense/artifacts/experiments/color_lighting_v4_fresh/baseline_diagnosis.zh-CN.md) 记录 WB 9 应用、12 跳过、2 回退、1 未报告，光影 23 张 identity；颜色与光影覆盖率必须分开统计。这些都是既有开发记录，不能移作当前 RAW 基础图的验收结果。

## 下一轮最小可检验设计：先做 WB 单变量

建议仅在新的实验目录中，对当前已冻结的 24 张 TRAIN RAW 基础图先预注册 8 张，沿用它们的基础 PNG、RAW SHA、13 份 TRAIN 归属证据和既有裁切，不接触专家或留出集。以下选样只依据现有人工记录，不宣称这些区域的真实颜色已知：

| 照片 | 目的 |
| --- | --- |
| raw-a2009、raw-a3663 | 强黄／混合光残留问题，观察现有 WB 是改善、无变化还是错误方向 |
| raw-a4485、raw-a3746 | 夕照与烛光暖色意图保护反例 |
| raw-a0903 | 冷雾氛围保护反例 |
| raw-a0104 | 夜景保留门槛控制 |
| raw-a0133 | 人物肤色与正常可用图保护 |
| raw-a2375 | 白花／绿叶颜色候选，避免把“接近灰”认作真值 |

1. 冻结代码、现有模型清单和 SHA、运行依赖、8 张输入、当前源图绑定的双视图场景证据及比较协议。若父任务的场景轮证据与这些基础 PNG 匹配，可原样复用；证据缺失则在新实验中明确生成并冻结，不能混用历史 JPEG 结果。本诊断不执行这一步。
2. 固定调用 `color_lighting_candidate.correct(base_rgb, evidence=该源冻结证据)`，只保存其 `color_base`，和原始基础 PNG 做两路对比；逐图保留完整 WB 状态、原因、暖色证据、候选模式／色度／空间方向、保护统计、源／端点哈希和耗时。`adjusted` 仅是函数返回的旧光影结果，不进入这次 WB 画廊，不能把旧光影收益记到 WB。
3. 原生 sRGB PNG、同位置 512 像素裁切及等尺寸预览逐一核对；独立计数新增全黑、任一 255、实际像素差和最大编码亮度／通道漂移。所有 skip／fallback 必须精确等于输入，回退保留原始原因。原始源和生产文件前后哈希相同。
4. 先在无技术提亮、无 LUT 的两路图上检查：a2009 黄偏是否实际减轻、肤色和白花是否出现新偏色、暖光／冷雾意图是否被破坏。记录“改善／无变化／变差／无法判断”及局部依据；助手自检是开发评价，不能代替用户偏好验收。未改变的强黄继续算未解决，保护成功与纠偏成功分别记录。
5. 只有纯 WB 有可见收益且保护反例可接受，才追加一条固定技术基底和一款固定 70% LUT 的组合对照。顺序明确为基础图→WB→技术基底→风格，并重新将技术计划分析／绑定到 WB 后端点；不能将原图绑定的技术计划无说明地应用于另一颜色源，也不能重复调色／光影来凑效果。

初轮不改任何 WB 阈值、blend、cap、场景标签、模型或 RAW 相机 WB。如果仍没有接受的真实纠偏，或 a2009 被相同保暖分支保留，结论应是现有固定能力对此需求覆盖不足；保留失败收据，再讨论独立的暖色意图表达或照明工具。不能通过减少保护、切换到另一自动纠色实现、改变 RAW 基线来把失败包装成改良完成。本轮 WB 暂不实施。
