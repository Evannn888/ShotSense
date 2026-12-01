# 色彩与光影“变化很小”的代码归因（只读）

日期：2026-10-19。范围：核对 `ANTIGRAVITY.md`、`SHOTSENSE_MASTER_PLAN.md`、`COLOR_LIGHTING_RESEARCH.zh-CN.md`、v3 报告/冻结配置，以及本次实际 `automatic_color`、`global_tone`、`color_lighting_candidate`、`white_balance`、`scene_policy` 与 Streamlit 默认/实验入口。未处理新鲜验收照片、未编辑生产代码、未调整参数；统计只读取既有 50 条 v3 开发/回归记录。

## 结论

现有证据不能支持“原片已经很好，所以小变化足够”。它能明确支持的是：v3 候选在代码上相当保守，尤其 tone 有 40/50 张被场景保护规则直接锁成恒等，另外 9 张没有通过狭窄的暗度/高光直方图门槛。颜色通路另有中性候选不足、模型提议未改善中性代理、夜景/文件保护与量化/界限回退等拒绝原因。具体被拒候选在新鲜照片上的偏好和正确性仍未知。

还需区分产品入口：高级选项中的“Use improved automatic color (experimental)”默认关闭；默认 JPEG 自动流程仍走 `src/lut_natural`。`Color and lighting` 又是该实验下的第二层显式选择。因此默认流程看起来变化少，首先可能是用户根本没有启用实验候选。路径见 `app/streamlit_app.py:555-563, 606-635`。

## 50 条旧开发日志的量化

| 项目 | 实际观察 | 归因 |
|---|---:|---|
| 颜色单项改变 | 12/50；38 张逐像素恒等 | WB 候选通过数，不是审美通过率 |
| 光影单项改变 | 1/50；49 张逐像素恒等 | 40 张被场景门控；9 张分布门槛不满足；仅 `people-3` 触发 |
| 颜色+光影改变 | 13/50；37 张逐像素恒等 | 12 张 WB + 1 张 tone，且这一条 tone 也在不同照片上 |
| 联合输出端点 | 新黑/新满位置均为 0 | 工程安全检查，不证明图像更好 |

WB 元数据归因：25 张 `no_supported_neutral_improvement`，4 张 `two_view_dark_night_retained`，3 张 `insufficient_neutral_candidates`，2 张 `near_gray_source`，12 张通过 `consistent_bounded_neutral_correction`。另外 4 张在 WB guard/候选拒绝阶段有 `Bounded WB guard failed`：`fresh-backlight-1`、`fresh-indoor-1`、`people-3`、`sunset-2`；该处理被安全回退/拒绝，不能把它误读为“模型认为无需调整”。四条中 `people-3` tone 仍独立生效，所以光影与颜色两阶段应分别统计。

Tone 元数据归因：22 张 `uncertain_lighting_preserved`、11 张 `sunset_silhouette_preserved`、7 张 `night_scene_preserved`、9 张 `no_clear_global_tone_need`，1 张 `low_median_and_limited_highlights`。代码在有 sunset/night/uncertain scene evidence 时先返回 identity；否则只有编码亮度 q50∈[0.06,0.17)、q90<0.82、近满值比例<0.005、暗区(<0.18)占比>0.45 才建议曲线。这些是明确的手写门槛，不是训练学出的用户偏好。

## 学到的提议、手写拒绝与强度边界

- **学习组件**：DeepWB ONNX 预测低分辨率显示 sRGB 的白平衡/色度目标；MobileCLIP2-S0 生成两视图场景相似度。代码自身明确相似度未校准，不能当作照明真值、白平衡置信度或创作意图。
- **手写证据和拒绝**：`white_balance.py` 使用假定中性候选、象限方向一致性、暖色/日落保护、深暗夜景保护、文档保护、肤色颜色范围代理、光度不变、黑/满值/最大码值改变量检查。候选模型输出如通过也只被映射到低分辨率全局多项式，再做全局色度调整。没有人脸/中性物体语义分割，也不能按区域区分混合光。
- **tone**：`global_tone.py` 是手写源统计门控和 10 锚点单调曲线；v1 的非恒等曲线只设置阴影 +0.010、中间调 +0.014、高光 shoulder 压缩 0.018。它不估计主客体意图，也不提供独立全局曝光、对比度或“亮背景压缩”的可选候选搜索。
- **历史强度**：v3 50 张比较在强度 1.0 重组，所以不能用 UI slider 没拉高解释这些精确恒等。内部 WB 提议经 0.5 blend，通道改变量 cap 0.04、肤色代理 cap 0.025，并受每像素色域余量及亮度/端点 guard 限制。若当前用户把 slider 调低，则当然会再减弱，但不是冻结比较的原因。
- **联合算法**：候选先在源图推理/计算一次，再把 `color_strength` 用于源图与固定 WB 端点的混合，后续应用固定 source-bound tone 曲线；异常安全回退源图。v3 输入在比较时两 strength 都为 1.0。

## 默认路线与风险等级

1. **高确定性：实验不是默认**。默认自动 JPEG 仍为原 `lut_natural` 工作流；必须启用改进颜色，再选 `Color and lighting` 才进入 v1 candidate。这直接解释用户在默认按钮上看不到这组新能力。
2. **高确定性：tone 明显存在覆盖不足**。50 条旧图里只有 1 张触发；该系统主要能给轻微阴影/中间调提亮和轻肩部压缩，没有独立处理部分逆光“暗主体 + 亮背景”的组合候选。扩大覆盖有真实技术依据，但应由新照片偏好验证强度和误伤率。
3. **中等确定性：color 有拒绝率高的显式证据门槛**。50 条只应用 12；25 条因中性改善代理拒绝，另外多条因证据数量、近灰或夜景拒绝。单从统计不知其中正确拒绝与漏调比例。
4. **中等风险：有意氛围与场景分类冲突**。夜景/日落门控基于两视图相似度启发式，能保留意图，却会阻止用户本可能喜欢的可读性调整；DeepWB 与中性代理本身也可能影响有意暖色/sepia。报告已有 `second-people-1` sepia 仍改变的反例。不能靠移除所有守护来修复。
5. **中高风险：fallback 确实造成完全不变**。WB guard 的四个记录明确没有产生合法候选；应检查失败指标、仍可用的 tone 分支及阶段性原因，而不应计作来源已良好。

因此当前合理判断是：**v3 输出少变化主要有可观测的算法门控原因，尤其 tone；“已够好”尚无独立视觉偏好证据。** 同时不能反向宣称所有未调照片都应该改，必须对新鲜图保留原样候选，比较增加候选后偏好净收益。

## 给下一版的有限候选建议

建议在开发集冻结、独立于 v1 的 `v2` source-bound 候选，而非直接抬高所有 slider 或删除场景守护：

1. 保留 exact identity / v1 现行 tone / v1 WB 的基线；追加少量确定性光影候选：中间调轻 lift、保高光 shoulder 的联合曲线，以及在高亮区确有余量时的更明确 shoulder/contrast-rolloff。候选只按源统计生成，所有曲线黑白锚定、严格单调、斜率有界，执行继续共用 RGB 增益与最终端点回查。
2. 对 night/sunset/uncertain 不作硬性禁止一刀切：将其改成“候选可生成但默认强度更低/需更强暗部证据”的保守策略，并始终提供 exact identity；不以场景相似度直接决定风格，也不一律增亮。对夜景保黑位和高光保护，对夕阳保色彩关系。
3. 颜色侧先输出解释性诊断而非放宽 gates：把提议的方向/幅度、中性代理改善、区域象限一致性、暖色保护、最大改变量、量化/通道界限逐项记为接受/拒绝原因；再用 fresh indoor/people/backlight 等样本判断哪些保护误拒。有中性色或官方配对目标时，可作方向性旁证；FiveK expert edit 可做有域差说明的参考目标，不可当个人偏好真值或照明真值。
4. 不加入饱和度普遍提升，不把中性代理改进当作审美胜出，也不加锐化/模型/依赖。若候选增强造成光晕、肤色跳变、色相漂移或新黑白端点，逐张保留失败证据。

## 回答“原图已好还是规则过保守”的新鲜照片判别

对一批之前未使用的新照片冻结输入清单，按人物/室内偏色、逆光、阴天景观、夜景、日落/有意暖色分层；对每张保存原图、当前默认、实验 v1、提案 v2 与组件消融（color-only/tone-only/joint），所有比较来自同一解码与原图。建议随机化左右位置并隐藏名称，记录“保留原图 / v1 / v2”、更自然/肤色、主体可读性、场景氛围、明显过度及失败类型；分层报告偏好、无差异、伤害比例和具体差值，而非只报整体平均。实验前冻结门槛和候选，不用验收照片回调。

可量化佐证包括逐图/分层的精确 identity 比例、被规则挡下的提议数、有效非恒等变化分布、亮度 q10/q30/q50/q90 与高光裁切、黑位/新满值、灰阶色偏/中性候选残差、皮肤代理色相变化、自然区域 hue/chroma 变化，以及两视图场景证据冲突。它们解释“改了什么”和“为何没改”，不能替代偏好判断。已有 FiveK 或其他 paired-reference 只适合作为另一个目标接近度对照：编辑目标会包含专家风格、风格师身份和域差，不能直接回答日常用户更喜欢哪张。

若新照片上 v2 在需要调整分层偏好改善、在已正常/有意氛围分层大多偏好原图且伤害不增加，说明当前规则可更有针对性地放宽；若变化增加而盲评不改善或氛围/肤色伤害上升，则小幅/恒等本身有价值。应报告区间与每类分母；单一小样本比例不宜决定默认推广。

## 可核对位置

- 入口默认/实验选择：`app/streamlit_app.py:555-563, 606-635`
- 颜色候选安全回退、端点保护、独立强度重组：`src/color_lighting_candidate.py:34-94, 97-151`
- 白平衡模型、neutral/warm/skin 代理与边界：`src/white_balance.py:32-61, 90-116, 140-213`
- 场景限额（用于旧 automatic-color 路径）：`src/scene_policy.py:68-108`
- tone 场景限制与暗度/高光统计：`src/global_tone.py:20-44, 62-100`
- 默认实验颜色路径和旧阴影路线：`src/automatic_color.py:24-73`
- 50 张计数明细：`v3_no_change_attribution.json`
- 已复用照片状态与视觉观察：`artifacts/experiments/color_lighting_v3/REPORT.zh-CN.md`

此审计仅说明 v3 的机制与复用开发日志。没有运行新照片，也没有建立 fresh acceptance；v4 fresh 对比仍需独立冻结数据与用户/评审偏好记录。

## 补充：默认路线与 UI 现场证据、v1 曲线实际幅度

这部分补充修正先前对 UI 状态的静态推断。真实浏览器记录应高于源码对预期状态的推断：在 2026-10-19 的浏览器验收中，`backlight-1` 的整体强度设为 0 后，上传第二张同名 `decoded.png`，整体强度仍为 0；从 `Automatic` 勾选实验并切到 `Color and lighting` 后，界面仍显示旧结果，需要手动点 `Process image` 才看到候选。证据见 `artifacts/experiments/color_lighting_v3/browser_20261019/REPORT.zh-CN.md` 与同目录下载收据。静态代码在 workflow、checkbox、mode selectbox 和 upload 上设置了清除回调，attempt 也绑定部分文件/候选身份，但这些机制没有在已记录交互里保证切换后立即呈现新结果；“strength 会自动恢复 100”或“切换模式总是刷新当前结果”均不可成立。以新鲜照片诊断算法时，必须从 `run_job` / worker 直接得到各路线图片和元数据，不可仅依赖当前 UI 屏幕；同时另记 UI 实际展示了哪条路线、strength 和源 hash，以辨别结果陈旧/强度残留与算法本身的恒等输出。

默认 JPEG automatic 走 `src/lut_natural.process_jpeg(scene_aware=False)`，先执行 `src.adaptive_lut.adjust_rgb` 生成全局 learned LUT，再将预测色度以采样 p95 导出的 `color_strength≤0.35` 混回；另有统计 tone_lift `0–0.15` 和 q30/shadow-fraction 推得 0–0.75、5%量化的 shadow lift。此路径普通默认模式没有 scene identity gate。历史 v3 记录里“default”逐图有 49/50 改变、均值 577,487 个像素位置改变、均值绝对 RGB 码值差中位数 6.808（平均 7.370）；但 `evaluate_development.py` 载入冻结的旧 `default.png` / `current.png`，不是当下 `process_jpeg` 的重新执行，因此它只支持历史对照图确实普遍变化，不是当前默认路线的新鲜测量。当前路线需要在 fresh set 上用固定源 hash 单独跑 `run_job(..., color=True, scene_aware=False, lighting=False)` 后报告变化率及变化幅度。

v1 tone 的控制量不能直接当作亮度 boost 百分比。按 `global_tone._curve(0.010,0.014,0.018)` 的十个固定锚点和实际 piecewise-linear 执行曲线计算，输入 encoded luma 的净输出变化如下（灰阶码值差按归一化差乘 255）：

| 输入 luma | 净映射变化 | 说明 |
|---:|---:|---|
| 0.02 | +1.691 code | 第一锚点间的提升；黑点仍固定 |
| 0.08 | +2.352 code | 阴影基函数约 +2.132，midtone 再加约 +0.221 |
| 0.20 | +2.686 code | 阴影 + 中间调共同作用 |
| 0.38 | +3.179 code | 中间调开始主导 |
| 0.58 | +3.349 code | 最大净提亮 |
| 0.78 | +1.164 code | shoulder 基函数约 −0.286，但 midtone 仍 +1.451 |
| 0.92 | −0.036 code | 净映射首次低于 identity，已非常小 |
| 0.98 | −0.070 code | 最大绝对高光下压，远低于一个 8-bit code |
| 0 / 1 | 0 | 固定黑白锚点 |

未量化的 piecewise curve 单调，分段斜率范围约 0.957–1.332；0.58–0.78 与 0.78–0.92 的局部斜率小于 1，表示对比度 rolloff，但并不等于明显暗化高光。midtone 在 0.58 的正向变化约 3.349 code，掩盖了肩部系数的实际幅度；负向绝对输出仅发生在约 0.916–0.98。对所有 256 个 8-bit 中性灰阶值逐个应用锚点线性插值并 round-to-nearest：39 个输入值不变，其余 217 个值提升 1–3 code；没有任何灰阶值被量化降低。色彩像素经共同 RGB gain 的单通道变化还依赖原始 RGB 和通道 headroom，因此此灰阶统计只解释 tone 曲线，不代表真实图像逐像素变化。

这说明 tone 的低触发覆盖（50 张仅 1 张满足场景和直方图条件）与触发后的幅度偏小是两个独立限制：仅放宽 gates 会应用一条主要提亮中间调、几乎不压暗高光的曲线；若目标包括逆光主体/亮背景整理，还需让候选表达能力提供有证据支撑的 midtone/highlight 联合变化，并按新图 preference 验证，而不能假设提高触发数即可解决。

## 有界参考：自动调色的控制维度与曲线输入域

[Adobe Lightroom 的 Auto Settings 文档](https://helpx.adobe.com/lightroom/mobile/adjust-light-and-color/apply-auto-settings.html)描述自动设置会联合调整 Exposure、Contrast、Highlights、Shadows、Whites、Blacks、Saturation 和 Vibrance。当前 v1 候选的 tone 主要由一条轻微中间调抬升/极小高光肩部曲线表达，颜色阶段以 WB chroma 修正为主，因此它缺少若干独立、可解释的全局控制自由度。这只是产品/控制面覆盖的对照，不证明加入这些控制后结果更好，也不支持把饱和度普遍调高。

[darktable sigmoid 文档](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/sigmoid/)把该模块说明为线性、scene-referred 工作域中的 tone mapper，并讨论中间调、对比度与 skew 的控制以及 RGB ratio 处理中与逐通道处理不同的色相行为。ShotSense 的 JPEG 输入已是显示编码、已 tone-map 的 sRGB；不能将该线性 RAW/scene-referred 曲线直接当作 JPEG 的曝光（EV）映射。最多把“中间调、对比度、亮部 rolloff 分开控制”的结构作为候选设计参考，再按 JPEG 域重定义和验证。

两份参考均非 ShotSense 新照片效果、偏好、EV 正确性或默认推广证据；不据此采用 Lightroom 的自动策略或 darktable 的 sigmoid 实现。
