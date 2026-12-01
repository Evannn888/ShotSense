# ShotSense 调色专项研究

研究日期：2026-10-18。范围：当前源码、已保留的白平衡／调色失败实验，以及作者代码和论文入口。本文只作研究，没有修改算法、旧实验、数据、默认路径或模型资产，没有重新训练或下载模型。代码行号对应研究时的工作区。

## 1. 结论与方向

最值得投入的是**把纠偏、风格与光影拆成可控制的操作，再用用户喜欢的照片证明默认选择有效**。继续增大 DeepWB 的颜色修改量，或者把全局模型换成一个更大的图像模型，均不能解决当前最核心的“这张照片的暖／冷色是不是应该保留”问题。

建议采用以下顺序：

1. 修复颜色映射的端点／量化问题；比较现有两条 WB 路线的真实得失，保留失败证据。
2. 建立一个接近恒等映射的调色基线：冷暖、绿／洋红、饱和度分别有界，肤色和原有氛围可回退；调色与光影有独立强度。
3. 在固定的光影基线上，评估“受约束全局颜色映射”是否胜过当前 DeepWB。需要学习时优先复用已有 3D LUT 表示和预测器，用符合用户偏好的目标训练，而非增加一层现成风格模型。
4. 只有在真实混合光照片上证明全局方法存在无法消除的局部冲突后，再做空间权重／区域颜色研究。mixedillWB 可作为复现参照，不能直接视为项目升级。
5. NILUT 一类连续风格表达适合后续少量风格与混合控制，不应承担自动判断真实白平衡或审美意图的职责。

这不是“所有照片都保持不变”的策略。收益要来自该纠正时纠正、需要保暖时保暖，并让用户能明确控制偏好；不能只用“少改了多少像素”证明效果。

## 2. 当前代码究竟在做什么

### 2.1 当前实验入口并非旧 WB v2 的顺序升级

| 环节 | `automatic_color.py` 当前路线 | `white_balance.py` 受限 WB 路线 | 影响 |
|---|---|---|---|
| 是否允许调色 | 两视图主体均属于人物／室内／食物／静物，且不接近日落／夜景；近灰图跳过 | 场景与暗度限制后，检查实际受限候选的中性证据 | 当前路线扩大了可见改色，但没有继承后者的证据判断 |
| 模型 | 同一个本地 DeepWB AWB ONNX | 同一个本地 DeepWB AWB ONNX | 算法方向变化不来自更好的模型 |
| 原尺寸表达 | 低分辨率输出拟合 11 项 RGB 多项式，全图同一函数 | 同样是 11 项全局多项式 | 模型预览即使有局部结果，原尺寸渲染也会被压缩成全局函数 |
| 亮度处理 | 从 RGB 差量减去显示亮度分量 | 同样，暖色保护时额外只沿绿／洋红轴修正 | 保留的是加权显示码值近似，不能称为物理曝光或严格感知明度不变 |
| 颜色幅度 | `.65` 混合，最大通道差 `.12`，约 31 个 8-bit 码值 | `.5` 混合，普通区域 `.04`、肤色颜色代理 `.025`，约 10／6 码值 | 当前路线比旧 WB 大得多；“更明显”不自动等于“更正确” |
| 人像保护 | 无独立肤色限制 | YCbCr 颜色代理，只改变上限 | 两者都没有真实皮肤语义蒙版 |
| 候选证据 | 拟合秩和条件数后即可应用 | 中性候选需降低色度、至少两个象限方向一致；暖场景只尝试 tint | 条件数反映数值可解性，不是照明／审美置信度 |
| 光影 | 映射后调用 `apply_shadow_lift` | 依调用路径由 scene／LUT 流程组成 | 当前调色候选没有联合优化高光、中间调和阴影 |

证据：当前入口的场景门控在 [automatic_color.py:30](/data/Project/ShotSense/src/automatic_color.py:30)，全局拟合和颜色幅度在 [automatic_color.py:38](/data/Project/ShotSense/src/automatic_color.py:38)，阴影调用在 [automatic_color.py:56](/data/Project/ShotSense/src/automatic_color.py:56)。旧 WB 的中性判定在 [white_balance.py:53](/data/Project/ShotSense/src/white_balance.py:53)，幅度与端点检查在 [white_balance.py:93](/data/Project/ShotSense/src/white_balance.py:93)，暖色判定及候选选择在 [white_balance.py:131](/data/Project/ShotSense/src/white_balance.py:131)、[white_balance.py:184](/data/Project/ShotSense/src/white_balance.py:184)。

因此不能把 `automatic-color-v2` 理解为“旧 WB v2 加强保护后更准确的版本”。它是另一条更激进的开发候选，当前源码自己仍标注 sepia、意图和广泛偏好未解决。[automatic_color.py:80](/data/Project/ShotSense/src/automatic_color.py:80)

### 2.2 五个最具体的瓶颈

**瓶颈 A：场景语义不能替代照明和意图。** MobileCLIP 的输出是文本与图像嵌入余弦相似度，代码明确表示它不是校准概率、照明估计或艺术意图。当前 `.02`／`.04` 近似阈值只能作为保守规则，不能解释成“98% 是室内偏色”。中心裁剪和整图两视图有利于发现不一致，但二者一致也不证明应该去暖。[scene_policy.py:54](/data/Project/ShotSense/src/scene_policy.py:54)、[scene_policy.py:74](/data/Project/ShotSense/src/scene_policy.py:74)、[automatic_color.py:33](/data/Project/ShotSense/src/automatic_color.py:33)

**瓶颈 B：全局颜色函数无法处理同色异光。** 当前原尺寸输出可写成 `output(p)=F(RGB(p))`。如果窗边皮肤与暖灯下皮肤恰好具有相同的输入 RGB，函数必须给出相同输出；它无法知道两个位置应分别保暖或去绿。普通全局 3D LUT 也有这个限制，换 LUT 表示只能改善表达、约束和速度，不能直接获得局部照明理解。[white_balance.py:47](/data/Project/ShotSense/src/white_balance.py:47)、[automatic_color.py:42](/data/Project/ShotSense/src/automatic_color.py:42)

**瓶颈 C：显示亮度保持不等于人眼明度／颜色外观保持。** `LUMA=[.2126,.7152,.0722]` 直接作用于非线性 sRGB 码值。把差量投影到该向量的零空间，可以限制该加权量的变化，但不能据此承诺线性光亮度、Lab L*、饱和度或色相不变。当前设计适合作为可重现工程约束；若实验换到线性 RGB、Lab 或 OKLab，必须把工作色域、白点、传递函数和越界处理写清楚，不能把模型输入任意改成另一空间。[white_balance.py:18](/data/Project/ShotSense/src/white_balance.py:18)、[automatic_color.py:47](/data/Project/ShotSense/src/automatic_color.py:47)

**瓶颈 D：最小二乘只检查“拟合可算”，没有检查“拟合是否忠实”。** 当前只保留秩和奇异值条件数，没有记录预览重建残差、不同色区的残差、低频空间残差、稀少颜色的外推风险。一个全局多项式可能数值稳定，却抹掉模型局部输出，或者在预览很少出现的颜色上产生错误。下一轮应把残差图与稀有饱和色验证作为诊断，不把它们单独当作照片质量分数。[automatic_color.py:42](/data/Project/ShotSense/src/automatic_color.py:42)、[white_balance.py:177](/data/Project/ShotSense/src/white_balance.py:177)

**瓶颈 E：中性代理与皮肤代理只是启发式。** 当前“中性候选”来自亮度和通道范围；米色墙、木头、雾、衣服、暖灯下的白物体都可能被选入。YCbCr 皮肤范围也会选中木头／食物，并漏掉部分肤色和混合光皮肤。不得把中性色变灰当作光源真值，也不应将全肤色强行拉向一个固定色相。[white_balance.py:53](/data/Project/ShotSense/src/white_balance.py:53)、[white_balance.py:84](/data/Project/ShotSense/src/white_balance.py:84)

### 2.3 当前输入和复现契约

- 图像算法输入为 H×W×3、`uint8`、最多 64MP 的显示 sRGB 数组；PNG／WebP 路线先做 EXIF 方向和 ICC 转换，16-bit PNG 与透明图片不支持。当前研究结论不可扩展成 16-bit、HDR、RAW 或广色域承诺。[adaptive_lut.py:45](/data/Project/ShotSense/src/adaptive_lut.py:45)、[photo_input.py:11](/data/Project/ShotSense/src/photo_input.py:11)
- DeepWB 预览最长边 384，并将宽高调整为 16 的倍数；归一化到 `[0,1]`，输入布局 NCHW，CPU FP32 ONNX；超过 16:1 的极端长宽比跳过。原作者 PyTorch 工具的默认预览尺度 `s=656`，且网络输出经过 PIL 转换再拟合；ShotSense 的 384／直接浮点路径是项目适配，应以项目版本验收，不能冒充作者完整输出像素复现。[white_balance.py:35](/data/Project/ShotSense/src/white_balance.py:35)、[原作者本地冻结工具:16](/data/Project/ShotSense/data/external_models/deep_white_balance/PyTorch/utilities/deepWB.py:16)
- 本地 DeepWB revision 为 `d70afa227c94152fd8421db75b3ee6ac06a417dc`；模型校验和固定，运行时不下载。ONNX 导出脚本对三种随机尺寸做网络层输出误差比较，不能据此证明端到端调色质量或所有尺寸／平台完全一致。[white_balance.py:15](/data/Project/ShotSense/src/white_balance.py:15)、[prepare_white_balance.py:48](/data/Project/ShotSense/scripts/prepare_white_balance.py:48)
- 原尺寸按 128 行渲染。任何新候选继续保留全分辨率、零强度为解码原图、PNG／预览／JSON 一致、可追踪模型和配方版本的契约；缩图质量和原尺寸数值检查分别报告。

## 3. 历史失败说明了什么

### 3.1 WB v2：保护有效，但没有总体调色提升证据

[white_balance_v2/REPORT.zh-CN.md](/data/Project/ShotSense/artifacts/experiments/white_balance_v2/REPORT.zh-CN.md) 的真实结果是：109 张旧输入中 18 张应用、91 张保留，5 张新公共照片均未应用 WB；实际 114 张中没有通过 tint-only 的真实案例。99 张 Expert C 参考的低频 RGB MAE 从 `0.095324539` 变为 `0.095549047`，略退化。这个差值不能推广成用户必然更不喜欢，但足以否定“更多应用 WB 就代表更好”。

逐例教训：

- `a0341` 室内人物放宽夜景门槛后仍被候选证据拒绝：问题不只是门槛太严，模型方向仍可能不对。
- `a4485` 金色逆光的收益来自拒绝去暖色，不是模型学会了正确的日落调色。
- `a4133`／`a2009`／`a3407` 的保暖会同时放弃一部分去偏色；要通过用户偏好判断取舍。
- `a0605`／`a0903`／`a1417`／`a3906` 仍有冷调、雾景、窗边日落的意图风险。“更中性”不能证明“更符合这张照片”。

这些全部应保留在开发反例集中，不应在下一版重新包装为未见验收集。

### 3.2 Quality stage v2：不能把部分改观提升为默认

[quality_stage_v2/REPORT.zh-CN.md](/data/Project/ShotSense/artifacts/experiments/quality_stage_v2/REPORT.zh-CN.md) 记录了 30 图 DeepWB／mixedillWB 对照，以及两轮各 10 张成功取得的新图。mixedillWB 单尺度候选出现局部偏蓝／偏绿、夕阳失色；后续仍发现复古棕色照片被误改的意图问题。已有目视结论来自代理，不是独立用户偏好验收。

该报告同时明确：最终 50 图端点验证失败，`indoor-1` 新增 307 个全黑像素位置，`people-5` 新增 1 个，其余 48 图通过该端点条件。本专项没有重新生成这些结果，因此使用的是已保留的失败记录，不能宣称已经修复。先分离颜色前后、光影前后和量化前后的像素统计，再做回归，才有资格比较新算法。

本轮研究的证据专项随后完成了 50 张保存输出复核及两张失败图的内存分阶段重渲染：307／1 个新黑像素在 WB base 阶段已出现，阴影阶段新增为 0；对应源 RGB 均为 `[1,0,0]`，受限浮点结果保留加权显示亮度，但三个通道均低于 0.5 码，经 uint8 舍入变为全黑；`indoor-1` 重渲染逐像素一致，`people-5` 在其他 21 个像素位置存在最大 1 码差异，因此失败机制已获实测定位，但不应宣称跨环境像素完全等价或问题已修复。[分阶段诊断记录](/data/Project/ShotSense/artifacts/research/color_lighting_2026-10-18/two_failure_stage_diagnosis.json)

### 3.3 mixedillWB 的失败不能证明整个区域方案无效

实际探针固定使用 `WB_model_p_128_D_S_T.pth`、256×256 输入、无 ensemble、无 edge-aware smoothing；输出权重双线性放大到原图，D/S/T 候选由原图和 DeepWB 合成。它只是明确的一种复现／适配配置。[PROTOCOL.md:5](/data/Project/ShotSense/artifacts/experiments/quality_stage_v2/PROTOCOL.md:5)、[probe_mixed.py:22](/data/Project/ShotSense/artifacts/experiments/quality_stage_v2/probe_mixed.py:22)

作者提供多尺度和边缘感知平滑选项，也指出已发表 decoder 的深度实现问题。本地探针保留原 decoder 行为是合理的检查点兼容选择；未来若修复 decoder，不能继续把同一检查点视为训练契约不变的等价模型。作者的 JPEG 路线本就需要合成 WB 版本，不能声称恢复原始 RAW 光源。[作者 mixedillWB README](https://github.com/mahmoudnafifi/mixedillWB)

30 张旧开发图日志的历史计时中位数：mixedillWB 约 `2.35s`，DeepWB 约 `0.56s`。这只是当时机器、诊断图片和代码配置下的比较，不是当前 Linux、20MP／50MP 或论文速度结论。原始记录：[mixed_results.json](/data/Project/ShotSense/artifacts/experiments/quality_stage_v2/mixed_results.json)、[deep_results.json](/data/Project/ShotSense/artifacts/experiments/quality_stage_v2/deep_results.json)。

## 4. 候选技术取舍

| 候选 | 优先级与用途 | 输入／训练契约 | 主要收益 | 最关键风险 |
|---|---|---|---|---|
| 明确参数、接近恒等的有界调色 | P1，作为最小基线 | 单张标准 sRGB；无需训练；用户独立控制冷暖、tint、饱和度 | 可解释、容易回退，直接覆盖轻微室内偏黄／绿 | 没有自动估光能力；参数方向正确也可能违背创作意图 |
| 现有 DeepWB，重新比较保守／激进候选 | P1，诊断和基准 | 已有 AWB ONNX；维持预览与颜色空间契约 | 无新增模型，可以定位门控、映射、强度各自的贡献 | 单一全局映射、NC 资产、意图错误依旧存在 |
| 受约束的 Image-Adaptive-3DLUT 路线 | P2，首选可学习全局调色表示 | 单张 sRGB；配对偏好目标优先；复用项目已有 256 预测器和 33³ 表渲染 | 高分辨率成本可控，可蒸馏／导出／审查 LUT | 现有预训练风格不等于用户偏好；全局限制；需训练与新验收 |
| mixedillWB 受控复现 | P3，验证空间颜色收益 | 同场景多 WB 小图＋原尺寸图；JPEG 需合成候选 | 空间权重可处理区域色偏 | DeepWB 合成误差、局部色斑／跨边界、旧检查点契约、NC |
| Revisiting MIWB，ICCV 2025 | P3，若确需区域 WB，优先研究的更新对照 | 5 种 WB 同场景图，15 通道；原生评估器按配对数据集读取 | 非线性融合，代码公开，模型规模小 | 单张 JPEG 缺少真实五渲染；非线性可越界；CPU／ONNX／项目质量未知 |
| NILUT／条件式 LUT 风格混合 | P4，用户主动风格 | 已授权的 LUT／Hald 配对；风格条件显式输入 | 连续风格表达，适合少量自然风格混合 | 不自动判断色偏／照明；外来 LUT 许可与审美未经验证 |

### 4.1 DeepWB：继续当作候选生成器，而不是正确性裁判

DeepWB 的原始任务是渲染后 sRGB 的白平衡编辑，而非普通 RAW 通道乘法。作者代码也提醒 Matlab／PyTorch 训练模型不保证完全相同输出。项目拥有冻结的 AWB 资产，不需要为下一轮实验下载新的 AWB 检查点。[作者 DeepWB 仓库](https://github.com/mahmoudnafifi/Deep_White_Balance)、[论文入口](https://arxiv.org/abs/2004.01354)

实用研究应比较三个环节：模型预览预测是否合理、全局拟合是否丢失局部结果、受限渲染是否改变了候选本来有益的方向。不能只截取“模型输出看起来好”的预览，而忽略用户实际收到的有界、量化和光影叠加输出。

### 4.2 为什么优先复用 3D LUT，而不是重新接上现成风格

项目已经有 image-adaptive 3DLUT 的隔离实现：256×256 预测输入，3 个 33³ RGB 表，全局权重合成，128 行分块；其权重没有 softmax，也没有强制凸组合。最后会 clamp，且记录越界和端点计数。[adaptive_lut.py:29](/data/Project/ShotSense/src/adaptive_lut.py:29)、[adaptive_lut.py:119](/data/Project/ShotSense/src/adaptive_lut.py:119)

作者的训练代码包含像素 MSE、平滑、单调性正则，但正则是软惩罚，不是硬保证；项目也不能由此推导输出必然在色域内、保肤色或保光照。[作者配对训练代码](https://github.com/HuiZeng/Image-Adaptive-3DLUT/blob/master/image_adaptive_lut_train_paired.py)

建议研究的是**重用表示与执行框架，学习更合适的颜色目标**：以恒等 LUT 为中心预测小幅残差，训练时约束输出色域、变化幅度、灰轴／已知肤色区域的变形和亮度泄漏；用偏好样本选择约束强度。若改成非负且和为 1 的基表权重，应重新训练并验证，不能直接给已有权重套 softmax，然后宣称保持原模型行为。

用纯调色目标训练时，光影应先固定；否则 Expert C 之类的整张后期目标可能把曝光和局部对比差异都塞进颜色函数。源／目标缩放、ICC、裁剪、位深和对齐必须一致。同场景的不同白平衡、裁剪或后期版本必须属于同一数据划分，避免泄漏。

### 4.3 对最新混合光工作的判断

ICCV 2025 的 Revisiting MIWB 提出五 WB 预设的非线性融合，并提供作者代码和检查点。作者的一个动机是受限线性融合的可达颜色范围不足；这说明区域颜色的表达能力值得研究，但不等于越自由越适合本项目。[作者项目页](https://revisitingmiwb.github.io/)、[作者仓库](https://github.com/davidserra9/revisitingMIWB)

代码输入契约很具体：C/D/F/T/S 五种同场景渲染，模型参数 `P:15`。目前 ShotSense 接收一张已经渲染的 JPEG／PNG，不能直接满足该条件。如果依靠 DeepWB 合成五版本，模型上游仍受其域偏差和 NC 许可证约束。原生推理脚本依赖配置、数据集和 evaluator，尚非接收单张文件的产品接口。[作者 data.py](https://github.com/davidserra9/revisitingMIWB/blob/main/data.py)、[config.yaml](https://github.com/davidserra9/revisitingMIWB/blob/main/config.yaml)、[inference.py](https://github.com/davidserra9/revisitingMIWB/blob/main/inference.py)

本次未加载该模型、没有本机速度、内存、ONNX 支持或 ShotSense 质量结论。只在全局基线失败被量化后，以少量离线样本验证其输入生成和边界行为；不因参数少就直接接入。

### 4.4 NILUT 适合什么，不适合什么

NILUT 用神经函数表达连续 RGB 映射，可将多个风格放进同一模型，并由 Hald 原图／应用 LUT 后的目标学习。这适合“自然、微暖、柔和”之类明确风格及混合，但没有自动估计用户想保留什么照明的能力。[作者仓库及训练说明](https://github.com/mv-lab/nilut)

ShotSense 目前只有少量风格需求，普通 3D LUT 和独立强度已能提供清晰控制。先把风格做少且做对；只有出现多风格压缩或连续混合的实际收益，再引入隐式表示。不要先拟合几十种外来 LUT，再让网络猜用户喜欢哪一种。

## 5. 许可证与兼容性清单

下表是已读取文件的资产／接口状态，不替代发布时的完整依赖和数据清单。

| 资产 | 已核实 | 尚未核实／不能推导 |
|---|---|---|
| 项目 DeepWB 包 | 本地 manifest 与 LICENSE 为 CC BY-NC-SA 4.0；作者 README 明确研究／非商业用途；ONNX 是本地转换资产 | 没有额外商业许可；转换为 ONNX 不移除原许可；网络层随机测试不等于全部端到端兼容 |
| mixedillWB | 本地及作者 LICENSE 为 CC BY-NC-SA 4.0；JPEG 路线带 DeepWB；当前探针固定 revision | 未验证所有作者配置、修正 decoder 后的训练、ONNX、当前 CPU 大图稳定性 |
| Image-Adaptive-3DLUT | 作者代码 LICENSE 为 Apache-2.0；项目有固定 revision、哈希、已有渲染实现 | 仍需逐项核对预训练权重分发依据、训练照片和后期目标的使用条件；代码许可不替代数据许可 |
| NILUT | 作者代码 MIT | 示例 LUT 的 README 写“CC 4.0”，具体变体和每个预设来源需单独核对；FiveK 图片保留原始条件，不能由 MIT 推导 |
| Revisiting MIWB | 作者代码 LICENSE 为 MIT | 检查点、LSMI 衍生图像和原始数据的完整适用条件需分别审查；没有单 JPEG 路线或项目效果证明 |

准确来源：[DeepWB 冻结 LICENSE](https://github.com/mahmoudnafifi/Deep_White_Balance/blob/d70afa227c94152fd8421db75b3ee6ac06a417dc/LICENSE.md)、[mixedillWB 冻结 LICENSE](https://github.com/mahmoudnafifi/mixedillWB/blob/6fa81ac82b1e8f3b67cfbb014d0c77adb2f2ae27/LICENSE.md)、[3DLUT LICENSE](https://github.com/HuiZeng/Image-Adaptive-3DLUT/blob/master/LICENSE)、[NILUT LICENSE](https://github.com/mv-lab/nilut/blob/main/LICENSE)、[NILUT 数据／LUT 说明](https://github.com/mv-lab/nilut#frequent-questions)、[Revisiting MIWB LICENSE](https://github.com/davidserra9/revisitingMIWB/blob/main/LICENSE)。

## 6. 下一轮调色实验建议

### 6.1 先分解问题，再比较最终照片

对同一冻结输入保存：原图、仅颜色、仅光影、颜色＋光影。每条候选使用相同的光影配方，防止亮了一点就被误判为调色更好。至少保留以下颜色候选：原图恒等、旧 bounded WB v2、当前 automatic v2、一条显式低维有界调色基线。原有失败图只用于开发；新验收照片在方法／阈值冻结后才打开。

在少量开发图上额外导出：原始 DeepWB 预览、11 项拟合后的预览、受限且量化后的预览；记录各色区残差、原尺寸端点变化、皮肤／中性局部裁切。这样可以区分模型错、拟合错、约束错和光影叠加错。

### 6.2 数据应覆盖的冲突

| 组别 | 必须出现的照片 | 需要回答的问题 |
|---|---|---|
| 真实可验证偏色 | 室内白墙／灰卡、有白色参照的人像、荧光灯偏绿 | 能否减少已知偏色，同时保留肤色与层次 |
| 有意暖光 | 日落逆光、餐厅暖灯、烛光、舞台灯 | 去黄是否破坏用户要的氛围 |
| 混合光 | 窗边蓝天＋暖灯、室内外过渡、双色照明人物 | 一边变好时，另一边是否恶化 |
| 已经正确／后期照片 | 自然白平衡、冷雾、sepia、蓝调、黑白 | 是否无必要地改变整张风格 |
| 饱和与边界 | 红衣、鲜花、霓虹、深肤色暗部、高光皮肤 | 量化、色域压缩和通道边界是否造成突变 |
| 内容多样性 | 不同肤色、食物、宠物、风景、静物 | 门控是否只在特定内容／肤色上工作 |

色卡与可验证中性用于客观纠偏；用户自己的暖光、冷调、复古照片用于偏好与氛围。两类目标分别记录，避免用一张被修成灰白的夕阳去提高所谓“白平衡准确率”。

### 6.3 指标和晋级条件

1. **数值／导出门槛**：有限值、尺寸和格式、零强度、文件／预览一致、当前承诺的新黑／满通道端点保护；统计调色与光影各自贡献。继续记录黑位／高光分位数和色域压缩比例，不能只看精确端点。
2. **颜色指标**：有中性／色卡真值时，记录正确工作空间下的色差；有人像标注时报告肤色局部变化及其分布。没有真值的白花、墙壁、雾和木头只作案例，不算白平衡准确率。
3. **偏好指标**：随机左右位置，比较“整体更喜欢”“肤色自然”“保留原光线”“是否出现局部色斑”四项，允许持平和原图获胜。至少由用户实际选择；代理目视仅用于发现问题。置信区间按照片而不是像素统计。
4. **分组门槛**：总体赢率不能掩盖日落、深肤色、夜景或 sepia 的显著退化；报告每组失败和拒绝原因。若某模式真实通过样本为 0，就标注未验证，不能用合成控制代替。
5. **推广门槛**：上述数值检查通过且新的盲评显示稳定收益，才考虑默认；原尺寸性能和当前平台另做记录。任何新阈值、工作空间或模型版本在看过验收图后调整，必须把这批图移回开发集。

## 7. 本阶段可交付与暂不做的事项

可交付的是一个问题边界清楚的下一轮实验：修端点，记录全局拟合损失，分离调色与光影，用固定候选和新的用户偏好评估做决定。若全局基线获益稳定，就优先完成全局调色；若混合光仍是主要失败，再开一项真正满足输入契约的区域 WB 实验。

本研究不建议继续堆叠原 LUT、DeepWB、混合光网络和风格模型，不以饱和度增加或中性度提高代表美感提升，也不在这条路线里安排锐化、超分或生成细节。目标是颜色关系与光线观感稳定、可控。
