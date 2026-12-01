# 胶片风格交付剂量 70%：证据报告

**状态：development、held-out 单次比较和浏览器交付验收均已完成。** 这是一项 24 张的小样本助理视觉复核，不是独立用户偏好验证；Natural 默认仍不变，也不据此批准默认推广。本文不嵌入 held-out 候选图或盲评密钥。

## 目标与交付范围

用户希望得到“类似胶片风格的网红色彩，能出片”，因此此次目标是可选择、色彩和光影方向清楚、适合分享的创意风格，不再把任务仅定义为尽量少动自然校正。保留三个明确可选预设：**暖胶片（warm_film）**、**清透胶片（clean_film）**、**青橙电影（teal_orange）**。当前可选风格的界面默认剂量为 style 70%、technical 0%；style 100%仍可作为更强的手动选项。现有 Natural 默认保持不变，风格不自动套到所有照片。

此实现复用冻结的 `film-style-v2` 像素核心。没有增加锐化、颗粒、新模型、训练流程或依赖。style 与 technical strengths 均为 0 时返回源图精确像素；style=0 而 technical>0 时，结果是源图与 technical endpoint 按 technical strength 混合。风格结果从原始源图重算，避免重复叠加调色。

## 已实现的风格设计

三个预设各自使用单调的编码亮度曲线，并在 OKLab 中调整分色调色板、色相与彩度，而不是只做色温偏移：Warm Film 使用橄榄绿、柔化蓝色与偏暖高光；Clean Film 走清冷青蓝方向；Teal Orange 将青色阴影与暖高光分开。近单色输入会抑制整组调色板偏移，以保留灰色观感，但非零强度下仍可能发生色调曲线变化，不能据此保证像素身份。肤色保护是基于颜色范围的启发式，不进行人脸识别或语义分割。色域处理沿中性方向压缩越界颜色；这不保证 OKLab 亮度或色相精确不变。

预设方向参考了 [Fujifilm NOSTALGIC Neg.](https://www.fujifilm-x.com/global/products/film-simulation/nostalgic-neg/)、[Fujifilm CLASSIC Neg.](https://www.fujifilm-x.com/global/products/film-simulation/classic-neg/) 对色调分离的公开说明，以及 [Adobe Color Balance](https://helpx.adobe.com/photoshop/desktop/adjust-color/color-corrections/apply-color-balance-and-photo-filter-adjustments.html) 的分色调色板控制。这些是设计参考，不表示复刻或匹配任何具名胶片或相机模拟。

## 为什么先前看起来变化很小

早期自然校正路径有两类限制。v3 的旧候选共复用 50 张图像：40 张被场景/意图门控限制，另 9 张 tone plan 为 identity，因此 49/50 张的光影分支未改变像素，仅 1 张应用 tone；整图仍可能受到独立白平衡分支的调整。同时曲线自身幅度也很小：其理论峰值约 3.349 个 8-bit 码值，净高光变化约 −0.070 码值，中性区没有向下取整的阶梯。默认 JPEG 路径还只使用学习 LUT 的色度差，另用轻微的手工非变暗曲线，缺少可控的中间调对比、阴影锚点与高光压缩自由度。故“几乎看不出变化”不能单独证明原图已经够好；那也可能是门控、幅度与可调自由度共同造成的。

在本次 v4 的 24 张 development 基线中，当前默认有 23/24 张发生像素变化；先前 v1 合并色彩/光影候选为 10/24 张变化、14/24 张精确身份，而其 tone plan 在 23/24 张为 identity。这些是实现行为计数，不是质量或偏好分数，且描述的是先前自然校正候选，不是当前 film-style-v2。

另一方面，公开图库或发布方 JPEG 通常已经过挑选、处理或社交平台转码，部分图像还明确带有图像软件处理记录；其相机直出与编辑历史往往未知。v4 图库中的原图因此带有明显的“已挑选/已调色图库”偏差。若输入本来已协调，额外风格的收益可能有限；这不能代表未经处理的个人照片。此偏差与保守管线是并存解释，现有材料无法将二者完全分离。

## 开发审阅能支持什么

24 张冻结 development 原图均生成了三个 style 100% 预设输出，root 的逐张审阅记录在 `../film_style_v2/PARENT_DEV_REVIEW_100.json`。这次 100% 是风格强度压力审阅，不是 24 张 70% 评估。审阅认为三种方向在整体上可辨，但也记录了具体代价：暖胶片可能把阴云染成明显琥珀色；清透胶片可能让森林、肤色阴影偏蓝青；青橙在满强度下可能削弱极暗区域纹理。部分来源本来已有强烈橙蓝或青色，继续调色收益有限。原片保留仍是合理选择。

这些记录来自 root 助理的开放标签审阅，并非独立人类偏好研究，也没有建立风格赢家。旧基线诊断同样指出旧自然校正的门控与身份结果不能被解释为“24 张原图都已完美”：详见 `../baseline_diagnosis.zh-CN.md` 和 `../film_style_v2/PARENT_DEV_REVIEW_100.json`。

## 70% 剂量校准与原生工程证据

style 70 校准仅覆盖 3 张 development 照片（portrait_skin-07、landscape_flatlight-28787309、night_dimintent-11866546）的 9 个预设输出，以及一张此前观察到的 50.33 MP 极暗区域缓存 tile。它通过缓存的 style 100 输出与原图按 `compose(style_strength=0.7)` 相同的 uint8 blend 生成，没有重新运行九次全图处理。夜景样本中新零通道比例从 style 100 下约 11.69% / 41.53% / 63.63%（暖 / 清透 / 青橙）降到 style 70 下约 3.02% / 3.02% / 3.02%。最坏青橙 tile 的新红通道零值由 262,128 降为 0。该局部结果不能外推为整张 50 MP 图在 70% 的全局保证；style 70 也没有在 50 MP 全图上完整重渲染。

独立进程的原生工程测试使用一张 8192×6144、50.33 MP JPEG，分别对三预设做 strength 0 身份检查和 strength 100 原生 PNG 编码/解码。源文件 hash 未变；零强度精确还原；三个 PNG 均尺寸不变、带 sRGB 标记且解码像素精确匹配；没有新增全黑像素位置或 255 通道。单通道变成 0 的情况已单独计数，不能误写成没有通道裁切：暖 / 清透 / 青橙新增零通道分别占源非零通道 2.381% / 0.663% / 7.266%。尤其青橙新增红零通道约 20.590%，root 检视最坏 tile 后确认极暗纹理会受损；这正是采用 70%默认剂量而把 100%保留为强手动效果的依据之一。收据与限制详见 `../film_style_v2/ENGINEERING_AUDIT.md`、`../film_style_v2/dose70_dev/dose70_validation.json` 和 `../film_style_v2/native/`。

## 自动化验证

`film-style-v2` 独立契约测试为 **11 passed**。聚焦集成测试为 **62 passed、9 failed**；这 9 个 node ID 均精确匹配已验证的 pre-change Linux snapshot 失败项（1 个 macOS LUT dylib、7 个 macOS RawTherapee 可执行文件、1 个 WB golden 像素量化差异），不属于新回归分类。早期 macOS 环境的通过记录仅作跨平台历史。完整对照见 `../film_style_v2/focused_failure_comparison.json`。

## Held-out masked review

按冻结的 style 70% / technical 0% 配置完成了 24 张比较，并在 root 封存 A–E 标签遮蔽复核后才关联路线名。照片已在独立 source-only 阶段看过，且颜色方向可能容易辨认；这些结果是助理在小样本上的审美记录，不是严格盲测、统计显著性、技术真值或独立用户偏好。

六次单一路线偏好为：原图 0、current default 1、warm_film 2、clean_film 0、teal_orange 3。另有 18 次并列，路线参与次数分别为原图 7、current default 2、warm_film 7、clean_film 14、teal_orange 14；这些并列不算胜出。三张黑白/灰阶控制（portrait_skin-04、backlight_highcontrast-38908629、night_dimintent-39040880）单独作为控制，不记为彩色风格胜出。另有近灰的风暴海景 `landscape_flatlight-15619266`，其源图色彩画像标记 `near_monochrome=True`（`f025=0.00155127`、`f060=0.00001134`），因此实际抑制了整组调色板偏移；审阅者认为仅凭成片难以判断是否应提亮浪纹。这体现了当前近单色保护的取舍：它能避免把灰景染色，但对低彩度且仍含颜色的场景可能过于保守，适合作为下一 development cycle 的问题，不在本轮 held-out 后调参。source-only 原片评语分类为 5 张“already good”、1 张“needs improvement”、1 张“uncertain”、17 张“intentional”；这些是助理视觉分类，不是客观或技术真值。

具体选择依赖原片意图。Teal Orange 在 `indoor_mixedlight-18243139` 的单一偏好来自暖窗光与青色阴影的分离；在 `backlight_highcontrast-6567785`，冷暗树林与金色光束也形成清楚的电影式分离。Warm Film 在两张人像各获一次单一偏好，评语提到暖冷协调、肤色可读和奶油暖调，但其中一张脸很小，不能据缩略图判断肤色细节优势。相反，Warm Film 在 `landscape_flatlight-37105512` 被回避，因为云层和水面都偏灰黄褐，层次和清晰色彩分离不如较冷方案；Teal Orange 在已很浓的橙红日落 `sunset_warmintent-111755` 也被回避，意见认为海面更蓝更黑且缩图层次稍弱。另一个反复出现的当前默认问题是暗部提亮呈灰雾、颗粒更明显，例如 `night_dimintent-33046835` 的建筑夜景黑位变弱。这些是逐张视觉取舍，不代表全体照片或真实光线的普遍改善。

首个 held-out harness 尝试因 import/schema 问题中止并保留失败收据。恢复时复用了首张已保存的五个 native PNG，只重建报告所需分析计划，没有重跑该图候选；其余 23 张各处理一次。第一次 route-join 摘要因空格分隔的多路线答案解析错误而归档到 `heldout_run/blind_review/failed_join01/`。修正后由 root 在封存复核之后读取映射并关联路线，独立校验 24 行、72 个路线字段，原始 masked CSV 哈希未变、复核意见未改。

## Native QA 与交付验收

独立 native artifact QA 对 24 张图的 120 个 PNG（其中 72 个为风格输出）通过文件哈希、解码像素哈希、原图 production decode、native 尺寸与 uint8 RGB、sRGB 标记及源相对端点计数核验。新增全黑像素位置和新增 255 通道值均为 0。新增单通道零值仍然存在；定向检查最暗夜景中的 Clean70 和 Teal70 发现，新变为零的正值通道都来自源值 1，没有源值大于 1 的样本被压到零。该单图红通道比例分别为 Clean70 占全图 11.004%（占源非零 R 的 12.985%）、Teal70 占全图 12.880%（占源非零 R 的 15.198%）。因此不能宣称 70% 保留了所有暗部细节或完全没有通道裁切。该单值量化现象也不消除 style 100% / 50 MP 工程检查中记录的更强青橙暗部风险。

应用浏览器验收覆盖 UI amendment 前的六组 PNG/JSON 导出对，以及 amendment 后的两组 PNG/JSON 导出对；另有一张 Warm70 返回 A 复验 PNG 和一张通过尺寸/ICC 检查的 Warm70 JPEG。用例覆盖三种 70% 风格、Teal100、style0/technical0 精确源图端点、style0/technical100 endpoint、预设切换和导出。UI amendment 前 app SHA 为 `cc7c22f13d0eb5162edffe78b090f2c26cfb89a338eabe444b6790ca1ccecafd`，后为 `7576938deadbb48009da2ded554a3354bd4ce705127fa62795add399894b9fa7`；冻结的风格像素核心 SHA `11486b89ff116882cef6ce5d6ca86bb662dfd940d959ce6bfde5a748befe12dc` 未变，聚焦测试为 2 passed。换图前 A（portrait_skin-07，1844×2305）设为 technical25/style100；切换到 B（portrait_skin-02，4975×3395）后，旧 UI 会让 slider 强度残留，但 B 已按旧强度正确重新处理，并非继续显示 A 的旧结果。修复后 B 与返回 A 均重置为 technical0/style70；返回 A 的 PNG 字节与先前 Warm70 完全一致。详见 [应用浏览器验收收据](../film_style_v2/browser_20261020/browser_acceptance_receipt.json)、[上传重置 amendment 收据](../film_style_v2/browser_20261020/upload_reset_failure/ui_reset_amendment_receipt.json)、[最终比较截图](../film_style_v2/browser_20261020/final_warm70_compare.jpg) 和 [设置截图](../film_style_v2/browser_20261020/final_warm70_settings.jpg)。

IAB 实际打开交付图库并确认 24 个案例区块、120 个图像元素；首行五张图实际载入且保持 2618×3321 原生尺寸，点击原生中心裁剪后观察到 1280×280 像素图，返回图库并标记 Deliverable。浏览器未强制加载全部 lazy 图片，但独立文件审计确认 120 个链接文件均存在。裁剪视图按原生像素 100% 显示，底层交付仍是 style 70% / technical 0%。最终浏览器收据、截图和可访问性状态文本记录在 [图库浏览器验收收据](gallery_browser_acceptance_receipt.json)、[截图](gallery_browser_proof.jpg) 与 [AX 记录](gallery_browser_proof.ax.txt)。

完整证据链接：[held-out gallery](heldout_delivery70_gallery.html)、[run receipt](heldout_run/run_receipt.json)、[24 张封存复核收据](heldout_visual_review_receipt.json)、[封存后的 joined review summary](heldout_run/blind_review/parent_style_review_summary.zh-CN.md)、[join 独立核验](supervisor_post_join_verification.json)、[120 PNG native QA](heldout_run/heldout_native_artifact_qa.json)、[新零通道 floor 诊断](heldout_run/zero_channel_floor_diagnostic.json)、[UI/browser 与源资产完整性审计](supervisor_independent_artifact_integrity_audit.json)。

当前可选风格交付、单次 held-out 比较和浏览器验收门控已通过；Natural 默认不变。更广泛的独立人类偏好与跨场景默认推广仍未验证。若要调整风格，下一步应回到新的 development cycle 形成并冻结候选规则，再使用新的独立评估集，不对本轮 held-out 调参。

