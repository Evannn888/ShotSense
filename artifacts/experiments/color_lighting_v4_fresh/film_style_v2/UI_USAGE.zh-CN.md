# ShotSense 风格选择与导出

在 Automatic 的照片上传面板中选择 **Natural、Warm Film、Clean Film** 或 **Teal & Orange**。Natural 保持现有 Automatic 默认结果。其余三种是用户显式选择的显示风格；选择风格后会从原片和已缓存的 Automatic 技术端点重新合成，不会把前一次风格结果继续叠加，也不会因夜景或日落场景而自动取消。

风格模式默认 **Style strength 70%**、**Technical correction strength 0%**；新照片会重置为这两个值，100% 仍可手动选择以获得更明显的风格效果。100% 表示效果更强，不代表质量更高。Warm Film 倾向暖色与橄榄绿，Clean Film 倾向清透青蓝，Teal & Orange 倾向冷暗部与暖亮部。

两个强度互相独立：两者都为 0% 时输出原片；Style 为 0% 时只保留按技术强度混合的 Automatic 校正；Technical 为 0% 且 Style 大于 0% 时只施加所选风格。因此，风格强度为 0% 只表示关闭风格本身，若技术强度仍大于 0%，最终图像仍会包含技术校正。

风格处理仅用于已渲染照片。DNG 保持原有 Natural RAW 流程；批量处理和默认 Natural 行为也保持不变。切换 Natural 会返回原来的 Automatic 调整强度控件。

PNG 导出保留当前原始像素尺寸；JPEG 是带 sRGB ICC 配置的高质量分享副本，采用有损压缩。配套 JSON 记录所选风格、两个强度、源图和输出像素哈希、技术端点及 PNG 导出哈希。JPEG 像素不承诺与 PNG 逐字节相同；它应表达相同风格与强度设置。

这些选项是本地确定性图像变换，不是新训练的模型，也不声称模拟某个品牌或特定胶片乳剂。胶片风格是视觉方向，不表示增加颗粒、锐化、伪造纹理或补出不存在的细节。当前开发集、留出集和浏览器验收仍在进行中，本文只说明界面和导出的设定，不代表审美验收已通过。

浏览器下载的 PNG、JSON，以及可选的 JPEG，可以用 `film_style_v2/browser_20261020/verify_film_style_export.py` 对照同一源图和当前 Automatic 技术端点复核。校验器按 JSON 技术端点记录的 CPU/CUDA 设备重放 Automatic，并核对端点哈希；设备不可用或输出哈希不一致时会明确失败，不把跨设备差异当作通过。校验器要求 PNG 与从 JSON 强度重合成的像素完全一致。提供 JPEG 时，还会检查原生尺寸与 ICC 配置并报告有损误差；未提供时 receipt 明确记录 `not_provided`。它生成的 JSON receipt 记录设备重放信息、输入与输出文件哈希。
