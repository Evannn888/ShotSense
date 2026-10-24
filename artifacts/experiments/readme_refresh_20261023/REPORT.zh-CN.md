# README修订与真实对比图

已重写英文与中文README，按当前功能、实际效果、启动方法、限制和研究记录组织。旧文档原字节保存在本目录的README.md.before及README.zh-CN.md.before，不覆盖任何历史研究证据。

修正了过时或混淆的内容：Linux下RawTherapee/DNG路径未适配；Photo style实际入口是Automatic→Photo style→Choose a look；现有风格70%／技术0%与新离线LUT候选不同；Manual exposure／Legacy近似导出上限1600px，不把全部模式写成原尺寸；直接保存的位置属于服务端电脑；旧测试数与浏览器状态不作为当前全面验收结论。中文README不再以迁移目录统计及SSH机器配置作为首页。

新增4张README实图：a0133原图／手动加强／加强+Portra40070三列，a0072原图／手动加强，a0472原图／加强+Portra40070，a0903原图／WB-only负面气氛代价。共9个已保存预览输入，4张JPEG合计946,440字节，等比缩小排版、无裁切或放大；quality90、4:4:4及sRGB。没有新RAW显影、WB／明暗／LUT推理、重调色、锐化或生成细节。完整原尺寸图片继续保留本地。

逐图来源、输入preview/native/record哈希、输出尺寸／哈希和排版位置见[图片清单](../../../docs/readme-assets/manifest.json)；SOURCES.md及6份来源／许可文本随图提供。保留两份FiveK研究原许可，逐图Adobe与AdobeMIT映射仍未知；a0472按DNG元数据署名Mark Beckelman，其余个体摄影者未确认。第三方LUT不是官方认证，WB反例不写成成功。

主助理已实际看全部4图，独立助理也实际逐图看过，未见版式新增裁切、拉伸、文字重叠或自动／默认误导。英中文案由另一位助理按源码独立核对，4项必改已修正，最终无新增必改项。独立图审唯一非阻塞问题是SOURCES中a70% blend缺空格，已通过构建器修正；4张JPEG字节保持不变，评审仍适用。

静态文档核验54个本地Markdown链接全部存在，英中引用同4图，图片哈希／尺寸／ICC一致，108个运行／应用／测试／脚本文件哈希未变。reproducibility_check.json保留确定性重建和空格修正记录，verification.json保留最终文件身份。没有为这次文档修订重跑全项目测试或模型质量评估，也没有把旧WB最终画廊复检标为已完成。

相关文件：根目录README.md、README.zh-CN.md；docs/readme-assets/；本目录before_manifest.json、build_readme_assets.py、reproducibility_check.json、verification.json、independent_document_review.json、independent_asset_review.json。
