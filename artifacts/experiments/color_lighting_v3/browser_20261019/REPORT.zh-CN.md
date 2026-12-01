# 调色与光影候选：浏览器验收记录

日期：2026-10-19。父 agent 在同一个 IAB 浏览器中通过标准导航创建了新的 HTTP 标签页 `ShotSense`（tab 3），打开 `http://127.0.0.1:8501/`。元数据清单中的旧 `data:` 标签页没有打开或读取；该标签是否为最初拒绝操作的目标无法确认。未改浏览器权限或应用源码。新标签页访问成功只证明本次正常导航可用，不能单独证明此前 URL 策略拒绝的根因。

本次只做本地 UI/文件导出验收，使用两个已反复用于开发/回归的 fixture；它们不是新鲜质量验收照片，也不支持审美偏好、默认推广或整体质量提升的结论。冻结 fixture 文件 SHA256 在 `fixtures.json`，验收结束后两文件仍与冻结哈希一致。

## 拦截排查

只读浏览器元数据中原选中 IAB 有 tab 1（HTTPS）和旧 agent tab 2（`data:`），没有 URL 与 ShotSense 本地应用匹配的标签。静态检查确认当前 localhost origin 不在会话拒绝列表、全局配置允许该 origin；已安装的 scheme checker 接受 `http:`/`https:`、拒绝 `data:`。当前 `getTab({url})` helper 对 URL 做精确匹配，无匹配时会在绑定或读取标签前报 `Tab not found`，不会退回选中标签。旧失败日志没有保存被 checker 实际评估的 URL，因此仅凭该错误无法确认拦截根因，也不能把旧 `data:` 页面归因成确定原因。

后续按用户授权在同一 IAB 中以正常浏览器 API 创建同协议/主机/端口的新 HTTP 标签，ShotSense 正常打开；旧 `data:` 标签仍未读取，也没有改权限。该成功路径是恢复结果，不是对原拦截根因的证明。当前轻量 agent 自己的 CUA 会话只暴露 Chrome 扩展且无 IAB 标签，因此父 agent 执行了真实 UI 导航、上传和下载验收；轻量 agent 对收到的下载文件与源文件做了独立本地复核。静态诊断详情：[report.md](../../../../.local/runtime/browser-protocol-diagnosis-20261019/report.md)；独立静态复核：[independent-static-review.json](../../../../.local/runtime/browser-protocol-diagnosis-20261019/independent-static-review.json)。

## 浏览器交互

- `backlight-1` 首先在 **Automatic (recommended)** 且改进颜色 checkbox 关闭时完成处理，界面显示 960×720 Original/Adjusted。勾选实验颜色并选择 **Color and lighting** 后，若仍显示之前结果，需要点击 **Process image** 才会切换当前结果。
- **Color strength** 和 **Lighting strength** 默认各为 100。整体 **Adjustment strength** 会跨上传保留；第二张照片上传后，整体强度仍为前一张设置的 0，验收中将其恢复到 100 后才下载全强度结果。
- 滑杆每次改变后，已准备的浏览器下载按钮消失，**Other download options** 收起；重新准备当前 PNG 后，PNG 和 JSON 下载按钮出现。键盘 Home 没有改变滑杆值；ArrowLeft 按 5 点步长改变 Color strength。
- 检查了两张图的居中 320×320 原尺寸局部。`backlight-1` 位置为 x=320,y=200；`people-3` 为 x=320,y=160。截图 [backlight-full-controls.jpg](backlight-full-controls.jpg)、[people-visible-native-crop.jpg](people-visible-native-crop.jpg) 和 [people-final-comparison.jpg](people-final-comparison.jpg) 保存了控件、真实局部图、以及最终全图 Original/Adjusted 比较。
- 应用提供 **Save PNG to Downloads** 主要按钮，以及 **Other download options → Prepare PNG download → Download full-resolution PNG / Download adjustment JSON** 浏览器下载路径。两种 UI 路径分开记录。主要按钮报告保存到 `/home/evan/Downloads/shotsense-color-lighting-candidate-v1-s100-960x640-014bf0de.png`；该路径和浏览器下载的全强度 PNG 相同，SHA256 匹配，不能据此声称产生了第二份不同内容的文件。

## 六组浏览器下载

所有 6 组均由浏览器下载事件取得，每组 PNG/JSON 共 6 PNG、6 JSON。独立检查 PNG 尺寸、实际文件哈希、JSON 输入文件哈希、处理版本、颜色/光影/整体强度以及 JSON 中的输出 PNG 哈希。表内 PNG 哈希均与各自 JSON `export.output_png_sha256` 一致。

| Fixture / 设置 | PNG SHA256 | JSON SHA256 | 像素检查 |
|---|---|---|---|
| `backlight-1`, color 100 / lighting 100 / overall 100 | `edb72c2c3690d11ea69a292998b05a0d81eaa846492797521f09f9dd7ac8dce8` | `4696c46924beeea1432583aa0b0f467b9356addefd5bb95360a541d50f54d214` | 960×720；PNG 解码像素哈希匹配当前 JSON `adjusted_sha256`；WB 已应用，tone plan 为 identity；与冻结 combined PNG 哈希一致。 |
| `backlight-1`, color 0 / lighting 100 / overall 100 | `d2542aa4f5caf0de9ab62b7aa5ffdc0cefd7d1531387010bae80d07b61e580c1` | `bc70beb431138e9746eeb67046a8d6ca17089cd8e31713502cb76c0022c789ea` | 960×720；tone plan 为 identity，因此 color 归零时当前结果与输入源像素逐值相同。 |
| `backlight-1`, color 100 / lighting 100 / overall 0 | `d2542aa4f5caf0de9ab62b7aa5ffdc0cefd7d1531387010bae80d07b61e580c1` | `a0616546daaedda22a7788cf17db1cd035461bb926ab80843e3a172535a0f121` | 960×720；整体强度为 0，PNG 与解码源像素逐值相同。 |
| `people-3`, color 100 / lighting 100 / overall 100 | `014bf0deb5dc730aeed81411bd1de8cb9a3e1c70b927dc65e7e99d4dbf791f07` | `f80b0a24e18a39c74825c755212f854d2eca228f7cec3746ba42342c71d7e0d5` | 960×640；PNG 为 RGB，含 sRGB chunk；WB 如实报告 fallback，tone 为非 identity；像素哈希匹配当前 JSON 并与冻结 combined PNG 哈希一致。 |
| `people-3`, color 100 / lighting 0 / overall 100 | `3236b985c234e9ef4531e27231bf1b3124ea4ea5d9e48cbff918cde16ddc89e1` | `d96dd6a94de0ceb1a2c901bef78544288a16d6b52b1d0157f49c59690549864c` | 960×640；WB fallback 且光影强度为 0，当前输出与输入源像素逐值相同。 |
| `people-3`, color 100 / lighting 100 / overall 0 | `3236b985c234e9ef4531e27231bf1b3124ea4ea5d9e48cbff918cde16ddc89e1` | `77e9bdc394cae69469e3aac5e13b095c86b4ceccf6e678698d6957aae64ee2a1` | 960×640；整体强度为 0，PNG 与解码源像素逐值相同。 |

完整六组哈希、路径、尺寸、PNG 色彩标记、strength 及解码像素 SHA256 也保存在 `browser_receipt.json` 和 `*_download_verification.json` 中。

## 收据与边界

- 逐项机器收据：`backlight_full_download_verification.json`、`backlight_no_color_download_verification.json`、`backlight_overall_zero_download_verification.json`、`people_full_download_verification.json`、`people_no_lighting_download_verification.json`、`people_overall_zero_download_verification.json`。
- 汇总收据：[browser_receipt.json](browser_receipt.json)。父 agent 的独立复核：[supervisor_browser_verification.json](supervisor_browser_verification.json)。独立校验脚本：[verify_download.py](verify_download.py)。
- stable download token 的缺 plan 回退没有在真实 UI 中人为制造；它仍由先前的 `test_color_lighting_ui_missing_plan_preserves_source_and_downloads` AppTest 覆盖。真实浏览器通过滑杆变化确认旧下载按钮失效，需要重新准备。
- 本次完成浏览器 UI 线路、两项独立强度、整体 0/100、两张原尺寸 crop、六组原尺寸 PNG/JSON 下载及输入/输出哈希检查。开发 fixture 不是新鲜质量样本；24+24 照片与独立偏好验收、默认推广和广义审美结论仍未完成。
