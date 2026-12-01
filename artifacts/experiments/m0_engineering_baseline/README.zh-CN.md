# M0 工程基线（2026-12-01）

主计划 M0 的记录。改动本身在分支 `m0-engineering-baseline` 的提交里。

| 文件 | 内容 |
|---|---|
| `pytest-before.xml` | 开始时的全量测试：149 项，14 个失败 |
| `pytest-after.xml` | 完成后的全量测试：151 项，141 通过、10 跳过 |
| `make_linux_reference.py` | 生成 `tests/linux_reference.json`，即 4 个数值测试在 Linux 上的参考值 |

## Linux 参考值

有 4 个测试对照的是在 Mac 上冻结的参考（`data/processed` 下的缓存和 color-v2 的 `candidate.png`）。同样的代码在这台 Ubuntu 上有少数浮点值不同：

- 物理特征：132 个里 30 个不同，最大相对差 1.2e-6。
- letterbox 模型输入（224×224）：150,528 个值里 162 个不同，最多约 4 个 8-bit 色阶，来自缩放的浮点差异。
- color-v2 结果：1,555,200 个通道值里 2 个差 1。冻结的独立 color-v2 代码在本机重算，与界面输出逐像素一致。

macOS 上测试仍对照原参考；其他系统精确对照 `tests/linux_reference.json`，容差没有放宽。升级 Python 或依赖库后如果这几项失败，先确认差距还是这个量级，再重跑脚本更新参考值。

## 手动走查

用 `scripts/run_ubuntu.sh` 启动应用，在内置浏览器里上传开发集照片 `indoor__spaq_01291.jpg`（4032×3024，按 EXIF 转正后 3024×4032）。

- 工作流只显示 4 项，Natural adjustment 已隐藏；上传格式为 JPG、JPEG、PNG、WEBP。
- 自动处理完成，对比图正常显示。
- 导出的 PNG 为 3024×4032，JSON 里的 `output_png_sha256` 与 PNG 一致，版本 `natural-adaptive-lut-v2`。服务端无报错。
- 没有点"Save PNG to Downloads"，以免往你的下载文件夹写文件；这个按钮由 `tests/test_photo_engine.py` 的 `test_local_save_button_delivers_current_png_and_reports_failure` 覆盖。
