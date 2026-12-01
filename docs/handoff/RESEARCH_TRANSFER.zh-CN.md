# 完整研究材料迁移到 Ubuntu（2026-10-17）

本次完整包名：`ShotSense-research-2026-10-17.tar`。同名 `.sha256` 用于传输校验，`.manifest.json` 提供逐文件清单。正式归档不带 `.partial`；完成与校验状态以打包目录中的验收回执为准。

内容包括当前代码/Git 工作状态、5000 张 DNG、原始 FiveK Catalog、提取标签与审计、预处理与数据划分、生产及研究模型、实验输出/失败证据、项目内下载材料和五个已知 Downloads 测试原图。它是独立的完整研究快照，已经包含先前开发包的内容。

不包含 Mac 虚拟环境、机器插件/凭据、可重建的 `research_dependencies` / `portable-deps` 依赖目录，也不包含 `/Applications/RawTherapee.app`。完整研究包保留项目内的 Mac 引擎下载材料作为来源记录，不能因此视为 Ubuntu 可执行。Ubuntu 环境/引擎适配仍按 `docs/handoff/HANDOFF.zh-CN.md` 处理。

## 搬运

将 `.tar` 和 `.sha256` 一起复制到 Ubuntu。约 70 GB 的归档适合移动 SSD；选择能容纳该文件的文件系统和磁盘空间。若归档和解压目录都放在 Ubuntu 同一磁盘，建议至少保留 150 GB 可用空间，另留 Python 环境所需空间。若归档保留在外接盘，只需本机容纳解压内容和运行环境。

原机文件保持原位。这里的 `.tar` 没有二次压缩，Ubuntu 解包不要使用 `-z` 参数。

## Ubuntu 校验与恢复

在接收到的两个文件所在目录执行：

```bash
sha256sum -c ShotSense-research-2026-10-17.tar.sha256
```

只有显示 `OK` 再继续。为避免覆盖 Ubuntu 上已做的修改，解压到一个**全新的目录**。例如下面的 `~/shotsense-research-import` 应尚不存在；`mkdir` 若报已存在，请改用另一个新名字：

```bash
mkdir ~/shotsense-research-import
tar -xf ShotSense-research-2026-10-17.tar -C ~/shotsense-research-import
cd ~/shotsense-research-import/ShotSense
python3 scripts/check_handoff.py --manifest .handoff/manifest.json --files-only
```

显示 `PASS snapshot SHA256` 表示逐文件一致。先做这个校验，再运行会更新 Git index、模型或实验输出的命令。

可以直接用这份完整项目继续工作；若旧项目在 Ubuntu 已有新代码，保留两个目录，让开发助手对比并迁移数据，不要直接覆盖旧目录。训练原始标签/split、冻结输出和失败案例都需要保留。

下一步阅读 `docs/handoff/HANDOFF.zh-CN.md`。新目录没有 venv 是正常的；在 Ubuntu 重建环境、跑模型冒烟和实际上传/下载，再开展图像修复或训练。历史 102 测试通过不代表 Ubuntu 通过，最新图像端点问题也尚未解决。
