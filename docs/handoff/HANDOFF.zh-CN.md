# ShotSense → Ubuntu 交接（2026-10-17）

先读本文件，再读 `ANTIGRAVITY.md`、`SHOTSENSE_MASTER_PLAN.md` 和 `artifacts/experiments/quality_stage_v2/REPORT.zh-CN.md`。目标用户不会修图；上传后应自动作出自然、稳定的调整。用户明确要求不考虑锐化，研究用途、暂不商用。

## 推荐搬运方式

先用开发交接包恢复代码、Git 历史、模型、实验报告和最近画质案例；需要继续训练/复现全部历史实验时，再搬完整研究数据。原机保留到目标机完成校验和试运行。仅 clone GitHub 不足以恢复当前状态：本地 HEAD 是 `1ff24a338d745db718635cbb1c8c44dff59741dc`（2026-10-06），10 月 7/14 日新增和修改的文件尚未提交。

| 层 | 包含内容 | 用途 |
|---|---|---|
| 开发交接包 `portable` | 当前工作树含未提交/未跟踪源码、`.git`、约 1GB artifacts、运行模型、近两阶段照片与输出、5 个已知 Downloads 原图（存在时） | 继续最近的自动调色开发、浏览器工作流和回归诊断 |
| 完整研究包 `research` | 上述项目目录及全部本地 data，排除虚拟环境、秘密、机器插件和可重建依赖目录 | 训练、Catalog/RAW/全量实验复现；本地 data 约 64GB |
| 目标机环境 | 新建 Linux Python 环境；RawTherapee Linux 适配单独处理 | 不复制 Mac venv、Mac 动态库或应用程序 |

打包脚本不执行 git commit/push，也不发布照片或数据。所有包只写到指定的本地位置。默认输出是自己的迁移备份，含 Git 历史和研究图片，不作为公开发行包。

## 在 Mac 上生成 / 搬走

已准备开发交接包，路径见交付消息。以后重建可运行（输出文件必须不存在）：

```sh
venv/bin/python scripts/package_handoff.py --profile portable --output handoff_packages/ShotSense-portable-NEW.tar.gz
```

若要完整迁移研究材料，把输出直接设为移动硬盘路径；无需先复制 64GB 到同一硬盘：

```sh
venv/bin/python scripts/package_handoff.py --profile research --output /Volumes/YOUR_DISK/ShotSense-research.tar
```

`/Volumes/YOUR_DISK` 是示意位置，替换成 Mac 上移动硬盘的实际挂载目录。开发包不包含 5000 张 DNG、完整 Catalog/标签/训练缓存和全部旧诊断照片。用户已于 2026-10-17 要求另行生成完整研究包，具体交付与恢复步骤见 `docs/handoff/RESEARCH_TRANSFER.zh-CN.md`，生成后的验收回执在 `handoff_packages/`。`.tar` 不再压缩，`.tar.gz` 进行 gzip 压缩；两种格式均受脚本支持。每个包附 SHA256 文件和逐文件 manifest。脚本不跟随目录符号链接去复制外部目录；已知的五个 Downloads 原图会单独放进 `data/user_photo_diagnostics/handoff-sources/`，其他目录外文件不自动收集。

## Ubuntu 恢复

以下以 Ubuntu x86_64 CPU 环境为起点；Ubuntu 版本、CPU 架构和 GPU 尚未确认。Linux ARM64 或 CUDA 训练需另做轮子/驱动兼容检查。**本机没有完成 Ubuntu 实机验收。**

先把 `.tar.gz` 与 `.sha256` 放到同一空目录，在该目录中校验和解压，避免覆盖已有 ShotSense：

```sh
sha256sum -c ShotSense-portable-2026-10-17.tar.gz.sha256
tar -xzf ShotSense-portable-2026-10-17.tar.gz
cd ShotSense
python3 scripts/check_handoff.py --manifest .handoff/manifest.json --files-only
```

若传的是完整 research `.tar` 包，使用 `docs/handoff/RESEARCH_TRANSFER.zh-CN.md` 中的文件名和 `tar -xf` 命令，解压到新目录。解压后是包含本地 Git 历史和未提交修改的项目，不需要先 clone。先校验文件，再运行可能改写 Git index/输出的开发命令。

原机经验证的环境是 Python 3.9，迁移先保持主次版本和依赖锁；这是旧环境复现，不是建议新项目长期使用 3.9。Python 升级应另立分支并验证 RAW、颜色处理和 ONNX 契约。Ubuntu 自带 Python 不一定是 3.9；已有 Python 3.9 时可直接运行下面脚本，或先按 [uv 官方安装文档](https://docs.astral.sh/uv/getting-started/installation/) 安装 uv，脚本可用它安装隔离的 3.9：

```sh
bash scripts/setup_ubuntu.sh
venv/bin/python scripts/check_handoff.py
venv/bin/python -m streamlit run app/streamlit_app.py --server.port 8501
```

浏览器打开 `http://127.0.0.1:8501`。脚本拒绝复用已有 venv，以免误用 Mac 环境。依赖需要联网下载；推理和校验不下载模型。若缺少 `libgomp.so.1` 等系统库，可通过 Ubuntu 包管理器安装对应系统库（例如 `libgomp1`），不要通过放宽校验解决。首次先用 CPU；需要 GPU 时再按 [PyTorch 2.8 官方版本说明](https://pytorch.org/get-started/previous-versions/) 建立独立 CUDA 环境。

来源依据：[venv 需要在新位置重建](https://docs.python.org/3/library/venv.html)、[uv 可安装指定 Python](https://docs.astral.sh/uv/guides/install-python/)。锁文件未在 Ubuntu 重新解析/安装验证；如发生平台轮子缺失，要记录具体失败包，再单独验证修订，不能直接升级全部依赖。

## Ubuntu 的实际阻碍

- JPG/JPEG、无透明 8-bit PNG/WebP、自动调色、预览和导出主要依赖 Python/CPU 模型，迁移脚本检查这些资源；仍需目标机上传/下载实测。
- DNG 参数推荐使用 rawpy/LibRaw + ONNX，和 RawTherapee 照片渲染是不同路径。其预处理版本严格校验，不能把 Ubuntu 新安装视为已通过等价性。
- 当前 `src/photo_engine.py` 的 CLI 路径/清单与 `scripts/prepare_photo_engine.py` 是 **macOS RawTherapee 5.11**。该准备脚本会调用 hdiutil 和 `/Applications`，**不要在 Ubuntu 上运行**。DNG 自动渲染、Natural adjustment 和非零细调依赖该引擎，Ubuntu 当前不能宣称可用。
- [RawTherapee 5.11 官方页面](https://rawtherapee.com/downloads/5.11/) 提供 Linux x86_64 AppImage。下一步应增加独立 Linux 安装/路径/哈希身份和 CLI 冒烟测试，再做 PNG 尺寸/颜色/强度零/案例对照；不要把 Mac 清单改成任意系统二进制的哈希来绕过验收。
- 若 Ubuntu 位于远程服务器，维持 localhost 监听，通过 SSH 隧道访问；无需把 Streamlit 暴露到公网。
- 部分历史实验脚本含 `/Users/evanchen/...`、Mac 字体和 Downloads 绝对路径。新运行应使用相对项目路径或 `handoff-sources`，原始报告和冻结快照不覆盖。

## 当前进度与必须先处理的问题

已完成：自动单图处理、JPEG/PNG/WebP 输入、原尺寸 PNG / 高质量 JPEG、轻量预览、缓存、小批量队列。默认算法不等于专业自动修图验收。

新增实验：高级选项 `Use improved automatic color (experimental)` 使用 `src/automatic_color.py`，修正支持场景的色偏并限制夜景/夕阳改动；默认、RAW、批量算法没有提升为这一版。mixedillWB 试验权重在完整研究包中保留，开发包不需要它才能推理。原始数据、Catalog、官方参数标签、split、已有模型都需保留，专家处理后的像素只能用于对照，不得当模型输入。

最后记录的项目测试是 102 项通过（`quality_stage_v2/final_tests.log`），原尺寸及真实浏览器下载也有记录。**随后 50 图最终端点检查失败**：`indoor-1` 新增 307 个全黑位置、`people-5` 新增 1 个；`verified_outputs.json` 没有生成。其余 48 张满足此项条件，不代表审美质量验收。前次 master plan/log 的“50 图通过”有误，已纠正，当前阶段未完成。Sepia/创作光线意图也未解决。

建议新机器的顺序：先确认迁移 SHA256 和模型冒烟 → 跑单图实际 PNG 下载 → 为上述黑像素问题定位/补回归测试 → 修复并冻结新候选 → 新照片审美检验 → 最后考虑默认切换和新训练。开发包中部分旧数据依赖测试会缺材料；完整 `pytest`/训练复现需要完整研究数据，不能把 skip 当通过。

## 给下一位开发助手的提示词

> 请接手这个 ShotSense 项目。先读 docs/handoff/HANDOFF.zh-CN.md、ANTIGRAVITY.md 和 master plan。用户希望为不会修图的人提供自然稳定的全自动调整，不做锐化。当前迁移到 Ubuntu，先验证依赖/模型/下载与平台差异。不要宣称 Ubuntu 已验收，不要使用 Mac RawTherapee 安装脚本，不要升级所有依赖或重训全部模型来掩盖兼容问题。最新 automatic-color-v2 仍是实验入口；102 项测试通过后，50 张图的最终端点检查发现 indoor-1 新增307个全黑像素、people-5新增1个，所以阶段未完成。请保留失败证据和旧冻结输出，先修这个实际问题并验证，再继续研究。所有未提交/未跟踪代码均为交接状态的一部分，不要 reset 或批量清理。Catalog 只读，标签与 split 不能乱改；独立审美验收尚未完成。
