# ShotSense

本地照片调整原型：上传照片、对比修改前后效果，并导出原分辨率结果。项目同时保留独立的明暗、偏色和胶片配色研究，用实图决定哪些改良值得继续。

[English](README.md) · [最新实图与结论](docs/status/STYLE_RESULTS.zh-CN.md) · [进度检查点](docs/status/STYLE_CHECKPOINT.zh-CN.md)

## 当前进度

更新至 **2026-10-23**。选择继续改良现有方案：保留输入、色彩管理、缓存和原尺寸输出，把底图明暗、偏色与风格分开处理。

| 当前应用已有 | 仍属于独立研究 |
|---|---|
| JPG/JPEG、非透明 8-bit PNG/WebP 单张自动调整 | 24张真实RAW基础显影与现有风格、六套第三方LUT的对比 |
| 原尺寸PNG、JPEG及对应JSON导出 | 温和明暗、场景限制、显式手动加强明暗 |
| 最多5张渲染照片顺序批处理、暂停／重试、ZIP | Portra400 70%、Fuji400H 70%、现有青橙70%候选 |
| 可选Warm Film、Clean Film、Teal & Orange；Natural为默认 | 纯WB实测未通过收益检查；新的独立手动校色尚未实现 |

**Linux目前优先使用JPG/PNG/WebP工作流。** Automatic DNG、Natural adjustment及该流程的微调依赖尚未适配Linux的macOS RawTherapee引擎，不能视为可用。单独的DNG参数研究是另一条路径。

下面的新实验配方尚未替换应用默认。严重暗脸、混合光、强偏色和拍摄意图判断仍未解决；不做锐化或生成细节修复。

## 实际修改前后图

这些图片取自已保存的 **TRAIN开发样本**，输入是相机白平衡下的固定RAW基础显影，没有使用专家成片，也没有为了展示效果而人为压暗或加偏色。它们是具体案例，不是新测试集成功率或独立人类偏好验收。

### 室内幼童：分清明暗改善与配色

左：RAW固定基础显影。中：只加手动加强明暗。右：同一明暗基底，再加70%的第三方Portra400风格LUT。人脸和白衣更容易看清；最右一列另有配色变化。这里使用显式手动实验配方，不是当前应用自动默认。

![室内幼童：原图、手动加强明暗、手动明暗加70%Portra400风格LUT](docs/readme-assets/portrait-tone-style.jpg)

### 亮窗室内：提升可读性，不宣称找回高光

左：RAW固定基础显影。右：只加手动加强明暗，没有LUT。室内家具和墙面更容易辨认，窗外已剪切的细节没有被重建。

![亮窗室内：RAW固定基础显影与手动加强明暗对照](docs/readme-assets/interior-tone.jpg)

### 逆光人物：脸部更清楚，也有颜色代价

左：RAW固定基础显影。右：手动加强明暗，加70%的同一Portra400风格LUT。人物更可辨认，背景的红黄也更浓；是否喜欢这套配色需逐图判断。

![逆光人物：RAW固定基础显影与手动明暗加70%Portra400风格LUT](docs/readme-assets/backlight-style.jpg)

### 保留失败例：更中性不一定更好看

左：RAW固定基础显影。右：现有白平衡的纯WB结果。蓝灰雾变暖、变灰，两位助理分别看图后都倾向保留原片的冷雾气氛。同轮8张中，另7张精确保持原图，黄色酒店仍然偏黄。因此这版WB没有接入新的自动明暗／风格组合。

![冷雾湖景：纯白平衡使原有冷调气氛减弱](docs/readme-assets/wb-mood-cost.jpg)

这4张README轻量对比图随文档提供，只把保存的预览等比排版，没有再次调色、锐化或运行模型。原尺寸PNG和同坐标512像素局部仍保留在本地工作目录；[实验报告](docs/status/STYLE_RESULTS.zh-CN.md)记录对应路径、哈希及其他正负例。[图片来源、精确路线、哈希与许可](docs/readme-assets/SOURCES.md)随图提供。

## 实图前端工作台

新增独立的[实图工作台](frontend/README.md)：12张既有RAW开发案例、每张9个真实保存版本，支持场景筛选、明暗与配色切换、滑动对比、原生512局部及JPEG／原尺寸PNG下载。它展示已保存的手动研究结果；新图上传和实时处理仍由下方Streamlit应用提供。

```bash
venv/bin/python frontend/server.py --port 8773
```

打开[http://127.0.0.1:8773/](http://127.0.0.1:8773/)。需要本地既有实验图片；约85.2MiB预览／局部留在工作目录，不随Git打包。详细来源、启动与验证见[前端说明](frontend/README.md)。

## 在已有本地环境启动

已有可用`venv`时直接启动，无需为了查看页面重新安装依赖：

```bash
venv/bin/python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

打开[http://127.0.0.1:8501/](http://127.0.0.1:8501/)，上传支持的照片，对比结果，再选择 **Save PNG to Downloads** 或浏览器下载。直接保存写入的是**运行服务那台电脑的Downloads目录**；远程访问时与浏览器所在电脑不是一回事。图片在本地处理，保存需要主动点击。

准备好的Ubuntu工作目录也可使用设备选择启动器：

```bash
scripts/run_ubuntu.sh --server.headless=true --browser.gatherUsageStats=false
# 可选：强制CPU
SHOTSENSE_DEVICE=cpu scripts/run_ubuntu.sh
```

**新建环境**时先核对[依赖锁](requirements.lock.txt)、本地迁移清单及`scripts/setup_ubuntu.sh`。Linux脚本保持Python 3.9和已有依赖锁，可选CPU或明确的`cu128` Torch版本，拒绝覆盖已有`venv`；末尾执行完整迁移／模型检查，因此需要相应本地资产，不是干净clone后的无条件一键安装。不要把Mac虚拟环境直接复制到Linux使用，也无需为本次README更新升级依赖。

4张README排版图和许可说明放在`docs/readme-assets/`中随文档提供；原始数据、外部调色／识别／WB模型、LUT和完整实验图片没有随Git检查点打包。部分运行代码／启动脚本仍是工作区未提交修改；新检出不能当成完整工作环境，需结合`git status`、[检查点中的Git范围](docs/status/STYLE_CHECKPOINT.zh-CN.md)及迁移清单确认。默认渲染照片流程的固定调色资产由`scripts/prepare_adaptive_lut.py`准备；其他可选模型有各自的准备步骤。迁移说明记录历史环境，最新风格结论以上面的实图报告为准。

## 功能与边界

- **输入：** Automatic和Natural color支持JPG/JPEG、非透明8-bit PNG/WebP；先处理EXIF方向及嵌入ICC。透明／动画输入、16-bit PNG、TIFF、HEIC及其他RAW扩展不在当前支持范围。
- **导出：** 原生照片工作流提供原分辨率8-bit sRGB PNG、JPEG和对应JSON；Manual exposure／Legacy近似预览PNG最长边为1600像素。JPEG使用quality95、4:4:4及sRGB配置，是有损格式。页面预览较小，不代表原尺寸导出被缩小；零调整强度遵循各工作流的输入契约。DNG路径的基线是相机白平衡显影，不是传感器RAW数据直显。
- **批量：** 最多5张渲染照片，逐张顺序处理，支持暂停／重试和ZIP；不支持DNG批量。
- **限制：** 输入128MB，渲染照片64MP，DNG40MP，处理工作进程60秒，批量导出256MB。上限不保证每张最大文件都能在时限内完成。
- **平台：** 现有RawTherapee CLI路径与哈希绑定macOS 5.11。Linux的Automatic DNG、Natural adjustment及该流程微调未适配，单独安装系统RawTherapee不能证明兼容。rawpy／ONNX DNG参数研究不等于此引擎出片路径。

在 **Automatic → Photo style → Choose a look** 中，现有film-style分支为渲染照片提供Warm Film、Clean Film、Teal & Orange。选择风格后默认 **Style 70% / Technical correction 0%**，Natural仍为默认。这三种内置风格与上面新的成熟LUT实验不同。**Advanced options** 放工作流及实验纠色选项；场景识别、改进自动纠色和独立颜色／光影强度仍是实验功能。像素发生变化、门槛通过或原图被保留，都不能单独证明效果更好。

## 研究记录

| 实验 | 来源数／原尺寸输出数 | 当前结论 |
|---|---|---|
| [真实RAW风格对比](artifacts/experiments/style_lut_comparison_v3_raw/REPORT.zh-CN.md) | 24／384 | 现有风格与六套固定第三方LUT对照，底图明暗和偏色仍是限制 |
| [温和明暗](artifacts/experiments/style_recipe_v1/REPORT.zh-CN.md) | 24／312 | 部分可读性改善，严重暗脸和黄偏未解决 |
| [场景限制](artifacts/experiments/style_recipe_v2_scene/REPORT.zh-CN.md) | 24／288 | 部分气氛保护，也可能让暗脸更难看清 |
| [手动加强](artifacts/experiments/style_recipe_v3_manual/REPORT.zh-CN.md) | 12／144 | 部分案例改善更明显，同时有噪声、气氛和通道端点代价 |
| [纯WB诊断](artifacts/experiments/style_recipe_v4_wb/REPORT.zh-CN.md) | 8／16 | 7张精确不变，1张变化削弱气氛，暂不接自动组合 |

数量包含复用对照和相同像素，不等于这么多不同照片。技术、场景、加强和WB实验均有独立数值检查及实际助理看图；这些是来源、执行和导出证据，不替代人类偏好验收。历史失败审计、未完成的浏览器验收与数据限制保留在各报告中；WB最终更新后的画廊复检仍未完成。

最初公开成片扩展在用户指出“原图本来已经调过”后停止，保留的公开照片只作配色迁移参考。后续不把旧开发样本反复使用称为新测试，任何新算法或默认升级需另行冻结并验收。

## 旧版RAW参数研究

独立的参数推荐器结合EfficientNet-B0语义特征与线性RAW显影的132维Lab统计，预测FiveK五位专家**绝对Camera Raw PV2003参数**的算术平均值。历史验收只让Exposure和HighlightRecovery进入推荐项，Contrast、Saturation、Temperature及Tint仍为实验。HighlightRecovery不是现代Highlights。

```bash
venv/bin/python -m src.inference path/to/input.dng --output result.json --preview input.jpg
```

参数预测不等于还原专家完整成片。标签提取、预处理和训练需要本地数据、只读Catalog、匹配的处理版本及固定split。全量测试还依赖本地资产和平台二进制；这次文档修订没有新跑全项目测试，也不把历史测试数当作当前全部通过。见[模型验收](artifacts/model/ACCEPTANCE.md)、[模型路线](docs/plans/MODEL_IMPROVEMENT_PLAN.md)与[主计划](SHOTSENSE_MASTER_PLAN.md)。

## 目录入口

| 路径 | 内容 |
|---|---|
| `app/`、`src/` | Streamlit界面、图像处理、参数推理 |
| `scripts/`、`tests/` | 准备工具与功能检查 |
| `docs/readme-assets/` | 轻量实图对比、来源和完整许可 |
| [`docs/`](docs/README.md) | 计划、研究、当前状态与交接材料，先看索引 |
| `artifacts/experiments/` | 协议、冻结、报告、回执、评审与本地输出 |
| `data/` | 本地RAW、Catalog、缓存和外部模型，Git忽略 |
| [STYLE_RESULTS.zh-CN.md](docs/status/STYLE_RESULTS.zh-CN.md) | 当前全部实图对照和方案结论 |
| [STYLE_CHECKPOINT.zh-CN.md](docs/status/STYLE_CHECKPOINT.zh-CN.md) | 续接位置、未完成项和Git范围 |

## 图片与第三方来源

README中的FiveK照片按保留的Adobe／Adobe+MIT研究许可用于**研究比较**，不是可任意商用的图片素材；个体摄影者仅在保存的元数据已确认时署名。Portra／Fuji命名Hald LUT来自固定版本Natron／Pat David资产，按原署名和许可保留，非Kodak或Fujifilm官方产品，不宣称真实胶片复刻。现有DeepWB模型许可为CC BY-NC-SA 4.0。复用前查看[逐图来源及完整许可](docs/readme-assets/SOURCES.md)。
