# ShotSense 深入研究：改良现有方案，还是重来？

研究日期：2026-10-22。结论基于当前源码审计、三个并行专项研究、一手资料核查及本地小型合成诊断。未下载或运行新模型/第三方 LUT，未查看新的 held-out 照片，未改变运行算法、模型、默认入口、Catalog 或数据划分。

## 1. 明确决策：保留工程底座，局部重建风格与推荐层

**建议选择“现有产品上做模块化改良”，具体是新建可插拔风格内核与逐图适配策略，不做整个项目重写。**

现在的核心问题是“以什么颜色和明暗作为好看的目标，以及怎样适配不同照片”。上传、色彩管理、原尺寸输出和缓存已经能工作，换一个更大的端到端模型也不会替用户定义审美。现有三套手写配方值得保留为对照，但不应再把它们当作唯一表达方式。

| 选项 | 实际会做什么 | 成本/风险判断 | 建议 |
|---|---|---|---|
| 只调旧参数 | 修改三组色调、色相和强度常数 | 成本低；仍受全局映射、颜色肤色代理、目标不明确限制 | 只用于修具体问题，不作为主路线 |
| 模块化改良 | 复用输入交付，增加成熟 LUT 配方、适配与推荐，逐步替换旧风格核心 | 中等范围，收益能分层验证，失败可回退 | **主路线** |
| 全换空间增强模型 | 让新模型承担曝光、局部颜色和审美 | 权重输入域、编译扩展、训练目标与泛化都要重验 | 仅作为对照或后续技术底图候选 |
| 全产品/生成模型重来 | 重写应用、数据与推理，或采用重绘式编辑 | 最大范围；难归因，不直接符合保留照片内容与不生成细节的目标 | 目前没有足够依据 |

这是工程范围判断，不是已测得的工期或画质收益。

## 2. 必须纠正上一版研究的一处判断

上一版 `docs/plans/STYLE_OUTPUT_PLAN.zh-CN.md` 第 2 节对“端点混合”的描述不准确。现有 `src/film_style.py:381–408` 实际已经实现：

```
B = round(S + t × (T - S))       # 原图与技术结果混合
F = render_style(B)             # 在上述基础上应用风格
O = round(B + s × (F - B))       # 风格剂量
```

因此它**已经具备基础调整后再做风格的顺序**。本轮合成诊断也对三个预设验证了这种顺序的像素等价性。无需为这一点另起炉灶；值得改进的是技术结果的来源、内部精度、配方表达和逐图选择。

原计划已修正，修正前副本保存在 `artifacts/research/style_architecture_2026-10-22/STYLE_OUTPUT_PLAN.before-deep-review.zh-CN.md`，历史实验没有改写。

## 3. 当前方案的真实瓶颈

### 3.1 默认自然增强的目标与强风格目标不同

`src/lut_natural.py:22–35,55–65` 从预训练 LUT 取出受限的色度残差，颜色强度上限 .35，再限制单通道颜色残差 .05；亮度则走独立的非变暗曲线。这种设计用于降低自然增强翻车，不是把预训练风格完整呈现出来。

本轮使用 768 个合成彩色像素，把“模型结果”设成 RGB 每通道 +10，并将独立 tone_lift 设为 0，得到 **768 个输入端点像素改变、保护后 0 个像素改变**。这只证明该路径会去除这一类共同通道增量，不是实际模型效果测试，也不能解释所有照片变化小的原因。

**实施含义：新风格 LUT 应有独立执行路径，不再通过 `protect_rgb()` 把其影调部分投影掉。** 现有自然增强仍可保留为可选技术底图，但不能默认保证它是每种胶片 look 的最佳前处理。

### 3.2 三个现有风格是固定配方，没有学习用户偏好

`film_style.py:23–54,124–139` 为固定曲线与 OKLab 常数；`app/streamlit_app.py:390–395` 默认 t=0、s=.70。它们有明确颜色方向，但 .70 是当前交付剂量，不是逐张估计出的最优剂量。

选择性色相/彩度变化还受到亮度和彩度门控。`film_style.py:289` 的 `1-smoothstep(.44,.66,y)` 在编码亮度 y≥.66 时为零，意味着这部分选择性配色不影响更亮区域；其他亮度曲线与染色仍可能有效。不能泛称当前风格完全无效，但继续调常数可能无法表达想要的亮蓝天空、绿色分离与肤色关系。

### 3.3 颜色保护无法辨认“这是脸，还是木桌”

`film_style.py:263–269` 的肤色保护是色相、彩度与亮度权重，没有人物/皮肤定位。当前风格在给定全图 profile 后，本质是逐 RGB 颜色映射。

本轮将同一合成图的像素位置随机打乱，再反向复位，三个预设均与原输出精确相同；同色但邻域不同的两个位置也得到相同输出。这验证了空间限制，**不是需要立即加入分割网络的证据**。只有新照片失败集中于主体/天空的差异处理时，才值得增加局部模块。

### 3.4 数值守卫不能替代成片质量

当前会保护端点、压缩色域，并在多个阶段量化至 uint8（`film_style.py:330–353,388–408`）。这些有工程价值，但没有新增全黑像素不等于没有单通道裁切、暗部色阶损失或肤色问题。

新内核可以内部 float32 连续执行、最终一次量化；这是减少累计舍入的改良。它不会恢复 JPEG 已丢失的高光/位深，也不能单独使照片更好看。旧版本继续保持精确像素契约，新版本单独验收，不能用放宽容差掩盖差异。

### 3.5 流程有可单独优化的开销

当前上传会先运行自然技术增强，而风格模式默认 technical=0，随后可能完全不采用这个技术结果。路径证据：`app/streamlit_app.py:311–316,765–776`、`src/lut_natural.py:151–157`。

建议把技术端点变为按需计算：纯风格先解码并执行风格，用户或推荐策略需要技术调整时再运行模型并缓存。现阶段只确认了调用结构，**没有测量可以节省多少时间**。无需为此重写上传和导出。

诊断脚本与原始收据：

- `artifacts/research/style_architecture_2026-10-22/probe_current_structure.py`
- `artifacts/research/style_architecture_2026-10-22/structural_probe.json`

三个预设的合成顺序、位置置换一致性、零强度身份均通过；所审计的六个运行源码文件前后 SHA256 相同。以上不是照片画质、人类偏好或新算法验收。

## 4. 更深入的现成路线筛选

### 路线 A：成熟 HaldCLUT / 3D LUT，优先级最高

这条路线替换“配方”，复用现有计算与交付。RawTherapee 官方提供胶片 HaldCLUT 集合，文档说明大多数为 sRGB，另有文件名标注的例外；普通 Hald 只包含全局颜色操作。[RawPedia](https://rawpedia.pixls.us/film_simulation/)

可更小规模采用 [Natron 官方 clut 仓库](https://github.com/NatronGitHub/clut)：其中有作者来源与 CC BY-SA 4.0 声明，可按文件取用，不必先下载整包。第一轮筛选起点为以下六个现存文件，**名称不代表已达到本项目效果目标**：

| 配方方向 | 候选文件（相对 Natron/clut） | 准入前检查 |
|---|---|---|
| 暖人像 | `negative_new/kodak_portra_160.png`、`negative_new/kodak_portra_400.png` | 肤色、白衣是否黄，黑位是否灰 |
| 清透旅行 | `negative_new/fuji_400h.png`、`negative_color/fuji_superia_reala_100.png` | 蓝天、植被、人物是否统一 |
| 街景 | `colorslide/kodak_kodachrome_64.png`、`colorslide/fuji_provia_100f.png` | 暗部、高饱和灯牌、反差；不假定天然就是青橙电影 |

存在性来源：[负片目录](https://github.com/NatronGitHub/clut/tree/master/negative_new)、[彩色负片](https://github.com/NatronGitHub/clut/tree/master/negative_color)、[反转片](https://github.com/NatronGitHub/clut/tree/master/colorslide)。每个资产仍需固定提交、来源、许可、哈希和数值域。不要把电影 Log/印相 LUT 直接用于 sRGB JPEG。

[darktable 文档](https://docs.darktable.org/usermanual/development/en/module-reference/processing-modules/lut-3d/)可用于交叉核对 LUT 应用空间和三线性/四面体插值。现有 `adaptive_lut.interpolate()` 有上游特定坐标约定及 1.0001 缩放，不能直接当任意 cube/Hald 读取器。

**收益假设：** 风格配方更完整、影调和颜色联动更协调。**仍未解决：** 照片曝光不同、肤色与背景同色、推荐不合偏好。必须用照片比较来验证，不能因为资产成熟就宣称胜出。

### 路线 B：光谱/负片—印相模型，用作离线配方工具

[Spectral Film LUT](https://github.com/JanLohse/spectral_film_lut)可模拟负片与印相并导出 LUT，代码 MIT；作者明确承认公开胶片资料和层间作用模型的限制。其源码支持 sRGB 输入解码及可选的 sRGB 输出编码，`utils.create_lut()` 能离线调用，但发行入口以 GUI 为主，需要薄封装，不能称作已经验证好的服务器 API。[实现](https://github.com/JanLohse/spectral_film_lut/blob/main/src/spectral_film_lut/utils.py)

建议在独立环境固定曝光、胶片、印相与输出编码，烘焙 2 套候选，再把普通 LUT 交给 ShotSense。这样在线无需逐图光谱模拟，不改变主 venv。

原 `agx-emulsion` 当前已转为 [spektrafilm](https://github.com/andreavolpato/spektrafilm)，增加专门 LUT 构建层、CLI、QA 和 sRGB 编码支持。其 SDR 输入适配仍是对已渲染图像的重新解释，不能恢复 RAW 场景动态范围；自动曝光映射也可能改变中灰，必须锁定参数。[LUT 层](https://github.com/andreavolpato/spektrafilm/blob/main/src/spektrafilm_lut_creator/README.md)、[空间注册实现](https://github.com/andreavolpato/spektrafilm/blob/main/src/spektrafilm_lut_creator/color_spaces.py)

spektrafilm 的代码与资产许可不同，且 README 有残留冲突描述；后续实际引入时保存固定提交与实际许可文件。当前只把它列为高阶配方研究支线，不复制到运行内核。[代码许可](https://github.com/andreavolpato/spektrafilm/blob/main/LICENSE)、[资产许可文件](https://github.com/andreavolpato/spektrafilm/blob/main/SPEKTRAFILM_LICENSE.txt)

### 路线 C：空间自适应技术底图，有条件进入第二阶段

[SVDLUT，ICCV 2025](https://github.com/WontaeaeKim/SVDLUT)比直接迁移古老 HDRNet 更值得试验：它结合自适应 LUT 与空间处理，官方有 FiveK sRGB/XYZ 和 PPR10K 权重、Apache-2.0 代码许可；但依赖自定义双边切片/LUT 扩展。[权重目录](https://github.com/WontaeaeKim/SVDLUT/tree/main/pretrained)、[扩展接口](https://github.com/WontaeaeKim/SVDLUT/blob/main/cpp_ext_interface.py)

定位是“局部光影/技术底图候选”，不是直接替代胶片风格。专家修图权重仍不等于用户喜欢的审美。先比较 sRGB 版本，不能把 XYZ 权重接普通 JPEG；CPU 分支存在也不等于无扩展即可运行。当前 RTX 5070 的构建、原尺寸块处理、峰值显存和端到端延时尚未验证。

[HDRNet](https://github.com/google/hdrnet)适合借鉴低分辨率预测、原尺寸执行的架构。原仓库已归档，Python 2.7/旧 TensorFlow 和自定义算子迁移负担大，HDR+ 权重还要求线性 RAW 派生输入。它不适合作为本项目现成 sRGB 默认替换。

### 路线 D：参考图仿色，探索能力，不作为当前主路径依赖

| 方法 | 已核实的可用程度 | 本项目选择 |
|---|---|---|
| [PETAL，ECCV 2026](https://github.com/jiacongfang/PETAL) | 官方推理代码、权重下载指引；代码及 HF 模型页标记 Apache-2.0；无测试时优化 | 值得独立离线对照；环境要求 Python≥3.10，不能直接改当前 Python3.9 主环境 |
| [SA-LUT，ICCV 2025](https://github.com/Ry3nG/SA-LUT) | 参考风格＋空间上下文，官方权重/CLI；CUDA扩展；S-Lab非商业许可 | 可研究局部仿色；授权和实现均需隔离，非当前默认后端 |
| [NILUT](https://github.com/mv-lab/nilut) | MLP 表达/混合 LUT，MIT代码、示例权重 | 是表达工具，不自动解决逐图曝光或个人偏好；暂不为此换引擎 |
| [RefRetouch](https://github.com/tememuruts/RefRetouch) | 项目介绍完整，但本次仓库仅README并写明代码待发布 | 跟踪，不放入可立即交付依赖 |
| [Deep Analog](https://github.com/EtonMu/deep-analog/blob/main/MODEL_WEIGHTS.md) | 公开库明确不分发训练权重，主要通过托管演示 | 不列为本地可复现成品方案 |

PETAL [推理文件](https://github.com/jiacongfang/PETAL/blob/master/infer.py)保留内容图尺寸，但自带读写不覆盖本项目完整 ICC/方向/导出契约，因此即便采用也要复用 ShotSense 输入输出；[环境](https://github.com/jiacongfang/PETAL/blob/master/pyproject.toml)与[权重页面](https://huggingface.co/JiacongFang/PETAL)分别核查。SA-LUT 的非商业边界见[实际许可](https://github.com/Ry3nG/SA-LUT/blob/main/LICENSE)。研究用途可以考虑，不等于已运行成功。

单张参考图包含内容、光照和既有处理的混合信息。更像参考图的直方图，不保证目标照片的肤色和主体更好。若最终目标仍是三种稳定风格，先做可靠配方库更直接。

## 5. 怎样与当前方案结合

```mermaid
flowchart TD
    A[复用现有解码与 sRGB 规范化] --> B[源图分析和冻结执行计划]
    B --> C[按需技术适配：有界曝光/白平衡]
    C --> D[可替换配方：旧 v2 / 成熟 LUT / 离线烘焙 LUT]
    D --> E[仅在失败证据支持时增加软区域保护]
    E --> F[最终量化与源图总强度]
    F --> G[复用原尺寸缓存、预览、PNG/JPEG 导出]
    H[偏好记录] --> B
```

| 当前资产 | 处理决定 | 理由 |
|---|---|---|
| `photo_input.py`、JPEG解码 | 保留 | 已有格式/方向/ICC/尺寸限制 |
| `PhotoDelivery`、导出与缓存 | 保留并扩展计划标识 | 已有原尺寸像素、惰性导出；新版本需要准确记录实际 renderer，避免沿用旧通用引擎标识 |
| 源图哈希、技术端点、零强度、从源图重算 | 保留契约 | 换内核也应可复现、可回退 |
| `film_style.py` v2 | 冻结为旧配方与回归 | 不反复改旧输出，不因新路线删除对照 |
| 三组手写 palette/curve | 新内核允许替换 | 当前审美表达不是唯一方向，不需要兼容每个内部常数 |
| `lut_natural.py` | 可选技术底图 | 不作新风格必经的亮度/颜色抑制层 |
| `automatic_color.py`、`global_tone.py` | 复用统计/诊断，重新验证选择策略 | 当前门控与幅度服务于保守自然任务，不宜直接当新风格的质量上限 |
| 场景模型 | 作为建议与风险提示 | 场景相似度不等于摄影意图或语义蒙版 |
| 旧 RAW 六参数模型、Catalog、split | 保留、与新风格任务分开 | 六参数监督不含胶片审美；无需为风格任务重训原任务 |
| 批量与 RAW | 后续统一调用新配方接口，独立验收 | 单张可选风格现状不能宣称已改善全部入口；Linux RAW引擎适配是另一问题 |

建议新增的边界（尚未实施）：

- `style_assets`：cube/Hald读取、明确输入输出空间、插值与资产 manifest。
- `style_recipe`：配方注册、内部 float32、源图身份及强度语义；接口能接旧 v2 和新 LUT。
- `style_policy`：决定技术适配、配方和剂量；先简单受限规则，记录理由与置信度，数据足够后再学习。
- UI/worker：技术端点按需计算；用户主流程“一键推荐＋少量备选”，技术/风格双滑杆放高级选项，不要求新手自己选模型。

配方身份、逐图技术参数、用户剂量必须分别记录。不要把“调整曝光”混成“减小滤镜强度”，否则同一风格在照片之间难以保持一致。

## 6. 最小有判别力的下一轮实验

**第一轮只验证“当前手写配方是不是瓶颈”，暂不混入空间模型、分割和训练。**

1. 新建 development 来源组，优先 12 张贴近实际的个人/授权未精修照片；六套成熟资产先做空间/身份/通道标定，再在这些图上筛选，每方向保留一套。
2. 选定每方向配方后，分小轮比较：原图、旧v2、仅新LUT、新LUT＋轻量适配。联系表统一构图、显示大小和色彩；提供人脸、云层、灯牌与暗部原生裁剪。
3. 同时报告当前推荐和最佳备选。“用户从三个备选里挑中一张”可以说明配方库价值，不能冒称自动推荐已经成功。
4. 若仅新LUT已明显好看，优先落地新配方；若有界适配有额外收益，再保留适配；若重复出现同色区域冲突，才单独比较软蒙版或 SVDLUT 技术底图。
5. 未找到偏好改善时，区分配方目标不合适、输入已强处理、技术底图不足、全局映射能力不足；不要把任何失败统一归因于“需要更大模型”。

**第二轮才验证新方案能否推广。** 候选与推荐策略一起冻结，再使用按人物/场景/连拍去重的新来源组；保留 24 张作为小规模先导，而非通用质量证明。用户评价“愿不愿直接发布”“哪张更喜欢”“还需不需要改”，并列、两者都不满意、严重退化分列。任何自动推荐都必须在揭示偏好前记录。

上一版提到的 60% 是可商定的产品门槛示例，不是论文结论或统计验收标准；先明确比较对象、适用分母与严重失败条件，再冻结。小样本结果应报告原始数量和不确定性。助理评审只能辅助筛错，不能替用户宣布审美验证通过。

新加载器的工程验证应针对真实风险：非对称 LUT 检查通道/轴顺序、identity LUT、节点与随机点插值、灰阶及RGB/CMY渐变、色域边界和跨平台数值参考。照片验证包括不同肤色、混合光、逆光、夜色、已调色与黑白控制，以及原尺寸 PNG/ICC、缓存重置、预览导出一致和实际25/50MP资源消耗。

## 7. 什么情况下才值得“重来”

需要重建的是特定模块，触发条件可以明确：

- **重建风格内核：** 当前表达达不到选定样片的影调/颜色，或串行量化妨碍可控性。现在已经值得进行可插拔替换试验。
- **重建自动选择策略：** 候选中有好片，但默认经常选错风格/剂量。先收集偏好和失败，不必换图像执行器。
- **加入空间模型：** 全局配方和有界适配仍反复出现同色不同区域冲突，且局部对照显示改善。再试软蒙版或 SVDLUT。
- **训练新的小模型：** 已有稳定表达、可靠成对样片/偏好和按来源分组的数据，规则策略不能泛化。训练参数或配方排序器比重训完整像素网络更容易定位问题。
- **重建 RAW 底层：** 明确把更多 RAW、高动态范围、宽色域或16bit工作流列为核心需求，且当前解码/渲染契约无法覆盖。这是独立产品范围，不应混同为换胶片风格。

目前没有证据需要重写整个 App、重新标注原 Catalog 或从零训练所有模型。推荐的下一项实际交付是 **成熟配方与现有v2的小规模对照**，让画面对比决定风格内核的去留，再做逐图适配。

## 8. 偏好研究的补充依据

[Learning Personalized Photographic Style from Pairwise User Preferences（CVPR 2026）](https://hello-jinwoo.github.io/pps/)直接以同场景风格两两选择研究个人审美，支持“从用户的比较选择建立偏好”的方向。其公开数据包含专家、设备和生成等不同来源，不代表可以直接作为本项目纯调色真值；这里借鉴收集方式，不依赖其完整生成器或下载其数据。

本轮已完成研究、纠错、结构诊断和迁移决策。第三方配方实际效果、新模型构建、本机速度、真实用户偏好与新版本工程验收均仍待执行。
