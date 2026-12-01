# M1 照片数据集调研（2026-11-30）

目的：为[主计划](../../SHOTSENSE_MASTER_PLAN.md) M1 的盲测找照片，至少 60 张，分成开发集和验收集各 30 张。本次只做调研，没有下载任何数据。

## 筛选标准

1. **未经人工后期**，是相机或手机直出。2026-10-23 已确认公开发布的作品多半调过色，不能当"原片"。
2. **尽量是手机照片**，因为产品面向的就是手机照片。
3. **场景覆盖**人像、室内混合光、逆光/高动态、夕阳、夜景、风景。
4. **许可**允许本地研究使用，并能记录来源。
5. **能下载、体量可控**，且不与以前用过的 FiveK、Wikimedia Commons、Pexels、Unsplash 样本重叠。

## 候选对比

| 数据集 | 内容 | 场景 | 许可与条款 | 获取方式 | 结论 |
|---|---|---|---|---|---|
| [SPAQ](https://github.com/h4nwei/spaq)（CVPR 2020） | 11,125 张，66 款手机拍摄，原图约 600 万像素以上；附质量分（MOS）、5 项属性分（亮度、色彩、对比、噪声、清晰度）、9 类场景标签和 EXIF。包含真实缺陷：模糊、噪声、曝光和偏色问题 | 人像、室内、夜景、风景、城市、动物、植物、静物；没有逆光、夕阳标签 | 作者声明仅限教育和研究、免费使用，不得作为商业产品的基础 | 官方 Google Drive 或百度网盘；Hugging Face 镜像为 7 个分卷，共 34.8 GB，需要全部下载才能解压 | **推荐，作主来源** |
| [HDR+ Burst](https://hdrplusdata.org/dataset.html)（Google，2016） | 3,640 组连拍，来自 Nexus 5/6/5X/6P、Pixel、Pixel XL；每组有手机 HDR+ 流水线的最终输出 `final.jpg`（JPEG 质量 95） | 精选子集 153 组，以高动态、弱光等难拍场景为主 | CC BY-SA 4.0 | 公共存储桶，可匿名逐个下载；子集只下 `final.jpg` 约 0.6 GB（单张 1.6–6.4 MB） | **推荐，补逆光、高动态和夕阳** |
| [PIQ23](https://github.com/DXOMARK-Research/PIQ2023)（DXOMARK，2023） | 5,116 张人像，100 多款手机，50 个场景；室外、室内、弱光、夜景 | 只有人像 | 仅限非商业研究；被拍摄者已同意用于公开研究；作者要求时须删除相应图片 | 需要本人填表申请，获批后邮件发送临时链接，约 5 GB | 可选：补人像，需要你自己申请 |
| [QA4Camera](https://ieee-dataport.org/documents/qa4camera) | 15 款手机、100 个场景，共 1,500 张 | 明确包含逆光、高动态、夜景、人像 | CC BY 4.0 | 需要 IEEE DataPort 登录或订阅；训练集 6.65 GB | 可选：访问受限 |
| [NTIRE 2025 夜景渲染](https://zenodo.org/records/15213321) | 手机 RAW 与相机参考 | 夜景 | CC BY 4.0 | RAW 压缩包 47.3 GB | 不推荐：体量大，还要自行渲染 |
| [PhotoTriage](https://pixl.cs.princeton.edu/pubs/Chang_2016_ATF/index.php)（2016） | 15,545 张未修的个人相册照片 | 生活照 | 未写明 | 数据集网站域名已失效 | 当前无法获取 |
| [LSD 弱光数据集](https://arxiv.org/abs/2503.06898v3)（2025） | 6,425 对弱光配对图 | 弱光 | — | — | 不推荐：用于弱光增强训练，不是普通照片 |
| FiveK、Pexels、Unsplash、Commons 精选作品 | — | — | — | — | 不用于 M1：FiveK 已在多轮实验中反复使用；其余多为调过色的作品 |

## 推荐组合（60 张）

| 场景 | 来源 | 张数 |
|---|---|---:|
| 人像 | SPAQ「human」 | 10 |
| 室内（含混合光） | SPAQ「indoor scene」 | 10 |
| 夜景 | SPAQ「night scene」 | 10 |
| 风景、城市 | SPAQ「landscape」「cityscape」 | 10 |
| 静物、美食、植物 | SPAQ「still life」「plant」 | 5 |
| 逆光、高动态 | HDR+ 子集 | 10 |
| 夕阳 | HDR+ 子集 | 5 |

**抽样步骤**
1. SPAQ 去掉「others」类和清晰度属性分低于 30 的严重模糊图，因为模糊会干扰对颜色和明暗的判断。其余缺陷（噪声、曝光、偏色）保留，它们正是新手照片的常见问题。
2. SPAQ 里有 1,000 张是不同手机拍同一场景，每个场景最多留一张，避免近似重复。
3. HDR+ 子集按原图人工归入"逆光/高动态"和"夕阳"。只看原图，不看任何处理结果。
4. 固定随机种子，按场景分层抽样，再按场景各分一半给开发集和验收集。
5. 冻结验收集清单（文件名、sha256、来源、许可、EXIF）后，才能生成处理结果。
6. 照片只在本地使用，不再分发；HDR+ 衍生图如要公开，需按 CC BY-SA 4.0 署名并以相同许可发布。

## 局限

- 这两个数据集只能近似代表"你的照片"：SPAQ 大约是 2019 年前后的手机，HDR+ 是 2014–2016 年的 Google 手机。现在主流手机的 HDR 色调映射更强，盲测结论只说明候选在"一般手机照片"上是否更受偏好。等你有自己的照片时，再补 10–20 张验证。
- SPAQ 没有逆光、夕阳标签，所以这两类需要人工按原图归类。

## 下载规模

- SPAQ：34.8 GB（分卷压缩），`/data` 目前有 550 GB 可用空间。
- HDR+ 子集：只下 `final.jpg` 约 0.6 GB，可以直接用 HTTPS 下载，不需要 gsutil。
- PIQ23：约 5 GB，需要你本人申请。

## 下载记录

2026-11-30 已按上面的规则下载：SPAQ 60 张（45 张主选、15 张备用，181.7 MB，只按字节范围读取选中的文件），HDR+ 子集 153 张成片（604.5 MB），全部通过校验。照片在 `data/m1_photos/`，脚本、挑选记录和清单在 [artifacts/experiments/m1_photo_sets/](../../artifacts/experiments/m1_photo_sets/README.zh-CN.md)。

## 来源

- SPAQ：[GitHub](https://github.com/h4nwei/spaq)、[论文](https://ece.uwaterloo.ca/~z70wang/publications/cvpr20_smartphone.pdf)、[Hugging Face 镜像](https://huggingface.co/datasets/AaronCIH/IQA_dataset/tree/main/SPAQ)、[使用条款说明](https://huggingface.co/datasets/IntMeGroup/IQA/blob/main/Readme.txt)
- HDR+：[数据说明](https://hdrplusdata.org/dataset.html)、[Google 研究博客](https://research.google/blog/introducing-the-hdr-burst-photography-dataset/)
- PIQ23：[GitHub](https://github.com/DXOMARK-Research/PIQ2023)、[论文](https://arxiv.org/pdf/2304.05772)
- QA4Camera：[IEEE DataPort](https://ieee-dataport.org/documents/qa4camera)
- NTIRE 2025 夜景渲染：[Zenodo](https://zenodo.org/records/15213321)
- PhotoTriage：[项目页](https://pixl.cs.princeton.edu/pubs/Chang_2016_ATF/index.php)
- LSD：[arXiv](https://arxiv.org/abs/2503.06898v3)
