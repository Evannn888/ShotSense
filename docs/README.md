# ShotSense 文档索引

根目录只保留入口文件：

- `README.md` / `README.zh-CN.md`：项目说明、当前能力与边界
- `SHOTSENSE_MASTER_PLAN.md`：主计划 v4，包括目标、路线图、盲测验收协议和进度日志（`ANTIGRAVITY.md` 要求它留在根目录）
- `ANTIGRAVITY.md`：代理工作协议

其余文档按用途放在本目录下：

| 目录 | 用途 |
|---|---|
| [plans/](plans/) | 实施计划与路线图 |
| [research/](research/) | 方案调研、数据集与调色光影研究 |
| [status/](status/) | 当前实图结果入口与续接检查点 |
| [handoff/](handoff/) | 换机、Ubuntu 迁移与研究包交接说明 |
| [archive/](archive/) | 已被取代的旧版文档，只读保存 |
| [readme-assets/](readme-assets/) | README 实图对比、来源与许可证 |

## plans/

- [CODE_REFACTOR_ASSESSMENT.zh-CN.md](plans/CODE_REFACTOR_ASSESSMENT.zh-CN.md)：代码重构评估，结论是不需要大重构（2026-11-30）
- [MODEL_IMPROVEMENT_PLAN.md](plans/MODEL_IMPROVEMENT_PLAN.md)：参数预测模型改进计划（2026-10-02）
- [PREVIEW_IMPROVEMENT_PLAN.md](plans/PREVIEW_IMPROVEMENT_PLAN.md)：预览渲染改进计划（2026-10-02）
- [STYLE_OUTPUT_PLAN.zh-CN.md](plans/STYLE_OUTPUT_PLAN.zh-CN.md)：「出片」风格重新研究与实施方案（2026-10-22）
- [COLOR_LIGHTING_ROADMAP.zh-CN.md](plans/COLOR_LIGHTING_ROADMAP.zh-CN.md)：调色与光影首轮路线概要（2026-10-18）

## research/

- [M1_PHOTO_DATASETS.zh-CN.md](research/M1_PHOTO_DATASETS.zh-CN.md)：M1 盲测照片数据集调研，推荐 SPAQ 加 HDR+（2026-11-30）
- [EXISTING_SOLUTIONS_RESEARCH.md](research/EXISTING_SOLUTIONS_RESEARCH.md)：现有方案调研与实际可用性
- [DATASET_RECOMMENDATIONS.md](research/DATASET_RECOMMENDATIONS.md)：数据集推荐
- [OPTIMIZATION_RESEARCH.md](research/OPTIMIZATION_RESEARCH.md)：优化研究与后续实验建议（2026-10-02）
- [COLOR_LIGHTING_RESEARCH.zh-CN.md](research/COLOR_LIGHTING_RESEARCH.zh-CN.md)：调色与光影详细研究（2026-10-18）
- [STYLE_ARCHITECTURE_REVIEW.zh-CN.md](research/STYLE_ARCHITECTURE_REVIEW.zh-CN.md)：风格方案架构复核，改良还是重建（2026-10-22）

## status/

- [STYLE_RESULTS.zh-CN.md](status/STYLE_RESULTS.zh-CN.md)：当前实图结果与结论入口
- [STYLE_CHECKPOINT.zh-CN.md](status/STYLE_CHECKPOINT.zh-CN.md)：续接位置、未完成项与 Git 范围（2026-10-23）

## handoff/

- [HANDOFF.zh-CN.md](handoff/HANDOFF.zh-CN.md)：Ubuntu 交接说明（2026-10-17）
- [RESEARCH_TRANSFER.zh-CN.md](handoff/RESEARCH_TRANSFER.zh-CN.md)：完整研究材料迁移说明（2026-10-17）

## archive/

- [MASTER_PLAN_V3.1_2026-11-30.md](archive/MASTER_PLAN_V3.1_2026-11-30.md)：重订前的主计划全文，含 2026-10-02 至 2026-11-30 的全部章节和进度日志。冻结实验引用的旧章节都在这里。

## 旧路径对照

这些文档以前放在项目根目录。`artifacts/` 下的历史报告和清单保持原样，其中若仍写着旧路径，请按下表找到新位置。

| 旧路径（根目录） | 现在的位置 |
|---|---|
| `EXISTING_SOLUTIONS_RESEARCH.md` | `docs/research/EXISTING_SOLUTIONS_RESEARCH.md` |
| `DATASET_RECOMMENDATIONS.md` | `docs/research/DATASET_RECOMMENDATIONS.md` |
| `OPTIMIZATION_RESEARCH.md` | `docs/research/OPTIMIZATION_RESEARCH.md` |
| `COLOR_LIGHTING_RESEARCH.zh-CN.md` | `docs/research/COLOR_LIGHTING_RESEARCH.zh-CN.md` |
| `STYLE_ARCHITECTURE_REVIEW.zh-CN.md` | `docs/research/STYLE_ARCHITECTURE_REVIEW.zh-CN.md` |
| `MODEL_IMPROVEMENT_PLAN.md` | `docs/plans/MODEL_IMPROVEMENT_PLAN.md` |
| `PREVIEW_IMPROVEMENT_PLAN.md` | `docs/plans/PREVIEW_IMPROVEMENT_PLAN.md` |
| `STYLE_OUTPUT_PLAN.zh-CN.md` | `docs/plans/STYLE_OUTPUT_PLAN.zh-CN.md` |
| `COLOR_LIGHTING_ROADMAP.zh-CN.md` | `docs/plans/COLOR_LIGHTING_ROADMAP.zh-CN.md` |
| `STYLE_RESULTS.zh-CN.md` | `docs/status/STYLE_RESULTS.zh-CN.md` |
| `STYLE_CHECKPOINT.zh-CN.md` | `docs/status/STYLE_CHECKPOINT.zh-CN.md` |
| `HANDOFF.zh-CN.md` | `docs/handoff/HANDOFF.zh-CN.md` |
| `RESEARCH_TRANSFER.zh-CN.md` | `docs/handoff/RESEARCH_TRANSFER.zh-CN.md` |
