# 代码重构评估（2026-11-30）

**结论：不需要大重构。** 先补版本控制，再做三处小改动，其余保持原样。对应[主计划](../../SHOTSENSE_MASTER_PLAN.md)的 M0 和 M2。

## 数据

只读统计，未改动任何代码。

| 目录 | 文件数 | 行数 | 超过 120 字符的行 | 一行多条语句的行 |
|---|---:|---:|---:|---:|
| `src/` | 34 | 4,436 | 90 | 174 |
| `app/` | 1 | 939 | 77 | 40 |
| `scripts/` | 32 | 3,167 | 201 | 367 |
| `tests/` | 39 | 3,812 | 38 | 176 |

- 最长的函数：`film_style._render` 131 行、`extract_labels.extract_labels` 112 行、`train._train` 86 行、`photo_engine.process_photo` 82 行。应用里最长的是 `film_style_controls`，77 行。
- 应用文件 939 行、28 个函数，规模还能维护。

## 运行时模块和研究模块

从 `app/streamlit_app.py` 出发（包括函数内部的延迟 import），能走到 22 个 `src/` 模块：

`adaptive_lut`、`automatic_color`、`color_lighting_candidate`、`color_pipeline`、`dataset`、`film_style`、`global_tone`、`image_io`、`inference`、`jpeg_inference`、`jpeg_restoration`、`lut_natural`、`parameters`、`photo_batch`、`photo_delivery`、`photo_engine`、`photo_input`、`preprocess`、`preview`、`scene_policy`、`semantic_candidate`、`white_balance`

另外 12 个不在应用运行路径上：
- **RAW 训练工具**（保留）：`extract_labels`、`model`、`train`、`evaluation`，以及命令行入口 `export_onnx`。
- **研究候选**（只被脚本、测试和冻结实验使用）：`finetune_candidate`、`jpeg_curve_candidate`、`jpeg_illumination_candidate`、`jpeg_noise_candidate`、`jpeg_shadow_guard`、`jpeg_spatial_candidate`、`local_tone`。

运行时模型和资产放在 `artifacts/` 下：`artifacts/model`（RAW 参数模型）、`artifacts/jpeg_restoration`（HVI 修复）、`artifacts/photo_engine`（RawTherapee 清单）和 `artifacts/torch`。生产代码不引用 `artifacts/experiments/`。

## 问题与建议（按执行顺序）

1. **先补版本控制。** 这是前提。7 个运行时模块从未提交：`automatic_color`、`color_lighting_candidate`、`film_style`、`global_tone`、`photo_batch`、`photo_delivery`、`photo_input`。另有 4 个生产文件有未提交修改：`app/streamlit_app.py`、`src/adaptive_lut.py`、`src/lut_natural.py`、`src/photo_engine.py`。提交之前做任何重构都没有安全的回退点。
2. **让测试在 Linux 上转绿。** 14 个失败分三类：
   - 9 个需要 macOS 版 RawTherapee：`test_photo_engine.py` 7 个（其中 1 个表现为 Streamlit KeyError），`test_photo_fine_tuning.py` 2 个。
   - 1 个要加载 macOS 的 `trilinear-reference.dylib`：`test_adaptive_lut.py`。
   - 4 个使用 Mac 上冻结的参考数值：`test_inference.py` 2 个、`test_letterbox_pipeline.py` 1 个、`test_white_balance.py` 1 个。

   前 10 个按"二进制能否在本机执行"自动跳过，不按操作系统名判断；后 4 个补 Linux 参考值，保留 Mac 参考值，不放宽容差。
3. **工作流登记表。** 应用有 5 个工作流，处理入口分散在 `lut_natural.process_jpeg`、`adaptive_lut.process_jpeg`、`automatic_color.process_photo`、`color_lighting_candidate.process_photo`、`photo_engine.process_photo`、`inference`、`jpeg_restoration` 等处。`app/streamlit_app.py` 第 311 行用嵌套条件表达式选子进程模块，每加一个配方都要改好几处。改法：用一张登记表写清每个工作流的名称、模块、版本、支持格式和可用性检测，路由、缓存标识和界面都从这张表读；当前机器上不可用的工作流直接隐藏。预计几十行改动。
4. **候选配方通过盲测后再搬进 `src/`。** 如果 M2 的"温和明暗 + Portra 70%"胜出，把 `artifacts/experiments/style_recipe_v1/technical_base.py` 的相关部分、Hald LUT 加载和 Portra 资产搬进 `src/` 并补测试。运行时不从 `artifacts/experiments/` 导入。
5. **代码风格只在改动时整理。** 新代码不写一行多条语句，单行不超过 120 字符；改到哪个文件就顺手整理哪个文件。

## 不建议做的事

- **把研究模块移出 `src/`**：冻结实验按路径和哈希引用它们，测试也直接 import。移动会破坏可追溯性，收益很小；在本文件里标注清楚就够了。
- **全量格式化**：几乎所有文件的哈希都会变，冻结记录无法再直接核对，真实改动也会被淹没。
- **现在就拆分应用文件**：939 行还能维护。先用登记表减少分支，之后仍然难改再拆。
- **为处理管线引入插件框架或抽象基类**：现在只有一条主线，登记表就够了。
- **重命名 `scripts/test_paired_jpeg_pilot.py` 和 `scripts/test_shadow_guard.py`**：它们不是 pytest 用例，但被其他脚本 import，也被冻结记录引用。`pytest.ini` 只收集 `tests/`，不会误跑。
