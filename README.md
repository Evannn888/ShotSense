# ShotSense

Local photo adjustment with before/after comparison and original-resolution export. The project combines a working Streamlit prototype with separate experiments on tone, color correction and film-like palettes.

[中文说明](README.zh-CN.md) · [Current results](docs/status/STYLE_RESULTS.zh-CN.md) · [Progress checkpoint](docs/status/STYLE_CHECKPOINT.zh-CN.md)

## Current status

As of **2026-10-23**, the chosen direction is to improve the existing pipeline: keep input handling, color management, caching and native exports; develop tone adjustment and palette choices separately.

| Available in the application | Separate development experiments |
|---|---|
| Automatic adjustment for JPG/JPEG and opaque 8-bit PNG/WebP | 24 real RAW bases compared with current looks and six third-party LUTs |
| Original-resolution PNG/JPEG export and adjustment metadata | Gentle tone, scene restrictions and a stronger **manual** tone endpoint |
| Batch processing of up to five rendered photos | Portra400 70%, Fuji400H 70% and existing teal-orange palette candidates |
| Optional Warm Film, Clean Film and Teal & Orange looks; Natural remains default | Pure-WB diagnostic rejected for automatic chaining; manual color control is a design only |

On Linux, use the rendered-photo workflow. Automatic DNG and the RawTherapee-based Natural adjustment/fine-tuning route have not been adapted for Linux; the separate DNG parameter-research path is different.

The newer experimental recipes below have **not** replaced the application's defaults. Severe underexposure, mixed lighting, unwanted casts and photographic intent remain open quality problems. No sharpening or generated detail is applied.

## Actual before/after examples

These are saved outputs from **existing TRAIN development photos**, using a fixed camera-WB RAW development as the input. They are not expert-edited inputs or previously graded stock photographs. The examples illustrate visible gains and costs; they are not an unseen-photo success rate or independent human preference study.

### Indoor portrait: separate tone from palette

Left: fixed RAW base. Center: stronger manual tone only. Right: the same manual tone plus a third-party Portra400-style LUT at 70%. The stronger endpoint makes the face and white clothing easier to see; the final panel adds a palette choice. This is an explicit manual experiment, not the automatic default.

![Indoor portrait: fixed RAW base, stronger manual tone, and manual tone with Portra400-style LUT at 70%](docs/readme-assets/portrait-tone-style.jpg)

### Interior: improved readability; clipped highlights remain

Left: fixed RAW base. Right: stronger manual tone only, without a LUT. Interior surfaces are more visible; this does not reconstruct information already clipped in the window.

![Interior: fixed RAW base versus stronger manual tone without a LUT](docs/readme-assets/interior-tone.jpg)

### Backlit portrait: readability and a warmer palette

Left: fixed RAW base. Right: stronger manual tone plus the same Portra400-style LUT at 70%. The face becomes more readable, while the background becomes more strongly red/yellow. Palette preference remains image dependent.

![Backlit portrait: fixed RAW base versus manual tone and a 70% Portra400-style LUT](docs/readme-assets/backlight-style.jpg)

### A retained failure: neutralizing color can weaken the mood

Left: fixed RAW base. Right: the existing WB-only candidate. Blue-gray fog becomes warmer and grayer; both assistant reviewers preferred the original atmosphere. In this eight-photo diagnostic, seven outputs were exact identities and the yellow interior remained yellow. The WB candidate therefore stays out of the new automatic tone/style chain.

![Cold fog: the WB-only candidate weakens the original cool atmosphere](docs/readme-assets/wb-mood-cost.jpg)

These four lightweight README images are included with the documentation. They are layouts of saved previews, with no additional color adjustment, sharpening or photo inference. Full-resolution outputs and same-coordinate 512-pixel crops remain in the prepared local workspace; the [experiment reports](docs/status/STYLE_RESULTS.zh-CN.md) record their paths, hashes and negative cases. See [image sources, exact routes, hashes and licenses](docs/readme-assets/SOURCES.md).

## Saved-photo frontend workspace

The separate [photo workspace](frontend/README.md) presents 12 existing RAW-development cases with 9 actual saved routes each. It provides scene filtering, independent tone/palette selection, an aligned comparison slider, native 512-pixel crops and JPEG-preview/full-resolution-PNG downloads. It displays saved manual research results; new-photo upload and live processing remain in the Streamlit application below.

```bash
venv/bin/python frontend/server.py --port 8773
```

Open [http://127.0.0.1:8773/](http://127.0.0.1:8773/). Existing local experiment images are required: approximately 85.2 MiB of copied previews/crops stay local and are excluded from Git. See the [frontend notes](frontend/README.md) for source and verification details.

## Run the prepared local workspace

Use the existing project environment; do not reinstall a working `venv` just to open the app.

```bash
venv/bin/python -m streamlit run app/streamlit_app.py --server.address 127.0.0.1 --server.port 8501
```

Open [http://127.0.0.1:8501/](http://127.0.0.1:8501/), upload a supported photo, compare the result, then use **Save PNG to Downloads** or the browser download options. Direct saving writes to the Downloads directory on the computer running the service. JPEG export uses quality 95, 4:4:4 sampling and an sRGB profile; it is lossy. Photos are processed locally; saving requires an explicit action.

For the prepared Ubuntu workspace, the local launcher also selects the configured Torch device:

```bash
scripts/run_ubuntu.sh --server.headless=true --browser.gatherUsageStats=false
# Optional CPU override:
SHOTSENSE_DEVICE=cpu scripts/run_ubuntu.sh
```

For a **new environment**, inspect the [dependency lock](requirements.lock.txt), the locally retained handoff manifest and `scripts/setup_ubuntu.sh` before running setup. The Linux setup uses Python 3.9 and the existing dependency lock, supports CPU or the explicit `cu128` Torch build, and refuses to overwrite an existing `venv`. It finishes with a full handoff/model check that requires local assets, so it is not an unconditional fresh-clone installer. The default rendered-photo LUT assets are prepared with `scripts/prepare_adaptive_lut.py`. Preserve the experiment environment rather than copying a Mac virtual environment to Linux or upgrading dependencies for this documentation change.

A fresh Git checkout is not a complete copy of this prepared workstation. The four README comparison images and their license notices are provided under `docs/readme-assets/`; the full dataset, external adjustment/recognition/WB models, LUT assets and full experiment images stay local. Some runtime/setup changes are still uncommitted; check `git status` and the [checkpoint's Git scope](docs/status/STYLE_CHECKPOINT.zh-CN.md) before treating a checkout as a complete runtime release. The locally retained migration notes describe a historical transfer; newer style results are linked above.

## Application behavior and limits

- **Rendered photos:** JPG/JPEG and opaque 8-bit PNG/WebP are supported by Automatic and Natural color workflows. EXIF orientation and embedded ICC conversion are handled before processing.
- **Exports:** native-photo workflows provide original-resolution 8-bit sRGB PNG, high-quality JPEG and matching JSON. Manual exposure / Legacy approximate-preview PNGs are limited to a 1600-pixel longest edge. Display previews are smaller than native exports. Zero adjustment strength follows the workflow's input contract; for a DNG route, the baseline is a camera-WB development, not sensor RAW data.
- **Batch:** up to five rendered photos, processed sequentially with pause/retry and ZIP export. DNG batch is not supported.
- **Bounds:** 128 MB input limit, 64 MP rendered-photo limit, 40 MP DNG limit and a 60-second processing-worker timeout. Batch export is limited to 256 MB. These are bounds, not a guarantee that every maximum-size input finishes in time.
- **Unsupported inputs:** transparent/animated images, 16-bit PNG, TIFF, HEIC and RAW extensions other than the separate DNG routes.

**Platform boundary:** current RawTherapee integration is pinned to a macOS 5.11 binary and manifest. Automatic DNG, Natural adjustment and that workflow's fine tuning require this engine; they are **not yet adapted for Linux**. Installing an arbitrary system RawTherapee does not establish compatibility. The separate rawpy/ONNX DNG parameter-research CLI is a different path.

In **Automatic → Photo style → Choose a look**, the existing film-style branch offers Warm Film, Clean Film and Teal & Orange for rendered photos. Named looks start at **70% style / 0% technical correction**; Natural is the default. These built-in looks are separate from the new mature-LUT experiments pictured above. Experimental workflow/color options are in **Advanced options**. Scene-aware and improved automatic-color options remain experimental; a gate passing or an output staying unchanged does not establish that the photo looks better.

## Research results and evidence

| Experiment | Sources / native outputs | What it establishes |
|---|---|---|
| [Real RAW style comparison](artifacts/experiments/style_lut_comparison_v3_raw/REPORT.zh-CN.md) | 24 / 384 | Current looks versus six fixed third-party LUTs; tone and cast limitations remain |
| [Gentle technical base](artifacts/experiments/style_recipe_v1/REPORT.zh-CN.md) | 24 / 312 | Mild readability gains; severe dark faces and yellow casts remain |
| [Scene restrictions](artifacts/experiments/style_recipe_v2_scene/REPORT.zh-CN.md) | 24 / 288 | Some mood protection, with possible dark-face regressions |
| [Stronger manual tone](artifacts/experiments/style_recipe_v3_manual/REPORT.zh-CN.md) | 12 / 144 | Useful selected examples, with noise, mood and endpoint costs |
| [WB-only diagnostic](artifacts/experiments/style_recipe_v4_wb/REPORT.zh-CN.md) | 8 / 16 | Seven identities and one unwanted mood change; no automatic promotion |

Counts include reused controls and identical outputs. The technical, scene, manual and WB experiments have independent numeric checks and actual assistant image reviews. These checks establish source binding, execution and export behavior; they do not replace human preference evaluation. Preserved failed audits, incomplete browser gates and dataset limitations are documented in each report. The final revised WB gallery browser check is still incomplete.

The earlier public-photo expansion was stopped after the user identified already graded sources. Those images remain palette-transfer references; they are not evidence of improvement from unedited photos. New algorithms and promotion decisions require separately frozen experiments and new source-grouped evaluation.

## Legacy RAW parameter research

The separate recommender combines EfficientNet-B0 semantic features with 132-dimensional Lab statistics from linear RAW development. It predicts the arithmetic mean of five FiveK experts' **absolute legacy Camera Raw PV2003 parameters**. Only Exposure and HighlightRecovery passed the historical recommendation gate; Contrast, Saturation, Temperature and Tint remain experimental. HighlightRecovery is not modern Highlights.

```bash
venv/bin/python -m src.inference path/to/input.dng --output result.json --preview input.jpg
```

This is parameter research, not a way to reproduce an expert's full rendering. Catalog extraction, preprocessing and training require the locally retained dataset, read-only Catalog, matching processing versions and fixed splits. Full test-suite results depend on these assets and platform-specific binaries; no new full-suite pass is claimed for this README revision. See [model acceptance](artifacts/model/ACCEPTANCE.md), [model roadmap](docs/plans/MODEL_IMPROVEMENT_PLAN.md) and the [master plan](SHOTSENSE_MASTER_PLAN.md).

## Project map

| Path | Purpose |
|---|---|
| `app/`, `src/` | Streamlit interface, image processing and parameter inference |
| `scripts/`, `tests/` | Preparation tools and functional checks |
| `docs/readme-assets/` | Lightweight, source-bound before/after examples and license notices |
| [`docs/`](docs/README.md) | Plans, research notes, current status and handoff notes; start with the index |
| `artifacts/experiments/` | Frozen protocols, reports, receipts, reviews and locally retained outputs |
| `data/` | Local RAWs, Catalog, caches and external model assets; excluded from Git |
| [STYLE_RESULTS.zh-CN.md](docs/status/STYLE_RESULTS.zh-CN.md) | Current visual comparisons and decisions |
| [STYLE_CHECKPOINT.zh-CN.md](docs/status/STYLE_CHECKPOINT.zh-CN.md) | Resume point, known limitations and Git checkpoint scope |

## Image and model provenance

The README's FiveK examples are included for **research comparison**, under the retained Adobe / Adobe+MIT research notices; they are not general commercial photo assets. Individual source-photographer attribution is supplied where the saved metadata identifies it. Third-party Portra/Fuji-named Hald LUTs come from the pinned Natron / Pat David collection under its retained attribution/license terms; they are not Kodak or Fujifilm official products. The existing DeepWB model uses CC BY-NC-SA 4.0. See [per-image provenance and original notices](docs/readme-assets/SOURCES.md) before reusing these materials.
