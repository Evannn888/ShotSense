# README comparison-image sources

These four JPEGs are documentation layouts of **previously saved experiment previews**. No RAW development, WB/tone/style inference, relighting, denoising, sharpening or new color adjustment was run to create them. Images were proportionally reduced, placed on a gray background, labelled and JPEG-encoded. They are lossy documentation previews; native PNGs remain local evidence.

**Fixed RAW base** means the existing deterministic camera-WB sRGB development, not untouched sensor pixels. The manual tone/palette examples are offline research choices, not automatic/default application results. The WB pair is explicitly a negative mood-tradeoff example, not an accepted quality improvement.

## Source-photo terms and attribution

All four source photographs are MIT-Adobe FiveK research inputs. The preserved terms restrict use to research purposes, exclude commercial advantage, require the copyright/license to accompany copies, and prohibit endorsement claims. The local record does not establish which of the two legal file lists applies to each image, so both original notices are retained. Do not infer a general commercial-use grant or an independently verified photographer identity from DNG metadata.

- [Adobe research license](licenses/LicenseAdobe.txt)
- [Adobe + MIT research license](licenses/LicenseAdobeMIT.txt)

Source page recorded in the experiment: https://data.csail.mit.edu/graphics/fivek/ . No files were downloaded during this documentation build.

## Palette and WB provenance

The Portra400-named Hald is credited to **Pat David** in the NatronGitHub/clut collection, pinned to commit `af7b50d4caf6244fb6895a647f5b6a84efe7931a`. The saved upstream README declares **CC BY-SA 4.0** and retains the trademark/non-endorsement notice. This is a third-party approximation name, not a Kodak/Fujifilm-certified simulation. The LUT bytes were not changed; the selected saved output used a 70% blend.

- [Unmodified upstream license declaration, attribution and trademark text](licenses/lut/UPSTREAM_README.md)
- [Existing acquisition/provenance record](licenses/lut/PROVENANCE.md)
- [Existing pinned collection manifest](licenses/lut/manifest.json)
- [Existing DeepWB model license](licenses/DeepWB-LICENSE.md) (WB-only diagnostic; frozen model/recipe unchanged)

## Exact saved inputs

### portrait-tone-style.jpg

Source: `raw-a0133` / `a0133-050724_185320__I2E5160.dng`. DNG metadata credit: Individual source photographer not identified in local DNG header.

Original DNG URL recorded in the source manifest: https://data.csail.mit.edu/graphics/fivek/img/dng/a0133-050724_185320__I2E5160.dng

Columns, left to right:

- `original` from `style_recipe_v3_manual`; saved preview `artifacts/experiments/style_recipe_v3_manual/results/raw-a0133/original.preview.jpg` (1280×853), native `artifacts/experiments/style_recipe_v3_manual/results/raw-a0133/original.png` (3522×2348).
- `strong_manual` from `style_recipe_v3_manual`; saved preview `artifacts/experiments/style_recipe_v3_manual/results/raw-a0133/strong_manual.preview.jpg` (1280×853), native `artifacts/experiments/style_recipe_v3_manual/results/raw-a0133/strong_manual.png` (3522×2348).
- `strong_portra400_70` from `style_recipe_v3_manual`; saved preview `artifacts/experiments/style_recipe_v3_manual/results/raw-a0133/strong_portra400_70.preview.jpg` (1280×853), native `artifacts/experiments/style_recipe_v3_manual/results/raw-a0133/strong_portra400_70.png` (3522×2348).

The full source/preview/native/record hashes, dimensions, route labels, placement and output hash are in [manifest.json](manifest.json).

### interior-tone.jpg

Source: `raw-a0072` / `a0072-IMG_5048.dng`. DNG metadata credit: unknown.

Original DNG URL recorded in the source manifest: https://data.csail.mit.edu/graphics/fivek/img/dng/a0072-IMG_5048.dng

Columns, left to right:

- `original` from `style_recipe_v3_manual`; saved preview `artifacts/experiments/style_recipe_v3_manual/results/raw-a0072/original.preview.jpg` (853×1280), native `artifacts/experiments/style_recipe_v3_manual/results/raw-a0072/original.png` (2602×3906).
- `strong_manual` from `style_recipe_v3_manual`; saved preview `artifacts/experiments/style_recipe_v3_manual/results/raw-a0072/strong_manual.preview.jpg` (853×1280), native `artifacts/experiments/style_recipe_v3_manual/results/raw-a0072/strong_manual.png` (2602×3906).

The full source/preview/native/record hashes, dimensions, route labels, placement and output hash are in [manifest.json](manifest.json).

### backlight-style.jpg

Source: `raw-a0472` / `a0472-MB_040506_010.dng`. DNG metadata credit: Mark Beckelman.

Original DNG URL recorded in the source manifest: https://data.csail.mit.edu/graphics/fivek/img/dng/a0472-MB_040506_010.dng

Columns, left to right:

- `original` from `style_recipe_v3_manual`; saved preview `artifacts/experiments/style_recipe_v3_manual/results/raw-a0472/original.preview.jpg` (1280×852), native `artifacts/experiments/style_recipe_v3_manual/results/raw-a0472/original.png` (3088×2055).
- `strong_portra400_70` from `style_recipe_v3_manual`; saved preview `artifacts/experiments/style_recipe_v3_manual/results/raw-a0472/strong_portra400_70.preview.jpg` (1280×852), native `artifacts/experiments/style_recipe_v3_manual/results/raw-a0472/strong_portra400_70.png` (3088×2055).

The full source/preview/native/record hashes, dimensions, route labels, placement and output hash are in [manifest.json](manifest.json).

### wb-mood-cost.jpg

Source: `raw-a0903` / `a0903-_DSC0025.dng`. DNG metadata credit: Individual source photographer not identified in local DNG header.

Original DNG URL recorded in the source manifest: https://data.csail.mit.edu/graphics/fivek/img/dng/a0903-_DSC0025.dng

Columns, left to right:

- `original` from `style_recipe_v4_wb`; saved preview `artifacts/experiments/style_recipe_v4_wb/results/raw-a0903/original.preview.jpg` (1280×848), native `artifacts/experiments/style_recipe_v4_wb/results/raw-a0903/original.png` (3040×2014).
- `wb_only` from `style_recipe_v4_wb`; saved preview `artifacts/experiments/style_recipe_v4_wb/results/raw-a0903/wb_only.preview.jpg` (1280×848), native `artifacts/experiments/style_recipe_v4_wb/results/raw-a0903/wb_only.png` (3040×2014).

The full source/preview/native/record hashes, dimensions, route labels, placement and output hash are in [manifest.json](manifest.json).

## Rebuild

From the repository root, with the historical local experiment inputs still present:

```sh
venv/bin/python artifacts/experiments/readme_refresh_20261023/build_readme_assets.py
```

The builder verifies recorded native/preview hashes, binds each source record and its original DNG hash, checks prior documentation input hashes on rebuild, and checks historical freeze bytes before/after. It never writes historical inputs. Only the four documentation JPEGs, this source note, copied license texts and the document manifest are outputs.
