# Film-style v2 engineering audit

Date: 2026-10-20. This records development and engineering checks only. It does not include held-out results or authorize a rollout.

## Test receipts

- The focused film-style contract suite passed: **11 passed** (`test_receipt.xml`).
- The focused legacy integration selection reported **62 passed, 9 failed** (`focused_legacy_integration_tests.xml`). All nine failing node IDs were matched exactly to failures in the verified 75-file pre-change Linux snapshot: **1** macOS LUT-reference dylib, **7** bundled macOS RawTherapee executable cases, and **1** WB golden-pixel quantization mismatch. The snapshot itself reproduced 14 failures; this focused selection contains nine of those failures. The comparison is recorded in `focused_failure_comparison.json`. Earlier macOS-era passes remain cross-platform history and are not treated as evidence that these are new Linux regressions.
- No tests were rerun while preparing this audit, and no tolerances or pixel code were changed.

## Native-resolution engineering check

The three independent-process receipts in `native/` use the same real **8192 × 6144 (50.33 MP)** JPEG, SHA-256 `2fc5b672331cfb4e4556522c5dc8a7e871200a612012936c9a73be9e24558ff3`. For warm, clean, and teal-orange, style strength 0 returned source-identical pixels; style strength 1 encoded and decoded as native-size RGB PNG with sRGB metadata and exact decoded-pixel hash. The source-file hash was unchanged. All three had zero newly all-black pixel positions and zero newly-255 channels.

| Preset | Wall time | Peak RSS | New zero-valued channels at style 100 |
|---|---:|---:|---:|
| Warm Film | 53.98 s | 1,899,256 KiB | 3,594,437 (2.381% of source nonzero channels) |
| Clean Film | 54.76 s | 2,048,676 KiB | 1,000,529 (R 0.391%, G 0%, B 1.598%) |
| Teal Orange | 53.73 s | 2,048,560 KiB | 10,968,438 (R 20.590%, G 0%, B 1.204%) |

Channel zeros are reported separately from the all-black-pixel gate; they are not claimed to be absent. Root visually inspected the teal-orange worst tile and found substantial red-channel loss in very dark regions with weakened local texture. A detailed warm crop attempt was interrupted before producing a crop, so no warm crop is claimed. Full receipts and the teal tile are under `native/`.

## Style-dose 70 development check

`dose70_dev/dose70_validation.json` records blending cached style-100 output with the original source using the same rounded uint8 blend as `compose(style_strength=0.7)`. A small-array exact comparison confirms the blend semantics. Nine native-size development outputs (three presets for each of portrait_skin-07, landscape_flatlight-28787309, and night_dimintent-11866546) were encoded and decoded; the overview is `dose70_dev/style070_dev_overview.jpg`.

On the low-light development image, new zero-channel rates fell from 11.69%/41.53%/63.63% at style 100 to 3.02%/3.02%/3.02% at style 70 for warm/clean/teal. The cached 512 × 512 worst teal tile went from 262,128 new red zeros at 100 to zero at 70; the source/70/100 comparison is `dose70_dev/teal_orange--native50mp-hotspot--source-style070-style100.png`. The portrait and flat-light landscape development cases had no new zero channels at either measured strength. These are development-dose observations, not a claim that style 70 is universally safe or preferred. No full-image 50 MP style-70 render was performed.

The 70% dose is an approved UI-default proposal from the parent review; independent delivery freeze and the single held-out acceptance gate are still pending. No held-out files were opened for this audit.
