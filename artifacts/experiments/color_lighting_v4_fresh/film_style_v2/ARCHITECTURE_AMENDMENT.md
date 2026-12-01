# Film style v2 architecture amendment

Date: 2026-10-20. This amendment authorizes a development-only revision after the first-six v1 review. It does not authorize held-out processing, a production default change, or an alteration to the v4 natural baseline.

## Reason for v2

The first six frozen development previews were reviewed as labeled overview comparisons. The looks remained safe and coherent, but the most immediate difference on most images was tonal shaping; color direction was not distinct enough for the user's “胶片 / 网红 / 能出片” goal. Warm and clean often read as small tonal variations, backlight and sunset reduced palette visibility, and teal-orange was clearer only in some scenes. This is a small subjective preview set, not a general quality or preference result. The v1 core, tests, app integration and evaluator were archived at `../film_style_v1/source_snapshot_v1.zip` with hash receipt `../film_style_v1/source_snapshot_v1.json`; v1 development outputs and freeze remain preserved.

## Contract retained

- Keep `VERSION='film-style-v2'`, the public functions and argument names unchanged, and preset IDs `warm_film`, `clean_film`, and `teal_orange`. Keep source-bound serialized plans, explicit technical/style strengths, immutable-source recomposition, and exact identity at both strengths zero. Keep the current app integration compatible with the dynamic version field.
- Retain the endpoint-anchored tone curves and the tested smooth neutral-anchored linear-sRGB gamut mapping from v1. Do not compensate for weak looks by applying a uniform brightness lift or a global orange cast.
- Retain smooth high-chroma tapering and the all-channel full-range 0–255 RGB/CMY ramp continuity checks. Preserve source black pixels and the exact-gray neutral white endpoint; add no chromatic 255 values. Preserve the exact-gray tone-ramp neutral behavior and strength-zero source identity.
- Do not use a per-pixel low-chroma tint prohibition as the creative-style gate. Instead, make one source-level near-monochrome decision from deterministic whole-image color evidence, serialize it in the plan, and protect genuine grayscale/near-monochrome sources as a negative control. In colorful photographs, low-chroma shadows and neutral surfaces may receive bounded tonal palette separation so the style does not collapse to a luminance-only curve. Near-black and near-white palette masks remain tapered and endpoint behavior is unchanged. Document that this is a coarse image-level heuristic, not semantic content understanding.
- Keep a smoothly weighted color-only skin heuristic, clearly named as a heuristic and not face detection. Bound orange/red movement on skin-like colors to avoid fluorescent skin. Do not claim perfect skin protection.

## Preset directions

- `warm_film`: visible warm highlights and midtones, controlled orange/red warmth on skin-like colors, warmer/olive greens and softened blues. Do not tint everything orange.
- `clean_film`: clear, bright-feeling midtones with cyan/blue and fresh-green separation, without a global orange cast or a blanket brightness increase.
- `teal_orange`: unmistakable cool shadow separation and warm highlights while keeping skin-like hues within a restrained range.

These are visual directions, not reproductions of named stocks or camera simulations. Avoid sharpening, grain, invented detail, extra dependencies or models.

## Verification boundary

First update only `src/film_style.py` and focused tests. Do not render photos while developing the core. Required synthetic contracts include all six RGB/CMY directions across all 256 values in each channel on dim backgrounds, grayscale/near-monochrome preservation, black/white endpoint behavior, source-plan tampering, exact zero axes, and clearly distinguishable preset effects on neutral/low-chroma regions of a color source. Run only the six previously selected development images once through the shared harness after core tests pass; retain v1 outputs and produce all three v2 looks for every selected image. Parent reviews those labeled comparisons before any wider development batch, candidate freeze, or held-out gate. The 50 MP engineering check remains paused until v2 development review passes.
