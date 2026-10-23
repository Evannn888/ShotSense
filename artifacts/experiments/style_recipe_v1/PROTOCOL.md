# Isolated technical readability base — root-authorized first-version freeze

2026-10-23. Scope: only `technical_base.py`, its numerical tests and this protocol.
No production, original RAW, training split, Catalog or prior frozen run changes.
The proposed numerical rules were sent to root before implementation. Root has
accepted the exact curve and rules as `technical-base-v1`, without any numerical
change based on the new24 outputs. Root will bind the code freeze before the
new24-photo technical/style run. This authorization is not photo-quality
acceptance, independent human preference or a default change.

Auto may still preserve a black-background subject or a dark face inside a car.
Such failures must be retained and reported; this version does not claim a
complete fix. After the18-property-test run and saved XML/log, stop editing these
rules and inspect the root-generated results independently. Any later revision
requires a new version and separate recorded development cycle.

## Pre-render contract hardening: v1.0.1

Root authorized two fixes before the new technical/style freeze. The curve,
thresholds and valid-input policy remain unchanged. `technical-base-v1.0.1`
records normalized evidence containing only status and the two legal lighting
cosine dictionaries. Finite scores outside[-1,1] are invalid and use the existing
.45 cap. Absent evidence still permits explicit manual balanced dose1.

Apply recomputes the complete plan from the exact source pixels, recorded mode
and normalized evidence, then checks all decision fields. Synchronously changing
dose and curve, or changing reasons/stats/scene summaries, is rejected. The plan
hash remains an identifier, not a signature. Old v1 logs/XML are retained;
new tests are saved as `v1-hardened.log` and `v1-hardened.junit.xml`. A60-case
synthetic before/after policy/pixel comparison is recorded separately. No new24
photo output or source pixel was used to choose or change the rules.

Historical basis is the existing `color_lighting_v3/REPORT.zh-CN.md` and
`color_lighting_v4_fresh/baseline_diagnosis.zh-CN.md`: old global tone triggered
on only 1/50 historical inputs, and left 23/24 later development inputs unchanged.
Bright-window/dark-interior and backlit-subject readability failures were already
recorded. No new 24 RAW style output was viewed or used to choose these parameters.

The fixed curve is x=[0,.02,.08,.20,.38,.58,.78,.92,1] and
y=[0,.026,.112,.260,.445,.620,.790,.920,1]. It is increasing, never below identity,
anchors black/white, and has maximum encoded RGB gain 1.40 before quantization.
Gain rolls back to identity in bright highlights; this is not RAW highlight
recovery, physical EV, face relighting, local contrast or an artistic S curve.
Camera WB and chromatic channel ratios are not deliberately modified.

`auto` uses at most256 samples per dimension. Near-gray sources, more than40%
very-dark coverage, less than45% broad midtone coverage, or effective median>=.30
are kept. Otherwise dose=clip((.30-effective_median)/.18,0,1). The effective
interval is encoded luma[.035,.85]; midtones are[.04,.55]. Missing scene evidence
caps auto at.70. Highlight coverage>.08 caps auto at.65 rather than rejecting all
high-contrast scenes. This heuristic cannot distinguish every dark intention
from underexposure; a black background is not evidence of an exposure error.

`balanced` and `mood` are explicit manual base selections (dose1/.30) and do not
apply those automatic distribution vetoes. Supplied source scene evidence limits
all modes: two-view night<=.25; nearby sunset<=.35; uncertain or invalid<=.45.
No scene model runs here. Absent evidence does not cap an explicit manual choice.
Underexposed-daylight evidence is eligible, not an automatic rejection.

Plans are JSON-safe and bound to source hash/size, rules hash and unchanged
`src/global_tone.py` executor hash. The existing `apply_tone` supplies monotonic
curve validation, common RGB gain,128-row execution and endpoint safeguards.
Zero strength is exact source. A separate style receives this technical endpoint;
style zero returns the technical base, while both strengths zero return source.
All image comparison and aesthetic claims remain pending.
