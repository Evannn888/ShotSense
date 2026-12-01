# Quality stage v2 — development, 2026-10-14

Objective: visible correction of color casts without destroying intended lighting; no sharpening. Prior 30-photo stage and all older user/FiveK images are development only.

First comparison: original, current default, unrestricted installed DeepWB, author mixedillWB three-render model (128-patch checkpoint, 256 input, no ensemble/EAS). Preserve published decoder behavior to match checkpoints; do not silently fix the documented architecture bug. CPU only. This is a reproduction/adaptation probe, not an acceptance run. Keep all outputs, including failures. No reference pixels enter inference.

Upstream: https://github.com/mahmoudnafifi/mixedillWB at 6fa81ac82b1e8f3b67cfbb014d0c77adb2f2ae27, CC BY-NC-SA 4.0. Local noncommercial research. Its JPEG pathway synthesizes WB variants with DeepWB; it is not evidence that original RAW illuminants can be recovered. Existing DeepWB assets retain their own pinned manifest.

Only select/freeze a deployable candidate after inspecting development results. Then use fresh photos, report all decisions and regressions, preserve native resolution/zero-strength/export contracts, and distinguish agent judgment from human preference acceptance. No model promotion based solely on neutral-pixel metrics.
