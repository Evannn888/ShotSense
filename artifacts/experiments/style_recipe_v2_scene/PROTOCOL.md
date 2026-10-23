# Scene-evidence readability/style development trial v2

2026-10-23. Authorized isolated continuation of style_recipe_v1. Freeze this protocol, renderer, 24 TRAIN baseline PNGs, source metadata, recognizer/model/text, unchanged technical-base-v1.0.1, style/LUT code and all reused control bytes **before any new source inference**. Verify freeze before and after rendering. No production/default, model, source, split, RAW recipe, camera WB, expert image or reserved-image changes.

Inputs are exactly the same 24 fixed unretouched-RAW developments from the first trial, decoded with unchanged `src.photo_input.decode_photo`. These are deterministic native sRGB8 developments, not untouched display pixels. Read only their declared TRAIN rows and fixed baseline PNGs; no RAW redevelopments or expert-target access. The source manifest is a byte-exact copy of the v1 source manifest. Model input is the source RGB only, never a category name, assistant review, source crop, style output or desired intent.

Call unchanged `src.scene_policy.analyze_scene(source)` once per source: center crop and full-frame gray-pad views, each256x256, existing pinned FP32 image ONNX/text. Cache and preserve the full real result, including unavailable/errors and cosine scores. Cache key binds the freeze, native file/pixel hash+dimensions, source/RAW identity, recognizer code/model/text, runtime and preprocessing. The result is not a calibrated probability, exposure measurement, illuminant, skin mask or artistic-intent truth.

Pass that exact result to unchanged `technical_base.analyze_technical(source,evidence=result,mode='auto')`; apply the resulting source-bound plan with unchanged `apply_technical`. Do not call the old `scene_limits` or change any cap/gate. The frozen technical rules allow night .25, sunset .35, uncertain/unavailable .45, consistent1.0. Missing evidence in v1 was capped .70, so real evidence can increase eligible ordinary-light doses. Source gates and highlight constraints still apply and can keep auto at0. Explicitly retain no-change, worse, missed/severe-underexposure and atmospheric cases. This trial has no manual-balanced candidate.

The same scene-auto technical pixels feed four new routes:

- `scene_technical_auto`: technical-only output.
- `scene_portra400_70`: same technical base then unchanged official Portra400 Hald at70%.
- `scene_fuji400h_70`: same technical base then unchanged official Fuji400H Hald at70%.
- `scene_teal_70`: same technical base then current Teal style70%, source-bound current compose interface.

Eight controls are copied byte-exactly from v1 for native PNG, preview and crop: original, old_warm_film_70, old_clean_film_70, old_teal_orange_70, kodak_portra_400_70, fuji_400h_70, technical_auto, auto_portra400_70. Their original metadata is retained with explicit prior-trial lineage; no rerendering. Total24×12=288native outputs, of which96new and192copied controls.

Use2spawn workers; OMP/OpenBLAS/MKL/ORT/OpenCV/Torch nested thread counts1. Each worker retains one ORT session and the two Hald tables. Keep native image geometry. New outputs: unchanged production PNG encoder, explicit sRGB marker, exact pixel roundtrip, native dimensions, long-edge1280 quality95 preview with sRGB ICC, same frozen512ROI as v1, plus4families × overview/detail sheets. Record file/pixel hashes, timing, all scene evidence and source bindings, plan normalization/summary/dose/reasons, technical pixel lineage and source-relative and technical-base-relative endpoint counts. Do not hide faithful LUT endpoint changes.

Verify zero technical strength gives source, zero LUT strength gives technical base, zero compose axes give source, technical-only compose gives exact technical pixels. Verify the source file/pixel hashes after processing. Completed records may be reused only if freeze/cache/source/control/output/evidence hashes and normalized evidence still match. Preserve partial attempts and errors rather than replacing completed evidence.

Independent numeric audit must reconstruct source statistics, literal cap decisions, monotone curve, dose, blend and Hald interpolation without importing the renderer/policies. Actual visual review must inspect complete overviews and native512 crops, including atmosphere failures and unchanged hard cases. This is the same selected development pool, not held-out or human preference acceptance. Browser gallery delivery and any integration/default claim require their own review. No realtime processing is implied by the static comparison gallery.

Run order: `venv/bin/python artifacts/experiments/style_recipe_v2_scene/render_trial.py --freeze`, announce frozen manifest hash, then `venv/bin/python artifacts/experiments/style_recipe_v2_scene/render_trial.py`. A renderer failure leaves attempts/output evidence intact. Re-freezing after new inference is forbidden; later implementation revisions require a new versioned directory.
