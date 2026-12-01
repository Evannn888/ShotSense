# RAW objective alignment v1 — negative validation result

Date: 2026-10-25. Decision: **retain the existing approach; do not promote this candidate**. Lowering auxiliary-field loss weight did not improve the matched three-seed primary score. This isolated experiment concerns legacy RAW Catalog parameter prediction, not automatic photo appearance or the current JPEG color workflow.

## Fixed and actually run

The pretraining PROTOCOL, script, 17 passing tests, source/input hashes and actual framework versions were frozen in `freeze.json` before any fitting. The frozen feature file and original metadata/group split were reused. Only 3957 training and 495 validation rows were assembled into tensors; 494 test IDs were checked for partition/group separation only. No RAW/JPEG/expert/heldout pixels were read, hashed or decoded, no test predictions were calculated and no assets were downloaded. An audit hook blocked project image opens, network connections and writes outside this experiment during freeze/training.

Both arms used the same 789894-parameter 1412→512→128→6 Tanh head, original six mean-expert targets/normalization, training-only physical statistics and existing stretch-derived frozen semantic features. Each pair had identical initial-state hashes and per-epoch batch-order hashes. No pretrained ShotSense checkpoint initialized these heads. The unchanged model constructor with pretrained=False preserved architecture and RNG consumption without forwarding a backbone or loading/downloads.

Primary fields are Exposure/HighlightRecovery. Both arms were retrained with `Lp + auxiliary_weight * La`, beta0.1; control weight2.0 and candidate0.25. The control rescales the historical equal-six-field mean by3; historical optimizer trajectories are not treated as identical. AdamW0.001/0.01, batch128, maximum120epochs, patience20, validation-P2 checkpoint selection/min_delta1e-6 and model/split seeds were fixed. Training used CPU with Torch intraop threads explicitly2, no GPU. NumPy/BLAS threads for the separate physical-linear context baseline were not explicitly constrained/measured, so the thread limit is not a whole-process native-library accounting claim.

## Results

| Seed | Matched control P2 | Candidate P2 | Control best/epochs | Candidate best/epochs |
|---|---:|---:|---:|---:|
|42|0.052958301|0.052828227|3/23|2/22|
|43|0.052062552|0.052686363|3/23|3/23|
|44|0.052369065|0.052378351|3/23|3/23|

Seed42 improved slightly and therefore triggered the predefined matched43/44 confirmation. Only1/3 seeds improved. Mean P2 **0.052463306→0.052630980**, a **0.3196% worsening**; sample SD0.000455250→0.000229995. A lower spread does not establish better predictions.

| Field | Control mean MAE | Candidate mean MAE |
|---|---:|---:|
|Exposure (EV)|0.277121|0.281733|
|Contrast|5.764104|5.789330|
|Saturation|2.720598|2.839441|
|Temperature (K)|611.439194|707.614833|
|Tint|7.959956|8.065140|
|HighlightRecovery|7.028643|7.004532|

Exposure error worsened1.6641%, while recovery error improved0.3430%. Auxiliary-field errors all worsened in the three-seed mean. These remain legacy PV2003 units; no physical-camera-temperature correctness follows.

Three of four gates fail: >=2/3 seeds improve **fail**; mean improvement>=5% **fail**; each primary-field regression<=2% **pass**; positive paired photo-group bootstrap lower bound **fail**. The frozen float32 per-photo bootstrap gives relative-improvement95% interval **[-2.028915%, +1.418416%]**,10000 draws, seed20261002,495 validation groups. Independent float64 arithmetic gives [-2.028950%,+1.418380%], with the same crossing-zero decision. Validation selected checkpoints and has been inspected before; bootstrap does not remove selection bias or establish external generalization.

All six actual loops completed, approximately19.881seconds summed training-loop wall time. This excludes test/import/data-read/bootstrap/audit time and is not inference or deployment latency. No expanded loss grid, retries, full-backbone tuning, final-test access, export, app changes or production promotion occurred.

## Verification and preserved negative records

- Pretraining scoped tests: **17 passed in1.899s**. They check objective algebra/field gradients, train-only scaling, exclusion of test tensor rows, split/group violations, head initialization/shape, deterministic batch order, original-unit metrics, bootstrap/gates, cache hash/ID rejection and runtime access guard. They did not fit models or take optimizer steps before freeze.
- All six selected-checkpoint Torch replays match saved validation predictions exactly. Independent NumPy linear/ReLU/Tanh forward replay for every run is within1e-6; all independently recomputed P2/field MAEs match. Original input/source and per-run artifact hashes remain unchanged. See `post_run_verification.json`.
- The initial `completion_freeze.json` hashed stdout while `training.log` was still open; the final summary print appended afterward. Only that log differs from the early completion receipt. Preserve the receipt and log, and use the final post-process artifact manifest for delivery. Model/config/prediction/source hashes were unaffected.
- The first independent verifier required float64 bootstrap interval agreement within1e-7 and failed at3.60891e-7 because the frozen implementation computes per-photo losses in float32. `verify_results.py` and `verification.log` preserve the failed check. `verify_results_v2.py` exactly reproduces the original float32 interval and separately reports float64 arithmetic. No fitting, losses, gates, targets or data changed after the result.

## Reproduction boundary

`objective_experiment.py freeze` requires passing `test_results.json` and refuses an existing freeze. `train` requires matching frozen code/input hashes and refuses existing run directories. Preserve this completed directory; a separate replay requires a new sibling experiment with its own protocol/tests/freeze. There was checkpoint/calculation replay, not full end-to-end retraining replication. Current framework is Torch2.8.0+cu128/Torchvision0.23.0+cu128 on CPU versus the historical different platform/four-thread controls, so historical scores are context, not causal controls.

See `report.json`, `integrity.json`, `freeze.json`, complete per-arm histories/configs/initial and best head states/validation predictions/replay receipts, reference source copies, logs and `FINAL_ARTIFACT_MANIFEST.json`. Existing production model, app, old experiments and Git state were not modified by this task. This negative experiment neither proves auxiliary interference is impossible under all methods nor justifies further weight searches on this inspected validation set.
