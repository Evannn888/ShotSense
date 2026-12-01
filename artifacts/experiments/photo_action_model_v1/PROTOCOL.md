# Source-conditioned photo action model v1

Preregistered 2026-10-25 before reading the selected image pixels or training. This is an isolated Expert-C imitation development experiment, not a new final test, natural/aesthetic truth or approved automatic output. No production/default/frontend/old experiment changes.

## Hypothesis and fixed action space

Can a small learned source-conditioned choice reduce the target-proxy error of a fixed rule and a matched constant under the *same* existing bounded actions? Renderer capability and selection quality are separate: compute train-only legal-action oracle headroom first. If legal actions do not improve over original on average in training, record that ceiling failure and stop learning rather than weaken the renderer or guards.

Actions, in exact order:

0. original
1. technical_balanced
2. balanced_portra400_70
3. balanced_fuji400h_70
4. balanced_teal_70
5. strong_manual
6. strong_portra400_70
7. strong_fuji400h_70
8. strong_teal_70

Reuse `style_recipe_v1/technical_base.py` mode balanced, `style_recipe_v3_manual/technical_manual.py`, the pinned Hald loader/assets and existing Teal `compose` exactly. Original has no palette alternative. Palette strength is fixed .70. Do not increase a tone/LUT strength, alter a curve, add WB, denoise, sharpen, generate details or change these actions after target inspection. The additional fixed rule baseline uses technical_base auto with the exact source scene evidence and no palette; it is a separate baseline, not a ninth-action substitute.

For each saved action relative to its exact source: no newly all-black or all-white pixels, and newly any-channel255 fraction <= .001. Illegal actions retain their actual measured outputs and reasons but cannot be selected. Original is always legal. These are encoded endpoint guards, not photographic-quality proof.

## Data and leakage

Start only from `fivek_paired_targets_v1/eligible_pairs.json` (99 previously inspected development pairs, inherited79train/20validation). `source_manifest.json` must first screen historical test/heldout identifiers/groups, preserving original memberships and excluding conflicts without replacement or resplitting. Record every split/source hash and exclusion; stop on ambiguous overlap. Validation remains already-developed evidence. Never read final-test/heldout pixels, official LOL eval15, new RAW developments, expert-original TIFF/16bit targets, Catalog records, or implicit full-dataset image-verifier paths.

Only the explicitly approved source and target **development views** may be decoded. Verify bytes against their pinned hashes. Targets are supervision/scoring only and must not enter source statistics, scene embeddings, source classifications, standardization, rendering, action guards or inference. Frozen scene recognition is source-only, with exact decoded source/size/model/text/code identity. Source and expert views are canonical sRGB under the prior audit; their low-resolution geometry is provisional. This experiment does not use high-frequency/native-pixel target loss or claim native alignment.

Features are the existing19source statistics, raw15cosine scores from each of full-frame/center-crop, plus two0/1subject/lighting winner-disagreement indicators (51 total). Cosines are not calibrated probabilities. Mean/scale are fit on retained training only; inference clips standardized features to[-5,5]. No image augmentation or backbone fine-tuning. Missing/invalid scene evidence is a preparation failure, not silent zeros, source substitution or a fresh download.

## Fixed proxy cost and training

For an action output A and expert development view T:

`cost = .60*mean(abs(area32(A)-area32(T)))/255 + .25*mean(abs(Q_y(A)-Q_y(T))) + .15*mean(abs(meanRGB(A)-meanRGB(T)))/255`

Here y is encoded-sRGB luma(.2126,.7152,.0722), Q uses [.1,.25,.5,.75,.9], and area32 is a 32x32 area resize. The quantiles are in[0,1]. All three terms are low-frequency color/tone proxies. This deliberately tolerates small alignment errors; it is not perceptual or human-preference validation. Report all components and original cost as well as the aggregate. Never use this supervision as RAW CameraRaw parameter labels.

Train the8nonidentity deltas `(cost_action-cost_original)` by mean squared error over all8targets; identity prediction is exactly0. Illegal actions still retain their measured supervised cost, and only the decision masks them. Epoch0 is the exact matched constant and remains an eligible checkpoint; retaining it is a failed learning-improvement screen, not a trained gain. Baselines: original, unchanged fixed rule, analytic train-mean constant deltas, and ridge with fixed alpha1 (diagnostic only, not a hyperparameter search). The primary learned candidate is one `51→32→8` ReLU MLP, zero final weights and train-mean final bias. CPU2threads, AdamW lr.001/weight_decay.01, batch16, maximum400epochs, patience50. Checkpoint by validation delta MSE (improvement >1e-8), not test access or manually chosen example. Same data/order rules for seeds42/43/44; no alternate architecture/grid after seeing outputs.

At inference choose the lowest predicted delta among legal actions; choose identity unless predicted reduction exceeds .005 absolute proxy units. This margin is not a calibrated confidence. Inputs, rules, margins and target costs are unchanged across comparisons. Each output records source, selected action, all predicted deltas, legality/fallback reasons and checkpoint hash. All intermediate failures/runs stay immutable.

## Confirmation and acceptance

First run seed42. Only if its actual validation selected cost is lower than both the matched constant and fixed rule do seeds43/44 run. Train-only headroom must have passed first. Otherwise stop this architecture, retain original/current default and publish the negative result.

Confirmation requires at least5% lower three-seed mean proxy cost than *each* fixed rule and matched constant, improvement in at least2/3paired seed comparisons, and95%paired validation-group bootstrap improvement interval with lower bound>0 against each. Use2000resamples with fixed bootstrap seed20261025; average seed effects per photo before grouped resampling. For every trained seed separately, at most10% of validation photos may exceed original cost by25% (use denominator max(original,.005)); also report the across-seed mean-photo tail. A bad display checkpoint cannot be averaged away by other seeds. Every chosen output must pass guards. Report mean, median, tail, all per-image results, all nine action counts, original/no-change count, constant and oracle diagnostics; do not hide severe negatives behind a mean.

Actual root and second-assistant visual review of every validation source/output is required before considering integration; compare original/fixed-rule/model and clearly label the expert as reference, not a ShotSense output. No new severe cast, blocked detail or unwanted atmosphere change may be promoted even if proxy gates pass. Development preview outputs are not native/export acceptance. Native source alignment, original-resolution operation, ONNX parity, runtime/fallback robustness, fresh independent images and human preferences remain separate. No model/default replacement in this cycle.

## Freeze and ownership

Before real preparation, freeze protocol, source manifest, data/renderer code and tests, module identities, fixed scene assets/text, fixed LUT assets and selected view byte identities. Before opening the prepared target costs for training, additionally freeze the completed model/trainer/tests, prepared dataset and receipt. No candidate choices may be changed after cost inspection. Record environment, exact split/group counts, input reads, elapsed time, histories, checkpoints, validation predictions and source preservation. No old frozen file is rewritten. Large array/photo/model outputs remain local. Root owns training/model/report/viewer; data agent owns data_pipeline/tests/prepared; source agent owns source_manifest/audit. The independent RAW objective experiment has its own directory, task and gates.
