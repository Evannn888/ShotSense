# Fresh color and lighting comparison

Status: frozen current-version development baseline and its 24-photo review are complete. A separate film-like style candidate is pending audit; no candidate-style images have been rendered.

## Scope and provenance

- Frozen manifest SHA-256: `55e1f952b7dec54928e8132f494ea33ce70b8066ae875d09fa4555c72c5b5272`
- Fresh licensed sources: 48 total, 24 development and 24 held out; six categories with four images per split.
- Source-only development sheets: `source_review/originals-01.jpg` through `source_review/originals-06.jpg`.
- Development sources decoded for these sheets: 24 / 24.
- Held-out files opened by the evaluation harness after freeze: 0 / 24.
- Baseline production/model/harness freeze SHA-256: `0a022240b8b525ee5147b34c5e93e9b20fe5265eebb9e514303c71cf10b6254d`
- 75-file source snapshot archive SHA-256: `11222cef7f869c94a93933176a5ec96b4224c78fcf666e5f987a8e1d8433f85f`
- Parent original-photo assessment: completed for all 24 originals; 4 already good, 6 apparent improvement needs, 12 apparent intentional scenes, and 2 uncertain. These are assistant judgments, not human preference truth. `portrait_skin-08` is retained as a monochrome intent negative control and is excluded from color-specific denominators.
- Independent preference review: pending. The source-only review and later film/social-style review were completed by the supervising assistant; neither is independent human preference acceptance. The first smoke photo `portrait_skin-02` was partially disclosed. A route-level aggregate disclosure during sheet review is also recorded in `blind_review/style_review_audit.json`.
- Baseline artifact QA: `qa_receipt.json` verifies all 24 dev source hashes and 72 route PNGs using the production decoder/encoder contracts, including native dimensions, sRGB chunks, decoded output hashes, zero-strength identity, and endpoint positions/channels. The frozen manifest hash is unchanged. The QA did not resolve or open held-out source files and did not open the private mapping.
- Traceable baseline diagnosis: `baseline_diagnosis.json` and `baseline_diagnosis.zh-CN.md` join route versions, identity/application counts, WB/tone gate reasons, the six earlier source-judged correction needs, and updated style-review relations. Ties are not counted as wins; execution counts are not quality scores.

The evaluation harness only reads and processes development images after the acquisition freeze. The acquisition workflow may have inspected all 48 sources for pre-freeze integrity, subject validity, and deduplication; that is recorded separately by the acquisition agent.

## Results and next gate

The frozen v4 comparison is complete on the 24 development originals. Its routes were designed for natural/default correction and conservative bounded WB/tone correction, not for a coordinated selectable film look. The updated review does not declare any of these versions to have completed the user's film-like, polished, social-ready style objective. Root-assistant visual notes are descriptive and are not independent user preference.

The first proposed style core is on audit hold because review found discontinuities at hard gamut clipping and hard skin/low-chroma gates. The audit agent is revising the core and its continuity checks. Do not render candidate images until root accepts the revised audit. Preserve all baseline outputs; any candidate run must use a separate directory, current default plus three looks rendered from the source, and the agreed staged review.
