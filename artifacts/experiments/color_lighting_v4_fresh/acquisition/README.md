# Fresh color and lighting photo set, v4

This acquisition contains 48 newly selected real-world photographs for a development pilot comparing existing ShotSense color and lighting versions. It is a source-comparison set, not a preference study: category labels describe the circumstances indicated by source-page titles, descriptions, and metadata, and are not quality labels or source ground truth.

The frozen selection is balanced at eight photos in each category, with four development and four heldout photos per category. The 24 development rows and 24 heldout rows are recorded in [`frozen_manifest.json`](frozen_manifest.json). The manifest was frozen before any model outputs were produced. Only the development images may be rendered or assessed before the parent explicitly opens the heldout gate. Do not decode, render, or visually inspect heldout assets until that approval.

| Category | Development | Heldout | Total |
| --- | ---: | ---: | ---: |
| portrait_skin | 4 | 4 | 8 |
| indoor_mixedlight | 4 | 4 | 8 |
| backlight_highcontrast | 4 | 4 | 8 |
| landscape_flatlight | 4 | 4 | 8 |
| sunset_warmintent | 4 | 4 | 8 |
| night_dimintent | 4 | 4 | 8 |

## Source and attribution

Eight portrait photographs are Wikimedia Commons files under CC BY 2.0. Each row carries the Commons file page, source file URL, author credit, license URL, and attribution details. Credit the listed photographer and link the file page when reusing those assets.

Forty photographs are Pexels publisher-served stock images. Each row carries its individual photo page, asset URL, author, and the official [Pexels License](https://www.pexels.com/license/). Pexels pages marked these images free to use. Author attribution is retained in the manifest and source index for traceability even where the license does not require it.

Nine higher-resolution Pexels images use non-cropping publisher CDN variants to keep evaluator input dimensions manageable: photo IDs `34988840`, `33321648`, `15619266`, `15085109`, `27823667`, `30750084`, `14675975`, `30315841`, and `11866546`. Their evaluation files are the exact bytes returned by the publisher CDN variant; no local resizing, cropping, sharpening, or re-encoding was applied. The full-size Pexels responses fetched during acquisition, with source URLs, byte counts, and SHA-256 values, are preserved in `native_downloads/` and referenced from the manifest. Use the frozen manifest's `path` field for the selected evaluation input.

## Integrity and split controls

The acquisition audit in [`freeze_audit.json`](freeze_audit.json) records the manifest SHA-256, balanced counts, source-group check, and deduplication checks. The 48 selected input files have distinct SHA-256 hashes. Before freeze, all selected candidate images were decoded solely for integrity/subject-format validation and DCT pHash comparison. No candidate pair was within Hamming distance 6. Sixty-five decodable prior-project photo-input paths were compared; no pHash match was within that threshold. Source identities were also checked against the prior Commons-page exclusion list and known Pexels source IDs. The split was assigned deterministically within each category, and no photographer/source group crosses development and heldout.

The Wikimedia Commons candidate process received HTTP 429 with `Retry-After: 600`. The pending 40 Commons candidates were abandoned rather than retried or accessed through alternate hosts. Eight valid Commons portraits were retained, and the remaining 40 slots were replaced with individually licensed Pexels photos. The replaced Commons candidates were never evaluated.

## Limits

These are convenience samples from Wikimedia Commons and a curated stock-photo service. Stock selection, publisher derivatives, and unknown upstream camera processing, editing, grading, noise reduction, or export may affect the images. Camera/software metadata, when present on source pages, does not establish that a file is untouched or camera-original. The set includes a range of real photographic situations but cannot support broad claims about all user photos or users' editing intentions.

## Selection correction noted during development-only review

A development-only source sheet confirmed that `portrait_skin-08` is black-and-white. It remains in the frozen acquisition set as an explicit monochrome-intent negative control; the frozen manifest and split are unchanged. Of the 48 photos, at least one is known to be monochrome. The reviewed development subset contains 23 color photos and one monochrome photo; within its portrait stratum, three are color and one is monochrome. Heldout color eligibility has not been checked and will be recorded only when that review is authorized. Report future color-specific denominators using only verified eligibility; heldout remains gated. This source-sheet observation does not establish model quality or user preference.
