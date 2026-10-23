# Natron HaldCLUT experiment asset provenance

Six unmodified HaldCLUT PNG images from the official [NatronGitHub/clut repository](https://github.com/NatronGitHub/clut), pinned to commit [`af7b50d4caf6244fb6895a647f5b6a84efe7931a`](https://github.com/NatronGitHub/clut/tree/af7b50d4caf6244fb6895a647f5b6a84efe7931a), whose upstream committer timestamp is 2016-09-16T20:08:02Z.

## Attribution and license

HaldCLUT film emulation presets by **Pat David**, as credited for Negative (color), Negative (new), and Slide (color) in the repository's [pinned README](https://github.com/NatronGitHub/clut/blob/af7b50d4caf6244fb6895a647f5b6a84efe7931a/README.md). The README links to the author's [film emulation preset article](http://blog.patdavid.net/2013/08/film-emulation-presets-in-gmic-gimp.html).

The upstream repository declares [Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)](https://creativecommons.org/licenses/by-sa/4.0/) for this work. The original README, including its license link and trademark notice, is preserved verbatim in `UPSTREAM_README.md`. Film-stock names describe the intended approximation; the upstream authors and publisher do not claim endorsement by the trademark owners. Downloaded LUT bytes have not been modified. Any generated comparison photo is a separate experiment output; the manifest does not declare ownership of source photos.

## Exact downloaded files

| Upstream path | File bytes | SHA-256 |
| --- | ---: | --- |
| `negative_new/kodak_portra_160.png` | 269264 | `aa1e2343d81aa711a736b086007423b948c64406fc3c73f25f888f5e3c08e0eb` |
| `negative_new/kodak_portra_400.png` | 302051 | `1e55696363f4bb45222616e000e9e099a538fbb116605eea7b75852200d6d3f0` |
| `negative_new/fuji_400h.png` | 276618 | `089608a7a4b68c0ddaf2ec6bd4a5ff07726ef3d5ba5981ed39a485acea0503e1` |
| `negative_color/fuji_superia_reala_100.png` | 250142 | `19050e927641288b6d0de753c68e6c1283a531b74d20edb51d3a3fb0786f8981` |
| `colorslide/kodak_kodachrome_64.png` | 214528 | `3692b26b0778714e145e3a53ce893a4a9b7bfc8c5083a7afd0bd1a6bccc97968` |
| `colorslide/fuji_provia_100f.png` | 233066 | `f77063246c8f98860378b9c997df5cc567b11182036265267821c2088167214d` |

## Integrity, layout, and color-domain limits

- Every file's Git blob SHA-1 matches the corresponding official pinned Git tree entry; the local SHA-256 is also recorded in `manifest.json`. `upstream_commit.json` and `upstream_tree.json` preserve API metadata. The README's Git blob was verified too.
- All six are **512 × 512, PNG RGB (color type 2), 16 bits per channel, non-interlaced**. These dimensions correspond to Hald level 8 and a 64 × 64 × 64 cube. Do not silently decode to 8-bit RGB before LUT interpolation.
- The six files contain no ancillary PNG chunks: no ICC, sRGB, gamma, or textual color-domain tags. This experiment therefore explicitly assumes normalized display-referred encoded sRGB `[0,1]` input and output. This is an experiment configuration, not an input-domain guarantee encoded in the assets. Do not use these files as camera Log or scene-linear transforms.
- Acquisition only checks integrity and format. It does not establish that any candidate is aesthetically better than the current ShotSense recipes or faithfully reproduces a physical film stock.

## Reproduction and download audit

Run `python3 artifacts/experiments/style_lut_comparison_v1/assets/acquire_luts.py` from the repository root with access to public `api.github.com` and `raw.githubusercontent.com`. The initial acquisition resolved official `master` to the commit above. The reproduction script now explicitly pins that commit; subsequent result consumers should also use the saved manifest's pinned URLs. The pinned files and manifest already present here are the inputs of this experiment.

The first sandboxed metadata request failed DNS resolution (`[Errno -3] Temporary failure in name resolution`). A narrowly scoped escalated public-network fetch was approved and succeeded for all six candidates. The initial connectivity failure is recorded in `download_attempts.json`; there are no missing candidates or partial PNG downloads.
