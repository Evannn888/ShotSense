"""Read preserved PNGs; rerender only two failures in memory; write new research JSON.

Run from the repository root with venv/bin/python. Never overwrites old artifacts.
"""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src import automatic_color as ac


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def endpoint(a, b):
    return {
        "new_black": int((np.all(b == 0, -1) & ~np.all(a == 0, -1)).sum()),
        "new_full": int((np.any(b == 255, -1) & ~np.any(a == 255, -1)).sum()),
    }


def main():
    old = ROOT / "data/user_photo_diagnostics/practical-stage-v1/evaluation"
    new = ROOT / "data/user_photo_diagnostics/quality-stage-v2"
    results = ROOT / "artifacts/experiments/quality_stage_v2/final_development_results.json"
    metadata = {r["id"]: r["meta"] for r in json.loads(results.read_text())}
    rows = []
    for name in ("indoor-1", "people-5"):
        src, dst = old / name / "decoded.png", new / name / "final.png"
        before = [digest(src), digest(dst)]
        a, saved = np.asarray(Image.open(src)), np.asarray(Image.open(dst))
        meta, base, final = ac.correct(a, metadata[name]["scene_analysis"], True)
        mask = np.all(saved == 0, -1) & ~np.all(a == 0, -1)
        values, counts = np.unique(a[mask], axis=0, return_counts=True)
        sample = ac.wb_preview(a)
        session = ac.load_wb_model()
        predicted = session.run(None, {
            session.get_inputs()[0].name: np.ascontiguousarray(sample.transpose(2, 0, 1)[None])
        })[0][0].transpose(1, 2, 0)
        coeff, _, rank, sv = np.linalg.lstsq(
            ac.polynomial(sample), np.clip(predicted, 0, 1).reshape(-1, 3), rcond=1e-6)
        stage_values = []
        for value, count in zip(values, counts):
            source = value.reshape(1, 1, 3)
            x = source.astype(np.float32) / 255
            mapped = np.clip((ac.polynomial(x) @ coeff).reshape(x.shape), 0, 1)
            delta = mapped - x
            delta -= (delta @ ac.LUMA)[..., None]
            delta *= .65
            delta *= np.minimum(1, .12 / np.maximum(np.abs(delta).max(-1), 1e-12))[..., None]
            ceiling = np.where(np.any(source == 255, -1), 1., 254 / 255)
            room = np.where(delta > 0, (ceiling[..., None] - x) / np.maximum(delta, 1e-12),
                            np.where(delta < 0, x / np.maximum(-delta, 1e-12), 1))
            delta *= np.clip(room.min(-1), 0, 1)[..., None]
            codes = (x + delta) * 255
            stage_values.append({
                "source_rgb": value.tolist(), "saved_failure_count": int(count),
                "mapped_before_chroma_codes": (mapped * 255).reshape(3).tolist(),
                "bounded_float_codes_before_rounding": codes.reshape(3).tolist(),
                "source_encoded_luma_codes": float((x @ ac.LUMA).item() * 255),
                "bounded_encoded_luma_codes_before_rounding": float(((x + delta) @ ac.LUMA).item() * 255),
                "quantized_rgb": np.uint8(np.clip(codes + .5, 0, 255)).reshape(3).tolist(),
            })
        rows.append({
            "id": name, "source": str(src.relative_to(ROOT)), "saved_final": str(dst.relative_to(ROOT)),
            "source_sha256": before[0], "saved_final_sha256": before[1],
            "saved_vs_source": endpoint(a, saved), "wb_base_vs_source": endpoint(a, base),
            "final_vs_source": endpoint(a, final), "final_vs_wb_base": endpoint(base, final),
            "rerender_matches_saved_pixels": bool(np.array_equal(final, saved)),
            "rerender_difference_positions": int(np.any(final != saved, -1).sum()),
            "rerender_max_channel_error_codes": int(np.abs(final.astype(int) - saved).max()),
            "source_and_saved_unchanged": before == [digest(src), digest(dst)],
            "wb_mode": meta["wb"], "shadow_strength": meta["shadow_strength"],
            "fit_rank": int(rank), "fit_condition": float(sv[0] / sv[-1]),
            "failure_color_stages": stage_values,
        })
    report = {
        "scope": "Read-only saved data audit; two in-memory CPU rerenders with saved scene evidence, no source changes",
        "automatic_color_sha256": digest(ROOT / "src/automatic_color.py"),
        "deepwb_onnx_sha256": digest(ROOT / "data/external_models/deep_white_balance/awb_fp32.onnx"),
        "numpy_version": np.__version__, "rows": rows,
    }
    target = Path(__file__).with_name("two_failure_stage_diagnosis.json")
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
