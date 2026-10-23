#!/usr/bin/env python3
"""Fetch six public Natron HaldCLUTs at one pinned official commit."""
from __future__ import annotations

import concurrent.futures
import datetime
import hashlib
import json
from pathlib import Path
import struct
import urllib.error
import urllib.request
import zlib

ROOT = Path(__file__).resolve().parent
REPO = "NatronGitHub/clut"
PINNED_COMMIT = "af7b50d4caf6244fb6895a647f5b6a84efe7931a"
CANDIDATES = (
    "negative_new/kodak_portra_160.png",
    "negative_new/kodak_portra_400.png",
    "negative_new/fuji_400h.png",
    "negative_color/fuji_superia_reala_100.png",
    "colorslide/kodak_kodachrome_64.png",
    "colorslide/fuji_provia_100f.png",
)


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "ShotSense-LUT-Comparison/1.0"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    failures = [
        {"url": "https://api.github.com/repos/NatronGitHub/clut/commits/master",
         "stage": "initial_sandbox_connectivity_check",
         "error": "URLError: <urlopen error [Errno -3] Temporary failure in name resolution>"}
    ]
    try:
        commit_url = f"https://api.github.com/repos/{REPO}/commits/{PINNED_COMMIT}"
        commit_bytes = fetch(commit_url)
        commit = json.loads(commit_bytes)
        sha = commit["sha"]
        if len(sha) != 40 or any(c not in "0123456789abcdef" for c in sha):
            raise ValueError("Invalid commit SHA from official GitHub API")
        (ROOT / "upstream_commit.json").write_bytes(commit_bytes)
        tree_url = f"https://api.github.com/repos/{REPO}/git/trees/{sha}?recursive=1"
        tree_bytes = fetch(tree_url)
        tree = json.loads(tree_bytes)
        if tree.get("truncated"):
            raise ValueError("Upstream tree is truncated")
        entries = {entry["path"]: entry for entry in tree["tree"]}
        (ROOT / "upstream_tree.json").write_bytes(tree_bytes)
        readme_url = f"https://raw.githubusercontent.com/{REPO}/{sha}/README.md"
        readme = fetch(readme_url)
        (ROOT / "UPSTREAM_README.md").write_bytes(readme)
        expected_readme = hashlib.sha1(b"blob " + str(len(readme)).encode() + b"\0" + readme).hexdigest()
        if expected_readme != entries["README.md"]["sha"]:
            raise ValueError("README Git blob SHA mismatch")

        def acquire(path: str) -> dict:
            entry = entries[path]
            url = f"https://raw.githubusercontent.com/{REPO}/{sha}/{path}"
            payload = fetch(url)
            git_sha = hashlib.sha1(b"blob " + str(len(payload)).encode() + b"\0" + payload).hexdigest()
            if git_sha != entry["sha"]:
                raise ValueError(f"Git blob SHA mismatch: {path}")
            if payload[:8] != b"\x89PNG\r\n\x1a\n" or payload[12:16] != b"IHDR":
                raise ValueError(f"Not a PNG: {path}")
            width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(
                ">IIBBBBB", payload[16:29]
            )
            offset = 8
            ancillary_chunks = []
            metadata = {}
            while offset + 12 <= len(payload):
                length = struct.unpack(">I", payload[offset:offset + 4])[0]
                chunk_type = payload[offset + 4:offset + 8]
                chunk_data = payload[offset + 8:offset + 8 + length]
                expected_crc = struct.unpack(">I", payload[offset + 8 + length:offset + 12 + length])[0]
                if zlib.crc32(chunk_type + chunk_data) & 0xffffffff != expected_crc:
                    raise ValueError(f"PNG chunk CRC mismatch: {path}: {chunk_type!r}")
                if chunk_type not in (b"IHDR", b"IDAT", b"IEND"):
                    ancillary_chunks.append(chunk_type.decode("ascii"))
                if chunk_type == b"gAMA":
                    metadata["gAMA"] = struct.unpack(">I", chunk_data)[0] / 100000
                elif chunk_type == b"sRGB":
                    metadata["sRGB"] = chunk_data[0]
                elif chunk_type == b"iCCP":
                    metadata["iCCP_profile_name"] = chunk_data.split(b"\0", 1)[0].decode("latin1")
                offset += length + 12
            level = round(width ** (1 / 3))
            if width != height or level ** 3 != width:
                raise ValueError(f"Not a square HaldCLUT level: {path}: {width}x{height}")
            destination = ROOT / "luts" / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
            return {
                "id": Path(path).stem,
                "upstream_path": path,
                "local_path": str(destination.relative_to(ROOT)),
                "source_url": url,
                "upstream_blob_sha1": entry["sha"],
                "verified_git_blob_sha1": git_sha,
                "sha256": hashlib.sha256(payload).hexdigest(),
                "bytes": len(payload),
                "width": width,
                "height": height,
                "png_bit_depth": bit_depth,
                "png_color_type": color_type,
                "png_interlace": interlace,
                "png_metadata": metadata,
                "png_ancillary_chunks": ancillary_chunks,
                "hald_level": level,
                "cube_size": level ** 2,
                "input_domain": "display-referred RGB; experiment assumes normalized encoded sRGB [0,1], not camera Log/RAW",
                "author_as_credited_upstream": "Pat David",
                "license_as_declared_upstream": "CC-BY-SA-4.0",
                "modified": False,
            }

        results = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            future_paths = {pool.submit(acquire, path): path for path in CANDIDATES}
            for future in concurrent.futures.as_completed(future_paths):
                path = future_paths[future]
                try:
                    result = future.result()
                    results.append(result)
                    print(json.dumps(result, ensure_ascii=False), flush=True)
                except Exception as error:
                    failures.append({"upstream_path": path, "error": repr(error)})
        results.sort(key=lambda result: CANDIDATES.index(result["upstream_path"]))
        manifest = {
            "repository": f"https://github.com/{REPO}",
            "resolved_from": PINNED_COMMIT,
            "pinned_commit": sha,
            "upstream_commit_date": commit["commit"]["committer"]["date"],
            "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "license": "CC-BY-SA-4.0",
            "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
            "attribution_source": readme_url,
            "upstream_readme_sha256": hashlib.sha256(readme).hexdigest(),
            "author": "Pat David (as credited for negative_new, negative_color, and colorslide in upstream README)",
            "experiment_only": True,
            "status": "complete" if len(results) == len(CANDIDATES) else "partial",
            "assets": results,
        }
        write_json(ROOT / "manifest.json", manifest)
        write_json(ROOT / "download_attempts.json", failures)
        if manifest["status"] != "complete":
            raise RuntimeError(f"Only {len(results)} of {len(CANDIDATES)} LUTs downloaded; inspect download_attempts.json")
    except Exception as error:
        failures.append({"stage": "acquisition", "error": repr(error)})
        write_json(ROOT / "download_attempts.json", failures)
        raise


if __name__ == "__main__":
    main()
