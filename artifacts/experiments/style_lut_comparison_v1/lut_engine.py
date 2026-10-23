"""Experiment-only, RGB HaldCLUT sampling; no application defaults are changed.

The PNG is a table of encoded RGB values. Neither its metadata nor source photo
metadata causes an implicit colour-space, gamma, exposure, or endpoint change.
Hald storage is row-major pixels with R fastest, then G, then B. A level L PNG
has side L**3 and represents an (L**2)**3 RGB cube.
"""

from __future__ import annotations

import copy
import hashlib
import io
import math
import numbers
import operator
import struct
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Union

import numpy as np
import cv2
from PIL import Image


@dataclass(frozen=True)
class HaldLUT:
    """Loaded table with immutable attributes and a read-only [B,G,R,RGB] grid."""

    grid: np.ndarray
    level: int
    cube_size: int
    metadata: Mapping[str, Any]


def load_hald_png(
    path: Union[str, Path], *, metadata: Mapping[str, Any] | None = None
) -> HaldLUT:
    """Load an 8/16-bit, RGB, non-alpha Hald PNG without transforming it.

    OpenCV preserves 16-bit RGB precision that Pillow would silently downcast.
    Palette, grey and alpha PNGs are rejected by their original PNG headers.
    Original PNG metadata and caller metadata are copied into separate entries.
    SHA256 describes the exact bytes decoded, avoiding a second file read.
    """
    source = Path(path).resolve()
    data = source.read_bytes()
    if len(data) < 33 or data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("Hald LUT must be a PNG file")
    length = struct.unpack(">I", data[8:12])[0]
    if length != 13 or data[12:16] != b"IHDR":
        raise ValueError("Hald PNG must have a standard IHDR header")
    width, height, bit_depth, colour_type, _, _, _ = struct.unpack(
        ">IIBBBBB", data[16:29]
    )
    if bit_depth not in (8, 16) or colour_type != 2:
        raise ValueError("Hald PNG must be 8/16-bit RGB without palette or alpha")
    level = round(width ** (1.0 / 3.0))
    if width != height or level < 2 or level**3 != width:
        raise ValueError("Hald PNG must be square with side level**3, level >= 2")

    # verify() checks PNG chunk integrity; reopen to decode after verification.
    with Image.open(io.BytesIO(data)) as check:
        if check.format != "PNG":
            raise ValueError("Hald LUT must decode as PNG")
        check.verify()
    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.mode != "RGB" or image.size != (width, height):
            raise ValueError("Decoded Hald dimensions/mode disagree with PNG header")
        png_info = copy.deepcopy(image.info)

    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    expected_dtype = np.uint8 if bit_depth == 8 else np.uint16
    if (
        decoded is None
        or decoded.dtype != expected_dtype
        or decoded.shape != (height, width, 3)
    ):
        raise ValueError("Decoded Hald dimensions/dtype must match original RGB header")
    pixels = decoded[..., ::-1]  # OpenCV BGR -> RGB; do not alter sample values.

    cube_size = level**2
    grid = np.ascontiguousarray(
        pixels.reshape(cube_size, cube_size, cube_size, 3), dtype=np.float32
    ) / np.float32(255 if bit_depth == 8 else 65535)
    grid.flags.writeable = False
    provenance = {
        "source_path": str(source),
        "sha256": hashlib.sha256(data).hexdigest(),
        "width": width,
        "height": height,
        "level": level,
        "cube_size": cube_size,
        "bit_depth": bit_depth,
        "png_colour_type": colour_type,
        "mode": "RGB",
        "storage_dtype": np.dtype(expected_dtype).name,
        "grid_dtype": "float32",
        "grid_axis_order": "B,G,R,RGB",
        "interpolation": "trilinear",
        "colour_transform": "none; sample encoded RGB values directly",
        "png_info": png_info,
        "user_metadata": copy.deepcopy(dict(metadata or {})),
    }
    return HaldLUT(grid, level, cube_size, MappingProxyType(provenance))


def _options(amount: float, chunk_rows: int) -> tuple[np.float32, int]:
    if isinstance(amount, bool) or not isinstance(amount, numbers.Real):
        raise TypeError("amount must be a finite real number in [0, 1]")
    if not math.isfinite(float(amount)) or not 0.0 <= amount <= 1.0:
        raise ValueError("amount must be a finite real number in [0, 1]")
    if isinstance(chunk_rows, bool):
        raise TypeError("chunk_rows must be a positive integer")
    rows = operator.index(chunk_rows)
    if rows < 1:
        raise ValueError("chunk_rows must be a positive integer")
    return np.float32(amount), rows


def _rgb_shape(image: np.ndarray) -> None:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a numpy RGB array")
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) < 1:
        raise ValueError("image must have non-empty H x W x 3 RGB shape")


def apply_hald(
    image: np.ndarray,
    lut: HaldLUT,
    *,
    amount: float = 1.0,
    chunk_rows: int = 128,
) -> np.ndarray:
    """Sample a float32 RGB photo in [0,1], returning a new float32 array.

    Linear blend is performed in the same encoded RGB domain. amount=0 returns
    an exact copy; amount=1 returns the table's complete transform, including
    any lifted black or tinted white. Row chunks bound temporary allocations.
    """
    _rgb_shape(image)
    if image.dtype != np.float32:
        raise TypeError("apply_hald image must be float32; use apply_hald_uint8 for uint8")
    if not np.isfinite(image).all() or np.any(image < 0.0) or np.any(image > 1.0):
        raise ValueError("image values must be finite RGB samples in [0,1]")
    amount32, rows = _options(amount, chunk_rows)
    if not isinstance(lut, HaldLUT):
        raise TypeError("lut must be loaded by load_hald_png")
    if amount32 == 0:
        return image.copy()

    result = np.empty_like(image)
    table = lut.grid
    scale = np.float32(lut.cube_size - 1)
    for start in range(0, image.shape[0], rows):
        source = image[start : start + rows]
        position = source * scale
        low = np.floor(position).astype(np.intp)
        high = np.minimum(low + 1, lut.cube_size - 1)
        weight = position - low.astype(np.float32)
        r0, g0, b0 = low[..., 0], low[..., 1], low[..., 2]
        r1, g1, b1 = high[..., 0], high[..., 1], high[..., 2]
        wr, wg, wb = weight[..., 0:1], weight[..., 1:2], weight[..., 2:3]

        c00 = table[b0, g0, r0] + (table[b0, g0, r1] - table[b0, g0, r0]) * wr
        c01 = table[b0, g1, r0] + (table[b0, g1, r1] - table[b0, g1, r0]) * wr
        c10 = table[b1, g0, r0] + (table[b1, g0, r1] - table[b1, g0, r0]) * wr
        c11 = table[b1, g1, r0] + (table[b1, g1, r1] - table[b1, g1, r0]) * wr
        lower_blue = c00 + (c01 - c00) * wg
        upper_blue = c10 + (c11 - c10) * wg
        mapped = lower_blue + (upper_blue - lower_blue) * wb
        if amount32 != 1:
            mapped = source * (1 - amount32) + mapped * amount32
        # Numerical bound only; never restore source black/white endpoints.
        result[start : start + rows] = np.clip(mapped, 0.0, 1.0)
    return result


def apply_hald_uint8(
    image: np.ndarray,
    lut: HaldLUT,
    *,
    amount: float = 1.0,
    chunk_rows: int = 128,
) -> np.ndarray:
    """uint8 RGB adapter with one final round-half-up quantization step."""
    _rgb_shape(image)
    if image.dtype != np.uint8:
        raise TypeError("apply_hald_uint8 image must be uint8 RGB")
    amount32, rows = _options(amount, chunk_rows)
    if not isinstance(lut, HaldLUT):
        raise TypeError("lut must be loaded by load_hald_png")
    if amount32 == 0:
        return image.copy()
    source_float = image.astype(np.float32)
    normalized = source_float / np.float32(255.0)
    mapped = apply_hald(normalized, lut, amount=1.0, chunk_rows=rows)
    byte_values = mapped * np.float32(255.0)
    if amount32 != 1:
        # Mix unquantized float values in byte units. This is the same encoded
        # RGB blend, and avoids avoidable normalized-domain half-tie drift.
        byte_values = source_float * (1 - amount32) + byte_values * amount32
    return np.floor(byte_values + np.float32(0.5)).astype(np.uint8)
