"""Synthetic numerical/integrity checks; these assert no photographic quality."""

import hashlib
import itertools
import cv2
import numpy as np
import pytest
from PIL import Image, PngImagePlugin

from lut_engine import apply_hald, apply_hald_uint8, load_hald_png


def _write_hald(path, function, level=2, pnginfo=None, bit_depth=8):
    """Independent explicit pixel enumeration, never reshape a cube to write it."""
    size = level**2
    side = level**3
    dtype = np.uint8 if bit_depth == 8 else np.uint16
    maximum = 255 if bit_depth == 8 else 65535
    pixels = np.empty((side, side, 3), dtype=dtype)
    for index in range(side * side):
        red = index % size
        green = (index // size) % size
        blue = index // (size * size)
        values = function(red / (size - 1), green / (size - 1), blue / (size - 1))
        pixels[index // side, index % side] = np.floor(
            np.asarray(values) * maximum + 0.5
        ).astype(dtype)
    if bit_depth == 8:
        Image.fromarray(pixels).save(path, pnginfo=pnginfo)
    else:
        assert cv2.imwrite(str(path), pixels[..., ::-1])


@pytest.fixture
def identity(tmp_path):
    path = tmp_path / "identity.png"
    _write_hald(path, lambda red, green, blue: [red, green, blue])
    return load_hald_png(path)


def test_identity_asymmetric_pixels_and_random(identity):
    rng = np.random.default_rng(20261022)
    samples = rng.random((17, 23, 3), dtype=np.float32)
    samples[0, :4] = [[0, 0, 0], [1, 1, 1], [0.13, 0.71, 0.89], [1, 0, 0.4]]
    output = apply_hald(samples, identity, chunk_rows=3)
    np.testing.assert_allclose(output, samples, atol=2e-7, rtol=0)
    assert output.dtype == np.float32
    assert np.isfinite(output).all()
    assert output.min() >= 0 and output.max() <= 1


def test_storage_axes_and_rgb_output_are_not_permuted(tmp_path):
    path = tmp_path / "permuted.png"
    _write_hald(path, lambda red, green, blue: [blue, red, green])
    lut = load_hald_png(path)
    assert lut.grid.shape == (4, 4, 4, 3)
    np.testing.assert_array_equal(lut.grid[3, 0, 1], [1, np.float32(1 / 3), 0])
    samples = np.asarray([[[0.2, 0.6, 0.9], [0, 1, 0]]], dtype=np.float32)
    expected = samples[..., [2, 0, 1]]
    np.testing.assert_allclose(apply_hald(samples, lut), expected, atol=1e-7, rtol=0)


def _scalar_reference(grid, rgb):
    """Float64 eight-corner sum, separate from the staged vectorized sampler."""
    size = grid.shape[0]
    positions = np.asarray(rgb, dtype=np.float64) * (size - 1)
    lower = [int(value) for value in positions]
    fraction = positions - lower
    result = np.zeros(3, dtype=np.float64)
    for corner in itertools.product((0, 1), repeat=3):
        indexes = [min(lower[c] + corner[c], size - 1) for c in range(3)]
        weight = np.prod([fraction[c] if corner[c] else 1 - fraction[c] for c in range(3)])
        result += grid[indexes[2], indexes[1], indexes[0]].astype(np.float64) * weight
    return result


def test_nonlinear_table_nodes_and_independent_interpolation(tmp_path):
    path = tmp_path / "nonlinear.png"
    _write_hald(
        path,
        lambda red, green, blue: [
            0.05 + 0.70 * red**2 + 0.12 * green * blue,
            0.08 + 0.75 * green**0.5 + 0.06 * red * blue,
            0.03 + 0.65 * blue**3 + 0.20 * red * green,
        ],
        level=3,
    )
    lut = load_hald_png(path)
    nodes = np.asarray(list(itertools.product(np.linspace(0, 1, 9), repeat=3)), dtype=np.float32)
    nodes = nodes.reshape(27, 27, 3)
    sampled = apply_hald(nodes, lut, chunk_rows=5)
    for index, rgb in enumerate(nodes.reshape(-1, 3)):
        r, g, b = np.rint(rgb * 8).astype(int)
        np.testing.assert_array_equal(sampled.reshape(-1, 3)[index], lut.grid[b, g, r])
    samples = np.random.default_rng(22).random((11, 7, 3), dtype=np.float32)
    samples[0, :3] = [[0, 0, 0], [1, 1, 1], [0.25, 1, 0.5]]
    expected = np.asarray([_scalar_reference(lut.grid, rgb) for rgb in samples.reshape(-1, 3)])
    output = apply_hald(samples, lut, chunk_rows=2)
    np.testing.assert_allclose(output.reshape(-1, 3), expected, atol=2e-7, rtol=0)
    np.testing.assert_array_equal(output, apply_hald(samples, lut, chunk_rows=100))


def test_amount_endpoints_blend_no_mutation_and_uint8_rounding(tmp_path):
    path = tmp_path / "constant.png"
    _write_hald(path, lambda red, green, blue: [51 / 255, 102 / 255, 153 / 255])
    lut = load_hald_png(path)
    source = np.random.default_rng(1).integers(0, 256, (7, 13, 3), dtype=np.uint8)
    source[0, :2] = [[0, 0, 0], [255, 255, 255]]
    backup = source.copy()
    zero = apply_hald_uint8(source, lut, amount=0)
    np.testing.assert_array_equal(zero, source)
    assert not np.shares_memory(zero, source)
    full = apply_hald_uint8(source, lut, amount=1, chunk_rows=1)
    np.testing.assert_array_equal(full, np.broadcast_to([51, 102, 153], source.shape))
    half = apply_hald_uint8(source, lut, amount=0.5)
    expected = np.floor((source.astype(np.float32) + [51, 102, 153]) / 2 + 0.5).astype(np.uint8)
    np.testing.assert_array_equal(half, expected)
    floating = source.astype(np.float32) / 255
    np.testing.assert_array_equal(apply_hald(floating, lut, amount=0), floating)
    np.testing.assert_array_equal(source, backup)
    assert not lut.grid.flags.writeable
    with pytest.raises(ValueError):
        lut.grid[0, 0, 0, 0] = 1


def test_uint8_identity_all_values(identity):
    source = np.arange(256, dtype=np.uint8)[None, :, None]
    source = np.concatenate([source, np.roll(source, 37, axis=1), np.roll(source, 89, axis=1)], axis=2)
    for strength in [0, 0.1, 0.7, 1]:
        np.testing.assert_array_equal(apply_hald_uint8(source, identity, amount=strength), source)


def test_metadata_hash_and_source_integrity(tmp_path):
    path = tmp_path / "tagged.png"
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("Description", "synthetic identity; RGB encoded table")
    _write_hald(path, lambda red, green, blue: [red, green, blue], pnginfo=pnginfo)
    original = path.read_bytes()
    supplied = {"license": "test-only", "nested": {"reference": "original"}}
    lut = load_hald_png(path, metadata=supplied)
    supplied["nested"]["reference"] = "changed"
    assert lut.metadata["sha256"] == hashlib.sha256(original).hexdigest()
    assert lut.metadata["source_path"] == str(path.resolve())
    assert lut.metadata["png_info"]["Description"] == "synthetic identity; RGB encoded table"
    assert lut.metadata["user_metadata"]["nested"]["reference"] == "original"
    assert lut.metadata["grid_axis_order"] == "B,G,R,RGB"
    assert path.read_bytes() == original
    with pytest.raises(TypeError):
        lut.metadata["sha256"] = "changed"


@pytest.mark.parametrize("mode", ["RGBA", "L", "P"])
def test_reject_non_rgb_png(tmp_path, mode):
    path = tmp_path / "invalid.png"
    Image.new(mode, (8, 8)).save(path)
    with pytest.raises(ValueError, match="8/16-bit RGB"):
        load_hald_png(path)


@pytest.mark.parametrize("size", [(9, 9), (8, 9), (1, 1)])
def test_reject_non_hald_dimensions(tmp_path, size):
    path = tmp_path / "invalid.png"
    Image.new("RGB", size).save(path)
    with pytest.raises(ValueError, match="square with side"):
        load_hald_png(path)


def test_reject_file_format_bit_depth_and_corruption(tmp_path):
    path = tmp_path / "invalid.png"
    Image.new("RGB", (8, 8)).save(path, format="JPEG")
    with pytest.raises(ValueError, match="must be a PNG"):
        load_hald_png(path)
    Image.new("RGB", (8, 8)).save(path)
    valid = path.read_bytes()
    modified = bytearray(valid)
    modified[24] = 4
    path.write_bytes(modified)
    with pytest.raises(ValueError, match="8/16-bit RGB"):
        load_hald_png(path)
    modified = bytearray(valid)
    modified[29] ^= 1  # IHDR checksum corruption must not be accepted.
    path.write_bytes(modified)
    with pytest.raises((OSError, SyntaxError)):
        load_hald_png(path)


def test_16bit_identity_asymmetric_precision_and_channel_order(tmp_path):
    path = tmp_path / "identity16.png"
    _write_hald(path, lambda red, green, blue: [red, green, blue], bit_depth=16)
    lut = load_hald_png(path)
    assert lut.metadata["bit_depth"] == 16
    assert lut.metadata["storage_dtype"] == "uint16"
    assert lut.grid.dtype == np.float32
    sample = np.asarray([[[0.12345, 0.76543, 0.99123], [0, 0.33333, 1]]], np.float32)
    np.testing.assert_allclose(apply_hald(sample, lut), sample, atol=1.5e-7, rtol=0)
    # The following values cannot be represented by an 8-bit decoded PNG.
    path2 = tmp_path / "precision16.png"
    _write_hald(path2, lambda red, green, blue: [12345 / 65535, 23456 / 65535, 34567 / 65535], bit_depth=16)
    precise = load_hald_png(path2)
    expected = np.asarray([12345, 23456, 34567], np.float32) / np.float32(65535)
    np.testing.assert_array_equal(precise.grid[0, 0, 0], expected)
    np.testing.assert_allclose(apply_hald(sample, precise), np.broadcast_to(expected, sample.shape), atol=1e-7, rtol=0)
    assert np.max(np.abs(expected - np.rint(expected * 255) / 255)) > 0.001


@pytest.mark.parametrize("amount", [-0.01, 1.01, np.nan, np.inf, -np.inf])
def test_reject_invalid_amount(identity, amount):
    with pytest.raises(ValueError):
        apply_hald(np.zeros((1, 1, 3), np.float32), identity, amount=amount)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -0.001, 1.001])
def test_reject_nonfinite_and_out_of_range_pixels(identity, bad):
    image = np.zeros((1, 1, 3), np.float32)
    image[0, 0, 0] = bad
    with pytest.raises(ValueError):
        apply_hald(image, identity)


def test_reject_wrong_dtype_shape_and_chunk_size(identity):
    with pytest.raises(TypeError):
        apply_hald(np.zeros((1, 1, 3), np.float64), identity)
    with pytest.raises(TypeError):
        apply_hald_uint8(np.zeros((1, 1, 3), np.float32), identity)
    for shape in [(1, 1, 4), (1, 1), (0, 1, 3)]:
        with pytest.raises(ValueError):
            apply_hald(np.zeros(shape, np.float32), identity)
    for rows in [0, -1]:
        with pytest.raises(ValueError):
            apply_hald(np.zeros((1, 1, 3), np.float32), identity, chunk_rows=rows)
    for rows in [False, 1.5]:
        with pytest.raises(TypeError):
            apply_hald(np.zeros((1, 1, 3), np.float32), identity, chunk_rows=rows)
