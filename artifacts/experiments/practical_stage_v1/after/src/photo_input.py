"""Bounded opaque rendered-photo input; the historical JPEG decoder is retained."""
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageOps

FORMATS = {'.jpg': 'JPEG', '.jpeg': 'JPEG', '.png': 'PNG', '.webp': 'WEBP'}


def decode_photo(path):
    path = Path(path)
    expected = FORMATS.get(path.suffix.lower())
    if expected == 'JPEG':
        from src.jpeg_inference import decode_jpeg
        return decode_jpeg(path)
    if expected is None:
        raise ValueError('Expected JPG, JPEG, PNG or WebP')
    if not 0 < path.stat().st_size <= 128 * 1024 * 1024:
        raise ValueError('Photo must be between 1 byte and 128 MB')
    with Image.open(path) as image:
        if image.format != expected:
            raise ValueError('File content does not match its extension')
        if not 0 < image.width * image.height <= 64_000_000:
            raise ValueError('Photo exceeds the 64 megapixel limit')
        if getattr(image, 'n_frames', 1) != 1:
            raise ValueError('Animated photos are not supported')
        if expected == 'PNG':
            with path.open('rb') as file: depth = file.read(25)[-1]
            if depth == 16:
                raise ValueError('16-bit PNG is not supported; use an 8-bit photo')
        if image.mode not in ('1', 'L', 'LA', 'P', 'RGB', 'RGBA'):
            raise ValueError('Unsupported photo color mode')
        profile = image.info.get('icc_profile')
        oriented = ImageOps.exif_transpose(image)
        if 'A' in oriented.getbands() or 'transparency' in image.info:
            rgba = oriented.convert('RGBA')
            if rgba.getchannel('A').getextrema() != (255, 255):
                raise ValueError('Transparent photos are not supported; use an opaque background')
            oriented = rgba.convert('RGB')
        if profile:
            try:
                oriented = ImageCms.profileToProfile(
                    oriented, ImageCms.ImageCmsProfile(io.BytesIO(profile)),
                    ImageCms.createProfile('sRGB'), outputMode='RGB')
            except (ImageCms.PyCMSError, OSError, ValueError) as error:
                raise ValueError('Unable to interpret the photo ICC color profile') from error
        else:
            oriented = oriented.convert('RGB')
        return np.asarray(oriented, dtype=np.uint8).copy(), bool(profile)
