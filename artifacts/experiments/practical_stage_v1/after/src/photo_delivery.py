"""One current native result, lightweight overview, and lazy explicit exports."""
import hashlib
import io

import numpy as np
from PIL import Image, ImageCms

from src.photo_engine import VERSION, blend_photo, encode_png


class PhotoDelivery:
    def __init__(self, source, strength=1.):
        self.original, self.adjusted = source['original'], source['adjusted']
        self.strength = strength
        self.pixels = blend_photo(source, strength)
        self.png_bytes = self.jpeg_bytes = None
        self.metadata = {'renderer_version': VERSION, 'strength': float(strength),
                         'blend_space': 'display sRGB',
                         'size': [self.pixels.shape[1], self.pixels.shape[0]],
                         'full_resolution': True,
                         'changed_pixel_fraction': float(np.any(self.pixels != self.original, axis=-1).mean()),
                         'semantics': 'Engine recipe blended with decoded JPEG or neutral RAW baseline; not Adobe parameters.'}
        self.overviews = None

    def matches(self, source, strength):
        return self.original is source['original'] and self.adjusted is source['adjusted'] and self.strength == strength

    def overview(self):
        if self.overviews is None:
            images = []
            for pixels in (self.original, self.pixels):
                image = Image.fromarray(pixels)
                image.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                images.append(encode_png(np.asarray(image)))
            self.overviews = tuple(images)
        return self.overviews

    def png(self):
        if self.png_bytes is None:
            self.png_bytes = encode_png(self.pixels)
        return self.png_bytes

    def jpeg(self):
        if self.jpeg_bytes is None:
            output = io.BytesIO()
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
            Image.fromarray(self.pixels).save(output, format='JPEG', quality=95,
                                            subsampling=0, icc_profile=profile)
            self.jpeg_bytes = output.getvalue()
        return self.jpeg_bytes

    def export_metadata(self):
        return dict(self.metadata, output_png_sha256=hashlib.sha256(self.png()).hexdigest())
