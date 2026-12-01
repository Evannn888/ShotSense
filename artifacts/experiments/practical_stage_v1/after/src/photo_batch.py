"""Small sequential photo batches with disk-backed inputs and results."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import zipfile

import numpy as np
from PIL import Image

from src.photo_delivery import PhotoDelivery
from src.photo_engine import encode_png
from src.photo_input import FORMATS


class PhotoBatch:
    def __init__(self, files, output_format='JPEG'):
        if not 1 <= len(files) <= 5 or sum(len(data) for _, data in files) > 128*1024*1024:
            raise ValueError('Choose up to 5 photos, no more than 128 MB in total')
        if output_format not in ('PNG', 'JPEG'): raise ValueError('Expected PNG or JPEG output')
        if any(Path(name).suffix.lower() not in FORMATS or not data for name,data in files):
            raise ValueError('Batch supports nonempty JPG, JPEG, PNG and WebP photos')
        self.temporary = tempfile.TemporaryDirectory(prefix='shotsense-batch-')
        self.folder = Path(self.temporary.name)
        self.output_format = output_format
        self.running = True
        self.rows = []
        for index,(name,data) in enumerate(files):
            path = self.folder/f'input-{index}{Path(name).suffix.lower()}'
            path.write_bytes(data)
            self.rows.append({'name': Path(name).name, 'source': str(path),
                              'input_sha256': hashlib.sha256(data).hexdigest(), 'status': 'pending'})

    def close(self):
        self.temporary.cleanup()

    def retry_failed(self):
        for row in self.rows:
            if row['status']=='failed': row.update(status='pending', error=None)
        self.running = True

    def step(self, processor):
        if not self.running: return False
        pending = next(((i,r) for i,r in enumerate(self.rows) if r['status']=='pending'), None)
        if pending is None:
            self.running = False
            return False
        index,row = pending
        try:
            source = Path(row['source']); data = source.read_bytes()
            if hashlib.sha256(data).hexdigest()!=row['input_sha256']:
                raise ValueError('The batch source changed')
            payload,pixels = processor(data, source.suffix)
            delivery = PhotoDelivery(pixels)
            output = delivery.png() if self.output_format=='PNG' else delivery.jpeg()
            digest = hashlib.sha256(output).hexdigest()
            stem = f'{index+1:02d}-{Path(row["name"]).stem[:60]}-{digest[:8]}'
            # Names come from plain basenames; output paths are owned temporary files.
            path = self.folder/(stem+('.png' if self.output_format=='PNG' else '.jpg'))
            path.write_bytes(output)
            export = delivery.export_metadata() if self.output_format=='PNG' else dict(
                delivery.metadata, format='JPEG', quality=95, subsampling=0,
                output_jpeg_sha256=digest, lossy=True, color_profile='sRGB')
            metadata = self.folder/(stem+'.json')
            metadata.write_text(json.dumps(dict(payload,input_name=row['name'],export=export),indent=2)+'\n')
            image=Image.fromarray(delivery.pixels);image.thumbnail((480,480),Image.Resampling.LANCZOS)
            thumb=self.folder/f'thumb-{index}.png';thumb.write_bytes(encode_png(np.asarray(image)))
            row.update(status='done', output=str(path), metadata=str(metadata), thumbnail=str(thumb),
                       output_sha256=digest, size=export['size'], bytes=len(output))
        except Exception as error:
            row.update(status='failed', error=str(error))
        return True

    def archive(self):
        done=[r for r in self.rows if r['status']=='done']
        if not done: raise ValueError('No completed photos to download')
        if sum(Path(r['output']).stat().st_size+Path(r['metadata']).stat().st_size for r in done)>256*1024*1024:
            raise ValueError('Batch exceeds the 256 MB ZIP limit; choose JPEG or fewer photos')
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w',compression=zipfile.ZIP_STORED) as archive:
            for row in done:
                for field in ('output','metadata'):
                    path=Path(row[field]);archive.write(path,path.name)
            archive.writestr('batch-summary.json',json.dumps([
                {k:r[k] for k in ('name','input_sha256','status','error','output_sha256','size','bytes') if k in r}
                for r in self.rows],indent=2))
        return buffer.getvalue()
