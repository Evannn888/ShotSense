import sys,time,json,hashlib,io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
from src.automatic_color import process_photo
from src.photo_delivery import PhotoDelivery
p=Path('/Users/evanchen/Downloads/ahmet-yuksek-7lK0bpUj8AA-unsplash.jpg')
start=time.perf_counter();result,pixels=process_photo(p)
delivery=PhotoDelivery(pixels);png=delivery.png()
np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(png))),pixels['adjusted'])
output=ROOT/'data/user_photo_diagnostics/quality-stage-v2/native/large-50mp.png';output.write_bytes(png)
record={'size':result['output_size'],'seconds':time.perf_counter()-start,'source_sha256':result['input_sha256'],'png_sha256':hashlib.sha256(png).hexdigest(),'png_bytes':len(png),'version':result['processing_version'],'mode':result['automatic_color']['wb']}
(ROOT/'artifacts/experiments/quality_stage_v2/large_verification.json').write_text(json.dumps(record,indent=2));print(record)
