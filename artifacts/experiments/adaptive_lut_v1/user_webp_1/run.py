"""User-requested direct WebP pixel trial; no production format/default change."""
import hashlib
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT))
import numpy as np
from PIL import Image, ImageCms, ImageOps
import torch
from src.adaptive_lut import adjust_rgb, load_model
from src.photo_engine import render_photo

FOLDER = Path(__file__).resolve().parent
frozen = json.loads((FOLDER/'input.json').read_text())
path = Path(frozen['input'])
assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen['sha256']
for name,digest in frozen['preserved_source_files'].items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == digest
with Image.open(path) as image:
    assert image.format == 'WEBP' and getattr(image,'n_frames',1) == 1
    profile = image.info.get('icc_profile'); oriented = ImageOps.exif_transpose(image)
    decoded = (ImageCms.profileToProfile(oriented,ImageCms.ImageCmsProfile(io.BytesIO(profile)),
               ImageCms.createProfile('sRGB'),outputMode='RGB') if profile else oriented.convert('RGB'))
    original = np.asarray(decoded,dtype=np.uint8).copy()
torch.set_num_threads(1)
model = load_model()
metadata,adjusted = adjust_rgb(original,model)
replay,repeated = adjust_rgb(original,model)
np.testing.assert_array_equal(adjusted,repeated)
assert metadata['weights'] == replay['weights'] and metadata['lut_sha256'] == replay['lut_sha256']
source = {'original':original,'adjusted':adjusted}
output = ROOT/'data/user_photo_diagnostics/lut-webp-1'; output.mkdir(exist_ok=True)
exports = []
for label,strength in [('original',0.),('lut50',.5),('lut100',1.)]:
    before,after,export = render_photo(source,strength)
    export['semantics'] = 'Pretrained image-adaptive LUT blended with directly decoded WebP sRGB pixels.'
    destination = output/(label+'.png'); destination.write_bytes(after)
    with Image.open(destination) as image:
        assert image.format == 'PNG' and image.mode == 'RGB' and 'srgb' in image.info
        assert list(image.size) == metadata['size'] == frozen['size']
        expected = np.rint(original.astype(np.float32)*(1-strength)+adjusted.astype(np.float32)*strength).astype(np.uint8)
        np.testing.assert_array_equal(np.asarray(image),expected)
    assert hashlib.sha256(after).hexdigest() == export['output_png_sha256']
    if strength == 0: assert before == after and export['changed_pixel_fraction'] == 0
    exports.append({'label':label,'path':str(destination),'export':export})
prior = json.loads((FOLDER.parent/'results.json').read_text())
arch = next(case for case in prior['cases'] if case['id']=='nir-himi-1P1yaGS_Gek-unsplash')
assert metadata['weights'] != arch['weights'] and metadata['lut_sha256'] != arch['lut_sha256']
assert hashlib.sha256(path.read_bytes()).hexdigest() == frozen['sha256']
report = {'input':frozen,'lut':metadata,'exports':exports,'same_input_deterministic':True,
          'source_preserved':True,'zero_strength_identity':True,'png_pixels_size_srgb_verified':True,
          'comparison_arch_weights':arch['weights'],'different_predicted_weights_and_lut_from_arch':True,
          'webp_decode':'Direct EXIF-oriented RGB; embedded ICC converted to sRGB if present, otherwise sRGB assumed.',
          'native_size_preserved':True,'no_new_webapp_or_CLI_format_support':True}
(FOLDER/'report.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'size':metadata['size'],'weights':metadata['weights'],'arch_weights':arch['weights'],
                  'seconds':metadata['seconds'],'new_black_percent':metadata['new_black_pixel_fraction']*100,
                  'new_full_percent':metadata['new_full_channel_fraction']*100,'output':str(output)},indent=2))
