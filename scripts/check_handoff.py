"""Verify an extracted snapshot, then smoke-test local inference assets offline."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def verify_manifest(root, path):
    data=json.loads(path.read_text());failures=[]
    for name,record in data['files'].items():
        relative=Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe manifest path')
        file=root/relative
        if 'symlink' in record:
            import os
            valid=file.is_symlink() and os.readlink(file)==record['symlink']
        else:
            digest=hashlib.sha256()
            try:
                with file.open('rb') as stream:
                    for chunk in iter(lambda:stream.read(4*1024*1024),b''):
                        digest.update(chunk)
                valid=digest.hexdigest()==record['sha256']
            except OSError:
                valid=False
        if not valid:failures.append(name)
    if failures:raise ValueError('Snapshot mismatch: '+', '.join(failures[:10]))
    print('PASS snapshot SHA256:',len(data['files']),'files')


def smoke():
    import io
    import numpy as np
    from PIL import Image
    from src.adaptive_lut import load_model
    from src.inference import load_bundle
    from src.scene_policy import load_scene_model
    from src.white_balance import load_wb_model
    from src.photo_engine import render_photo,CLI
    for name,call in [('RAW parameter ONNX',lambda:load_bundle(ROOT/'artifacts/model')),
                      ('adaptive LUT',load_model),('scene ONNX',load_scene_model),('DeepWB ONNX',load_wb_model)]:
        call();print('PASS',name)
    rgb=np.arange(48*64*3,dtype=np.uint8).reshape(48,64,3)
    _,png,_=render_photo({'original':rgb,'adjusted':255-rgb},0)
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(png))),rgb)
    print('PASS exact PNG zero-strength export')
    if platform.system()=='Linux':
        print('PENDING Linux RawTherapee adapter: current engine path/manifest targets macOS; no RAW rendering acceptance.')
    elif not CLI.is_file():
        print('PENDING optional RawTherapee installation')
    if sys.version_info[:2]!=(3,9):
        print('NOTE source environment was Python 3.9; this interpreter needs separate compatibility validation.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--files-only',action='store_true')
    args=parser.parse_args()
    if args.manifest:verify_manifest(ROOT,args.manifest)
    if not args.files_only:smoke()
