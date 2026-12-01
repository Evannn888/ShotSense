import io
import numpy as np
import pytest
from PIL import Image

from src.lut_natural import LUMA,natural_settings,protect_rgb
from src.photo_engine import render_photo


def test_protection_preserves_neutral_tone_order_dark_detail_black_white_and_gamut():
    ramp = np.repeat(np.arange(256,dtype=np.uint8)[None,:,None],3,axis=2)
    # A deliberately destructive LUT is dark, tinted, nonmonotone and clipped.
    raw = np.stack([np.arange(255,-1,-1),np.full(256,255),np.zeros(256)],axis=-1)[None].astype(np.uint8)
    metadata,result = protect_rgb(ramp,raw)
    np.testing.assert_array_equal(result[:,:,0],result[:,:,1])
    np.testing.assert_array_equal(result[:,:,1],result[:,:,2])
    assert np.all(np.diff(result[0,:,0].astype(np.int16))>=0)
    np.testing.assert_array_equal(result[0,[0,255]],ramp[0,[0,255]])
    assert np.all(result>=ramp) and metadata['new_black_pixel_fraction']==metadata['new_full_channel_fraction']==0
    rgb = np.random.default_rng(12).integers(0,256,(129,321,3),dtype=np.uint8)
    rgb[0,:6] = [[255,0,0],[0,255,0],[0,0,255],[254,254,254],[1,0,0],[0,0,0]]
    saved = rgb.copy(); adversarial = 255-rgb
    metadata,result = protect_rgb(rgb,adversarial)
    assert result.shape==rgb.shape and result.dtype==np.uint8
    np.testing.assert_array_equal(rgb,saved)
    assert metadata['minimum_shadow_luminance_delta_codes']>=-.501
    assert not np.any(np.all(result==0,axis=-1)&~np.all(rgb==0,axis=-1))
    assert not np.any(np.any(result==255,axis=-1)&~np.any(rgb==255,axis=-1))


def test_policy_adapts_to_color_change_and_exports_native_identity_and_blend():
    rng = np.random.default_rng(24); rgb = rng.integers(10,240,(149,293,3),dtype=np.uint8)
    mild = rgb.copy(); strong = rgb.copy(); strong[:,:,0]=255;strong[:,:,1]=0
    assert natural_settings(rgb,strong)['color_strength']<natural_settings(rgb,mild)['color_strength']<=.35
    metadata,result = protect_rgb(rgb,strong)
    before,after,export = render_photo({'original':rgb,'adjusted':result},.5)
    with Image.open(io.BytesIO(after)) as image:
        assert image.size==(293,149) and 'srgb' in image.info
        np.testing.assert_array_equal(np.asarray(image),np.rint(rgb.astype(np.float32)*.5+result.astype(np.float32)*.5).astype(np.uint8))
    _,zero,identity = render_photo({'original':rgb,'adjusted':result},0)
    assert zero==before and identity['changed_pixel_fraction']==0
    with pytest.raises(ValueError): protect_rgb(rgb,strong[:,:20])
    with pytest.raises(ValueError): protect_rgb(rgb.astype(np.float32),strong)


def test_natural_color_real_button_worker_png_json_blend_detail_save_and_failure(tmp_path,monkeypatch):
    import base64
    import hashlib
    import json
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from src import adaptive_lut
    from src.photo_engine import ROOT
    from src.lut_natural import process_jpeg
    if not (adaptive_lut.BUNDLE/'manifest.json').exists(): pytest.skip('Prepare pinned adaptive LUT')
    rgb=np.full((360,540,3),[50,75,100],dtype=np.uint8);rgb[:140]=[170,175,180]
    rgb[200:320,50:250]=[8,10,6]
    path=tmp_path/'color.jpg';Image.fromarray(rgb).save(path,quality=95)
    class Upload:
        name='color.jpg'
        data=path.read_bytes()
        def getvalue(self): return self.data
    upload=Upload();exports={};download=st.download_button
    monkeypatch.setattr(st,'file_uploader',lambda *a,**k:upload)
    def capture(label,data,*a,**k):
        exports[label]=data
        return download(label,data,*a,**k)
    monkeypatch.setattr(st,'download_button',capture)
    monkeypatch.setattr(Path,'home',lambda:tmp_path/'temporary-home')
    at=AppTest.from_file(str(ROOT/'app/streamlit_app.py')).run(timeout=30)
    assert not at.exception and at.radio[0].value=='Manual exposure (recommended)'
    at.radio[0].set_value('Natural color (experimental)').run(timeout=30)
    assert next(b for b in at.button if b.label=='Use project sample').disabled
    next(b for b in at.button if b.label=='Process image').click().run(timeout=30)
    assert not at.exception and not at.error and not at.get('download_button')
    result,pixels=at.session_state['prediction']
    expected_result,expected_pixels=process_jpeg(path)
    assert result['input_status']=='experimental_natural_lut' and result['output_size']==[540,360]
    assert result['natural_color']['natural']['settings']==expected_result['natural_color']['natural']['settings']
    np.testing.assert_array_equal(pixels['adjusted'],expected_pixels['adjusted'])
    assert not any(s.label=='Warmth' for s in at.slider)
    for strength in (100,50,0):
        next(s for s in at.slider if s.label=='Adjustment strength').set_value(strength).run(timeout=30)
        assert not at.get('download_button')
        next(b for b in at.button if b.label=='Prepare PNG download').click().run(timeout=30)
        before,expected,_=render_photo(pixels,strength/100)
        assert exports['Download full-resolution PNG']==expected
        assert base64.b64decode(at.get('imgs')[1].proto.imgs[0].url.split(',',1)[1])==expected
        payload=json.loads(exports['Download adjustment JSON'])
        assert payload['export']['strength']==strength/100 and payload['selected_recipe']=='natural-color'
        assert 'RawTherapee' not in payload['export']['semantics']
        assert payload['export']['output_png_sha256']==hashlib.sha256(expected).hexdigest()
        if strength==0: assert before==expected
    next(s for s in at.slider if s.label=='Adjustment strength').set_value(50).run(timeout=30)
    next(c for c in at.checkbox if c.label=='Inspect detail at original size').check().run(timeout=30)
    crop={key:value[20:340,110:430] for key,value in pixels.items()}
    _,expected_crop,_=render_photo(crop,.5)
    assert base64.b64decode(at.get('imgs')[3].proto.imgs[0].url.split(',',1)[1])==expected_crop
    next(b for b in at.button if b.label=='Save PNG to Downloads').click().run(timeout=30)
    _,half,_=render_photo(pixels,.5)
    saved=list((tmp_path/'temporary-home/Downloads').glob('shotsense-natural-color-*.png'))
    assert len(saved)==1 and saved[0].read_bytes()==half and at.success
    at.radio[0].set_value('Natural adjustment (experimental)').run(timeout=30)
    assert 'prediction' not in at.session_state and not at.get('imgs')
    at.radio[0].set_value('Natural color (experimental)').run(timeout=30)
    at.session_state['prediction']=(result,pixels);at.run(timeout=30)
    upload.data=b'controlled invalid JPEG'
    next(b for b in at.button if b.label=='Process image').click().run(timeout=30)
    assert not at.exception and at.error and 'prediction' not in at.session_state and not at.get('imgs')
    from app.streamlit_app import run_job
    with pytest.raises(ValueError,match='JPG and JPEG only'): run_job(b'dng','.dng',color=True)
