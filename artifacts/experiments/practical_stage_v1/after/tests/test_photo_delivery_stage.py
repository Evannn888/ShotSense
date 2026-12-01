import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image, ImageCms
import pytest

from src.photo_input import decode_photo
from src.photo_delivery import PhotoDelivery
from src.photo_batch import PhotoBatch
from src.photo_engine import render_photo
from src.local_tone import local_shadow_lift


def test_rendered_formats_orientation_profile_and_jpeg_identity(tmp_path):
    rgb=np.arange(12*17*3,dtype=np.uint8).reshape(12,17,3)
    icc=ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    exif=Image.Exif();exif[274]=6
    for extension,format in (('png','PNG'),('webp','WEBP')):
        path=tmp_path/('input.'+extension)
        Image.fromarray(rgb).save(path,format=format,icc_profile=icc,exif=exif,lossless=True)
        actual,profile=decode_photo(path)
        assert profile and actual.shape==(17,12,3)
        np.testing.assert_array_equal(actual,np.rot90(rgb,k=3))
    jpeg=tmp_path/'input.jpg';Image.fromarray(rgb).save(jpeg,quality=95,icc_profile=icc,exif=exif)
    from src.jpeg_inference import decode_jpeg
    np.testing.assert_array_equal(decode_photo(jpeg)[0],decode_jpeg(jpeg)[0])
    gray=tmp_path/'gray.png';Image.fromarray(rgb[:,:,0]).save(gray)
    actual,_=decode_photo(gray)
    np.testing.assert_array_equal(actual,np.repeat(rgb[:,:,0,None],3,axis=2))
    palette=tmp_path/'palette.png';im=Image.new('P',(17,12),1)
    im.putpalette([0,0,0,20,30,40]+[0]*762);im.save(palette)
    assert decode_photo(palette)[0][0,0].tolist()==[20,30,40]


def test_rendered_formats_reject_wrong_type_alpha_animation_and_16bit(tmp_path):
    wrong=tmp_path/'wrong.webp';Image.new('RGB',(5,8)).save(wrong,format='PNG')
    with pytest.raises(ValueError,match='extension'):decode_photo(wrong)
    alpha=tmp_path/'alpha.png';Image.new('RGBA',(5,8),(20,30,40,120)).save(alpha)
    with pytest.raises(ValueError,match='Transparent'):decode_photo(alpha)
    Image.new('RGBA',(5,8),(20,30,40,255)).save(alpha)
    assert decode_photo(alpha)[0][0,0].tolist()==[20,30,40]
    deep=tmp_path/'deep.png';Image.fromarray(np.ones((5,8),dtype=np.uint16)*8000).save(deep)
    with pytest.raises(ValueError,match='16-bit'):decode_photo(deep)
    animated=tmp_path/'animated.webp'
    Image.new('RGB',(5,8),'red').save(animated,save_all=True,append_images=[Image.new('RGB',(5,8),'blue')],duration=100)
    with pytest.raises(ValueError,match='Animated'):decode_photo(animated)


def test_delivery_is_lazy_original_size_exact_and_jpeg_tagged():
    rgb=np.random.default_rng(4).integers(0,240,(133,1807,3),dtype=np.uint8)
    source={'original':rgb,'adjusted':rgb+10}
    for strength in (0,.5,1):
        delivery=PhotoDelivery(source,strength)
        assert delivery.png_bytes is delivery.jpeg_bytes is None
        views=delivery.overview()
        assert delivery.overview() is views and delivery.png_bytes is None
        with Image.open(io.BytesIO(views[1])) as im:assert max(im.size)==1600 and im.info['srgb']==0
        assert delivery.png()==render_photo(source,strength)[1]
        assert delivery.png() is delivery.png_bytes
        assert delivery.export_metadata()['output_png_sha256']==hashlib.sha256(delivery.png()).hexdigest()
        with Image.open(io.BytesIO(delivery.jpeg())) as im:
            assert im.size==(1807,133) and im.format=='JPEG' and im.info['icc_profile']
        assert delivery.matches(source,strength)
        assert not delivery.matches(dict(source,adjusted=source['adjusted'].copy()),strength)


def test_batch_is_sequential_isolates_failure_retries_and_matches_single(tmp_path):
    def encoded(value,format):
        buffer=io.BytesIO();Image.new('RGB',(83,47),(value,value,value)).save(buffer,format=format)
        return buffer.getvalue()
    files=[('same.png',encoded(30,'PNG')),('same.png',encoded(70,'PNG')),('bad.jpg',b'not a photo')]
    batch=PhotoBatch(files,'PNG');calls=[]
    def processor(data,suffix):
        calls.append(suffix)
        path=tmp_path/('one'+suffix);path.write_bytes(data);rgb,_=decode_photo(path)
        return {'input_sha256':hashlib.sha256(data).hexdigest()}, {'original':rgb,'adjusted':rgb+5}
    try:
        assert batch.step(processor) and len(calls)==1
        batch.running=False;assert not batch.step(processor) and len(calls)==1
        batch.running=True
        while batch.step(processor):pass
        assert [r['status'] for r in batch.rows]==['done','done','failed']
        assert batch.rows[0]['output']!=batch.rows[1]['output']
        for row in batch.rows[:2]:
            result,pixels=processor(Path(row['source']).read_bytes(),Path(row['source']).suffix)
            assert Path(row['output']).read_bytes()==render_photo(pixels)[1]
            assert hashlib.sha256(Path(row['source']).read_bytes()).hexdigest()==row['input_sha256']
        with zipfile.ZipFile(io.BytesIO(batch.archive())) as archive:
            assert len(archive.namelist())==5 and len(set(archive.namelist()))==5
            summary=json.loads(archive.read('batch-summary.json'));assert summary[-1]['status']=='failed'
        batch.retry_failed();assert batch.step(processor) and batch.rows[2]['status']=='failed'
        folder=batch.folder
    finally:batch.close()
    assert not folder.exists()
    with pytest.raises(ValueError,match='up to 5'):PhotoBatch(files*2)
    with pytest.raises(ValueError,match='Batch supports'):PhotoBatch([('raw.dng',b'raw')])


def test_spatial_pilot_identity_endpoints_and_bounded_global_lift():
    from src.lut_natural import apply_shadow_lift
    ramp=np.tile(np.arange(256,dtype=np.uint8)[None,:,None],(120,1,3))
    meta,zero=local_shadow_lift(ramp,ramp,0)
    np.testing.assert_array_equal(zero,ramp)
    meta,spatial=local_shadow_lift(ramp,ramp,.75)
    _,global_result=apply_shadow_lift(ramp,.75)
    assert np.all(spatial>=ramp) and np.all(spatial<=global_result)
    assert np.all(spatial[:,:,0]==spatial[:,:,1])
    assert meta['output_pixels_sha256']==hashlib.sha256(spatial).hexdigest()
    with pytest.raises(ValueError):local_shadow_lift(ramp,ramp,float('nan'))


def test_app_cached_preview_lazily_exports_and_recovers_after_control_change(monkeypatch,tmp_path):
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    rgb=np.full((81,1801,3),[40,60,80],dtype=np.uint8)
    pixels={'original':rgb,'adjusted':rgb+10}
    result={'input_status':'experimental_photo_engine','input_format':'JPEG','input_name':'large.jpg',
            'input_sha256':'large-fixture','requested_recipe':'shadows','selected_recipe':'shadows',
            'engine':{'version':'5.11'},'timing':{'local_worker_seconds':0}}
    at=AppTest.from_file('app/streamlit_app.py').run(timeout=30)
    at.radio[0].set_value('Natural adjustment (experimental)').run(timeout=30)
    at.session_state['prediction']=(result,pixels);at.run(timeout=30)
    assert not at.exception
    cached=at.session_state['photo_delivery'];assert cached.png_bytes is None
    def fail(*args,**kwargs):raise AssertionError('Unchanged page must reuse its encoded overview')
    with monkeypatch.context() as patch:
        patch.setattr(PhotoDelivery,'overview',lambda self: self.overviews if self.overviews else fail())
        at.run(timeout=30);assert not at.exception
        assert at.session_state['photo_delivery'] is cached and cached.png_bytes is None
    next(b for b in at.button if b.label=='Prepare JPEG download').click().run(timeout=30)
    assert not at.exception and cached.jpeg_bytes and cached.png_bytes is None
    assert any(b.proto.label=='Download full-resolution JPEG' for b in at.get('download_button'))
    next(s for s in at.slider if s.label=='Adjustment strength').set_value(0).run(timeout=30)
    assert not at.get('download_button') and at.session_state['photo_delivery'] is not cached
    next(b for b in at.button if b.label=='Prepare PNG download').click().run(timeout=30)
    assert not at.exception
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(at.session_state['photo_delivery'].png()))),rgb)
