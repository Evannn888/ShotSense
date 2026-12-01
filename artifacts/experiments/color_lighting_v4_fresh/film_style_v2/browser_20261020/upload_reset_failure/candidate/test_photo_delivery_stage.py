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
    at=AppTest.from_file('artifacts/experiments/color_lighting_v4_fresh/film_style_v2/browser_20261020/upload_reset_failure/candidate/streamlit_app.py').run(timeout=30)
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


def test_automatic_film_style_is_separate_cached_and_recomposed_from_source():
    from streamlit.testing.v1 import AppTest
    from src.film_style import VERSION as STYLE_VERSION, analyze_style, compose

    source=np.empty((43,61,3),dtype=np.uint8)
    source[:]=[73,101,137]
    technical=source.copy();technical[...,0]=np.minimum(255,technical[...,0]+17)
    result={'input_status':'automatic','input_format':'JPEG','input_name':'fixture.jpg',
            'input_sha256':'fixture-bytes','selected_recipe':'auto',
            'processing_version':'fixture-tech-v1',
            'automatic_workflow':{'version':'automatic-photo-ui-v1','backend':'fixture-tech-v1'},
            'natural_color':{'version':'old-natural'},
            'shadow_adjustment':{'version':'old-shadow'},
            'tone':{'version':'old-tone'},'tone_plan':{'version':'old-tone-plan'},
            'source_relative_guards':{'old_guard':1},'color_strength':0.7,
            'lighting_strength':0.4,
            'version':'old-candidate-v1','semantics':'old technical semantics',
            'output_semantics':'old technical output contract','composition':'old technical composition',
            'scene_analysis':{'old_scene':'metadata'},'scene_policy':{'old_policy':'metadata'},
            'timing':{'local_worker_seconds':0}}
    at=AppTest.from_file('artifacts/experiments/color_lighting_v4_fresh/film_style_v2/browser_20261020/upload_reset_failure/candidate/streamlit_app.py').run(timeout=30)
    at.session_state['prediction']=(result,{'original':source,'adjusted':technical})
    at.run(timeout=30)
    assert not at.exception
    assert [(widget.label,widget.value) for widget in at.selectbox]==[('Choose a look','Natural')]
    natural_delivery=at.session_state['photo_delivery']

    at.selectbox[0].set_value('Warm Film').run(timeout=30)
    assert not at.exception
    assert [(widget.label,widget.value) for widget in at.slider[-2:]]==[
        ('Technical correction strength',0),('Style strength',70)]
    assert at.session_state['photo_delivery'] is not natural_delivery
    plan=analyze_style(source,'warm_film',technical_base=technical,
                       technical_version='fixture-tech-v1')
    default_meta,default_expected=compose(source,plan,technical_base=technical,
                                         technical_version='fixture-tech-v1',
                                         technical_strength=0,style_strength=0.7)
    np.testing.assert_array_equal(at.session_state['photo_delivery'].pixels,default_expected)
    default_png=np.asarray(Image.open(io.BytesIO(at.session_state['photo_delivery'].png())).convert('RGB'))
    np.testing.assert_array_equal(default_png,default_expected)
    exported_result=at.session_state['photo_film_style_result'][3]
    assert exported_result['processing_version']==STYLE_VERSION
    assert exported_result['version']==STYLE_VERSION
    assert exported_result['input_status']=='experimental_film_style'
    assert exported_result['selected_recipe']=='warm_film'
    assert exported_result['output_sha256']==default_meta['output_sha256']
    assert exported_result['adjusted_sha256']==default_meta['output_sha256']
    assert exported_result['film_style']['preset']=='warm_film'
    assert exported_result['film_style']['style_strength']==0.7
    assert exported_result['film_style']['technical_strength']==0
    assert exported_result['technical_endpoint']['processing_version']=='fixture-tech-v1'
    assert exported_result['technical_endpoint']['effective_strength']==0
    assert exported_result['technical_endpoint']['natural_color']['version']=='old-natural'
    assert exported_result['technical_endpoint']['tone_plan']['version']=='old-tone-plan'
    assert exported_result['technical_endpoint']['color_strength']==0.7
    assert exported_result['technical_endpoint']['version']=='old-candidate-v1'
    assert exported_result['technical_endpoint']['semantics']=='old technical semantics'
    assert exported_result['technical_endpoint']['output_semantics']=='old technical output contract'
    assert exported_result['technical_endpoint']['composition']=='old technical composition'
    assert exported_result['technical_endpoint']['scene_analysis']=={'old_scene':'metadata'}
    assert exported_result['technical_endpoint']['scene_policy']=={'old_policy':'metadata'}
    assert 'natural_color' not in exported_result and 'tone_plan' not in exported_result
    assert exported_result['semantics']==default_meta['semantics']
    assert exported_result['composition']==default_meta['composition']
    assert exported_result['technical_endpoint']['effective_white_balance_applied'] is False
    assert 'white_balance' not in exported_result

    # The full-strength option remains available and matches an independent 100% compose.
    at.slider[-1].set_value(100).run(timeout=30)
    expected_meta,expected=compose(source,plan,technical_base=technical,
                                   technical_version='fixture-tech-v1',
                                   technical_strength=0,style_strength=1)
    np.testing.assert_array_equal(at.session_state['photo_delivery'].pixels,expected)
    full_result=at.session_state['photo_film_style_result'][3]
    assert full_result['film_style']['style_strength']==1
    assert full_result['output_sha256']==expected_meta['output_sha256']
    np.testing.assert_array_equal(
        np.asarray(Image.open(io.BytesIO(at.session_state['photo_delivery'].png())).convert('RGB')),
        expected)

    at.selectbox[0].set_value('Clean Film').run(timeout=30)
    at.selectbox[0].set_value('Warm Film').run(timeout=30)
    np.testing.assert_array_equal(at.session_state['photo_delivery'].pixels,expected)

    at.slider[-1].set_value(0).run(timeout=30)
    np.testing.assert_array_equal(at.session_state['photo_delivery'].pixels,source)
    at.slider[-2].set_value(50).run(timeout=30)
    base=np.floor(source.astype(np.float32)+.5*(technical.astype(np.float32)-source.astype(np.float32))+.5).astype(np.uint8)
    np.testing.assert_array_equal(at.session_state['photo_delivery'].pixels,base)
    at.slider[-2].set_value(0).run(timeout=30)
    np.testing.assert_array_equal(at.session_state['photo_delivery'].pixels,source)

    # AppTest does not expose file_uploader. Simulate its on_change callback sequence
    # through the same clear_prediction workflow callback, then advance the dedicated
    # upload generation as photo_upload_changed does.
    at.slider[-1].set_value(100).run(timeout=30)
    at.slider[-2].set_value(25).run(timeout=30)
    source_hash=hashlib.sha256(np.ascontiguousarray(source)).hexdigest()
    old_a_identity=hashlib.sha256(f"0:{result['input_sha256']}:{source_hash}".encode()).hexdigest()[:20]
    old_a_style_key=f'photo_film_style_strength_{old_a_identity}'
    old_a_technical_key=f'photo_film_technical_strength_{old_a_identity}'
    stale_a_values=(at.session_state[old_a_style_key],at.session_state[old_a_technical_key])
    assert stale_a_values==(100,25)

    at.radio[0].set_value('Manual exposure').run(timeout=30)
    at.radio[0].set_value('Automatic (recommended)').run(timeout=30)
    # This is the file-uploader callback's generation bump for a same-name file
    # with different bytes; stale state from A is restored to model frontend replay.
    at.session_state['photo_upload_generation']=1
    changed=source.copy();changed[...,2]=155
    changed_result=dict(result,input_sha256='new-upload-fixture-bytes',input_name='fixture.jpg')
    at.session_state['prediction']=(changed_result,{'original':changed,'adjusted':technical.copy()})
    at.session_state[old_a_style_key]=stale_a_values[0]
    at.session_state[old_a_technical_key]=stale_a_values[1]
    at.run(timeout=30)
    assert not at.exception
    at.selectbox[0].set_value('Warm Film').run(timeout=30)
    assert not at.exception
    assert at.session_state['photo_film_style_result'][0][1] != hashlib.sha256(source).hexdigest()
    assert at.session_state['photo_film_style_result'][0][5]==STYLE_VERSION
    assert [(widget.label,widget.value) for widget in at.slider[-2:]]==[
        ('Technical correction strength',0),('Style strength',70)]
    changed_plan=analyze_style(changed,'warm_film',technical_base=technical,
                               technical_version='fixture-tech-v1')
    changed_meta,changed_expected=compose(changed,changed_plan,technical_base=technical,
                                           technical_version='fixture-tech-v1',
                                           technical_strength=0,style_strength=.7)
    np.testing.assert_array_equal(at.session_state['photo_delivery'].pixels,changed_expected)

    # A -> B -> A, including the original exact bytes again, is a fresh upload too.
    at.slider[-1].set_value(100).run(timeout=30)
    at.slider[-2].set_value(25).run(timeout=30)
    changed_hash=hashlib.sha256(np.ascontiguousarray(changed)).hexdigest()
    old_b_identity=hashlib.sha256(
        f"1:{changed_result['input_sha256']}:{changed_hash}".encode()).hexdigest()[:20]
    old_b_style_key=f'photo_film_style_strength_{old_b_identity}'
    old_b_technical_key=f'photo_film_technical_strength_{old_b_identity}'
    stale_b_values=(at.session_state[old_b_style_key],at.session_state[old_b_technical_key])
    assert stale_b_values==(100,25)
    at.radio[0].set_value('Manual exposure').run(timeout=30)
    assert not at.exception
    at.radio[0].set_value('Automatic (recommended)').run(timeout=30)
    at.session_state['photo_upload_generation']=2
    at.session_state['prediction']=(result,{'original':source,'adjusted':technical.copy()})
    # A stale browser value keyed for the previous upload must not target the new widget IDs.
    at.session_state[old_a_style_key]=stale_a_values[0]
    at.session_state[old_a_technical_key]=stale_a_values[1]
    at.session_state[old_b_style_key]=stale_b_values[0]
    at.session_state[old_b_technical_key]=stale_b_values[1]
    at.run(timeout=30)
    assert not at.exception
    at.selectbox[0].set_value('Warm Film').run(timeout=30)
    assert not at.exception
    assert [(widget.label,widget.value) for widget in at.slider[-2:]]==[
        ('Technical correction strength',0),('Style strength',70)]
    assert at.session_state['photo_film_style_result'][3]['film_style']['style_strength']==.7


def test_automatic_film_style_ui_leaves_dng_natural_and_batch_route_separate():
    from streamlit.testing.v1 import AppTest
    rgb=np.full((19,31,3),[70,82,94],dtype=np.uint8)
    result={'input_status':'automatic','input_format':'DNG','input_name':'fixture.dng',
            'input_sha256':'raw-fixture','selected_recipe':'auto',
            'automatic_workflow':{'version':'automatic-photo-ui-v1','backend':'fixture-raw'},
            'timing':{'local_worker_seconds':0}}
    at=AppTest.from_file('artifacts/experiments/color_lighting_v4_fresh/film_style_v2/browser_20261020/upload_reset_failure/candidate/streamlit_app.py').run(timeout=30)
    at.session_state['prediction']=(result,{'original':rgb,'adjusted':rgb+4})
    at.run(timeout=30)
    assert not at.exception
    assert [(widget.label,widget.value) for widget in at.selectbox]==[('Choose a look','Natural')]
    assert at.selectbox[0].disabled
    assert 'photo_film_style_result' not in at.session_state
    np.testing.assert_array_equal(at.session_state['photo_delivery'].pixels,rgb+4)
