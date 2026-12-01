import io
import hashlib
import numpy as np
from PIL import Image
import pytest
from src import automatic_color as ac
from src.photo_engine import render_photo
from src.scene_policy import LIGHTING,SUBJECTS

def scene(light='daylight',subject='people'):
    view={'lighting':{k:.1 if k==light else 0. for k in LIGHTING},'subject':{k:.1 if k==subject else 0. for k in SUBJECTS}}
    return {'status':'available','views':{'full_frame':view,'center_crop':view}}

def photo():
    return np.random.default_rng(31).integers(20,230,(48,64,3),dtype=np.uint8)

class Model:
    def get_inputs(self):return [type('Input',(),{'name':'image'})()]
    def run(self,_,feed):
        a=feed['image'].copy();a[:,0]+=.1;a[:,2]-=.1
        return [a]

class LowCodeModel:
    def get_inputs(self):return [type('Input',(),{'name':'image'})()]
    def run(self,_,feed):
        a=feed['image']
        y=.2126*a[:,0:1]+.7152*a[:,1:2]+.0722*a[:,2:3]
        return [np.repeat(y,3,axis=1)]

def test_native_chroma_bounds_luminance_and_export(monkeypatch,tmp_path):
    monkeypatch.setattr(ac,'load_wb_model',lambda:Model())
    monkeypatch.setattr(ac,'analyze_scene',lambda _:scene())
    rgb=photo();meta,base,out=ac.correct(rgb,return_base=True)
    assert meta['wb']=='deepwb_chroma_65pct'
    assert abs((base.astype(float)-rgb)@ac.LUMA).max()<=.501
    assert abs(base.astype(float)-rgb).max()<=31
    assert not np.any((base==255)&(rgb<255))
    path=tmp_path/'input.png';Image.fromarray(rgb).save(path)
    result,pixels=ac.process_photo(path)
    assert result['processing_version']==ac.VERSION
    assert result['selected_recipe']==ac.VERSION
    np.testing.assert_array_equal(pixels['adjusted'],out)
    _,zero,_=render_photo(pixels,0)
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(zero))),rgb)
    _,full,_=render_photo(pixels,1)
    np.testing.assert_array_equal(np.asarray(Image.open(io.BytesIO(full))),out)

@pytest.mark.parametrize('light',['sunset_sunrise','night'])
def test_mood_never_invokes_wb(light,monkeypatch):
    monkeypatch.setattr(ac,'load_wb_model',lambda:pytest.fail('mood should bypass model'))
    rgb=photo();meta,base,_=ac.correct(rgb,scene(light),True)
    assert meta['wb']=='preserved'
    np.testing.assert_array_equal(base,rgb)

def test_unavailable_and_corrupt_prediction_retain_source(monkeypatch):
    rgb=photo()
    meta,out=ac.correct(rgb,{'status':'unavailable'})
    assert meta['wb']=='fallback';np.testing.assert_array_equal(out,rgb)
    assert meta['version']==ac.VERSION=='automatic-color-v2.1'
    assert meta['wb_quantization_restored_pixel_positions']==0
    assert meta['final_new_black_pixel_positions']==meta['final_new_full_pixel_positions']==0
    class Bad(Model):
        def run(self,*args):return [np.full((1,3,384,384),np.nan,dtype=np.float32)]
    monkeypatch.setattr(ac,'load_wb_model',lambda:Bad())
    meta,out=ac.correct(rgb,scene())
    assert meta['wb']=='fallback';np.testing.assert_array_equal(out,rgb)
    with pytest.raises(ValueError):ac.correct(rgb.astype(float))

def test_missing_wb_model_retains_source_with_compatible_guards(monkeypatch):
    monkeypatch.setattr(ac,'load_wb_model',lambda:(_ for _ in ()).throw(FileNotFoundError('model unavailable')))
    rgb=photo()
    meta,base,out=ac.correct(rgb,scene(),True)
    assert meta['wb']=='fallback'
    assert meta['version']==ac.VERSION
    np.testing.assert_array_equal(base,rgb)
    np.testing.assert_array_equal(out,rgb)
    assert meta['final_new_black_pixel_positions']==meta['final_new_full_pixel_positions']==0

def test_monochrome_and_gray_mapping_preserve_chroma(monkeypatch):
    monkeypatch.setattr(ac,'load_wb_model',lambda:pytest.fail('gray should bypass model'))
    gray=np.repeat(photo()[...,:1],3,axis=-1)
    meta,base,out=ac.correct(gray,scene(),True)
    np.testing.assert_array_equal(base,gray)
    assert np.all(out[...,0]==out[...,1]) and np.all(out[...,1]==out[...,2])

def test_low_code_wb_quantization_restores_only_new_black_positions(monkeypatch):
    monkeypatch.setattr(ac,'load_wb_model',lambda:LowCodeModel())
    monkeypatch.setattr(ac,'analyze_scene',lambda _:scene())
    rgb=photo()
    rgb[:8,:8]=[1,0,0]
    rgb[8:12,:4]=[2,1,0]
    rgb[8:12,4:8]=[0,0,0]
    rgb[12,0]=[120,80,40]
    rgb[12,1]=[254,254,254]
    rgb[12,2]=[255,255,255]
    meta,base,out=ac.correct(rgb,return_base=True)
    assert meta['wb']=='deepwb_chroma_65pct'
    # This model maps [1,0,0] below half a code in every channel before
    # uint8 rounding; the entire 8x8 patch is restored to its exact source.
    np.testing.assert_array_equal(base[:8,:8],rgb[:8,:8])
    assert meta['wb_quantization_restored_pixel_positions']>=64
    assert np.all(base[8:12,:8][~np.all(rgb[8:12,:8]==0,axis=-1)].any(axis=-1))
    assert not np.any(np.all(base==0,axis=-1)&~np.all(rgb==0,axis=-1))
    assert not np.any(np.any(base[12,1:2]==255,axis=-1))
    assert meta['final_new_black_pixel_positions']==meta['final_new_full_pixel_positions']==0
    # This unrelated midtone retains the pre-fix mapping result exactly.
    np.testing.assert_array_equal(base[12,0],[98,84,70])
    assert np.array_equal(base[12,2],rgb[12,2])
    assert np.all(out>=base)

def test_final_chain_guard_falls_back_to_exact_source(monkeypatch):
    monkeypatch.setattr(ac,'load_wb_model',lambda:Model())
    monkeypatch.setattr(ac,'analyze_scene',lambda _:scene())
    def broken_shadow(base,strength):
        return {'version':'test','strength':strength},np.zeros_like(base)
    monkeypatch.setattr(ac,'apply_shadow_lift',broken_shadow)
    rgb=photo()
    meta,base,out=ac.correct(rgb,return_base=True)
    assert meta['wb']=='fallback'
    assert 'Final automatic-color endpoint guard failed' in meta['reason']
    np.testing.assert_array_equal(base,rgb)
    np.testing.assert_array_equal(out,rgb)
    assert meta['final_new_black_pixel_positions']==meta['final_new_full_pixel_positions']==0

@pytest.mark.parametrize('identity_shadow_fails',[False,True])
def test_process_photo_model_fallback_keeps_shadow_controls_usable(monkeypatch,tmp_path,identity_shadow_fails):
    monkeypatch.setattr(ac,'analyze_scene',lambda _:scene())
    calls=[]
    def missing_model():
        calls.append('model')
        raise FileNotFoundError('model unavailable')
    monkeypatch.setattr(ac,'load_wb_model',missing_model)
    native_shadow=ac.apply_shadow_lift
    if identity_shadow_fails:
        monkeypatch.setattr(ac,'apply_shadow_lift',lambda *_:(_ for _ in ()).throw(RuntimeError('shadow unavailable')))
    rgb=photo();path=tmp_path/'fallback.png';Image.fromarray(rgb).save(path)
    result,pixels=ac.process_photo(path)
    assert calls==['model']
    np.testing.assert_array_equal(pixels['natural_base'],rgb)
    np.testing.assert_array_equal(pixels['adjusted'],rgb)
    shadows=result['shadow_adjustment']
    assert shadows['version']=='natural-shadow-curve-v1'
    assert shadows['strength']==shadows['selection']['suggested_strength']==0
    assert shadows['size']==[rgb.shape[1],rgb.shape[0]]
    assert shadows['row_chunk']==128 and shadows['seconds']>=0
    assert shadows['new_black_pixel_fraction']==shadows['new_full_channel_fraction']==0
    source_hash=hashlib.sha256(np.ascontiguousarray(pixels['natural_base'])).hexdigest()
    assert shadows['input_pixels_sha256']==shadows['output_pixels_sha256']==source_hash
    # The UI's changed-slider path uses the saved input hash then processes
    # the fixed natural base at the chosen nonzero strength.
    tuned_meta,tuned=native_shadow(pixels['natural_base'],.25)
    assert tuned_meta['input_pixels_sha256']==source_hash
    assert tuned_meta['strength']==.25 and tuned.shape==rgb.shape

def test_zero_strength_is_exact_identity(monkeypatch):
    monkeypatch.setattr(ac,'load_wb_model',lambda:pytest.fail('gray should bypass model'))
    rgb=np.zeros((32,40,3),dtype=np.uint8)
    meta,base,out=ac.correct(rgb,scene(),True)
    assert meta['shadow_strength']==0
    np.testing.assert_array_equal(base,rgb)
    np.testing.assert_array_equal(out,rgb)
