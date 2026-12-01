import hashlib

import numpy as np
from PIL import Image
import pytest

from src import scene_policy, white_balance as wb
from src.lut_natural import process_jpeg
from tests.test_scene_policy import evidence


def test_wb_identity_color_bounds_skin_proxy_luminance_and_headroom():
    rgb = np.random.default_rng(81).integers(0,256,(145,96,3),dtype=np.uint8)
    rgb[0,0]=0;rgb[0,1]=255;rgb[0,2]=[252,15,42];rgb[0,3]=[178,115,82]
    identity = np.zeros((11,3));identity[:3]=np.eye(3)
    current,guards = wb.apply_mapping(rgb,identity)
    np.testing.assert_array_equal(current,rgb)
    cast = identity.copy();cast[-1]=[-.2,.05,.2]
    current,guards = wb.apply_mapping(rgb,cast)
    assert guards['maximum_luma_change_codes']<=.501
    assert guards['maximum_channel_change_codes']<=10.501
    assert guards['new_black_pixel_positions']==guards['new_full_pixel_positions']==0
    assert wb.skin_color_weight(rgb[0,3].astype(np.float32)[None]/255)[0]>.99
    assert np.abs(current[0,3].astype(float)-rgb[0,3]).max()<=6.5
    np.testing.assert_array_equal(current[0,0],rgb[0,0])
    with pytest.raises(ValueError):wb.apply_mapping(rgb,np.full((11,3),np.nan))


def test_neutral_support_rejects_identity_and_spatially_conflicting_lighting():
    neutral = np.full((64,96,3),.5,dtype=np.float32)
    assert wb.neutral_evidence(neutral,neutral)[0]=='no_supported_neutral_improvement'
    source = np.full((64,96,3),[.45,.55,.45],dtype=np.float32)
    corrected = np.full_like(source,.5)
    assert wb.neutral_evidence(source,corrected)[0] is None
    corrected[:32,:48]=[.4,.6,.4]
    assert wb.neutral_evidence(source,corrected)[0]=='spatial_neutral_disagreement'
    colorful = np.full_like(source,[.8,.1,.2])
    assert wb.neutral_evidence(colorful,corrected)[0]=='insufficient_neutral_candidates'


def test_mood_and_scene_failure_skip_wb_before_loading_assets(monkeypatch):
    monkeypatch.setattr(wb,'load_wb_model',lambda:pytest.fail('Mood skip must not infer WB'))
    rgb = np.full((32,48,3),80,dtype=np.uint8)
    for light,reason in (('night','night_or_sunset_retained'),('sunset_sunrise','night_or_sunset_retained')):
        scene=evidence(light);policy=scene_policy.scene_limits(rgb,scene)
        meta,current=wb.correct_white_balance(rgb,scene,policy)
        assert meta['reason']==reason and not meta['applied']
        np.testing.assert_array_equal(current,rgb)
    missing={'status':'unavailable'}
    meta,current=wb.correct_white_balance(rgb,missing,scene_policy.scene_limits(rgb,missing))
    assert meta['reason']=='recognition_unavailable'
    np.testing.assert_array_equal(current,rgb)


def test_supported_model_prediction_is_bounded_and_corrupt_assets_recover(tmp_path,monkeypatch):
    rng=np.random.default_rng(8)
    gray=rng.uniform(.3,.7,(96,128,1))
    source=(np.clip(gray+rng.uniform(-.04,.04,(96,128,3))+[.01,.045,-.035],0,1)*255).astype(np.uint8)
    class Model:
        def run(self,_,feed):
            a=feed['image'];y=np.einsum('nchw,c->nhw',a,wb.LUMA)[:,None]
            return [.3*a+.7*y]
    monkeypatch.setattr(wb,'load_wb_model',lambda:Model())
    scene=evidence('daylight');policy=scene_policy.scene_limits(source,scene)
    meta,current=wb.correct_white_balance(source,scene,policy)
    assert meta['applied'] and meta['guards']['maximum_luma_change_codes']<=.501
    assert current.shape==source.shape and not np.array_equal(current,source)
    assert meta['output_pixels_sha256']==hashlib.sha256(current).hexdigest()
    assert wb.wb_preview(source).shape==(288,384,3)
    monkeypatch.undo()
    wb.load_wb_model.cache_clear();monkeypatch.setattr(wb,'BUNDLE',tmp_path/'absent')
    try:meta,current=wb.correct_white_balance(source,scene,policy)
    finally:wb.load_wb_model.cache_clear()
    assert meta['status']=='fallback' and not meta['applied']
    np.testing.assert_array_equal(current,source)


def test_actual_worker_missing_wb_assets_preserves_scene_v2(tmp_path,monkeypatch):
    jpeg=tmp_path/'image.jpg'
    Image.fromarray(np.random.default_rng(83).integers(30,190,(96,144,3),dtype=np.uint8)).save(jpeg)
    monkeypatch.setattr(scene_policy,'analyze_scene',lambda _:evidence('daylight'))
    _,prior=process_jpeg(jpeg,scene_aware=True)
    wb.load_wb_model.cache_clear();monkeypatch.setattr(wb,'BUNDLE',tmp_path/'absent')
    try:meta,current=process_jpeg(jpeg,scene_aware=True,white_balance=True)
    finally:wb.load_wb_model.cache_clear()
    assert meta['processing_version']==wb.PIPELINE_VERSION and meta['white_balance']['status']=='fallback'
    for name in current:np.testing.assert_array_equal(current[name],prior[name])
    with pytest.raises(ValueError):process_jpeg(jpeg,white_balance=True)
