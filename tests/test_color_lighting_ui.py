import hashlib
import io
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import streamlit as st
from streamlit.testing.v1 import AppTest

from src.photo_engine import ROOT
from src.color_lighting_candidate import VERSION as COLOR_LIGHTING_VERSION


def test_color_lighting_ui_recomposes_and_exports_without_rerunning_worker(tmp_path,monkeypatch):
    calls={'color':[],'lighting':[]}
    exports={}

    class Upload:
        name='small.png'
        def __init__(self):
            y,x=np.mgrid[:48,:64]
            rgb=np.stack((32+x//8,40+y//5,36+(x+y)//10),axis=-1).clip(0,255).astype(np.uint8)
            self.rgb=rgb
            buffer=io.BytesIO();Image.fromarray(rgb).save(buffer,format='PNG')
            self.data=buffer.getvalue()
        def getvalue(self):return self.data

    upload=Upload();current=[upload]
    popen=subprocess.Popen;download=st.download_button
    def spawn(command,**kwargs):
        if 'src.color_lighting_candidate' in command:calls['lighting'].append(command)
        if 'src.lut_natural' in command and '--automatic-color' in command:calls['color'].append(command)
        return popen(command,**kwargs)
    def capture(label,data,*args,**kwargs):
        exports[label]=data
        return download(label,data,*args,**kwargs)
    monkeypatch.setattr(st,'file_uploader',lambda *args,**kwargs:current[0])
    monkeypatch.setattr(st,'download_button',capture)
    monkeypatch.setattr(subprocess,'Popen',spawn)
    monkeypatch.setattr(Path,'home',lambda:tmp_path/'temporary-home')

    at=AppTest.from_file(str(ROOT/'app/streamlit_app.py'))
    at.session_state['scene_aware_v1']=True
    at.run(timeout=30)
    assert not at.exception and not at.error
    mode=next(s for s in at.selectbox if s.label=='Experimental processing')
    assert mode.value=='Color correction'
    assert len(calls['color'])==1 and not calls['lighting']

    mode.set_value('Color and lighting').run(timeout=30)
    assert not at.exception and not at.error
    assert len(calls['lighting'])==1
    result,pixels=at.session_state['prediction']
    assert result['input_status']=='experimental_color_lighting'
    assert result['processing_version']==COLOR_LIGHTING_VERSION
    assert result['automatic_workflow']['backend']==COLOR_LIGHTING_VERSION
    assert result['tone_plan'] and result['selected_recipe']==COLOR_LIGHTING_VERSION
    assert next(s for s in at.slider if s.label=='Color strength').value==100
    assert next(s for s in at.slider if s.label=='Lighting strength').value==100

    next(s for s in at.slider if s.label=='Color strength').set_value(65).run(timeout=30)
    assert not at.exception and len(calls['lighting'])==1
    next(s for s in at.slider if s.label=='Lighting strength').set_value(35).run(timeout=30)
    assert not at.exception and len(calls['lighting'])==1
    next(s for s in at.slider if s.label=='Adjustment strength').set_value(0).run(timeout=30)
    assert not at.exception and len(calls['lighting'])==1
    result,pixels=at.session_state['prediction']
    assert result['color_strength']==.65 and result['lighting_strength']==.35
    assert result['tone']['strength']==.35
    assert result['adjusted_sha256']==hashlib.sha256(np.ascontiguousarray(pixels['adjusted'])).hexdigest()

    next(b for b in at.button if b.label=='Prepare PNG download').click().run(timeout=30)
    assert len(calls['lighting'])==1
    png=exports['Download full-resolution PNG']
    with Image.open(io.BytesIO(png)) as image:
        np.testing.assert_array_equal(np.asarray(image.convert('RGB')),upload.rgb)
    payload=json.loads(exports['Download adjustment JSON'])
    assert payload['color_strength']==.65 and payload['lighting_strength']==.35
    assert payload['tone']['strength']==.35
    assert payload['export']['strength']==0
    assert payload['export']['output_png_sha256']==hashlib.sha256(png).hexdigest()
    assert payload['adjusted_sha256']==result['adjusted_sha256']
    assert payload['automatic_workflow']['backend']==COLOR_LIGHTING_VERSION

    previous_identity=at.session_state['photo_color_lighting_result'][0]
    changed_plan=json.loads(json.dumps(result['tone_plan']))
    changed_plan['reasons'].append('cache identity regression probe')
    changed_result=dict(result,tone_plan=changed_plan)
    at.session_state.prediction=(changed_result,pixels)
    at.run(timeout=30)
    assert not at.exception and len(calls['lighting'])==1
    next_identity=at.session_state['photo_color_lighting_result'][0]
    assert next_identity!=previous_identity and next_identity[3]!=previous_identity[3]


def test_color_lighting_ui_missing_plan_preserves_source_and_downloads(tmp_path,monkeypatch):
    calls=[];exports={}

    class Upload:
        name='fallback.png'
        def __init__(self):
            self.rgb=np.full((36,52,3),[42,57,68],dtype=np.uint8)
            buffer=io.BytesIO();Image.fromarray(self.rgb).save(buffer,format='PNG')
            self.data=buffer.getvalue()
        def getvalue(self):return self.data

    class FinishedProcess:
        returncode=0
        def __enter__(self):return self
        def __exit__(self,*_):return False
        def communicate(self,timeout=None):return '', ''

    upload=Upload();current=[upload];download=st.download_button
    def spawn(command,**kwargs):
        if 'src.color_lighting_candidate' not in command:
            raise AssertionError('Fallback UI should dispatch only the selected candidate worker')
        calls.append(command)
        source=Path(command[3]);output=Path(command[command.index('--output')+1])
        preview=Path(command[command.index('--preview-source')+1])
        rgb=np.asarray(Image.open(source).convert('RGB'))
        digest=hashlib.sha256(np.ascontiguousarray(rgb)).hexdigest()
        metadata={'schema_version':1,'input_status':'experimental_color_lighting',
            'processing_version':COLOR_LIGHTING_VERSION,'selected_recipe':COLOR_LIGHTING_VERSION,
            'input_format':'PNG','input_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'output_size':[rgb.shape[1],rgb.shape[0]],'original_sha256':digest,
            'color_base_sha256':digest,'adjusted_sha256':digest,'output_sha256':digest,
            'tone_plan':None,'white_balance':{'applied':False,'status':'skipped'},
            'timing':{},'quality_status':'fallback'}
        output.write_text(json.dumps(metadata))
        np.savez_compressed(preview,original=rgb,color_base=rgb,adjusted=rgb)
        return FinishedProcess()
    def capture(label,data,*args,**kwargs):
        exports[label]=data
        return download(label,data,*args,**kwargs)
    monkeypatch.setattr(st,'file_uploader',lambda *args,**kwargs:current[0])
    monkeypatch.setattr(st,'download_button',capture)
    monkeypatch.setattr(subprocess,'Popen',spawn)
    monkeypatch.setattr(Path,'home',lambda:tmp_path/'temporary-home')

    at=AppTest.from_file(str(ROOT/'app/streamlit_app.py'))
    at.session_state['scene_aware_v1']=True
    at.session_state['experimental_processing']='Color and lighting'
    at.run(timeout=30)
    assert not at.exception and not at.error and len(calls)==1
    assert not any(s.label in ('Color strength','Lighting strength') for s in at.slider)
    assert next(s for s in at.slider if s.label=='Adjustment strength').value==100
    assert any('Lighting plan unavailable; showing the original.' in c.value for c in at.caption)
    result,pixels=at.session_state['prediction']
    np.testing.assert_array_equal(pixels['adjusted'],upload.rgb)
    assert result['color_strength']==result['lighting_strength']==0
    next(s for s in at.slider if s.label=='Adjustment strength').set_value(0).run(timeout=30)
    assert not at.exception and len(calls)==1
    next(b for b in at.button if b.label=='Prepare PNG download').click().run(timeout=30)
    png=exports['Download full-resolution PNG']
    with Image.open(io.BytesIO(png)) as image:
        np.testing.assert_array_equal(np.asarray(image.convert('RGB')),upload.rgb)
    payload=json.loads(exports['Download adjustment JSON'])
    assert payload['color_strength']==payload['lighting_strength']==0
    assert payload['export']['output_png_sha256']==hashlib.sha256(png).hexdigest()
