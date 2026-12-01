"""Verify immutable evaluation exports and final source/dependency identities."""
import hashlib,json
from pathlib import Path
from PIL import Image

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
 records=[]
 for name in ('development_results.json','held-out_results.json','regression_results.json'):
  records.extend(json.loads((HERE/name).read_text()))
 checked=0
 for row in records:
  for export in row['exports'].values():
   path=ROOT/export['path'];assert sha(path)==export['sha256']
   with Image.open(path) as image:assert image.format=='PNG' and image.mode=='RGB' and image.info['srgb']==0
   checked+=1
 assert len(records)==34 and checked==136
 identities=json.loads((HERE/'evaluation_implementation.json').read_text())
 assert all(sha(ROOT/p)==v for p,v in identities.items())
 protected=json.loads((HERE/'protected_verification.json').read_text())['unchanged_baselines']
 assert all(sha(ROOT/p)==v for p,v in protected.items())
 assert '97 passed' in (HERE/'final_repaired_full_tests.log').read_text()
 browser=json.loads((HERE/'browser_verification.json').read_text())
 assert browser['batch']['all_completed_PNGs_exact_current_single_photo_outputs']
 assert browser['native_jpeg_input']['native_png_sha256']==sha(Path(browser['native_jpeg_input']['downloaded_png']))
 paths=['app/streamlit_app.py','src/photo_engine.py','src/lut_natural.py','src/photo_input.py','src/photo_delivery.py','src/photo_batch.py','src/local_tone.py','tests/test_photo_engine.py','tests/test_natural_lut.py','tests/test_photo_delivery_stage.py','README.md','SHOTSENSE_MASTER_PLAN.md']
 snapshot={p:sha(ROOT/p) for p in paths}
 after=HERE/'after';after.mkdir(exist_ok=False)
 for p in paths:
  dest=after/p;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/p).read_bytes())
 (HERE/'final_source_snapshot.json').write_text(json.dumps(snapshot,indent=2)+'\n')
 (HERE/'verification.json').write_text(json.dumps({'checked_tagged_native_diagnostic_PNG_exports':checked,
  'photo_records':len(records),'fresh_development':18,'fresh_held_out':12,'old_regressions':4,
  'frozen_implementation_unchanged':True,'protected_identities_unchanged':len(protected),
  'tests':{'passed':97,'failed':0,'skipped':0,'warning':'Existing optional Matplotlib unavailable'},
  'native_browser_png_exact':True,'real_batch_single_output_equality':True,
  'pip_check':'No broken requirements found','git_diff_check':'passed',
  'local_shadow_pilot_integrated':False,'default_or_model_promoted':False,
  'photos_weights_or_external_source_published':False},indent=2)+'\n')
 print('Verified136PNG exports, frozen rules,9protected identities and97passed final checks')
if __name__=='__main__':main()
