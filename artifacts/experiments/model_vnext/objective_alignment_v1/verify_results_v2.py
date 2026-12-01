"""Independent post-run arithmetic and artifact verification; no image I/O."""
from pathlib import Path
import hashlib
import json
import numpy as np
import torch

BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[3]

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(name,value):
    with (BASE/name).open('x') as f: json.dump(value,f,indent=2,allow_nan=False); f.write('\n')

frozen=json.loads((BASE/'freeze.json').read_text())
assert all(sha(ROOT/name)==value for name,value in frozen['files'].items())
reference=ROOT/'artifacts/experiments/model_vnext/control-seed42'
splits=json.loads((reference/'split_manifest.json').read_text())['splits']
with np.load(ROOT/'data/processed/metadata.npz',allow_pickle=False) as m:
    lookup={v:i for i,v in enumerate(m['ids'].tolist())}
    tr=np.array([lookup[v] for v in splits['train']]); va=np.array([lookup[v] for v in splits['val']])
    x=m['X']; mean=x[tr].mean(0); scale=x[tr].std(0); scale[scale==0]=1
    low=np.array([-4,-50,-100,2000,-150,0],dtype=np.float64)
    spans=np.array([8,150,200,48000,300,100],dtype=np.float64)
    targets=(2*(m['Y'][va].astype(np.float64)-low)/spans-1).astype(np.float32)
    physical=((x[va]-mean)/scale).astype(np.float32)
with np.load(reference/'semantic_features.npz',allow_pickle=False) as m:
    semantic=m['features'][va].copy()
z=np.column_stack((semantic,physical)).astype(np.float32)
report=json.loads((BASE/'report.json').read_text())
checks=[]; controls=[]; candidates=[]
for seed in (42,43,44):
    initial=[]; histories=[]
    for arm,collection in (('control',controls),('candidate',candidates)):
        folder=BASE/f'{arm}-seed{seed}'
        local_freeze=json.loads((folder/'frozen_run.json').read_text())
        assert all(sha(folder/name)==value for name,value in local_freeze['files'].items())
        with np.load(folder/'validation_predictions.npz',allow_pickle=False) as p:
            assert p['ids'].tolist()==splits['val']; pred=p['prediction'].copy(); groups=p['groups'].copy()
        loaded=torch.load(folder/'best.pt',map_location='cpu',weights_only=True)
        assert np.array_equal(loaded['physical_mean'].numpy(),mean)
        assert np.array_equal(loaded['physical_scale'].numpy(),scale)
        state=loaded['head_state_dict']; value=z
        for index in (0,2,4):
            value=value@state[f'{index}.weight'].numpy().T+state[f'{index}.bias'].numpy()
            value=np.maximum(value,0) if index<4 else np.tanh(value)
        numpy_difference=float(np.max(np.abs(value-pred)))
        assert numpy_difference<=1e-6,numpy_difference
        error=pred.astype(np.float64)-targets.astype(np.float64)
        p2=float(np.abs(error[:,[0,5]]).mean()/2)
        maes=(np.abs(error)*spans/2).mean(0)
        metrics=json.loads((folder/'evaluation.json').read_text())
        assert abs(p2-metrics['validation']['p2'])<=1e-12
        assert np.max(np.abs(maes-np.array(metrics['validation']['mae'])))<=1e-9
        initial.append(metrics['initial_state_sha256'])
        histories.append(json.loads((folder/'history.json').read_text()))
        collection.append(pred)
        checks.append({'run':folder.name,'numpy_vs_saved_max_normalized_difference':numpy_difference,
                       'metric_max_difference':float(np.max(np.abs(maes-np.array(metrics['validation']['mae'])))),
                       'artifact_hashes_match':True,'head_parameters':sum(v.numel() for v in state.values())})
    assert initial[0]==initial[1]
    assert all(a['batch_order_sha256']==b['batch_order_sha256'] for a,b in zip(*histories))
# Independently recompute the bootstrap in float64, with paired group sampling.
ca=np.mean([np.abs(p.astype(np.float64)[:,[0,5]]-targets.astype(np.float64)[:,[0,5]]).mean(1)/2 for p in controls],0)
cb=np.mean([np.abs(p.astype(np.float64)[:,[0,5]]-targets.astype(np.float64)[:,[0,5]]).mean(1)/2 for p in candidates],0)
members=[np.where(groups==name)[0] for name in sorted(set(groups.tolist()))]
sums=np.array([[ca[i].sum(),cb[i].sum()] for i in members]); counts=np.array([len(i) for i in members])
sample=np.random.default_rng(20261002).integers(0,len(members),(10000,len(members)))
scores=sums[sample].sum(1)/counts[sample].sum(1)[:,None]
interval=np.quantile(1-scores[:,1]/scores[:,0],[.025,.975])
# Match the frozen training implementation exactly in its recorded float32 arithmetic.
f32a=np.mean([np.abs(p[:,[0,5]]-targets[:,[0,5]]).mean(1)/2 for p in controls],axis=0)
f32b=np.mean([np.abs(p[:,[0,5]]-targets[:,[0,5]]).mean(1)/2 for p in candidates],axis=0)
f32sums=np.array([[f32a[i].sum(),f32b[i].sum()] for i in members])
f32scores=f32sums[sample].sum(1)/counts[sample].sum(1)[:,None]
f32interval=np.quantile(1-f32scores[:,1]/f32scores[:,0],[.025,.975])
assert np.array_equal(f32interval,np.array(report['bootstrap']['relative_improvement_95_percent_interval']))
assert interval[0]<0<interval[1] and f32interval[0]<0<f32interval[1]
completion=json.loads((BASE/'completion_freeze.json').read_text())
completion_differences=[name for name,value in completion['files'].items() if sha(BASE/name)!=value]
# The stdout file was still open when completion_freeze was calculated; preserve, disclose, finalize now.
assert completion_differences==['training.log'],completion_differences
summary={'status':'passed','initial_input_and_source_hashes_match':True,'per_run':checks,
         'matched_initial_heads_and_batch_orders':True,'independent_float64_bootstrap_interval':interval.tolist(),
         'float32_bootstrap_replay_exact':True,
         'float64_bootstrap_max_absolute_difference':float(np.max(np.abs(interval-report['bootstrap']['relative_improvement_95_percent_interval']))),
         'test_pixels_accessed':False,'test_predictions_computed':False,
         'initial_completion_manifest_differences':completion_differences,
         'initial_verification_failure':'verify_results.py required float64 interval agreement <=1e-7; actual 3.60891e-7 reflects float32 per-photo arithmetic in the frozen implementation. Preserved original verifier and verification.log; v2 exactly replays float32 and independently reports float64. No training or gates changed.',
         'difference_explanation':'training.log was hashed while stdout was open; final summary print appended afterward. All model/config/prediction/source hashes match. Final artifact manifest is created after process exit.',
         'thread_accounting':'Training explicitly sets Torch intraop threads=2; no GPU used. NumPy/BLAS thread count for the separate physical-linear context baseline was not explicitly constrained or measured.'}
dump('post_run_verification.json',summary)
print(json.dumps(summary,indent=2))
