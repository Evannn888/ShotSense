"""Isolated frozen-feature RAW objective experiment; never reads image pixels."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torchvision
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
from src.model import ShotSenseModel
from src.parameters import PARAMS, PARAM_MIN, PARAM_MAX

HERE = Path(__file__).resolve().parent
REF = ROOT / 'artifacts/experiments/model_vnext/control-seed42'
META = ROOT / 'data/processed/metadata.npz'
GROUPS = ROOT / 'data/processed/model_vnext/groups.json'
SPLIT = ROOT / 'data/processed/model_vnext/splits.json'
PRIMARY = (0, 5)
AUXILIARY = (1, 2, 3, 4)
SETTINGS = dict(epochs=120, patience=20, batch_size=128, learning_rate=.001,
                weight_decay=.01, beta=.1, min_delta=1e-6, threads=2,
                split_seed=42, device='cpu', checkpoint_selection='validation_p2')
INPUTS = [META, REF/'semantic_features.npz', REF/'config.json', REF/'frozen_run.json',
          REF/'split_manifest.json', GROUPS, SPLIT]
SOURCES = [HERE/'PROTOCOL.md', Path(__file__), HERE/'test_objective.py',
           ROOT/'src/model.py', ROOT/'src/parameters.py', ROOT/'src/train.py']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def stamp(): return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False); f.write('\n')


def save_state(path, value):
    with Path(path).open('xb') as f: torch.save(value, f)


def install_access_guard():
    """Reject image/network access and writes outside this isolated experiment."""
    image_ext = {'.dng', '.jpg', '.jpeg', '.png', '.tif', '.tiff', '.webp', '.raw', '.nef', '.cr2', '.arw'}
    def guard(event, args):
        if event in ('socket.connect', 'socket.getaddrinfo'):
            raise RuntimeError('Network forbidden in objective alignment experiment')
        if event == 'open' and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).absolute()
            if path.suffix.lower() in image_ext and path.is_relative_to(ROOT):
                raise RuntimeError('Image pixels forbidden: ' + str(path))
            mode, flags = args[1], args[2]
            writing = (isinstance(mode, str) and any(c in mode for c in 'wax+')) or (isinstance(flags, int) and flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
            if writing and not path.is_relative_to(HERE):
                raise RuntimeError('Write outside isolated experiment forbidden: ' + str(path))
    sys.addaudithook(guard)
    return guard


def normalize(y): return (2 * (y.astype(np.float64) - PARAM_MIN) / (PARAM_MAX - PARAM_MIN) - 1).astype(np.float32)


def partition_arrays(ids, x, y, semantic, splits, groups):
    ids = ids.tolist(); lookup = {name: i for i, name in enumerate(ids)}
    flattened = [n for key in ('train', 'val', 'test') for n in splits[key]]
    if len(lookup) != len(ids) or len(set(flattened)) != len(ids) or set(flattened) != set(ids):
        raise ValueError('Invalid or overlapping photo partitions')
    group_sets = {k: {groups[n] for n in names} for k, names in splits.items()}
    if any(group_sets[a] & group_sets[b] for a, b in (('train','val'),('train','test'),('val','test'))):
        raise ValueError('Related group crosses partitions')
    selected = {k: np.array([lookup[n] for n in splits[k]]) for k in ('train','val')}
    mean = x[selected['train']].mean(axis=0)
    scale = x[selected['train']].std(axis=0); scale[scale == 0] = 1
    data = {}
    for name, indices in selected.items():
        phys = ((x[indices] - mean) / scale).astype(np.float32)
        data[name] = {'ids': np.array([ids[i] for i in indices]),
                      'z': torch.from_numpy(np.column_stack((semantic[indices], phys)).astype(np.float32)),
                      'target': torch.from_numpy(normalize(y[indices])),
                      'groups': np.array([groups[ids[i]] for i in indices])}
    return data, mean, scale


def load_inputs():
    config = json.loads((REF/'config.json').read_text())
    frozen = json.loads((REF/'frozen_run.json').read_text())
    for name in ('config.json', 'split_manifest.json'):
        if sha(REF/name) != frozen['files'][name]: raise ValueError('Reference changed: '+name)
    if sha(META) != config['metadata_sha256'] or sha(GROUPS) != config['groups_sha256']:
        raise ValueError('Original metadata/groups differ from frozen control')
    split = json.loads((REF/'split_manifest.json').read_text())
    if (REF/'split_manifest.json').read_bytes() != SPLIT.read_bytes():
        raise ValueError('Original and control split differ')
    with np.load(META, allow_pickle=False) as values:
        ids, x, y = [values[k].copy() for k in ('ids','X','Y')]
        if values['config_hash'].item() != config['config_hash']: raise ValueError('Metadata version mismatch')
    with np.load(REF/'semantic_features.npz', allow_pickle=False) as values:
        if not np.array_equal(values['ids'], ids): raise ValueError('Embedding ID ordering mismatch')
        semantic = values['features'].copy()
        fingerprint = values['fingerprint'].item()
    if hashlib.sha256(semantic.tobytes()).hexdigest() != config['semantic_features_sha256']:
        raise ValueError('Frozen semantic values mismatch')
    if semantic.shape != (len(ids),1280) or semantic.dtype != np.float32:
        raise ValueError('Unsupported frozen semantic shape/type')
    if x.shape != (len(ids),132) or x.dtype != np.float32 or y.shape != (len(ids),6) or y.dtype != np.float32:
        raise ValueError('Unsupported metadata shape/type')
    data, mean, scale = partition_arrays(ids,x,y,semantic,split['splits'],json.loads(GROUPS.read_text()))
    for part in data.values():
        if not torch.isfinite(part['z']).all() or not torch.isfinite(part['target']).all() or part['target'].abs().max() > 1:
            raise ValueError('Invalid selected training/validation values')
    return data, mean, scale, {'counts': {k: len(v) for k,v in split['splits'].items()},
                              'semantic_cache_fingerprint':fingerprint,
                              'selected_ids_sha256':{k:hashlib.sha256('\n'.join(v['ids']).encode()).hexdigest() for k,v in data.items()},
                              'mean_sha256':hashlib.sha256(mean.tobytes()).hexdigest(),
                              'scale_sha256':hashlib.sha256(scale.tobytes()).hexdigest()}


def objective(prediction, target, auxiliary_weight):
    fields = F.smooth_l1_loss(prediction, target, beta=.1, reduction='none')
    lp, la = fields[:,PRIMARY].mean(), fields[:,AUXILIARY].mean()
    return lp + auxiliary_weight * la, lp, la


def metrics(pred, target):
    pred, target = np.asarray(pred,dtype=np.float64), np.asarray(target,dtype=np.float64)
    error = pred-target; raw_error = error*(PARAM_MAX-PARAM_MIN)/2
    return {'p2':float(np.abs(error[:,PRIMARY]).mean()/2),
            'macro_normalized_mae':float(np.abs(error).mean()),
            'normalized_mae':np.abs(error).mean(axis=0).tolist(),
            'mae':np.abs(raw_error).mean(axis=0).tolist(),
            'rmse':np.sqrt((raw_error**2).mean(axis=0)).tolist()}


def init_head(seed, mean, scale, target):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    # Constructor preserves old backbone/head RNG consumption without weights I/O or inference.
    model = ShotSenseModel(mean, scale, pretrained=False)
    head = model.head; del model
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    with torch.no_grad(): head[-2].bias.copy_(torch.atanh(target.mean(dim=0).clamp(-.99,.99)))
    return head


def state_digest(state):
    h=hashlib.sha256()
    for name, value in state.items(): h.update(name.encode()); h.update(value.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def epoch_order(seed, n, epochs):
    generator=torch.Generator().manual_seed(seed)
    for _ in range(epochs): yield torch.randperm(n,generator=generator)


def fit(seed, weight, data, mean, scale, directory, freeze_hash):
    directory.mkdir(exist_ok=False)
    started=time.perf_counter()
    config=dict(SETTINGS, seed=seed, auxiliary_weight=weight, primary_weight=1.,
                input_freeze_sha256=freeze_hash, architecture='1412->512->128->6,Tanh; frozen semantic features',
                parameter_order=list(PARAMS), loss='mean SmoothL1 primary + auxiliary_weight * mean SmoothL1 auxiliary',
                primary_indices=list(PRIMARY), auxiliary_indices=list(AUXILIARY), test_predictions=False)
    write_json(directory/'config.json',config)
    status={'started_utc':stamp(),'status':'running'}
    try:
        head=init_head(seed,mean,scale,data['train']['target']); head.train()
        initial=copy.deepcopy(head.state_dict()); initial_digest=state_digest(initial)
        save_state(directory/'initial.pt',initial)
        optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=.01)
        best_score=float('inf'); best=None; history=[]; stale=0; best_epoch=None
        for epoch, order in enumerate(epoch_order(seed,len(data['train']['ids']),120),1):
            losses=[]; prim=[]; aux=[]
            for batch in order.split(128):
                optimizer.zero_grad(set_to_none=True)
                pred=head(data['train']['z'][batch])
                loss,lp,la=objective(pred,data['train']['target'][batch],weight)
                if not torch.isfinite(loss): raise ValueError('Nonfinite loss')
                loss.backward()
                if any(p.grad is None or not torch.isfinite(p.grad).all() for p in head.parameters()): raise ValueError('Nonfinite/missing gradient')
                optimizer.step(); losses.append(float(loss.detach())); prim.append(float(lp.detach())); aux.append(float(la.detach()))
            head.eval()
            with torch.inference_mode(): pred=head(data['val']['z']).numpy()
            score=metrics(pred,data['val']['target'].numpy())
            history.append({'epoch':epoch,'training_loss':float(np.mean(losses)),
                            'training_primary_loss':float(np.mean(prim)),'training_auxiliary_loss':float(np.mean(aux)),
                            'batch_order_sha256':hashlib.sha256(order.numpy().tobytes()).hexdigest(),
                            'validation':score})
            if score['p2'] < best_score-1e-6:
                best_score=score['p2']; best=copy.deepcopy(head.state_dict()); best_epoch=epoch; stale=0
            else: stale+=1
            if epoch%10==0: print(json.dumps({'run':directory.name,'epoch':epoch,'val_p2':score['p2'],'best_p2':best_score}),flush=True)
            if stale>=20: break
            head.train()
        head.load_state_dict(best); head.eval()
        with torch.inference_mode(): selected=head(data['val']['z']).numpy()
        save_state(directory/'best.pt',{'head_state_dict':best,'physical_mean':torch.from_numpy(mean),
                                       'physical_scale':torch.from_numpy(scale),'config':config})
        with (directory/'validation_predictions.npz').open('xb') as f:
            np.savez_compressed(f,ids=data['val']['ids'],prediction=selected,groups=data['val']['groups'])
        write_json(directory/'history.json',history)
        report={'seed':seed,'auxiliary_weight':weight,'validation':metrics(selected,data['val']['target'].numpy()),
                'best_epoch':best_epoch,'epochs_run':len(history),'initial_state_sha256':initial_digest,
                'selected_state_sha256':state_digest(best),'training_seconds':time.perf_counter()-started,
                'scope':'validation_only','test_accessed':False,'production_replaced':False}
        write_json(directory/'evaluation.json',report)
        # Read only own saved checkpoint and compare all selected validation values.
        loaded=torch.load(directory/'best.pt',map_location='cpu',weights_only=True)
        replay=init_head(seed,mean,scale,data['train']['target']); replay.load_state_dict(loaded['head_state_dict']); replay.eval()
        with torch.inference_mode(): repeated=replay(data['val']['z']).numpy()
        difference=float(np.max(np.abs(repeated-selected)))
        if difference>1e-6: raise ValueError('Saved checkpoint replay mismatch')
        write_json(directory/'checkpoint_replay.json',{'maximum_normalized_difference':difference,'passed':True,'full_retraining_reproduced':False})
        status.update(status='complete',finished_utc=stamp())
        write_json(directory/'status.json',status)
        write_json(directory/'frozen_run.json',{'files':{p.name:sha(p) for p in sorted(directory.iterdir()) if p.is_file()}})
        print(json.dumps({'run':directory.name,**report}),flush=True)
        return report,selected,history
    except Exception as exc:
        status.update(status='failed',finished_utc=stamp(),error_type=type(exc).__name__,reason=str(exc))
        if not (directory/'status.json').exists(): write_json(directory/'status.json',status)
        raise


def gates(control,candidate,interval):
    a=np.array([v['validation']['p2'] for v in control]); b=np.array([v['validation']['p2'] for v in candidate])
    changes={PARAMS[i]:float(np.mean([r['validation']['mae'][i] for r in candidate])/np.mean([r['validation']['mae'][i] for r in control])-1) for i in PRIMARY}
    improvement=float(1-b.mean()/a.mean())
    return {'improved_two_of_three':int(np.count_nonzero(b<a))>=2,
            'mean_improvement_at_least_5_percent':improvement>=.05,
            'delivered_fields_within_2_percent':max(changes.values())<=.02,
            'positive_bootstrap_interval':interval is not None and interval[0]>0}, improvement,changes


def bootstrap(control_predictions,candidate_predictions,target,groups):
    a=np.mean([np.abs(p[:,PRIMARY]-target[:,PRIMARY]).mean(axis=1)/2 for p in control_predictions],axis=0)
    b=np.mean([np.abs(p[:,PRIMARY]-target[:,PRIMARY]).mean(axis=1)/2 for p in candidate_predictions],axis=0)
    names=sorted(set(groups.tolist())); members=[np.where(groups==n)[0] for n in names]
    sums=np.array([[a[i].sum(),b[i].sum()] for i in members]); counts=np.array([len(i) for i in members])
    sampled=np.random.default_rng(20261002).integers(0,len(members),(10000,len(members)))
    scores=sums[sampled].sum(axis=1)/counts[sampled].sum(axis=1)[:,None]
    interval=np.quantile(1-scores[:,1]/scores[:,0],[.025,.975]).tolist()
    return {'relative_improvement_95_percent_interval':interval,'resamples':10000,'seed':20261002,
            'method':'paired photo-group bootstrap; photo-weighted; per-photo losses averaged across fixed seeds',
            'group_count':len(members),'selection_bias_corrected':False}


def context_controls(data):
    train,val=data['train'],data['val']; target=train['target'].numpy(); z=train['z'].numpy(); vz=val['z'].numpy()
    constant=np.broadcast_to(target.mean(axis=0),(len(vz),6))
    design=np.column_stack((z[:,1280:],np.ones(len(z))))
    coef=np.linalg.lstsq(design,target,rcond=None)[0]
    linear=np.clip(np.column_stack((vz[:,1280:],np.ones(len(vz))))@coef,-1,1)
    return {'training_mean':metrics(constant,val['target'].numpy()),'physical_linear':metrics(linear,val['target'].numpy())}


def snapshot(): return {str(p.relative_to(ROOT)):sha(p) for p in INPUTS+SOURCES}


def freeze():
    if (HERE/'freeze.json').exists(): raise FileExistsError('Freeze already exists')
    tests=json.loads((HERE/'test_results.json').read_text())
    if tests['exit_code']!=0 or tests['tests']<10: raise ValueError('Passing tests required before freeze')
    _,_,_,details=load_inputs()
    write_json(HERE/'freeze.json',{'created_utc':stamp(),'files':snapshot(),'settings':SETTINGS,
                                 'inputs':details,'tests':tests,'runtime':{'torch':torch.__version__,'torchvision':torchvision.__version__,'numpy':np.__version__},
                                 'test_pixels_accessed':False,'fitting_performed_before_freeze':False})


def run():
    frozen=json.loads((HERE/'freeze.json').read_text()); digest=sha(HERE/'freeze.json')
    if frozen['files']!=snapshot(): raise ValueError('Frozen inputs or code changed')
    if SETTINGS!=frozen['settings']: raise ValueError('Settings changed')
    data,mean,scale,details=load_inputs()
    torch.set_num_threads(2); torch.use_deterministic_algorithms(True)
    results=[]; cp=[]; npreds=[]
    for seed in (42,43,44):
        control,ap,ah=fit(seed,2.,data,mean,scale,HERE/f'control-seed{seed}',digest)
        candidate,bp,bh=fit(seed,.25,data,mean,scale,HERE/f'candidate-seed{seed}',digest)
        if control['initial_state_sha256']!=candidate['initial_state_sha256']: raise ValueError('Arms have different initial heads')
        if any(a['batch_order_sha256']!=b['batch_order_sha256'] for a,b in zip(ah,bh)): raise ValueError('Arms have different batch order')
        results.append({'seed':seed,'control':control,'candidate':candidate}); cp.append(ap); npreds.append(bp)
        if seed==42 and not candidate['validation']['p2'] < control['validation']['p2']: break
    continued=len(results)==3
    boot=bootstrap(cp,npreds,data['val']['target'].numpy(),data['val']['groups']) if continued else None
    controls=[r['control'] for r in results]; candidates=[r['candidate'] for r in results]
    checks,improvement,changes=gates(controls,candidates,boot['relative_improvement_95_percent_interval'] if boot else None)
    if not continued: checks['improved_two_of_three']=False
    report={'status':'complete','scope':'RAW parameter validation only; no automatic-image-quality claim',
            'runs':results,'conditional_confirmation_triggered':continued,'research_gates':checks,
            'relative_mean_p2_improvement':improvement,'delivered_field_relative_changes':changes,
            'bootstrap':boot,'context_baselines':context_controls(data),'input_details':details,
            'decision':'eligible_for_further_acceptance' if continued and all(checks.values()) else 'retain_control',
            'test_pixels_accessed':False,'test_scored':False,'production_replaced':False,
            'limitations':['Repeatedly inspected FiveK development validation; grouping incomplete.',
                           'Loss alignment is a hypothesis; this comparison does not measure final rendered photo quality.',
                           'Only checkpoint replay, not full retraining replay, was performed.',
                           'Two-thread CPU and current framework differ from historical four-thread control; old scores are context only.',
                           'Existing cache originally contains all-photo embeddings; only train/validation rows enter this experiment.']}
    if frozen['files']!=snapshot(): raise ValueError('Original inputs/source changed during training')
    write_json(HERE/'report.json',report)
    write_json(HERE/'integrity.json',{'before_freeze_files':frozen['files'],'after_files':snapshot(),'all_equal':True,
                                    'no_images_or_network_guard_enabled':True,'test_predictions_saved':False})
    write_json(HERE/'completion_freeze.json',{'created_utc':stamp(),'pretraining_freeze_sha256':digest,
                                             'files':{str(p.relative_to(HERE)):sha(p) for p in sorted(HERE.rglob('*')) if p.is_file() and 'test_tmp' not in p.parts and '__pycache__' not in p.parts}})
    print(json.dumps({k:report[k] for k in ('relative_mean_p2_improvement','research_gates','decision','conditional_confirmation_triggered')},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('action',choices=('freeze','train'))
    args=parser.parse_args(); install_access_guard()
    if args.action=='freeze': freeze()
    else: run()
