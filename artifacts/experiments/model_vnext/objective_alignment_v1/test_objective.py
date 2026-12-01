"""Synthetic and frozen-metadata tests; no optimizer steps or image pixels."""
import importlib.util
from pathlib import Path
import sys
import copy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

PATH=Path(__file__).with_name('objective_experiment.py')
spec=importlib.util.spec_from_file_location('objective_alignment_experiment',PATH)
e=importlib.util.module_from_spec(spec); sys.modules[spec.name]=e; spec.loader.exec_module(e)


def synthetic():
    ids=np.array([f'p{i}.dng' for i in range(7)])
    x=np.arange(7*132,dtype=np.float32).reshape(7,132)
    x[:,0]=7
    y=np.broadcast_to((e.PARAM_MIN+e.PARAM_MAX)/2,(7,6)).astype(np.float32).copy()
    features=np.zeros((7,1280),np.float32)
    features[:,0]=np.arange(7)
    split={'train':ids[:3].tolist(),'val':ids[3:5].tolist(),'test':ids[5:].tolist()}
    groups={n:n for n in ids}
    return ids,x,y,features,split,groups


def test_control_is_three_times_original_equal_field_objective():
    pred=torch.tensor([[.1,.2,.3,.4,.5,.6]],requires_grad=True)
    target=torch.zeros_like(pred)
    loss,_,_=e.objective(pred,target,2.)
    reference=3*F.smooth_l1_loss(pred,target,beta=.1)
    assert torch.allclose(loss,reference)
    assert torch.allclose(torch.autograd.grad(loss,pred,retain_graph=True)[0],torch.autograd.grad(reference,pred)[0])


def test_candidate_keeps_primary_gradient_and_reduces_auxiliary_eightfold():
    pred=torch.tensor([[.1,.2,.3,.4,.5,.6]],requires_grad=True)
    a=e.objective(pred,torch.zeros_like(pred),2.)[0]
    b=e.objective(pred,torch.zeros_like(pred),.25)[0]
    ag=torch.autograd.grad(a,pred,retain_graph=True)[0]; bg=torch.autograd.grad(b,pred)[0]
    assert torch.equal(ag[:,e.PRIMARY],bg[:,e.PRIMARY])
    assert torch.equal(ag[:,e.AUXILIARY]/8,bg[:,e.AUXILIARY])


def test_train_scaling_excludes_validation_and_test_extremes():
    values=list(synthetic()); data,mean,scale=e.partition_arrays(*values)
    values[1][3:]=1e9
    _,changed_mean,changed_scale=e.partition_arrays(*values)
    assert np.array_equal(mean,changed_mean) and np.array_equal(scale,changed_scale)
    assert scale[0]==1 and set(data)=={'train','val'}


def test_test_rows_never_enter_tensors():
    values=list(synthetic()); values[3][5:]=np.nan; values[1][5:]=np.nan; values[2][5:]=np.nan
    data,_,_=e.partition_arrays(*values)
    assert all(torch.isfinite(p['z']).all() and torch.isfinite(p['target']).all() for p in data.values())
    assert len(data['train']['ids'])==3 and len(data['val']['ids'])==2


def test_overlapping_photo_split_is_rejected():
    values=list(synthetic()); values[4]['test'][0]=values[4]['train'][0]
    with pytest.raises(ValueError,match='partition'): e.partition_arrays(*values)


def test_related_groups_across_test_boundary_are_rejected_without_pixels():
    values=list(synthetic()); values[5]['p6.dng']=values[5]['p1.dng']
    with pytest.raises(ValueError,match='group'): e.partition_arrays(*values)


def test_normalization_preserves_original_field_contract():
    y=np.array([e.PARAM_MIN,e.PARAM_MAX,(e.PARAM_MIN+e.PARAM_MAX)/2])
    normalized=e.normalize(y)
    assert normalized.dtype==np.float32
    assert np.array_equal(normalized,np.array([[-1]*6,[1]*6,[0]*6],np.float32))


def test_same_seed_heads_bias_and_architecture_are_identical():
    target=torch.tensor([[0.,.1,.2,.3,.4,.5],[.2,.3,.4,.5,.6,.7]])
    a=e.init_head(42,np.zeros(132,np.float32),np.ones(132,np.float32),target)
    b=e.init_head(42,np.zeros(132,np.float32),np.ones(132,np.float32),target)
    assert e.state_digest(a.state_dict())==e.state_digest(b.state_dict())
    assert [(m.in_features,m.out_features) for m in a if isinstance(m,torch.nn.Linear)]==[(1412,512),(512,128),(128,6)]
    assert torch.allclose(torch.tanh(a[-2].bias),target.mean(0))
    assert isinstance(a[-1],torch.nn.Tanh)


def test_batch_order_repeatability_and_seed_changes():
    a=list(e.epoch_order(42,100,3)); b=list(e.epoch_order(42,100,3)); c=list(e.epoch_order(43,100,3))
    assert all(torch.equal(x,y) for x,y in zip(a,b))
    assert not torch.equal(a[0],c[0])
    assert all(set(x.tolist())==set(range(100)) for x in a)


def test_p2_and_original_unit_errors_agree():
    target=np.zeros((2,6)); pred=target.copy(); pred[:,0]=.1; pred[:,5]=.2
    report=e.metrics(pred,target)
    assert report['p2']==pytest.approx(.075)
    assert report['mae'][0]==pytest.approx(.4) and report['mae'][5]==pytest.approx(10.)


def test_bootstrap_respects_paired_groups_and_fixed_improvement():
    target=np.zeros((4,6)); a=np.ones((4,6))*.2; b=a*.8
    result=e.bootstrap([a]*3,[b]*3,target,np.array(['a','a','b','c']))
    assert result['group_count']==3
    assert result['relative_improvement_95_percent_interval']==pytest.approx([.2,.2])
    assert result==e.bootstrap([a]*3,[b]*3,target,np.array(['a','a','b','c']))


def test_gates_protect_each_delivered_field_and_repeatability():
    def record(score,exposure,recovery):
        return {'validation':{'p2':score,'mae':[exposure,0,0,0,0,recovery]}}
    control=[record(1,1,1)]*3; passing=[record(.9,.9,.9)]*3
    gates,_,_=e.gates(control,passing,[.05,.15]); assert all(gates.values())
    failing=[record(.9,.9,1.03)]*3
    gates,_,_=e.gates(control,failing,[.05,.15]); assert not gates['delivered_fields_within_2_percent']
    gates,_,_=e.gates(control,[record(1,1,1)]*3,[-.01,.01]); assert not gates['improved_two_of_three'] and not gates['positive_bootstrap_interval']


def test_identical_transform_has_finite_zero_loss_and_gradients():
    p=torch.zeros((3,6),requires_grad=True); loss,lp,la=e.objective(p,p.detach(),.25)
    loss.backward(); assert loss.item()==0 and lp.item()==0 and la.item()==0
    assert torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)==0


def test_real_frozen_cache_loads_only_expected_train_validation_rows():
    data,mean,scale,details=e.load_inputs()
    assert details['counts']=={'train':3957,'val':495,'test':494}
    assert set(data)=={'train','val'}
    assert data['train']['z'].shape==(3957,1412) and data['val']['z'].shape==(495,1412)
    assert data['train']['target'].shape==(3957,6)
    assert not (set(data['train']['ids']) & set(data['val']['ids']))
    assert np.isfinite(mean).all() and (scale>0).all()


def test_runtime_guard_rejects_image_network_and_external_writes():
    guard=e.install_access_guard()
    with pytest.raises(RuntimeError,match='Image pixels'): guard('open',(str(e.ROOT/'data/example.dng'),'rb',0))
    with pytest.raises(RuntimeError,match='Network'): guard('socket.connect',())
    with pytest.raises(RuntimeError,match='Write outside'): guard('open',(str(e.ROOT/'src/forbidden.py'),'w',0))
    guard('open',(str(e.META),'rb',0))
    guard('open',(str(e.HERE/'allowed.json'),'w',0))


def test_changed_cached_embedding_values_are_rejected(monkeypatch,tmp_path):
    original_load=e.np.load
    class FakeCache:
        def __init__(self, actual): self.actual=actual
        def __enter__(self): self.values=self.actual.__enter__(); return self
        def __exit__(self,*args): return self.actual.__exit__(*args)
        def __getitem__(self,key):
            value=self.values[key]
            if key=='features': value=value.copy(); value[0,0]+=1
            return value
    def altered(path,*args,**kwargs):
        actual=original_load(path,*args,**kwargs)
        return FakeCache(actual) if Path(path)==e.REF/'semantic_features.npz' else actual
    monkeypatch.setattr(e.np,'load',altered)
    with pytest.raises(ValueError,match='Frozen semantic values mismatch'): e.load_inputs()


def test_embedding_id_order_is_checked_before_use(monkeypatch):
    original_load=e.np.load
    class FakeCache:
        def __init__(self, actual): self.actual=actual
        def __enter__(self): self.values=self.actual.__enter__(); return self
        def __exit__(self,*args): return self.actual.__exit__(*args)
        def __getitem__(self,key):
            value=self.values[key]
            return value[::-1] if key=='ids' else value
    def altered(path,*args,**kwargs):
        actual=original_load(path,*args,**kwargs)
        return FakeCache(actual) if Path(path)==e.REF/'semantic_features.npz' else actual
    monkeypatch.setattr(e.np,'load',altered)
    with pytest.raises(ValueError,match='ID ordering'): e.load_inputs()
