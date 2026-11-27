import os
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
from refinement import phase6c as c, phase6a as a
from scripts import phase5d_production as prod
from optimization.scale_study import SearchDesign
from optimization.controlled_study import Schedule


def test_real_selection_and_old_screen():
    archive=os.getenv('RT_PHASE5D_ARCHIVE'); fine=os.getenv('RT_PHASE6B_RESULT')
    if not archive or not fine: pytest.skip('set archive and result paths')
    p=a.make_plan(Path(archive)); f=prod.read_checked(Path(fine)); q=c.select(p,f)
    assert q['version']==2 and q['confirmation_gate']=='closed'
    assert set(q['labels'])=={
        'delayed','no_field','pulse','ramp_hold_decay','static',
        'classical_2026_0','classical_2026_9','classical_2027_0','classical_2027_5',
        'classical_2028_0','classical_2028_1','classical_2028_7',
        'topology_aware_2026_0','topology_aware_2026_1','topology_aware_2027_0',
        'topology_aware_2027_1','topology_aware_2028_0','topology_aware_2028_5',
    }
    jobs=[j for seed in a.TRAIN_SEEDS for j in c.seed_jobs(p,q,seed)]
    assert len(set(jobs))==144 and len(jobs)==144 and {j[2] for j in jobs}==set(a.TRAIN_SEEDS)
    with pytest.raises(ValueError): c.seed_jobs(p,q,100)
    bad=dict(f,plan_sha256='wrong')
    with pytest.raises(ValueError): c.select(p,bad)
    allrows=[r for rows in f['contrasts'].values() for r in rows]
    assert sum(r['screen_passed'] and r['fine_contrast']-r['observed_sensitivity_sum']<=c.TIE for r in allrows)==258


def test_tie_guard():
    assert not c.contrast(.1,.1,.1-1e-16,.1-1e-16)['screen_passed']
    assert not c.contrast(.1,.11,.1,.1)['screen_passed']
    assert c.contrast(.12,.12,.10,.10)['screen_passed']
    assert not c.contrast(.5,.7,.01,.01)['screen_passed']


def test_environment_only_editable_commit_changes():
    prefix='-e git+https://github.com/RTMixing-TSA/rt-mhd-topology-control.git@'; suffix='#egg=rt_mhd_topology_control'
    old={'packages':['numpy==2',prefix+'a'*40+suffix],'python':'3'}
    new={'packages':['numpy==2',prefix+'b'*40+suffix],'python':'3'}
    assert c.equivalent_old_environment(old,new)
    assert not c.equivalent_old_environment(old,dict(new,python='4'))
    assert not c.equivalent_old_environment(old,dict(new,packages=['numpy==3',new['packages'][1]]))


def test_compare_detects_winding_and_field_mismatch(monkeypatch,tmp_path):
    from copy import deepcopy
    r={'path':'test','raw_sha256':'x','samples':[{'time':0.,'winding_curve':[1,2],'foo':1.}]}
    other=deepcopy(r); ref=tmp_path/'r'; local=tmp_path/'l'
    fields={ref:np.zeros((2,3,2)),local:np.zeros((2,3,2))}
    monkeypatch.setattr(a,'verified_fields',lambda path,*args:fields[path])
    monkeypatch.setattr(a,'design',lambda p:SearchDesign())
    assert c.compare_pair({},ref,r,local,other)['field']==0
    other['samples'][0]['winding_curve']=[1,3]
    with pytest.raises(ValueError): c.compare_pair({},ref,r,local,other)
    other=deepcopy(r); fields[local][0,0,0]=1e-6
    with pytest.raises(ValueError): c.compare_pair({},ref,r,local,other)


def test_checkpoint_reuse_and_spawn(monkeypatch,tmp_path):
    d=SearchDesign(grid=32,seeds=(42,),samples=2,thresholds=3,observation_grid=16)
    s=Schedule('static'); t=Schedule('static',.2)
    j=(d,s,42,True); k=(d,t,42,True)
    ref=tmp_path/'old'; store=prod.Store(ref,d,'all'); row,raw=prod.compute(j); store.commit(s,42,row,raw)
    original=(store.path(s,42)/'record.json').read_bytes()
    ident={'runner':c.source(),'git_head':'fake'}; p={'source':a.normalized_source()}
    monkeypatch.setattr(prod,'git',lambda *args:'fake')
    real=a.verified_fields; monkeypatch.setattr(a,'verified_fields',lambda path,r,n,samples:real(path,r,32,samples))
    monkeypatch.setattr(prod.Resources,'check',lambda self:None)
    out=tmp_path/'new'; reuse={row['path']:(ref,row)}
    c.checkpoint_run(p,out,ident,[j,k],1,False,1.5,10,reuse=reuse)
    rows=c.read_batch(p,out,ident,[j,k]); assert len(rows)==2
    assert prod.read_json(out/'complete.json')['new']==1
    assert (store.path(s,42)/'record.json').read_bytes()==original
    assert a.same(rows[row['path']],row)
    with pytest.raises(ValueError): c.checkpoint_run(p,out,ident,[j,k],1,True,1.5,10,reuse=reuse)
    path=out/row['path']/'fields.npz'; path.write_bytes(path.read_bytes()+b'x')
    with pytest.raises(ValueError): c.read_batch(p,out,ident,[j,k])


def test_admission_stop(tmp_path,monkeypatch):
    monkeypatch.setattr(prod.Resources,'check',lambda self:None)
    r=c.TimedResources(tmp_path,1.5,10,1); r.deadline=0.00001
    assert r.check()=='admission time limit reached'
