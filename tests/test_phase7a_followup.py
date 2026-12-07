"""Follow-up tests. No new physical holdout fields generated."""
from dataclasses import asdict, replace
from pathlib import Path
import io
import numpy as np
import pytest
from refinement import phase7a_followup as h
from refinement import phase6g_confirmation as g
from scripts import phase5d_production as prod


def test_frozen_jobs_and_config():
    p,f=h.load_frozen(); parent,_=g.load_frozen()
    x=h.jobs(p,'ryzen2'); y=h.jobs(p,'intel')
    assert (len(x),len(y),len(set(x+y)))==(132,108,240)
    assert {j[0] for j in x+y}==set(range(140,180))
    for j in x+y:
        assert replace(h.cfg_for(p,j),seed=100)==g.cfg_for(parent,(100,*j[1:]))
    for j in ((139,'no_field',256,'nominal'),(180,'no_field',512,'nominal'),(140,'static',512,'nominal'),(140,'no_field',512,'half')):
        with pytest.raises(ValueError):h.cfg_for(p,j)
    assert set(parent['schedules'])-set(p['schedules'])
    assert len(g.jobs(parent,'ryzen2'))==581


def test_gate(tmp_path,monkeypatch):
    monkeypatch.setattr(h,'load_authorized',lambda:pytest.fail('authorization should not be opened'))
    with pytest.raises(ValueError,match='attest-unused'):h.execute('ryzen2',tmp_path/'phase7a/ryzen2')
    assert not (tmp_path/'phase7a').exists()


def test_scan(tmp_path):
    (tmp_path/'old.json').write_text('{"seed":139}')
    assert h.audit([tmp_path])['explicit_seeds_seen']==[139]
    (tmp_path/'new.json').write_text('{"seed":140}')
    with pytest.raises(ValueError,match='already present'):h.audit([tmp_path])
    (tmp_path/'new.json').unlink()
    (tmp_path/'seed-179').mkdir(); (tmp_path/'seed-179'/'record.json').write_text('{}')
    with pytest.raises(ValueError,match='already present'):h.audit([tmp_path])


def make_rows(p,seeds,delta,sensitivity):
    C,T=p['primary_pair']; out={}
    for seed in seeds:
        rr={}
        for l in p['schedules']:
            fine=.2 if l==C else .2-delta if l==T else .9
            coarse=fine+sensitivity if l==C else fine
            rr[l]={str(n):{'summary':{k:{'topology_score':v,'violation':0.} for k in ('25','49')}} for n,v in ((256,coarse),(512,fine))}
            rr[l].update(grid={'passed':{'field':True,'width':True,'topology':True}},diagnostic_pass={'time49':True},alternate={'primary':fine})
        out[seed]=rr
    return out


def test_inference_separate_and_pooled():
    p,_=h.load_frozen(); old=make_rows(p,range(100,140),.01,.02); new=make_rows(p,h.SEEDS,.03,.01)
    d,S=h.contrasts(p,old,range(100,140)); parent={'rows':old,'inference':{'primary':{'raw':{'paired_values':d.tolist()},'sensitivity_adjusted':{'paired_values':(d-S).tolist()}}}}
    r=h.infer(p,new,parent)
    assert r['new_replication_pass'] and r['pooled_intervals_not_sequentially_adjusted']
    assert r['new_40_primary']['sensitivity_adjusted']['mean']==pytest.approx(.02)
    assert r['pooled_80_descriptive_only']['sensitivity_adjusted']['mean']==pytest.approx(.005)
    assert r['original_40_primary']==parent['inference']['primary']
    new[140][p['primary_pair'][0]]['grid']['passed']['field']=False
    assert not h.infer(p,new,parent)['new_replication_pass']
    del new[179]
    with pytest.raises(ValueError,match='all 40'):h.infer(p,new,parent)


def test_resume_synthetic(tmp_path,monkeypatch):
    p,f=h.load_frozen();u={'test':True};env=p['environment'];head='test'
    jobs=h.jobs(p,'ryzen2')[:2]
    monkeypatch.setattr(h,'load_authorized',lambda:(p,f,u,env,head))
    monkeypatch.setattr(h,'jobs',lambda p,role:jobs)
    monkeypatch.setattr(prod,'git',lambda *a:head if a[0]=='rev-parse' else '')
    monkeypatch.setattr(prod.Resources,'check',lambda self:None)
    monkeypatch.setattr(h,'initial_scan',lambda root,role,ident:{'identity_sha256':h.sha(ident),'team_attests_seeds_140_179_unused':True,'free_gib':100,'recommended_free_gib':20,'scan':{'explicit_seeds_seen':[139],'read_errors':[],'archives_not_inspected':[]}})
    auth=tmp_path/'auth.json';prod.write_checked(auth,u);monkeypatch.setattr(g,'AUTH',auth)
    fake=np.broadcast_to(np.linspace(0,1,257)[None,:,None],(49,257,256)).copy()
    b=io.BytesIO();np.savez_compressed(b,times=h.TIMES,fields=fake);raw=b.getvalue()
    calls=[];fail=[True]
    def sim(cfg,d):
        calls.append(cfg.b_field_strength)
        if cfg.b_field_strength and fail[0]:raise RuntimeError('interrupted')
        return {'config':asdict(cfg),'samples':[{'time':float(t)} for t in h.TIMES],'state_diagnostics':[{k:0. for k in ('kinetic_energy','magnetic_energy','enstrophy','max_divergence','max_magnetic_divergence','active_b_field')}]*49,'seconds':0.},raw
    monkeypatch.setattr(h,'integrate',sim)
    root=tmp_path/'phase7a/ryzen2'
    with pytest.raises(RuntimeError,match='interrupted'):h.execute('ryzen2',root,True)
    assert (h.case_path(root,jobs[0])/'record.json').exists()
    fail[0]=False;h.execute('ryzen2',root,True)
    assert len(calls)==3 and h.verify_shard(root,p,f,u,'ryzen2')['git_head']==head
    h.execute('ryzen2',root,True);assert len(calls)==3
    (h.case_path(root,jobs[1])/'fields.npz').write_bytes(b'bad')
    with pytest.raises(ValueError,match='raw length mismatch'):h.read_case(root,p,jobs[1])


def test_source_tamper(tmp_path,monkeypatch):
    f=prod.read_checked(h.PROTOCOL);f['seeds'][-1]=180
    path=tmp_path/'bad.json';prod.write_checked(path,f);monkeypatch.setattr(h,'PROTOCOL',path)
    with pytest.raises(ValueError,match='protocol mismatch'):h.load_frozen()
