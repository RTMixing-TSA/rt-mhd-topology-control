"""All physical integrations in this test file use seed 42, never holdouts."""
from dataclasses import asdict, replace
from pathlib import Path
import io
import numpy as np
import pytest
from refinement import phase6g_confirmation as g
from optimization.scale_study import SearchDesign
from optimization.controlled_study import Schedule
from scripts import phase5c_search as search
from scripts import phase5d_production as prod


def test_frozen_coverage_and_physical_configuration():
    p,f=g.load_frozen(); x=g.jobs(p,'ryzen2'); y=g.jobs(p,'intel')
    assert len(x)==581 and len(y)==471 and len(set(x+y))==1052
    assert {j[0] for j in x}.isdisjoint(j[0] for j in y)
    for label,v in p['schedules'].items():
        s=Schedule(v['kind'],v['amplitude'],tuple(v['nodes']))
        for n in (256,512):
            old=search.config(SearchDesign(grid=n),s,42)
            new=g.cfg_for(p,(100,label,n,'nominal')) # configuration only
            assert replace(new,seed=42)==old
    assert g.cfg_for(p,(100,p['primary_pair'][0],512,'half')).cfl==.1
    for j in ((42,'no_field',512,'nominal'),(140,'no_field',512,'nominal'),(101,'no_field',512,'half'),(100,'static',512,'half'),(100,'no_field',256,'half')):
        with pytest.raises(ValueError):g.cfg_for(p,j)
    with pytest.raises(ValueError):g.jobs(p,'ryzen1')
    with pytest.raises(ValueError):SearchDesign(seeds=(100,))


def test_closed_gate(tmp_path,monkeypatch):
    monkeypatch.setattr(g,'AUTH',tmp_path/'missing.json')
    monkeypatch.setattr(g,'MHDSolver',lambda *a:pytest.fail('solver started'))
    with pytest.raises(ValueError,match='confirmation CLOSED'):g.execute('ryzen2',tmp_path/'ryzen2')
    assert not (tmp_path/'ryzen2').exists()
    prod.write_checked(g.AUTH,{'status':'execution_authorized'})
    with pytest.raises(ValueError,match='invalid execution authorization'):g.load_authorized()


def test_actual_solver_dense_replay_development_only():
    d=SearchDesign(grid=32,samples=49,observation_grid=32)
    s=Schedule('custom',0.,(.018,.36,.24,.04,0.))
    cfg=search.config(d,s,42)
    row,raw=g.integrate(cfg,d)
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        f=z['fields']; assert f.shape==(49,33,32) and np.array_equal(z['times'],g.TIMES)
    solver=g.MHDSolver(cfg)
    sparse=solver.run_simulation(save_times=g.TIMES[::2])
    assert np.array_equal(f[::2],np.stack([sparse[t] for t in g.TIMES[::2]]))
    g.diag.close(g.metrics(f,d),row['samples'])
    assert len(row['state_diagnostics'])==49


def test_checkpoint_and_raw_tamper(tmp_path,monkeypatch):
    # Entirely synthetic arrays; no holdout integration. Real 256x257 dimensions.
    p,_=g.load_frozen(); j=(100,'no_field',256,'nominal'); path=g.case_path(tmp_path,j)
    fake=np.broadcast_to(np.linspace(0,1,257)[None,:,None],(49,257,256)).copy()
    buf=io.BytesIO();np.savez_compressed(buf,times=g.TIMES,fields=fake);raw=buf.getvalue()
    row={'config':asdict(g.cfg_for(p,j)),'samples':[{'time':float(t)} for t in g.TIMES],'state_diagnostics':[{k:0. for k in ('kinetic_energy','magnetic_energy','enstrophy','max_divergence','max_magnetic_divergence','active_b_field')}]*49,'seconds':0.}
    monkeypatch.setattr(g,'integrate',lambda *a:(row.copy(),raw))
    g.publish(tmp_path,p,j); r,f=g.read_case(tmp_path,p,j)
    assert np.array_equal(f,fake)
    with pytest.raises(ValueError,match='refusing to overwrite'):g.publish(tmp_path,p,j)
    with (path/'fields.npz').open('ab') as out:out.write(b'x')
    with pytest.raises(ValueError,match='raw length'):g.read_case(tmp_path,p,j)


def test_paired_inference_and_no_complete_case_selection():
    p,_=g.load_frozen(); C,T=p['primary_pair']; rows={}
    for seed in g.pre.SEEDS:
        rows[seed]={}
        for label in p['schedules']:
            v=.02 if label==T else .03
            summary={'topology_score':v,'violation':0.}
            rows[seed][label]={'256':{'summary':{'25':summary,'49':summary}},'512':{'summary':{'25':summary,'49':summary}},'grid':{'passed':{'field':True,'width':True,'topology':True}},'diagnostic_pass':{'time49':True},'alternate':{'primary':v,'sigma_zero':v}}
    r=g.infer(p,rows);assert r['statistical_primary_pass'] and r['primary_numerical_and_envelope_pass']
    assert r['primary']['raw']['wins']==40 and r['primary']['raw']['mean']==pytest.approx(.01)
    assert r['primary']['raw']['interval']==pytest.approx([.01,.01])
    # Copy summary before modification so the fine effect stays positive but grid sensitivity exceeds it.
    for seed in rows: rows[seed][C]['256']['summary']['25']={'topology_score':.05,'violation':0.}
    r=g.infer(p,rows); assert not r['statistical_primary_pass'] and r['primary']['sensitivity_adjusted']['losses']==40
    del rows[139]
    with pytest.raises(ValueError,match='every frozen seed'):g.infer(p,rows)


def test_grid_temporal_screen():
    s={'final_width_normalized':.2,'topology_score':.02}
    t={'final_width_normalized':.21,'topology_score':.03}
    x=np.zeros((25,5,4));y=np.full((25,5,4),.01)
    assert g.temporal(x,y,s,t)['passed']
    assert not g.temporal(x,y,s,{**t,'topology_score':.06})['passed']


def test_execution_resume_and_shard_integrity_synthetic(tmp_path,monkeypatch):
    p,f=g.load_frozen(); u={'test_only':True}; env=p['environment']; head='synthetic-test-head'
    js=[(100,'no_field',256,'nominal'),(100,'static',256,'nominal')]
    monkeypatch.setattr(g,'load_authorized',lambda:(p,f,u,env,head))
    monkeypatch.setattr(g,'jobs',lambda p,role:js)
    monkeypatch.setattr(prod,'git',lambda *a:head if a[0]=='rev-parse' else '')
    monkeypatch.setattr(prod.Resources,'check',lambda self:None)
    auth=tmp_path/'mock-auth.json';prod.write_checked(auth,u);monkeypatch.setattr(g,'AUTH',auth)
    fake=np.broadcast_to(np.linspace(0,1,257)[None,:,None],(49,257,256)).copy()
    buf=io.BytesIO();np.savez_compressed(buf,times=g.TIMES,fields=fake);raw=buf.getvalue()
    calls=[]; fail=[True]
    def simulate(cfg,d):
        calls.append(cfg.b_field_strength)
        if cfg.b_field_strength and fail[0]:raise RuntimeError('synthetic interruption')
        return {'config':asdict(cfg),'samples':[{'time':float(t)} for t in g.TIMES],'state_diagnostics':[{k:0. for k in ('kinetic_energy','magnetic_energy','enstrophy','max_divergence','max_magnetic_divergence','active_b_field')}]*49,'seconds':0.},raw
    monkeypatch.setattr(g,'integrate',simulate)
    root=tmp_path/'ryzen2'
    with pytest.raises(RuntimeError,match='synthetic interruption'):g.execute('ryzen2',root)
    assert (g.case_path(root,js[0])/'record.json').exists() and not (root/'complete.json').exists()
    fail[0]=False;g.execute('ryzen2',root)
    assert calls==[0.,.2,.2]
    assert g.verify_shard(root,p,f,u,'ryzen2')['git_head']==head
    g.execute('ryzen2',root);assert calls==[0.,.2,.2]
    (g.case_path(root,js[1])/'record.json').unlink()
    with pytest.raises(ValueError,match='missing or unexpected'):g.verify_shard(root,p,f,u,'ryzen2')


def test_seed_analysis_with_synthetic_nested_fields(monkeypatch):
    # Small analytic fields, not a holdout integration. Exercise actual summary,
    # spatial comparison, temporal comparison and alternate diagnostic arithmetic.
    p,_=g.load_frozen();p['schedules']={'no_field':p['schedules']['no_field']}
    p['alternate_diagnostics']={k:[32,v[1],v[2],v[3]] for k,v in p['alternate_diagnostics'].items()}
    def read(root,p,job,replay=False):
        n=32 if job[2]==256 else 64
        c=np.broadcast_to((.5*(1+np.tanh(28*np.linspace(-1,1,n+1))))[:,None],(n+1,n)).copy()
        fields=np.broadcast_to(c,(49,n+1,n)).copy()
        s=g.sample_metrics(c,0.,SearchDesign(grid=n,samples=49))
        return {'samples':[{**s,'time':float(t)} for t in g.TIMES],'raw_sha256':'synthetic',
                'state_diagnostics':[{'max_divergence':0.,'max_magnetic_divergence':0.}]*49},fields
    monkeypatch.setattr(g,'read_case',read)
    r=g.analyze_seed(Path('.'),p,100)['no_field']
    assert r['512']['summary']['25']['topology_score']==0.
    assert all(r['grid']['passed'].values()) and all(r['diagnostic_pass'].values())
    assert r['half']['comparison25']['passed'] and r['half']['comparison49']['passed']
    assert set(r['alternate'])==set(p['alternate_diagnostics'])|{'time49'}
