from dataclasses import replace
import io
import numpy as np
import pytest
from refinement import phase6db as b
from optimization.scale_study import SearchDesign
from optimization.controlled_study import Schedule

def test_settings_and_seed_guard():
    d=SearchDesign(grid=32); s=Schedule('static',.2)
    x=b.settings(d,s,42,'dense'); y=b.settings(d,s,42,'half')
    assert x.cfl==.2 and y.cfl==.1 and x.time_steps==40 and y.time_steps==80
    assert replace(y,cfl=x.cfl,time_steps=x.time_steps)==x
    for seed in (44,100,119):
        with pytest.raises(ValueError): b.settings(d,s,seed,'dense')

def test_actual_small_grid_and_replay():
    d=SearchDesign(grid=32,observation_grid=32); s=Schedule('static',.2)
    r,raw=b.integrate(d,s,42,'dense')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        f=z['fields']; assert f.shape==(49,33,32); assert np.array_equal(z['times'][::2],np.linspace(0,1,25))
    old=b.MHDSolver(b.settings(d,s,42,'dense')).run_simulation(np.linspace(0,1,25))
    assert b.differences(f[::2],np.stack(list(old.values())))['max_abs']<1e-12
    assert len(r['samples'])==49 and len(r['state_diagnostics'])==49
    half,raw2=b.integrate(d,s,42,'half')
    assert half['config']['cfl']==.1 and len(half['samples'])==49
    assert raw2!=raw

def test_differences():
    a=np.zeros((2,3,4)); z=a.copy(); z[1,0,0]=.1
    assert b.differences(a,z)==pytest.approx({'max_abs':.1,'max_rms':.1/np.sqrt(12)})
    with pytest.raises(ValueError): b.differences(a,z[:1])

def test_matched_summary_and_contrasts():
    d=SearchDesign(grid=32); records={}; fields={}; original={}
    for l in b.LABELS:
        for m in b.MODES:
            samples=[{'time':float(t),'width_normalized':.2,'absolute_mixedness':.1,'topology_deviation':.02 if l==b.LABELS[1] else .01} for t in np.linspace(0,1,49)]
            records[l,m]={'samples':samples,'raw_sha256':'x','seconds':1,'state_diagnostics':[{'max_divergence':0,'max_magnetic_divergence':0}]*49}; fields[l,m]=np.zeros((49,3,4))
        original[l]=(b.summarize(samples[::2],d.physical_design(),.2),fields[l,'dense'][::2])
    r=b.summarize_cases(records,fields,original,d)
    assert r['all_replay_pass'] and all(v['screen_passed'] for v in r['contrasts'].values())
    assert r['cases'][b.LABELS[1]]['half']['summary49']['violation']==0

def test_checkpoint_raw_integrity(tmp_path):
    d=SearchDesign(grid=32,observation_grid=32); s=Schedule('static',.2)
    r,raw=b.integrate(d,s,42,'dense'); r.update(label='test',seed=42,mode='dense')
    b.prod.atomic_bytes(tmp_path/'fields.npz',raw); b.prod.write_checked(tmp_path/'record.json',r)
    saved,fields=b.verify_case(tmp_path,d,s,42,'dense'); assert saved['raw_sha256']==r['raw_sha256'] and fields.shape==(49,33,32)
    with pytest.raises(ValueError): b.verify_case(tmp_path,d,s,42,'half')
    with (tmp_path/'fields.npz').open('ab') as f: f.write(b'corruption')
    with pytest.raises(ValueError): b.verify_case(tmp_path,d,s,42,'dense')
