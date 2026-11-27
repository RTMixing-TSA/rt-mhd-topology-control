"""Distributed runner checks; optional real Phase 5D archive integration."""
import io
import os
from dataclasses import asdict
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pytest
from refinement import phase6a as r
from scripts import phase5d_production as prod
from optimization.controlled_study import Schedule
from optimization.scale_study import SearchDesign


def mock_plan():
    d=SearchDesign()
    ss=r.baseline_schedules(d)
    for opt in r.OPTIMIZER_SEEDS:
        for a in r.ARMS:
            for i in range(10):
                ss[f'{a}_{opt}_{i}']=Schedule('custom',nodes=(.1,.2,.3,.2,.1+len(ss)*.001))
    return {'design':asdict(d),'entries':{k:{'schedule':asdict(v)} for k,v in ss.items()},
            'source':r.normalized_source(),'training_env':{'mock':1}}


def test_partition_complete_and_balanced():
    p=mock_plan()
    full=r.jobs_for(p,256,1,0)[1]
    for count in range(1,9):
        shards=[r.jobs_for(p,256,count,i)[1] for i in range(count)]
        assert len(full)==520==sum(map(len,shards))
        assert set(full)==set(j for shard in shards for j in shard)
        seeds=[{j[2] for j in shard} for shard in shards]
        assert sum(map(len,seeds))==8 and set.union(*seeds)==set(r.TRAIN_SEEDS)
    assert len(r.jobs_for(p,512,1,0,True)[1])==6
    with pytest.raises(ValueError): r.jobs_for(p,512,1,0)
    with pytest.raises(ValueError): r.jobs_for(p,256,3,3)


def test_source_crlf_only():
    raw=r.hashes()
    crlf={k:r.digest((r.ROOT/k).read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n')) for k in raw}
    r.match_training_source(raw); r.match_training_source(crlf)
    crlf[next(iter(crlf))]='0'*64
    with pytest.raises(ValueError,match='source differs'): r.match_training_source(crlf)


def test_archive_integration(tmp_path):
    archive=os.getenv('RT_PHASE5D_ARCHIVE')
    if not archive: pytest.skip('set RT_PHASE5D_ARCHIVE to verified results ZIP')
    p=r.make_plan(Path(archive)); f=tmp_path/'plan.json'; r.write_checked(f,p)
    assert r.same(r.load_plan(f),p)
    assert len(p['entries'])==65 and len(r.jobs_for(p,256,1,0)[1])==520
    assert p['confirmation_gate']=='closed'
    f.write_text(f.read_text().replace('"closed"','"open"',1))
    with pytest.raises(ValueError,match='checksum'): r.load_plan(f)


def test_pause_resume_and_corruption(tmp_path,monkeypatch):
    p=mock_plan(); d=SearchDesign(grid=32,seeds=(42,43),samples=2,thresholds=3,observation_grid=16)
    s=Schedule('static'); jobs=[(d,s,seed,True) for seed in d.seeds]
    # Reduced real physics workload. Threads only for fault injection, not the
    # production execution path which uses spawned processes.
    monkeypatch.setattr(r,'jobs_for',lambda *args:(d,jobs))
    monkeypatch.setattr(r,'environment',lambda:{'mock':1})
    monkeypatch.setattr(r,'numerical_env',lambda e:e)
    monkeypatch.setattr(r,'git',lambda *args:'' if args[0]=='status' else 'commit')
    monkeypatch.setattr(r,'ProcessPoolExecutor',lambda max_workers,**kw:ThreadPoolExecutor(max_workers=max_workers))
    monkeypatch.setattr(r,'verified_fields',lambda out,row,grid,samples: __import__('scripts.phase5c_refine',fromlist=['verified_fields']).verified_fields(out,row,32,samples))
    monkeypatch.setattr(prod.Resources,'check',lambda self:None)
    real=prod.compute; n=[0]
    def interrupted(j):
        n[0]+=1
        if n[0]==2: raise RuntimeError('injected failure')
        return real(j)
    monkeypatch.setattr(prod,'compute',interrupted)
    out=tmp_path/'bench'
    with pytest.raises(prod.Paused): r.execute(p,out,256,1,0,1,False,True,1.5,10)
    assert not (out/'complete.json').exists()
    original=(prod.Store(out,d,'all').path(s,42)/'record.json').read_bytes()
    monkeypatch.setattr(prod,'compute',real)
    r.execute(p,out,256,1,0,1,True,True,1.5,10)
    assert (prod.Store(out,d,'all').path(s,42)/'record.json').read_bytes()==original
    rows=r.read_run(p,out,256,1,0,True); assert len(rows)==2
    with pytest.raises(ValueError,match='already complete'): r.execute(p,out,256,1,0,1,True,True,1.5,10)
    raw=prod.Store(out,d,'all').path(s,42)/'fields.npz'; raw.write_bytes(raw.read_bytes()+b'x')
    with pytest.raises(ValueError,match='raw checksum'): r.read_run(p,out,256,1,0,True)


def test_rejects_unmatched_environment_and_uncalibrated_production(tmp_path,monkeypatch):
    p=mock_plan(); monkeypatch.setattr(r,'environment',lambda:{'mock':2}); monkeypatch.setattr(r,'numerical_env',lambda e:e)
    with pytest.raises(ValueError,match='match training'): r.execute(p,tmp_path/'bad',256,1,0,1,False,True,1.5,10)
    monkeypatch.setattr(r,'environment',lambda:{'mock':1}); monkeypatch.setattr(r,'git',lambda *args:'')
    with pytest.raises(ValueError,match='requires local'): r.execute(p,tmp_path/'bad',256,1,0,1,False,False,1.5,10)
    assert not (tmp_path/'bad').exists()


def test_cross_machine_calibration_detects_topology_and_field_changes(tmp_path,monkeypatch):
    p=mock_plan(); a,b=tmp_path/'a',tmp_path/'b'
    row={'path':'case','raw_sha256':'fake','samples':[{'time':0.,'topology_deviation':0.,'winding_curve':[1,2]}]}
    import copy
    other=copy.deepcopy(row)
    monkeypatch.setattr(r,'read_run',lambda p,path,*args:{'case':row if path==a else other})
    fields={a:np.zeros((2,3,2)),b:np.zeros((2,3,2))}
    monkeypatch.setattr(r,'verified_fields',lambda path,*args:fields[path])
    assert r.compare_benchmarks(p,256,[a,b])[0]['pass']
    other['samples'][0]['winding_curve']=[1,3]
    assert not r.compare_benchmarks(p,256,[a,b])[0]['pass']
    other['samples'][0]['winding_curve']=[1,2]; fields[b][0,0,0]=1e-6
    assert not r.compare_benchmarks(p,256,[a,b])[0]['pass']


def test_collect_rejects_duplicate_and_mixed_reference(tmp_path,monkeypatch):
    p=mock_plan(); a,b=tmp_path/'a',tmp_path/'b'
    m={'index':0,'calibration':{'reference':'a','comparison':{'pass':True}}}
    n={'index':0,'calibration':{'reference':'b','comparison':{'pass':True}}}
    monkeypatch.setattr(r,'read_json',lambda path:m if path.parent==a else n)
    monkeypatch.setattr(r,'read_run',lambda p,path,*args:{str(path):{}})
    with pytest.raises(ValueError,match='duplicate shard'): r.collect(p,[a,b],tmp_path/'result',tmp_path)
    n['index']=1
    with pytest.raises(ValueError,match='common calibration'): r.collect(p,[a,b],tmp_path/'result',tmp_path)
    assert not (tmp_path/'result').exists()


def test_actual_spawned_physics_checkpoint(tmp_path,monkeypatch):
    p=mock_plan(); d=SearchDesign(grid=32,seeds=(42,),samples=2,thresholds=3,observation_grid=16)
    s=Schedule('static',.2)
    monkeypatch.setattr(r,'jobs_for',lambda *args:(d,[(d,s,42,True)]))
    monkeypatch.setattr(r,'environment',lambda:{'mock':1})
    monkeypatch.setattr(r,'numerical_env',lambda e:e)
    monkeypatch.setattr(r,'git',lambda *args:'' if args[0]=='status' else 'commit')
    monkeypatch.setattr(r,'verified_fields',lambda out,row,grid,samples: __import__('scripts.phase5c_refine',fromlist=['verified_fields']).verified_fields(out,row,32,samples))
    monkeypatch.setattr(prod.Resources,'check',lambda self:None)
    out=tmp_path/'spawn'; r.execute(p,out,256,1,0,1,False,True,1.5,10)
    assert len(r.read_run(p,out,256,1,0,True))==1
