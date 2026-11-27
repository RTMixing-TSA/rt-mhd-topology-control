"""Infrastructure tests: no confirmation seed or production experiment is run."""
from dataclasses import asdict
from concurrent.futures import ThreadPoolExecutor
import io
from pathlib import Path
import numpy as np
import pytest
from optimization.controlled_study import Schedule
from optimization.scale_study import SearchDesign, differential_search
from scripts import phase5d_production as prod
from scripts.phase5c_search import config


def design():
    return SearchDesign(grid=32,seeds=(42,43),population=5,generations=1,samples=2,thresholds=3,observation_grid=16)


def fake_compute(job):
    d,s,seed,keep=job
    # Deterministic mock fields: score depends on both ends of the schedule.
    w=.3 + .02*s.peak
    t=.2 + .1*(s.nodes[-1] if s.nodes else s.amplitude)
    samples=[{'time':float(x),'width_normalized':w,'absolute_mixedness':.1,'topology_deviation':t} for x in np.linspace(0,1,d.samples)]
    buf=io.BytesIO(); np.savez_compressed(buf, fields=np.full((d.samples,d.grid+1,d.grid),w),times=np.linspace(0,1,d.samples))
    raw=buf.getvalue()
    return {'path':prod.trajectory_path(s,seed).as_posix(),'seed':seed,'config':asdict(config(d,s,seed)),'schedule':asdict(s),
            'raw_sha256':prod.digest(raw),'raw_bytes':len(raw),'samples':samples,'seconds':1.0,'initial_raw_retained':keep}, raw if keep else None


def test_atomic_checkpoint_and_tamper_detection(tmp_path):
    d=design(); s=Schedule('static',.2); st=prod.Store(tmp_path,d,'sampled')
    row,raw=fake_compute((d,s,42,True)); st.commit(s,42,row,raw)
    assert prod.canonical(st.load(s,42))==prod.canonical(row)
    with pytest.raises(ValueError,match='overwrite'): st.commit(s,42,row,raw)
    p=st.path(s,42)/'fields.npz'; p.write_bytes(raw+b'x')
    with pytest.raises(ValueError,match='raw checksum'): st.load(s,42)
    p.write_bytes(raw)
    rec=st.path(s,42)/'record.json'; e=prod.read_json(rec); e['payload']['samples'][0]['width_normalized']=.99
    rec.write_bytes(prod.canonical(e))
    with pytest.raises(ValueError,match='checkpoint checksum'): st.load(s,42)


def test_promotion_verifies_raw_and_metrics(tmp_path):
    d=design(); s=Schedule('custom',nodes=(.2,.2,.2)); st=prod.Store(tmp_path,d,'sampled')
    seed=next(x for x in d.seeds if not prod.keep_initial(s,x,'sampled'))
    row,raw=fake_compute((d,s,seed,False)); st.commit(s,seed,row,raw)
    assert not (st.path(s,seed)/'fields.npz').exists()
    with pytest.raises(ValueError,match='required raw'): st.load(s,seed,require_raw=True)
    recreated,raw=fake_compute((d,s,seed,True)); recreated['samples'][0]['topology_deviation']+=1
    with pytest.raises(ValueError,match='differs'): st.commit(s,seed,recreated,raw,promote=True)
    recreated,raw=fake_compute((d,s,seed,True)); st.commit(s,seed,recreated,raw,promote=True)
    assert st.load(s,seed,require_raw=True)['initial_raw_retained'] is False


def test_pause_replay_matches_uninterrupted_and_original_algorithm(tmp_path,monkeypatch):
    d=design(); seed=2026; source={'mock':'hash'}
    monkeypatch.setattr(prod,'hashes',lambda:source)
    monkeypatch.setattr(prod,'compute',fake_compute)
    monkeypatch.setattr(prod.Resources,'check',lambda self:None)
    def run(out, stop=False):
        out.mkdir(exist_ok=True)
        store=prod.Store(out,d,'sampled'); resources=prod.Resources(out,1,1)
        with ThreadPoolExecutor(max_workers=2) as pool:
            ev=prod.DiskEvaluator(d,store,pool,2,resources,source)
            if stop:
                original=store.commit
                counter=[0]
                def fail_once(*a,**k):
                    counter[0]+=1
                    if counter[0]==13: raise OSError('injected interrupted checkpoint')
                    return original(*a,**k)
                monkeypatch.setattr(store,'commit',fail_once)
                with pytest.raises(prod.Paused): prod.build_result(d,seed,ev,out)
                assert ev.new>=12
                return ev.new
            r=prod.build_result(d,seed,ev,out)
            r['shortlist_raw_count']=prod.require_finalists(d,store,r,pool,2,resources)
            r['storage']=prod.audit_store(store,ev.seen)
            # Unchanged algorithm: compare each full history to fresh direct DE.
            for arm in prod.ARMS:
                direct=differential_search(d,arm,seed,ev)
                assert prod.canonical(direct)==prod.canonical(next(a for a in r['searches'] if a['arm']==arm))
            return r,ev.new
    partial=tmp_path/'resumed'; completed=run(partial,True)
    resumed,new=run(partial)
    full,total=run(tmp_path/'uninterrupted')
    assert prod.canonical(resumed)==prod.canonical(full)
    assert new+completed==total
    # Replay no computation, including shortlist retention and full history.
    ev=prod.DiskEvaluator(d,prod.Store(partial,d,'sampled'),None,1,None,source,readonly=True)
    r=prod.build_result(d,seed,ev,partial,True)
    assert prod.canonical(r['searches'])==prod.canonical(full['searches'])
    assert prod.require_finalists(d,ev.store,r,None,1,None,readonly=True)==full['shortlist_raw_count']
    assert ev.new==0


def test_resource_stop_before_work(tmp_path,monkeypatch):
    d=design(); jobs=[(d,Schedule('static'),42,True)]
    monkeypatch.setattr(prod.Resources,'check',lambda self:'insufficient RAM')
    with ThreadPoolExecutor(max_workers=1) as pool:
        with pytest.raises(prod.Paused,match='insufficient RAM'):
            prod.dispatch(pool,jobs,1,prod.Resources(tmp_path,1,1),lambda *a:pytest.fail('started job'),'test')


def test_lock_excludes_second_writer(tmp_path):
    with prod.run_lock(tmp_path):
        with pytest.raises(RuntimeError,match='locked'):
            with prod.run_lock(tmp_path): pass
    with prod.run_lock(tmp_path): pass


def test_seed_guard_and_deterministic_retention():
    with pytest.raises(ValueError): prod.compute((design(),Schedule('static'),100,False))
    s=Schedule('custom',nodes=(.1,.2,.3))
    assert prod.keep_initial(s,42,'all')
    assert prod.keep_initial(Schedule('static'),42,'sampled')
    assert prod.keep_initial(s,42,'sampled')==prod.keep_initial(s,42,'sampled')


def test_orphan_staging_not_treated_as_completed(tmp_path):
    st=prod.Store(tmp_path,design(),'sampled'); s=Schedule('static')
    stage=st.path(s,42).parent/'.pending-orphan'; stage.mkdir(parents=True)
    (stage/'record.json').write_text('partial')
    assert st.load(s,42) is None
    row,raw=fake_compute((design(),s,42,True)); st.commit(s,42,row,raw)
    assert (stage/'record.json').exists()
    assert st.load(s,42)['raw_sha256']==row['raw_sha256']


def test_environment_identity_mismatch_refuses_resume(tmp_path,monkeypatch):
    d=design(); out=tmp_path/'run'; out.mkdir()
    monkeypatch.setattr(prod,'identity',lambda *a:{'environment':'changed'})
    prod.atomic_json(out/'manifest.json',{'environment':'original'})
    with pytest.raises(ValueError,match='resume refused'):
        prod.execute(d,2026,out,1,'sampled',True,prod.Resources(out,1,1))
