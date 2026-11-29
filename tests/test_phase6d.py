from dataclasses import replace
import numpy as np
import pytest
from refinement import phase6d as d
from optimization.scale_study import SearchDesign, sample_metrics


def test_variants_and_replay():
    design=replace(SearchDesign(),samples=2)
    times=np.array([0.,1.])
    y=np.linspace(-1,1,33)[:,None]
    field=np.broadcast_to((1+np.tanh(28*y))/2,(33,32)).copy()
    fields=np.stack([field,field])
    records=[sample_metrics(c,t,design) for c,t in zip(fields,times)]
    summary,scores,curves=d.diagnose(fields,times,design,records,records[-1]['width_normalized'])
    assert len(scores)==8 and all(v==0 for v in scores.values())
    assert summary['topology_score']==0 and all(len(v)==2 for v in curves.values())
    records[0]['winding_curve'][0]=(2,1,1,1)
    with pytest.raises(ValueError,match='exact replay differs'):
        d.diagnose(fields,times,design,records,records[-1]['width_normalized'])


def test_actual_frozen_inputs():
    import os
    from pathlib import Path
    base=os.getenv('RT_PHASE6C_DATA')
    if not base: pytest.skip('set RT_PHASE6C_DATA')
    p,q,z,design,ss=d.load_inputs(Path(base))
    assert len(q['labels'])==18 and z['trajectories']==144
    assert design.seeds==tuple(range(42,50))
    assert len(d.variants(design))==8


def test_all_contrasts():
    labels=['classical_1','topology_aware_1','pulse','no_field']
    rows=[{'label':l,'seed':s,'scores':{'primary':v}} for l,v in zip(labels,[.2,.1,.3,.4]) for s in range(42,50)]
    r=d.compare_all(rows,labels)['primary']
    assert len(r['contrasts'])==2
    assert r['contrasts']['classical_1__vs__topology_aware_1']['positive']==8
    assert r['contrasts']['classical_1__vs__topology_aware_1']['mean']==pytest.approx(.1)


def test_raw_worker_and_corruption(tmp_path):
    import io
    from dataclasses import asdict
    from scripts import phase5d_production as prod
    from scripts.phase5c_search import config
    from optimization.controlled_study import Schedule, summarize
    design=replace(SearchDesign(),grid=512,samples=2)
    times=np.array([0.,1.]); y=np.linspace(-1,1,513)[:,None]
    field=np.broadcast_to((1+np.tanh(28*y))/2,(513,512)).copy()
    fields=np.stack([field,field]); records=[sample_metrics(c,t,design) for c,t in zip(fields,times)]
    buf=io.BytesIO(); np.savez_compressed(buf,times=times,fields=fields); raw=buf.getvalue()
    s=Schedule('static'); seed=42; path=prod.trajectory_path(s,seed).as_posix()
    row={'path':path,'seed':seed,'config':asdict(config(design,s,seed)),'schedule':asdict(s),
         'raw_sha256':prod.digest(raw),'raw_bytes':len(raw),'samples':records,'seconds':0.,'initial_raw_retained':True}
    store=prod.Store(tmp_path/'seed-42',design,'all'); store.commit(s,seed,row,raw)
    expected={**summarize(records,design.physical_design(),records[-1]['width_normalized']),
              'seed':seed,'trajectory':path,'raw_sha256':row['raw_sha256']}
    result=d.worker((tmp_path,'no_field',seed,s,design,expected))
    assert result['scores']['primary']==expected['topology_score']==0
    (store.path(s,seed)/'fields.npz').write_bytes(raw+b'x')
    with pytest.raises(ValueError,match='raw checksum mismatch'):
        d.worker((tmp_path,'no_field',seed,s,design,expected))
