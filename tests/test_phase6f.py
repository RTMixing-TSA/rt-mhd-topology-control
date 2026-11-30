import os
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
from refinement import phase6f as f, phase6d as da, phase6a as a
from topology_analysis.scale_topology import observation_field, scale_score
from scripts import phase5d_production as prod


def test_decompose_and_event():
    x=np.tile([1,1,1,0],(2,33,1)); y=x.copy(); y[1,4]=[2,3,1,3]
    r=f.decompose(y,[0.,1.]); assert r['integrated_terms']['components']>0 and r['integrated_terms']['contractible_holes']==2*r['integrated_terms']['components']
    assert f.choose_event(x,y)==(1,4,-3)
    assert f.choose_event(x,x)==(1,16,0)
    y[1,4,3]=2
    with pytest.raises(ValueError): f.decompose(y,[0.,1.])


def design():
    from optimization.scale_study import SearchDesign
    return replace(SearchDesign(),samples=2,observation_grid=16)


def test_raw_operator_and_clipping():
    d=design(); x=np.broadcast_to(np.linspace(0,1,17)[:,None],(17,16)).copy()
    for sigma in (0.,1/28,2/28):
        assert np.array_equal(f.raw_observation(x,16,sigma),observation_field(x,grid=16,sigma=sigma))
    x[0,0]=-2e-12; frames=np.stack([x,x]); y=np.clip(x,0,1)
    _,curve=scale_score(y,f.THRESH,grid=d.observation_grid,sigma=d.sigma,connectivity=d.connectivity)
    r=f.clipping(frames,d,{'samples':[{'winding_curve':curve}]*2})
    assert all(sum(row['changed_pixels'])==0 for v in r.values() for row in v)
    assert all(row['raw_curves']==row['clipped_curves'] for v in r.values() for row in v)


def test_morphology_render_and_resume(tmp_path):
    d=design(); x=np.broadcast_to(np.linspace(0,1,17)[:,None],(17,16)).copy(); frames=np.stack([x,x])
    scores={}; tc={}
    for k in f.SCALES:
        g,s,conn,_=da.variants(d)[k]; j,_=scale_score(x,f.THRESH,grid=g,sigma=s,connectivity=conn); scores[k]=j; tc[k]=[j,j]
    r=f.morphology(frames,d,{'scores':scores,'time_curves':tc})
    rows={l:{'scales':r} for l in f.PAIR}; fields={l:frames for l in f.PAIR}
    with prod.run_lock(tmp_path):
        f.manifest(tmp_path,{'test':1}); events=f.render_pair(tmp_path,42,fields,rows,d)
        assert all(v['difference']==0 for v in events.values())
        assert f.render_pair(tmp_path,42,fields,rows,d)==events
        prod.write_checked(tmp_path/'result.json',{'events':events})
        assert prod.read_checked(tmp_path/'result.json')=={'events':events}
    with prod.run_lock(tmp_path): f.manifest(tmp_path,{'test':1})


def test_production_inputs():
    root=os.environ.get('RT_PHASE6F_PRODUCTION');
    if not root: pytest.skip('production parent absent')
    p,q,z,d,lookup=f.load_production(Path(root)); assert len(lookup)==144 and d.grid==512


def test_spectral_inputs():
    root=os.environ.get('RT_PHASE6F_SPECTRAL');
    if not root: pytest.skip('spectral parent absent')
    p,q,z,d,r=f.load_spectral(Path(root)); assert len(r['cases'])==3 and d.grid==512
