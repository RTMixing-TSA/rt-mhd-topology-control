import os
from pathlib import Path
import numpy as np
import pytest
from refinement import phase6eb as e
from optimization.scale_study import SearchDesign
from optimization.controlled_study import Schedule


def test_bounds_disclosure():
    d=SearchDesign(grid=32,samples=3,observation_grid=32)
    f=np.full((3,33,32),.5); f[1,0,0]=-.01; f[2,-1,-1]=1.02
    before=f.copy(); r=e.diagnose(f,d)
    np.testing.assert_array_equal(f,before)
    assert not r['bounds_pass'] and r['diagnostic_input']=='clipped_copy_exploratory'
    assert r['max_clip_abs']==pytest.approx(.02) and r['min_c']==-.01
    assert r['max_outside_fraction']>0


def test_end_to_end_collection_resume_and_corruption(tmp_path,monkeypatch):
    d=SearchDesign(grid=64,samples=3,observation_grid=32)
    ss=dict(zip(e.LABELS,[Schedule('static'),Schedule('custom',nodes=(.1,.2,.3,.2,.1)),Schedule('custom',nodes=(.2,.3,.2,.1,0.))]))
    x=np.linspace(-1,1,64,endpoint=False); y=np.linspace(-1,1,65)[:,None]
    f=.5*(1+np.tanh(28*(y-.05*np.sin(3*np.pi*x)))); f[0]=0;f[-1]=1
    fields=np.stack([f]*3); original={l:{'seed':45,'raw_sha256':l,'topology_score':.1} for l in e.LABELS}
    z={'results':{l:{'cases':[None]*3+[original[l]]} for l in e.LABELS}}
    p={'source':e.a.normalized_source()}; q={'runner':e.c.source()}
    monkeypatch.setattr(e,'MODES',((32,96),(64,192),(64,384)))
    monkeypatch.setattr(e,'load_inputs',lambda base:(p,q,z,d,ss))
    monkeypatch.setattr(e.c,'host',lambda p:({'python':'test','numpy':'test','scipy':'test','thread_environment':{}},'test-head'))
    monkeypatch.setattr(e.a,'verified_fields',lambda *args:fields)
    monkeypatch.setattr(e.prod,'git',lambda *args:'test-head' if args[0]=='rev-parse' else '')
    monkeypatch.setattr(e.prod.Resources,'check',lambda self:None)
    e.run(tmp_path)
    out=tmp_path/'spectral-v1'/'seed-45'; result=e.prod.read_checked(out/'result.json')
    assert len(result['cases'])==9 and len(result['comparisons'])==6 and len(result['contrasts'])==3
    assert result['identity']['confirmation_gate']=='closed'
    def no_run(*args): raise AssertionError('unexpected reintegration')
    monkeypatch.setattr(e,'integrate',no_run); e.run(tmp_path)
    with (out/'32-96--no_field'/'fields.npz').open('ab') as fp: fp.write(b'bad')
    with pytest.raises(ValueError,match='raw hash mismatch'): e.run(tmp_path)


def test_frozen_inputs():
    root=os.environ.get('RT_PHASE6E_INPUTS')
    if not root: pytest.skip('set RT_PHASE6E_INPUTS')
    p,q,z,d,ss=e.load_inputs(Path(root)); assert d.grid==512 and all(l in ss for l in e.LABELS)
