import os
from pathlib import Path
import numpy as np
import pytest
from refinement import phase6ec as ec, phase6eb as e
from optimization.scale_study import SearchDesign
from optimization.controlled_study import Schedule


def test_frozen_inputs():
    root=os.environ.get('RT_PHASE6E_INPUTS')
    if not root: pytest.skip('set RT_PHASE6E_INPUTS for actual summary integration test')
    p,q,z,d,ss,parent=ec.load_inputs(Path(root))
    assert d.grid==512 and len(parent['cases'])==9


def test_collection_resume_and_corruption(tmp_path,monkeypatch):
    d=SearchDesign(grid=64,samples=3,observation_grid=32)
    ss=dict(zip(ec.LABELS,[Schedule('static'),Schedule('custom',nodes=(.1,.2,.3,.2,.1)),Schedule('custom',nodes=(.2,.3,.2,.1,0.))]))
    x=np.linspace(-1,1,64,endpoint=False); y=np.linspace(-1,1,65)[:,None]
    f=.5*(1+np.tanh(28*(y-.05*np.sin(3*np.pi*x)))); f[0]=0; f[-1]=1
    fields=np.stack([f]*3); old={l:fields for l in ec.LABELS}
    original={l:{'seed':45,'raw_sha256':l,'topology_score':.1} for l in ec.LABELS}
    z={'results':{l:{'cases':[None]*3+[original[l]]} for l in ec.LABELS}}
    p={'source':ec.a.normalized_source()}; q={'runner':ec.c.source()}
    monkeypatch.setattr(ec,'PREVIOUS',(32,96)); monkeypatch.setattr(ec,'MODES',((64,192),))
    monkeypatch.setattr(ec.c,'host',lambda p:({'python':'test','numpy':'test','scipy':'test','thread_environment':{}},'test-head'))
    monkeypatch.setattr(ec.a,'verified_fields',lambda *args:fields)
    monkeypatch.setattr(ec.prod,'git',lambda *args:'test-head' if args[0]=='rev-parse' else '')
    monkeypatch.setattr(ec.prod.Resources,'check',lambda self:None)
    parent_dir=tmp_path/'spectral-v1'/'seed-45'
    parent=e.campaign(parent_dir,{'test':True},d,ss,old,original,(ec.PREVIOUS,))
    monkeypatch.setattr(ec,'load_inputs',lambda base:(p,q,z,d,ss,parent))
    ec.run(tmp_path)
    out=tmp_path/'spectral-refinement-v1'/'seed-45'; result=ec.prod.read_checked(out/'result.json')
    assert len(result['cases'])==3 and len(result['refinement']['cases'])==3
    assert result['identity']['confirmation_gate']=='closed'
    assert result['refinement']['kind']=='spatial_and_timestep'
    assert result['refinement']['contrast']['exploratory_only']
    def no_run(*args): raise AssertionError('unexpected reintegration')
    monkeypatch.setattr(e,'integrate',no_run); ec.run(tmp_path)
    path=out/'64-192--no_field'/'fields.npz'; raw=path.read_bytes(); path.write_bytes(raw+b'bad')
    with pytest.raises(ValueError,match='raw hash mismatch'): ec.run(tmp_path)
    path.write_bytes(raw)
    path=parent_dir/'32-96--no_field'/'fields.npz'; path.write_bytes(path.read_bytes()+b'bad')
    with pytest.raises(ValueError,match='parent raw hash mismatch'): ec.run(tmp_path)
