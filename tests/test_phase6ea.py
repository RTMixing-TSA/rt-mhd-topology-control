from pathlib import Path
import io
import os
import numpy as np
import pytest
from refinement import phase6ea as e
from optimization.scale_study import SearchDesign, sample_metrics
from optimization.controlled_study import Schedule, summarize
from solver_interface.mhd_solver import MHDSolver


def small_case():
    d=SearchDesign(grid=32,observation_grid=32)
    s=Schedule('custom',0.,(.1,.2,.3,.2,.1))
    cfg=e.config(d,s,45)
    times=np.linspace(0,1,d.samples)
    fields=np.stack(list(MHDSolver(cfg).run_simulation(times).values()))
    samples=[sample_metrics(x,t,d) for x,t in zip(fields,times)]
    expected=summarize(samples,d.physical_design(),samples[-1]['width_normalized'])
    expected['raw_sha256']='synthetic-parent'
    return d,s,fields,expected


def test_actual_audited_trajectory():
    d,s,fields,expected=small_case()
    r,raw=e.integrate(d,s,45,expected)
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        np.testing.assert_array_equal(z['fields'],fields)
    assert r['summary_match'] and r['steps']>0
    m=e.metrics(r['rows'])
    assert m['max_mass_residual']<1e-11
    assert m['max_magnetic_divergence']<1e-11
    assert m['max_wall_normal_velocity']==0
    assert r['rows'][-1]['viscous_work']<0 and r['rows'][-1]['resistive_work']<0
    assert m['final_energy_residual_fraction']>=0


def test_checkpoint_corruption(tmp_path):
    d,s,fields,expected=small_case()
    r,raw=e.integrate(d,s,45,expected)
    r.update(label='test',seed=45,reference_raw_sha256=expected['raw_sha256'],metrics=e.metrics(r['rows']))
    e.prod.atomic_bytes(tmp_path/'fields.npz',raw)
    e.prod.write_checked(tmp_path/'record.json',r)
    got,f=e.verify_case(tmp_path,d,s,expected,'test')
    np.testing.assert_array_equal(f,fields)
    assert got['summary_match']
    with (tmp_path/'fields.npz').open('ab') as fp: fp.write(b'bad')
    with pytest.raises(ValueError,match='hash mismatch'): e.verify_case(tmp_path,d,s,expected,'test')


def test_guard_and_signed_residual():
    d,s,_,expected=small_case()
    for seed in (42,100,119):
        with pytest.raises(ValueError): e.integrate(d,s,seed,expected)
    r,_=e.integrate(d,s,45,expected)
    rows=r['rows']; rows[-1]['energy_residual']+=.01
    with pytest.raises(ValueError,match='budget arithmetic'): e.metrics(rows)


def test_frozen_inputs():
    root=os.environ.get('RT_PHASE6E_INPUTS')
    if root is None: pytest.skip('set RT_PHASE6E_INPUTS for production summary integration test')
    p,f,z,d,ss,t=e.load_inputs(Path(root))
    assert d.grid==512 and t['identity']['seed']==45 and len(e.LABELS)==3


def test_end_to_end_collection(tmp_path,monkeypatch):
    # Real small-grid integration and checkpoints; synthetic parent and host only.
    from dataclasses import replace
    d,s,fields,expected=small_case()
    d=replace(d,grid=32)
    ss={l:s for l in e.LABELS}; expected={**expected,'seed':45}
    parent={'results':{l:{'cases':[None]*3+[expected]} for l in e.LABELS},
            'manifests':[{'seed':45}], 'selection':{'runner':e.c.source()}}
    p={'source':e.a.normalized_source()}
    monkeypatch.setattr(e,'load_inputs',lambda base:(p,parent,parent,d,ss,{}))
    monkeypatch.setattr(e.c,'host',lambda p:({'python':'test','numpy':'test','scipy':'test','thread_environment':{}},'test-head'))
    monkeypatch.setattr(e.prod,'git',lambda *args:'test-head' if args[0]=='rev-parse' else '')
    monkeypatch.setattr(e.prod.Resources,'check',lambda self:None)
    original_integrate=e.integrate
    r,raw=original_integrate(d,s,45,expected)
    # Exercise actual collector with small fixtures in both grid slots, not full-grid physics.
    monkeypatch.setattr(e,'integrate',lambda *args:(dict(r),raw))
    actual_verify=e.verify_case
    monkeypatch.setattr(e,'verify_case',lambda path,dd,*args:actual_verify(path,d,*args))
    monkeypatch.setattr(e.a,'verified_fields',lambda *args:fields)
    e.run(tmp_path)
    result=e.prod.read_checked(tmp_path/'physical-512-v1'/'seed-45'/'result.json')
    assert len(result['cases'])==6 and len(result['comparisons'])==3
    assert result['identity']['confirmation_gate']=='closed'
