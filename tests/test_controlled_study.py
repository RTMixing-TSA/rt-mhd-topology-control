"""Phase 4 design tests: accounting and controls, never a required scientific winner."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.integrate import quad
from optimization.controlled_study import (Schedule, StudyDesign, ControlledStudy,
    energy_matched, normalized_schedule, field_diagnostics, summarize, pareto_indices, FACTORS)
from solver_interface.mhd_solver import evaluate_schedule

@pytest.mark.parametrize('kind', list(FACTORS)+['custom'])
def test_exact_cost_against_independent_quadrature(kind):
    s=Schedule(kind,.73) if kind!='custom' else Schedule(kind,nodes=(.11,.51,.25,.8))
    T=1.37
    points={'static':[], 'delayed':[.4], 'pulse':[.25,.65], 'ramp_hold_decay':[.3,.7], 'custom':[1/3,2/3]}[kind]
    expected=quad(lambda t:evaluate_schedule(t,s.peak,kind,T,s.nodes or None)**2,
                  0,T,points=[T*p for p in points],epsabs=1e-12)[0]
    assert s.cost(T)==pytest.approx(expected,abs=1e-12)


def test_normalization_random_and_degenerate():
    rng=np.random.default_rng(42)
    for x in [np.zeros(5),np.ones(5),np.array([0.,1.,0.]),*rng.random((100,5))]:
        s=normalized_schedule(x,.043,1.3)
        assert s.cost(1.3)==pytest.approx(.043,abs=1e-14)
        assert min(s.nodes)>=0
    assert normalized_schedule([1e-300,2e-300],.1,1).cost(1)==pytest.approx(.1)
    for kind in FACTORS:
        assert energy_matched(kind,.04,1.3).cost(1.3)==pytest.approx(.04,abs=1e-14)


def test_homogenization_not_rewarded_and_empty_mask_penalized():
    d=StudyDesign(); y=np.linspace(-1,1,257)
    band=np.broadcast_to((.5*(1+np.tanh(20*y)))[:,None],(257,32))
    flat=np.full_like(band,.5)
    pure=np.zeros_like(band)
    b,h,p=[field_diagnostics(c,d.thresholds) for c in (band,flat,pure)]
    assert b['topology_deviation']==h['topology_deviation']==0
    assert p['topology_deviation']==2
    def stats(r): return summarize([{'time':t,**r} for t in (0.,1.)],d,b['width_normalized'])
    assert stats(b)['violation']==0
    assert stats(h)['violations']['absolute_mixedness_peak']>0
    assert stats(h)['violations']['width_peak']>0
    assert stats(p)['violations']['final_width_low']>0


def test_time_integral_and_transient_constraint():
    d=StudyDesign()
    # Mean of piecewise linear time sequence: 0.5*0.3 + 0.5*0.7 = 0.5 for the triangle.
    rows=[{'time':t,'width_normalized':w,'absolute_mixedness':m,'topology_deviation':b}
          for t,w,m,b in [(0.,.1,.1,0.),(.3,.9,.8,1.),(1.,.1,.1,0.)]]
    s=summarize(rows,d,.1)
    assert s['topology_score']==pytest.approx(.5)
    assert s['mean_width_normalized']==pytest.approx(.5)
    assert s['mean_absolute_mixedness']==pytest.approx(.45)
    assert s['classical_score']==pytest.approx(.475)
    assert s['violations']['width_peak']==pytest.approx(.1)
    assert s['violations']['absolute_mixedness_peak']==pytest.approx(.2)
    assert s['violations']['final_width_low']==0


def test_pareto_against_pairwise_reference():
    rng=np.random.default_rng(9)
    for _ in range(40):
        vals=rng.integers(0,6,(20,3))
        expected=[i for i,a in enumerate(vals) if not any(all(b<=a) and any(b<a) for b in vals)]
        assert pareto_indices(vals)==expected
    assert pareto_indices([[1,2],[1,2],[2,2],[0,3]])==[0,1,3]


def test_seed_split_validation():
    for kwargs in [{'holdout_seeds':(42,)},{'train_seeds':(42,42)},{'train_seeds':()},
                   {'budget':1.},{'thresholds':(.5,.2)},{'max_absolute_mixedness':1.}]:
        with pytest.raises(ValueError): replace(StudyDesign(),**kwargs)


def test_mocked_search_separation_and_worst_case_constraints(monkeypatch):
    d=StudyDesign(); study=ControlledStudy(d); calls=[]
    def trajectory(s,a,seed):
        calls.append(seed)
        # One train seed fails for high peak; other does not. Held-out seeds never queried during search.
        w=.02 if seed==43 and s.peak>.21 else .2
        r={'width_normalized':w,'absolute_mixedness':.1,'topology_deviation':s.peak}
        return {'config':{},'samples':[{'time':t,**r} for t in (0.,1.)]}
    monkeypatch.setattr(study,'trajectory',trajectory)
    bad=study.evaluate(Schedule('static',.3),'train')
    assert not bad['feasible'] and bad['violation']==pytest.approx(.08)
    arms=[study.optimize(a) for a in ('classical','topology_aware')]
    assert set(calls)==set(d.train_seeds)
    assert all(a['best_feasible'] and a['nfev']==len(a['history']) for a in arms)
    assert [r['direction'] for r in arms[0]['history'][:6]]==[r['direction'] for r in arms[1]['history'][:6]]
    for a in arms:
        assert all(r['field_cost']==pytest.approx(d.budget) for r in a['history'])
        rows=study.comparisons(a['best_feasible'],'holdout')
        assert all(r['field_cost']==pytest.approx(d.budget) for r in rows if r['name'].endswith('equal_cost'))
        assert all(r['peak']==pytest.approx(a['best_feasible']['peak']) for r in rows if r['name'].endswith('equal_peak'))
    assert set(calls)==set(d.train_seeds+d.holdout_seeds)


def test_real_solver_smoke_and_reproducibility():
    d=replace(StudyDesign(),grid=(32,33),duration=.15,budget=.006,samples=3,train_seeds=(42,),holdout_seeds=(44,))
    s=energy_matched('static',d.budget,d.duration)
    a=ControlledStudy(d).evaluate(s,'train')
    b=ControlledStudy(d).evaluate(s,'train')
    assert a==b
    assert a['cases'][0]['config']['backend']=='boussinesq_mhd'
    assert a['cases'][0]['samples'][-1]['time']==d.duration
    assert a['field_cost']==pytest.approx(d.budget)
