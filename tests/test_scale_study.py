from dataclasses import replace
import numpy as np
import pytest
from optimization.controlled_study import Schedule,normalized_schedule
from optimization.scale_study import SearchDesign,aggregate,differential_search,sample_metrics,search_value,CONFIRM_SEEDS
from scripts.phase5c_refine import grid_comparison,full_sampling
from scripts.phase5c_search import config


def test_reserved_seeds_never_allowed():
    with pytest.raises(ValueError): SearchDesign(seeds=(42,CONFIRM_SEEDS[0]))
    with pytest.raises(ValueError): config(SearchDesign(),Schedule('static'),100)


def mock_eval(schedules):
    return {s:{'schedule':{'kind':s.kind,'amplitude':s.amplitude,'nodes':s.nodes},'peak':s.peak,'field_cost':s.cost(1),
               'classical_score':float(s.nodes[0]),'topology_score':float(s.nodes[-1]),'topology_aware_score':float(s.nodes[0]+s.nodes[-1]),
               'feasible':True,'violation':0.} for s in schedules}


def test_paired_fixed_budget_and_determinism():
    d=SearchDesign(population=5,generations=3,seeds=(42,43))
    a=differential_search(d,'classical',2026,mock_eval)
    b=differential_search(d,'topology_aware',2026,mock_eval)
    assert a==differential_search(d,'classical',2026,mock_eval)
    assert a['nfev']==b['nfev']==20
    assert [r['direction'] for r in a['history'][:5]]==[r['direction'] for r in b['history'][:5]]
    for arm in (a,b):
        for r in arm['history']:
            assert r['field_cost']==pytest.approx(.04,abs=1e-14)
        assert len({tuple(r['schedule']['nodes']) for r in arm['shortlist']})==len(arm['shortlist'])
        assert arm['best_feasible']['search_value']==min(r['search_value'] for r in arm['history'] if r['status']=='evaluated')


def test_feasibility_prioritized_even_for_huge_scores():
    good={'status':'evaluated','feasible':True,'classical_score':1e6}
    bad={'status':'evaluated','feasible':False,'violation':.001,'classical_score':0}
    assert search_value(good,'classical')<search_value(bad,'classical')


def test_aggregate_uses_worst_seed_and_preserves_references():
    d=SearchDesign(seeds=(42,43))
    def case(w):
        return {'samples':[{'time':t,'width_normalized':w,'absolute_mixedness':.1,'topology_deviation':.2} for t in (0,1)],'path':'test','raw_sha256':'x'}
    out=aggregate(Schedule('static',.2),{42:case(.3),43:case(.1)},{42:case(.5),43:case(.5)},d)
    assert not out['feasible']; assert out['violation']==pytest.approx(.15)
    assert out['topology_score']==pytest.approx(.2)
    assert out['classical_score']==pytest.approx(.15)
    with pytest.raises(ValueError): aggregate(Schedule('static'),{42:case(.3)},{42:case(.5)},d)


def test_analytic_band_vs_ring_and_homogenization():
    n=64; x=np.linspace(-1,1,n,endpoint=False)[None,:]; y=np.linspace(-1,1,n+1)[:,None]
    d=SearchDesign(grid=n,observation_grid=128,sigma=0.)
    band=np.broadcast_to(.5*(1+np.tanh(10*y)),(n+1,n)).copy()
    uniform=np.full_like(band,.5)
    b=sample_metrics(band,0,d); u=sample_metrics(uniform,0,d)
    assert b['topology_deviation']==u['topology_deviation']==0
    assert b['absolute_mixedness']<.2; assert u['absolute_mixedness']==pytest.approx(1.)
    with pytest.raises(ValueError): sample_metrics(uniform+1,0,d)


def test_nested_grid_screen_independently():
    def f(n):
        x=np.arange(n)*2/n-1; y=np.linspace(-1,1,n+1)[:,None]
        return np.stack([.5+.1*np.cos(np.pi*x)*np.cos(np.pi*y)]*2)
    a={'final_width_normalized':.2,'topology_score':.1}; b={'final_width_normalized':.201,'topology_score':.2}
    r=grid_comparison(f(32),f(64),a,b)
    assert r['max_field_rms']==pytest.approx(0,abs=1e-15)
    assert r['passed']=={'field':True,'width':True,'topology':False}
    import json
    assert json.loads(json.dumps(r))['passed']==r['passed']
    with pytest.raises(ValueError): grid_comparison(f(32),f(48),a,b)


def test_constant_field_full_diagnostic_protocol():
    # Homogeneous scalar is topology-zero on the periodic cylinder, at any observation scale.
    d=SearchDesign(grid=32)
    f=np.full((49,33,32),.5)
    r=full_sampling(f,d)
    assert r['primary']==0
    assert all(r['passed'].values())
    assert all(x['score']==0 for x in r['scales'])
