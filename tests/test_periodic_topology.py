"""Independent graph/complement oracle and analytic cylinder topology tests."""
from itertools import product
import numpy as np
import pytest
from topology_analysis.betti_compute import compute_betti_numbers, compute_filtration_curve, threshold_sensitivity_analysis
from topology_analysis.masking import create_mixing_mask, create_plume_mask
from topology_analysis.mixing_metrics import compute_mixing_metrics, compute_phase_topology


def flood_components(mask, connectivity, periodic):
    """Independent pixel graph traversal (no scipy labeling or Euler formula)."""
    ny, nx = mask.shape
    unvisited = set(map(tuple, np.argwhere(mask)))
    components = []
    offsets = [(a,b) for a,b in product(range(-1,2), repeat=2)
               if (a or b) and (connectivity == 2 or abs(a)+abs(b)==1)]
    while unvisited:
        stack = [unvisited.pop()]; comp = set(stack)
        while stack:
            y,x = stack.pop()
            for dy,dx in offsets:
                yy,xx = y+dy,x+dx
                if periodic: xx %= nx
                q = (yy,xx)
                if q in unvisited:
                    unvisited.remove(q); comp.add(q); stack.append(q)
        components.append(comp)
    return components


def oracle(mask, connectivity, periodic):
    # Embed cylinder in a plane as annulus. Its two complementary caps
    # remain separate unless a background path connects them. The padded
    # rows represent those caps. For a rectangle the exterior is one region.
    fg = flood_components(mask, connectivity, periodic)
    padded = np.pad(mask, ((1,1),(0,0) if periodic else (1,1)), constant_values=False)
    bg = flood_components(~padded, 3-connectivity, periodic)
    return len(fg), len(bg)-1


@pytest.mark.parametrize('connectivity',[1,2])
@pytest.mark.parametrize('periodic',[False,True])
def test_exhaustive_small_masks(connectivity, periodic):
    # Exhaust all 512 possible 3x3 configurations, including diagonal contacts.
    for bits in product([False,True], repeat=9):
        m = np.array(bits).reshape(3,3)
        expected = oracle(m, connectivity, periodic)
        result = compute_betti_numbers(m, connectivity, periodic_x=periodic)
        assert (result['betti_0'],result['betti_1']) == expected, (m,connectivity,periodic)
        assert result['euler_characteristic'] == expected[0]-expected[1]


@pytest.mark.parametrize('connectivity',[1,2])
def test_roll_invariance_and_random_oracle(connectivity):
    rng = np.random.default_rng(321)
    for p in [.1,.3,.5,.7,.9]:
        for _ in range(12):
            m = rng.random((9,13)) < p
            t = compute_betti_numbers(m, connectivity, periodic_x=True)
            assert (t['betti_0'],t['betti_1']) == oracle(m,connectivity,True)
            for shift in [1,5,12]:
                assert t == compute_betti_numbers(np.roll(m,shift,axis=1),connectivity,periodic_x=True)


def test_wrapping_shapes():
    m = np.zeros((9,12),bool)
    m[3:6,[0,1,10,11]]=1 # seam-crossing disk
    assert compute_betti_numbers(m)['betti_0']==2
    assert compute_betti_numbers(m,periodic_x=True)==dict(betti_0=1,betti_1=0,euler_characteristic=1)
    m[3:6,:]=1 # band around cylinder
    assert compute_betti_numbers(m,periodic_x=True)==dict(betti_0=1,betti_1=1,euler_characteristic=0)
    m[4,0]=0 # contractible hole crossing seam, plus winding cycle
    assert compute_betti_numbers(m,periodic_x=True)==dict(betti_0=1,betti_1=2,euler_characteristic=-1)
    m[:]=1
    assert compute_betti_numbers(m,periodic_x=True)['betti_1']==1
    m[:]=0; m[1,:]=1; m[-2,:]=1
    assert compute_betti_numbers(m,periodic_x=True)==dict(betti_0=2,betti_1=2,euler_characteristic=0)
    m[:]=0; m[0,2]=1; m[-1,2]=1
    assert compute_betti_numbers(m,periodic_x=True)['betti_0']==2 # no vertical wrap


def test_periodic_component_filter():
    c=np.zeros((8,10)); c[3,0]=c[3,-1]=.5
    assert create_mixing_mask(c,min_component_pixels=2).sum()==0
    assert create_mixing_mask(c,min_component_pixels=2,periodic_x=True).sum()==2


def test_curves_and_sensitivity_are_roll_invariant():
    c=np.random.default_rng(10).random((18,25)); shifted=np.roll(c,7,axis=1)
    assert compute_filtration_curve(c,periodic_x=True)==compute_filtration_curve(shifted,periodic_x=True)
    a=threshold_sensitivity_analysis(c,periodic_x=True)
    b=threshold_sensitivity_analysis(shifted,periodic_x=True)
    assert a.equals(b)


def test_homogenization_not_distinguishable_by_betti_alone():
    y=np.linspace(-1,1,129); c=np.repeat((.5*(1+np.tanh(y/.08)))[:,None],64,axis=1)
    uniform=np.full_like(c,.5)
    assert compute_betti_numbers(create_mixing_mask(c),periodic_x=True)==compute_betti_numbers(create_mixing_mask(uniform),periodic_x=True)
    thin=compute_mixing_metrics(c,periodic_x=True); full=compute_mixing_metrics(uniform,periodic_x=True)
    assert thin['absolute_mixedness'] < .1 and full['absolute_mixedness']==pytest.approx(1)
    assert thin['mixing_width'] == pytest.approx(.24, abs=1e-8) and full['mixing_width']==pytest.approx(3)
    assert compute_phase_topology(c,periodic_x=True)['heavy']['betti_0']==1
    assert compute_phase_topology(uniform,periodic_x=True)['heavy']['betti_0']==0
    assert compute_phase_topology(uniform,periodic_x=True)['light']['betti_0']==0
    assert create_plume_mask(uniform).sum()==0


def test_periodic_interface_proxy_translation_and_analytic_limit():
    # sinusoidal concentration: normalized TV = 4*a (one period over Lx=2).
    for nx in [32,64,128]:
        x=np.arange(nx)*2/nx; c=np.repeat((.5+.2*np.sin(np.pi*x))[None,:],17,axis=0)
        a=compute_mixing_metrics(c,periodic_x=True)
        b=compute_mixing_metrics(np.roll(c,9,axis=1),periodic_x=True)
        assert a['interface_length']==pytest.approx(b['interface_length'],abs=1e-14)
        # Integral over y length 2 divided by Lx=2 -> 4*a.
        assert a['interface_length']==pytest.approx(.8,rel=.02)


def test_optimizer_and_sweep_use_periodic_domain(monkeypatch):
    """Isolate integration from PDE runtime: both callers see a wrapping band."""
    import optimization.schedule_optimizer as opt
    import scripts.generate_publication as pub
    c=np.zeros((12,12)); c[5:7]=.5; c[7:]=1
    class FakeSolver:
        def __init__(self, config): pass
        def run_simulation(self, save_times): return {float(t): c.copy() for t in save_times}
        def generate_density_field(self, time_t): return c.copy()
        def evaluate_b_field(self, time_t): return 0.
    monkeypatch.setattr(opt,'MHDSolver',FakeSolver)
    monkeypatch.setattr(pub,'MHDSolver',FakeSolver)
    out=opt.TopologyOptimizer(time_steps=3,resolution=(12,12)).evaluate_schedule([0.],schedule_name='no_field')
    assert out['total_betti']==6 and out['final_betti_1']==1
    df=pub.generate_parameter_sweep_dataset(resolution=(12,12),atwood_numbers=(.1,),protocols=('static',),b_max_values=(0,),save_csv=False)
    assert df.iloc[0]['betti_1']==1
    assert df.iloc[0]['integrated_betti_1']==pytest.approx(.9)
