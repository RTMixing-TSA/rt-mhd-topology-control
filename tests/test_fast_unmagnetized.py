import numpy as np
import pytest
pytest.importorskip('numba')
from scripts.fast_unmagnetized import FastUnmagnetizedAudit,transport_diffusion
from scripts.validate_nonlinear import AuditedSolver
from solver_interface.mhd_solver import MHDConfig

@pytest.mark.parametrize('n',[32,64])
def test_fast_rhs_agrees_with_original(n):
    s=AuditedSolver(MHDConfig(resolution=(n,n+1),atwood_number=.1)); f=FastUnmagnetizedAudit(s.config)
    rng=np.random.default_rng(99); w=rng.normal(size=s.rho.shape); w[[0,-1]]=0
    state=(s.rho.copy(),w,np.zeros_like(w))
    a=s._rhs(state,0); b=f._rhs(state,0)
    for x,y in zip(a,b): np.testing.assert_allclose(x,y,atol=2e-13,rtol=1e-13)
    np.testing.assert_allclose(s.stages,f.stages,atol=1e-13,rtol=1e-13)

def test_full_trajectory_and_budget_agree():
    cfg=MHDConfig(resolution=(64,65),atwood_number=.1,time_steps=40,seed=43)
    a=AuditedSolver(cfg); b=FastUnmagnetizedAudit(cfg)
    for t in np.linspace(0,1,7):
        a.advance(float(t)); b.advance(float(t))
        for k in ('rho','omega','u','v','psi_m'): np.testing.assert_allclose(getattr(a,k),getattr(b,k),atol=3e-11,rtol=1e-12)
        np.testing.assert_allclose(a.budget,b.budget,atol=2e-12,rtol=1e-12)

def test_accelerator_rejects_magnetized_case():
    with pytest.raises(ValueError): FastUnmagnetizedAudit(MHDConfig(b_field_strength=.2))
