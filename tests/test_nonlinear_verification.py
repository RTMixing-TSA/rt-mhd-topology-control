"""Small checks of the Phase 2 diagnostic harness, not hypothesis tests."""
import numpy as np
import pytest
from scripts.validate_nonlinear import AuditedSolver, boundary_flux, energy, integral, rates
from solver_interface.mhd_solver import MHDConfig, MHDSolver


def cfg(**kw):
    args=dict(resolution=(32,33),atwood_number=.25,b_field_strength=.6,
              b_field_schedule='pulse',t_end=.3)
    args.update(kw)
    return MHDConfig(**args)


def test_audit_does_not_modify_solution_or_budget_with_output_sampling():
    a=AuditedSolver(cfg()); b=AuditedSolver(cfg()); plain=MHDSolver(cfg())
    a.advance(.27)
    for t in (0,.017,.041,.077,.155,.27): b.advance(t)
    plain.generate_density_field(.27)
    for name in ('rho','omega','psi_m'):
        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))
        np.testing.assert_array_equal(getattr(a,name),getattr(plain,name))
    np.testing.assert_allclose(a.budget,b.budget,atol=1e-14,rtol=0)
    assert a.steps==b.steps


def test_scalar_flux_balance_with_nonzero_wall_exchange():
    s=AuditedSolver(cfg())
    rng=np.random.default_rng(4)
    c=rng.uniform(.1,.9,s.rho.shape); c[0]=0; c[-1]=1
    # Nontrivial wall-adjacent velocity; don't assume an impermeable
    # numerical interior control-volume boundary at a half-cell offset.
    phi=.02*np.sin(2*np.pi*s.grid_x)*np.sin(np.pi*(s.grid_y+1)/2)
    phi[[0,-1]]=0
    s.rho=c; s.omega=-s._laplacian(phi); s._solve_streamfunction_and_velocity()
    drho=s._rhs((s.rho,s.omega,s.psi_m),.6)[0]
    flux=boundary_flux(s)
    assert flux[2]>0
    assert integral(s,drho)==pytest.approx(flux[0]+flux[1],abs=1e-13)
    m0=integral(s,s.rho); s.advance(.025)
    assert integral(s,s.rho)-m0==pytest.approx(sum(s.budget[:2]),abs=1e-12)


def test_discrete_energy_matches_independent_edge_gradient_quadrature():
    s=MHDSolver(cfg())
    x,y=s.grid_x,s.grid_y
    phi=.2*np.cos(2*np.pi*x)*np.sin(np.pi*(y+1)/2)
    psi=.1*np.sin(np.pi*x)*np.sin(np.pi*(y+1))
    phi[[0,-1]]=0; psi[[0,-1]]=0
    s.omega=-s._laplacian(phi); s.psi_m=psi; s._solve_streamfunction_and_velocity()
    def edge(q):
        return .5*s.dx*s.dy*(np.sum(((np.roll(q,-1,axis=1)-q)/s.dx)**2)+np.sum((np.diff(q,axis=0)/s.dy)**2))
    np.testing.assert_allclose(energy(s)[:2],[edge(phi),edge(psi)],rtol=1e-13,atol=1e-13)
    assert rates(s)[0]<0 and rates(s)[1]<0


def test_viscoresistive_aligned_mode_against_continuum_decay():
    # A=0, B0=0; phi and psi proportional to same Laplace eigenmode,
    # so continuum nonlinear advection and Lorentz torque vanish.
    # Finite viscosity/resistivity produce equal exponential decay.
    errors=[]
    for n in (32,64):
        s=MHDSolver(cfg(resolution=(n,n+1),atwood_number=0.,b_field_strength=0.,
                        reynolds_number=100.,magnetic_prandtl=1.))
        k,l=np.pi,np.pi/2
        mode=np.cos(k*s.grid_x)*np.sin(l*(s.grid_y+1)); mode[[0,-1]]=0
        s.omega=-s._laplacian(.02*mode); s.psi_m=.01*mode; s._solve_streamfunction_and_velocity()
        t=.25; s.generate_density_field(t)
        decay=np.exp(-(k*k+l*l)*t/100)
        errs=[np.sqrt(np.mean((q-target*mode*decay)**2))/target for q,target in ((s.phi,.02),(s.psi_m,.01))]
        errors.append(max(errs))
    print('aligned nonlinear decay normalized RMS errors:',errors)
    assert errors[1]<errors[0] and errors[1]<.005
