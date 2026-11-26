"""Phase 1 regression tests. These do not enforce a favorable topology outcome."""
import numpy as np
import pytest
from solver_interface.mhd_solver import MHDConfig, MHDSolver


def config(**kwargs):
    defaults = dict(resolution=(48, 49), atwood_number=0.1, time_steps=100,
                    multimode_perturbation=False, perturbation_mode=2)
    defaults.update(kwargs)
    return MHDConfig(**defaults)


def test_flat_interface_is_independent_of_applied_field():
    from scipy.linalg import expm
    outputs = []
    for b in (0., 1.):
        s = MHDSolver(config(base_perturbation_amplitude=0., b_field_strength=b))
        # Exact solution of the independent 1D semidiscrete Dirichlet heat equation.
        n = s.ny-2
        L = (np.diag(-2*np.ones(n)) + np.diag(np.ones(n-1),1) + np.diag(np.ones(n-1),-1))/s.dy**2
        steady = (s.grid_y[:,0]+1)/2
        exact = steady[1:-1] + expm(.15*L/s.config.peclet_number) @ (s.rho[1:-1,0]-steady[1:-1])
        outputs.append(s.generate_density_field(.15))
        np.testing.assert_allclose(outputs[-1][1:-1], np.broadcast_to(exact[:,None],(n,s.nx)), atol=2e-9, rtol=0)
        assert np.max(np.abs(s.omega)) < 1e-12
        assert np.max(np.abs(s.psi_m)) < 1e-12
        assert np.max(np.abs(s.v)) < 1e-12
    np.testing.assert_allclose(*outputs, atol=2e-9, rtol=0)


def test_density_rhs_is_only_transport_and_diffusion():
    s = MHDSolver(config())
    rng = np.random.default_rng(5)
    omega = rng.normal(size=s.rho.shape); omega[[0,-1]] = 0
    psi = rng.normal(scale=.001, size=s.rho.shape); psi[[0,-1]] = 0
    state = (s.rho.copy(), omega, psi)
    a = s._rhs(state, 0.)[0]
    b = s._rhs(state, 1.)[0]
    np.testing.assert_array_equal(a,b)


def test_poisson_and_divergence_consistency():
    s = MHDSolver(config())
    phi = np.cos(2*np.pi*s.grid_x)*np.sin(np.pi*(s.grid_y+1)/2)
    phi[[0,-1]] = 0
    s.omega = -s._laplacian(phi)
    s.psi_m = .3*phi
    s._solve_streamfunction_and_velocity()
    np.testing.assert_allclose(s.phi, phi, atol=5e-14, rtol=0)
    d = s.get_state_diagnostics()
    assert d['max_divergence'] < 1e-12
    assert d['max_magnetic_divergence'] < 1e-12


def test_alfven_wave_restoring_sign_frequency_and_damping():
    # Small standing mode; A=0 isolates magnetic/velocity coupling.
    # Independent discrete Fourier prediction: omega_A=B*sin(k*dx)/dx.
    # Equal nu=eta gives a common exp(-nu*lambda*t) envelope.
    s = MHDSolver(config(atwood_number=0., b_field_strength=.7,
                         reynolds_number=1e6, peclet_number=1e6))
    x,y = s.grid_x,s.grid_y
    k = 2*np.pi; ky = np.pi/2; amp = 1e-5
    basis = np.cos(k*x)*np.sin(ky*(y+1)); basis[[0,-1]]=0
    sinbasis = np.sin(k*x)*np.sin(ky*(y+1)); sinbasis[[0,-1]]=0
    s.omega = -s._laplacian(amp*basis)
    s._solve_streamfunction_and_velocity()
    wave = .7*np.sin(k*s.dx)/s.dx
    lam = 4*np.sin(k*s.dx/2)**2/s.dx**2 + 4*np.sin(ky*s.dy/2)**2/s.dy**2
    def proj(a, basis): return np.sum(a*basis)/np.sum(basis*basis)/amp
    t = np.pi/(2*wave)
    s.generate_density_field(t)
    assert abs(proj(s.phi,basis)) < .005
    assert proj(s.psi_m,sinbasis) == pytest.approx(-np.exp(-lam*t/1e6), abs=.005)
    t2 = np.pi/wave
    s.generate_density_field(t2)
    assert proj(s.phi,basis) == pytest.approx(-np.exp(-lam*t2/1e6), abs=.005)
    assert abs(proj(s.psi_m,sinbasis)) < .005


def test_nonlinear_lorentz_term_converges_to_manufactured_analytic_torque():
    errs=[]
    for n in (32,64,128):
        s=MHDSolver(config(resolution=(n,n+1),atwood_number=0.))
        x,y=s.grid_x,s.grid_y; k=np.pi; l=np.pi/2
        p=np.sin(k*x)*np.sin(l*(y+1)); q=.2*np.cos(2*k*x)*np.sin(2*l*(y+1))
        psi=p+q; psi[[0,-1]]=0
        px=k*np.cos(k*x)*np.sin(l*(y+1)); py=l*np.sin(k*x)*np.cos(l*(y+1))
        qx=-.4*k*np.sin(2*k*x)*np.sin(2*l*(y+1)); qy=.4*l*np.cos(2*k*x)*np.cos(2*l*(y+1))
        lam=k*k+l*l; lam2=4*lam; b=.4
        # (b + psi_y)*j_x - psi_x*j_y; independent analytic derivatives.
        exact=(b+py+qy)*(lam*px+lam2*qx)-(px+qx)*(lam*py+lam2*qy)
        got=s._rhs((s.rho,np.zeros_like(psi),psi),b)[1]
        errs.append(np.sqrt(np.mean((got[1:-1]-exact[1:-1])**2)))
    print(f"manufactured Lorentz RMS errors: {errs}; refinement ratios: {errs[0]/errs[1]:.4f}, {errs[1]/errs[2]:.4f}")
    assert errs[0]/errs[1] > 3.5 and errs[1]/errs[2] > 3.5, errs


@pytest.mark.parametrize('protocol,nodes', [('static',None),('pulse',None),('custom',(.2,.7,.1))])
def test_diagnostic_sampling_does_not_change_trajectory(protocol,nodes):
    cfg=config(b_field_strength=.8,b_field_schedule=protocol,custom_schedule_nodes=nodes,t_end=.35)
    a,b=MHDSolver(cfg),MHDSolver(cfg)
    a.generate_density_field(.31)
    b.run_simulation([.013,.057,.101,.179,.243,.31])
    for name in ('rho','omega','psi_m','u','v'):
        np.testing.assert_allclose(getattr(a,name),getattr(b,name),atol=1e-12,rtol=0)
    a.generate_density_field(.35); b.generate_density_field(.35)
    np.testing.assert_allclose(a.rho,b.rho,atol=1e-12,rtol=0)


def test_initial_conditions_are_grid_independent_on_shared_nodes():
    a=MHDSolver(config(resolution=(32,33),multimode_perturbation=True))
    b=MHDSolver(config(resolution=(64,65),multimode_perturbation=True))
    np.testing.assert_allclose(a.rho,b.rho[::2,::2],atol=2e-15,rtol=0)
    assert not a.omega.any() and not b.omega.any()


@pytest.mark.parametrize('field',[0.,.25])
def test_linear_rt_growth_against_finite_layer_eigenproblem(field):
    """Independent inviscid, finite-layer linear normal-mode prediction.

    Small amplitude, high Re/Pe, smooth layer, rigid walls, horizontal field.
    The generalized eigenproblem is for the vertical mode of the streamfunction.
    """
    from scipy.linalg import eigh
    s=MHDSolver(config(resolution=(64,97),atwood_number=.1,b_field_strength=field,
                       reynolds_number=1e7,peclet_number=1e7,interface_sharpness=10.,
                       base_perturbation_amplitude=0.,perturbation_mode=1))
    y=s.grid_y[1:-1,0]; k=np.pi; n=len(y); g=s.config.gravity; A=s.config.atwood_number
    c0prime=.5*s.config.interface_sharpness/np.cosh(s.config.interface_sharpness*y)**2
    # Independent vertical FD Helmholtz operator and continuum horizontal k.
    K=(np.diag(2*np.ones(n))-np.diag(np.ones(n-1),1)-np.diag(np.ones(n-1),-1))/s.dy**2+k*k*np.eye(n)
    eigenvalues,eigenvectors=eigh(np.diag(2*A*g*k*k*c0prime),K,subset_by_index=[n-1,n-1])
    gamma=np.sqrt(eigenvalues[0]-field**2*k*k)
    f=np.pad(eigenvectors[:,0],1); f=f/np.max(np.abs(f)); amp=1e-5
    x=s.grid_x
    phi=amp*f[:,None]*np.cos(k*x)
    displacement=-amp*k/gamma*f[:,None]*np.sin(k*x)
    s.rho=.5*(1+np.tanh(s.config.interface_sharpness*(s.grid_y+displacement)))
    s.rho[0]=0; s.rho[-1]=1
    s.omega=-s._laplacian(phi)
    s.psi_m=field*displacement
    s._solve_streamfunction_and_velocity()
    initial=np.sum(s.phi*phi)/np.sum(phi*phi)
    t=.3
    s.generate_density_field(t)
    final=np.sum(s.phi*phi)/np.sum(phi*phi)
    measured=np.log(final/initial)/t
    print(f"linear RT B={field}: reference gamma={gamma:.8f}, measured={measured:.8f}, relative error={abs(measured/gamma-1):.4%}")
    assert measured == pytest.approx(gamma,rel=.035), (measured,gamma)


def test_zero_field_and_out_of_order_requests():
    s=MHDSolver(config(b_field_strength=0.))
    direct=s.generate_density_field(.12)
    assert not s.psi_m.any()
    s.generate_density_field(.2)
    np.testing.assert_allclose(s.generate_density_field(.12),direct,atol=1e-12,rtol=0)
    assert not s.psi_m.any()
    assert s.current_time == pytest.approx(.12)
    assert np.all(s.rho[0]==0) and np.all(s.rho[-1]==1)
    assert np.all(s.v[[0,-1]]==0)


def test_transport_of_uniform_field_has_no_spurious_source():
    s=MHDSolver(config())
    phi=.1*np.sin(2*np.pi*s.grid_x)*np.sin(np.pi*(s.grid_y+1)/2)
    phi[[0,-1]]=0
    s.omega=-s._laplacian(phi)
    s._solve_streamfunction_and_velocity()
    ux=.5*(s.u+np.roll(s.u,-1,axis=1)); vy=.5*(s.v[1:]+s.v[:-1])
    assert np.max(np.abs(s._transport(np.ones_like(phi),ux,vy))) < 1e-12
