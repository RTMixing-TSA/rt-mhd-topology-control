# Phase 1 — Physics correction and adversarial review

Status: **candidate solver; not yet suitable for production science.**
Base: GitHub ZIP commit `d5e09c45641324b3d7fad0e2aeba1cd8821f102c`. This change was developed on a local extraction, not pushed to GitHub. No historical CSVs or PDF figures were modified. The existing manuscript is marked legacy; its results must not be reused as new evidence.

## 1. Model contract and sign derivation

Let `rho` be a normalized concentration c, not dimensional mass density. In the Boussinesq approximation the reference mass density is constant in inertia and magnetic forces. If physical density is rho_ref [1 + A(2c-1)], the buoyancy acceleration after removing the constant gravitational contribution is -2 A g c e_y (upward y, positive g). Let magnetic field be nondimensionalized by sqrt(mu0 rho_ref) U, and length/time by L and L/U. The model is miscible, incompressible, two-dimensional and visco-resistive.

With `phi` the velocity streamfunction, `psi` the induced magnetic potential, and `b(t)` the prescribed uniform horizontal field:

```
u = (phi_y, -phi_x),       B = (b + psi_y, -psi_x)
omega = -lap(phi),         j = -lap(psi)
c_t + u.grad(c) = (1/Pe) lap(c)
omega_t + u.grad(omega) = -2*A*g*c_x + B.grad(j) + (1/Re) lap(omega)
psi_t + u.grad(psi) = -b*v + (1/(Re*Pm)) lap(psi)
```

For the chosen convention, the Lorentz acceleration is j e_z cross B = (-j B_y, j B_x); its curl is B.grad(j) because div B = 0. In particular both `b*j_x` and `psi_y*j_x - psi_x*j_y` are retained. For total potential `a=b(t)y+psi`, external forcing `b'(t)y` maintains the imposed spatially uniform component: `a_t+u.grad(a)=eta lap(a)+b'(t)y`. Substitution leaves the **negative** induction term `-b*v`. Without the external forcing assumption, changing a homogeneous field in time would not be the ideal unforced induction equation. Piecewise jumps represent idealized external changes; no coil, boundary-actuator or electromagnetic power model is included.

The linear magnetic coupling for a fixed horizontal field about a quiescent uniform-density reference has `phi_t=b*psi_x`, `psi_t=b*phi_x`. Consequently `phi_tt=b^2*phi_xx`, an oscillatory (restoring), not exponentially amplifying, Alfvén mode. This sign was checked independently of the implementation.

Domain: x periodic on [-1,1), y bounded on [-1,1]. Wall conditions: phi=omega=psi=0, rho(bottom)=0, rho(top)=1. These specify impermeable free-slip velocity walls and prescribed perturbation magnetic flux, with concentration reservoirs. They are **not** zero scalar flux or a demonstration of a physically realized perfectly conducting actuator. The uniform horizontal field is supplied externally, not solved for by PLUTO. Scalar integral may change through wall exchange.

## 2. Implementation choices

- Removed the magnetic density diffusion, phase-field sharpening, artificial pocket source, magnetic impulse accumulator, phenomenological vorticity damping and added KH source from the physical backend. The separate synthetic demo remains explicitly synthetic.
- Retained the original nominal buoyancy coefficient 34*A through an explicit configurable dimensionless `gravity=17` (2*A*g), not a fitted closure or SI gravity. Magnetic field is dimensionless, not tesla. The chosen parameter range requires a later physical scale/regime study.
- Initialize the interface with the existing tanh sharpness (now configurable, default 28), a primary wave and deterministic physical Fourier perturbations, with zero initial velocity and zero induced field. Remove pixel-grid noise and pre-imposed vorticity. The seeded bandwidth is fixed at 12 instead of resolution-dependent up to 24, allowing matched initial conditions on supported coarse grids; the initial Fourier amplitude law is a modeling choice, not measured data. Single-mode and flat-interface options are available. No attempt was made to tune these changes to obtain the old favorable results.
- Replace semi-Lagrangian interpolation and inconsistent mixed Laplacians with centered differences, FFT/DST inversion of the exact five-point discrete Poisson operator, monotonized-central limited upwind fluxes, explicit physical diffusion and SSPRK3. The same scalar transport applies to c, omega and psi. The Laplacian and Poisson inversion share eigenvalues; the centered first derivatives commute. The collocated scheme is not an exact discrete curl/energy-preserving scheme: the five-point Laplacian and curl of centered nodal fields differ at finite resolution. Limiting introduces numerical dissipation. These are reasons for full nonlinear refinement, not claims of exact conservation.
- Adaptive timestep uses velocity, a conservative bound on the imposed plus induced magnetic field, and all three diffusivities, capped by t_end/time_steps. The midpoint field is held fixed within each RK step (third order for autonomous smooth RHS, at most second order in time for variable B; limiter can reduce order). Steps are split at schedule discontinuities and knots. A partial output-time step is a reversible preview: the next request restores the pre-step checkpoint and follows the canonical step sequence. This eliminates changes caused by saving intermediate snapshots. Extreme configurations can still fail; finite bound violations raise instead of hiding them. Only roundoff-level scalar overshoot is clipped.
- Kept public `MHDConfig`, `MHDSolver.generate_density_field`, `run_simulation`, schedule names, array shape and diagnostic interface. Added `gravity`, `interface_sharpness`, `multimode_perturbation`, `perturbation_bandwidth`, `cfl`, and a magnetic divergence diagnostic. Require physically meaningful positive dimensionless diffusivity parameters; no silent clamping of Re/Pe/Pm. `time_steps` still controls the default number of output samples as well as a timestep cap; explicit `save_times` does not affect the trajectory. The optimizer's separate coupling of objective sample count to numerical timestep cap is still a Phase 4 issue.
- Retired two original tests that assumed the scientific hypothesis must be true (rich topology at zero field and a predetermined mid-schedule winner), replacing them with independent physical and arithmetic checks. Archived CSV tests check file/schema consistency, not a favorable magnetic trend. No archived numeric output was regenerated.

## 3. Independent checks and review

Run from repo root: `python -m pytest tests/test_mhd_physics.py -q -s`.

13 tests (including parameterized cases) passed in the development environment (Python 3.13.5; NumPy 2.3.5; SciPy 1.17.0; pandas 2.2.3; matplotlib 3.10.8; pytest 9.0.2). The following are verification tests, not a validation of nonlinear turbulent mixing:

| Check | Result / criterion |
|---|---|
| Flat interface, B=0 and B=1 | Both agree with independent matrix-exponential solution of the 1D discrete heat equation within 2e-9; no induced field, vorticity or vertical velocity above 1e-12. Different CFL steps give a small truncation difference, not exact equality. |
| Scalar RHS at fixed full state | Exactly identical for B=0 and B=1. |
| Poisson reconstruction | Exact discrete-mode reconstruction within 5e-14. |
| Velocity and magnetic divergence | Below 1e-12 for tested mode. This is a discrete identity, not an independent experimental validation. |
| Small-amplitude standing Alfvén wave | Correct quarter-period induction phase and half-period velocity sign, within 0.005 normalized amplitude of the discrete analytic prediction. |
| Manufactured nonlinear Lorentz torque | RMS errors 0.9941854, 0.2493583, 0.06226895 on 32x33, 64x65, 128x129 grids; refinement ratios 3.987 and 4.005, consistent with second-order spatial error for this smooth field. |
| Finite-layer linear RT, B=0 | Reference gamma 2.01130979; measured 2.00847990 (0.1407% relative error). |
| Finite-layer linear RT, B=0.25 | Reference gamma 1.85162545; measured 1.84913230 (0.1346% relative error). |
| Diagnostic sampling | Direct vs six nonuniform snapshots: full state agrees within 1e-12 for static, pulse and custom schedules. |
| Matched refinement initial condition | 32x33 and 64x65 agree on shared points within 2e-15. |
| Zero field and backward query | Exactly zero induced field; restart reproduces prior density; wall values maintained. |
| Uniform transported field | No spurious source beyond 1e-12 on test velocity field. |

For the finite-layer test, the independent normal-mode prediction for inviscid static B uses `K=-d_yy+k^2` with homogeneous Dirichlet velocity potential and `C0'(y)` from the smooth tanh background. Solve `2*A*g*k^2 diag(C0') f = (gamma^2+b^2*k^2) K f`. Initialize a small growing eigenmode, compare its projected amplitude over t=0.3 with the eigenvalue. Test conditions A=0.1, k=pi, sharpness 10, Re=Pe=1e7, Pm=1; it is a finite-layer linear verification, not the sharp-interface full-density-contrast dispersion relation. The benchmark uses a separate vertical matrix eigenproblem and continuum horizontal wavenumber; small discretization differences are expected.

Review passes: (1) derive signs directly from curl/total potential and check with Alfvén and manufactured-mode tests; (2) check consistent Poisson/diffusion discretization, boundary flux interpretation, initial conditions, timestep/output invariance and compare against independent heat and eigenvalue reference calculations; (3) examine API integration and archived-result protection. All passes were conducted by the same AI assistant in separate reasoning/test passes, not independent external peer reviewers. The first flat-interface test was initially overstrict (different adaptive timesteps produce a ~5.6e-10 difference); corrected it to use the independent heat solution rather than assuming bitwise equality. The new optimizer arithmetic test also initially ignored the existing output rounding; a targeted rerun passed after using the analytically propagated worst-case rounding bound. No optimizer production code was changed. No test is intended to force a favorable topology or optimization result.

## 4. Required before publication (not completed in Phase 1)

1. Full nonlinear grid, timestep and numerical dissipation studies with fixed physical initial conditions and thickness. Quantify scalar/kinetic/magnetic energy budgets and wall exchange; verify conservation in appropriate closed-boundary tests and convergence of physical morphology. A resolved smooth manufactured field and early linear growth do not establish convergence of nonlinear RT topology. Assess late-time wall interactions.
2. Boussinesq assumptions require small relative density contrasts; A=0.5 is a high-contrast reduced-model extrapolation, not quantitatively faithful variable-density MHD. Validate the appropriate regime, reduce A for claims, or replace the approximation if necessary. Do not infer 3D performance from 2D.
3. Correct periodic topology and geometric diagnostics, including winding loops and boundary-aware interface length. Separate fragmentation from homogenization. No topology algorithm changed in this patch.
4. Revise open-loop objective and fair comparisons (matched field cost, mixing-width control, independent seeds, objective ablations, sensitivity, out-of-sample validation). No optimizer production algorithm changed. The integrated squared-field cost is a proxy, not electrical energy. Correct data/metadata provenance and full-precision schedule storage before regenerating results.
5. Run a fresh, separately versioned parameter sweep and optimization after the above checks. The legacy manuscript's positive conclusions and numeric values are **not** current findings. No PLUTO runs, coil model or full differential-evolution production campaign were performed. Optional independent solver benchmarks would improve credibility.

## 5. References for the formulation / further benchmarking

- Dritschel, Diamond and Tobias (2018), circulation conservation in two-dimensional MHD, vorticity-current formulation: https://research-repository.st-andrews.ac.uk/ (search authors and title).
- Krstulovic, Brachet and Pouquet (2011), *Alfvén waves and ideal two-dimensional magnetohydrodynamic turbulence*, Phys. Rev. E 84, 016410, https://doi.org/10.1103/PhysRevE.84.016410.
- *A global spectral-Galerkin investigation of a Rayleigh–Taylor instability in plasma using an MHD–Boussinesq model*, AIP Advances 13, 105319 (2023), https://pubs.aip.org/aip/adv/article/13/10/105319/2917415.
- Stone and Gardiner (2007), *Nonlinear Evolution of the Magnetohydrodynamic Rayleigh-Taylor Instability*, https://arxiv.org/abs/0707.1022. Its sharp-interface/3D assumptions differ from this finite-layer reduced model.
