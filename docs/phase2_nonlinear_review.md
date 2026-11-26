# Phase 2 — nonlinear solution verification (2026-11-26)

**Decision: production-results gate remains closed.** The Phase 1 solver is unchanged. This patch adds diagnostics, independent verification tests, data and documentation. It demonstrates stable execution, discrete mass accounting, and encouraging timestep refinement, but does **not** establish adequate spatial resolution for nonlinear morphology, especially the unmagnetized A=0.5 condition. All legacy manuscript and figure files remain unchanged. No topology or optimization code was changed. Nothing in this report establishes a benefit of scheduled magnetic actuation.

## 1. Scope and provenance

Base: Phase 1 archive corresponding to user-confirmed commit `5c2c0fc36958fed77a100d47b4b38047047f35ea`. SHA-256 of solver in `validation/phase2/summary.json`. Same 2D Boussinesq model, domain [-1,1] x [-1,1], dimensionless gravity 17, fixed concentration wall reservoirs (0 and 1), zero normal velocity, prescribed induced magnetic potential and zero wall vorticity. Re=Pe=1200, Pm=1, initial interface sharpness 28, amplitude 0.05, mode 3, fixed multimode bandwidth 12, seed 42, t_end=1, time_steps=100. Four cases: A=0.1 B=0; A=0.25 pulse Bmax=0.75; A=0.5 B=0; A=0.5 static B=0.5. 20 simulations on nested grids 32x33,64x65,128x129 (CFL .2) and timestep refinement on 64x65 (CFL .1,.05); one additional low-A zero-field 256x257 run. At all grids x is periodic without duplicate endpoint, y includes both wall nodes. N and N+1 ensures exactly shared coordinates at refinement by two; this is not the exact production 128x128/96x96 grid. Save t=0,.3,.6,.9,1. All conditions were chosen to sample the existing parameter ranges before viewing their results, but no statistical acceptance thresholds were preregistered. One seed is not a robustness study. Python/NumPy/SciPy versions are in the summary. 60-case screen on 32x33, seed 42, at t=.3,.6,.9,1. Raw sampled fields (rho,u,v,psi_m) can be exported; not restart checkpoints. See `validation/phase2/README.md` for commands.

## 2. What the calculations mean

- Scalar mass: `dx*dy*sum(c[1:-1,:])`, the interior finite-volume sum. Advective and diffusive fluxes evaluated independently at the first/last interior control-volume faces using the documented reconstruction and first differences. Those faces are half a grid spacing inside the physical walls. The advective face flux need not vanish even though the actual wall velocity is zero; it is **not** a physical flux through the wall. Dirichlet scalar diffusion permits reservoir exchange. SSPRK3 stage weights 1/6,1/6,2/3 integrate the signed flux. Subtract this flux integral from mass change to obtain the balance residual. Gross advective face exchange also recorded; net cancellation does not prove absence of local exchange. Fixed wall nodes are not evolved. A closed-wall zero-flux conservation claim would require a different discretization/BC. No such claim is made here.
- Energy: use the Laplacian-compatible quadratic forms K=0.5*integral(phi*omega), M=0.5*integral(psi*j), P=2*A*g*integral(y*c), where integral uses interior nodes. Independent edge-gradient quadrature verifies K and M. Uniform imposed field energy is excluded: with psi=0 at both walls the cross term integrates to zero, and imposed-field energy is area*B(t)^2/2, maintained by the external source; it is not the energy of an actual magnet. Energy rate contributions are -nu*integral(omega^2), -eta*integral(j^2), and 2*A*g*kappa*integral(y*lap(c)). Evaluate at RK stages. The residual is change in K+M+P minus the sum of these time-integrated terms. This is a **discrete budget defect**, not a direct physical dissipation measurement; includes numerical transport, centered-curl vs five-point Laplacian mismatch, temporal truncation, and effects of offset boundary faces. Normalize its magnitude by final K+M only for nonzero K+M. Negative residual in these cases is consistent with unaccounted numerical losses, not evidence of exact energy conservation.
- Bulk width here is `4*integral(cbar*(1-cbar),dy)` with trapezoidal quadrature and units of dimensionless length; molecular width `4*integral(mean(c*(1-c)),dy)`. These are independently defined verification diagnostics, **not** the legacy project's W=6 integral convention or its mixedness ratio. Do not directly compare their values to legacy CSVs. Phase 3 should settle consistent morphology definitions.
- Field error: RMS of pointwise differences at common coarse-grid nodes (fine field restricted by slicing); not interpolation, not a proven bound on continuum error. For velocity, RMS of squared component differences; psi RMS in potential units. Additional common-32-grid comparison guards against changing sample nodes confounding refinement trends. Width differences compare each grid's own quadrature. The 32-grid interface and perturbation spectrum are under-resolved; this grid is for trend/stability screening only. Temporal error is at fixed 64x65 and does not establish temporal accuracy of every possible high-resolution trajectory.
- Wall proximity: concentration departure from reservoir values at the adjacent interior node, and a fixed physical strip y<=-0.9 or y>=0.9. The latter is a better cross-grid indicator of mixing nearing the walls, not a measurement of wall flux. Actual wall v is checked separately.
- Discrete divergence of velocity/magnetic fields uses commuting derivatives, so roundoff is expected. It verifies the discrete identity, not accuracy of the entire PDE.

## 3. Results

All 21 nonlinear runs completed. Across their saved states, c in [0,1], maximum absolute scalar balance residual 1.85e-13, max velocity divergence 1.42e-14, max magnetic divergence 2.13e-14, zero wall-normal nodal velocity. All 60 coarse stability screen cases completed with finite fields/diagnostics. This is not a stability proof or a convergence check at production resolution.

### Spatial refinement at t=1

| Case | RMS 32/64 | RMS 64/128 | RMS 128/256 | Width 64 | Width 128 |
|---|---:|---:|---:|---:|---:|
| low A unforced | .144252 | .077785 | .024154 | .554404 | .578555 |
| mid A pulse | .126455 | .052109 | not run | .616708 | .624553 |
| high A unforced | .302346 | .304779 | not run | 1.353964 | 1.333109 |
| high A static | .103057 | .045876 | not run | 1.171078 | 1.156708 |

At t=.9, high-A unforced RMS differences are .28648 and .26067: still large; by t=1 the discrepancy does not decrease. Restricting **all** to 32-grid nodes gives .302346 -> .302540, confirming this is not a sample-grid artifact. Bulk width may agree while field morphology is not resolved. Low-A 128/256 differences at t=.3,.6,.9,1: .001792,.007668,.018858,.024154. Width at t=1 on 256 is .585153 (difference .006598 from 128); molecular width .256826 (difference .003224). Improvement is encouraging, not a guarantee of convergence of topology. Do not use a formal Richardson/GCI uncertainty estimate for the high-A nonasymptotic case. No claim of grid-independent Betti numbers.

### Timestep refinement at t=1 (64x65)

| Case | RMS CFL .2/.1 | RMS .1/.05 |
|---|---:|---:|
| low A unforced | 1.322e-6 | 3.442e-7 |
| mid A pulse | 1.104e-6 | 1.414e-7 |
| high A unforced | 8.178e-6 | 2.068e-6 |
| high A static | 2.237e-7 | 4.953e-8 |

These differences are small and decrease; spatial error dominates for the tested cases. This does not establish the theoretical RK order in nonlinear, limited/adaptive runs.

### Energy residual as percentage of final K+M at t=1

| Case | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|
| low A unforced | 14.53% | 6.61% | 2.15% | .36% |
| mid A pulse | 8.94% | 4.58% | 1.01% | — |
| high A unforced | 35.52% | 12.91% | 7.30% | — |
| high A static | 22.07% | 7.19% | .66% | — |

Refinement reduces budget defect; large coarse-grid losses mean that numerical dissipation can confound topology. High-A unforced concentration departure in fixed outer 0.1 strips is .369 at t=.9 and .507 at t=1 (128 grid); wall proximity makes a claim about freely growing RT mixing especially problematic. Other representative 128 runs remain essentially unmixed in those strips. It is possible that a wider/taller domain or shorter horizon is required; any change must be applied to all matched comparators and verified anew.

## 4. Adversarial review of the implementation and tests

Four added tests: (1) auditing preserves the production trajectory and budgets with or without intermediate output requests, (2) independently calculated boundary flux matches the scalar RHS and integrated mass change in a nontrivial wall-exchange case, (3) Laplacian-compatible energy matches independent edge-gradient quadrature, (4) aligned finite-amplitude vorticity/magnetic-potential mode at A=0, B0=0, Re=100, Pm=1, exact continuum viscous/resistive decay (nonlinear terms vanish for the aligned eigenmode). Normalized RMS error 4.2804e-5 on 32, 1.04675e-5 on 64, ratio 4.09. This checks coupled transport and diffusion in a smooth manufactured solution, not fully developed nonlinear RT. All four pass (also rerun on the final diagnostic code). In the full 53-test regression run, 33 tests completed successfully before the long-running final optimizer test was interrupted; 19 additional topology tests passed in a separate run. Thus 52 distinct tests passed, with one existing optimization integration test not confirmed in this turn. No failure was reported before interruption. Run the full suite via CI before treating regression verification as complete. Checked final audit refactor against the saved 32-grid mid-pulse trajectory: bitwise identical sampled fields, all diagnostic values agree within 1e-14; separate final-code fine-grid run. The wall-strip diagnostic was added in the review and calculated from archived raw arrays for completed runs. No physics code was edited. CI is now configured to run on pushes to scientific-validation as well as the existing branches; remote CI has not yet run. Tests intentionally make no assumptions about whether static or dynamic B wins.

The reviewer identified two important interpretation traps: (a) conservation at the offset interior CV boundaries is not sealed-system conservation, and (b) bulk width agreement is insufficient for field topology. Explicitly computed fixed wall-strip departure and common-grid RMS as cross-checks; do not confuse an energy-budget residual with physical energy expenditure. Review by separate reasoning passes of one assistant, not independent human verification.

## 5. Model applicability and production gate

The Boussinesq model treats density as constant in inertia, with concentration-dependent buoyancy. Actual density ratio (1+A)/(1-A) is 1.22, 1.67 and 3.00 at A=.1,.25,.5. A=.5 is a large-density-contrast extrapolation of this reduced model; it cannot be presented as validated variable-density RT. Some restricted high-A observables may be captured by Boussinesq, but that does not establish validity of mixing morphology. Recommend primarily studying A<=.1 (possibly .05 and .1) as a proposed change for the team to approve; .25/.5 can be explicitly labeled model sensitivity, not physical generalization. This is a recommendation, not a change to the solver or original sweep. If high-density-contrast physical conclusions are essential, use independently validated variable-density MHD. No universal hard Atwood cutoff is assumed.

Before production: refine both low-A unforced AND low-A magnetized controls on at least 64/128/256 and, if necessary, 512; select a common horizon/domain using a predeclared wall-proximity and spatial-refinement criterion; test multiple seeds; establish tolerances on the actual objective and topology metrics after Phase 3 (threshold sensitivity and minimum resolved feature scales). Compare energy/bulk metrics and morphology, not only pointwise field errors, especially in chaotic late-time regimes. Require energy defect to be small relative to the control effect and report resolution dependence. Formal GCI only when asymptotic convergence is demonstrated. A proposed *screening* rule for future low-A work is <1% relative bulk-width difference and <1% final energy budget defect, with independent topology agreement criteria; these are project-specific proposed tolerances, not universal CFD standards and not retroactively declared acceptance criteria. A more stringent rule may be needed if the optimized-static effect is smaller. If high-A is kept, investigate larger domains, conservative wall discretization, alternative higher-resolution/less-diffusive methods and independent nonlinear benchmarks. No independent nonlinear PLUTO/experimental validation was done.

Phase 3 can proceed as a **software/methodology task** using analytic masks and already-computed diagnostic snapshots, while final production runs remain blocked by resolution/model scope. Do not optimize on unresolved morphology or regenerate legacy datasets.

References:
- NASA Glenn, Verification Assessment and Examining Spatial (Grid) Convergence: https://www.grc.nasa.gov/www/wind/valid/tutorial/verassess.html and https://www.grc.nasa.gov/WWW/wind/valid/tutorial/spatconv.html
- Boussinesq approximation for Rayleigh–Taylor and Richtmyer–Meshkov instabilities (LLNL): https://www.osti.gov/servlets/purl/1212822 (restricted applicability at high Atwood).
- Relaxation of the Boussinesq system and applications to the Rayleigh–Taylor instability: https://doi.org/10.1007/s00030-021-00739-y
