# Phase 5B — independent discretization and finer-grid review

**Production gate CLOSED.** No original publication results regenerated, no new optimization campaign, no confirmation seeds evaluated. Phase 1–5 production modules and data are preserved. The work is a development study at A=.1, Re=Pe=1200, Pm=1, g=17, T=1. Independent human review and an external nonlinear time-dependent MHD benchmark remain outstanding.

## Independent Fourier-spectral reference

The separate implementation uses x periodic length 2 and odd extension in y of q=c-(y+1)/2, omega and psi over a doubled y period of length 4. This gives homogeneous wall values and the same continuum equations and slip-wall condition as the Phase 1 model. The reference uses continuum spectral derivatives, phi_hat=omega_hat/k^2 (zero mode set zero), strict two-thirds dealiasing, and fixed-step RK4. Advection is evaluated in nonconservative continuum form, unlike the flux-limited finite-difference solver. The scalar equation includes the background gradient term -v/2. The reference supports constant imposed B only, including zero. Initial fields are projected onto the retained modes, so initial numerical states are not exactly identical; the prescribed physical initial condition is matched. No clipping is performed. It is a second implementation by the same assistant, not a peer-reviewed external code or independent human validation.

Five analytical tests: exact heat mode, nonlinear scalar/vorticity transport, nonlinear Lorentz torque and magnetic diffusion, Alfvén oscillation, buoyancy sign and wall symmetry. Full nonlinear reference comparisons use seed 42, B=0 and B=.2, n=128 and 256, 25 times. n=128 uses 480 steps; no-field repeats 960 steps. n=256 uses 960 steps. Reference 128 time refinement max RMS = 1.7616857e-8; reference no-field 128->256 max RMS = .00475516. Field differences to the original finite-difference trajectories (same physical nodal coordinates):

| case | n | final concentration RMS | reference min/max over trajectory |
|---|---:|---:|---|
| no field | 128 | .03106769 | -.0207661 / 1.0153490 |
| no field | 256 | .00710385 | -.000155296 / 1.000068460 |
| static .2 | 128 | .00396394 | -.00337726 / 1.00565303 |
| static .2 | 256 | .00106173 | -1.58952e-7 / 1.000000228 |

The raw concentration arrays are retained without clipping; the comparison tool refuses to calculate topology for trajectories that violate scalar bounds. Refinement improves agreement for both cases, but the reference boundedness defect and lack of time-dependent field support prevent full verification. This is evidence for the within-model discretization, not for real-world magnetic performance. The Phase 5 raw fields are authenticated against their saved manifest before comparison.

## Zero-field acceleration and fine-grid results

The optional Numba path evaluates the original MC fluxes and Laplacian without changing the RK integrator, Poisson solve, boundary conditions or diagnostic accounting. Zero induced magnetic potential is invariant for B=0, so zero magnetic terms are omitted. No fastmath; the class rejects nonzero fields. Initial original-solver 512 runs were stopped in favor of this accelerated path, not counted as completed. Four targeted accelerator tests passed (two random RHS comparisons, full trajectory and budget comparison, nonzero-field rejection). The complete 25-snapshot 256-grid seed-42 trajectory is bit-for-bit equal to the archived Phase 5 concentration array. This is strong equivalence evidence, not an independent discretization. All magnetized verification runs use the original solver.

Both completed 512x513 zero-field runs (seeds 42/43) use 25 sampled times, compared with authenticated Phase 5 fields. All six provisional field/width/topology/sampling screens pass for both. Width differences below are maximum over sampled times, a stricter check than final-only width. No universal convergence claim.

| seed | max nodal RMS 256->512 | max normalized width difference | primary 256 | primary 512 | primary difference | final energy residual fraction |
|---|---:|---:|---:|---:|---:|---:|
| 42 | .00552776 | .00081956 | .68424479 | .70247396 | .01822917 | .00043516 |
| 43 | .00449570 | .00094819 | .61263021 | .61653646 | .00390625 | .00025024 |

Sampling differences (time, threshold, observation lattice): seed 42 (.00846354,.01041667,.00781250); seed 43 (.00716146,.00130208,.00260417). Max discrete mass-budget residual across the two fine runs 1.037e-13. Both maintain scalar bounds, zero induced magnetic field and negligible wall-strip departure at sampled times. These fine-grid passes apply only to the two tested no-field cases, not all candidate schedules. Energy residual is relative to final kinetic plus induced magnetic energy; wall-strip diagnostic does not prove an unbounded-domain result.

## Weak-field stress test (budget .01, seed 42)

Matched static and ramp–hold–decay schedules at 128/256, same 25 times and 33 thresholds. Static amplitude .1; ramp peak from exact field budget. Primary sigma=1/28. Both have max field RMS <.03, max normalized width difference <.02, and fail the primary topology difference <=.05. Separate 25/13 time, 33/17 threshold and 256/512 observation-lattice comparisons pass for both. Results in summary.json. Do not promote this weaker budget to confirmation. The outstanding 512 magnetized checks are provided as runnable commands but not represented as completed. No-field fine-grid tests cannot replace those checks.

## Observation and contrast

The initial-interface scale .035714 is comparable to the scalar diffusive RMS length sqrt(2*T/Pe)=.0408248; this is a rationale for measuring morphology at a specified scale, not an independently validated physical filter or a uniquely optimal scale. In the absence of diffusion boundaries the Gaussian heat kernel has standard deviation sqrt(2*kappa*t); our diagnostic uses the existing bounded-wall/periodic filter rather than simulating additional scalar diffusion. The five-scale comparison is development-only; all six archived 256-grid Phase 5 trajectories, 13 common times, 17 thresholds. Existing three scales reproduce exactly all 18 previously archived averages. New half-interface and diffusive scales show magnitude sensitivity, with the mean equal-budget ramp score no larger than static at any tested scale. Some individual cases have identical scores. No optimization winner inferred. See scale_sensitivity.json. References: Scale space methods for climate model analysis (AGU, DOI 10.1002/jgrd.50433); viscous Boussinesq spectral RT precedent: https://journal.austms.org.au/ojs/index.php/ANZIAMJ/article/view/1393 (use the article metadata, not an assumed model equivalence). These references support methods, not our numerical results.

Primary Phase 5 strong budget static-minus-ramp contrast at 256 for seed 42=.0234375, sum of observed 128->256 changes=.0078125; seed 43=.0358073, sum=.0065104. Both pass this proposed numerical contrast screen (not a rigorous error bound). Only two already-viewed seeds, no optimization comparison or statistical generalization. The protocol explicitly retains primary and sensitivity scales, paired outcomes, and separately checks the mixing envelope. It does not choose a scale or budget to maximize benefit.

## Review and reproducibility

90 of 107 distinct test cases confirmed in this phase: 84 focused regression tests (including 14 new spectral/accelerator/runner tests), 4 contrast and 2 sampling tests. Remaining 17 legacy/integration tests not rerun; no CI pass claimed. Source and raw digests recorded; executed wrapper versions retained separately. One initial review issue: the observation scale list in the comparison runner omitted the diffusion-length sensitivity; added it before the comparison runs. The earlier weak-static simulation runner had the old list but used the same PDE and configuration; the earlier file is archived and its hash matches both original run records. Scale analysis from before that change is also tied to the archived runner version. Rechecked the optional dependency and no production solver replacement. `summary.json` contains the raw-file manifest; source hashes for wrapper calculations were captured after execution rather than through a pre-run manifest. These limitations are disclosed rather than silently asserting exact run-time provenance. Portable runner uses fresh directories, captures source hashes before/after runs and checks raw bytes at read time.

The protocol's tolerances, seed allocations, provisional search budget and observation settings are design decisions requiring team review. The primary strong budget is a proposed narrow scope, not a successful published experiment. A=.5 remains outside the validated Boussinesq scope. No external physical validation or real electrical-energy model. Preserve raw archives separate from Git. Do not advance to expensive production optimization until numerical contrast, mixing constraints and robustness are established on all finalist schedules, or narrow claims to method sensitivity rather than reliable control.
