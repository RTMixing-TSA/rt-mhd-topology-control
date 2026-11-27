# Phase 5: candidate winding-aware topology and resolution gate

**Production gate CLOSED.** No publication data or optimization campaign regenerated. Phase 1 solver, Phase 4 optimizer and all earlier records are unchanged. This study is a development diagnostic on A=0.1, seeds 42/43 (already used in Phase 4); it is not independent confirmation. Team review pending.

## Candidate observation and topology

On the x-periodic cylinder, let r be the rank of the image of H1 of a digital foreground in H1 of the ambient cylinder. It is 0 or 1. The seam graph assigns integer sheet offsets to planar components; a contradictory offset proves a closed walk of nonzero winding. The rank is global, not the number of winding cycles or winding components. The candidate deviation |beta0-1| + (beta1-r) + (1-r) penalizes a contractible annulus even when its Betti pair is (1,1). This is sampled digital topology, not persistent homology. An entirely homogenized domain still scores zero, so the Phase 4 independent mixing constraints remain essential.

Observation uses bilinear interpolation to a fixed 256 x 257 lattice on [-1,1]^2 (periodic x, bounded y), followed by Gaussian filtering of concentration at sigma=1/28 dimensionless length (inverse initial interface sharpness). Gaussian uses periodic x and nearest-value extension at y walls, with four-sigma truncation. Then form m=4c(1-c) and calculate threshold-averaged deviation. This filter is diagnostic only: it does not feed back into the PDE or modify saved fields. The observation scale is provisional and not a demonstrated physical cutoff. Smoothing concentration can create or remove topological structures; it is not simply a way of removing small holes. Interpolation cannot recover unresolved physical features. The primary scale is compared with sigma=0 and 2/28. Do not choose a scale based on the preferred magnetic-control result.

At seed 42, A=.1, t=0, native Phase 4 score on grids 32,64,128,256 with 17 thresholds was 2.6875, 1.4375, .15625, 0. Both original and winding-aware scores are zero on the common unfiltered 256 lattice for those four inputs. Thus interpolation alone removes this particular sampling artifact; it is not a proof of nonlinear convergence.

## Resolution study

18 trajectories: 64x65,128x129,256x257; seeds 42/43; no field, static and ramp-hold-decay, matched squared-field cost .04 (except zero field), duration 1, A=.1, Re=Pe=1200, Pm=1, CFL=.2, time_steps=40. 25 samples including t=0 and 1. Primary score integrates 33 equally spaced thresholds [.1,.9] and 25 times by trapezoidal quadrature. Nested 13 times and 17 thresholds separate sampling errors; 512 observation lattice at 13 times/17 thresholds checks diagnostic-lattice error. No topology-driven optimization was executed. This tests only three protocols at one budget, not the full admissible schedule space.

Provisional engineering screen tolerances selected before computing the new summary, not a formal error estimate or preregistered physical accuracy requirement: max sampled nodal concentration RMS difference .03; normalized final mixing-width difference .02; time-averaged topology grid difference .05; time, threshold, observation-lattice differences .025 each. Maximum RMS uses common physical nodal coordinates, including wall endpoints, not a continuum norm. Final normalized mixing width uses Phase 3 convention W/3. All six 128->256 field and width differences pass; four magnetized cases pass every provisional screen. Both no-field cases fail topology grid tolerance. Every fine-grid time, threshold and observation-lattice screen passes. Coarser 64->128 field and topology screens also fail for both no-field cases. These are screens, not proof of asymptotic convergence.

| Protocol / seed | primary 64 | primary 128 | primary 256 | absolute 128->256 |
|---|---:|---:|---:|---:|
| no field / 42 | .24382 | .56803 | .68424 | .11621 |
| no field / 43 | .34245 | .54590 | .61263 | .06673 |
| static / 42 | .01367 | .02279 | .03060 | .00781 |
| static / 43 | .07487 | .08724 | .08073 | .00651 |
| ramp / 42 | 0 | .00716 | .00716 | 0 |
| ramp / 43 | .03711 | .04492 | .04492 | 0 |

At 256x257 compare observation scales with identical 13 times and 17 thresholds:

| Protocol / seed | unfiltered common lattice | sigma=1/28 | sigma=2/28 |
|---|---:|---:|---:|
| no field / 42 | .36849 | .67448 | .04036 |
| no field / 43 | .04167 | .63021 | .16406 |
| static / 42 | .00781 | .03906 | 0 |
| static / 43 | 0 | .08854 | .05208 |
| ramp / 42 | 0 | .00521 | 0 |
| ramp / 43 | 0 | .05990 | .01823 |

Material scale sensitivity: the static/ramp contrast can disappear at an alternative scale; the apparent magnetic benefit relative to no field depends strongly on scale and seed. Do not equate a smooth observed field with a verified physical suppression mechanism or claim optimized schedules win. No conclusion on topology-aware optimization from this diagnostic.

## Verification and review

- 10 new focused tests passed, including independent graph winding over 1024 exhaustive masks (two adjacencies), 80 random mask checks, periodic translations, known counterexamples, independent SciPy interpolator, analytical Gaussian Fourier response, and raw change detection.
- 50 tests in focused topology/controlled study run (7 of new tests at that time), 17 physics/nonlinear tests passed separately; remaining 3 new tests passed in subsequent run. 70 distinct tests verified; remaining 17 of 87 not rerun in this phase. No CI outcome claimed.
- Independent direct lifted graph matched 108 actual fine-grid mask checks (6 trajectories, 3 times, 3 thresholds, 2 connectivity conventions on 128 observation grid). Independently recomputed concentration RMS on all nested comparisons. All 450 fields have valid shapes, scalar bounds and exact matched initialization per trajectory.
- Harsh-review issue: concurrent auxiliary generation and analysis reused the same raw directory, causing one NPZ file to be written twice. A raw hash differed for no_field seed 42 at 256. Reanalyzed the final saved bytes completely, then compared all diagnostic records after JSON normalization: exactly identical numerical results. All raw hashes match the final archive. Released script now uses exclusive file creation, hashes the bytes actually loaded, and fails if raw file digest changes before comparisons. Original analysis script hash separately archived; released code changes only raw handling. The original 18-case full run was not repeated end-to-end after that safety change. Do not run multiple processes with independent invocations against the same raw directory. Use new raw directory for independent generation.
- Original Phase 4 pilot source hashes match the reconstructed base. All previous results and source modules unchanged.

## Next gate, before production

1. Obtain 512x513 or an independent verified higher-order numerical solver for the unmagnetized reference and challenging weak-field schedules. Assess whether topology grid differences reduce below the declared tolerance and whether schedule contrasts exceed uncertainty. Check boundary interaction and energy budget at the chosen settings.
2. Justify the observation scale against a physical or measurement objective, and confirm robustness across plausible scales; consider an alternative topology statistic if necessary. Do not tune scales or constraints using confirmation seeds. The Boussinesq restriction motivates A=.1 as a development setting, not a final scope decision. A=0.5 not validated.
3. Predefine the mixing envelope, topology weight, scope and budget(s); integrate the validated diagnostic into the controlled study only then. Verify multiple optimizer seeds, schedule discretization, strong static and time-dependent baselines, and new held-out perturbations with uncertainty. Consider a computationally tractable preregistered coarse-to-fine search with final high-resolution evaluation of every competing schedule. Independent nonlinear solver benchmark and human review still outstanding.

If the gate cannot be met, narrow the scientific claims to a numerical-method sensitivity study rather than claiming reliable topology-aware control. No original favorable findings were reestablished and no hypothesis-dependent success criterion was imposed.
