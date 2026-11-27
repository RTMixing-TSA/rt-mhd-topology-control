# tests

Automated unit and integration test suite verifying physical MHD solver evolution, PLUTO 4.4 file export/import, topological Betti numbers on canonical shapes, threshold sensitivity, deterministic schedule optimization, and end-to-end publication pipeline outputs.

## Running the Test Suite

```bash
pytest -v
```

## Test Modules

- `test_mhd_solver.py`: Physical density bounds, rectangular grid `(nx, ny)` support, seeded determinism, distinct magnetic schedule trajectories (`static`, `delayed`, `pulse`, `ramp_hold_decay`, `custom`), causal memory of early magnetic actuation, and `PlutoAdapter` I/O.
- `test_mhd_physics.py`: Independent flat-interface heat-equation solution, density RHS field-independence, discrete Poisson and divergence consistency, Alfvén waves, manufactured nonlinear Lorentz torque, finite-layer linear RT eigenvalue growth, initial-condition refinement, output-time independence, and zero-field/transport consistency.
- `test_nonlinear_verification.py`: Diagnostic observer noninterference, RK scalar boundary flux accounting, independent edge-gradient energy identity, and manufactured aligned viscoresistive mode decay. Full nonlinear convergence studies are separate scripts and documented in `docs/phase2_nonlinear_review.md`.
- `test_topology_analysis.py`: Exact analytical Betti numbers $(\beta_0, \beta_1, \chi)$ on canonical 2D shapes, boundary-cavity exclusion, level-set filtration curves, threshold sensitivity tables, and physical mixing metrics ($W, \Theta, L_{\text{int}}$).
- `test_schedule_optimizer.py`: Deterministic objective evaluations, single-trajectory evolution, physical energy integration $\int B(t)^2\,dt$, and baseline schedule comparison.
- `test_pipeline_integration.py`: Legacy archive schema/file checks and small live sweep smoke test, not validation of `manuscript/massive_topology_results.csv`, `manuscript/optimization_results.csv`, `manuscript/schedule_comparison.csv`, and publication figures.

Phase 3: `test_periodic_topology.py` independently checks graph/complement counts against local Euler/union-find on exhaustive small masks and random masks, seam filtering, horizontal translation, phase topology, the flat-layer versus homogenization counterexample, the periodic interface proxy and the optimizer/sweep topology wiring.

- `test_controlled_study.py`: exact field-cost quadrature against independent integration, normalization, homogenization/empty-mask counterexamples, time integration, transient constraints, seed separation, worst-case constraint enforcement, matched baselines, Pareto nondominance, and real-solver reproducibility. No hypothesis-dependent winner is required.

- `test_scale_topology.py`: independent lifted graph winding detection, exhaustive binary masks under both connectivity conventions, seam-crossing shapes, periodic translation, interpolation and Gaussian Fourier response, and homogenization counterexample. The candidate diagnostic does not replace the Phase 4 objective yet.
