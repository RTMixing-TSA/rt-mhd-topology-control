# tests

Automated unit and integration test suite verifying physical MHD solver evolution, PLUTO 4.4 file export/import, topological Betti numbers on canonical shapes, threshold sensitivity, deterministic schedule optimization, and end-to-end publication pipeline outputs.

## Running the Test Suite

```bash
pytest -v
```

## Test Modules

- `test_mhd_solver.py`: Physical density bounds, rectangular grid `(nx, ny)` support, seeded determinism, distinct magnetic schedule trajectories (`static`, `delayed`, `pulse`, `ramp_hold_decay`, `custom`), causal memory of early magnetic actuation, magnetic suppression of topological complexity, and `PlutoAdapter` I/O.
- `test_topology_analysis.py`: Exact analytical Betti numbers $(\beta_0, \beta_1, \chi)$ on canonical 2D shapes, boundary-cavity exclusion, level-set filtration curves, threshold sensitivity tables, and physical mixing metrics ($W, \Theta, L_{\text{int}}$).
- `test_schedule_optimizer.py`: Deterministic objective evaluations, single-trajectory evolution, physical energy integration $\int B(t)^2\,dt$, and baseline schedule comparison.
- `test_pipeline_integration.py`: End-to-end verification of `manuscript/massive_topology_results.csv`, `manuscript/optimization_results.csv`, `manuscript/schedule_comparison.csv`, and publication figures.
