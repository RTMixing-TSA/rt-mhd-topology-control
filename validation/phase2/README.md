# Phase 2 diagnostic outputs (not publication results)

See [`docs/phase2_nonlinear_review.md`](../../docs/phase2_nonlinear_review.md) for definitions, limitations, and the outstanding production gate. Files here are JSON diagnostics of the Phase 1 numerical solver; the existing manuscript CSVs/figures are unchanged.

- `summary.json`: environment, solver SHA-256, 21-run comparison data, and common-grid review.
- `<case>_<N>_cfl<CFL>.json`: configurations, timings, RK budget and diagnostics at t=0,.3,.6,.9,1 for N x (N+1) grids.
- `stability_screen_32.json`: coarse screen of all 60 parameter combinations.

From repository root with the project dependencies installed, reproduce in a **new** output directory (commands do not write legacy results):

```bash
python scripts/validate_nonlinear.py --output runs/phase2-reproduction --workers 3 --grids 32 64 128 --extra-fine low_unforced
python scripts/screen_solver.py --output runs/phase2-screen.json --grid 32 --workers 2
python -m pytest tests/test_mhd_physics.py tests/test_nonlinear_verification.py -q
```

The original 20-run study and additional 256-grid run were performed separately; the combined command above reproduces the same configurations. Runtime values and last-bit differences may vary by platform. Each run exports a compressed NPZ of sampled `(snapshot,field,y,x)` arrays, field order `rho,u,v,psi_m`, and times. These snapshots are not restartable full states; store raw data separately from Git. On Windows run via PowerShell, in the non-OneDrive clone. For a larger follow-up, change `--grids` to `64 128 256` and select `--cases` as appropriate; do not call an unresolved case validated simply because the script exits successfully.
