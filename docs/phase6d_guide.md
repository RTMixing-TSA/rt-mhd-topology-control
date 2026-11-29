# Phase 6D-A: raw-field diagnostic replay and robustness

Development only. The Phase 6C selection, primary metric, raw fields, and results are immutable. This runner reads only seeds 42–49. It does not run the physical solver, open confirmation, choose finalists, or establish physical validation.

All 18 frozen schedules × 8 seeds will be reanalyzed. For every one of 25 actual saved times, the runner reproduces all primary sample diagnostics and winding curves against the checksummed original record, then computes seven one-factor variants: sigma 0, 1/56, sqrt(2/1200), 2/28; 65 thresholds; 512 observation lattice; 4-connected foreground (dual background). No interpolation in time. Original physical 512 grid unchanged. Scalar replay tolerance 1e-12 is an implementation agreement check, not an error bound or a new scientific acceptance threshold. Alternative settings are reported, never used to replace the primary objective. Results include all 528 paired contrasts per setting and per-time scores. Sensitivity analyses do not establish convergence of the PDE.

Run on the primary computer, in the original production Python environment, with all eight seed directories and four collected JSON files at `runs/phase6/`. The three seed-42 benchmark cases (no field, classical_2028_7, topology_aware_2028_5) are a fixed throughput sample and are reused in the full run. The benchmark still checks all original seed-42 raw files and completion records. Full run checks all eight batches. No result is written inside any original seed directory. Outputs are in `runs/phase6/diagnostic-512-v1/`. Each case is checksummed and checkpointed; rerun the identical command to reuse completed work, with the same runner and environment. A first Ctrl+C stops admission and drains current workers; do not forcibly terminate if avoidable. Resource minima 1.5 GiB available RAM and 10 GiB disk. Stop on replay mismatch; preserve outputs and investigate rather than changing tolerances. If original source, runner or settings change, existing checkpoints are not reusable.

```powershell
$env:RT_PHASE6C_DATA = (Join-Path $PWD 'runs/phase6')
$testTemp = Join-Path $PWD ("runs\pytest-phase6d-" + [guid]::NewGuid().ToString())
.\.venv\Scripts\python.exe -m pytest -q tests/test_phase6d.py --basetemp "$testTemp"
.\.venv\Scripts\python.exe refinement/phase6d.py --benchmark --workers 2
# Only after benchmark passes and throughput/resource use reviewed:
.\.venv\Scripts\python.exe refinement/phase6d.py --workers 2
```

Full result: `runs/phase6/diagnostic-512-v1/result.json`. Upload this and benchmark console output for review. No raw fields are embedded in the summary. Use a later distinct numerical verification protocol for timestep, actual 49 saved times, independent solver, physical balances, and potential 1024 refinement. No confirmation seeds are allowed in this runner.
