# Phase 6A/B: staged distributed refinement (development only)

No solver, objective, search budget, or training output is changed. Confirmation remains closed. The script is outside `scripts/` to keep the old source-hash file set unchanged. The old Phase 5D verifier additionally checks the original commit and environment: to replay the training verifier, use the original Phase 5D commit in a separate checkout, not this new commit.

## Apply and benchmark first

From the Phase 5D working tree (commit 75e779f), apply the patch with `git apply --check` then `git apply`, run `python -m pytest -q tests/test_phase6a.py`, commit only the new files, then share that commit with teammates. Run from the repository root. Do not commit run data. Every participating host must use the same source and the same Python, NumPy and SciPy versions recorded in training; the new runner records complete environment and commit details. Native LF/CRLF differences are accepted only when the old source hashes match after line-ending conversion. Raw files and records remain in each output directory. Do not edit them.

On the original Windows machine, create the frozen plan from the uploaded results archive:

```powershell
.\.venv\Scripts\python.exe refinement/phase6a.py plan --archive "$HOME\Downloads\RTMixing_Phase5D_Results.zip" --plan runs/phase6/plan.json
.\.venv\Scripts\python.exe refinement/phase6a.py benchmark --plan runs/phase6/plan.json --grid 256 --workers 4 --output runs/phase6/benchmark-256-w4
Get-Content runs/phase6/benchmark-256-w4/complete.json
```

The plan must report 65 labels and 520 trajectories. Benchmark contains six fixed cases (two training perturbations, no field and the two seed-2026 winning schedules). It is not a production refinement or confirmation. Each host benchmarks the same cases. Try a new output path for each worker count. The 512 benchmark is separately available using `--grid 512 --workers 1` and a new output path. Do not assume 8 workers are safe for 512. Runtime and memory on each actual host must be measured. If interrupted, add `--resume` with the same plan, machine environment, commit and shard settings. Completed trajectories will not be overwritten; worker count can be reduced on resume. Do not edit the plan or completion files.

## Distribute after benchmark review

Copy the exact plan JSON and the complete reference 256 benchmark directory from the original host to all participating hosts (including all fields.npz files); use file transfer, not Git. Each host creates its own local benchmark directory. The local and reference calibration must match the plan, and the runner checks field differences <= 1e-8, scalar diagnostics <= 1e-8, and identical winding curves. These are conservative engineering checks, not convergence or statistical evidence. If they fail, stop and review; do not loosen thresholds after seeing results.

Choose one shard count and a unique zero-based index for each shard. For three hosts, indices 0/1/2 correspond to seeds [42,45,48], [43,46,49], [44,47], and 195/195/130 trajectories. Give the smallest shard to the slowest host. All schedules for a given perturbation stay together. Each host uses its own measured safe worker count. Example for shard 0 on the reference host (other hosts change index, output and local benchmark path):

```powershell
.\.venv\Scripts\python.exe refinement/phase6a.py run --plan runs/phase6/plan.json --grid 256 --shards 3 --index 0 --workers 4 --local-benchmark runs/phase6/benchmark-256-w4 --reference-benchmark runs/phase6/benchmark-256-w4 --output runs/phase6/shard-0
```

Only launch after benchmark review. `--workers 4` is an example, not an established optimum. For a one-host campaign use `--shards 1 --index 0`. For two hosts use `--shards 2` with indices 0 and 1. Do not change the shard count mid-campaign; never merge outputs from different plans. A completed shard's `complete.json` is not by itself enough for collection: transfer its whole directory, preserving relative paths. The output directories are independent; do not run multiple writers against one directory.

On the original host after all three shards arrive, using the original 128-grid raw fields in `runs/phase5d`:

```powershell
.\.venv\Scripts\python.exe refinement/phase6a.py collect --plan runs/phase6/plan.json --outputs runs/phase6/shard-0 runs/phase6/shard-1 runs/phase6/shard-2 --coarse-root runs/phase5d --output runs/phase6/refinement-256.json
```

Collection verifies complete shard identity, record/field checksums, common reference calibration, field shape and sampled bounds, and exact coverage. It computes the original aggregate scores, the 128-to-256 field RMS/width/topology screens for all labels, and the paired contrast screens for all topology-vs-classical and conventional pairs. No automatic winner or confirmation gate opening. 512 production is intentionally unavailable pending intermediate review. Dense time/threshold/scale checks, independent solver validation, and full confirmation remain separate work.

## Verification limitations

The archive integration check used the actual Phase 5D results. The targeted local test suite runs reduced-grid physics, fault injection, partitioning, source-line-ending verification, and calibration/collection guards. The container does not have the original Windows numerical environment. Actual high-resolution benchmarks, cross-machine calibration, and complete 520-case collection are not yet performed. The new runner enforces exact training Python/NumPy/SciPy versions, which may limit available HPC environments; do not bypass this requirement casually. If necessary, validate a documented environment change before running production. Raw training fields are not included in the uploaded ZIP and remain required locally for 128-to-256 field convergence.
