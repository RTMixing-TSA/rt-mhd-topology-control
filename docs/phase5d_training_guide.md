# Phase 5D — Restartable production training infrastructure

**Training only. Confirmation gate CLOSED.** This is an execution layer for the Phase 5C optimizer, not a new physical or scientific model. Do not change the solver, topology scale, objective, constraints, training seeds, optimizer budget, or reserved confirmation seeds in order to improve results. The final production/confirmation protocol is still subject to team review; training data are development data.

## What this runner does

`scripts/phase5d_production.py` runs the existing Phase 5C `differential_search`, `aggregate`, `sample_metrics`, and MHD solver unchanged. The full profile fixes `SearchDesign()` (128 × 129 simulation grid, 25 times, 33 thresholds, 256 × 257 observation grid, sigma 1/28, A=.1, Re=Pe=1200, Pm=1, budget .04, five nodes, population 20, twenty generations after initialization, eight training seeds 42–49, two matched optimization arms). Optimizer seeds are restricted to 2026, 2027, and 2028. No confirmation runner is included. The pilot profile is identical to the earlier Phase 5C pilot settings. Each full pair requests 840 candidate evaluations, up to 6,720 candidate trajectories plus 40 baseline trajectories and up to 160 raw-field reproductions of shortlisted trajectories. Caching and peak rejection can reduce work. The scientific results still need finalist refinement and independent confirmation.

- **Checkpoints and resume:** one immutable record per completed trajectory and per evaluation. Files are published atomically after writing and flushing; an interrupted staging directory is ignored, not treated as complete. Only the parent writes into the checkpoint store. On resume the same RNG-seeded optimizer is replayed from the beginning, comparing any already committed evaluation to its prior record and running only missing trajectories. It is not a serialized optimizer object; replay has overhead. Replays preserve the exact candidate ordering, feasibility, tie breaking, and selection rule. A checksum failure, mismatch, missing required raw file, or changed environment stops the runner; nothing is silently repaired. Use a separate fresh directory when changing versions or study settings.
- **Storage:** explicitly choose `--retention sampled` (all canonical control fields, deterministic hash-based approximately 1% of custom candidate trajectories, and all shortlisted candidates from both arms; all candidates retain full-precision per-time diagnostics, configuration, schedule, raw NPZ hash and evaluation history), or `--retention all` (all raw fields). The sampled policy is an explicit change from the draft all-raw archival proposal; use it only if the team accepts the storage/reproduction trade-off. Hash-based selection uses the schedule and seed, not the score. Missing nonselected raw fields are intentional, not failed results. The selected shortlist raw fields are rerun if needed and the original compressed-byte hash and every diagnostic must match before accepting them. This does not save all candidate fields for future arbitrary retrospective diagnostics; reruns in the same environment are necessary. Do not delete prior archives or alter retention on resume. Estimates depend on the actual trajectory count, size, and shortlist overlap.
- **RAM and progress:** only one DE population's trajectory records and a bounded number of in-flight futures are held by the parent. Existing DE keeps compact evaluation histories in memory. Raw arrays are local to each worker, with retained compressed bytes returned to the parent. Workers are launched with spawn; numerical libraries are configured for one thread per process. The runner reports batch progress, elapsed time and approximate ETA (upper-work extrapolation, not a guaranteed duration). RAM/disk are sampled during dispatch; low resource availability stops new submissions and drains already active work. This is a guard, not a guarantee against an OOM, disk failure, or abrupt power loss. Keep other applications closed, and never run two campaigns concurrently on this laptop. Windows uses GlobalMemoryStatusEx; Linux uses MemAvailable and, where available, the cgroup limit. Other platforms may not expose RAM through this implementation.
- **Interruption:** Ctrl+C once requests a graceful stop (finish active jobs, save them, stop with code 2). A hard kill or power loss may lose in-flight work or leave staging files; completed checkpoints are intended to survive, but cannot be guaranteed after a hardware/power failure. Do not delete lock or staging files manually. The OS releases the run lock on exit. Failed numerical jobs are not scored as infeasible controls; investigate, keep records, and retry only if appropriate. A second Ctrl+C may interrupt the drain. Run the same command with `--resume` after freeing resources; do not change commit, package versions, Python executable, retention or design. Worker count and resource thresholds may be changed on resume, with session provenance. Run lock protects one output directory, not the whole computer.
- **Provenance and review:** manifest records Git commit, all Python source hashes, full installed-package versions, executable, platform, scientific design, and retention. Clean Git working tree required. Session files record worker count, reserve settings, elapsed time, errors and resource minima. A resumed `result.json` elapsed time is that session's duration, not total campaign duration; sum the session records, and note a hard kill may leave a start without an end. `verify` replays both DE histories without invoking simulations, validates checksums and required shortlist fields, and compares the reconstructed scientific output with the final result. It is a consistency audit, not independent scientific validation. Records are checksummed against accidental corruption, not cryptographically signed against malicious editing. Actual Windows resource/interrupt behavior needs local smoke verification. The runner uses Python 3.11 or later (the user already has 3.14.7). See `phase5d_review.md` for tests actually executed.

## Windows quick start

From the **new** clone `C:\GitHub\rt-mhd-topology-control`, not the OneDrive backup. Apply and commit the Phase 5D patch before benchmarking or training. Commit the handoff too before starting; the runner checks Git HEAD and source/environment identity on resume. Ensure the Python venv already installed in Phase 5C still works. Do not update dependencies mid-campaign.

1. Reboot to free RAM; plug in the laptop, keep vents unobstructed, disable sleep while plugged in, and keep other applications closed. Check free space. The default stop reserve is 5 GiB free disk and 1.5 GiB available RAM, not a prediction of total disk usage. Aim for at least 10–20 GiB free for sampled training, preferably much more for raw validation/refinement archives. For all raw training fields, the earlier measured upper estimate was approximately 45 GB before refinement. A full fine-grid shortlist campaign can take substantially more disk space; estimate separately before launching it.

```powershell
cd C:\GitHub\rt-mhd-topology-control
git status
.\.venv\Scripts\python.exe -m pip check
Get-PSDrive C | Select-Object Name,@{N='FreeGiB';E={[math]::Round($_.Free/1GB,2)}}
```

2. Run the new infrastructure pilot, a distinct directory from the earlier local Phase 5C pilot. This does not touch reserved seeds.

```powershell
.\.venv\Scripts\python.exe scripts/phase5d_production.py train --profile pilot --optimizer-seed 2026 --output runs/phase5d/smoke --workers 2 --retention sampled
.\.venv\Scripts\python.exe scripts/phase5d_production.py verify --profile pilot --optimizer-seed 2026 --output runs/phase5d/smoke --retention sampled
```

Both commands must succeed; normal output is `COMPLETE` and `VERIFIED`. A stopped run may be resumed with `--resume` on the **train** command, not `verify`. The initial pilot normally has 30 distinct trajectories and 20 evaluation records; shortlist reconstruction adds reruns, not new distinct trajectory records. Output directory must not already hold unrelated files. Keep the previous pilot intact.

3. Benchmark actual 128-grid jobs, identical seeds and schedules at each worker count. This is development-only and does not reuse results in training. The baseline and ramp are representative probes, not a guarantee of candidate runtimes; different schedules and cooling affect throughput. 16 trajectories per worker setting. Use 1/2/4/6/8 for full scaling, or 2/4/6/8 to save time. If a resource threshold is reached, only the completed settings are ranked. Read `result.json` for per-setting time, resource minima, and estimated upper training hours. A fastest setting near the RAM threshold may be less suitable than a slightly slower setting with headroom. Stop if thermal throttling or instability is severe.

```powershell
.\.venv\Scripts\python.exe scripts/phase5d_production.py benchmark --output runs/phase5d/benchmark --workers 2 4 6 8
$b = Get-Content runs/phase5d/benchmark/result.json -Raw | ConvertFrom-Json
$b.results | Format-Table workers,status,seconds,trajectories_per_second,min_available_ram_bytes,min_free_disk_bytes
$b | Select-Object fastest_tested_workers,estimated_upper_training_hours,estimated_full_raw_training_gib,estimated_sampled_raw_training_gib,estimated_trajectory_record_gib
```

4. Choose a stable worker count based on the benchmark and resource headroom. Review the proposed protocol and retention choice with the team before committing to the full search; no confirmation seeds are used. Four workers is a reasonable initial choice for this 8-core laptop **only if** the benchmark supports it. Each matched pair is independently restartable. Below uses four as an example; substitute the measured safe choice. Use `--retention all` instead of `sampled` if all candidate raw fields must be kept and disk capacity allows it. Never switch retention after starting a run.

```powershell
$w = 4
.\.venv\Scripts\python.exe scripts/phase5d_production.py train --optimizer-seed 2026 --output runs/phase5d/train-2026 --workers $w --retention sampled
.\.venv\Scripts\python.exe scripts/phase5d_production.py verify --optimizer-seed 2026 --output runs/phase5d/train-2026 --retention sampled
```

If interrupted or paused by a guard, preserve everything and run:

```powershell
.\.venv\Scripts\python.exe scripts/phase5d_production.py train --optimizer-seed 2026 --output runs/phase5d/train-2026 --workers $w --retention sampled --resume
```

Repeat train and verify for 2027 and 2028 sequentially after verifying the first pair. For a fresh series, a PowerShell loop (stops on nonzero native exit code):

```powershell
foreach ($seed in 2026,2027,2028) {
    .\.venv\Scripts\python.exe scripts/phase5d_production.py train --optimizer-seed $seed --output "runs/phase5d/train-$seed" --workers $w --retention sampled
    if ($LASTEXITCODE -ne 0) { break }
    .\.venv\Scripts\python.exe scripts/phase5d_production.py verify --optimizer-seed $seed --output "runs/phase5d/train-$seed" --retention sampled
    if ($LASTEXITCODE -ne 0) { break }
}
```

Do not restart the loop blindly after a pause; resume the affected pair and verify it, then start the remaining seeds. If the first pair is already complete, begin the loop at 2027. Do not push `runs/` or raw archives to GitHub; keep backups outside Git/OneDrive. Save manifests, result JSON, evaluations, trajectory records, raw data, session/failure records, benchmark results and the exact software revision together. The output format is compatible with Phase 5C's `phase5c_refine.py` (reads the result's frozen schedules and manifest and regenerates finer fields, not discarded candidate fields). The old refinement runner is not made restartable by this patch; plan separate refinement jobs and resource budgets after training.

## Scientific gate after training

Do NOT run any confirmation seed (100–119), choose outcomes using them, regenerate the historical manuscript/figures, or merge into `main`. Inspect all three training histories and the entire shortlisted candidate set, including failed/infeasible runs; compare both arms and fixed baselines under the predeclared rules. Finalist verification at 128/256/512, time/threshold/observation-scale sensitivity, dense mixing constraints, cross-solver/physical budgets, and statistical confirmation are outstanding. The new runner is not evidence that our hypothesis is true.
