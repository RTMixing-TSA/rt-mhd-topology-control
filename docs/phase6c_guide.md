# Phase 6C: development-only 512 grid refinement

Original infrastructure was added on scientific-validation at 4ac30ed (not main). Apply the subsequent expanded-selection patch on the committed Phase 6C branch before production. Do not change the old plan, solver, raw data, Python environment, or 6A files. This adds a separate runner. It is tested locally in Linux with different package versions; the original Phase 6C tests also passed on Windows, but the expanded selection requires a new Windows test run. First perform local tests and review real 512 benchmark comparisons. No confirmation access. Selection is explicitly post-256 development selection, not an independent test. Five controls plus, for each arm and optimizer initialization, the original rank-zero winner, lowest feasible 256 topology score, and lowest feasible 256 original arm objective (12-decimal tie grouping, lexical label). Deduplicate overlapping winners. Actual selection: 18 labels x 8 physical seeds = 144 trajectories. Selection schema v2. Preserve any v1 selection as superseded; generate the v2 selection at a new path before production. No exclusion based on contrast, no seed selection, no revised physics. Report the full 256 results as well as this subset. 512 grid comparisons do not establish continuum convergence; sampling and independent solver checks still pending.

## Install on primary first (after its benchmark stopped)

```powershell
cd C:\GitHub\rt-mhd-topology-control
git status --short
git log -1 --oneline
git apply --check "$HOME\Downloads\mhd-phase6c.patch"
git apply "$HOME\Downloads\mhd-phase6c.patch"
$env:RT_PHASE5D_ARCHIVE = "$HOME\Downloads\RTMixing_Phase5D_Results.zip"
$env:RT_PHASE6B_RESULT = "$PWD\runs\phase6\refinement-256.json"
$testTemp = Join-Path $PWD ("runs\pytest-phase6c-" + [guid]::NewGuid().ToString())
.\.venv\Scripts\python.exe -m pytest -q tests/test_phase6a.py tests/test_phase6c.py --basetemp "$testTemp"
```

Expect 14 passed if both paths are available. If failure, stop. On success commit ONLY new files:

```powershell
git add refinement/phase6c.py tests/test_phase6c.py docs/phase6c_guide.md
git commit -m "Phase 6C: Add paired seed-batch 512 refinement and calibration reuse"
git push origin scientific-validation
.\.venv\Scripts\python.exe refinement/phase6c.py select --plan runs/phase6/plan.json --fine256 runs/phase6/refinement-256.json --output runs/phase6/selection-512-v2.json
```

Expected 144 jobs. Copy selection-512-v2.json and refinement-256.json to runs/phase6 on secondary hosts. Preserve originals and the older plan. Do not pull new code while 512 benchmarks are active (the old runner checks HEAD). After each secondary finishes, get its completion JSON and pull the new commit with `git pull --ff-only`. Do not upgrade packages. Reference is the first complete dedicated Ryzen 2 benchmark if valid; copy its ENTIRE benchmark-512-w1 directory to the other hosts as `runs/phase6/benchmark-512-reference-w1`, preserving their local `benchmark-512-w1`. If Intel finishes first, it can be the common reference instead; do not use different references for different batches. On the reference host use its own local benchmark as reference. Do not begin production until the actual reference and numerical comparison have been reviewed.

## Compare and run (example for secondary host after full benchmark)

```powershell
.\.venv\Scripts\python.exe refinement/phase6a.py compare --plan runs/phase6/plan.json --grid 512 --benchmarks runs/phase6/benchmark-512-reference-w1 runs/phase6/benchmark-512-w1
```

Run only after all six pass (reference host uses its own reference, no compare-to-self CLI needed). One batch per physical seed, exactly 18 trajectories, independently scheduled. No need to finish simultaneously. For example on Intel, seed 44:

```powershell
.\.venv\Scripts\python.exe refinement/phase6c.py run --plan runs/phase6/plan.json --fine256 runs/phase6/refinement-256.json --selection runs/phase6/selection-512-v2.json --seed 44 --local-benchmark runs/phase6/benchmark-512-w1 --reference-benchmark runs/phase6/benchmark-512-reference-w1 --workers 1 --output runs/phase6/seed-44
```

Reference host uses `--reference-benchmark runs/phase6/benchmark-512-w1`. Assign seeds exactly once (42-49). Give reference host seed 42 or 43 to reuse 3 local benchmark cases on that seed; give the other dedicated host the other seed to reuse its 3 local benchmark cases. Main can take any remaining seed after short calibration. Reuse records and fields only from the same host, checked against common reference; six new production simulations avoided if both dedicated hosts own 42/43. Reused records retain original timings and hashes. More workers only after measured resource/performance review. No automatic scheduling or remote management. For interrupted batch resume same host/identity/path, append `--resume`; worker count and admission hours can change. Never copy partial batches to another machine for resume. Ctrl+C once drains active tasks; do not press twice unless necessary. `--admission-hours 8` stops admitting tasks after 8 hours and drains active tasks; it is NOT a hard wall-clock deadline. Allow extra time for active trajectories and validation. Do not assume a second batch can finish in 9 hours. Preserve completed batch directories in full.

## Primary short calibration at bedtime

With full reference available, use the paused original benchmark as input (do NOT resume Phase 6A after new commit). This compares all completed local cases and computes only missing cases from fixed seed 42 calibration set (three schedules); if the one old trajectory is from 42, only two new cases. Then production rechecks calibration. Use one worker initially; ensure memory available, plugged in, sleep disabled.

```powershell
.\.venv\Scripts\python.exe refinement/phase6c.py calibrate --plan runs/phase6/plan.json --local-benchmark runs/phase6/benchmark-512-w1 --reference-benchmark runs/phase6/benchmark-512-reference-w1 --workers 1 --output runs/phase6/calibration-512-short
```

Expected `512 CALIBRATION PASSED`. Do not start production if comparison fails. Example for main assigned seed 45 (only example, coordinate assignments):

```powershell
.\.venv\Scripts\python.exe refinement/phase6c.py run --plan runs/phase6/plan.json --fine256 runs/phase6/refinement-256.json --selection runs/phase6/selection-512-v2.json --seed 45 --local-benchmark runs/phase6/benchmark-512-w1 --reference-benchmark runs/phase6/benchmark-512-reference-w1 --short-calibration runs/phase6/calibration-512-short --workers 1 --admission-hours 7 --output runs/phase6/seed-45
```

If calibration takes 1 hour or more, account for it separately from admission hours. Do not use unattended multi-command scripts that continue after nonzero exit. Main only needs 3 fixed calibration cases (reduced engineering screen, not identical coverage to the 6-case dedicated hosts). If additional production agreement is needed, repeat matched cases separately; no outcome-dependent acceptance threshold changes.

## Collect only after all eight batches complete

Copy all entire `seed-42` ... `seed-49` folders to primary. Keep the 256 shards intact. Collection recomputes selected 256 aggregates from original records and checks raw field integrity and 512 coverage, common reference, and 256-to-512 field/width/topology differences. Corrected contrast screen requires contrast minus observed grid sensitivity > 1e-12, avoiding floating-point ties; this is not a rigorous error bound. Original 256 JSON remains unchanged. All failures retained. No automatic selection or confirmation.

```powershell
.\.venv\Scripts\python.exe refinement/phase6c.py collect --plan runs/phase6/plan.json --fine256 runs/phase6/refinement-256.json --selection runs/phase6/selection-512-v2.json --outputs runs/phase6/seed-42 runs/phase6/seed-43 runs/phase6/seed-44 runs/phase6/seed-45 runs/phase6/seed-46 runs/phase6/seed-47 runs/phase6/seed-48 runs/phase6/seed-49 --coarse-outputs runs/phase6/shard-0 runs/phase6/shard-1 runs/phase6/shard-2 --output runs/phase6/refinement-512.json
```

Limitations: no actual 512 benchmark records in the review environment, no full-scale Windows run, no performance-changing solver modifications. Local tests use reduced physical workloads and real selection archive. Collection on actual data not yet exercised. Benchmark reuse across commit is allowed only because the known Phase 6A ancestor and frozen source hashes are verified; package environment must match except the editable package's git commit text. Source hash of new runner frozen in selection. Never bypass these checks. Primary shorter calibration is a cost-saving engineering compromise. Full validation remains outstanding.
