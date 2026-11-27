# Project handoff — Topology-Aware Magnetic Control of Rayleigh–Taylor Mixing

**Snapshot:** November 26, 2026 (US Central time) / November 27 UTC.  
**Current stage:** Phase 5C pushed at `1996b02`; user reports local pilot success. Phase 5D restartable training infrastructure implemented and tested in the assistant environment, awaiting user upload and Windows smoke test/benchmark. Full training, finalist refinement and confirmation are not yet executed.  
**Production/confirmation gate: CLOSED.** Do not present development results as confirmatory results or use reserved seeds to tune the method.

## 0. READ FIRST — Phase 5D update (supersedes old execution commands below)

The user requested all infrastructure improvements tonight so they can start tomorrow. The latest patch is `mhd-phase5d.patch`; the new authoritative operational guide is `docs/phase5d_training_guide.md`. Apply the patch to the `scientific-validation` branch (base includes commit `1996b02`), commit it and this updated handoff before running. Do not change Git HEAD, source or package environment during any run or between its pause and resume; this runner explicitly checks those identities. The original Phase 5C solver and scientific search are unchanged. The earlier non-resumable `phase5c_campaign.py` command is now superseded for long runs.

- `scripts/phase5d_production.py` adds a training-only `train`, `verify`, `benchmark` CLI. Per-trajectory and per-evaluation atomic, checksummed disk checkpoints allow deterministic replay of the original differential evolution algorithm. Active jobs are bounded by workers; only one population batch of trajectory samples is kept in memory. Ctrl+C pauses/drains active jobs; use the identical train command plus `--resume`. Session and failure logs, package versions, Git/source hashes, RAM/disk reserves and progress/ETA are recorded. No automatic OS restart; abrupt power loss may lose in-flight work. Python 3.11+ is needed for the new runner (local user has 3.14.7). The Windows-specific resource/interrupt behavior still needs the local smoke test.
- Storage modes: `--retention sampled` explicitly retains all candidate metrics, configurations, exact schedules and raw NPZ hashes, plus all canonical controls, a score-independent hash-selected ~1% sample of other candidates, and every shortlisted raw trajectory from both arms. Shortlist raw fields are regenerated and checked against original raw hashes and diagnostics when omitted initially. It is a change from the earlier proposed all-raw retention policy; the team should accept it or use `--retention all` from the beginning. Do not switch mode on resume. Retain original raw archives. Estimated sampled raw training ~2 GB vs all raw ~45 GB, excluding record overhead and refinement; actual storage and runtimes must be measured.
- Real assistant-environment validation: interrupted a 64-grid pilot after 9 complete trajectories; resumed only the remaining 21 unique trajectories and regenerated 20 shortlist fields. All scientific baselines, all 20 candidate evaluation records, and selected schedules match the archived Phase 5C pilot exactly. The read-only replay audit verified all 30 trajectories. Eight new infrastructure tests and 11 targeted existing tests passed (19/19). A first attempted interruption inherited ignored SIGINT from a noninteractive launcher; corrected with an explicit parent handler and retested. The full search has NOT been executed, the entire test suite was not rerun, and none of seeds 100–119 have been accessed.
- User hardware: Ryzen 7 8845HS, 8 physical cores/16 threads, usable RAM 13.8 GB, memory previously 86% occupied, NVMe SSD. The user plans to free storage and reboot tomorrow morning. The Phase 5C local pilot works according to the user; actual local output and storage after cleanup have not been inspected.

### Morning commands (new runner)

```powershell
cd C:\GitHub\rt-mhd-topology-control
git status
.\.venv\Scripts\python.exe -m pip check
Get-PSDrive C | Select-Object Name,@{N='FreeGiB';E={[math]::Round($_.Free/1GB,2)}}
.\.venv\Scripts\python.exe scripts/phase5d_production.py train --profile pilot --optimizer-seed 2026 --output runs/phase5d/smoke --workers 2 --retention sampled
.\.venv\Scripts\python.exe scripts/phase5d_production.py verify --profile pilot --optimizer-seed 2026 --output runs/phase5d/smoke --retention sampled
.\.venv\Scripts\python.exe scripts/phase5d_production.py benchmark --output runs/phase5d/benchmark --workers 2 4 6 8
$b = Get-Content runs/phase5d/benchmark/result.json -Raw | ConvertFrom-Json
$b.results | Format-Table workers,status,seconds,trajectories_per_second,min_available_ram_bytes,min_free_disk_bytes
$b | Select-Object fastest_tested_workers,estimated_upper_training_hours,estimated_full_raw_training_gib,estimated_sampled_raw_training_gib,estimated_trajectory_record_gib
```

Choose a safe worker count based on the measured throughput and memory headroom, review provisional protocol and archival choice, then use the training command (4 workers is an example, not a measured recommendation):

```powershell
$w = 4
.\.venv\Scripts\python.exe scripts/phase5d_production.py train --optimizer-seed 2026 --output runs/phase5d/train-2026 --workers $w --retention sampled
.\.venv\Scripts\python.exe scripts/phase5d_production.py verify --optimizer-seed 2026 --output runs/phase5d/train-2026 --retention sampled
```

If paused, rerun the **train** command above with `--resume`, not a new run in the same directory without that flag. Repeat sequentially for optimizer seeds 2027 and 2028 only when previous pair passes verification. Follow the guide for all commands, including a stop-on-error PowerShell loop. The full search remains training/development only. Fine-grid refinement (`phase5c_refine.py --search runs/phase5d/train-2026 ...`) is compatible but not yet made restartable. Estimate its storage/runtime separately before starting. No confirmation runner is included, and the scientific gate remains CLOSED. Do not commit runs or raw archives to Git. Seek team review before confirmation.

## 1. Instructions for the next assistant / research team

This is a continuation of a research project, not a new project proposal. Use the current repository and its documented scientific decisions as the source of truth. The original proposal is historical; departures from it are acceptable if scientifically justified. Retain the current 2D, open-loop, dimensionless Boussinesq MHD scope unless evidence requires changing it. Do not require PLUTO, 3D, persistent homology, or feedback control merely because they were originally proposed. Do distinguish mandatory corrections from optional extensions.

The user wants a coder → adversarial reviewer → independent numerical verification workflow, with multiple review passes, explicit disclosure of mistakes, failed tests, unverified claims, and decisions made without team guidance. The same assistant performing separate review passes is not independent human peer review. Do not fabricate executions, files, citations, data or test passes. Preserve negative results and historical datasets. Do not tune settings to force a favorable result. Never merge into `main` or touch original results without explicit approval. Provide patches for the `scientific-validation` branch when code changes are needed; use `git apply --check` and review staged diffs before committing.

## 2. Repository and local machine

- Private repository: https://github.com/RTMixing-TSA/rt-mhd-topology-control
- Working branch: `scientific-validation`; original `main` preserved.
- User-confirmed clean and synchronized HEAD **`1996b02`** (before handoff and local pilot; check current HEAD again).
- Windows PowerShell working directory: `C:\GitHub\rt-mhd-topology-control`.
- Old OneDrive clone is a backup only. Git maintenance failed to remove internal directories there; `git fsck --full` passed. Fresh clone outside OneDrive also passed integrity check. Do not use old clone for experiments; do not delete it without user approval.
- GitHub Desktop is optional. Terminal commands are reliable; `git --no-pager` avoids the `less` viewer.

| Commit (abbreviated) | Stage |
|---|---|
| `d5e09c4` | Original pre-correction base |
| `5c2c0fc` | Phase 1 physics correction |
| `ecd5b26` | Phase 2 nonlinear verification |
| `3683ee1` | Phase 3 periodic topology |
| `7dfd5fe` | Phase 4 controlled optimization |
| `c5cb50c` | Phase 5 scale-aware topology and resolution |
| `b6b43a0` | Phase 5B high-resolution and independent spectral reference |
| `1996b02` | Phase 5C scale-aware optimization and frozen-candidate checks |

**User hardware:** AMD Ryzen 7 8845HS, 8 physical cores, 16 logical processors, integrated Radeon 780M graphics, NVMe SSD. Screenshot showed 13.8 GB usable RAM, 11.9 GB occupied (86%), ~9 days uptime. Free SSD capacity is not yet known. CPU is suitable, but memory and sustained cooling must be measured. Current solver is CPU-based, not GPU/NPU-accelerated. Use 2–4 workers for initial checks after freeing memory; benchmark 4/6/8 rather than assuming more workers are faster. Avoid concurrent campaigns until resource use is measured.

**Local Python environment:** Python 3.14.7, `.venv` created; `pip install -e ".[dev]"` succeeded with NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.1, matplotlib 3.11.2, pytest 9.2.0. This differs from the earlier development environment (e.g. Phase 1 used Python 3.13.5, NumPy 2.3.5, SciPy 1.17.0). Do not assume bitwise agreement across platforms/versions; check numerical outputs and document environment. Optional Numba acceleration is not shown installed and is not needed for ordinary search. Do not install it blindly on this Python version. Do not unnecessarily upgrade packages during a campaign.

## 3. Authoritative files and archives

Read the actual source files before changing code, especially the script README and the current review/protocol. These are in the branch at the snapshot above:

- `docs/experiment_log.md`, `docs/phase1_physics_review.md`, `docs/phase2_nonlinear_review.md`, `docs/phase3_topology_review.md`, `docs/phase4_optimization_review.md`, `docs/phase5_resolution_review.md`, `docs/phase5b_review.md`, `docs/phase5b_protocol.md`, `docs/phase5c_review.md` (verify exact early filenames in checkout if needed).
- `solver_interface/mhd_solver.py`: current finite-difference physical solver. Synthetic demo is not research evidence. PLUTO adapter is not the production backend.
- `topology_analysis/`: periodic digital topology, classical mixing metrics, winding-aware scale topology (`scale_topology.py`).
- `optimization/controlled_study.py`: matched field cost, common constraints, legacy controlled pilot; `optimization/scale_study.py`: current development search and seed restrictions.
- `scripts/README.md`: exact CLI usage; `scripts/phase5c_search.py`, `phase5c_campaign.py`, `phase5c_refine.py`, `phase5c_dense_feasibility.py`, `phase5c_finalist_audit.py`, `phase5c_driven_check.py` (all under `scripts/`). `scripts/spectral_reference.py` and `scripts/spectral_driven.py` are separate reference implementations; optional `scripts/fast_unmagnetized.py` is an accelerated version of the same zero-field discretization, not an independent model.
- `validation/phase2/` through `validation/phase5c/`: tracked validation summaries, manifests and data. `tests/`: software and scientific verification tests. CI was enabled for the validation branch in Phase 2; remote test outcome has not been verified in this conversation.
- `manuscript/`: original manuscript and CSVs are LEGACY, not valid production results. Original figures remain preserved. No final LaTeX manuscript yet.

Keep downloaded raw archives **outside Git/OneDrive** in an appropriately backed-up research-data location. Raw archives from phases 2, 5A, 5B, 5C are not wholly stored on GitHub. Filenames: `mhd-phase2-validation-data.zip`, `mhd-phase5-raw-fields.zip`, `mhd-phase5b-raw-fields.zip`, `mhd-phase5c-raw-fields.zip`. Keep earlier patches/reviews and the original `rt-mhd-topology-control-main (1).zip` if available. Verify SHA-256 and source manifests before relying on them. Executed source snapshots sometimes differ from later bug-fixed reporting scripts; preserve both. Attach latest branch ZIP, this handoff, and relevant logs/reviews to new chat if GitHub connector cannot read private repository. Do not assume previous sandbox paths survive a new chat.

## 4. Research question and model

**Primary question:** Under matched magnetic actuation cost and a common nontrivial mixing envelope, does adding a winding-aware mixing-zone topology objective to an otherwise identical conventional open-loop optimizer improve morphology in a specified 2D miscible Boussinesq MHD model? Secondary comparisons are fixed-cost canonical magnetic protocols. This is not a claim of 3D turbulence control, feedback control, real electromagnet energy savings, or universal optimality.

All variables dimensionless. Domain `[-1,1] × [-1,1]`, periodic x (endpoint excluded), bounded y (both wall nodes included). Nested grids N × (N+1). Fixed concentration wall reservoirs (c=0/1), zero normal velocity, homogeneous induced magnetic potential and wall vorticity. Wall exchange is allowed, so discrete mass balance is not exact closed-container conservation. Initial tanh interface sharpness 28, amplitude .05, primary mode 3, fixed deterministic multimode bandwidth 12, zero initial velocity and induced field. `c` (sometimes named `rho` in code) is normalized concentration, not dimensional density. Gravity g=17 preserves earlier nondimensional buoyancy scaling, not SI gravity.

With streamfunction phi, induced magnetic potential psi, horizontal imposed field b(t), vorticity omega and current j:

```text
u = (phi_y, -phi_x),    B = (b(t)+psi_y, -psi_x)
omega = -lap(phi),      j = -lap(psi)
c_t + u.grad(c) = (1/Pe) lap(c)
omega_t + u.grad(omega) = -2*A*g*c_x + B.grad(j) + (1/Re) lap(omega)
psi_t + u.grad(psi) = -b(t)*v + (1/(Re*Pm)) lap(psi)
```

The externally maintained uniform magnetic component is a prescribed idealized forcing, not a physical coil model. The induction sign follows the specified potential convention. Magnetic suppression must emerge from velocity/induction coupling, never hardcoded scalar smoothing or artificial pockets. Current discretization: consistent finite-difference Laplacian/FFT-DST Poisson inversion, limited conservative advection, explicit diffusion, SSPRK3, adaptive CFL; midpoint field within each step and alignment with schedule knots. Output-time preview avoids altering the canonical trajectory. The limiter and collocated discretization introduce numerical dissipation; no exact energy conservation claim. The Boussinesq approximation is best justified for low density contrast; primary A=.1, higher A exploratory only.

## 5. Current objective and provisional protocol

The Phase 5B protocol is forward-looking and needs review/freeze before confirmation. Do not confuse it with a completed preregistration.

- Primary physical setup: A=.1, Re=Pe=1200, Pm=1, g=17, T=1.
- All matched-cost controls use E = integral B(t)^2 dt = .04, B_peak <= .75. For K equally spaced nodes, E = T/[3(K-1)] sum(b_i^2 + b_i*b_(i+1) + b_(i+1)^2). Normalize candidate directions to this exact cost; reject above cap. E is an actuation proxy, not electrical energy. No field is a reference, not equal-cost. Canonical static B=.2; delayed, pulse, ramp-hold-decay also matched in cost. Equal-peak comparisons are separate and secondary. Weak budget .01 is an exploratory numerical stress test that failed 128/256 topology screens.
- Mixing intensity m=4*c*(1-c); observe c on fixed common diagnostic lattice, optional Gaussian smoothing only in diagnostics, never inside PDE. Superlevel masks m>=tau; periodic x, foreground connectivity 8 (code 2), dual background 4. beta0 components, beta1 independent cycles; winding rank r in {0,1} distinguishes circumferential cycles from contractible loops. D_tau=abs(beta0-1)+(beta1-r)+(1-r). This favors one wrapping band, not a universal definition of optimal mixing. Time and threshold trapezoidal averages give J_topo.
- Primary diagnostic lattice 256 × 257, sigma=1/28, 33 thresholds [.1,.9], 25 equally spaced times [0,1]. Initial 10–90% thickness ~.07847; diffusion length sqrt(2*T/Pe)=.04082 offers a comparable physical scale but not unique justification. Report sensitivity at sigma=0, 1/56, 1/28, sqrt(2/1200), 2/28; dense 49 times, 65 thresholds, 512 diagnostic lattice, 4/8 connectivity. Do not choose scale based on desired result. This is sampled digital topology, not full persistent homology.
- Mixing width W=6*integral(mean_x(c)*(1-mean_x(c)))dy; normalized W_hat=W/3; absolute mixedness M_abs=area average of 4*c*(1-c). Phase 2 width used factor 4 instead of 6: convert before comparisons. J_classical=time average of (W_hat+M_abs)/2. J_topology-aware=J_classical+lambda_T*J_topo (lambda_T=1 provisional). Common envelope: final W_hat 50–110% of matched zero-field final width; max sampled W_hat<=.8; max sampled M_abs<=.6. Each seed must be feasible. Check 49 samples and report sampled-time, not continuous, constraints. These are design preferences rather than externally validated engineering requirements.
- DE/rand/1/bin with mutation .8, crossover .7; identical initial population/random stream across two arms; different selections may produce different later populations. Search budget fixed, full precision and caching. Training seeds 42–49; optimizer seeds 2026, 2027, 2028. Pilot: grid 64, seeds 42/43, five population members, one mutation generation = 10 evaluations/arm. Proposed training: grid 128, 20 population members, 20 mutation generations plus initialization = 420 evaluations/arm, five control nodes. Weight and 3/7-node sensitivity are outstanding; freeze primary settings on development data only.
- Reserved confirmation seeds **100–119 MUST NOT be opened until protocol, finalists, numerical gates and analysis are frozen**. The current development code intentionally disallows these and has no confirmation mode.

## 6. Completed stages and what the evidence supports

| Phase | Main results | Unresolved limitations |
|---|---|---|
| 1 | Removed empirical magnetic density/pocket/impulse/KH terms, fixed induction sign and nonlinear Lorentz coupling. Linear growth benchmarks ~0.14% error for two tested cases; manufactured Lorentz spatial convergence near second order; targeted tests pass. | Nonlinear and external validation not established. |
| 2 | 21 refinement runs, 60 coarse stability cases, tiny discrete scalar balance and magnetic divergence; temporal errors much smaller than spatial errors. | High-A fields not converged; bulk width convergence does not establish morphology; wall exchange. |
| 3 | Periodic Betti counting independently checked on 2048 small-mask cases, 120 random masks and actual masks; separate light/heavy/mixing regions and homogenization diagnostic; 105 saved fields reanalyzed. | Threshold and grid sensitivity; raw Betti pairs do not identify winding. |
| 4 | Exact budget, fair controls, ablation design, separate training/holdout seeds, Pareto nondominance among sampled candidates. Coarse pilot failed superiority. | Numerical sampling artifacts, tiny optimization, uncertain rankings. |
| 5A | Winding-aware score, common diagnostic grid eliminates initial-interface artifact; 18 trajectories on 64/128/256 grids. | No-field 128/256 topology differences failed tolerance, observation scale dependence. |
| 5B | 512-grid zero-field cases for seeds 42/43 pass provisional convergence; separate spectral reference agreement improves with refinement. | Weak .01 budget unresolved, spectral overshoots, external nonlinear validation still outstanding. |
| 5C | Scale-aware training runner; 30 pilot trajectories + 28 frozen refinements = 58 trajectories/1450 snapshots; primary contrast positive vs classical candidate for both development seeds. | Ramp baseline still better on mean; full training, finalist verification, independent confirmation not done. |

Prior automated-test claims are scoped to what was actually run, not a guarantee that current suite passes locally. Most recent Phase 5C: 73 of 118 distinct cases confirmed across focused runs, remainder unverified. Run current focused tests and inspect CI before spending many hours. Earlier review mistakes included overstrict bitwise comparison across adaptive steps, rounding, erroneous analytical width expectation, overlapping output files and mismatched archive hash (reanalyzed and guarded), and NumPy Boolean JSON serialization (fixed and recovered from saved raw data; originals preserved). Read phase reviews for detailed provenance.

### Latest Phase 5C exploratory findings (two development seeds)

| Protocol | 64 topology | 128 topology | 256 topology | 256 classical |
|---|---:|---:|---:|---:|
| No field | .29313151 | .55696615 | .64843750 | .10483787 |
| Static | .04427083 | .05501302 | .05566406 | .09113829 |
| Delayed | .09537760 | .17545573 | .19270833 | .09678822 |
| Pulse | .02473958 | .02815755 | .03173828 | .09022346 |
| Ramp–hold–decay | .01855469 | .02604167 | .02604167 | .08962680 |
| Classical candidate | .03613281 | .04069010 | .03808594 | .08890398 |
| Topology-aware candidate | .02701823 | .03027344 | .02897135 | .08925770 |

At 256, topology-aware is ~23.93% lower than classical and ~47.95% lower than static, **but not better than the ramp mean**. Both optimizer candidates satisfy sampled envelope and their 128/256 contrasts exceed summed observed grid change on both development seeds (.00390625 vs .00065104; .01432292 vs .00716146). This is not a rigorous uncertainty bound, statistical significance, nor held-out generalization. Do not cherry-pick the percentages. The pilot used one generation only. Full-precision schedules are in tracked pilot results, not rounded chart values.

Phase 5B: zero-field 256→512 max concentration RMS .00553/.00450, topology difference .01823/.00391 for seeds 42/43; both pass screens. Strong-budget static/ramp exploratory comparison passes observed grid screen on both; weak-budget static/ramp fail topology screen (.0677/.0560). Independent reference final RMS vs finite-difference at 256: .00710 no field and .00106 static. Phase 5C driven spectral reference at 128: RMS .004221, timestep sensitivity 1.41e-9, concentration min -.003377/max 1.005653; not clipped or used as topology ground truth. One finite-difference custom-schedule budget audit at 128 reproduces original trajectory exactly; residual .3842% of final kinetic+induced magnetic energy, scalar balance 2.31e-14 and magnetic divergence 3.11e-15. None is a universal accuracy guarantee.

## 7. Historical Phase 5C local verification (superseded by Section 0)

User already ran the following command after installing the editable package; it returned silently without a visible traceback. Source inspection confirms `phase5c_search.py` has no normal print statement and writes `result.json` at completion. Success must be verified from disk; no local file was inspected by the assistant yet.

```powershell
cd C:\GitHub\rt-mhd-topology-control
# If still the last native process, exit code 0 is expected:
$LASTEXITCODE
Test-Path runs/phase5c/local-pilot/result.json
$r = Get-Content runs/phase5c/local-pilot/result.json -Raw | ConvertFrom-Json
$r | Select-Object status, confirmation_gate, unique_trajectories, seconds
$r.searches | Select-Object arm, optimizer_seed, nfev, requested_evaluations, distinct_feasible
Get-PSDrive C | Select-Object Name,@{N='FreeGB';E={[math]::Round($_.Free/1GB,2)}}
git status
```

Expected status `development_only`, gate `closed`, normally 30 unique trajectories, two arms, each 10 evaluations. A valid `manifest.json` and matching raw digests/records should also exist. Check values against `validation/phase5c/pilot_results.json` allowing appropriate numerical differences; do not require byte-identical cross-platform execution. If result absent, check output dir, manifest, failures, and terminal errors; do not rerun into existing folder or delete partial data. Use unique path for repeat. Capture local environment (`pip check`, `pip freeze`, commit, timing). User subsequently reported that the local pilot works. Actual local pilot output, free storage and available RAM after cleanup remain uninspected. Use the new Phase 5D smoke and benchmark in Section 0.

```powershell
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m pytest -q tests/test_scale_study.py tests/test_spectral_driven.py tests/test_phase5c_finalist.py
# Repeat pilot ONLY with a new folder if necessary, e.g.:
.\.venv\Scripts\python.exe scripts/phase5c_search.py --profile pilot --output runs/phase5c/local-pilot-repeat --workers 2
```

Keep `.venv/` and `runs/` out of Git. `runs/` is ignored in original .gitignore. Before expensive runs, check all tests/CI, optional dependencies for relevant validation, storage, RAM peak, worker oversubscription, laptop power/cooling and sleep. Close apps/restart to free RAM. Confirm environment is stable before starting. Do not launch training just because the pilot exits 0.

## 8. Historical Phase 5C training plan and remaining finalist verification (NOT EXECUTED)

**Training commands and infrastructure limitations in items 1–3 below are historical; use Section 0 and `docs/phase5d_training_guide.md` instead. Items 4–6 remain relevant, replacing `--search runs/phase5c/train-2026` with `--search runs/phase5d/train-2026`.**

1. **Measure representative throughput and memory first.** The pilot uses grid 64 and two seeds, not the grid 128 and eight seeds used for training. Benchmark a small representative 128-grid batch using a reviewed training-only runner and distinct output paths; choose workers based on measured throughput, memory and sustained operation. If modifying the benchmark runner, maintain seed guard and source provenance. Set numerical-library thread counts to 1 per worker if oversubscription is observed; test consistency. No source changes during a run. Consider a reviewed checkpoint/resume enhancement or smaller independently restartable runs before committing to hours of work. The current runner does NOT automatically resume an interrupted search and retains diagnostic records in memory; memory growth during full search must be measured. Merely archiving raw fields does not bound RAM.
2. **Team protocol review.** Review provisional objective, observation scale, constraints, node/weight sensitivity plan, fixed candidate/seed selection rule and numerical gate; document decisions before reserved-seed access. Run necessary development-only sensitivity and external/reference checks. Fix feasibility/validation issues before training if possible.
3. **Run one matched optimization pair** (only after pilot, resource and protocol review):

```powershell
.\.venv\Scripts\python.exe scripts/phase5c_campaign.py --optimizer-seed 2026 --output runs/phase5c/train-2026 --workers 4
```

This command is present in actual Phase 5C source. Change workers only following benchmarking. `--nodes` and `--weight` options exist for development sensitivity; defaults are 5 and 1. Keep output path new, under ignored `runs/` or external large disk. Capture console/errors, actual wall time, manifest, results, raw data and records. Do not modify source midrun. Inspect completion/feasibility and compare paired initial populations, logs and candidate counts. Repeat with optimizer seed 2027 and 2028 in separate new folders only once resources permit. No confirmation mode exists.

4. **Refine all prespecified shortlisted feasible schedules (up to ten distinct per arm/run plus canonical baselines)** on training conditions, not confirmation. The following command exists; review source and estimate workload before launch. A separate 128/256 screen is possible in a different output folder before full 512. `best` scope only for smoke pilots, not final selection. Coarse `_0` rank is not necessarily the refined winner.

```powershell
.\.venv\Scripts\python.exe scripts/phase5c_refine.py --search runs/phase5c/train-2026 --output runs/phase5c/refine-2026 --grids 128 256 512 --scope shortlist --full-diagnostics --workers 4
.\.venv\Scripts\python.exe scripts/phase5c_dense_feasibility.py --refinement runs/phase5c/refine-2026 --output runs/phase5c/dense-2026.json
# Example audit; choose actual frozen finalist names after checking refinement outputs:
.\.venv\Scripts\python.exe scripts/phase5c_finalist_audit.py --refinement runs/phase5c/refine-2026 --name topology_aware_2026_0 --seed 42 --grid 512 --output runs/phase5c/audit-example
.\.venv\Scripts\python.exe scripts/phase5c_driven_check.py --refinement runs/phase5c/refine-2026 --name topology_aware_2026_0 --seed 42 --grid 128 --steps 960 --output runs/phase5c/driven-example
```

5. **Numerical gate** (screening thresholds, not rigorous bounds): sampled concentration RMS<=.03; final normalized width difference<=.02 (also track max sampled difference); primary integrated topology difference<=.05; separate time/threshold/diagnostic-grid changes<=.025. Check connectivity and all observation scales, energy and scalar budgets, magnetic divergence, wall interaction and dense feasibility. A positive matched contrast must exceed sum of two observed fine-grid score changes. If not, refine or report unresolved; do not quietly relax tolerances. Check relevant controls and each relevant seed/schedule; convergence on two earlier seeds is insufficient. External nonlinear solver/human review is outstanding, or explicitly narrow claims to within-model evidence after team review. Independent spectral reference has boundedness limitations and is not ground truth.

6. Select candidates using training/refinement data only, prespecify deterministic rule and freeze all full-precision nodes, settings, code, statistical methods and comparators. Record a signed/datestamped team protocol. Do not choose based on confirmation results.

### Resource estimate (not a measured local runtime)

One pair: 2 arms × 420 evaluations × 8 training seeds = up to 6720 candidate trajectories before caching/rejections, plus references and baseline work. All three pairs: up to 20160 candidate trajectories. Prior four-worker environment observed about 11 seconds per 128-grid trajectory when running concurrently; approximate throughput yields 5 hours/pair, 15 hours total training, excluding overhead, refinement, confirmation, and optional sensitivity studies. Prior mean compressed concentration array ~2.22 MB/trajectory, hence ~15 GB raw arrays/pair, ~45 GB all training arrays before caching and other outputs. JSON records, refinement fields and backups require more space. These are approximate, not guarantees; measure actual local wall time, memory and free disk. Original all-raw plan preferred 100–150 GB free. The new sampled mode reduces training storage substantially; benchmark before deciding and keep at least the resource reserve plus expected outputs and backups. Laptop 86% RAM usage is a blocker until freed and tested; do not run all three pairs together. Phase 5D now supports within-run replay/resume. Plan for AC power, adequate ventilation and no sleep while running; do not disable thermal safety. HPC/cluster is an alternative if resource cost is excessive. Do not commit large raw output into Git.

## 9. Phase 5E: independent confirmation and inference (NOT IMPLEMENTED OR EXECUTED)

Once the gate is satisfied and the protocol frozen, implement a separately reviewed confirmation runner that evaluates only frozen schedules and fixed comparators on seeds 100–119 with matched no-field references. Current dev runner forbids those seeds; do not just remove the guard to run optimization on them. Never retrain or change scale/weights after looking at those results. Evaluate numerical sensitivity on relevant confirmation conditions as specified without selectively removing unfavorable cases. Report infeasible/unresolved cases explicitly. Primary contrast is paired J_topo(classical) minus J_topo(topology-aware) across confirmation seeds. Report individual values, mean/median, variability, feasibility and paired bootstrap 95% interval resampling seeds (not time points/thresholds). Freeze bootstrap RNG and count before data access. Secondary canonical comparisons use prespecified multiplicity handling (e.g. Holm) or clearly descriptive reporting. Optimizer replicates are development robustness, not independent physical replicates. Positive mean alone does not suffice; require numerical distinguishability and generalization under mixing envelope. Negative or inconclusive conclusions are legitimate.

## 10. Final scientific audit and LaTeX manuscript

Phase 6: independently audit final inputs, full-precision field-cost accounting, raw checksums, environment, seed isolation, schedule selection, constraints, numerical resolution and sensitivity, all failed/excluded cases, paired inference, figures and conclusions. Seek team/expert review. Distinguish code verification, numerical solution verification and physical validation. Do not use old favorable percentages or label sampled digital topology as persistent homology. Do not claim the optimized method beats all controls if ramp/pulse outperform it. Limit conclusions to tested dimensionless 2D regime. If gates cannot be satisfied, report exploratory numerical/methodological results rather than unsupported production claims.

Phase 7: write a complete LaTeX scientific manuscript (Overleaf-ready .tex and BibTeX, target journal to be chosen) with accurate equations, methodology, verification, experimental design, primary and negative findings, limitations, reproducibility, and citations verified against original literature. Can draft methods now but avoid final results/discussion before the audit. The original manuscript is not the current final paper. Preserve human authors' contributions and follow applicable AI-use disclosure rules.

## 11. Suggested opening message for a new chat

> Continue my Topology-Aware Magnetic Control of Rayleigh–Taylor Mixing project from the attached PROJECT_HANDOFF.md and latest scientific-validation repository. We finished Phase 5C at commit 1996b02 and implemented Phase 5D restartable training. The old local pilot works. See the Phase 5D guide and Section 0 for current instructions. I need to smoke-test and benchmark the new runner on Windows, then run the training campaign. Keep confirmation seeds 100–119 untouched. Read current docs and code before changing anything, use coder/adversarial-reviewer/test passes, and disclose any mistakes or unverified assumptions. Help me finish the computational campaign and then the LaTeX manuscript. Do not merge into main or treat exploratory results as publication-ready.

**Handoff provenance:** compiled from the actual phase review/protocol Markdown files, Phase 5C patch source, repository ZIP metadata, and user's terminal/screenshot evidence in this conversation. It summarizes reported prior runs rather than independently rerunning them. The local pilot result, available disk space, current RAM after cleanup, CI status and full production campaign remain unverified. Where this summary and current source disagree, inspect the source and reconcile explicitly rather than silently selecting either. No code or data was altered to create this handoff.

**Phase 5D handoff addendum provenance:** updated from the actual new runner and guide, prior handoff, real interrupted/resumed pilot, and targeted automated test results. Final local Windows execution, full training, finalist refinement and confirmation remain outstanding.
