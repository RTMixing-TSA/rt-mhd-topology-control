# scripts

**Production gate closed:** the legacy publication outputs are not valid for the revised solver. Do not run the publication generation commands until numerical and topology validation are complete and results can be versioned separately.

## Phase 2 verification

```bash
python scripts/validate_nonlinear.py --output runs/phase2 --grids 32 64 128 --extra-fine low_unforced --workers 3
python scripts/screen_solver.py --output runs/phase2-screen.json --grid 32 --workers 2
```

See [review](../docs/phase2_nonlinear_review.md) and [recorded outputs](../validation/phase2/README.md). Both scripts reject writes into `figures/` and `manuscript/` and do not overwrite existing run outputs. Successful execution is not convergence validation.

## Legacy publication commands (do not execute yet)

```bash
# 1. Regenerate parameter sweep and optimization CSV datasets in manuscript/
python scripts/generate_publication.py

# 2. Regenerate all 60 density snapshots and summary analytical PDFs in figures/
python scripts/plot_publication_figures.py
```

## Phase 3 topology reanalysis

Extract the separate Phase 2 raw archive (with `raw/`, `diagnostics/` and `SHA256SUMS.txt`) and run:

```bash
python scripts/validate_topology.py --input path/to/extracted/archive --output validation/phase3/topology_diagnostics.json
```

The script verifies raw checksums, field shape and concentration bounds, computes periodic/planar topology, checks translation invariance, and records thresholds, filtration sampling, phase topology and nested-grid comparisons. It does not regenerate legacy results or rerun the PDE. Use a separate output location to compare reproducibility without overwriting the archived diagnostic.

## Phase 4 controlled design pilot (not publication results)

```bash
python scripts/run_controlled_pilot.py --output runs/phase4/pilot.json
python scripts/recheck_controlled_pilot.py --pilot runs/phase4/pilot.json --output runs/phase4/recheck.json --grids 32 64
```

The pilot supports explicit grid, samples, threshold count, budget, peak cap, Atwood values, seed split, objective weight and mixing-envelope options (`--help`). It runs both training arms before holdout evaluation, records full-precision diagnostics, and will not overwrite existing or earlier validation outputs. Recheck uses frozen selected schedules and additional sampling; it is post-selection sensitivity analysis, not an independent confirmatory experiment. Source byte hashes may differ across CRLF/LF checkouts; use the locally generated pilot with its original source checkout. Do not use these scripts as a substitute for the unresolved nonlinear convergence and independent solver checks.

## Phase 5 candidate resolution screen (not production)

```bash
python scripts/validate_scale_topology.py --raw runs/phase5/raw --output runs/phase5/resolution_screen.json --workers 2
```

Use a new raw directory for independent generation. The script checks and reuses existing NPZ files when supplied; use archived SHA-256 checksums to authenticate them. Runs 18 low-Atwood diagnostic trajectories with 25 concentration snapshots and multiple observation grids/scales. This is computationally more expensive than the Phase 4 pilot. See `validation/phase5/README.md` and `docs/phase5_resolution_review.md`. It never changes the PDE, optimization objectives, or archived publication datasets. The diagnostic is not an authorization to begin production optimization.

## Phase 5B high-resolution and cross-solver verification (not production)

See `docs/phase5b_protocol.md` for the proposed confirmatory design and `validation/phase5b/README.md` for exact reproduction commands. `phase5b_verify.py run` creates an exclusive output directory under `runs/` or outside the checkout; `compare` checks matched physical configurations and nested physical nodes, and authenticates imported Phase 5 NPZ bytes. The optional `fast-zero` method requires Numba (`python -m pip install -e ".[verify-fast]"`) and is restricted to the unmagnetized invariant subspace. The `spectral` method is an independent reference discretization for constant B, not a production backend. It deliberately reports, rather than clips, concentration overshoot; topology is not scored on invalid scalar fields. No production gate is opened by these commands.

## Phase 5C: scale-aware development search

See `docs/phase5c_review.md` and the Phase 5B proposed protocol. The new tools deliberately have **no confirmation mode**. All output paths must be new and under `runs/` or outside the repository. Never modify source during a run. Preserve the raw outputs and manifests separately from Git. The physical solver and legacy optimization code remain unchanged.

- `phase5c_search.py --profile pilot --output runs/phase5c/pilot --workers 2`: 64-grid infrastructure test (two previously examined seeds, one DE generation). No publication inference.
- `phase5c_campaign.py --optimizer-seed 2026 --output runs/phase5c/train-2026 --workers 4`: one proposed full matched optimization pair on 128-grid and all eight training seeds. Repeat for 2027 and 2028 only after checking resources and protocol. One pair is a separate run; automatic within-run resume is not implemented. The training mode of `phase5c_search.py` runs all three pairs together and may require much more memory.
- `phase5c_refine.py --search runs/phase5c/train-2026 --output runs/phase5c/refine-2026 --grids 128 256 512 --scope shortlist --full-diagnostics --workers 4`: evaluate up to ten unique feasible schedules per arm plus fixed baselines, on nested simulation grids and 49 time samples. The primary metric uses the original 25 samples; diagnostic sensitivity varies time, thresholds, observation lattice, connectivity and physical scale separately. This is computationally expensive; 128/256 screening may be run first in a separate output directory. The `best` scope is only permitted for small smoke pilots. The recorded contrasts against the classical schedule labeled `_0` use its *coarse* shortlist rank, not a newly selected final winner. Review the full refined training scores before any final candidate choice.
- `phase5c_dense_feasibility.py --refinement runs/phase5c/refine-2026 --output runs/phase5c/dense-2026.json`: check the mixing envelope at all 49 sampled times, not just the 25 primary samples.
- `phase5c_finalist_audit.py --refinement runs/phase5c/refine-2026 --name topology_aware_2026_0 --seed 42 --grid 512 --output runs/phase5c/audit-example`: independently instrument a frozen training trajectory for mass, energy, divergence and wall-strip checks. Repeat for chosen finalists and matched reference cases. This checks the numerical implementation, not experimental physical accuracy.
- `phase5c_driven_check.py --refinement runs/phase5c/refine-2026 --name topology_aware_2026_0 --seed 42 --grid 128 --steps 960 --output runs/phase5c/driven-example`: exploratory driven spectral check for continuous custom schedules. Requires steps divisible by the number of sample intervals and schedule segments. Do not use reference topology if scalar bounds fail; the spectral implementation is not a validated external code.

No runner automatically selects final schedules, opens confirmation, or claims the numerical screening tolerances are rigorous error bounds. Before starting reserved confirmation seeds, the team must review all training-only sensitivity results, freeze the protocol, verify the finalist/reference numerical comparisons and physical checks, and approve a separate confirmation runner. The proposed node count, topology weight, mixing envelope and numerical tolerances must not be adjusted after viewing confirmation data.

## Phase 5D — Restartable training infrastructure

Use [the Phase 5D training guide](../docs/phase5d_training_guide.md) instead of the original non-resumable Phase 5C training command for long runs. The new `phase5d_production.py` provides `train`, `verify`, and `benchmark`, with immutable checksummed checkpoints, explicit `--resume`, resource guards, progress reporting and sampled/all raw retention. It reuses the existing physical and optimization implementation without changing either. The full profile is training-only and cannot evaluate confirmation seeds. Phase 5C refinement scripts remain usable on the resulting manifests and frozen schedules; they are not made restartable by this change.
