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
