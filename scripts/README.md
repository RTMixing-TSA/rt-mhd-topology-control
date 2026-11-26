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
