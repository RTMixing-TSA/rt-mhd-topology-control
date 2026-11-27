# Phase 5C development optimization and frozen-candidate refinement

These are **development data**, not confirmatory results. Seeds 42 and 43 were used in earlier studies. The confirmation seeds 100–119 remain reserved. The production/confirmation gate remains closed. Do not combine the data here with the legacy manuscript or previous incompatible objective definitions.

- `pilot_manifest.json`, `pilot_results.json`: complete full-precision pilot settings, search histories, and summary metrics.
- `refinement_manifest.json`, `refinement_results.json`: frozen schedules evaluated at higher simulation resolution, with the same diagnostic grid, scale, threshold and time sampling.
- `driven_reference.json`: exploratory time-dependent Fourier-spectral comparison, including concentration-bound defects and timestep refinement.
- `physical_audit.json`: one independently instrumented custom-schedule finite-difference repeat.
- `audit_summary.json`: independent data/accounting checks and test scope.

The separate Phase 5C raw archive contains all saved concentration trajectories, per-trajectory sample metrics and topology curves, the execution logs, and source snapshots. The `trajectory` entries in the result documents are relative to the corresponding run directory (pilot or refinement grid). Hash the bytes of each `fields.npz` and match its `raw_sha256` before analysis. The `local_git_head` in the pilot refers to a local reconstruction of Phase 5B, not the team's remote commit ID; the recorded source checksums establish the actual executed source. The executed refinement script is preserved in the raw archive; the patch corrects its JSON Boolean serialization. The manifest is intentionally unmodified.

Neither the development pilot nor the frozen refinement constitutes the proposed 8-seed, 3-optimizer-seed training campaign. No claim of superiority or statistical significance is justified. See `docs/phase5c_review.md`.
