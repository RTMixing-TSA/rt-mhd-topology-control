# Phase 4 diagnostic pilot

`pilot.json` stores the complete full-precision search records, per-case numerical configuration, sampled physical and topological diagnostics, training/holdout comparisons, source SHA-256 digests and software versions. `recheck.json` records a post-selection grid/diagnostic sampling sensitivity study. No raw concentration arrays are stored in these JSONs; a future production campaign must archive those separately with checksums.

The results are from an under-resolved pilot and must not be used as publication evidence. The training/holdout distinction prevents reuse of holdout seeds in optimizer calls, but two held-out seeds cannot establish statistical generalization. See `../../docs/phase4_optimization_review.md`. Generate fresh diagnostic files with the scripts rather than overwrite this archive.
