# Phase 5 — scale-aware topology resolution screen

Development diagnostics only. No production simulation, optimization winner, or publication claim is authorized. The raw concentration trajectories are stored in the separate delivery archive, not duplicated in Git. `resolution_screen.json` contains the actual per-field topology curves, diagnostics, configurations, source and raw SHA-256 digests, and provisional screen results. The new scale/winding diagnostic is separate from Phase 4's optimization module; no objective has been silently replaced.

To independently regenerate using a new empty directory:

```bash
python scripts/validate_scale_topology.py --raw runs/phase5/raw --output runs/phase5/resolution_screen.json --workers 2
```

To reanalyze the separately supplied raw archive, extract it into a new directory, verify its file digests against the archived JSON, and pass the extracted `raw` directory to `--raw`. The script reuses existing NPZ files; it checks times, grid shape, finite scalar bounds and exact initial conditions, but those checks alone cannot authenticate arbitrary raw data. Use the archived digests to verify provenance. Never pass unrelated NPZ files. Source byte hashes may differ under CRLF conversion on Windows; record your local checkout hashes and environment when rerunning.
