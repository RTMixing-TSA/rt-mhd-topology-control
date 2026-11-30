# Phase 6G-A — confirmation preflight (gate CLOSED)

This patch is read-only with respect to simulations and adds no execution entry point for holdout integration. The proposed protocol remains a draft, not authorization. The existing training seed guard is unchanged. It checks the exact draft digest, frozen source, distinct schedules, cost/peak constraints and planned count. It records the local Git HEAD, clean-tree status, exact numerical environment, RAM and disk capacity. It scans existing run directories for explicit seed metadata and recognized trajectory/seed path names. It does not inspect archives, arbitrary text logs, scripts executed without saved results, or deleted files. Candidate hits require investigation; a zero-hit report is not proof of prior non-use. Include other run directories with repeated `--scan-root` options; disclose any unrecorded prior integrations involving 100–139. Preserve all reports, including errors. Output files must be new; no overwrite.

Provisional allocation: Ryzen 2 100–121 (581 integrations), Intel 122–139 (471 integrations), Ryzen 1 none. Storage recommendation uses 49 float64 concentration snapshots per run, uncompressed sizes, 25% overhead and 10 GiB reserve; Ryzen 1 estimate includes consolidating both hosts. It is not a guarantee of disk capacity for other outputs or backups. Run on each host from the same committed scientific-validation branch. Example:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_phase6g_preflight.py
.\.venv\Scripts\python.exe refinement/phase6g_preflight.py --role ryzen2 --output runs/phase6g-preflight-ryzen2.json
```

Change role and filename to `ryzen1` or `intel` as appropriate. Send the three reports for review before the final freeze. No new holdout simulation may be initiated at this stage. The execution runner, collector and full final inference implementation still require separate implementation and review.
