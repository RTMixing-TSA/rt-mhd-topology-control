# Phase 7A: fixed additional 40-seed replication

This extension follows the completed Phase 6G campaign, whose primary sensitivity-adjusted interval included zero. It does not revise its protocol or results. Only the two frozen finalists and no-field reference are repeated, at 256 and 512 resolution, with 49 saved observations and the same 25 primary observation times. No new half-step tests are planned; the original 12 remain reported separately. Seeds 140–161 are assigned to Ryzen 2; 162–179 to Intel. The new replication is the primary inference for this extension, with both 95% paired bootstrap lower bounds required above zero and numerical/envelope screens required to pass. The pooled 80-seed interval is descriptive, not adjusted for the decision to extend after seeing the first campaign. No interim inference or outcome-dependent extension is authorized. All outcomes must be retained.

Before execution, confirm with the team that seeds 140–179 have never been used, including outside recorded runs. The `--attest-unused` flag records this. The first execution scans local `runs` for explicit seed identifiers, requires clean scans, checks free disk capacity, and preserves a preflight report. A scan cannot detect all undocumented work. On Ryzen 1, use `audit --root runs --root D:/Phase6G` if the original USB dataset is mounted there. This scan does not integrate or analyze scientific outcomes. On either compute machine, use the exact role, committed source and output path:

```
python refinement/phase7a_followup.py validate
python refinement/phase7a_followup.py run --role ryzen2 --output runs/phase7a/ryzen2 --attest-unused
python refinement/phase7a_followup.py run --role intel --output runs/phase7a/intel --attest-unused
```

Use one worker per machine. Only run your assigned role. Identical launch command resumes verified completed trajectories. If identity mismatches or scans fail, preserve existing files and investigate; do not edit manifests or skip checks. A Windows update can change full environment identity; pause updates during the campaign. Keep raw data, including preflight and manifest files. Do not change Git commits during the run.

Once both shards are complete, consolidate to USB `Phase7A/ryzen2` and `Phase7A/intel`, preserving their full directory trees. With the same committed code on Ryzen 1, use (replace drive letter if needed):

```
python refinement/phase7a_followup.py collect --base D:/Phase7A --output runs/phase7a/analysis --parent-result runs/phase6g/analysis/result.json
```

The original result is pinned by canonical SHA-256; the collector verifies both complete shards and raw arrays, replays metrics and writes a separate result. Do not overwrite or move the original analysis. The code was tested with synthetic checkpoint/replication fixtures and the existing development-only physical solver regression. No new physical holdouts were integrated in tests. Tests must use an external temporary directory on Windows, not `.pytest_cache` or `runs`.
