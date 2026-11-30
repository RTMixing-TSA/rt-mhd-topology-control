# Phase 6G — frozen independent confirmation, pending authorization

The checked draft remains unchanged. The new frozen protocol binds the draft,
three clean preflight reports, auxiliary source and confirmation runner. No
holdout outcome was used in preparing the protocol. The 100–139 seed list is
reserved. A separate committed authorization is required before `run` or
`collect`; team attestation of unused seeds outside the audited directories
is required. Do not create or edit the authorization independently.

## Verify before authorization

Run `python -m pytest -q tests/test_phase6g_preflight.py tests/test_phase6g_confirmation.py`
with a unique `--basetemp` **outside runs/** (e.g. `.pytest_cache/phase6g-<GUID>`).
Tests use only development seed 42 for actual integration; synthetic checkpoint
fixtures have no simulated holdout outcomes. Run
`python refinement/phase6g_confirmation.py validate` to inspect the immutable
protocol identity and job count. This is not a launch. The test environment on
Windows must match the preflight environment for actual execution.

## After separate authorization only

One process per compute host, all 13 fixed schedules on both grids, 49 actual
samples, 12 predetermined half-timestep cases. Ryzen 2 runs 581 trajectories;
Intel runs 471. The identical command resumes an interrupted shard automatically
from immutable completed trajectory directories. Only job counts and progress
are printed; do not inspect or analyze interim outcomes. A failure is preserved
and blocks completion; retry only the identical case after resolving an
infrastructure issue. No new seeds or replacement schedules. A `.pending-*`
folder from an interrupted publication is not a completed trajectory; retain
it until the final archive review. Do not remove `.run.lock` while running.

```
python refinement/phase6g_confirmation.py run --role ryzen2 --output runs/phase6g/ryzen2
python refinement/phase6g_confirmation.py run --role intel --output runs/phase6g/intel
```

Keep the source commit unchanged throughout. Copy entire completed role
folders to Ryzen 1 under `runs/phase6g/`; do not merge case directories or copy
only summaries. Collection reads both complete shards, checks exact coverage,
checksums, raw bounds and times, and recomputes primary metrics and alternate
512 diagnostic scores. It checkpoints each seed separately, and requires all
40 seeds before inference. Resume collection with identical arguments. The
analysis folder is distinct from the input shards.

```
python refinement/phase6g_confirmation.py collect --base runs/phase6g --output runs/phase6g/analysis
```

Primary inference is paired seed bootstrap (100,000 PCG64 draws, seed 6102026,
linear quantiles). Both 95% lower bounds must exceed zero for statistical
confirmation; the adjusted difference subtracts the observed 256-to-512
changes of both scores. This is a sensitivity penalty, not a numerical error
bound. Five secondary contrasts have Bonferroni-adjusted 99% intervals.
Remaining scale contrasts are descriptive. Retain and disclose every case,
including infeasibility and screen failures; neither of the two primary
statistical outcomes alone proves physical superiority. The original three
paired optimizer-winner contrasts test only those fixed schedules, not the
performance of arbitrary future optimizer runs. Report sampled state
divergence, 25/49-sample feasibility, grid/diagnostic/half-step screens, and
all alternate observation scales. No external experimental validation.
