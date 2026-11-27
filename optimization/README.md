# Optimization

## Phase 4 controlled study (candidate methodology; diagnostic pilot only)

`controlled_study.py` implements **open-loop** schedule optimization at fixed dimensionless squared-field cost. The classical and topology-aware Differential Evolution arms share the same search settings, initial population, training cases, constraints, and budget. Only the topology term differs. Each selected schedule is frozen before either arm sees held-out perturbations. See `../docs/phase4_optimization_review.md` for definitions, choices, pilot results, and remaining blockers.

- `Schedule.cost`: exact integral of the squared canonical or piecewise-linear field, not electrical energy.
- `StudyDesign`: explicit parameter/seed split, topology thresholds, mixing envelope, peak cap and field budget.
- `ControlledStudy`: retains full-precision directions, schedules, per-case configurations and time-sampled diagnostics; records peak rejections and infeasibility rather than silently selecting them. Cached identical trajectories are reused across the two search arms.
- `pareto_indices`: exact minimization nondominance among sampled feasible candidates (not a proof of the global Pareto front). At fixed field cost, the front is a topology/classical trade-off only.

Run the diagnostic pilot via `python scripts/run_controlled_pilot.py --output runs/phase4/pilot.json`. Do not use the legacy publication commands or treat this pilot as final results.

## Legacy optimizer

`schedule_optimizer.py` / `TopologyOptimizer` retains the previous API and objective for historical compatibility and regression testing. It is **not** the Phase 4 scientific method. Its older rounded records, single-seed optimization, unmatched field costs and objective are not suitable for new publication claims. No automatic Optuna integration is implemented in this module. The existing manuscript CSVs are legacy artifacts, not evidence for the corrected solver.
