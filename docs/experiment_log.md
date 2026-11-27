# Experiment Log

This file records important architectural decisions, numerical validations, completed milestones, and experimental results.

## Log Format

Each entry uses:

```text
Date:
Person:
Change/Experiment:
Reason:
Result:
Next Step:
```

---

## Entries

```text
Date: 2026-10-08
Person: Avi, Shubam, Tristan
Change/Experiment: Initial repository structure, synthetic prototyping, and layout of solver_interface, topology_analysis, optimization, and figure generation scripts.
Reason: Establish modular interfaces between MHD simulation, Betti-number extraction, and differential evolution schedule search.
Result: Created initial repository snapshot with synthetic interface generator and 60 baseline placeholder figures.
Next Step: Replace synthetic approximations with stateful time-evolving MHD physics.
```

```text
Date: 2026-11-25
Person: Avi (MHD Solver Lead)
Change/Experiment: Replaced memoryless Gaussian-blur synthetic generator in solver_interface/mhd_solver.py with a stateful 2D incompressible Boussinesq MHD PDE solver (vorticity-streamfunction + induced magnetic flux + Lorentz tension/Hartmann damping + semi-Lagrangian advection) and added solver_interface/pluto_adapter.py.
Reason: Magnetic suppression must emerge dynamically from PDE time integration rather than post-hoc image smoothing, and early magnetic actuation must causally alter later flow evolution. Also resolved rectangular grid broadcasting and implemented ramp_hold_decay and custom schedules.
Result: Stateful PDE time integration runs deterministically with seeded initial conditions, supports arbitrary (nx, ny) rectangular grids, distinguishes all 5 magnetic schedules, and suppresses high-wavenumber secondary Kelvin-Helmholtz roll-ups as B increases. Legacy model isolated into SyntheticDemoSolver.
Next Step: Connect validated topology metrics and regenerate full parameter sweep dataset.
```

```text
Date: 2026-11-25
Person: Shubam (Topology Analysis Lead)
Change/Experiment: Upgraded topology_analysis/betti_compute.py, masking.py, and added mixing_metrics.py and tests/test_topology_analysis.py.
Reason: Remove brittle dependency on external scikit-image installation, prevent boundary cavities from being miscounted as interior holes, add cubical filtration curves and threshold sensitivity analysis, and pair Betti numbers with classical fluid-dynamics RT mixing metrics (integral mixing width W, Youngs' mixedness Theta, interface length).
Result: Exact agreement on all canonical topological test shapes (empty, solid block, single ring, double-hole figure-eight, disjoint islands, boundary-touching U-cavity) and monotonic topological suppression trends verified across B_max in [0, 1].
Next Step: Couple validated metrics into deterministic closed-loop schedule optimization.
```

```text
Date: 2026-11-25
Person: Tristan (Optimization & Integration Lead)
Change/Experiment: Rebuilt optimization/schedule_optimizer.py and scripts/generate_publication.py / plot_publication_figures.py.
Reason: Fix non-reproducible random noise per objective evaluation, evolve a single continuous time trajectory per candidate schedule from matched initial conditions, integrate physical magnetic energy with proper dt spacing, and separate benchmark parameter-sweep CSV generation from optimization history.
Result: Deterministic objective evaluations, regenerated manuscript/massive_topology_results.csv with genuine topological variation across all 60 parameter combinations, produced manuscript/optimization_results.csv and manuscript/schedule_comparison.csv, and regenerated all 60+ publication PDF figures.
Next Step: Finalize LaTeX manuscript and automated CI verification suite.
```

```text
Date: 2026-11-26
Person: AI-assisted candidate correction (team review pending)
Change/Experiment: Phase 1 physically specified Boussinesq PDEs, corrected induction sign and full Lorentz torque, removed empirical morphology suppression, replaced initial conditions/integration and added independent physical verification tests.
Reason: Eliminate circular magnetic smoothing/pocket sources and make the prescribed actuation mechanism explicit.
Result: See docs/phase1_physics_review.md. Earlier numerical results above are historical and not validated by the new solver; original datasets and figures preserved.
Next Step: Independent human review and Phase 2 nonlinear numerical validation before topology/optimization production runs.
```

```text
Date: 2026-11-26
Person: AI-assisted verification; team review pending
Change/Experiment: Phase 2 nonlinear grid/timestep refinement, scalar mass and discrete energy budgets, and 60-case coarse stability screen.
Reason: Verify the Phase 1 numerical solver without rewarding a favorable result.
Result: All 21 diagnostic trajectories and 60 coarse screen cases completed. Timestep differences small; spatial morphology not established, especially A=0.5 unmagnetized. Four new verification tests passed. Legacy results unchanged; production gate remains closed.
Next Step: Periodic topology and diagnostic corrections, then resolution/parameter-scope decision and matched refined benchmarks before any optimization or publication generation. See docs/phase2_nonlinear_review.md.
```

### Phase 3 — periodic digital topology verification (2026-11-26)

Corrected x-periodic components and cycles, seam-aware filtering, interface proxy, and mixed-region versus phase-rich diagnostics. Renamed Betti activity entropy (not persistence entropy). Reanalyzed the 21 Phase 2 raw trajectories and archived separate diagnostics; no legacy result files or production solver changed. Threshold and grid dependence remain material. See `phase3_topology_review.md`; no optimization claims or production runs authorized yet.

### Phase 4 — fixed-cost control design and pilot (2026-11-26)

AI-assisted candidate implementation; team review pending. Added a separate controlled open-loop optimization module with exact squared-field cost, shared constraints, threshold/time-averaged periodic topology deviation, conventional-objective ablation, matched baselines, disjoint perturbation splits, and full-precision records. The low-resolution pilot is a diagnostic, not evidence of a topology-aware advantage. Neither solver nor legacy optimizer nor publication datasets were changed. See `phase4_optimization_review.md`. Production gate remains closed.

### Phase 5 — scale-aware topology resolution screen (2026-11-26)

AI-assisted development diagnostics; team review pending. Added a separate winding-aware metric and fixed physical observation scale to test diagnostic-grid artifacts, threshold/time sampling, and physical-grid refinement. Retained all Phase 4 code and outputs; the candidate metric is not used by the optimizer. See `phase5_resolution_review.md`. Production gate remains closed; no confirmatory seed evaluation or publication regeneration was performed.

### Phase 5B — Cross-discretization and high-resolution verification (assisted development)

Added independent constant-field Fourier-spectral reference, optional verified zero-field accelerator, write-once high-resolution runner, scale and sampling sensitivity tools, and observed-refinement contrast screen. Preserved Phase 1–5 production modules and records. See `docs/phase5b_review.md` for actual outcomes, limitations, and source/data provenance; `docs/phase5b_protocol.md` is a proposed confirmatory specification pending team review. No production optimization or publication dataset regenerated.

### Phase 5C — Development search and frozen schedules

Implemented a separate scale-aware DE/rand/1/bin search with matched evaluation budgets, primary winding-aware diagnostics, held-out seed protection, and full-precision archive records. A 64-grid pilot with two development seeds and one mutation generation was followed by a 128/256-grid frozen-schedule refinement; both optimized schedules pass the provisional 128/256 topology screen, but the conventional ramp retains the lowest mean topology score. The two no-field comparisons fail the 128/256 topology screen, as previously found (Phase 5B has the 512-grid reference checks). A time-dependent spectral reference check and one physical-budget rerun were also completed. Confirmation is not open. See `docs/phase5c_review.md` for the complete development results and reporting-code correction.

### Phase 5D — Restartable training infrastructure (2026-11-26)

- Added a training-only execution layer over the unchanged Phase 5C search: verified trajectory/evaluation checkpoints, deterministic replay, bounded per-batch memory, resource guards, progress/ETA, environment provenance, and explicit sampled/all raw-retention policy.
- All conventional control and shortlisted raw fields are retained. Under sampled retention, non-shortlisted custom trajectories have a deterministic hash-selected audit sample plus complete diagnostic records, schedules and raw hashes; missing nonselected raw fields are intentional. Team must accept this change from the proposed all-raw policy before running.
- Full search and reserved confirmation seeds remain unexecuted; no physics, objective or scientific parameter has been changed. See `phase5d_training_guide.md` for commands and limitations.
