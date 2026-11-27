# Phase 4: controlled optimization design, verification and diagnostic pilot

**Status: candidate methodology only; production gate CLOSED.** The Phase 1 solver and Phase 3 topology implementation are unchanged. Original optimizer, manuscripts, figures and earlier validation files remain unchanged. This phase tests experimental design and accounting, not the hypothesis of superiority. Team/human review is still needed.

## Design and definitions

The actuation model is prescribed horizontal, dimensionless, open-loop B(t). The squared-field cost E = integral B(t)^2 dt is not coil energy or physical work. For K equally spaced custom nodes, E = T/(3(K-1)) times sum of b_i^2 + b_i b_(i+1) + b_(i+1)^2. Exact canonical cost multipliers for unit peak over unit duration are 1 (static), 0.6 (delayed), 0.4 (pulse), 0.624 (ramp–hold–decay). Peak-matched and cost-matched comparisons are separate, not simultaneous matches. The candidate direction is normalized to the fixed target cost; a candidate exceeding the common peak cap is rejected before simulation. A zero direction maps to the constant equal-cost schedule. Search directions are scale-degenerate, and a finite search need not find the optimum.

Let c denote normalized concentration, m=4c(1-c), and M_tau={m>=tau}. The periodic digital topology target is one component and one cycle (a wrapping band). The sampled deviation is |beta0-1|+|beta1-1|, averaged by trapezoidal integration over thresholds and time. This is sampled digital topology, NOT persistent homology. Betti pairs do not uniquely identify morphology or guarantee that a cycle actually winds around the cylinder; a contractible annulus also has (1,1). Empty superlevel masks score 2, so narrow under-resolved initial bands incur substantial penalties, especially at high thresholds. This is a material limitation, not a validated robust score. A future design could explicitly distinguish winding from contractible cycles and test physical-scale features. The current target is a provisional choice for a connected mixing band, not a universal optimum.

W=6 integral horizontal-mean(c)*(1-horizontal-mean(c)) dy, W_hat=W/3 on the current height-2 domain; M_abs=area average of m. The classical score is time-average of (W_hat+M_abs)/2. The topology-aware score adds lambda times the topology deviation. Both objectives share the sampled mixing envelope: final W_hat in [0.5,1.1] times the matched no-field final W_hat; maximum sampled W_hat<=0.8 and M_abs<=0.6. This excludes full homogenization and complete suppression in the analytical counterexamples. It cannot enforce bounds between samples or prevent every undesirable morphology. Each individual case must satisfy the envelope. The maximum case violation controls feasibility; feasible candidates outrank infeasible ones. This classical objective is one specific comparator, not all conventional control methods. It favors lower mixing within the envelope, which must be explicitly justified for the application.

## Pilot design (chosen before running; not production defaults)

Atwood 0.1, seeds 42 and 43 training; 44 and 45 held out. Grid 32 x 33, T=1, 7 diagnostic times including t=0, 9 thresholds [0.1,0.9], Re=Pe=1200, Pm=1, CFL=0.2. Three piecewise-linear nodes, peak cap 0.75, cost 0.04, lambda=1. Both differential evolution arms start with identical six directions including a static schedule and use the same DE seed 2026, one generation, no polish. Each completed 12 objective calls and terminated at the iteration limit. Cached trajectories are reused across arms, so equal objective call counts are not equal wall-clock compute or necessarily equal distinct simulations; early termination can differ in other configurations and is flagged. No claim of converged optimization. Both training arms finish before the holdout is inspected. All 24 training evaluations met the sampled constraints. There were 92 unique trajectories including references and matched comparisons. No result was selected using the holdout.

Selected nodes (full precision in archive): classical (0.27518681372033166, 0.2034031482683842, 0.08776051181490392); topology-aware (0.21681763055588693, 0.22781255534568196, 0.11581933249333509). Both spend E=0.04 to floating-point precision. Different candidate sets after the first generation explain why the classical-selected candidate happens to have a lower training topology score and the topology-selected candidate a slightly lower training classical score; neither is a demonstrated global optimum.

### Pilot comparison (held-out seed averages, same cost except no field)

| Schedule | Classical score | Topology deviation |
|---|---:|---:|
| No field | 0.10597676 | 1.71614583 |
| Static | 0.10018705 | 1.53906250 |
| Delayed | 0.10256670 | 1.64322917 |
| Pulse | 0.09974587 | 1.50000000 |
| Ramp–hold–decay | 0.09916926 | 1.52083333 |
| Classical selected | 0.09940039 | 1.54166667 |
| Topology-aware selected | 0.09938250 | 1.55468750 |

No topology-aware superiority demonstrated. The two sampled nondominated training candidates trade off classical and topology scores at the same fixed E; this is not a global Pareto front or a field-cost trade-off. Multiple budgets would be required to study the latter.

### Frozen schedule recheck (post-selection, not independent confirmation)

Seven schedules, two held-out seeds, two grids: 28 trajectories. At each grid use 13 times and 17 thresholds; also evaluate nested 7-time and 9-threshold subsets from the same fields. The coarse subset reproduces the original holdout results within 1e-12. Source and pilot digests checked. The table reports mean topology deviation using the dense time AND threshold samples:

| Schedule | 32 x 33 | 64 x 65 |
|---|---:|---:|
| No field | 1.671224 | 1.376953 |
| Static | 1.492839 | 0.484375 |
| Delayed | 1.557943 | 0.763672 |
| Pulse | 1.433594 | 0.451172 |
| Ramp–hold–decay | 1.437500 | 0.429688 |
| Classical selected | 1.453125 | 0.448568 |
| Topology-aware selected | 1.456380 | 0.440104 |

Initial topology deviation averaged over the two seeds changes from 3.140625 to 1.5625 with dense thresholds on grid refinement, even before actuation can have an effect. The ranking changes with grid and diagnostic sampling. All 28 trajectories met the sampled envelope at the dense times. No grid convergence is established, nor is topology-aware superiority. Do not tune against these held-out results and then reuse seeds 44/45 as independent confirmation; a future confirmatory design requires new seeds.

## Verification and adversarial review

- 12 new focused automated tests passed. First smoke test used nx=24, rejected by the solver's fixed-spectrum Nyquist guard; corrected to nx=32, and added an explicit design guard. No expected scientific result was changed.
- Independent SciPy quadrature with known schedule breakpoints matches exact cost formulas; 100 random schedule normalizations plus edge cases verified.
- Known morphology counterexamples, nonuniform time integration, transient envelope, worst-case seed constraint, disjoint seed split, equal-cost and equal-peak baselines, and pairwise Pareto checks passed. Real short PDE trajectory reproducibility passed.
- Repeated full pilot: all histories, selected schedules and train/holdout comparison records exactly matched. Source hashes verified. Independent arithmetic recheck of 64 recorded evaluation/comparison rows (896 sampled records counting repeats): exact-cost quadrature, threshold/time integrals, per-case constraints, aggregate scores and seed split agree within 1e-12.
- Full regression suite attempted; see delivery notes for observed results, not a claim of complete CI success.

## Required before production

Resolve Phase 2/3 nonlinear and topology grid convergence; independent nonlinear solver benchmark; select defensible lower-Atwood scope and physical parameters; justify a topology target (including winding vs contractible cycles) and physical feature scale; select mixing envelope and objective weights before new confirmation; validate threshold/time sampling and schedule-node refinement; run multiple DE seeds, budgets and many NEW held-out perturbations with uncertainty estimates; compare equal-budget schedules and stronger conventional baselines; archive raw fields and environment/commit/config hashes. Consider sensitivity to the common peak cap and discretization. Do not treat this coarse pilot, the two-point nondominance set, or either arm's selected schedule as final. No claims regarding electrical energy savings or universal optimality. Full 2D Boussinesq limitations remain.
