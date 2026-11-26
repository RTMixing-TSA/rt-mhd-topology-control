# figures

This folder stores publication-ready PDF figures generated deterministically by `scripts/plot_publication_figures.py` using `configs/publication.mplstyle`.

## Contents

1. **60 Parameter-Sweep Density Snapshots**:
   - `density_A{0.1,0.25,0.5}_{static,delayed,pulse,ramp_hold_decay}_B{0.0,0.25,0.5,0.75,1.0}.pdf`
   - Generated from the stateful 2D Boussinesq MHD PDE solver at $t = 0.9$ from matched initial conditions (`seed=42`).
2. **Summary Analytical Figures**:
   - `fig_topology_phase_diagram.pdf`: Topological complexity $(\beta_0, \beta_1)$ and integral mixing width $W$ across $(B_{\max}, \text{schedule}, \mathcal{A})$.
   - `fig_schedule_comparison.pdf`: Time-dependent magnetic schedule waveforms $B(t)$ and corresponding topological evolution.
   - `fig_pareto_optimization.pdf`: Trade-off between magnetic actuation energy $\int B(t)^2\,dt$ and topological mixing suppression.
