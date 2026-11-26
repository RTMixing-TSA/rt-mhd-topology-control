# topology_analysis

This package processes 2D fluid density fields into validated topological invariants and physical Rayleigh-Taylor mixing metrics.

## Components

- `masking.py`:
  - `create_mixing_mask`: Segments the active intermediate-density mixing zone $\rho \in [\rho_{\text{low}}, \rho_{\text{high}}]$ with optional sub-grid noise filtering (`min_component_pixels`).
  - `create_plume_mask`: Segments interpenetrating heavy spikes ($y < 0$) and light bubbles ($y > 0$).
- `betti_compute.py`:
  - `compute_betti_numbers`: Dependency-safe 2D digital homology extracting 8-connected components ($\beta_0$), enclosed 4-connected interior holes ($\beta_1$) via boundary-padded Alexander duality, and Euler characteristic ($\chi = \beta_0 - \beta_1$).
  - `compute_filtration_curve`: Evaluates level-set persistent homology curves $\beta_0(\tau), \beta_1(\tau)$ and persistence entropy across mixing intensity thresholds $4\rho(1-\rho) \ge \tau$.
  - `threshold_sensitivity_analysis`: Evaluates sensitivity of $(\beta_0, \beta_1, \chi)$ across grid combinations of $(\rho_{\text{low}}, \rho_{\text{high}})$.
- `mixing_metrics.py`:
  - `compute_mixing_metrics`: Computes integral mixing width $W = 6\int \bar{\rho}(1-\bar{\rho})\,dy$, Youngs' molecular mixedness $\Theta$, normalized interface contour length $L_{\text{int}}$, and mixing-zone area fraction.
