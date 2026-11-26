# optimization

This package implements deterministic, stateful closed-loop optimization of time-dependent magnetic-field schedules $B(t)$.

## Components

- `schedule_optimizer.py`:
  - `TopologyOptimizer`: Evolves a complete time-dependent MHD trajectory from a fixed random seed for each candidate piecewise-linear magnetic schedule $\mathbf{b} = (b_0, \dots, b_{K-1})$.
  - Evaluates a physically interpretable objective combining time-averaged topological complexity $(\beta_0 + \beta_1)$, integral mixing width $W(T)$, and physical magnetic actuation energy $\int_0^T B(t)^2\,dt$.
  - Supports SciPy Differential Evolution (`run_optimization`), optional Optuna SQLite study logging (`run_optuna_study`), and baseline schedule comparison (`compare_baseline_schedules` across `no_field`, `static`, `delayed`, `pulse`, `ramp_hold_decay`, and `optimized`).
