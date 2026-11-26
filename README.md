# rt-mhd-topology-control: Topology-Aware Magnetic Control of Rayleigh–Taylor Mixing

[![Reproducible MHD Topology CI](https://github.com/aviAsinga/rt-mhd-topology-control/actions/workflows/ci.yml/badge.svg)](https://github.com/aviAsinga/rt-mhd-topology-control/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository contains the simulation, topological data analysis (TDA), optimal control, and manuscript generation pipeline for studying **time-dependent magnetic control of Rayleigh–Taylor (RT) instability mixing morphology**.

---

## Scientific Overview

Rayleigh–Taylor instability occurs when a heavy fluid accelerates into a lighter fluid, generating mushroom plumes, secondary Kelvin–Helmholtz shear roll-ups, and detached droplets/pockets. While a strong static magnetic field suppresses mixing via Lorentz tension and inductive Hartmann damping, continuous high-field actuation requires significant electromagnetic energy $\int_0^T B(t)^2\,dt$.

This project investigates how **time-dependent magnetic-field schedules** $B(t)$ (`static`, `delayed`, `pulse`, `ramp_hold_decay`, and closed-loop `custom` piecewise-linear optimal control) regulate both macroscopic mixing width and fine-scale topological complexity:

1. **Physical 2D Incompressible Boussinesq MHD Solver (`solver_interface/mhd_solver.py`)**:
   - Evolves fluid density $\rho(x,y,t)$, vorticity $\omega(x,y,t)$, streamfunction $\phi(x,y,t)$, and induced magnetic flux perturbation $\psi_m(x,y,t)$ over $(x,y) \in [-1,1]^2$ with periodic lateral boundary conditions and free-slip conducting walls at $y = \pm 1$.
   - Integrates the governing conservation laws forward in time from deterministic multi-mode initial perturbations (`seed`), ensuring that early magnetic actuation causally shapes subsequent plume and vortex evolution.
   - Includes a modular **PLUTO 4.4 Adapter (`solver_interface/pluto_adapter.py`)** that writes `pluto.ini`, `definitions.h`, `init.c`, and `metadata.json` and reads/writes double-precision `.dbl` and `.h5` snapshots.
   - Quarantines the legacy analytic demonstration generator into `SyntheticDemoSolver` (`backend="synthetic_demo"`).
2. **Validated Topological & Physical Mixing Pipeline (`topology_analysis/`)**:
   - Extracts 2D digital homology invariants from intermediate-density mixing masks ($\rho \in [\rho_{\text{low}}, \rho_{\text{high}}]$): connected mixed structures ($\beta_0$), enclosed interior cavities ($\beta_1$) via boundary-padded Alexander duality, and Euler characteristic ($\chi = \beta_0 - \beta_1$).
   - Computes level-set persistent filtration curves $\beta_k(\tau)$ across mixing intensity thresholds $m(x,y) = 4\rho(1-\rho) \ge \tau$, threshold sensitivity tables, and classical RT fluid metrics: integral mixing width $W = 6\int \bar{\rho}(1-\bar{\rho})\,dy$, Youngs' molecular mixedness $\Theta$, and normalized interface contour length $L_{\text{int}}$.
3. **Deterministic Closed-Loop Schedule Optimization (`optimization/schedule_optimizer.py`)**:
   - Optimizes piecewise-linear magnetic control schedules $\mathbf{b} = (b_0, \dots, b_{K-1}) \in [0, 1]^K$ via Differential Evolution (and optional Optuna SQLite studies) over full time-evolving MHD trajectories from matched initial conditions.

---

## Repository Structure

```text
rt-mhd-topology-control/
  configs/
    publication.mplstyle          # Standardized two-column publication figure style
  solver_interface/
    mhd_solver.py                 # Stateful 2D Boussinesq MHD PDE solver & SyntheticDemoSolver
    pluto_adapter.py              # PLUTO 4.4 configuration generator & .dbl/.h5 snapshot reader
    gui.py                        # Interactive Streamlit + Plotly exploration dashboard
  topology_analysis/
    masking.py                    # Mixing-zone & plume binary segmentation with noise filtering
    betti_compute.py              # Exact 2D Betti numbers (beta_0, beta_1, chi), filtration, sensitivity
    mixing_metrics.py             # Integral mixing width W, Youngs' mixedness Theta, interface length
  optimization/
    schedule_optimizer.py         # Deterministic stateful Differential Evolution & baseline comparison
  scripts/
    generate_publication.py       # Reproducible parameter-sweep & optimization dataset generator
    plot_publication_figures.py   # Generates 60 density PDFs + phase diagram, schedule & Pareto plots
  docs/
    data_contract.md              # Coordinate conventions, trial folder layout, and CSV schemas
    experiment_log.md             # Chronological research & engineering decision log
    coding_standards.md           # Collaboration, testing, and reproducibility standards
  manuscript/
    main.tex                      # LaTeX research manuscript
    massive_topology_results.csv  # 60-condition physical MHD parameter sweep dataset
    optimization_results.csv      # Closed-loop Differential Evolution evaluation history
    schedule_comparison.csv       # Quantitative comparison across actuation protocols
  figures/                        # Publication-ready PDF figures
  tests/                          # Pytest verification suite (solver, topology, optimizer, pipeline)
```

---

## Quickstart & Reproducibility

### 1. Installation

```bash
python -m pip install -r requirements.txt
# Or install as an editable package:
python -m pip install -e ".[dev,gui]"
```

### 2. Run the Automated Verification Test Suite

```bash
pytest -v
```

### 3. Regenerate Publication Datasets and Figures

```bash
# Generate manuscript/massive_topology_results.csv, optimization_results.csv, and schedule_comparison.csv
python scripts/generate_publication.py

# Generate all 60 physical density PDFs and analytical summary figures in figures/
python scripts/plot_publication_figures.py
```

### 4. Launch the Interactive Dashboard

```bash
streamlit run solver_interface/gui.py
```

---

## Team Roles

- **Avi Singa — MHD Solver Lead**: 2D Boussinesq MHD PDE formulation, time-dependent magnetic-field schedules, and PLUTO 4.4 simulation interface.
- **Shubam — Topology Analysis Lead**: Binary segmentation, 2D digital homology $(\beta_0, \beta_1, \chi)$, level-set filtration, threshold sensitivity validation, and RT mixing metrics.
- **Tristan — Optimization and Integration Lead**: Closed-loop Differential Evolution schedule optimization, end-to-end reproducibility pipeline, CI testing, and LaTeX manuscript preparation.
