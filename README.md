# Topology Aware Magnetic Control of Rayleigh–Taylor Mixing

[![Reproducible MHD Topology CI](https://github.com/aviAsinga/rt-mhd-topology-control/actions/workflows/ci.yml/badge.svg)](https://github.com/aviAsinga/rt-mhd-topology-control/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

This repository contains the simulation, topological data analysis (TDA), optimal control, and manuscript generation pipeline for studying **time-dependent magnetic control of Rayleigh–Taylor (RT) instability mixing morphology**.

> **Scientific-validation branch: Phase 5 candidate scale-aware topology resolution screen; production gate remains closed.** The new solver is a candidate implementation, not a publication-validated model. The committed CSVs, figures and manuscript are legacy artifacts from the earlier solver; they are preserved for audit, not evidence for this version. Do not regenerate or overwrite them yet. See [Phase 1](docs/phase1_physics_review.md) for equations [Phase 2](docs/phase2_nonlinear_review.md) for convergence and energy budgets, and [Phase 3](docs/phase3_topology_review.md) for corrected digital topology and unresolved topology convergence, and [Phase 4](docs/phase4_optimization_review.md) for fixed-cost optimization, ablation and pilot limitations, and [Phase 5](docs/phase5_resolution_review.md) for the candidate winding-aware, fixed-scale diagnostic and resolution screen.

---

## Scientific Overview

Rayleigh–Taylor instability occurs when a heavy fluid accelerates into a lighter fluid, generating mushroom plumes, secondary Kelvin–Helmholtz shear roll-ups, and detached droplets/pockets. Horizontal magnetic tension can alter instability growth and mixing morphology. Whether scheduled actuation improves a topology objective at equal squared-field cost is the hypothesis, not an established result.

This project investigates how **time-dependent magnetic-field schedules** $B(t)$ (`static`, `delayed`, `pulse`, `ramp_hold_decay`, and open-loop `custom` piecewise-linear optimal control) regulate both macroscopic mixing width and fine-scale topological complexity:

1. **Candidate 2D Incompressible Boussinesq MHD Solver (`solver_interface/mhd_solver.py`)**:
   - Evolves fluid density $\rho(x,y,t)$, vorticity $\omega(x,y,t)$, streamfunction $\phi(x,y,t)$, and induced magnetic flux perturbation $\psi_m(x,y,t)$ over $(x,y) \in [-1,1]^2$ with periodic lateral boundary conditions, fixed wall scalar values, free-slip velocity boundaries and prescribed magnetic flux potential at $y = \pm 1$.
   - Integrates the governing conservation laws forward in time from deterministic multi-mode initial perturbations (`seed`), ensuring that early magnetic actuation causally shapes subsequent plume and vortex evolution.
   - Includes a modular **PLUTO 4.4 Adapter (`solver_interface/pluto_adapter.py`)** that writes `pluto.ini`, `definitions.h`, `init.c`, and `metadata.json` and reads/writes double-precision `.dbl` and `.h5` snapshots.
   - Quarantines the legacy analytic demonstration generator into `SyntheticDemoSolver` (`backend="synthetic_demo"`).
2. **Topological & Physical Mixing Pipeline (digital topology verified; physical resolution pending) (`topology_analysis/`)**:
   - Extracts 2D digital homology invariants from intermediate-density mixing masks ($\rho \in [\rho_{\text{low}}, \rho_{\text{high}}]$): connected mixed structures ($\beta_0$), independent cycles ($\beta_1$), including circumferential cycles on the x-periodic cylinder, and Euler characteristic ($\chi = \beta_0 - \beta_1$).
   - Computes sampled level-set Betti curves $\beta_k(\tau)$ across mixing intensity thresholds $m(x,y) = 4\rho(1-\rho) \ge \tau$, threshold sensitivity tables, and classical RT fluid metrics: integral mixing width $W = 6\int \bar{\rho}(1-\bar{\rho})\,dy$, Youngs' molecular mixedness $\Theta$, and normalized interface contour length $L_{\text{int}}$.
3. **Controlled open-loop optimization (`optimization/controlled_study.py`)**:
   - Compares conventional and topology-aware Differential Evolution at fixed squared-field cost, with mixing constraints and disjoint training/holdout perturbation seeds. Pilot only; the original `schedule_optimizer.py` is retained for legacy compatibility.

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
    optimization_results.csv      # Legacy Differential Evolution evaluation history
    schedule_comparison.csv       # Quantitative comparison across actuation protocols
  figures/                        # Legacy PDF figures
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

### 3. Legacy Publication Commands (do not run in Phase 1)

These overwrite legacy outputs. Wait for numerical, topology and optimization validation before regenerating research datasets.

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

**Phase 5B (development only):** additional high-resolution and cross-discretization verification is archived under `validation/phase5b/`; see `docs/phase5b_review.md` and the proposed `docs/phase5b_protocol.md`. No production optimization or publication regeneration is authorized. The reference discretization and optional zero-field acceleration are verification tools, not replacements for the production backend.

### Phase 5C development search

The new winding-aware matched-budget search and frozen-schedule refinement are documented in `docs/phase5c_review.md`. All Phase 5C runs are development-only; the confirmatory seed set remains untouched. The original manuscript/results are legacy and not validated by this pilot. See `scripts/README.md` for training and refinement commands and `validation/phase5c/` for the pilot records.
