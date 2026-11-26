# solver_interface

**Phase 1:** The built-in solver is a candidate corrected Boussinesq model. See `docs/phase1_physics_review.md` for the exact equations, boundary conditions, units and validation status. The PLUTO adapter remains unchanged and is not a validated time-dependent actuation backend.

This package connects the simulation and optimization pipeline to both the built-in 2D incompressible Boussinesq MHD PDE solver and external PLUTO 4.4 MHD runs.

## Components

- `mhd_solver.py`:
  - `MHDConfig`: Dataclass holding grid resolution `(nx, ny)`, Atwood number, magnetic field strength, schedule protocol (`static`, `delayed`, `pulse`, `ramp_hold_decay`, `custom`), magnetic Prandtl number, Reynolds/Peclet numbers, deterministic `seed`, and solver `backend` (`boussinesq_mhd` or `synthetic_demo`).
  - `MHDSolver`: Stateful 2D Boussinesq MHD solver that integrates vorticity $\omega$, streamfunction $\phi$, induced magnetic potential $\psi_m$, and fluid density $\rho$ over time so magnetic schedules causally influence fluid evolution.
  - `SyntheticDemoSolver`: Quarantined legacy analytical/Gaussian-smoothing model retained strictly for rapid visual comparisons.
- `pluto_adapter.py`:
  - `PlutoAdapter`: Generates PLUTO 4.4 configuration files (`pluto.ini`, `definitions.h`, `init.c`, `metadata.json`) and reads/writes double-precision `.dbl` and `.h5` density snapshots.
- `gui.py`:
  - Interactive Streamlit + Plotly dashboard displaying real-time density fields, magnetic schedule waveforms $B(t)$, Betti numbers $(\beta_0, \beta_1, \chi)$, and physical mixing metrics ($W, \Theta, L_{\text{int}}$).
