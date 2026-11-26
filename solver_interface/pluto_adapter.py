"""
External PLUTO 4.4 Astrophysical / Laboratory MHD code configuration adapter
and raw double-precision (.dbl) snapshot reader/writer.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Tuple, Union
import numpy as np

from solver_interface.mhd_solver import MHDConfig


SCHEDULE_CODE_MAP = {
    "static": 0,
    "delayed": 1,
    "pulse": 2,
    "ramp_hold_decay": 3,
    "custom": 4,
}


class PlutoAdapter:
    """
    Generates PLUTO 4.4 configuration files (`pluto.ini`, `definitions.h`, `init.c`),
    trial `metadata.json` records, and reads/writes binary `.dbl` density snapshots.
    """

    def __init__(self, run_dir: Union[str, Path], config: MHDConfig):
        self.run_dir = Path(run_dir)
        self.config = config
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "raw_output").mkdir(parents=True, exist_ok=True)

    def write_pluto_ini(self) -> Path:
        """Write a standard PLUTO 4.4 `pluto.ini` file for 2D Rayleigh-Taylor MHD."""
        nx, ny = int(self.config.resolution[0]), int(self.config.resolution[1])
        sched_code = SCHEDULE_CODE_MAP.get(self.config.b_field_schedule, 0)
        dt_out = max(float(self.config.t_end) / max(int(self.config.time_steps), 1), 1e-4)
        eta = 1.0 / max(
            float(self.config.reynolds_number) * max(float(self.config.magnetic_prandtl), 1e-3),
            1.0,
        )

        ini_contents = f"""[Grid]

X1-grid    1    -1.0    {nx}    u    1.0
X2-grid    1    -1.0    {ny}    u    1.0
X3-grid    1     0.0     1      u    1.0

[Chombo HDF5]

Levels           4
Ref_ratio        2 2 2 2 2
Regrid_interval  2 2 2 2
Refine_thresh    0.3
Tag_buffer_size  3
Block_factor     8
Max_grid_size    64
Fill_ratio       0.75

[Time]

CFL              0.4
CFL_max_var      1.1
tstop            {self.config.t_end:.6f}
first_dt         1.0e-4

[Solver]

Solver         hlld

[Boundary]

X1-beg        periodic
X1-end        periodic
X2-beg        reflective
X2-end        reflective
X3-beg        outflow
X3-end        outflow

[Static Grid Output]

uservar    0
dbl        {dt_out:.6f}   -1   single_file
flt       -1.0           -1   single_file
vtk       -1.0           -1   single_file
dbl.h5    -1.0           -1
flt.h5    -1.0           -1
tab       -1.0           -1
ppm       -1.0           -1
png       -1.0           -1
log        10
analysis  -1.0           -1

[Parameters]

ATWOOD             {self.config.atwood_number:.6f}
B_MAX              {self.config.b_field_strength:.6f}
SCHEDULE_TYPE      {sched_code}
PM                 {self.config.magnetic_prandtl:.6f}
ETA_RESISTIVITY    {eta:.6e}
PERT_MODE          {self.config.perturbation_mode}
PERT_AMP           {self.config.base_perturbation_amplitude:.6f}
SEED               {self.config.seed}
"""
        ini_path = self.run_dir / "pluto.ini"
        ini_path.write_text(ini_contents, encoding="utf-8")
        return ini_path

    def write_definitions_h(self) -> Path:
        """Write PLUTO 4.4 `definitions.h` compile-time header."""
        definitions_contents = """#define PHYSICS                        MHD
#define DIMENSIONS                     2
#define GEOMETRY                       CARTESIAN
#define BODY_FORCE                     VECTOR
#define COOLING                        NO
#define RECONSTRUCTION                 LINEAR
#define TIME_STEPPING                  RK2
#define NTRACER                        0
#define PARTICLES                      NO
#define USER_DEF_PARAMETERS            8

/* -- physics dependent declarations -- */

#define EOS                            IDEAL
#define ENTROPY_SWITCH                 NO
#define DIVB_CONTROL                   CONSTRAINED_TRANSPORT
#define BACKGROUND_FIELD               NO
#define AMBIPOLAR_DIFFUSION            NO
#define RESISTIVITY                    EXPLICIT
#define HALL_MHD                       NO
#define THERMAL_CONDUCTION             NO
#define VISCOSITY                      EXPLICIT
#define ROTATING_FRAME                 NO

/* -- user-defined parameters (labels) -- */

#define ATWOOD                         0
#define B_MAX                          1
#define SCHEDULE_TYPE                  2
#define PM                             3
#define ETA_RESISTIVITY                4
#define PERT_MODE                      5
#define PERT_AMP                       6
#define SEED                           7
"""
        def_path = self.run_dir / "definitions.h"
        def_path.write_text(definitions_contents, encoding="utf-8")
        return def_path

    def write_init_c(self) -> Path:
        """Write PLUTO 4.4 `init.c` initial condition & time-dependent magnetic boundary file."""
        init_c_contents = """#include "pluto.h"

double EvaluateMagneticSchedule(double t, double t_end)
{
  double b_max = g_inputParam[B_MAX];
  int sched = (int)g_inputParam[SCHEDULE_TYPE];
  double tau = (t_end > 1.0e-8) ? (t / t_end) : 0.0;
  if (tau < 0.0) tau = 0.0;
  if (tau > 1.0) tau = 1.0;

  if (sched == 0) return b_max; /* static */
  if (sched == 1) return (tau < 0.4) ? 0.0 : b_max; /* delayed */
  if (sched == 2) return (tau >= 0.25 && tau <= 0.65) ? b_max : 0.0; /* pulse */
  if (sched == 3) { /* ramp_hold_decay */
    if (tau < 0.3) return b_max * (tau / 0.3);
    if (tau <= 0.7) return b_max;
    return b_max * (1.0 - 0.8 * ((tau - 0.7) / 0.3));
  }
  return b_max;
}

void Init (double *v, double x1, double x2, double x3)
{
  double atwood = g_inputParam[ATWOOD];
  double amp    = g_inputParam[PERT_AMP];
  double k_mode = g_inputParam[PERT_MODE];
  double y0     = amp * cos(k_mode * CONST_PI * x1);
  double rho_h  = 1.0 + atwood;
  double rho_l  = 1.0 - atwood;

  v[RHO] = 0.5 * (rho_h + rho_l) + 0.5 * (rho_h - rho_l) * tanh(25.0 * (x2 - y0));
  v[VX1] = 0.0;
  v[VX2] = -amp * sin(k_mode * CONST_PI * x1) * exp(-20.0 * (x2 - y0) * (x2 - y0));
  v[PRS] = 2.5 - v[RHO] * x2;
  v[BX1] = EvaluateMagneticSchedule(0.0, 1.0);
  v[BX2] = 0.0;
  v[BX3] = 0.0;
}

void InitDomain (Data *d, Grid *grid)
{
}

void Analysis (const Data *d, Grid *grid)
{
}

void UserDefBoundary (const Data *d, RBox *box, int side, Grid *grid)
{
}

void BodyForceVector(double *v, double *g, double x1, double x2, double x3)
{
  g[IDIR] = 0.0;
  g[JDIR] = -1.0;
  g[KDIR] = 0.0;
}
"""
        init_path = self.run_dir / "init.c"
        init_path.write_text(init_c_contents, encoding="utf-8")
        return init_path

    def write_metadata_json(self, status: str = "configured") -> Path:
        """Write trial `metadata.json` adhering to `docs/data_contract.md`."""
        nx, ny = int(self.config.resolution[0]), int(self.config.resolution[1])
        record = {
            "trial_id": self.run_dir.name,
            "status": status,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "backend": self.config.backend,
            "resolution": [nx, ny],
            "atwood_number": float(self.config.atwood_number),
            "b_field_strength": float(self.config.b_field_strength),
            "b_field_schedule": str(self.config.b_field_schedule),
            "magnetic_prandtl": float(self.config.magnetic_prandtl),
            "reynolds_number": float(self.config.reynolds_number),
            "peclet_number": float(self.config.peclet_number),
            "perturbation_mode": int(self.config.perturbation_mode),
            "base_perturbation_amplitude": float(self.config.base_perturbation_amplitude),
            "time_steps": int(self.config.time_steps),
            "t_end": float(self.config.t_end),
            "seed": int(self.config.seed),
            "custom_schedule_nodes": (
                list(self.config.custom_schedule_nodes)
                if self.config.custom_schedule_nodes is not None
                else None
            ),
        }
        meta_path = self.run_dir / "metadata.json"
        meta_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        return meta_path

    def save_dbl_snapshot(self, density: np.ndarray, step: int = 0) -> Path:
        """Save a 2D density field `(ny, nx)` as a PLUTO double-precision binary `.dbl` file."""
        arr = np.asarray(density, dtype=np.float64)
        expected_shape = (int(self.config.resolution[1]), int(self.config.resolution[0]))
        if arr.shape != expected_shape:
            raise ValueError(
                f"Density array shape {arr.shape} does not match expected (ny, nx) = {expected_shape}"
            )
        dbl_path = self.run_dir / "raw_output" / f"data.{step:04d}.dbl"
        arr.tofile(dbl_path)
        return dbl_path

    def load_dbl_snapshot(
        self,
        filepath: Union[str, Path],
        resolution: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """Load a PLUTO double-precision binary `.dbl` density snapshot into shape `(ny, nx)`."""
        res = resolution if resolution is not None else self.config.resolution
        nx, ny = int(res[0]), int(res[1])
        raw = np.fromfile(Path(filepath), dtype=np.float64)
        expected_size = nx * ny
        if raw.size < expected_size:
            raise ValueError(
                f"Binary .dbl file {filepath} has {raw.size} floats, expected at least {expected_size} for ({ny}, {nx})"
            )
        # First variable block in PLUTO single_file .dbl output is RHO (density)
        rho = raw[:expected_size].reshape((ny, nx))
        return rho
