"""
Stateful 2D Incompressible Boussinesq Magnetohydrodynamics (MHD) solver for
Rayleigh-Taylor instability topology control, plus a quarantined SyntheticDemoSolver.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
import scipy.fft as sp_fft
import scipy.ndimage as ndimage


VALID_SCHEDULES = ("static", "delayed", "pulse", "ramp_hold_decay", "custom")


@dataclass
class MHDConfig:
    """Configuration parameters for 2D Rayleigh-Taylor MHD simulation."""

    resolution: Tuple[int, int] = (128, 128)  # (nx, ny)
    atwood_number: float = 0.5
    b_field_strength: float = 0.0
    b_field_schedule: str = "static"  # static, delayed, pulse, ramp_hold_decay, custom
    time_steps: int = 100
    t_end: float = 1.0
    base_perturbation_amplitude: float = 0.05
    perturbation_mode: int = 3
    magnetic_prandtl: float = 1.0
    reynolds_number: float = 1200.0
    peclet_number: float = 1200.0
    seed: int = 42
    custom_schedule_nodes: Optional[Tuple[float, ...]] = None
    backend: str = "boussinesq_mhd"  # "boussinesq_mhd" or "synthetic_demo"
    # Dimensionless g; 2*A*g preserves the previous buoyancy coefficient 34*A.
    gravity: float = 17.0
    interface_sharpness: float = 28.0  # inverse dimensionless length
    multimode_perturbation: bool = True
    perturbation_bandwidth: int = 12  # fixed physical Fourier spectrum across grids
    cfl: float = 0.2  # conservative explicit advection/wave/diffusion step bound


def evaluate_schedule(
    time_t: float,
    b_max: float,
    schedule: str,
    t_end: float = 1.0,
    custom_nodes: Optional[Sequence[float]] = None,
) -> float:
    """Evaluate time-dependent horizontal magnetic field amplitude B(t)."""
    if schedule not in VALID_SCHEDULES:
        raise ValueError(
            f"Unknown magnetic schedule '{schedule}'. Valid schedules: {VALID_SCHEDULES}"
        )

    tau = float(np.clip(time_t / max(float(t_end), 1e-8), 0.0, 1.0))

    if schedule == "static":
        return float(b_max)
    if schedule == "delayed":
        return 0.0 if tau < 0.4 else float(b_max)
    if schedule == "pulse":
        return float(b_max) if (0.25 <= tau <= 0.65) else 0.0
    if schedule == "ramp_hold_decay":
        if tau < 0.3:
            return float(b_max * (tau / 0.3))
        if tau <= 0.7:
            return float(b_max)
        return float(b_max * (1.0 - 0.8 * ((tau - 0.7) / 0.3)))
    if schedule == "custom":
        if custom_nodes is not None and len(custom_nodes) > 0:
            nodes = np.asarray(custom_nodes, dtype=np.float64)
            if nodes.size == 1:
                return float(np.clip(nodes[0], 0.0, None))
            node_times = np.linspace(0.0, 1.0, nodes.size)
            return float(np.interp(tau, node_times, nodes))
        return float(b_max)

    return float(b_max)


class SyntheticDemoSolver:
    """
    WARNING: Quarantined legacy synthetic demonstration generator.

    This class preserves the analytical interface displacement + Gaussian noise
    filtering heuristic strictly for legacy visual comparison. It does NOT evolve
    PDEs and MUST NOT be used for physical benchmarks or scientific claims.
    """

    def __init__(self, config: MHDConfig):
        self.config = config
        self.nx, self.ny = int(config.resolution[0]), int(config.resolution[1])
        self.grid_x, self.grid_y = self._initialize_grid()

    def _initialize_grid(self) -> Tuple[np.ndarray, np.ndarray]:
        x = np.linspace(-1.0, 1.0, self.nx, endpoint=False)
        y = np.linspace(-1.0, 1.0, self.ny)
        return np.meshgrid(x, y, indexing="xy")

    def evaluate_b_field(self, time_t: float) -> float:
        return evaluate_schedule(
            time_t=time_t,
            b_max=self.config.b_field_strength,
            schedule=self.config.b_field_schedule,
            t_end=self.config.t_end,
            custom_nodes=self.config.custom_schedule_nodes,
        )

    def _apply_magnetic_suppression(
        self, base_noise: np.ndarray, current_time: float
    ) -> np.ndarray:
        active_b = self.evaluate_b_field(current_time)
        smoothing_sigma = active_b * 5.0 * self.config.magnetic_prandtl
        if smoothing_sigma > 0.0:
            return ndimage.gaussian_filter(base_noise, sigma=smoothing_sigma)
        return base_noise

    def generate_density_field(self, time_t: float) -> np.ndarray:
        k = self.config.perturbation_mode
        macro_interface = (
            np.sin(k * np.pi * self.grid_x) * 0.3
            + np.sin((k * 2.5) * np.pi * self.grid_x + 0.5) * 0.1
        ) * float(time_t) * self.config.atwood_number

        rng = np.random.default_rng(self.config.seed)
        raw_turbulence = rng.normal(0.0, 0.1, size=(self.ny, self.nx))
        raw_turbulence = (
            ndimage.gaussian_filter(raw_turbulence, sigma=1.5)
            * (float(time_t) ** 2)
            * 5.0
        )

        controlled_turbulence = self._apply_magnetic_suppression(raw_turbulence, time_t)
        interface_displacement = macro_interface + controlled_turbulence

        sharpness = 25.0
        rho = 0.5 * (1.0 - np.tanh(sharpness * (self.grid_y - interface_displacement)))
        return np.clip(rho, 0.0, 1.0)

    def run_simulation(
        self, save_times: Optional[Sequence[float]] = None
    ) -> Dict[float, np.ndarray]:
        if save_times is None:
            times = np.linspace(
                self.config.t_end / max(self.config.time_steps, 1),
                self.config.t_end,
                self.config.time_steps,
            )
        else:
            times = np.asarray(save_times, dtype=np.float64)
        return {float(t): self.generate_density_field(float(t)) for t in times}


class MHDSolver:
    """
    Stateful 2D Incompressible Boussinesq MHD solver in vorticity-streamfunction
    and induced magnetic potential formulation on [-1, 1] x [-1, 1].

    Evolves:
      - Density / concentration rho(x, y, t) in [0, 1] (heavy fluid initially in y > y_0(x))
      - Vorticity omega(x, y, t) = d_x v - d_y u
      - Streamfunction phi(x, y, t) solving nabla^2 phi = -omega (periodic in x, v=0 at y=+-1)
      - Induced magnetic flux potential psi_m(x, y, t) under time-varying horizontal B(t)
    """

    def __init__(self, config: MHDConfig):
        self.config = config
        self.nx, self.ny = int(config.resolution[0]), int(config.resolution[1])
        self.lx = 2.0
        self.ly = 2.0
        if self.nx < 4 or self.ny < 4:
            raise ValueError("resolution must be at least 4 x 4")
        self.dx = self.lx / self.nx
        self.dy = self.ly / max(self.ny - 1, 1)
        self.grid_x, self.grid_y = self._initialize_grid()
        self._prepare_spectral_operators()

        self._demo_solver: Optional[SyntheticDemoSolver] = None
        if self.config.backend == "synthetic_demo":
            self._demo_solver = SyntheticDemoSolver(self.config)

        self._state_signature: Optional[Tuple] = None
        self.current_time: float = 0.0
        self.rho: np.ndarray = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.omega: np.ndarray = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.psi_m: np.ndarray = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.phi: np.ndarray = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.u: np.ndarray = np.zeros((self.ny, self.nx), dtype=np.float64)
        self.v: np.ndarray = np.zeros((self.ny, self.nx), dtype=np.float64)
        self._preview_checkpoint = None
        self.reset_state()

    def _initialize_grid(self) -> Tuple[np.ndarray, np.ndarray]:
        x = np.linspace(-1.0, 1.0, self.nx, endpoint=False)
        y = np.linspace(-1.0, 1.0, self.ny)
        return np.meshgrid(x, y, indexing="xy")

    def _config_signature(self) -> Tuple:
        nodes = (
            tuple(float(v) for v in self.config.custom_schedule_nodes)
            if self.config.custom_schedule_nodes is not None
            else None
        )
        return (
            tuple(self.config.resolution),
            float(self.config.atwood_number),
            float(self.config.b_field_strength),
            str(self.config.b_field_schedule),
            int(self.config.time_steps),
            float(self.config.t_end),
            float(self.config.base_perturbation_amplitude),
            int(self.config.perturbation_mode),
            float(self.config.magnetic_prandtl),
            float(self.config.reynolds_number),
            float(self.config.peclet_number),
            int(self.config.seed),
            nodes,
            str(self.config.backend),
            float(self.config.gravity),
            float(self.config.interface_sharpness),
            bool(self.config.multimode_perturbation),
            int(self.config.perturbation_bandwidth),
            float(self.config.cfl),
        )

    def _prepare_spectral_operators(self) -> None:
        # Eigenvalues of the SAME second-difference Laplacian used by the PDE.
        # Periodic x; homogeneous Dirichlet y for phi, omega and psi_m.
        kx = 2.0 * np.pi * np.fft.rfftfreq(self.nx, d=self.dx)
        ky = np.arange(1, self.ny - 1) * np.pi / self.ly
        kx2 = 4.0 * np.sin(0.5 * kx * self.dx)**2 / self.dx**2
        ky2 = 4.0 * np.sin(0.5 * ky * self.dy)**2 / self.dy**2
        self.k2_int = ky2[:, None] + kx2[None, :]
        self.inv_k2_int = 1.0 / self.k2_int

    def evaluate_b_field(self, time_t: float) -> float:
        """Evaluate time-dependent horizontal magnetic field amplitude B(t)."""
        return evaluate_schedule(
            time_t=time_t,
            b_max=self.config.b_field_strength,
            schedule=self.config.b_field_schedule,
            t_end=self.config.t_end,
            custom_nodes=self.config.custom_schedule_nodes,
        )

    def _validate_config(self) -> None:
        c = self.config
        if tuple(c.resolution) != (self.nx, self.ny):
            raise ValueError("Create a new MHDSolver when changing resolution")
        for name in ("t_end", "magnetic_prandtl", "reynolds_number", "peclet_number",
                     "interface_sharpness", "cfl"):
            value = float(getattr(c, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < c.cfl <= 0.25 or int(c.time_steps) != c.time_steps or c.time_steps < 1:
            raise ValueError("Require 0 < cfl <= 0.25 and positive integer time_steps")
        if not 0 <= c.atwood_number < 1 or not np.isfinite(c.gravity) or c.gravity < 0:
            raise ValueError("Require 0 <= Atwood < 1 and finite gravity >= 0")
        if not np.isfinite(c.base_perturbation_amplitude) or c.base_perturbation_amplitude < 0:
            raise ValueError("perturbation amplitude must be finite and nonnegative")
        if not np.isfinite(c.b_field_strength):
            raise ValueError("magnetic field must be finite")
        if c.custom_schedule_nodes is not None and not np.all(np.isfinite(c.custom_schedule_nodes)):
            raise ValueError("custom schedule nodes must be finite")
        if c.backend not in ("boussinesq_mhd", "synthetic_demo"):
            raise ValueError("unknown backend")
        if (int(c.perturbation_mode) != c.perturbation_mode or int(c.perturbation_bandwidth) != c.perturbation_bandwidth
                or c.perturbation_mode < 1 or c.perturbation_bandwidth < 0):
            raise ValueError("invalid perturbation mode or bandwidth")
        # A nonzero initial perturbation must be representable without aliasing.
        highest = max(3*c.perturbation_mode, c.perturbation_bandwidth) if c.multimode_perturbation else c.perturbation_mode
        if c.base_perturbation_amplitude > 0 and 2*highest >= self.nx:
            raise ValueError("initial perturbation spectrum exceeds horizontal grid Nyquist limit")

    def reset_state(self) -> None:
        """Initialize a smooth perturbed interface at rest; no artificial pockets."""
        self._validate_config()
        self._state_signature = self._config_signature()
        self.current_time = 0.0
        self._preview_checkpoint = None
        rng = np.random.default_rng(self.config.seed)
        k0 = int(self.config.perturbation_mode)
        amp = float(self.config.base_perturbation_amplitude)
        x = self.grid_x[0, :]
        y0 = amp * np.cos(k0 * np.pi * x)
        if self.config.multimode_perturbation:
            y0 += (0.48 * amp * np.sin(2*k0*np.pi*x + 0.35)
                   + 0.32 * amp * np.cos(3*k0*np.pi*x - 0.6))
            for m in range(1, int(self.config.perturbation_bandwidth) + 1):
                phase = rng.uniform(0.0, 2.0*np.pi)
                weight = amp * 0.42 / (1.0 + 0.18*abs(m-2*k0))
                y0 += weight * rng.normal() * np.cos(m*np.pi*x + phase)
        self.rho = 0.5 * (1.0 + np.tanh(self.config.interface_sharpness * (self.grid_y - y0[None, :])))
        self.rho[0, :] = 0.0
        self.rho[-1, :] = 1.0
        self.omega = np.zeros_like(self.rho)
        self.psi_m = np.zeros_like(self.rho)
        self._solve_streamfunction_and_velocity()

    def _ddx_periodic(self, field: np.ndarray) -> np.ndarray:
        """Second-order centered difference with periodic x boundaries."""
        return (np.roll(field, -1, axis=1) - np.roll(field, 1, axis=1)) / (2*self.dx)

    def _ddy_bounded(self, field: np.ndarray) -> np.ndarray:
        """Second-order centered finite difference in y with one-sided boundary differences."""
        df = np.zeros_like(field)
        df[1:-1, :] = (field[2:, :] - field[:-2, :]) / (2.0 * self.dy)
        df[0, :] = (field[1, :] - field[0, :]) / self.dy
        df[-1, :] = (field[-1, :] - field[-2, :]) / self.dy
        return df

    def _solve_streamfunction_and_velocity(self) -> None:
        """
        Solve nabla^2 phi = -omega with periodic BCs in x and phi = 0 at y = +-1,
        then compute incompressible velocity u = d_y phi, v = -d_x phi.
        """
        self.phi.fill(0.0)
        if self.ny > 2:
            omega_int = self.omega[1:-1, :]
            # 1D FFT in x, 1D DST-I in y
            omega_hat_x = np.fft.rfft(omega_int, axis=1)
            omega_hat = sp_fft.dst(omega_hat_x, type=1, axis=0, norm="ortho")
            phi_hat = omega_hat * self.inv_k2_int
            phi_hat_x = sp_fft.idst(phi_hat, type=1, axis=0, norm="ortho")
            self.phi[1:-1, :] = np.fft.irfft(phi_hat_x, n=self.nx, axis=1)

        # Compute velocity from streamfunction
        self.u = self._ddy_bounded(self.phi)
        self.v = -self._ddx_periodic(self.phi)
        # Enforce no-penetration at top and bottom walls
        self.v[0, :] = 0.0
        self.v[-1, :] = 0.0

    def _laplacian(self, q: np.ndarray) -> np.ndarray:
        """Second differences; wall values of the returned array are zero."""
        out = np.zeros_like(q)
        out[1:-1] = ((np.roll(q[1:-1], -1, axis=1) - 2*q[1:-1]
                      + np.roll(q[1:-1], 1, axis=1))/self.dx**2
                     + (q[2:] - 2*q[1:-1] + q[:-2])/self.dy**2)
        return out

    @staticmethod
    def _minmod(a, b, c):
        """Monotonized-central slope limiter (arguments are cell differences)."""
        return np.where((a*b > 0) & (a*c > 0),
                        np.sign(a)*np.minimum(np.minimum(np.abs(a), np.abs(b)), np.abs(c)), 0.0)

    def _transport(self, q: np.ndarray, ux: np.ndarray, vy: np.ndarray) -> np.ndarray:
        """Conservative, limited upwind flux divergence on interior nodes.

        Face velocities are arithmetic averages of adjacent nodal velocities.
        Their discrete divergence vanishes because centered derivatives commute.
        Fixed wall nodes supply boundary values; wall scalar diffusion may exchange mass.
        """
        qright = np.roll(q, -1, axis=1)
        qleft = np.roll(q, 1, axis=1)
        sx = self._minmod(2*(q-qleft), 0.5*(qright-qleft), 2*(qright-q))
        sy = np.zeros_like(q)
        sy[1:-1] = self._minmod(2*(q[1:-1]-q[:-2]), 0.5*(q[2:]-q[:-2]), 2*(q[2:]-q[1:-1]))
        fx = ux * np.where(ux >= 0, q+0.5*sx, qright-0.5*np.roll(sx, -1, axis=1))
        fy = vy * np.where(vy >= 0, q[:-1]+0.5*sy[:-1], q[1:]-0.5*sy[1:])
        out = np.zeros_like(q)
        out[1:-1] = (-(fx[1:-1]-np.roll(fx[1:-1], 1, axis=1))/self.dx
                     -(fy[1:]-fy[:-1])/self.dy)
        return out

    def _rhs(self, state, b):
        """Dimensionless Boussinesq MHD RHS, B in reference Alfven-speed units.

        u=(phi_y,-phi_x), B=(b+psi_y,-psi_x), omega=-lap(phi), j=-lap(psi).
        D_t rho = kappa lap(rho); D_t omega = -2*A*g*rho_x + B.grad(j) + nu lap(omega);
        D_t psi = -b*v + eta lap(psi). External source maintains the uniform b(t).
        """
        self.rho, self.omega, self.psi_m = state
        self._solve_streamfunction_and_velocity()
        ux = 0.5*(self.u + np.roll(self.u, -1, axis=1))
        vy = 0.5*(self.v[1:] + self.v[:-1])
        nu = 1.0/self.config.reynolds_number
        eta = nu/self.config.magnetic_prandtl
        kappa = 1.0/self.config.peclet_number
        j = -self._laplacian(self.psi_m)
        bx = b + self._ddy_bounded(self.psi_m)
        by = -self._ddx_periodic(self.psi_m)
        drho = self._transport(self.rho, ux, vy) + kappa*self._laplacian(self.rho)
        domega = (self._transport(self.omega, ux, vy) + nu*self._laplacian(self.omega)
                  - 2*self.config.atwood_number*self.config.gravity*self._ddx_periodic(self.rho)
                  + bx*self._ddx_periodic(j) + by*self._ddy_bounded(j))
        dpsi = self._transport(self.psi_m, ux, vy) - b*self.v - eta*j
        for q in (drho, domega, dpsi):
            q[[0,-1], :] = 0.0
        return drho, domega, dpsi

    def _stable_dt(self, b_bound: float) -> float:
        """Conservative explicit step estimate using transport, Alfvén and diffusion rates."""
        bx = self._ddy_bounded(self.psi_m)
        by = -self._ddx_periodic(self.psi_m)
        rate = ((np.max(np.abs(self.u))+abs(b_bound)+np.max(np.abs(bx)))/self.dx
                + (np.max(np.abs(self.v))+np.max(np.abs(by)))/self.dy)
        nu = 1.0/self.config.reynolds_number
        diffusivity = max(nu, nu/self.config.magnetic_prandtl, 1.0/self.config.peclet_number)
        rate += 2*diffusivity*(self.dx**-2+self.dy**-2)
        return min(self.config.t_end/self.config.time_steps, self.config.cfl/max(rate, 1e-15))

    def _step_pde(self, dt: float, time_mid: float) -> None:
        """SSPRK3 for state, midpoint frozen B(t) (second order for smooth schedules)."""
        b = self.evaluate_b_field(time_mid)
        q0 = (self.rho, self.omega, self.psi_m)
        f0 = self._rhs(q0, b)
        q1 = tuple(q+dt*f for q,f in zip(q0,f0))
        f1 = self._rhs(q1, b)
        q2 = tuple(0.75*q+0.25*(r+dt*f) for q,r,f in zip(q0,q1,f1))
        f2 = self._rhs(q2, b)
        self.rho, self.omega, self.psi_m = tuple(q/3.0+(2.0/3.0)*(r+dt*f) for q,r,f in zip(q0,q2,f2))
        if not all(np.isfinite(q).all() for q in (self.rho,self.omega,self.psi_m)):
            raise FloatingPointError("nonfinite MHD state; refine timestep/grid")
        if self.rho.min() < -1e-12 or self.rho.max() > 1.0+1e-12:
            raise FloatingPointError("scalar bound violated; refine timestep/grid")
        # Remove floating-point roundoff only, never finite overshoot.
        np.clip(self.rho, 0.0, 1.0, out=self.rho)
        self.rho[0,:], self.rho[-1,:] = 0.0, 1.0
        self._solve_streamfunction_and_velocity()

    def _schedule_breaks(self):
        """Exact protocol knots, so no integrator step straddles a field jump."""
        fractions = {"static": (), "delayed": (0.4,), "pulse": (0.25,0.65),
                     "ramp_hold_decay": (0.3,0.7,1.0)}
        if self.config.b_field_schedule == "custom":
            nodes = self.config.custom_schedule_nodes
            f = np.linspace(0,1,len(nodes))[1:] if nodes is not None and len(nodes)>1 else ()
        else:
            f = fractions.get(self.config.b_field_schedule, ())
        return [self.config.t_end * float(t) for t in f]

    def _evolve_to(self, target_time: float) -> np.ndarray:
        target = float(target_time)
        if not np.isfinite(target) or target < 0:
            raise ValueError("target time must be finite and nonnegative")
        if self._state_signature != self._config_signature() or target < self.current_time-1e-13:
            self.reset_state()
        if abs(target-self.current_time) <= 1e-13:
            return self.rho.copy()
        # A diagnostic request inside a canonical step is a temporary preview.
        # Restore the preceding full state for the next request. This avoids
        # changing the integration trajectory just because a snapshot was saved.
        if self._preview_checkpoint is not None:
            self.current_time, self.rho, self.omega, self.psi_m = self._preview_checkpoint
            self._preview_checkpoint = None
            self._solve_streamfunction_and_velocity()
        nodes = self.config.custom_schedule_nodes
        b_bound = (max(abs(float(b)) for b in nodes) if self.config.b_field_schedule == "custom"
                   and nodes is not None and len(nodes)>0 else abs(self.config.b_field_strength))
        breaks = self._schedule_breaks()
        while self.current_time < target-1e-13:
            dt = self._stable_dt(b_bound)
            for knot in breaks:
                if knot > self.current_time+1e-13:
                    dt = min(dt, knot-self.current_time)
                    break
            remaining = target-self.current_time
            if remaining < dt:
                self._preview_checkpoint = (self.current_time, self.rho.copy(), self.omega.copy(), self.psi_m.copy())
                dt = remaining
            if dt <= 1e-14:
                raise FloatingPointError("timestep underflow")
            self._step_pde(dt, self.current_time+0.5*dt)
            self.current_time += dt
        return self.rho.copy()

    def generate_density_field(self, time_t: float) -> np.ndarray:
        """
        Evolve the 2D Boussinesq MHD system from t = 0 to time_t under the
        configured magnetic schedule B(t) and return the 2D density field rho(x, y, t).
        """
        if self.config.backend == "synthetic_demo":
            if self._demo_solver is None:
                self._demo_solver = SyntheticDemoSolver(self.config)
            return self._demo_solver.generate_density_field(time_t)
        return self._evolve_to(time_t)

    def run_simulation(
        self, save_times: Optional[Sequence[float]] = None
    ) -> Dict[float, np.ndarray]:
        """Run a full time-evolving simulation trajectory and return density snapshots."""
        if self.config.backend == "synthetic_demo":
            if self._demo_solver is None:
                self._demo_solver = SyntheticDemoSolver(self.config)
            return self._demo_solver.run_simulation(save_times=save_times)

        self.reset_state()
        if save_times is None:
            n_steps = max(int(self.config.time_steps), 1)
            times = np.linspace(
                self.config.t_end / n_steps,
                self.config.t_end,
                n_steps,
            )
        else:
            times = np.sort(np.asarray(save_times, dtype=np.float64))

        results: Dict[float, np.ndarray] = {}
        for t in times:
            results[float(t)] = self._evolve_to(float(t))
        return results

    def get_state_diagnostics(self) -> Dict[str, float]:
        """Return physical diagnostics of the current MHD state."""
        ke = float(0.5 * np.mean(self.u ** 2 + self.v ** 2))
        bx_pert = self._ddy_bounded(self.psi_m)
        by_pert = -self._ddx_periodic(self.psi_m)
        active_b = self.evaluate_b_field(self.current_time)
        me = float(0.5 * np.mean((active_b + bx_pert)**2 + by_pert**2))
        enstrophy = float(0.5 * np.mean(self.omega ** 2))

        # Since u = d_y phi and v = -d_x phi via exact commuting operators on interior,
        # verify divergence error from the streamfunction identity
        du_dx = self._ddx_periodic(self.u)
        dv_dy = self._ddy_bounded(self.v)
        # Analytical streamfunction satisfies d_x(d_y phi) + d_y(-d_x phi) == 0 identically
        commutator_div = du_dx + dv_dy
        max_div = float(np.max(np.abs(commutator_div[1:-1, :]))) if self.ny > 2 else 0.0

        return {
            "kinetic_energy": ke,
            "magnetic_energy": me,
            "enstrophy": enstrophy,
            "max_divergence": max_div,
            "max_magnetic_divergence": float(np.max(np.abs(self._ddx_periodic(bx_pert) + self._ddy_bounded(by_pert)))),
            "active_b_field": float(active_b),
        }


if __name__ == "__main__":
    cfg = MHDConfig(b_field_strength=0.75, b_field_schedule="ramp_hold_decay")
    solver = MHDSolver(cfg)
    data = solver.generate_density_field(time_t=0.8)
    print(
        f"Generated physical RT-MHD mixing field with shape {data.shape} "
        f"and density range [{data.min():.2f}, {data.max():.2f}]"
    )
