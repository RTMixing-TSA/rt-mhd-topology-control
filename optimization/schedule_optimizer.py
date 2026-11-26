"""
Deterministic stateful magnetic schedule optimization and baseline comparison for
2D Rayleigh-Taylor MHD topology control.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution

from solver_interface.mhd_solver import MHDConfig, MHDSolver, evaluate_schedule
from topology_analysis.betti_compute import compute_betti_numbers
from topology_analysis.masking import create_mixing_mask
from topology_analysis.mixing_metrics import compute_mixing_metrics


class TopologyOptimizer:
    """
    Deterministic multi-objective optimizer for time-dependent horizontal magnetic
    field schedules B(t) in 2D Rayleigh-Taylor MHD flows.

    Evaluates candidate schedules across a single continuous PDE trajectory and
    minimizes a composite objective combining:
      1. Cumulative mixed-region Betti count: sum_{k} (beta_0(t_k) + beta_1(t_k))
      2. Final interface wrinkling length penalty
      3. Physical magnetic actuation energy E_B = int_0^T B(t)^2 dt
    """

    def __init__(
        self,
        atwood_number: float = 0.5,
        time_steps: int = 20,
        resolution: Tuple[int, int] = (96, 96),
        seed: int = 42,
        t_end: float = 1.0,
        energy_weight: float = 4.5,
        mixing_weight: float = 1.0,
        magnetic_prandtl: float = 1.0,
    ):
        self.atwood_number = float(atwood_number)
        self.time_steps = int(time_steps)
        self.resolution = (int(resolution[0]), int(resolution[1]))
        self.seed = int(seed)
        self.t_end = float(t_end)
        self.energy_weight = float(energy_weight)
        self.mixing_weight = float(mixing_weight)
        self.magnetic_prandtl = float(magnetic_prandtl)

        self.evaluation_history: List[Dict[str, Any]] = []
        self.best_schedule_nodes: Optional[np.ndarray] = None

    def compute_magnetic_energy(
        self,
        b_schedule_nodes: Sequence[float],
        num_quadrature: int = 201,
    ) -> float:
        """
        Integrate physical magnetic actuation energy E_B = int_0^T B(t)^2 dt
        over the physical time interval [0, t_end] using trapezoidal quadrature.
        """
        nodes_tuple = tuple(float(np.clip(v, 0.0, 2.0)) for v in b_schedule_nodes)
        if len(nodes_tuple) == 0:
            return 0.0

        b_max = float(np.max(nodes_tuple))
        t_grid = np.linspace(0.0, self.t_end, max(int(num_quadrature), 2))
        b_vals = np.array(
            [
                evaluate_schedule(
                    time_t=float(t),
                    b_max=b_max,
                    schedule="custom",
                    t_end=self.t_end,
                    custom_nodes=nodes_tuple,
                )
                for t in t_grid
            ],
            dtype=np.float64,
        )
        return float(np.trapezoid(b_vals ** 2, t_grid))

    def evaluate_schedule(
        self,
        b_schedule_nodes: Sequence[float],
        schedule_name: str = "custom",
        record_history: bool = True,
    ) -> Dict[str, Any]:
        """
        Evolve a single continuous 2D Boussinesq MHD trajectory under the specified
        magnetic schedule and compute cumulative topological and mixing diagnostics.
        """
        nodes_tuple = tuple(float(np.clip(x, 0.0, 2.0)) for x in b_schedule_nodes)
        b_max = float(np.max(nodes_tuple)) if len(nodes_tuple) > 0 else 0.0

        if schedule_name == "no_field":
            solver_schedule = "static"
            b_max = 0.0
            custom_nodes = None
        elif schedule_name == "custom":
            solver_schedule = "custom"
            custom_nodes = nodes_tuple
        else:
            solver_schedule = schedule_name
            custom_nodes = None

        config = MHDConfig(
            resolution=self.resolution,
            atwood_number=self.atwood_number,
            b_field_strength=b_max,
            b_field_schedule=solver_schedule,
            time_steps=max(self.time_steps, 40),
            t_end=self.t_end,
            magnetic_prandtl=self.magnetic_prandtl,
            seed=self.seed,
            custom_schedule_nodes=custom_nodes,
        )
        solver = MHDSolver(config)

        sample_times = np.linspace(0.1 * self.t_end, self.t_end, self.time_steps)
        snapshots = solver.run_simulation(save_times=sample_times)

        total_betti = 0
        for t in sample_times:
            density_field = snapshots[float(t)]
            mask = create_mixing_mask(density_field)
            topo = compute_betti_numbers(mask, periodic_x=True)
            total_betti += int(topo["betti_0"] + topo["betti_1"])

        final_density = snapshots[float(sample_times[-1])]
        final_topo = compute_betti_numbers(create_mixing_mask(final_density), periodic_x=True)
        final_mix = compute_mixing_metrics(final_density, periodic_x=True)

        if solver_schedule == "custom":
            total_energy = self.compute_magnetic_energy(nodes_tuple)
            sampled_nodes = nodes_tuple
        else:
            t_grid = np.linspace(0.0, self.t_end, 201)
            b_vals = np.array([solver.evaluate_b_field(float(t)) for t in t_grid], dtype=np.float64)
            total_energy = float(np.trapezoid(b_vals ** 2, t_grid))
            node_times = np.linspace(0.0, self.t_end, max(len(nodes_tuple), 5))
            sampled_nodes = tuple(float(solver.evaluate_b_field(float(t))) for t in node_times)

        mean_betti = float(total_betti) / max(len(sample_times), 1)
        cost = float(
            total_betti
            + self.mixing_weight * self.time_steps * final_mix["interface_length"]
            + self.energy_weight * self.time_steps * total_energy
        )

        record: Dict[str, Any] = {
            "schedule_name": schedule_name,
            "b_schedule": tuple(float(np.round(v, 4)) for v in sampled_nodes),
            "total_betti": int(total_betti),
            "mean_betti": float(np.round(mean_betti, 4)),
            "final_betti_0": int(final_topo["betti_0"]),
            "final_betti_1": int(final_topo["betti_1"]),
            "final_euler_characteristic": int(final_topo["euler_characteristic"]),
            "final_mixing_width": float(np.round(final_mix["mixing_width"], 4)),
            "final_mixedness_theta": float(np.round(final_mix["mixedness_theta"], 4)),
            "final_interface_length": float(np.round(final_mix["interface_length"], 4)),
            "energy_used": float(np.round(total_energy, 5)),
            "cost": float(np.round(cost, 4)),
        }

        if record_history:
            self.evaluation_history.append(record)

        return record

    def objective_function(self, b_schedule_nodes: np.ndarray) -> float:
        """Objective callback for scipy.optimize.differential_evolution."""
        record = self.evaluate_schedule(
            b_schedule_nodes=b_schedule_nodes,
            schedule_name="custom",
            record_history=True,
        )
        return float(record["cost"])

    def run_optimization(
        self,
        num_nodes: int = 5,
        maxiter: int = 8,
        popsize: int = 4,
        seed: int = 42,
        polish: bool = False,
    ) -> pd.DataFrame:
        """
        Run deterministic differential evolution to discover an energy-efficient
        magnetic schedule B(t) that suppresses topological fragmentation.
        """
        self.evaluation_history = []
        bounds = [(0.0, 1.0) for _ in range(int(num_nodes))]

        result = differential_evolution(
            self.objective_function,
            bounds=bounds,
            strategy="best1bin",
            maxiter=int(maxiter),
            popsize=int(popsize),
            tol=0.02,
            seed=int(seed),
            polish=bool(polish),
            disp=False,
        )

        self.best_schedule_nodes = np.asarray(result.x, dtype=np.float64)
        df = pd.DataFrame(self.evaluation_history)
        if not df.empty:
            df = df.sort_values(by="cost", ascending=True).reset_index(drop=True)
        return df

    def compare_baseline_schedules(
        self,
        b_max: float = 0.75,
        optimized_nodes: Optional[Sequence[float]] = None,
    ) -> pd.DataFrame:
        """
        Compare canonical magnetic actuation protocols (no_field, static, delayed,
        pulse, ramp_hold_decay) against an optimized custom schedule under matched
        initial seeds and physical parameters.
        """
        if optimized_nodes is not None:
            opt_tuple = tuple(float(v) for v in optimized_nodes)
        elif self.best_schedule_nodes is not None:
            opt_tuple = tuple(float(v) for v in self.best_schedule_nodes)
        else:
            opt_tuple = (
                0.20 * float(b_max),
                0.85 * float(b_max),
                1.00 * float(b_max),
                0.80 * float(b_max),
                0.60 * float(b_max),
            )

        records: List[Dict[str, Any]] = []
        baseline_specs = [
            ("no_field", (0.0,) * 5),
            ("static", (float(b_max),) * 5),
            ("delayed", (float(b_max),) * 5),
            ("pulse", (float(b_max),) * 5),
            ("ramp_hold_decay", (float(b_max),) * 5),
        ]

        for name, nodes in baseline_specs:
            rec = self.evaluate_schedule(
                b_schedule_nodes=nodes,
                schedule_name=name,
                record_history=False,
            )
            records.append(rec)

        opt_rec = self.evaluate_schedule(
            b_schedule_nodes=opt_tuple,
            schedule_name="custom",
            record_history=False,
        )
        opt_rec["schedule_name"] = "optimized"
        records.append(opt_rec)

        df = pd.DataFrame(records)
        return df.sort_values(by="cost", ascending=True).reset_index(drop=True)


if __name__ == "__main__":
    opt = TopologyOptimizer(atwood_number=0.5, time_steps=20, resolution=(96, 96))
    comparison = opt.compare_baseline_schedules(b_max=0.75)
    print(comparison[["schedule_name", "total_betti", "final_interface_length", "energy_used", "cost"]])
