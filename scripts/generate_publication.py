"""
Reproducible publication dataset generation script.

Generates:
1. manuscript/massive_topology_results.csv (60-run parameter sweep across A, schedule, B_max)
2. manuscript/optimization_results.csv (closed-loop differential evolution history)
3. manuscript/schedule_comparison.csv (baseline vs optimized schedule comparison)
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Sequence, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import pandas as pd

from optimization.schedule_optimizer import TopologyOptimizer
from solver_interface.mhd_solver import MHDConfig, MHDSolver
from topology_analysis.betti_compute import compute_betti_numbers, compute_filtration_curve
from topology_analysis.masking import create_mixing_mask
from topology_analysis.mixing_metrics import compute_mixing_metrics


def generate_parameter_sweep_dataset(
    resolution: Tuple[int, int] = (128, 128),
    seed: int = 42,
    target_time: float = 0.9,
    atwood_numbers: Sequence[float] = (0.1, 0.25, 0.5),
    protocols: Sequence[str] = ("static", "delayed", "pulse", "ramp_hold_decay"),
    b_max_values: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
    save_csv: bool = True,
) -> pd.DataFrame:
    """
    Execute the 60-run parameter sweep across Atwood numbers, magnetic schedules,
    and magnetic field strengths using the physical 2D Boussinesq MHD solver.
    """
    manuscript_dir = os.path.join(PROJECT_ROOT, "manuscript")
    os.makedirs(manuscript_dir, exist_ok=True)

    records = []
    t_grid = np.linspace(0.0, float(target_time), 101)

    for a in atwood_numbers:
        for protocol in protocols:
            for b_max in b_max_values:
                config = MHDConfig(
                    resolution=resolution,
                    atwood_number=float(a),
                    b_field_strength=float(b_max),
                    b_field_schedule=str(protocol),
                    seed=int(seed),
                )
                solver = MHDSolver(config)
                density = solver.generate_density_field(time_t=float(target_time))

                mask = create_mixing_mask(density)
                topo = compute_betti_numbers(mask, periodic_x=True)
                filt = compute_filtration_curve(density, num_levels=11, periodic_x=True)
                mix = compute_mixing_metrics(density, periodic_x=True)

                b_vals = np.array([solver.evaluate_b_field(float(t)) for t in t_grid], dtype=np.float64)
                mag_energy = float(np.trapezoid(b_vals ** 2, t_grid))

                records.append(
                    {
                        "atwood": float(a),
                        "protocol": str(protocol),
                        "b_max": float(b_max),
                        "betti_0": int(topo["betti_0"]),
                        "betti_1": int(topo["betti_1"]),
                        "euler_characteristic": int(topo["euler_characteristic"]),
                        "integrated_betti_0": float(np.round(filt["integrated_betti_0"], 4)),
                        "integrated_betti_1": float(np.round(filt["integrated_betti_1"], 4)),
                        "mixing_width": float(np.round(mix["mixing_width"], 4)),
                        "mixedness_theta": float(np.round(mix["mixedness_theta"], 4)),
                        "interface_length": float(np.round(mix["interface_length"], 4)),
                        "magnetic_energy": float(np.round(mag_energy, 5)),
                    }
                )

    columns = [
        "atwood",
        "protocol",
        "b_max",
        "betti_0",
        "betti_1",
        "euler_characteristic",
        "integrated_betti_0",
        "integrated_betti_1",
        "mixing_width",
        "mixedness_theta",
        "interface_length",
        "magnetic_energy",
    ]
    df = pd.DataFrame(records, columns=columns)

    if save_csv:
        csv_path = os.path.join(manuscript_dir, "massive_topology_results.csv")
        df.to_csv(csv_path, index=False)

    return df


def run_reproducible_pipeline() -> Dict[str, pd.DataFrame]:
    """
    Run the complete reproducible benchmark and optimization pipeline, saving
    all tabular artifacts into manuscript/.
    """
    manuscript_dir = os.path.join(PROJECT_ROOT, "manuscript")
    figures_dir = os.path.join(PROJECT_ROOT, "figures")
    os.makedirs(manuscript_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)

    print("1. Running 60-combination parameter sweep benchmark...")
    sweep_df = generate_parameter_sweep_dataset(resolution=(128, 128), seed=42)
    sweep_path = os.path.join(manuscript_dir, "massive_topology_results.csv")
    print(f"   Saved {len(sweep_df)} parameter sweep rows to {sweep_path}")

    print("2. Running deterministic differential evolution schedule optimization...")
    optimizer = TopologyOptimizer(
        atwood_number=0.5,
        time_steps=16,
        resolution=(96, 96),
        seed=42,
    )
    history_df = optimizer.run_optimization(
        num_nodes=5,
        maxiter=6,
        popsize=4,
        seed=42,
    )
    opt_path = os.path.join(manuscript_dir, "optimization_results.csv")
    history_df.to_csv(opt_path, index=False)
    print(f"   Saved {len(history_df)} candidate evaluations to {opt_path}")

    print("3. Running canonical baseline vs optimized schedule comparison...")
    comparison_df = optimizer.compare_baseline_schedules(b_max=0.75)
    comp_path = os.path.join(manuscript_dir, "schedule_comparison.csv")
    comparison_df.to_csv(comp_path, index=False)
    print(f"   Saved {len(comparison_df)} comparison rows to {comp_path}")

    return {
        "parameter_sweep": sweep_df,
        "optimization_history": history_df,
        "schedule_comparison": comparison_df,
    }


if __name__ == "__main__":
    run_reproducible_pipeline()
