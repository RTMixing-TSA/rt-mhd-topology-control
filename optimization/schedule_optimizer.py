import numpy as np
from scipy.optimize import differential_evolution
import pandas as pd
from typing import List, Dict
from solver_interface.mhd_solver import MHDSolver, MHDConfig
from topology_analysis.masking import create_mixing_mask
from topology_analysis.betti_compute import compute_betti_numbers

class TopologyOptimizer:
    def __init__(self, atwood_number: float = 0.5, time_steps: int = 20):
        self.atwood_number = atwood_number
        self.time_steps = time_steps
        self.evaluation_history = []

    def objective_function(self, b_schedule_nodes: np.ndarray) -> float:
        config = MHDConfig(
            atwood_number=self.atwood_number,
            b_field_strength=np.mean(b_schedule_nodes),
            b_field_schedule="custom",
            time_steps=self.time_steps
        )
        solver = MHDSolver(config)
        
        total_betti = 0
        times = np.linspace(0.1, 1.0, self.time_steps)
        for idx, t in enumerate(times):
            current_b = np.interp(t, np.linspace(0.1, 1.0, len(b_schedule_nodes)), b_schedule_nodes)
            solver.config.b_field_strength = current_b
            
            density_field = solver.generate_density_field(t)
            mask = create_mixing_mask(density_field)
            topology = compute_betti_numbers(mask)
            total_betti += (topology["betti_0"] + topology["betti_1"])

        total_energy = np.trapezoid(b_schedule_nodes ** 2)
        cost = total_betti + (10.0 * total_energy)

        self.evaluation_history.append({
            "b_schedule": tuple(np.round(b_schedule_nodes, 3)),
            "total_betti": total_betti,
            "energy_used": total_energy,
            "cost": cost
        })
        
        return cost

    def run_optimization(self, num_nodes: int = 5) -> pd.DataFrame:
        bounds = [(0.0, 1.0) for _ in range(num_nodes)]
        
        print("Running B-field optimization:")
        result = differential_evolution(
            self.objective_function,
            bounds=bounds,
            strategy='best1bin',
            maxiter=50,
            popsize=10,
            tol=0.01,
            disp=True
        )
        
        print(f"Optimal Schedule Found: {result.x}")
        return pd.DataFrame(self.evaluation_history)
