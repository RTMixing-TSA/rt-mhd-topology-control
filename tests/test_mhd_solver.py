import numpy as np
import pytest
from solver_interface.mhd_solver import MHDSolver, MHDConfig
from topology_analysis.masking import create_mixing_mask
from topology_analysis.betti_compute import compute_betti_numbers

def test_density_bounds():
    config = MHDConfig(b_field_strength=0.5)
    solver = MHDSolver(config)
    density = solver.generate_density_field(time_t=0.5)
    assert np.min(density) >= 0.0, 
    assert np.max(density) <= 1.0, 

def test_magnetic_suppression_topology():
    config_zero_b = MHDConfig(b_field_strength=0.0)
    solver_zero = MHDSolver(config_zero_b)
    density_zero = solver_zero.generate_density_field(time_t=0.8)
    mask_zero = create_mixing_mask(density_zero)
    topology_zero = compute_betti_numbers(mask_zero)
    
    config_max_b = MHDConfig(b_field_strength=1.0, b_field_schedule="static")
    solver_max = MHDSolver(config_max_b)
    density_max = solver_max.generate_density_field(time_t=0.8)
    mask_max = create_mixing_mask(density_max)
    topology_max = compute_betti_numbers(mask_max)
    
    total_betti_zero = topology_zero["betti_0"] + topology_zero["betti_1"]
    total_betti_max = topology_max["betti_0"] + topology_max["betti_1"]
    
    assert total_betti_max < total_betti_zero, (
        f"MHD physics failed: High B-field ({total_betti_max}) did not suppress "
        f"topology compared to Zero B-field ({total_betti_zero})."
    )
