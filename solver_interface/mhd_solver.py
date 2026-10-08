import numpy as np
import scipy.ndimage as ndimage
from dataclasses import dataclass
from typing import Tuple, Dict

@dataclass
class MHDConfig:
    resolution: Tuple[int, int] = (512, 512)
    atwood_number: float = 0.5
    b_field_strength: float = 0.0  # magnetic field magnitude
    b_field_schedule: str = "static" # static delayed pulse ramp_hold_decay
    time_steps: int = 100
    base_perturbation_amplitude: float = 0.05
    perturbation_mode: int = 3
    magnetic_prandtl: float = 1.0

class MHDSolver:
    def __init__(self, config: MHDConfig):
        self.config = config
        self.grid_x, self.grid_y = self._initialize_grid()

    def _initialize_grid(self) -> Tuple[np.ndarray, np.ndarray]:
        nx, ny = self.config.resolution
        x = np.linspace(-1, 1, nx)
        y = np.linspace(-1, 1, ny)
        return np.meshgrid(x, y)

    def _apply_magnetic_suppression(self, base_noise: np.ndarray, current_time: float) -> np.ndarray:
        active_b = self.config.b_field_strength
        if self.config.b_field_schedule == "delayed" and current_time < 0.5:
            active_b = 0.0
        elif self.config.b_field_schedule == "pulse" and (current_time < 0.3 or current_time > 0.7):
            active_b = 0.0
        
        smoothing_sigma = active_b * 5.0 * self.config.magnetic_prandtl
        if smoothing_sigma > 0:
            return ndimage.gaussian_filter(base_noise, sigma=smoothing_sigma)
        return base_noise

    def generate_density_field(self, time_t: float) -> np.ndarray:
        k = self.config.perturbation_mode
        macro_interface = (
            np.sin(k * np.pi * self.grid_x) * 0.3 + 
            np.sin((k * 2.5) * np.pi * self.grid_x + 0.5) * 0.1
        ) * time_t * self.config.atwood_number
        
        raw_turbulence = np.random.normal(0, 0.1, size=self.config.resolution)
        raw_turbulence = ndimage.gaussian_filter(raw_turbulence, sigma=1.5) * (time_t ** 2) * 5.0
        
        controlled_turbulence = self._apply_magnetic_suppression(raw_turbulence, time_t)
        interface_displacement = macro_interface + controlled_turbulence
        
        sharpness = 25.0 
        return 0.5 * (1 - np.tanh(sharpness * (self.grid_y - interface_displacement)))

    def run_simulation(self) -> Dict[float, np.ndarray]:
        results = {}
        times = np.linspace(0.1, 1.0, self.config.time_steps)
        for t in times:
            results[t] = self.generate_density_field(t)
        return results

if __name__ == "__main__":
    config = MHDConfig(b_field_strength=0.75, b_field_schedule="ramp_hold_decay")
    solver = MHDSolver(config)
    data = solver.generate_density_field(time_t=0.8)
    print(f"Generated RT mixing field with shape {data.shape} and max density {data.max():.2f}")