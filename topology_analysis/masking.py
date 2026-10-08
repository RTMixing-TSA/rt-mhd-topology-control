import numpy as np

def create_mixing_mask(density_field: np.ndarray, 
                       threshold_low: float = 0.1, 
                       threshold_high: float = 0.9) -> np.ndarray:
    active_zone = np.logical_and(
        density_field >= threshold_low, 
        density_field <= threshold_high
    )
    return active_zone.astype(int)
