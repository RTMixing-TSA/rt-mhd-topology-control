import numpy as np
from skimage.filters import threshold_otsu

def generate_binary_mask(rho, method="otsu", threshold_val=0.5):
    if method == "otsu":
        thresh = threshold_otsu(rho)
        return (rho > thresh).astype(int)
    elif method == "fixed":
        return (rho > threshold_val).astype(int)
    elif method == "mixed_fraction":
        rho_min = np.min(rho)
        rho_max = np.max(rho)
        c = (rho - rho_min) / (rho_max - rho_min + 1e-10)
        return ((c > 0.1) & (c < 0.9)).astype(int)
    return np.zeros_like(rho, dtype=int)