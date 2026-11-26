from typing import Optional
import numpy as np
from scipy.ndimage import label


def create_mixing_mask(
    density_field: np.ndarray,
    threshold_low: float = 0.1,
    threshold_high: float = 0.9,
    min_component_pixels: int = 1,
) -> np.ndarray:
    """Create a binary mixing-zone mask from a 2D dimensionless density field.

    Parameters
    ----------
    density_field : np.ndarray
        2D density/concentration array with values in [0, 1].
    threshold_low : float, default 0.1
        Lower threshold defining mixed fluid.
    threshold_high : float, default 0.9
        Upper threshold defining mixed fluid.
    min_component_pixels : int, default 1
        Minimum 8-connected component area (in pixels) to retain; smaller
        isolated components are filtered out as sub-grid noise.

    Returns
    -------
    np.ndarray
        Integer binary mask (0s and 1s) of the same shape as `density_field`.
    """
    arr = np.asarray(density_field, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"density_field must be a 2D array, got ndim={arr.ndim}")
    if not (0.0 <= threshold_low < threshold_high <= 1.0):
        raise ValueError(
            f"Thresholds must satisfy 0.0 <= threshold_low < threshold_high <= 1.0, "
            f"got threshold_low={threshold_low}, threshold_high={threshold_high}"
        )

    active_zone = (arr >= threshold_low) & (arr <= threshold_high)

    if min_component_pixels > 1 and np.any(active_zone):
        structure = np.ones((3, 3), dtype=int)
        labeled, num_features = label(active_zone, structure=structure)
        if num_features > 0:
            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            keep_labels = counts >= int(min_component_pixels)
            active_zone = keep_labels[labeled]

    return active_zone.astype(int)


def create_plume_mask(
    density_field: np.ndarray,
    y_coords: Optional[np.ndarray] = None,
    threshold: float = 0.5,
) -> np.ndarray:
    """Create a binary mask identifying penetrating heavy spikes and rising light bubbles.

    Heavy fluid spikes penetrating into the lower half (y < 0) satisfy rho >= threshold,
    while light fluid bubbles rising into the upper half (y > 0) satisfy rho <= 1 - threshold.
    """
    arr = np.asarray(density_field, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"density_field must be a 2D array, got ndim={arr.ndim}")
    if not (0.0 < threshold < 1.0):
        raise ValueError(f"threshold must lie in (0, 1), got {threshold}")

    ny, _ = arr.shape
    if y_coords is None:
        y = np.linspace(-1.0, 1.0, ny)
    else:
        y = np.asarray(y_coords, dtype=float)
        if y.ndim == 2:
            y = y[:, 0]
        if y.shape[0] != ny:
            raise ValueError(f"y_coords length {y.shape[0]} does not match ny={ny}")

    y_col = y[:, np.newaxis]
    heavy_spikes = (y_col < 0.0) & (arr >= threshold)
    light_bubbles = (y_col > 0.0) & (arr <= (1.0 - threshold))
    return (heavy_spikes | light_bubbles).astype(int)
