from typing import Optional
import numpy as np
from topology_analysis.digital import component_labels


def create_mixing_mask(
    density_field: np.ndarray,
    threshold_low: float = 0.1,
    threshold_high: float = 0.9,
    min_component_pixels: int = 1,
    *, periodic_x: bool = False, connectivity: int = 2,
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
        Minimum component area (8-connected by default) (in pixels) to retain; smaller
        isolated components are filtered out as sub-grid noise.
    periodic_x : bool
        Merge labels across the x seam before filtering.
    connectivity : int
        1 for 4-neighbor and 2 for 8-neighbor foreground adjacency.

    Returns
    -------
    np.ndarray
        Integer binary mask (0s and 1s) of the same shape as `density_field`.
    """
    arr = np.asarray(density_field, dtype=float)
    if arr.ndim != 2 or not all(arr.shape) or not np.all(np.isfinite(arr)):
        raise ValueError(f"density_field must be a 2D array, got ndim={arr.ndim}")
    if not (0.0 <= threshold_low < threshold_high <= 1.0):
        raise ValueError(
            f"Thresholds must satisfy 0.0 <= threshold_low < threshold_high <= 1.0, "
            f"got threshold_low={threshold_low}, threshold_high={threshold_high}"
        )

    if connectivity not in (1, 2):
        raise ValueError('connectivity must be 1 or 2')
    if not isinstance(min_component_pixels, (int, np.integer)) or min_component_pixels < 1:
        raise ValueError('min_component_pixels must be a positive integer')
    active_zone = (arr >= threshold_low) & (arr <= threshold_high)

    if min_component_pixels > 1 and np.any(active_zone):
        labeled, num_features = component_labels(active_zone, connectivity, periodic_x=periodic_x)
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
    Exactly 0.5 is neither phase; this is a penetration mask, not a plume count.
    """
    arr = np.asarray(density_field, dtype=float)
    if arr.ndim != 2 or not all(arr.shape) or not np.all(np.isfinite(arr)):
        raise ValueError(f"density_field must be a 2D array, got ndim={arr.ndim}")
    if not (0.5 <= threshold <= 1.0):
        raise ValueError(f"threshold must lie in [0.5, 1], got {threshold}")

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
    heavy_spikes = (y_col < 0.0) & (arr >= threshold) & (arr > 0.5)
    light_bubbles = (y_col > 0.0) & (arr <= (1.0 - threshold)) & (arr < 0.5)
    return (heavy_spikes | light_bubbles).astype(int)
