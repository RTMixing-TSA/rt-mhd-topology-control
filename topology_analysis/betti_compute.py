from typing import Any, Dict, Sequence
import numpy as np
import pandas as pd
from scipy.ndimage import label

from topology_analysis.masking import create_mixing_mask


def compute_betti_numbers(binary_mask: np.ndarray, connectivity: int = 2) -> Dict[str, int]:
    """Compute exact 2D Betti numbers (beta_0, beta_1) and Euler characteristic (chi).

    Uses dual (8, 4) or (4, 8) digital topology via scipy.ndimage.label on a
    1-pixel zero-padded domain so boundary-touching indentations are never
    miscounted as enclosed cavities.

    Parameters
    ----------
    binary_mask : np.ndarray
        2D binary mask where foreground is > 0 and background is 0.
    connectivity : int, default 2
        Foreground connectivity: 2 for 8-connected foreground (with 4-connected
        background holes), or 1 for 4-connected foreground (with 8-connected
        background holes).

    Returns
    -------
    Dict[str, int]
        Dictionary with keys ``"betti_0"``, ``"betti_1"``, and ``"euler_characteristic"``.
    """
    mask = np.asarray(binary_mask)
    if mask.ndim != 2:
        raise ValueError(f"binary_mask must be a 2D array, got ndim={mask.ndim}")
    if connectivity not in (1, 2):
        raise ValueError(f"connectivity must be 1 (4-connected) or 2 (8-connected), got {connectivity}")

    fg_bool = mask > 0
    if not np.any(fg_bool):
        return {
            "betti_0": 0,
            "betti_1": 0,
            "euler_characteristic": 0,
        }

    struct_4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=int)
    struct_8 = np.ones((3, 3), dtype=int)

    if connectivity == 2:
        structure_fg = struct_8
        structure_bg = struct_4
    else:
        structure_fg = struct_4
        structure_bg = struct_8

    _, num_fg = label(fg_bool, structure=structure_fg)
    betti_0 = int(num_fg)

    # Pad with a 1-pixel border of 0s (background) so the unbounded exterior
    # forms a single connected background component containing (0, 0).
    padded_fg = np.pad(fg_bool, pad_width=1, mode="constant", constant_values=False)
    _, num_bg = label(~padded_fg, structure=structure_bg)
    betti_1 = max(0, int(num_bg) - 1)
    chi = int(betti_0 - betti_1)

    return {
        "betti_0": betti_0,
        "betti_1": betti_1,
        "euler_characteristic": chi,
    }


def compute_filtration_curve(
    density_field: np.ndarray,
    num_levels: int = 15,
    connectivity: int = 2,
) -> Dict[str, Any]:
    """Compute superlevel filtration topology of the mixing intensity field m = 4*rho*(1 - rho).

    Parameters
    ----------
    density_field : np.ndarray
        2D density field with values in [0, 1].
    num_levels : int, default 15
        Number of filtration thresholds across [0.05, 0.95].
    connectivity : int, default 2
        Foreground connectivity passed to ``compute_betti_numbers``.

    Returns
    -------
    Dict[str, Any]
        Filtration summary containing threshold levels, Betti curves,
        integrated Betti numbers, maxima, and normalized persistence entropy.
    """
    arr = np.asarray(density_field, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"density_field must be a 2D array, got ndim={arr.ndim}")
    if num_levels < 2:
        raise ValueError(f"num_levels must be >= 2, got {num_levels}")

    rho_clipped = np.clip(arr, 0.0, 1.0)
    mixing_intensity = 4.0 * rho_clipped * (1.0 - rho_clipped)

    thresholds = np.linspace(0.05, 0.95, int(num_levels))
    b0_curve = []
    b1_curve = []

    for tau in thresholds:
        level_mask = (mixing_intensity >= float(tau)).astype(int)
        topo = compute_betti_numbers(level_mask, connectivity=connectivity)
        b0_curve.append(int(topo["betti_0"]))
        b1_curve.append(int(topo["betti_1"]))

    b0_arr = np.asarray(b0_curve, dtype=float)
    b1_arr = np.asarray(b1_curve, dtype=float)

    integrated_b0 = float(np.trapezoid(b0_arr, thresholds))
    integrated_b1 = float(np.trapezoid(b1_arr, thresholds))

    total_activity = b0_arr + b1_arr
    activity_sum = float(np.sum(total_activity))
    if activity_sum > 0.0:
        probs = total_activity / activity_sum
        nonzero = probs[probs > 0.0]
        persistence_entropy = float(-np.sum(nonzero * np.log(nonzero)))
    else:
        persistence_entropy = 0.0

    return {
        "thresholds": [float(t) for t in thresholds],
        "betti_0_curve": b0_curve,
        "betti_1_curve": b1_curve,
        "integrated_betti_0": integrated_b0,
        "integrated_betti_1": integrated_b1,
        "max_betti_0": int(np.max(b0_curve)) if b0_curve else 0,
        "max_betti_1": int(np.max(b1_curve)) if b1_curve else 0,
        "persistence_entropy": persistence_entropy,
    }


def threshold_sensitivity_analysis(
    density_field: np.ndarray,
    low_thresholds: Sequence[float] = (0.05, 0.1, 0.15, 0.2),
    high_thresholds: Sequence[float] = (0.8, 0.85, 0.9, 0.95),
) -> pd.DataFrame:
    """Evaluate Betti number sensitivity across pairs of lower and upper density thresholds."""
    arr = np.asarray(density_field, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"density_field must be a 2D array, got ndim={arr.ndim}")

    records = []
    for t_low in low_thresholds:
        for t_high in high_thresholds:
            if t_low >= t_high:
                continue
            mask = create_mixing_mask(arr, threshold_low=float(t_low), threshold_high=float(t_high))
            topo = compute_betti_numbers(mask)
            records.append(
                {
                    "threshold_low": float(t_low),
                    "threshold_high": float(t_high),
                    "betti_0": int(topo["betti_0"]),
                    "betti_1": int(topo["betti_1"]),
                    "euler_characteristic": int(topo["euler_characteristic"]),
                    "mask_area_fraction": float(np.mean(mask)),
                }
            )

    return pd.DataFrame(
        records,
        columns=[
            "threshold_low",
            "threshold_high",
            "betti_0",
            "betti_1",
            "euler_characteristic",
            "mask_area_fraction",
        ],
    )


if __name__ == "__main__":
    test_field = np.random.default_rng(42).uniform(0, 1, (100, 100))
    mask = create_mixing_mask(test_field)
    topology = compute_betti_numbers(mask)
    print(f"Topology Results: B0 (Plumes)={topology['betti_0']}, B1 (Pockets)={topology['betti_1']}")
