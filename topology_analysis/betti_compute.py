from typing import Any, Dict, Sequence
import numpy as np
import pandas as pd
from topology_analysis.digital import component_labels, digital_euler

from topology_analysis.masking import create_mixing_mask


def compute_betti_numbers(binary_mask: np.ndarray, connectivity: int = 2, *,
                          periodic_x: bool = False) -> Dict[str, int]:
    """Digital Betti numbers on a rectangle or x-periodic cylinder.

    Foreground >0, dual 8/4 or 4/8 adjacency. On a cylinder beta_1 counts
    independent cycles INCLUDING noncontractible circumferential cycles.
    A horizontal band has (1, 1), not (1, 0). Neither domain supports H2.
    Planar default preserves the generic image API; solver callers opt in.
    """
    mask = np.asarray(binary_mask)
    if mask.ndim != 2 or not all(mask.shape) or not np.all(np.isfinite(mask)):
        raise ValueError('binary_mask must be a finite nonempty 2D array')
    fg = mask > 0
    _, b0 = component_labels(fg, connectivity, periodic_x=periodic_x)
    chi = digital_euler(fg, connectivity, periodic_x=periodic_x)
    b1 = b0 - chi
    if b1 < 0:
        raise ArithmeticError('negative first Betti number')
    return {"betti_0": b0, "betti_1": b1, "euler_characteristic": chi}


def compute_filtration_curve(
    density_field: np.ndarray,
    num_levels: int = 15,
    connectivity: int = 2,
    *, periodic_x: bool = False,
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
        integrated Betti numbers, maxima, and Shannon entropy of sampled Betti activity.
        This is not persistence entropy or feature birth/death tracking.
    """
    arr = np.asarray(density_field, dtype=float)
    if arr.ndim != 2 or not all(arr.shape) or not np.all(np.isfinite(arr)):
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
        topo = compute_betti_numbers(level_mask, connectivity=connectivity, periodic_x=periodic_x)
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
        betti_activity_entropy = float(-np.sum(nonzero * np.log(nonzero)))
    else:
        betti_activity_entropy = 0.0

    return {
        "thresholds": [float(t) for t in thresholds],
        "betti_0_curve": b0_curve,
        "betti_1_curve": b1_curve,
        "integrated_betti_0": integrated_b0,
        "integrated_betti_1": integrated_b1,
        "max_betti_0": int(np.max(b0_curve)) if b0_curve else 0,
        "max_betti_1": int(np.max(b1_curve)) if b1_curve else 0,
        "betti_activity_entropy": betti_activity_entropy,
    }


def threshold_sensitivity_analysis(
    density_field: np.ndarray,
    low_thresholds: Sequence[float] = (0.05, 0.1, 0.15, 0.2),
    high_thresholds: Sequence[float] = (0.8, 0.85, 0.9, 0.95),
    *, periodic_x: bool = False, connectivity: int = 2,
) -> pd.DataFrame:
    """Evaluate Betti sensitivity across threshold pairs; mask_area_fraction is sample fraction, not nodal area quadrature."""
    arr = np.asarray(density_field, dtype=float)
    if arr.ndim != 2 or not all(arr.shape) or not np.all(np.isfinite(arr)):
        raise ValueError(f"density_field must be a 2D array, got ndim={arr.ndim}")

    records = []
    for t_low in low_thresholds:
        for t_high in high_thresholds:
            if t_low >= t_high:
                continue
            mask = create_mixing_mask(arr, threshold_low=float(t_low), threshold_high=float(t_high))
            topo = compute_betti_numbers(mask, connectivity, periodic_x=periodic_x)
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
    print(f"Topology Results: B0 (Components)={topology['betti_0']}, B1 (Cycles)={topology['betti_1']}")
