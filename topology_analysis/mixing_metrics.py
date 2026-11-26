from typing import Dict, Optional
import numpy as np

from topology_analysis.masking import create_mixing_mask, create_plume_mask


def compute_mixing_metrics(
    density_field: np.ndarray,
    y_coords: Optional[np.ndarray] = None,
    threshold_low: float = 0.1,
    threshold_high: float = 0.9,
    domain_width: float = 2.0,
) -> Dict[str, float]:
    """Compute physical Rayleigh-Taylor mixing metrics from a 2D density field.

    Parameters
    ----------
    density_field : np.ndarray
        2D density field in [0, 1] with shape ``(ny, nx)``.
    y_coords : Optional[np.ndarray], default None
        1D vertical coordinate array of length ``ny``. Defaults to ``np.linspace(-1.0, 1.0, ny)``.
    threshold_low : float, default 0.1
        Lower threshold for mixing zone area fraction.
    threshold_high : float, default 0.9
        Upper threshold for mixing zone area fraction.
    domain_width : float, default 2.0
        Horizontal domain width L_x used to normalize interface length.

    Returns
    -------
    Dict[str, float]
        Dictionary containing:
        - ``mixing_width``: Integral mixing width W = 6 * int rho_bar(y)*(1 - rho_bar(y)) dy
        - ``mixedness_theta``: Youngs' molecular mixedness parameter Theta in [0, 1]
        - ``interface_length``: Normalized total variation / contour arc-length proxy
        - ``mixing_zone_area_fraction``: Fraction of domain with threshold_low <= rho <= threshold_high
        - ``plume_area_fraction``: Fraction of domain occupied by interpenetrating spikes/bubbles
    """
    arr = np.asarray(density_field, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"density_field must be a 2D array, got ndim={arr.ndim}")

    ny, nx = arr.shape
    rho = np.clip(arr, 0.0, 1.0)

    if y_coords is None:
        y = np.linspace(-1.0, 1.0, ny)
    else:
        y = np.asarray(y_coords, dtype=float)
        if y.ndim == 2:
            y = y[:, 0]
        if y.shape[0] != ny:
            raise ValueError(f"y_coords length {y.shape[0]} does not match ny={ny}")

    # Horizontal mean density profile \bar{\rho}(y)
    rho_bar = np.mean(rho, axis=1)

    # Integral mixing width W = 6 \int \bar{\rho}(y) (1 - \bar{\rho}(y)) dy
    integrand_w = 6.0 * rho_bar * (1.0 - rho_bar)
    mixing_width = float(abs(np.trapezoid(integrand_w, y)))

    # Youngs' molecular mixedness ratio \Theta = <\rho(1-\rho)> / (<\bar{\rho}(1-\bar{\rho})> + \eps)
    local_product = np.mean(rho * (1.0 - rho), axis=1)
    mean_product = rho_bar * (1.0 - rho_bar)
    num_int = float(abs(np.trapezoid(local_product, y)))
    den_int = float(abs(np.trapezoid(mean_product, y)))
    if den_int <= 1e-12:
        mixedness_theta = 0.0
    else:
        mixedness_theta = float(np.clip(num_int / (den_int + 1e-12), 0.0, 1.0))

    # Normalized total variation / coarea interface length proxy:
    # (1 / L_x) \iint |\nabla \rho| dx dy, which equals 1.0 for a flat horizontal interface
    dy = float(abs(y[-1] - y[0])) / max(ny - 1, 1)
    dx = float(domain_width) / max(nx - 1, 1)
    grad_y, grad_x = np.gradient(rho, dy, dx)
    grad_mag = np.hypot(grad_x, grad_y)
    x_coords = np.linspace(-domain_width / 2.0, domain_width / 2.0, nx)
    total_variation = float(np.trapezoid(np.trapezoid(grad_mag, x_coords, axis=1), y))
    interface_length = float(total_variation / domain_width)

    mixing_mask = create_mixing_mask(rho, threshold_low=threshold_low, threshold_high=threshold_high)
    mixing_zone_area_fraction = float(np.mean(mixing_mask))

    plume_mask = create_plume_mask(rho, y_coords=y, threshold=0.5)
    plume_area_fraction = float(np.mean(plume_mask))

    return {
        "mixing_width": mixing_width,
        "mixedness_theta": mixedness_theta,
        "interface_length": interface_length,
        "mixing_zone_area_fraction": mixing_zone_area_fraction,
        "plume_area_fraction": plume_area_fraction,
    }
