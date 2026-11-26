from typing import Dict, Optional
import numpy as np

from topology_analysis.masking import create_mixing_mask, create_plume_mask
from topology_analysis.betti_compute import compute_betti_numbers


def compute_mixing_metrics(
    density_field: np.ndarray,
    y_coords: Optional[np.ndarray] = None,
    threshold_low: float = 0.1,
    threshold_high: float = 0.9,
    domain_width: float = 2.0,
    *, periodic_x: bool = False,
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
    periodic_x : bool
        Uniform endpoint-exclusive periodic x grid when True; use the seam
        in the centered gradient and periodic quadrature.

    Returns
    -------
    Dict[str, float]
        Dictionary containing:
        - ``mixing_width``: Integral mixing width W = 6 * int rho_bar(y)*(1 - rho_bar(y)) dy
        - ``mixedness_theta``: Youngs' molecular mixedness parameter Theta in [0, 1]
        - ``interface_length``: Normalized total variation / contour arc-length proxy
        - ``mixing_zone_area_fraction``: Fraction of domain with threshold_low <= rho <= threshold_high
        - ``plume_area_fraction``: Area with majority heavy/light phase on the opposite side
        - ``absolute_mixedness``: Area average of 4*rho*(1-rho), in [0, 1]
    """
    arr = np.asarray(density_field, dtype=float)
    if arr.ndim != 2 or min(arr.shape) < 2 or not np.all(np.isfinite(arr)):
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

    if y.ndim != 1 or not np.all(np.isfinite(y)) or not np.all(np.diff(y) > 0):
        raise ValueError('y coordinates must be finite and strictly increasing')
    if not np.isfinite(domain_width) or domain_width <= 0:
        raise ValueError('domain_width must be positive and finite')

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
    dx = float(domain_width) / (nx if periodic_x else nx - 1)
    grad_y = np.gradient(rho, y, axis=0)
    if periodic_x:
        if nx < 3:
            raise ValueError('periodic gradient requires at least 3 x samples')
        grad_x = (np.roll(rho, -1, axis=1) - np.roll(rho, 1, axis=1)) / (2*dx)
        # Endpoint-exclusive uniform x grid: periodic rectangle quadrature.
        x_integral = np.sum(np.hypot(grad_x, grad_y), axis=1)*dx
    else:
        grad_x = np.gradient(rho, dx, axis=1)
        x_integral = np.trapezoid(np.hypot(grad_x, grad_y), dx=dx, axis=1)
    interface_length = float(np.trapezoid(x_integral, y) / domain_width)

    mixing_mask = create_mixing_mask(rho, threshold_low=threshold_low, threshold_high=threshold_high)
    plume_mask = create_plume_mask(rho, y_coords=y, threshold=0.5)
    def area_fraction(mask):
        return float(np.trapezoid(np.mean(mask, axis=1), y)/(y[-1]-y[0]))
    mixing_zone_area_fraction = area_fraction(mixing_mask)
    plume_area_fraction = area_fraction(plume_mask)
    # Absolute mixedness distinguishes a thin diffusive layer from full
    # homogenization, both of which can have Theta=1 and identical Betti counts.
    absolute_mixedness = area_fraction(4*rho*(1-rho))

    return {
        "mixing_width": mixing_width,
        "mixedness_theta": mixedness_theta,
        "interface_length": interface_length,
        "mixing_zone_area_fraction": mixing_zone_area_fraction,
        "plume_area_fraction": plume_area_fraction,
        "absolute_mixedness": absolute_mixedness,
    }


def compute_phase_topology(density_field, *, phase_threshold=0.9, periodic_x=False,
                           connectivity=2):
    """Separate topology of heavy and light phase-rich excursion sets.

    These are connected phase-rich regions, not counts of physical plumes.
    No minimum-pixel filtering is applied. The excluded intermediate region
    prevents a fully homogenized field from masquerading as either pure phase.
    """
    c = np.asarray(density_field, dtype=float)
    if c.ndim != 2 or not all(c.shape) or not np.all(np.isfinite(c)):
        raise ValueError('concentration must be a finite nonempty 2D array')
    if not 0.5 < phase_threshold <= 1.0:
        raise ValueError('phase_threshold must lie in (0.5, 1]')
    return {name: compute_betti_numbers(mask, connectivity, periodic_x=periodic_x)
            for name, mask in [('heavy', c >= phase_threshold),
                               ('light', (1-c) >= phase_threshold)]}
