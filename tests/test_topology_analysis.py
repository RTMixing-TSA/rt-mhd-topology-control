import numpy as np
import pandas as pd
import pytest

from topology_analysis.masking import create_mixing_mask, create_plume_mask
from topology_analysis.betti_compute import (
    compute_betti_numbers,
    compute_filtration_curve,
    threshold_sensitivity_analysis,
)
from topology_analysis.mixing_metrics import compute_mixing_metrics


class TestMasking:
    def test_create_mixing_mask_basic(self):
        field = np.array(
            [
                [0.0, 0.05, 0.1],
                [0.5, 0.9, 0.95],
                [1.0, 0.25, 0.85],
            ],
            dtype=float,
        )
        mask = create_mixing_mask(field, threshold_low=0.1, threshold_high=0.9)
        expected = np.array(
            [
                [0, 0, 1],
                [1, 1, 0],
                [0, 1, 1],
            ],
            dtype=int,
        )
        assert mask.shape == field.shape
        assert np.issubdtype(mask.dtype, np.integer)
        np.testing.assert_array_equal(mask, expected)

    def test_create_mixing_mask_invalid_thresholds(self):
        field = np.zeros((10, 10))
        with pytest.raises(ValueError):
            create_mixing_mask(field, threshold_low=-0.1, threshold_high=0.9)
        with pytest.raises(ValueError):
            create_mixing_mask(field, threshold_low=0.5, threshold_high=0.5)
        with pytest.raises(ValueError):
            create_mixing_mask(field, threshold_low=0.8, threshold_high=0.2)
        with pytest.raises(ValueError):
            create_mixing_mask(field, threshold_low=0.1, threshold_high=1.1)

    def test_create_mixing_mask_invalid_ndim(self):
        with pytest.raises(ValueError):
            create_mixing_mask(np.zeros((10,)))
        with pytest.raises(ValueError):
            create_mixing_mask(np.zeros((4, 4, 4)))

    def test_create_mixing_mask_min_component_pixels(self):
        field = np.zeros((12, 12), dtype=float)
        # Single isolated noisy pixel
        field[1, 1] = 0.5
        # 2-pixel component
        field[1, 8:10] = 0.5
        # 9-pixel 3x3 block
        field[6:9, 6:9] = 0.5

        mask_all = create_mixing_mask(field, 0.1, 0.9, min_component_pixels=1)
        assert mask_all.sum() == 1 + 2 + 9

        mask_filtered = create_mixing_mask(field, 0.1, 0.9, min_component_pixels=4)
        assert mask_filtered.sum() == 9
        assert mask_filtered[1, 1] == 0
        assert mask_filtered[1, 8] == 0
        assert np.all(mask_filtered[6:9, 6:9] == 1)

    def test_create_plume_mask(self):
        ny, nx = 20, 16
        y_coords = np.linspace(-1.0, 1.0, ny)
        # Base stratification: lower half y < 0 is light (0.0), upper half y > 0 is heavy (1.0)
        field = np.zeros((ny, nx), dtype=float)
        field[y_coords > 0, :] = 1.0

        # Pure stratified background without penetration should have 0 plume mask
        base_plumes = create_plume_mask(field, y_coords=y_coords, threshold=0.5)
        assert base_plumes.shape == (ny, nx)
        assert base_plumes.sum() == 0

        # Insert heavy spike penetrating into lower half (y < 0, rho >= 0.5)
        field[2:5, 4:7] = 0.8
        # Insert light bubble rising into upper half (y > 0, rho <= 0.5)
        field[15:18, 9:12] = 0.2

        plume_mask = create_plume_mask(field, y_coords=y_coords, threshold=0.5)
        assert np.all(plume_mask[2:5, 4:7] == 1)
        assert np.all(plume_mask[15:18, 9:12] == 1)
        assert plume_mask.sum() == 18


class TestBettiNumbers:
    def test_empty_grid(self):
        mask = np.zeros((20, 20), dtype=int)
        res = compute_betti_numbers(mask)
        assert res["betti_0"] == 0
        assert res["betti_1"] == 0
        assert res["euler_characteristic"] == 0

    def test_solid_rectangle(self):
        mask = np.zeros((20, 20), dtype=int)
        mask[5:15, 4:16] = 1
        res = compute_betti_numbers(mask)
        assert res["betti_0"] == 1
        assert res["betti_1"] == 0
        assert res["euler_characteristic"] == 1

    def test_full_domain_solid(self):
        mask = np.ones((16, 16), dtype=int)
        res = compute_betti_numbers(mask)
        assert res["betti_0"] == 1
        assert res["betti_1"] == 0
        assert res["euler_characteristic"] == 1

    def test_closed_ring_single_hole(self):
        mask = np.zeros((20, 20), dtype=int)
        mask[4:16, 4:16] = 1
        mask[7:13, 7:13] = 0
        res = compute_betti_numbers(mask)
        assert res["betti_0"] == 1
        assert res["betti_1"] == 1
        assert res["euler_characteristic"] == 0

    def test_figure_eight_double_hole(self):
        mask = np.zeros((24, 24), dtype=int)
        mask[3:21, 3:21] = 1
        # Cut two disjoint holes inside the block
        mask[5:10, 6:18] = 0
        mask[14:19, 6:18] = 0
        res = compute_betti_numbers(mask)
        assert res["betti_0"] == 1
        assert res["betti_1"] == 2
        assert res["euler_characteristic"] == -1

    def test_disjoint_islands(self):
        mask = np.zeros((30, 30), dtype=int)
        coords = [(2, 2), (2, 15), (15, 2), (15, 15), (24, 24)]
        for r, c in coords:
            mask[r : r + 3, c : c + 3] = 1
        res = compute_betti_numbers(mask)
        assert res["betti_0"] == len(coords)
        assert res["betti_1"] == 0
        assert res["euler_characteristic"] == len(coords)

    def test_boundary_touching_u_shape_cavity_is_not_enclosed_hole(self):
        mask = np.zeros((20, 20), dtype=int)
        # U-shape open at the top boundary (row 0)
        mask[0:15, 4:16] = 1
        mask[0:10, 7:13] = 0
        res = compute_betti_numbers(mask)
        assert res["betti_0"] == 1
        assert res["betti_1"] == 0
        assert res["euler_characteristic"] == 1

    def test_interior_u_shape_open_bay_is_not_enclosed_hole(self):
        mask = np.zeros((20, 20), dtype=int)
        mask[4:16, 4:16] = 1
        # Open bay on the right side connecting to exterior background
        mask[7:13, 8:16] = 0
        res = compute_betti_numbers(mask)
        assert res["betti_0"] == 1
        assert res["betti_1"] == 0
        assert res["euler_characteristic"] == 1

    def test_connectivity_1_vs_2_diagonal_ring(self):
        # 4 pixels arranged in a diamond around a single center pixel (2, 2)
        mask = np.zeros((5, 5), dtype=int)
        mask[1, 2] = 1
        mask[2, 1] = 1
        mask[2, 3] = 1
        mask[3, 2] = 1
        # Under 8-connectivity (connectivity=2), the 4 pixels form 1 closed loop enclosing (2,2)
        res8 = compute_betti_numbers(mask, connectivity=2)
        assert res8["betti_0"] == 1
        assert res8["betti_1"] == 1
        assert res8["euler_characteristic"] == 0

        # Under 4-connectivity (connectivity=1), the 4 pixels are 4 separate components and (2,2) leaks diagonally
        res4 = compute_betti_numbers(mask, connectivity=1)
        assert res4["betti_0"] == 4
        assert res4["betti_1"] == 0
        assert res4["euler_characteristic"] == 4


class TestFiltrationAndSensitivity:
    def test_compute_filtration_curve_properties(self):
        x = np.linspace(-1, 1, 64)
        y = np.linspace(-1, 1, 64)
        X, Y = np.meshgrid(x, y, indexing="xy")
        # Smoothly varying density field with an internal mixed ring
        r = np.sqrt(X**2 + Y**2)
        density = 0.5 * (1.0 + np.tanh((Y + 0.2 * np.sin(3 * np.pi * X)) / 0.15))
        # Create an enclosed unmixed droplet inside the mixing layer
        density[(X**2 + (Y - 0.05) ** 2) < 0.015] = 1.0

        filt = compute_filtration_curve(density, num_levels=15)
        required_keys = {
            "thresholds",
            "betti_0_curve",
            "betti_1_curve",
            "integrated_betti_0",
            "integrated_betti_1",
            "max_betti_0",
            "max_betti_1",
            "betti_activity_entropy",
        }
        assert required_keys.issubset(filt.keys())
        assert len(filt["thresholds"]) == 15
        assert len(filt["betti_0_curve"]) == 15
        assert len(filt["betti_1_curve"]) == 15
        assert filt["integrated_betti_0"] > 0.0
        assert filt["integrated_betti_1"] >= 0.0
        assert filt["max_betti_0"] >= 1
        assert filt["max_betti_1"] >= 1
        assert filt["betti_activity_entropy"] > 0.0

    def test_compute_filtration_curve_unmixed_zero_entropy(self):
        # Pure unmixed field (only 0.0 and 1.0) -> mixing intensity m = 4*rho*(1-rho) is identically 0
        density = np.zeros((32, 32), dtype=float)
        density[16:, :] = 1.0
        filt = compute_filtration_curve(density, num_levels=10)
        assert all(b == 0 for b in filt["betti_0_curve"])
        assert all(b == 0 for b in filt["betti_1_curve"])
        assert filt["integrated_betti_0"] == 0.0
        assert filt["integrated_betti_1"] == 0.0
        assert filt["betti_activity_entropy"] == 0.0

    def test_threshold_sensitivity_analysis_schema(self):
        x = np.linspace(-1, 1, 48)
        y = np.linspace(-1, 1, 48)
        X, Y = np.meshgrid(x, y, indexing="xy")
        density = 0.5 * (1.0 + np.tanh(Y / 0.25))

        low_t = (0.05, 0.1, 0.2)
        high_t = (0.8, 0.9, 0.95)
        df = threshold_sensitivity_analysis(density, low_thresholds=low_t, high_thresholds=high_t)
        assert isinstance(df, pd.DataFrame)
        expected_cols = [
            "threshold_low",
            "threshold_high",
            "betti_0",
            "betti_1",
            "euler_characteristic",
            "mask_area_fraction",
        ]
        assert list(df.columns) == expected_cols
        assert len(df) == len(low_t) * len(high_t)
        assert np.all((df["mask_area_fraction"] >= 0.0) & (df["mask_area_fraction"] <= 1.0))
        # Narrower thresholds [0.2, 0.8] must produce smaller or equal area than [0.05, 0.95]
        wide_area = df[(df["threshold_low"] == 0.05) & (df["threshold_high"] == 0.95)][
            "mask_area_fraction"
        ].iloc[0]
        narrow_area = df[(df["threshold_low"] == 0.2) & (df["threshold_high"] == 0.8)][
            "mask_area_fraction"
        ].iloc[0]
        assert narrow_area < wide_area


class TestMixingMetrics:
    def test_linear_profile_mixing_width_and_theta(self):
        ny, nx = 201, 64
        y = np.linspace(-1.0, 1.0, ny)
        X, Y = np.meshgrid(np.linspace(-1.0, 1.0, nx), y, indexing="xy")
        # Linear profile across width H = 0.8 (from y = -0.4 to y = +0.4)
        H = 0.8
        rho = np.clip((Y + H / 2.0) / H, 0.0, 1.0)

        metrics = compute_mixing_metrics(rho, y_coords=y)
        required_keys = {
            "mixing_width",
            "mixedness_theta",
            "interface_length",
            "mixing_zone_area_fraction",
            "plume_area_fraction",
        }
        assert required_keys.issubset(metrics.keys())
        # Analytical integral 6 * int_{-H/2}^{H/2} u(1-u) dy = H = 0.8
        assert np.isclose(metrics["mixing_width"], H, atol=1e-2)
        # Horizontally uniform profile has rho(x,y) == rho_bar(y), so Theta == 1.0
        assert np.isclose(metrics["mixedness_theta"], 1.0, atol=1e-2)
        # Flat horizontal interface has interface_length == 1.0
        assert np.isclose(metrics["interface_length"], 1.0, atol=5e-2)
        # Area fraction where 0.1 <= rho <= 0.9 is 0.8 * H / 2.0 = 0.32
        assert np.isclose(metrics["mixing_zone_area_fraction"], 0.8 * H / 2.0, atol=2e-2)

    def test_corrugated_plume_increases_interface_length_and_lowers_theta(self):
        ny, nx = 128, 128
        x = np.linspace(-1.0, 1.0, nx)
        y = np.linspace(-1.0, 1.0, ny)
        X, Y = np.meshgrid(x, y, indexing="xy")

        flat_rho = 0.5 * (1.0 + np.tanh(Y / 0.04))
        corrugated_rho = 0.5 * (1.0 + np.tanh((Y - 0.35 * np.sin(3 * np.pi * X)) / 0.04))

        m_flat = compute_mixing_metrics(flat_rho, y_coords=y)
        m_corr = compute_mixing_metrics(corrugated_rho, y_coords=y)

        assert m_corr["interface_length"] > m_flat["interface_length"] * 1.5
        assert m_corr["mixing_width"] > m_flat["mixing_width"] * 2.0
        # Corrugated thin interface has macro-entrainment (large rho_bar*(1-rho_bar)) but little molecular mixing (small rho*(1-rho))
        assert 0.0 < m_corr["mixedness_theta"] < 0.6
        assert m_corr["plume_area_fraction"] > m_flat["plume_area_fraction"]
