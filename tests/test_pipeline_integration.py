"""
Integration tests for the reproducible publication pipeline, datasets, and figures.
"""

from __future__ import annotations

import os
import pandas as pd

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MANUSCRIPT_DIR = os.path.join(PROJECT_ROOT, "manuscript")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")


def test_legacy_topology_results_schema():
    """Check archived legacy dataset structure only; not evidence for the new solver."""
    csv_path = os.path.join(MANUSCRIPT_DIR, "massive_topology_results.csv")
    assert os.path.isfile(csv_path), f"Missing parameter sweep dataset: {csv_path}"

    df = pd.read_csv(csv_path)
    assert len(df) == 60, f"Expected 60 rows in massive_topology_results.csv, got {len(df)}"

    required_cols = [
        "atwood",
        "protocol",
        "b_max",
        "betti_0",
        "betti_1",
        "euler_characteristic",
        "integrated_betti_0",
        "integrated_betti_1",
        "mixing_width",
        "mixedness_theta",
        "interface_length",
        "magnetic_energy",
    ]
    for col in required_cols:
        assert col in df.columns, f"Missing required column '{col}' in massive_topology_results.csv"

    # Check exact parameter sweep coverage
    assert set(df["atwood"].unique()) == {0.1, 0.25, 0.5}
    assert set(df["protocol"].unique()) == {"static", "delayed", "pulse", "ramp_hold_decay"}
    assert set(df["b_max"].unique()) == {0.0, 0.25, 0.5, 0.75, 1.0}

    assert (df["betti_0"] - df["betti_1"] == df["euler_characteristic"]).all()


def test_optimization_and_comparison_datasets():
    """Verify manuscript/optimization_results.csv and manuscript/schedule_comparison.csv exist and are valid."""
    opt_path = os.path.join(MANUSCRIPT_DIR, "optimization_results.csv")
    comp_path = os.path.join(MANUSCRIPT_DIR, "schedule_comparison.csv")

    assert os.path.isfile(opt_path), f"Missing optimization history CSV: {opt_path}"
    assert os.path.isfile(comp_path), f"Missing schedule comparison CSV: {comp_path}"

    opt_df = pd.read_csv(opt_path)
    comp_df = pd.read_csv(comp_path)

    assert len(opt_df) >= 10, f"Expected >= 10 evaluated schedules in optimization_results.csv, got {len(opt_df)}"
    for col in ["b_schedule", "total_betti", "mean_betti", "final_betti_0", "final_betti_1", "energy_used", "cost"]:
        assert col in opt_df.columns, f"Missing column '{col}' in optimization_results.csv"

    assert len(comp_df) == 6, f"Expected 6 schedules in schedule_comparison.csv, got {len(comp_df)}"
    expected_schedules = {"no_field", "static", "delayed", "pulse", "ramp_hold_decay", "optimized"}
    assert set(comp_df["schedule_name"].unique()) == expected_schedules


def test_publication_figures_exist_and_non_empty():
    """Verify all 60 density field PDFs and 3 summary analytical PDFs exist and have non-zero size."""
    atwood_numbers = [0.1, 0.25, 0.5]
    schedules = ["static", "delayed", "pulse", "ramp_hold_decay"]
    b_strengths = [0.0, 0.25, 0.5, 0.75, 1.0]

    for a in atwood_numbers:
        for schedule in schedules:
            for b in b_strengths:
                fname = f"density_A{a}_{schedule}_B{b}.pdf"
                fpath = os.path.join(FIGURES_DIR, fname)
                assert os.path.isfile(fpath), f"Missing density figure: {fpath}"
                assert os.path.getsize(fpath) > 1000, f"Figure file too small or empty: {fpath}"

    summary_figures = [
        "fig_topology_phase_diagram.pdf",
        "fig_schedule_comparison.pdf",
        "fig_pareto_optimization.pdf",
    ]
    for fname in summary_figures:
        fpath = os.path.join(FIGURES_DIR, fname)
        assert os.path.isfile(fpath), f"Missing summary publication figure: {fpath}"
        assert os.path.getsize(fpath) > 1000, f"Summary figure too small or empty: {fpath}"


def test_generate_parameter_sweep_function_small_grid():
    """Verify generate_parameter_sweep_dataset runs deterministically and returns the 12-column contract."""
    from scripts.generate_publication import generate_parameter_sweep_dataset

    df = generate_parameter_sweep_dataset(
        resolution=(48, 48),
        seed=42,
        target_time=0.6,
        atwood_numbers=(0.5,),
        protocols=("static", "pulse"),
        b_max_values=(0.0, 1.0),
        save_csv=False,
    )
    assert len(df) == 4
    assert list(df.columns) == [
        "atwood",
        "protocol",
        "b_max",
        "betti_0",
        "betti_1",
        "euler_characteristic",
        "integrated_betti_0",
        "integrated_betti_1",
        "mixing_width",
        "mixedness_theta",
        "interface_length",
        "magnetic_energy",
    ]
