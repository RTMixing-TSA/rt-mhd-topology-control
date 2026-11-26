"""
Unit tests for deterministic stateful schedule optimization and baseline comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from optimization import TopologyOptimizer


def test_compute_magnetic_energy_physical_quadrature() -> None:
    """Verify physical actuation energy E_B = int_0^T B(t)^2 dt uses physical time quadrature."""
    optimizer = TopologyOptimizer(atwood_number=0.5, time_steps=10, resolution=(64, 64), t_end=1.0)

    e_one = optimizer.compute_magnetic_energy([1.0, 1.0, 1.0, 1.0, 1.0])
    assert e_one == pytest.approx(1.0, rel=1e-3)

    e_half = optimizer.compute_magnetic_energy([0.5, 0.5, 0.5, 0.5, 0.5])
    assert e_half == pytest.approx(0.25, rel=1e-3)

    e_zero = optimizer.compute_magnetic_energy([0.0, 0.0, 0.0, 0.0, 0.0])
    assert e_zero == pytest.approx(0.0, abs=1e-12)


def test_objective_function_determinism() -> None:
    """Calling objective_function twice with identical nodes must yield identical cost."""
    optimizer = TopologyOptimizer(
        atwood_number=0.5,
        time_steps=12,
        resolution=(64, 64),
        seed=42,
    )
    schedule = np.array([0.15, 0.65, 0.75, 0.55, 0.35], dtype=np.float64)

    cost_1 = optimizer.objective_function(schedule)
    cost_2 = optimizer.objective_function(schedule)

    assert isinstance(cost_1, float)
    assert cost_1 == cost_2
    assert len(optimizer.evaluation_history) == 2
    assert optimizer.evaluation_history[0] == optimizer.evaluation_history[1]


def test_tradeoff_objective_accounting_without_presupposing_winner() -> None:
    """Check objective arithmetic, not the unvalidated research hypothesis."""
    optimizer = TopologyOptimizer(atwood_number=0.5, time_steps=12, resolution=(48, 48), seed=42)
    records = [optimizer.evaluate_schedule(nodes, schedule_name="custom") for nodes in
               ([0.0]*5, [1.0]*5, [0.15, 0.65, 0.75, 0.60, 0.45])]
    assert records[0]["energy_used"] == pytest.approx(0.0)
    assert records[1]["energy_used"] == pytest.approx(optimizer.t_end)
    for rec in records:
        expected = (rec["total_betti"] + optimizer.mixing_weight*optimizer.time_steps*rec["final_interface_length"]
                    + optimizer.energy_weight*optimizer.time_steps*rec["energy_used"])
        # Records round length to 4 decimals, energy to 5, and cost to 4.
        # Bound the propagated rounding error rather than require raw equality.
        rounding_bound = (0.5e-4*abs(optimizer.mixing_weight)*optimizer.time_steps
                          + 0.5e-5*abs(optimizer.energy_weight)*optimizer.time_steps + 0.5e-4)
        assert rec["cost"] == pytest.approx(expected, abs=rounding_bound + 1e-10, rel=0)


def test_compare_baseline_schedules_schema_and_ordering() -> None:
    """compare_baseline_schedules returns a sorted DataFrame containing all 6 required protocols."""
    optimizer = TopologyOptimizer(
        atwood_number=0.5,
        time_steps=12,
        resolution=(64, 64),
        seed=42,
    )
    df = optimizer.compare_baseline_schedules(b_max=0.75)

    assert isinstance(df, pd.DataFrame)
    expected_schedules = {
        "no_field",
        "static",
        "delayed",
        "pulse",
        "ramp_hold_decay",
        "optimized",
    }
    assert set(df["schedule_name"]) == expected_schedules

    required_cols = {
        "schedule_name",
        "b_schedule",
        "total_betti",
        "mean_betti",
        "final_betti_0",
        "final_betti_1",
        "final_euler_characteristic",
        "final_mixing_width",
        "final_mixedness_theta",
        "final_interface_length",
        "energy_used",
        "cost",
    }
    assert required_cols.issubset(set(df.columns))
    assert list(df["cost"]) == sorted(df["cost"])
    # Baseline comparison with record_history=False should not pollute evaluation_history
    assert len(optimizer.evaluation_history) == 0


def test_run_optimization_executes_and_stores_best_schedule() -> None:
    """run_optimization executes differential evolution and populates best_schedule_nodes."""
    optimizer = TopologyOptimizer(
        atwood_number=0.5,
        time_steps=10,
        resolution=(48, 48),
        seed=42,
    )
    df = optimizer.run_optimization(num_nodes=4, maxiter=2, popsize=2, seed=42, polish=False)

    assert isinstance(df, pd.DataFrame)
    assert len(df) > 0
    assert optimizer.best_schedule_nodes is not None
    assert optimizer.best_schedule_nodes.shape == (4,)
    assert np.all(optimizer.best_schedule_nodes >= 0.0)
    assert np.all(optimizer.best_schedule_nodes <= 1.0)
    assert list(df["cost"]) == sorted(df["cost"])
