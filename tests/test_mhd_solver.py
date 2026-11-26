import json
from pathlib import Path
import numpy as np
import pytest

from solver_interface.mhd_solver import MHDConfig, MHDSolver, SyntheticDemoSolver
from solver_interface.pluto_adapter import PlutoAdapter


def test_density_bounds():
    config = MHDConfig(resolution=(96, 96), b_field_strength=0.5, seed=42)
    solver = MHDSolver(config)
    density = solver.generate_density_field(time_t=0.5)
    assert density.shape == (96, 96)
    assert np.min(density) >= 0.0
    assert np.max(density) <= 1.0
    assert not np.isnan(density).any()


def test_rectangular_grid_resolutions():
    config_tall = MHDConfig(resolution=(64, 128), b_field_strength=0.3, seed=7)
    solver_tall = MHDSolver(config_tall)
    rho_tall = solver_tall.generate_density_field(time_t=0.6)
    assert solver_tall.grid_x.shape == (128, 64)
    assert solver_tall.grid_y.shape == (128, 64)
    assert rho_tall.shape == (128, 64)

    config_wide = MHDConfig(resolution=(128, 64), b_field_strength=0.3, seed=7)
    solver_wide = MHDSolver(config_wide)
    rho_wide = solver_wide.generate_density_field(time_t=0.6)
    assert solver_wide.grid_x.shape == (64, 128)
    assert solver_wide.grid_y.shape == (64, 128)
    assert rho_wide.shape == (64, 128)


def test_determinism_and_seed_sensitivity():
    cfg_a = MHDConfig(resolution=(96, 96), b_field_strength=0.4, b_field_schedule="ramp_hold_decay", seed=101)
    cfg_b = MHDConfig(resolution=(96, 96), b_field_strength=0.4, b_field_schedule="ramp_hold_decay", seed=101)
    cfg_c = MHDConfig(resolution=(96, 96), b_field_strength=0.4, b_field_schedule="ramp_hold_decay", seed=202)

    rho_a = MHDSolver(cfg_a).generate_density_field(time_t=0.8)
    rho_b = MHDSolver(cfg_b).generate_density_field(time_t=0.8)
    rho_c = MHDSolver(cfg_c).generate_density_field(time_t=0.8)

    np.testing.assert_allclose(rho_a, rho_b, rtol=0.0, atol=1e-12)
    assert not np.allclose(rho_a, rho_c)


def test_evaluate_b_field_schedules():
    b_max = 0.8
    # Static
    s_static = MHDSolver(MHDConfig(b_field_strength=b_max, b_field_schedule="static", t_end=1.0))
    assert s_static.evaluate_b_field(0.0) == pytest.approx(b_max)
    assert s_static.evaluate_b_field(0.5) == pytest.approx(b_max)
    assert s_static.evaluate_b_field(1.0) == pytest.approx(b_max)

    # Delayed (turns on at tau = 0.4)
    s_delayed = MHDSolver(MHDConfig(b_field_strength=b_max, b_field_schedule="delayed", t_end=1.0))
    assert s_delayed.evaluate_b_field(0.2) == pytest.approx(0.0)
    assert s_delayed.evaluate_b_field(0.45) == pytest.approx(b_max)
    assert s_delayed.evaluate_b_field(0.9) == pytest.approx(b_max)

    # Pulse (active in [0.25, 0.65])
    s_pulse = MHDSolver(MHDConfig(b_field_strength=b_max, b_field_schedule="pulse", t_end=1.0))
    assert s_pulse.evaluate_b_field(0.1) == pytest.approx(0.0)
    assert s_pulse.evaluate_b_field(0.4) == pytest.approx(b_max)
    assert s_pulse.evaluate_b_field(0.8) == pytest.approx(0.0)

    # Ramp-hold-decay
    s_rhd = MHDSolver(MHDConfig(b_field_strength=b_max, b_field_schedule="ramp_hold_decay", t_end=1.0))
    assert s_rhd.evaluate_b_field(0.0) == pytest.approx(0.0)
    assert s_rhd.evaluate_b_field(0.15) == pytest.approx(0.5 * b_max)
    assert s_rhd.evaluate_b_field(0.5) == pytest.approx(b_max)
    assert s_rhd.evaluate_b_field(1.0) == pytest.approx(0.2 * b_max)

    # Custom nodes
    s_custom = MHDSolver(
        MHDConfig(
            b_field_strength=b_max,
            b_field_schedule="custom",
            custom_schedule_nodes=(0.1, 0.5, 0.9),
            t_end=1.0,
        )
    )
    assert s_custom.evaluate_b_field(0.0) == pytest.approx(0.1)
    assert s_custom.evaluate_b_field(0.5) == pytest.approx(0.5)
    assert s_custom.evaluate_b_field(1.0) == pytest.approx(0.9)

    # Invalid schedule
    s_bad = MHDSolver(MHDConfig(b_field_strength=b_max, b_field_schedule="nonexistent_schedule"))
    with pytest.raises(ValueError, match="schedule"):
        s_bad.evaluate_b_field(0.5)


def test_schedules_produce_distinct_fields_and_causal_memory():
    schedules = ["static", "delayed", "pulse", "ramp_hold_decay"]
    fields = {}
    for sched in schedules:
        cfg = MHDConfig(
            resolution=(96, 96),
            atwood_number=0.5,
            b_field_strength=0.75,
            b_field_schedule=sched,
            seed=42,
        )
        fields[sched] = MHDSolver(cfg).generate_density_field(time_t=0.85)

    for i, s1 in enumerate(schedules):
        for s2 in schedules[i + 1 :]:
            diff = np.max(np.abs(fields[s1] - fields[s2]))
            assert diff > 1e-3, f"Schedules {s1} and {s2} produced nearly identical fields (max diff={diff})"

    # Causal history check: at t=0.9, pulse has B(0.9) == 0.0, just like zero-field B=0.0.
    # Because pulse applied B=0.75 during t in [0.25, 0.65], the state at t=0.9 must remember the earlier actuation.
    rho_zero_late = MHDSolver(
        MHDConfig(resolution=(96, 96), b_field_strength=0.0, b_field_schedule="static", seed=42)
    ).generate_density_field(time_t=0.9)
    rho_pulse_late = MHDSolver(
        MHDConfig(resolution=(96, 96), b_field_strength=0.75, b_field_schedule="pulse", seed=42)
    ).generate_density_field(time_t=0.9)
    assert np.mean(np.abs(rho_zero_late - rho_pulse_late)) > 1e-3


def test_state_diagnostics_and_run_simulation():
    cfg = MHDConfig(resolution=(64, 64), b_field_strength=0.5, b_field_schedule="static", time_steps=10, seed=42)
    solver = MHDSolver(cfg)
    snapshots = solver.run_simulation()
    assert len(snapshots) == 10
    diag = solver.get_state_diagnostics()
    for key in ("kinetic_energy", "magnetic_energy", "enstrophy", "max_divergence", "active_b_field"):
        assert key in diag
        assert np.isfinite(diag[key])
    assert diag["max_divergence"] < 1e-6


def test_synthetic_demo_solver_quarantined():
    cfg = MHDConfig(resolution=(64, 96), b_field_strength=0.6, b_field_schedule="ramp_hold_decay", backend="synthetic_demo", seed=19)
    demo = SyntheticDemoSolver(cfg)
    rho_demo = demo.generate_density_field(0.7)
    assert rho_demo.shape == (96, 64)
    assert 0.0 <= float(rho_demo.min()) <= float(rho_demo.max()) <= 1.0

    delegated = MHDSolver(cfg).generate_density_field(0.7)
    np.testing.assert_allclose(rho_demo, delegated)


def test_pluto_adapter_files_and_dbl_roundtrip(tmp_path: Path):
    cfg = MHDConfig(
        resolution=(48, 64),
        atwood_number=0.5,
        b_field_strength=0.75,
        b_field_schedule="ramp_hold_decay",
        seed=42,
    )
    adapter = PlutoAdapter(tmp_path / "trial_0001", cfg)
    ini_path = adapter.write_pluto_ini()
    def_path = adapter.write_definitions_h()
    init_path = adapter.write_init_c()
    meta_path = adapter.write_metadata_json(status="completed")

    assert ini_path.exists()
    assert def_path.exists()
    assert init_path.exists()
    assert meta_path.exists()

    ini_text = ini_path.read_text(encoding="utf-8")
    assert "[Grid]" in ini_text
    assert "[Parameters]" in ini_text
    assert "B_MAX" in ini_text
    assert "48" in ini_text and "64" in ini_text

    def_text = def_path.read_text(encoding="utf-8")
    assert "#define PHYSICS" in def_text and "MHD" in def_text

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["status"] == "completed"
    assert meta["resolution"] == [48, 64]

    rng = np.random.default_rng(42)
    sample_density = rng.uniform(0.0, 1.0, size=(64, 48)).astype(np.float64)
    dbl_path = adapter.save_dbl_snapshot(sample_density, step=12)
    loaded = adapter.load_dbl_snapshot(dbl_path)
    assert loaded.shape == (64, 48)
    np.testing.assert_allclose(loaded, sample_density)
