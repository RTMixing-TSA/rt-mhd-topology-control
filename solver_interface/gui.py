import os
import sys
from typing import Tuple

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np
import streamlit as st

try:
    import plotly.graph_objects as go
    _HAS_PLOTLY = True
except ModuleNotFoundError:
    go = None
    _HAS_PLOTLY = False

import matplotlib.pyplot as plt

from solver_interface.mhd_solver import MHDConfig, MHDSolver
from topology_analysis.betti_compute import compute_betti_numbers
from topology_analysis.masking import create_mixing_mask
from topology_analysis.mixing_metrics import compute_mixing_metrics


RESOLUTION_OPTIONS = {
    "128 x 128": (128, 128),
    "192 x 192": (192, 192),
    "256 x 256": (256, 256),
}

BACKEND_OPTIONS = {
    "Experimental 2D Boussinesq MHD": "boussinesq_mhd",
    "Legacy Synthetic Demo": "synthetic_demo",
}


def configure_sidebar() -> Tuple[MHDConfig, float]:
    """Render sidebar controls and return (MHDConfig, simulation_time)."""
    st.sidebar.header("Solver & Discretization")

    backend_label = st.sidebar.selectbox(
        "Solver Backend",
        options=list(BACKEND_OPTIONS.keys()),
        index=0,
        help="Select the physical 2D Boussinesq MHD solver or legacy synthetic demo",
    )
    backend = BACKEND_OPTIONS[backend_label]

    resolution_label = st.sidebar.selectbox(
        "Grid Resolution",
        options=list(RESOLUTION_OPTIONS.keys()),
        index=0,
        help="Spatial grid resolution (nx, ny)",
    )
    resolution = RESOLUTION_OPTIONS[resolution_label]

    seed = int(
        st.sidebar.number_input(
            "Random Seed",
            min_value=0,
            max_value=100000,
            value=42,
            step=1,
            help="Deterministic seed for broadband multi-mode initial perturbation",
        )
    )

    st.sidebar.markdown("---")
    st.sidebar.header("Magnetic Field Controls")

    b_field_strength = st.sidebar.slider(
        "B-Field Strength (dimensionless)",
        min_value=0.0,
        max_value=5.0,
        value=0.0,
        step=0.05,
        help="Peak dimensionless horizontal magnetic field (reference Alfven-speed units)",
    )

    magnetic_prandtl = st.sidebar.slider(
        "Magnetic Prandtl Number (Pm)",
        min_value=0.1,
        max_value=5.0,
        value=1.0,
        step=0.1,
    )

    b_field_schedule = st.sidebar.selectbox(
        "Magnetic Schedule",
        options=["static", "delayed", "pulse", "ramp_hold_decay"],
        help="Time-dependent magnetic field actuation profile B(t)",
    )

    st.sidebar.markdown("---")
    st.sidebar.header("Fluid Dynamics")

    atwood_number = st.sidebar.slider(
        "Atwood Number",
        min_value=0.01,
        max_value=0.99,
        value=0.5,
        step=0.05,
        help="Dimensionless density contrast between heavy and light fluids",
    )

    perturbation_mode = st.sidebar.slider(
        "Initial Wave Mode (k)",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
    )

    time_t = st.sidebar.slider(
        "Simulation Time (t)",
        min_value=0.1,
        max_value=3.0,
        value=0.8,
        step=0.05,
    )

    t_end = max(1.0, float(time_t))

    config = MHDConfig(
        resolution=resolution,
        atwood_number=float(atwood_number),
        b_field_strength=float(b_field_strength),
        b_field_schedule=str(b_field_schedule),
        t_end=t_end,
        perturbation_mode=int(perturbation_mode),
        magnetic_prandtl=float(magnetic_prandtl),
        seed=seed,
        backend=backend,
    )
    return config, float(time_t)


def render_density_plot(
    density_field: np.ndarray,
    config: MHDConfig,
    current_time: float,
    active_b: float,
) -> None:
    """Render topological metrics, physical mixing metrics, and 2D density heatmap."""
    mask = create_mixing_mask(density_field)
    topology = compute_betti_numbers(mask, periodic_x=True)
    mixing = compute_mixing_metrics(density_field, periodic_x=True)

    topo_cols = st.columns(4)
    topo_cols[0].metric("β₀ (Mixed Components)", topology["betti_0"])
    topo_cols[1].metric("β₁ (Independent Cycles)", topology["betti_1"])
    topo_cols[2].metric("Euler Characteristic (χ)", topology["euler_characteristic"])
    topo_cols[3].metric("Active B(t) (dimensionless)", f"{active_b:.3f}")

    phys_cols = st.columns(4)
    phys_cols[0].metric("Integral Mixing Width (W)", f"{mixing['mixing_width']:.4f}")
    phys_cols[1].metric("Youngs' Mixedness (Θ)", f"{mixing['mixedness_theta']:.4f}")
    phys_cols[2].metric("Normalized Interface Length (L_int)", f"{mixing['interface_length']:.3f}")

    phys_cols[3].metric("Absolute Mixedness", f"{mixing['absolute_mixedness']:.4f}")

    title_str = (
        f"2D RT-MHD Mixing ({config.backend} | t={current_time:.2f}, "
        f"B(t)={active_b:.2f}, Pm={config.magnetic_prandtl}, k={config.perturbation_mode})"
    )

    if _HAS_PLOTLY and go is not None:
        fig = go.Figure(
            data=go.Heatmap(
                z=density_field,
                colorscale="RdBu_r",
                zmin=0.0,
                zmax=1.0,
                showscale=True,
                colorbar=dict(title=dict(text="Fluid Density", side="right")),
            )
        )

        fig.update_layout(
            title=title_str,
            xaxis=dict(showgrid=False, zeroline=False, visible=False),
            yaxis=dict(
                showgrid=False,
                zeroline=False,
                visible=False,
                scaleanchor="x",
                scaleratio=1,
            ),
            plot_bgcolor="black",
            paper_bgcolor="black",
            font=dict(color="white"),
            height=700,
            margin=dict(l=0, r=0, t=50, b=0),
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        fig, ax = plt.subplots(figsize=(8, 7), facecolor="black")
        ax.set_facecolor("black")
        im = ax.imshow(
            density_field,
            cmap="RdBu_r",
            vmin=0.0,
            vmax=1.0,
            origin="lower",
            extent=(-1.0, 1.0, -1.0, 1.0),
            aspect="equal",
        )
        ax.set_title(title_str, color="white", fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Fluid Density", color="white")
        cbar.ax.yaxis.set_tick_params(color="white")
        plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="white")
        st.pyplot(fig, clear_figure=True)
        plt.close(fig)


def main() -> None:
    st.set_page_config(page_title="MHD Topology Control", layout="wide")
    st.title("Topology-Aware Magnetic Control of RT Mixing")

    st.markdown(
        """
        Interactive interface for evaluating time-dependent magnetic field schedules
        and their effect on 2D Boussinesq Rayleigh-Taylor fluid mixing and algebraic topology.
        """
    )

    config, current_time = configure_sidebar()
    solver = MHDSolver(config)

    with st.spinner("Simulating 2D MHD interface..."):
        density_field = solver.generate_density_field(current_time)
        active_b = solver.evaluate_b_field(current_time)
        render_density_plot(density_field, config, current_time, active_b)


if __name__ == "__main__":
    main()
