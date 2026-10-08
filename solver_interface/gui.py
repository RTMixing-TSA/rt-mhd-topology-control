import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import streamlit as st
import plotly.graph_objects as go
import numpy as np
from mhd_solver import MHDSolver, MHDConfig
from topology_analysis.masking import create_mixing_mask
from topology_analysis.betti_compute import compute_betti_numbers

def configure_sidebar() -> MHDConfig:
    """Renders the sidebar controls and returns a config object"""
    st.sidebar.header("Magnetic Field Controls")
    
    b_field_strength = st.sidebar.slider(
        "B-Field Strength (T)", 
        min_value=0.0, max_value=5.0, value=0.0, step=0.05,
        help="Higher values lower high frequency rollups"
    )

    magnetic_prandtl = st.sidebar.slider(
        "Magnetic Prandtl Number (Pm)",
        min_value=0.1, max_value=5.0, value=1.0, step=0.1)
    
    b_field_schedule = st.sidebar.selectbox(
        "Magnetic Schedule",
        options=["static", "delayed", "pulse", "ramp_hold_decay"],
        help="Time dependent magnetic field application"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.header("Fluid Dynamics")
    
    atwood_number = st.sidebar.slider(
        "Atwood Number", 
        min_value=0.01, max_value=0.99, value=0.5, step=0.05,
        help="Density contrast between heavy and light fluids"
    )

    perturbation_mode = st.sidebar.slider(
        "Initial Wave Mode (k)",
        min_value=1, max_value=10, value=3, step=1)
    
    time_t = st.sidebar.slider(
        "Simulation Time (t)", 
        min_value=0.1, max_value=1.0, value=0.8, step=0.05
    )
    
    return MHDConfig(
        atwood_number=atwood_number,
        b_field_strength=b_field_strength,
        b_field_schedule=b_field_schedule,
        perturbation_mode=perturbation_mode,
        magnetic_prandtl=magnetic_prandtl
    ), time_t

def render_density_plot(density_field: np.ndarray, config: MHDConfig):
    """Renders the 2D fluid array using Plotly with high contrast"""
    mask = create_mixing_mask(density_field)
    topology = compute_betti_numbers(mask)
    cols = st.columns(3)
    cols[0].metric("β₀ (Isolated Plumes)", topology["betti_0"])
    cols[1].metric("β₁ (Trapped Pockets)", topology["betti_1"])
    cols[2].metric("Euler Characteristic (χ)", topology["euler_characteristic"])
    
    fig = go.Figure(data=go.Heatmap(
        z=density_field,
        colorscale="RdBu_r",
        zmin=0, 
        zmax=1,
        showscale=True,
        colorbar=dict(title=dict(text="Fluid Density", side="right"))
    ))
    
    fig.update_layout(
        title=f"Non-Linear RT Mixing (B={config.b_field_strength}T, Pm={config.magnetic_prandtl}, k={config.perturbation_mode})",
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False, scaleanchor="x", scaleratio=1),
        plot_bgcolor="black",
        paper_bgcolor="black",
        font=dict(color="white"),
        height=700,
        margin=dict(l=0, r=0, t=50, b=0)
    )
    
    st.plotly_chart(fig, use_container_width=True)

def main():
    st.set_page_config(page_title="MHD Topology Control", layout="wide")
    st.title("Topology Aware Magnetic Control of RT Mixing")
    
    st.markdown("""
    Interactive interface for determining magnetic field schedules and their 
    effect on Rayleigh Taylor instability.
    """)
    
    config, current_time = configure_sidebar()
    solver = MHDSolver(config)
    
    with st.spinner("Simulating MHD interface:"):
        density_field = solver.generate_density_field(current_time)
        render_density_plot(density_field, config)

if __name__ == "__main__":
    main()