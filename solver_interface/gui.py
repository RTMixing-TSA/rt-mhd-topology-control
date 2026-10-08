import streamlit as st
import plotly.graph_objects as go
import numpy as np
from mhd_solver import MHDSolver, MHDConfig

def configure_sidebar() -> MHDConfig:
    """Renders the sidebar controls and returns a populated config object."""
    st.sidebar.header("Magnetic Field Controls")
    
    b_field_strength = st.sidebar.slider(
        "B-Field Strength (T)", 
        min_value=0.0, max_value=1.0, value=0.0, step=0.05,
        help="Higher values lower high frequency rollups"
    )
    
    b_field_schedule = st.sidebar.selectbox(
        "Magnetic Schedule",
        options=["static", "delayed", "pulse", "ramp_hold_decay"],
        help="Time dependent magnetic field application"
    )
    
    st.sidebar.markdown("---")
    st.sidebar.header("Fluid Dynamics")
    
    atwood_number = st.sidebar.slider(
        "Atwood Number", 
        min_value=0.1, max_value=0.9, value=0.5, step=0.1,
        help="Density contrast between heavy and light fluids"
    )
    
    time_t = st.sidebar.slider(
        "Simulation Time (t)", 
        min_value=0.1, max_value=1.0, value=0.8, step=0.05
    )
    
    return MHDConfig(
        atwood_number=atwood_number,
        b_field_strength=b_field_strength,
        b_field_schedule=b_field_schedule
    ), time_t

def render_density_plot(density_field: np.ndarray, config: MHDConfig):
    """Renders the 2D fluid array using Plotly with high-contrast aesthetics."""
    fig = go.Figure(data=go.Heatmap(
        z=density_field,
        colorscale="RdBu_r",
        zmin=0, 
        zmax=1,
        showscale=True,
        colorbar=dict(title=dict(text="Fluid Density", side="right"))
    ))
    
    fig.update_layout(
        title=f"Rayleigh-Taylor Morphology (B={config.b_field_strength}T, Schedule: {config.b_field_schedule})",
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