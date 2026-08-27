import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from solver_interface.mhd_solver import MHDSolver2D

st.set_page_config(page_title="RT-MHD Solver Interface", layout="wide")

st.title("Rayleigh-Taylor MHD Solver Dashboard")

st.sidebar.header("Grid & Physical Parameters")
nx = st.sidebar.slider("Grid Resolution (NX)", 32, 256, 64, step=32)
ny = nx * 2
atwood = st.sidebar.slider("Atwood Number", 0.05, 0.9, 0.25, step=0.05)
t_final = st.sidebar.slider("Final Simulation Time", 0.5, 5.0, 2.0, step=0.25)

st.sidebar.header("Magnetic Field Protocol")
protocol_type = st.sidebar.selectbox("Protocol Family", ["static", "delayed", "pulse", "ramp_hold_decay"])
b_max = st.sidebar.slider("Peak B-field Strength (b_max)", 0.0, 2.0, 0.5, step=0.05)

protocol_params = {"type": protocol_type, "b_max": b_max}

if protocol_type == "delayed":
    protocol_params["t_delay"] = st.sidebar.slider("Activation Delay (t_delay)", 0.0, t_final, 0.5)
    protocol_params["ramp_w"] = st.sidebar.slider("Ramp Width", 0.05, 0.5, 0.1)
elif protocol_type == "pulse":
    protocol_params["t_center"] = st.sidebar.slider("Pulse Center Time", 0.0, t_final, 1.0)
    protocol_params["width"] = st.sidebar.slider("Pulse Duration Width", 0.05, 0.5, 0.2)
elif protocol_type == "ramp_hold_decay":
    protocol_params["t1"] = st.sidebar.slider("Ramp End (t1)", 0.1, t_final / 3, 0.4)
    protocol_params["t2"] = st.sidebar.slider("Hold End (t2)", protocol_params["t1"], 2 * t_final / 3, 1.2)
    protocol_params["t3"] = st.sidebar.slider("Decay End (t3)", protocol_params["t2"], t_final, 1.8)

if st.button("Run MHD Simulation"):
    with st.spinner("Computing MHD flow evolution..."):
        solver = MHDSolver2D(nx=nx, ny=ny, atwood=atwood, t_final=t_final)
        results = solver.run(protocol_params=protocol_params, save_every=5)
        
    st.success("Simulation Complete!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Final Density Field (Mass Distribution)")
        fig1, ax1 = plt.subplots(figsize=(4, 6))
        im1 = ax1.imshow(results["rho"][-1], origin="lower", cmap="coolwarm", extent=[-0.5, 0.5, -1.0, 1.0])
        plt.colorbar(im1, ax=ax1, label="Density")
        ax1.set_title(f"t = {results['t'][-1]:.2f}s")
        st.pyplot(fig1)
        
    with col2:
        st.subheader("Magnetic Schedule & Kinetic Energy History")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        b_mags = [np.mean(np.sqrt(bx**2 + by**2)) for bx, by in zip(results["bx"], results["by"])]
        e_kin = [0.5 * np.mean(results["rho"][i] * (results["vx"][i]**2 + results["vy"][i]**2)) for i in range(len(results["t"]))]
        
        ax2.plot(results["t"], b_mags, label="Mean |B| (Applied)", color="red", linewidth=2)
        ax2.plot(results["t"], e_kin, label="Kinetic Energy", color="blue", linestyle="--")
        ax2.set_xlabel("Time")
        ax2.set_ylabel("Amplitude")
        ax2.legend()
        ax2.grid(True)
        st.pyplot(fig2)
