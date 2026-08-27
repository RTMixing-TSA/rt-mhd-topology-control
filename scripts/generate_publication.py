import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from solver_interface.mhd_solver import MHDSolver2D
from topology_analysis.masking import generate_binary_mask
from topology_analysis.betti_compute import compute_betti_numbers

plt.style.use("configs/publication.mplstyle")

def generate_data():
    Path("figures").mkdir(exist_ok=True)
    Path("manuscript").mkdir(exist_ok=True)
    
    protocols = [
        {"type": "static", "b_max": 0.0},
        {"type": "static", "b_max": 0.5},
        {"type": "delayed", "b_max": 0.5, "t_delay": 0.5, "ramp_w": 0.1},
        {"type": "ramp_hold_decay", "b_max": 0.75, "t1": 0.3, "t2": 1.2, "t3": 1.8}
    ]
    
    results = []
    
    for p in protocols:
        solver = MHDSolver2D(nx=64, ny=128, atwood=0.25, t_final=2.0)
        history = solver.run(protocol_params=p, save_every=10)
        
        final_rho = history["rho"][-1]
        mask = generate_binary_mask(final_rho, method="mixed_fraction")
        b0, b1 = compute_betti_numbers(mask)
        
        results.append({
            "protocol": p["type"],
            "b_max": p.get("b_max", 0.0),
            "betti_0": b0,
            "betti_1": b1
        })
        
        fig, ax = plt.subplots()
        im = ax.imshow(final_rho, origin="lower", cmap="coolwarm", extent=[-0.5, 0.5, -1.0, 1.0])
        plt.colorbar(im, ax=ax, label="Density")
        ax.set_title(f"{p['type'].capitalize()} (B={p.get('b_max', 0.0)})")
        plt.savefig(f"figures/density_{p['type']}_{p.get('b_max', 0.0)}.pdf")
        plt.close()

    df = pd.DataFrame(results)
    df.to_csv("manuscript/topology_results.csv", index=False)

if __name__ == "__main__":
    generate_data()

import sys
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import itertools

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from solver_interface.mhd_solver import MHDSolver2D
from topology_analysis.masking import generate_binary_mask
from topology_analysis.betti_compute import compute_betti_numbers

plt.style.use("configs/publication.mplstyle")

def run_single_simulation(params):
    atwood, b_max, p_type = params
    
    protocol = {"type": p_type, "b_max": b_max}
    if p_type == "delayed":
        protocol.update({"t_delay": 0.5, "ramp_w": 0.1})
    elif p_type == "pulse":
        protocol.update({"t_center": 1.0, "width": 0.2})
    elif p_type == "ramp_hold_decay":
        protocol.update({"t1": 0.3, "t2": 1.2, "t3": 1.8})

    solver = MHDSolver2D(nx=64, ny=128, atwood=atwood, t_final=2.0)
    history = solver.run(protocol_params=protocol, save_every=20)
    
    final_rho = history["rho"][-1]
    mask = generate_binary_mask(final_rho, method="mixed_fraction")
    b0, b1 = compute_betti_numbers(mask)
    
    fig_name = f"figures/density_A{atwood}_{p_type}_B{b_max}.pdf"
    fig, ax = plt.subplots()
    im = ax.imshow(final_rho, origin="lower", cmap="coolwarm", extent=[-0.5, 0.5, -1.0, 1.0])
    plt.colorbar(im, ax=ax, label="Density")
    ax.set_title(f"A={atwood} | {p_type.capitalize()} | B={b_max}")
    plt.savefig(fig_name)
    plt.close(fig)
    
    return {
        "atwood": atwood,
        "protocol": p_type,
        "b_max": b_max,
        "betti_0": b0,
        "betti_1": b1
    }

def generate_massive_dataset():
    Path("figures").mkdir(exist_ok=True)
    Path("manuscript").mkdir(exist_ok=True)
    
    atwoods = [0.1, 0.25, 0.5]
    b_maxes = [0.0, 0.25, 0.5, 0.75, 1.0]
    p_types = ["static", "delayed", "pulse", "ramp_hold_decay"]
    
    sweep_params = list(itertools.product(atwoods, b_maxes, p_types))
    
    results = []
    with ProcessPoolExecutor() as executor:
        for res in executor.map(run_single_simulation, sweep_params):
            results.append(res)
            print(f"Completed: A={res['atwood']}, {res['protocol']}, B={res['b_max']}")
            
    df = pd.DataFrame(results)
    df.to_csv("manuscript/massive_topology_results.csv", index=False)

if __name__ == "__main__":
    generate_massive_dataset()