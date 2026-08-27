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
