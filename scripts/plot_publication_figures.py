import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
import matplotlib.pyplot as plt
from solver_interface.mhd_solver import MHDSolver, MHDConfig

def generate_all_figures():
    # Dynamically locate the project root
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    
    # Apply the publication style sheet with an absolute path
    style_path = os.path.join(project_root, 'configs', 'publication.mplstyle')
    plt.style.use(style_path)
    
    # Set the figures directory with an absolute path
    figures_dir = os.path.join(project_root, 'figures')
    os.makedirs(figures_dir, exist_ok=True)
    
    atwood_numbers = [0.1, 0.25, 0.5]
    schedules = ["static", "delayed", "pulse", "ramp_hold_decay"]
    b_strengths = [0.0, 0.25, 0.5, 0.75, 1.0]
    
    print(f"Generating {len(atwood_numbers) * len(schedules) * len(b_strengths)} figures:")
    
    for a in atwood_numbers:
        for schedule in schedules:
            for b in b_strengths:
                config = MHDConfig(
                    atwood_number=a,
                    b_field_strength=b,
                    b_field_schedule=schedule,
                    resolution=(1024, 1024)  
                )
                solver = MHDSolver(config)

                density_field = solver.generate_density_field(time_t=0.9)
                fig, ax = plt.subplots()
                im = ax.imshow(density_field, extent=[-1, 1, -1, 1], origin='lower')
                ax.set_xticks([])
                ax.set_yticks([])
                
                filename = f"density_A{a}_{schedule}_B{b}.pdf"
                filepath = os.path.join(figures_dir, filename)
                
                plt.savefig(filepath)
                plt.close(fig)
                
    print(f"All figures exported to {figures_dir}/")

if __name__ == "__main__":
    generate_all_figures()