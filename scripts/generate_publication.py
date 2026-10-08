import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import pandas as pd
from optimization.schedule_optimizer import TopologyOptimizer

def run_reproducible_pipeline():
    manuscript_dir = "../manuscript"
    figures_dir = "../figures"
    os.makedirs(manuscript_dir, exist_ok=True)
    os.makedirs(figures_dir, exist_ok=True)
    
    print("Running Pipeline:")
    optimizer = TopologyOptimizer(atwood_number=0.5, time_steps=20)
    history_df = optimizer.run_optimization(num_nodes=5)
    csv_path = os.path.join(manuscript_dir, "massive_topology_results.csv")
    history_df = history_df.sort_values(by="cost", ascending=True)
    history_df.to_csv(csv_path, index=False)
    print(f"Success: Wrote {len(history_df)} optimizations to {csv_path}")
    print("\nTop Magnetic Schedules:")
    print(history_df.head(3).to_markdown())

if __name__ == "__main__":
    run_reproducible_pipeline()
