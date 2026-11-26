"""
Publication figure generation suite for RT-MHD topology control.

Generates:
1. All 60 physical density field snapshots: figures/density_A{a}_{schedule}_B{b}.pdf
2. Multi-panel topological & mixing phase diagram: figures/fig_topology_phase_diagram.pdf
3. Time-dependent magnetic schedule waveforms & performance comparison: figures/fig_schedule_comparison.pdf
4. Multi-objective Pareto optimization trade-off plot: figures/fig_pareto_optimization.pdf
"""

from __future__ import annotations

import ast
import os
import sys
from typing import Sequence, Tuple

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from solver_interface.mhd_solver import MHDConfig, MHDSolver, evaluate_schedule


PROTOCOL_LABELS = {
    "static": "Static",
    "delayed": "Delayed",
    "pulse": "Pulse",
    "ramp_hold_decay": "Ramp-Hold-Decay",
    "no_field": "No Field",
    "optimized": "Optimized",
}

PROTOCOL_COLORS = {
    "static": "#1f77b4",
    "delayed": "#ff7f0e",
    "pulse": "#2ca02c",
    "ramp_hold_decay": "#9467bd",
    "no_field": "#7f7f7f",
    "optimized": "#d62728",
}

PROTOCOL_MARKERS = {
    "static": "o",
    "delayed": "s",
    "pulse": "^",
    "ramp_hold_decay": "D",
}


def _apply_publication_style() -> None:
    style_path = os.path.join(PROJECT_ROOT, "configs", "publication.mplstyle")
    if os.path.isfile(style_path):
        plt.style.use(style_path)


def plot_topology_phase_diagram(
    sweep_df: pd.DataFrame,
    figures_dir: str,
) -> str:
    """
    Generate multi-panel plot showing total topological complexity (beta_0 + beta_1)
    and integral mixing width W vs B_max across protocols and Atwood numbers.
    """
    atwood_values = sorted(sweep_df["atwood"].unique())
    protocols = ["static", "delayed", "pulse", "ramp_hold_decay"]

    fig, axes = plt.subplots(
        2,
        len(atwood_values),
        figsize=(7.2, 4.4),
        sharex=True,
    )
    if len(atwood_values) == 1:
        axes = np.array([[axes[0]], [axes[1]]])

    for col_idx, atwood in enumerate(atwood_values):
        sub_a = sweep_df[sweep_df["atwood"] == atwood]
        ax_top = axes[0, col_idx]
        ax_bot = axes[1, col_idx]

        for proto in protocols:
            sub_p = sub_a[sub_a["protocol"] == proto].sort_values("b_max")
            if sub_p.empty:
                continue
            b_vals = sub_p["b_max"].to_numpy()
            total_betti = (sub_p["betti_0"] + sub_p["betti_1"]).to_numpy()
            mix_width = sub_p["mixing_width"].to_numpy()

            ax_top.plot(
                b_vals,
                total_betti,
                marker=PROTOCOL_MARKERS.get(proto, "o"),
                color=PROTOCOL_COLORS.get(proto, "#333333"),
                linewidth=1.3,
                markersize=4.0,
                label=PROTOCOL_LABELS.get(proto, proto),
            )
            ax_bot.plot(
                b_vals,
                mix_width,
                marker=PROTOCOL_MARKERS.get(proto, "o"),
                color=PROTOCOL_COLORS.get(proto, "#333333"),
                linewidth=1.3,
                markersize=4.0,
                label=PROTOCOL_LABELS.get(proto, proto),
            )

        ax_top.set_title(rf"$\mathcal{{A}} = {atwood:.2g}$")
        ax_top.grid(True, linestyle=":", alpha=0.4)
        ax_bot.grid(True, linestyle=":", alpha=0.4)
        ax_bot.set_xlabel(r"Peak Field $B_{\max}$")

        if col_idx == 0:
            ax_top.set_ylabel(r"Topological Complexity $\beta_0 + \beta_1$")
            ax_bot.set_ylabel(r"Mixing Width $W$")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="upper center",
            ncol=4,
            bbox_to_anchor=(0.5, 1.03),
            frameon=False,
        )

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    out_path = os.path.join(figures_dir, "fig_topology_phase_diagram.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def _parse_nodes(raw_val) -> Tuple[float, ...]:
    if isinstance(raw_val, (tuple, list, np.ndarray)):
        return tuple(float(x) for x in raw_val)
    if isinstance(raw_val, str):
        import re
        matches = re.findall(r"[-+]?\d*\.\d+|\d+", raw_val.replace("np.float64", ""))
        if matches:
            return tuple(float(x) for x in matches)
    return (0.75,) * 5


def plot_schedule_comparison(
    comparison_df: pd.DataFrame,
    figures_dir: str,
    b_max: float = 0.75,
) -> str:
    """
    Generate two-panel figure showing time-dependent magnetic field waveforms B(t)
    alongside cumulative topological complexity and objective cost.
    """
    fig, (ax_wave, ax_bar) = plt.subplots(1, 2, figsize=(7.2, 3.0))

    t_grid = np.linspace(0.0, 1.0, 200)
    wave_protocols = ["static", "delayed", "pulse", "ramp_hold_decay", "optimized"]

    opt_nodes = None
    if "schedule_name" in comparison_df.columns:
        opt_rows = comparison_df[comparison_df["schedule_name"] == "optimized"]
        if not opt_rows.empty:
            opt_nodes = _parse_nodes(opt_rows.iloc[0]["b_schedule"])

    for proto in wave_protocols:
        if proto == "optimized":
            nodes = opt_nodes if opt_nodes is not None else (0.15, 0.65, 0.75, 0.6, 0.45)
            b_curve = [
                evaluate_schedule(float(t), b_max=max(nodes), schedule="custom", t_end=1.0, custom_nodes=nodes)
                for t in t_grid
            ]
            linestyle = "-"
            linewidth = 2.0
        else:
            b_curve = [
                evaluate_schedule(float(t), b_max=b_max, schedule=proto, t_end=1.0)
                for t in t_grid
            ]
            linestyle = "--" if proto in ("delayed", "pulse") else "-"
            linewidth = 1.4

        ax_wave.plot(
            t_grid,
            b_curve,
            label=PROTOCOL_LABELS.get(proto, proto),
            color=PROTOCOL_COLORS.get(proto, "#333333"),
            linestyle=linestyle,
            linewidth=linewidth,
        )

    ax_wave.set_xlabel(r"Normalized Time $t / T$")
    ax_wave.set_ylabel(r"Magnetic Field Amplitude $B(t)$")
    ax_wave.set_title("Actuation Waveforms")
    ax_wave.set_xlim(0.0, 1.0)
    ax_wave.set_ylim(-0.03, max(1.05, b_max * 1.25))
    ax_wave.grid(True, linestyle=":", alpha=0.4)
    ax_wave.legend(loc="upper right", fontsize=7)

    # Panel B: Cost & Cumulative Betti comparison
    df_sorted = comparison_df.sort_values("cost", ascending=True).reset_index(drop=True)
    names = [PROTOCOL_LABELS.get(str(s), str(s)) for s in df_sorted["schedule_name"]]
    x_pos = np.arange(len(names))
    width = 0.38

    bars1 = ax_bar.bar(
        x_pos - width / 2.0,
        df_sorted["total_betti"].to_numpy(),
        width=width,
        color="#1f77b4",
        alpha=0.85,
        label=r"Cumulative $\sum(\beta_0+\beta_1)$",
    )
    bars2 = ax_bar.bar(
        x_pos + width / 2.0,
        df_sorted["cost"].to_numpy(),
        width=width,
        color="#d62728",
        alpha=0.85,
        label=r"Composite Cost $J(B)$",
    )
    _ = (bars1, bars2)

    ax_bar.set_xticks(x_pos)
    ax_bar.set_xticklabels(names, rotation=25, ha="right", fontsize=7.5)
    ax_bar.set_ylabel("Metric Value")
    ax_bar.set_title("Topology & Cost Comparison")
    ax_bar.grid(True, axis="y", linestyle=":", alpha=0.4)
    ax_bar.legend(loc="upper left", fontsize=7)

    fig.tight_layout()
    out_path = os.path.join(figures_dir, "fig_schedule_comparison.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_pareto_optimization(
    opt_df: pd.DataFrame,
    comparison_df: pd.DataFrame,
    figures_dir: str,
) -> str:
    """
    Generate scatter plot of magnetic energy E_B vs cumulative topological complexity
    across all candidate schedules in optimization_results.csv and baseline protocols.
    """
    fig, ax = plt.subplots(figsize=(4.6, 3.4))

    sc = ax.scatter(
        opt_df["energy_used"],
        opt_df["total_betti"],
        c=opt_df["cost"],
        cmap="viridis_r",
        s=32,
        alpha=0.8,
        edgecolors="none",
        label="DE Candidate Schedules",
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label(r"Composite Objective Cost $J(B)$", fontsize=8)

    # Highlight optimal candidate from DE history
    best_row = opt_df.sort_values("cost", ascending=True).iloc[0]
    ax.scatter(
        [best_row["energy_used"]],
        [best_row["total_betti"]],
        color="#d62728",
        marker="*",
        s=130,
        edgecolors="black",
        linewidths=0.6,
        zorder=5,
        label="Optimal Schedule",
    )

    # Overlay canonical baselines
    if not comparison_df.empty:
        baselines = comparison_df[comparison_df["schedule_name"] != "optimized"]
        for _, row in baselines.iterrows():
            sname = str(row["schedule_name"])
            ax.scatter(
                [row["energy_used"]],
                [row["total_betti"]],
                color=PROTOCOL_COLORS.get(sname, "#333333"),
                marker="D",
                s=42,
                edgecolors="black",
                linewidths=0.6,
                zorder=4,
            )
            ax.annotate(
                PROTOCOL_LABELS.get(sname, sname),
                (float(row["energy_used"]), float(row["total_betti"])),
                textcoords="offset points",
                xytext=(4, 3),
                fontsize=6.5,
            )

    ax.set_xlabel(r"Magnetic Actuation Energy $E_B = \int_0^T B(t)^2\,dt$")
    ax.set_ylabel(r"Cumulative Topological Complexity $\sum_k (\beta_0 + \beta_1)$")
    ax.set_title("Energy-Topology Trade-off Landscape")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    out_path = os.path.join(figures_dir, "fig_pareto_optimization.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def generate_all_figures(
    resolution: Tuple[int, int] = (128, 128),
    seed: int = 42,
    target_time: float = 0.9,
    atwood_numbers: Sequence[float] = (0.1, 0.25, 0.5),
    schedules: Sequence[str] = ("static", "delayed", "pulse", "ramp_hold_decay"),
    b_strengths: Sequence[float] = (0.0, 0.25, 0.5, 0.75, 1.0),
) -> None:
    """
    Generate all 60 physical density snapshot PDFs and the 3 analytical summary
    publication figures in figures/.
    """
    _apply_publication_style()

    figures_dir = os.path.join(PROJECT_ROOT, "figures")
    manuscript_dir = os.path.join(PROJECT_ROOT, "manuscript")
    os.makedirs(figures_dir, exist_ok=True)

    total_snapshots = len(atwood_numbers) * len(schedules) * len(b_strengths)
    print(f"Generating {total_snapshots} physical RT-MHD density figures at resolution {resolution}...")

    # Precompute all 60 density fields in a single sweep (caching b=0.0 across schedules per Atwood number)
    density_cache = {}
    for a in atwood_numbers:
        zero_field_density = None
        for schedule in schedules:
            for b in b_strengths:
                if float(b) == 0.0 and zero_field_density is not None:
                    density_field = zero_field_density
                else:
                    config = MHDConfig(
                        resolution=resolution,
                        atwood_number=float(a),
                        b_field_strength=float(b),
                        b_field_schedule=str(schedule),
                        seed=int(seed),
                    )
                    solver = MHDSolver(config)
                    density_field = solver.generate_density_field(time_t=float(target_time))
                    if float(b) == 0.0:
                        zero_field_density = density_field
                density_cache[(a, schedule, b)] = density_field

    # Render all 60 density PDFs reusing a single Figure/Axes instance for speed
    fig, ax = plt.subplots()
    im = None
    for (a, schedule, b), density_field in density_cache.items():
        if im is None:
            im = ax.imshow(
                density_field,
                extent=[-1, 1, -1, 1],
                origin="lower",
                vmin=0.0,
                vmax=1.0,
            )
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            im.set_data(density_field)

        filename = f"density_A{a}_{schedule}_B{b}.pdf"
        filepath = os.path.join(figures_dir, filename)
        fig.savefig(filepath)
    plt.close(fig)

    # Generate the 3 analytical summary figures from manuscript CSVs (running pipeline if missing)
    sweep_csv = os.path.join(manuscript_dir, "massive_topology_results.csv")
    opt_csv = os.path.join(manuscript_dir, "optimization_results.csv")
    comp_csv = os.path.join(manuscript_dir, "schedule_comparison.csv")

    if not (os.path.isfile(sweep_csv) and os.path.isfile(opt_csv) and os.path.isfile(comp_csv)):
        from scripts.generate_publication import run_reproducible_pipeline

        datasets = run_reproducible_pipeline()
        sweep_df = datasets["parameter_sweep"]
        opt_df = datasets["optimization_history"]
        comp_df = datasets["schedule_comparison"]
    else:
        sweep_df = pd.read_csv(sweep_csv)
        opt_df = pd.read_csv(opt_csv)
        comp_df = pd.read_csv(comp_csv)

    p1 = plot_topology_phase_diagram(sweep_df, figures_dir)
    p2 = plot_schedule_comparison(comp_df, figures_dir)
    p3 = plot_pareto_optimization(opt_df, comp_df, figures_dir)
    print(f"Summary figures exported:\n  - {p1}\n  - {p2}\n  - {p3}")
    print(f"All figures exported to {figures_dir}/")


if __name__ == "__main__":
    generate_all_figures()
