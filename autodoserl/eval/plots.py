"""Visualization functions for glucose traces and metric comparisons."""

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from autodoserl.eval.metrics import GlycemicMetrics


def plot_glucose_trace(
    bg_values: np.ndarray,
    insulin_values: np.ndarray | None = None,
    title: str = "Blood Glucose Trace",
    sample_time_min: int = 5,
    save_path: str | None = None,
    ax: plt.Axes | None = None,
) -> plt.Figure | None:
    """Plot a single glucose trace with target range shading.

    Args:
        bg_values: Array of BG readings (mg/dL).
        insulin_values: Optional array of insulin doses.
        title: Plot title.
        sample_time_min: Minutes between samples.
        save_path: If provided, save figure to this path.
        ax: Optional matplotlib Axes to plot on.

    Returns:
        Figure if ax is None, else None.
    """
    time_hours = np.arange(len(bg_values)) * sample_time_min / 60.0

    if ax is None:
        fig, axes = plt.subplots(
            2 if insulin_values is not None else 1, 1,
            figsize=(12, 6), sharex=True,
            gridspec_kw={"height_ratios": [3, 1]} if insulin_values is not None else None,
        )
        if insulin_values is not None:
            ax_bg, ax_ins = axes
        else:
            ax_bg = axes
            ax_ins = None
        created_fig = True
    else:
        ax_bg = ax
        ax_ins = None
        fig = ax.figure
        created_fig = False

    # BG trace
    ax_bg.plot(time_hours, bg_values, color="#2196F3", linewidth=1.5, label="CGM")

    # Target range shading
    ax_bg.axhspan(70, 180, alpha=0.1, color="green", label="Target (70-180)")
    ax_bg.axhline(70, color="red", linestyle="--", alpha=0.5, linewidth=0.8)
    ax_bg.axhline(180, color="orange", linestyle="--", alpha=0.5, linewidth=0.8)
    ax_bg.axhline(54, color="darkred", linestyle=":", alpha=0.5, linewidth=0.8)

    ax_bg.set_ylabel("Blood Glucose (mg/dL)")
    ax_bg.set_title(title)
    ax_bg.set_ylim(20, 400)
    ax_bg.legend(loc="upper right")
    ax_bg.grid(True, alpha=0.3)

    # Insulin trace
    if insulin_values is not None and ax_ins is not None:
        ax_ins.bar(
            time_hours[:len(insulin_values)],
            insulin_values,
            width=sample_time_min / 60.0 * 0.8,
            color="#FF9800",
            alpha=0.7,
        )
        ax_ins.set_ylabel("Insulin (U)")
        ax_ins.set_xlabel("Time (hours)")
        ax_ins.grid(True, alpha=0.3)

    if created_fig:
        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        return fig
    return None


def plot_comparison(
    metrics_dict: dict[str, list[GlycemicMetrics]],
    save_path: str | None = None,
) -> plt.Figure:
    """Create a comparison bar chart of key metrics across controllers.

    Args:
        metrics_dict: Dict mapping controller name → list of GlycemicMetrics.
        save_path: If provided, save figure to this path.

    Returns:
        Matplotlib Figure.
    """
    metric_names = ["TIR (%)", "TBR (%)", "TAR (%)", "Mean BG", "CV (%)"]
    extractors = [
        lambda m: m.tir,
        lambda m: m.tbr,
        lambda m: m.tar,
        lambda m: m.mean_bg,
        lambda m: m.cv,
    ]

    controllers = list(metrics_dict.keys())
    n_metrics = len(metric_names)
    n_controllers = len(controllers)

    fig, axes = plt.subplots(1, n_metrics, figsize=(4 * n_metrics, 5))

    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0"]

    for i, (name, extract) in enumerate(zip(metric_names, extractors)):
        ax = axes[i]
        for j, ctrl in enumerate(controllers):
            values = [extract(m) for m in metrics_dict[ctrl]]
            mean_val = np.mean(values)
            std_val = np.std(values)
            ax.bar(
                j, mean_val,
                yerr=std_val,
                color=colors[j % len(colors)],
                alpha=0.8,
                capsize=5,
            )
        ax.set_title(name)
        ax.set_xticks(range(n_controllers))
        ax.set_xticklabels(controllers, rotation=45, ha="right")
        ax.grid(True, alpha=0.3, axis="y")

    # Add targets for TIR and TBR
    axes[0].axhline(70, color="green", linestyle="--", alpha=0.5, label="Target >70%")
    axes[1].axhline(4, color="red", linestyle="--", alpha=0.5, label="Target <4%")

    plt.suptitle("Controller Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")

    return fig
