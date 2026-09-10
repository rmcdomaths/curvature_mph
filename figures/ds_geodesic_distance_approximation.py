"""Plot the concise edge-graph versus exact-geodesic distance audit."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from constants.ds.paths import DS_GEODESIC_DISTANCE_AUDIT_ROOT


DEFAULT_AUDIT_DIR = DS_GEODESIC_DISTANCE_AUDIT_ROOT / "paper_configuration"


def generate_geodesic_distance_approximation_figure(
    *,
    audit_dir: str | Path = DEFAULT_AUDIT_DIR,
    figure_size: tuple[float, float] = (7.1, 2.8),
    dpi: int = 300,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Plot per-dendrite mean and 95th-percentile graph-distance stretch."""
    audit_dir = Path(audit_dir)
    summary_path = audit_dir / "per_dendrite_summary.csv"
    metadata_path = audit_dir / "metadata.json"
    if not summary_path.is_file():
        raise FileNotFoundError(f"Audit summary not found: {summary_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Audit metadata not found: {metadata_path}")

    summary = pd.read_csv(summary_path)
    required_columns = {
        "file_num",
        "mean_relative_stretch",
        "p95_relative_stretch",
    }
    missing_columns = required_columns.difference(summary.columns)
    if missing_columns:
        raise ValueError(
            f"Audit summary is missing columns: {sorted(missing_columns)}"
        )
    if summary.empty:
        raise ValueError("Audit summary is empty.")

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)
    cohort_mean = float(
        metadata["cohort_summary"]["metrics"]["mean_relative_stretch"]["mean"]
    )

    plot_data = summary.sort_values(
        ["mean_relative_stretch", "file_num"]
    ).reset_index(drop=True)
    x_values = np.arange(len(plot_data))
    mean_percent = 100.0 * plot_data["mean_relative_stretch"].to_numpy(float)
    p95_percent = 100.0 * plot_data["p95_relative_stretch"].to_numpy(float)

    style = {
        "font.family": "sans-serif",
        "font.size": 7.0,
        "axes.linewidth": 0.55,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        figure, axis = plt.subplots(
            figsize=figure_size,
            constrained_layout=True,
        )
        axis.vlines(
            x_values,
            mean_percent,
            p95_percent,
            color="#9aa9b5",
            linewidth=1.0,
            zorder=1,
        )
        axis.scatter(
            x_values,
            mean_percent,
            s=20,
            color="#173a5e",
            edgecolor="white",
            linewidth=0.4,
            label="Mean stretch",
            zorder=3,
        )
        axis.scatter(
            x_values,
            p95_percent,
            s=17,
            marker="D",
            color="#a23b72",
            edgecolor="white",
            linewidth=0.4,
            label="95th percentile",
            zorder=3,
        )
        axis.axhline(
            100.0 * cohort_mean,
            color="#007c78",
            linestyle="--",
            linewidth=0.9,
            label="Equal-dendrite mean",
            zorder=2,
        )
        axis.set_xticks(x_values)
        axis.set_xticklabels(plot_data["file_num"], rotation=55, ha="right")
        axis.set_ylabel("Graph-distance overestimate (%)")
        axis.set_xlabel("Dendrite (ordered by mean overestimate)")
        axis.set_title(
            "Edge-graph distance versus exact polyhedral-surface distance",
            loc="left",
            pad=6,
        )
        axis.grid(axis="y", color="0.88", linewidth=0.45, zorder=0)
        axis.spines[["top", "right"]].set_visible(False)
        axis.tick_params(length=2.5, width=0.55)
        axis.legend(frameon=False, ncols=3, loc="upper left")

    png_path = audit_dir / "geodesic_distance_approximation.png"
    pdf_path = audit_dir / "geodesic_distance_approximation.pdf"
    if save:
        audit_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(png_path, dpi=dpi)
        figure.savefig(pdf_path, dpi=dpi)
    if show:
        plt.show()
    if close:
        plt.close(figure)

    return {
        "figure": None if close else figure,
        "png_path": png_path if save else None,
        "pdf_path": pdf_path if save else None,
        "ordered_file_nums": plot_data["file_num"].tolist(),
    }


if __name__ == "__main__":
    result = generate_geodesic_distance_approximation_figure()
    print(f"Saved figure: {result['png_path']}")
    print(f"Saved figure: {result['pdf_path']}")
