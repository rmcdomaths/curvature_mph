"""Shared survival panels for dendritic-spine publication comparisons."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import numpy as np
from matplotlib.axes import Axes
from matplotlib.ticker import MaxNLocator
from figures.ds.style import HUMAN_ANNOTATION_COLOR, HUMAN_ANNOTATION_FILL

def plot_human_annotation_region(
    ax: Axes,
    human_spine_counts: Sequence[int],
) -> None:
    """Show the observed human-count range and every individual annotation."""
    counts = tuple(int(count) for count in human_spine_counts)
    if not counts:
        return
    if min(counts) < max(counts):
        ax.axvspan(
            min(counts),
            max(counts),
            facecolor=HUMAN_ANNOTATION_FILL,
            edgecolor="none",
            zorder=0.5,
        )
    for count in counts:
        ax.axvline(
            count,
            color=HUMAN_ANNOTATION_COLOR,
            linestyle="--",
            linewidth=0.5,
            alpha=0.95,
            zorder=3,
        )

    ax.scatter(
        counts,
        np.ones(len(counts)),
        transform=ax.get_xaxis_transform(),
        marker="v",
        s=8,
        color=HUMAN_ANNOTATION_COLOR,
        linewidths=0,
        clip_on=False,
        zorder=4,
    )


def style_comparison_axis(
    ax: Axes,
    *,
    max_threshold: int,
    show_xlabel: bool,
    show_ylabel: bool,
    fontsize: float = 8.0,
) -> None:
    ax.set_xlim(0, max_threshold)
    ax.set_ylim(0, 1.02)
    ax.set_yticks((0.0, 0.5, 1.0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.grid(axis="y", color="0.85", linewidth=0.5, zorder=0)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=fontsize,
        length=2.5,
        width=0.55,
        pad=1.5,
    )
    ax.tick_params(axis="x", labelbottom=show_xlabel)
    if show_xlabel:
        ax.set_xlabel(
            r"Component-count threshold $\xi$",
            fontsize=fontsize,
            labelpad=2.5,
        )
    if show_ylabel:
        ax.set_ylabel(
            r"Fraction with $\geq \xi$ components",
            fontsize=fontsize,
            labelpad=2.5,
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine_name in ("bottom", "left"):
        ax.spines[spine_name].set_color("0.25")
        ax.spines[spine_name].set_linewidth(0.55)


def cohort_comparison_axis_maxima(
    observed_maxima: Mapping[str, int],
) -> dict[str, int]:
    """Use common 0–40 count axes except d000 (0–100), expanding to retain tails."""
    other_maximum = max(
        (count for file_num, count in observed_maxima.items() if file_num != "d000"),
        default=0,
    )
    common_limit = max(40, 10 * ((other_maximum + 10) // 10))
    return {
        file_num: max(100, 10 * ((count + 10) // 10))
        if file_num == "d000" else common_limit
        for file_num, count in observed_maxima.items()
    }
