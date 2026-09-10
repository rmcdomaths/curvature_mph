"""Shared survival panels for dendritic-spine publication comparisons."""

from __future__ import annotations

from collections.abc import Sequence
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
) -> None:
    ax.set_xlim(0, max_threshold)
    ax.set_ylim(0, 1.02)
    ax.set_yticks((0.0, 0.5, 1.0))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.grid(axis="y", color="0.85", linewidth=0.35, zorder=0)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=6.5,
        length=2.5,
        width=0.55,
        pad=1.5,
    )
    ax.tick_params(axis="x", labelbottom=show_xlabel)
    if show_xlabel:
        ax.set_xlabel(
            r"Component-count threshold $\xi$",
            fontsize=7.25,
            labelpad=2.5,
        )
    if show_ylabel:
        ax.set_ylabel(
            r"Fraction with $\geq \xi$ components",
            fontsize=7.25,
            labelpad=2.5,
        )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine_name in ("bottom", "left"):
        ax.spines[spine_name].set_color("0.25")
        ax.spines[spine_name].set_linewidth(0.55)
