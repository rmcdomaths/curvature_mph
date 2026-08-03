import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from tda.vectorizations import TVectorize


def hilbert_decay(
    hilbert_matrix: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Return the fraction of Hilbert-matrix entries at least each threshold."""
    matrix = np.asarray(hilbert_matrix)
    if matrix.size == 0:
        raise ValueError("hilbert matrix is empty")

    thresholds = np.asarray(thresholds)
    if thresholds.ndim != 1:
        raise ValueError("thresholds must be a one-dimensional array")

    return np.asarray(
        [np.mean(matrix >= threshold) for threshold in thresholds],
        dtype=float,
    )


def format_value(value):
    return f"{float(value):.2f}".rstrip("0").rstrip(".")

def count_spines_from_hilbert_matrix(t_vectorize: TVectorize, percentage: float, degree=0):
    if t_vectorize.vectorization_specification.vectorization_type != 'hilbert_matrix':
        raise ValueError("Spine counts require a hilbert_matrix vectorization")
    if not 0 < percentage <= 1:
        raise ValueError("percentage must be greater than 0 and at most 1")

    values = np.asarray(t_vectorize.computed[degree]).ravel()
    if values.size == 0:
        raise ValueError("hilbert matrix is empty")

    kth_largest = np.sort(values)[values.size - int(np.ceil(percentage * values.size))]
    return int(np.floor(kth_largest))

def plot_hilbert_decay(
    t_vectorize: TVectorize,
    max_threshold,
    ax=None,
    degrees=None,
    count_spines_percentage=None,
    plot_average_spine_count=True,
    marker_size=3,
    save=False,
    save_dir=None,
    dpi=300,
    **plot_kwargs,
):
    if t_vectorize.vectorization_specification.vectorization_type != 'hilbert_matrix':
        raise ValueError("Hilbert threshold decay plots require a hilbert_matrix vectorization")

    hilbert_matrices = t_vectorize.computed
    hilbert_params = t_vectorize.vectorization_specification
    t_bio_data = t_vectorize.t_mph.t_filtration.t_bio_data
    filtration_name = t_vectorize.t_mph.t_filtration.filtration_specification.name()
    degrees = hilbert_params.degrees if degrees is None else degrees
    thresholds = np.asarray(range(1, int(max_threshold) + 1))

    if ax is None:
        fig, ax = plt.subplots(figsize=(4.5, 3.2), constrained_layout=True)
    else:
        fig = ax.get_figure()

    plot_kwargs.setdefault("color", "#1f77b4")
    plot_kwargs.setdefault("linewidth", 1.4)
    plot_kwargs.setdefault("marker", "o")
    plot_kwargs.setdefault("markersize", marker_size)
    line_zorder = plot_kwargs.setdefault("zorder", 2)
    vertical_line_zorder = line_zorder - 1 if isinstance(line_zorder, (int, float)) else 1

    for degree in degrees:
        matrix = np.asarray(hilbert_matrices[degree])
        decay = hilbert_decay(matrix, thresholds)
        ax.plot(
            thresholds,
            decay,
            label=f"degree {degree}" if len(degrees) > 1 else None,
            **plot_kwargs,
        )

    if count_spines_percentage is not None:
        ax.axvline(
            x=count_spines_from_hilbert_matrix(t_vectorize, count_spines_percentage, degree=degrees[0]),
            color='black',
            linestyle=':',
            linewidth=1,
            label='counted spines',
            zorder=vertical_line_zorder,
        )

    #add spine counts for tds - this does not feel like a clean implementation but I do not know how to avoid it
    if hasattr(t_vectorize.t_mph.t_filtration.t_bio_data, "spine_counts"):
        spine_counts = t_vectorize.t_mph.t_filtration.t_bio_data.spine_counts
        for i, x_pos in enumerate(spine_counts):
            ax.axvline(
                x=x_pos,
                linestyle='--',
                color='#e69f00',
                linewidth=1,
                alpha=0.8,
                label = "human spine counts" if i == 0 else None,
                zorder=vertical_line_zorder
            )

        if len(spine_counts) > 0 and plot_average_spine_count:
            ax.axvline(
                x=sum(spine_counts)/len(spine_counts),
                color='grey',
                linestyle='--',
                linewidth=1,
                alpha=0.8,
                label='avg human spine count',
                zorder=vertical_line_zorder
            )

    ax.set_xlabel("Hilbert value threshold")
    ax.set_ylabel("Fraction of Hilbert values >= threshold")
    ax.set_ylim(bottom=0, top=1.05)
    ax.set_xlim(0, max_threshold)
    ax.set_title(
        f"{t_bio_data.file_num} {filtration_name}\n"
        f"distance=({format_value(hilbert_params.distance_range[0])}, {format_value(hilbert_params.distance_range[1])}); "
        f"curvature=({format_value(hilbert_params.curvature_range[0])}, {format_value(hilbert_params.curvature_range[1])})",
        fontsize=10,
    )
    ax.tick_params(labelsize=8)
    ax.grid(True, linewidth=0.3, alpha=0.35)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(frameon=False, fontsize=9, loc="upper right")

    if save:
        output_dir = t_bio_data.save_dir if save_dir is None else Path(save_dir)
        save_path = output_dir / f"{t_vectorize._vectorization_filename('hilbert_decay')}.png"
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight")
        print(f"Hilbert threshold decay plot saved to {save_path}")

    return ax
