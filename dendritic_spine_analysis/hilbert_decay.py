import sys
from pathlib import Path
import matplotlib.pyplot as plt    
import numpy as np

project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from tda.vectorizations import TVectorize

def format_value(value):
    return f"{float(value):.2f}".rstrip("0")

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

def plot_hilbert_decay(t_vectorize: TVectorize, max_threshold, ax=None, degrees=[0],
                        count_spines_percentage=None, save=False, save_dir=None, dpi=300, **plot_kwargs):
    if t_vectorize.vectorization_specification.vectorization_type != 'hilbert_matrix':
        raise ValueError("Hilbert threshold decay plots require a hilbert_matrix vectorization")

    hilbert_matrices = t_vectorize.computed
    hilbert_params = t_vectorize.vectorization_specification
    t_bio_data = t_vectorize.t_mph.t_filtration.t_bio_data
    filtration_name = t_vectorize.t_mph.t_filtration.filtration_specification.name()
    degrees = hilbert_params.degrees if degrees is None else degrees
    thresholds = np.asarray(range(1, int(max_threshold) + 1))

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.get_figure()

    plot_kwargs.setdefault("marker", "o")
    line_zorder = plot_kwargs.setdefault("zorder", 2)
    vertical_line_zorder = line_zorder - 1 if isinstance(line_zorder, (int, float)) else 1

    for degree in degrees:
        matrix = np.asarray(hilbert_matrices[degree])
        ax.plot(thresholds, [np.mean(matrix >= threshold) for threshold in thresholds],
                label=f"Degree {degree}", **plot_kwargs)


    if count_spines_percentage is not None:
        ax.axvline(
            x=count_spines_from_hilbert_matrix(t_vectorize, count_spines_percentage, degree=degrees[0]),
            color='black',
            linestyle=':',
            linewidth=2,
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
                color='orange',
                alpha=1,
                label = "human spine counts" if i == 0 else None,
                zorder=vertical_line_zorder
            )

        ax.axvline(
            x=sum(spine_counts)/len(spine_counts),
            color='grey',
            linewidth=2,
            label='avg human spine count',
            zorder=vertical_line_zorder
        )

    ax.set_xlabel("Threshold")
    ax.set_ylabel("Relative frequency at or above threshold")
    ax.set_ylim(bottom=0, top=1.05)
    ax.set_xlim(0,max_threshold)
    ax.set_title(
        f"{t_bio_data.file_num}_{filtration_name}\n"
        f"distance=({format_value(hilbert_params.distance_range[0])},{format_value(hilbert_params.distance_range[1])}), curvature=({format_value(hilbert_params.curvature_range[0])}, {format_value(hilbert_params.curvature_range[1])}), "
    )
    ax.legend()

    if save:
        output_dir = t_bio_data.save_dir if save_dir is None else Path(save_dir)
        save_path = output_dir / f"{t_vectorize._vectorization_filename("hilbert_decay")}.png"
        fig.savefig(save_path, dpi=dpi)
        print(f"Hilbert threshold decay plot saved to {save_path}")

    return ax
