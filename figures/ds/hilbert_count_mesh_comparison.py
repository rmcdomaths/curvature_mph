"""Compare Hilbert-count survival curves across dendritic-spine mesh types."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import multipers as mp
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


from constants.data_file_information import DSFiles
from constants.ds.hilbert_count_config import (
    PAPER_HILBERT_COUNT_CONFIGURATION,
    PAPER_MESH_COMPARISON_PRINCIPAL_RADII,
)
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR,
    DS_MINIMAL_PRESENTATIONS_ROOT,
    DS_PUBLICATION_FIGURES_DIR,
)
from figures.ds.style import COMPARISON_STYLE, HUMAN_ANNOTATION_COLOR
from figures.ds.survival_panels import (
    cohort_comparison_axis_maxima,
    plot_human_annotation_region,
    style_comparison_axis,
)
from preprocess.bio_data import TDS
from scripts.ds.hilbert_count import count_survival_function
from scripts.ds.curvature_range_from_saved_percentiles import (
    curvature_range_from_saved_percentiles,
)
from scripts.ds.hilbert_matrix_from_saved_minpres import (
    HILBERT_DEGREE,
    hilbert_matrix_from_saved_minpres,
)
from scripts.ds.precompute_minimal_presentations import minimal_presentation_directory


MESH_TYPES = ("original", "smooth", "smooth_resized")
DEFAULT_DENDRITE_FILE_NUMS = DSFiles.LARGE_FILE_NUMS
DEFAULT_PRINCIPAL_RADIUS_BY_MESH = PAPER_MESH_COMPARISON_PRINCIPAL_RADII
MESH_STYLE = {
    "original": {"color": "#173a5e", "linestyle": "-"},
    "smooth": {"color": "#7a5195", "linestyle": "--"},
    "smooth_resized": {"color": "#4b7f52", "linestyle": ":"},
}
MESH_LABEL = {
    "original": "Original",
    "smooth": "Smooth",
    "smooth_resized": "Smooth resized",
}
HILBERT_DEGREE = 0


def _validated_principal_radii(
    principal_radius_by_mesh: Mapping[str, int],
) -> dict[str, int]:
    if set(principal_radius_by_mesh) != set(MESH_TYPES):
        raise ValueError(
            "principal_radius_by_mesh must contain exactly original, smooth, "
            "and smooth_resized."
        )

    validated = {}
    for mesh_type in MESH_TYPES:
        radius = principal_radius_by_mesh[mesh_type]
        if isinstance(radius, bool) or not float(radius).is_integer() or radius < 1:
            raise ValueError(f"Principal radius for {mesh_type!r} must be positive.")
        validated[mesh_type] = int(radius)
    return validated


def generate_mesh_type_survival_comparison(
    *,
    data_dir: str | Path,
    file_nums: Sequence[str] = DEFAULT_DENDRITE_FILE_NUMS,
    principal_radius_by_mesh: Mapping[str, int] = (
        DEFAULT_PRINCIPAL_RADIUS_BY_MESH
    ),
    distance_filtration: str = (
        PAPER_HILBERT_COUNT_CONFIGURATION.distance_filtration
    ),
    curvature_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.curvature_type,
    curvature_filtration: str = (
        PAPER_HILBERT_COUNT_CONFIGURATION.curvature_filtration
    ),
    distance_range: Sequence[float] = (
        PAPER_HILBERT_COUNT_CONFIGURATION.min_dist,
        PAPER_HILBERT_COUNT_CONFIGURATION.max_dist,
    ),
    curvature_percentiles: Sequence[float] = (
        PAPER_HILBERT_COUNT_CONFIGURATION.lower_percentile,
        PAPER_HILBERT_COUNT_CONFIGURATION.upper_percentile,
    ),
    hilbert_resolution: Sequence[int] = (
        PAPER_HILBERT_COUNT_CONFIGURATION.hilbert_resolution
    ),
    exclude_flagged_spine_annotations: bool = (
        PAPER_HILBERT_COUNT_CONFIGURATION.exclude_flagged_spine_annotations
    ),
    survival_max_threshold: int | None = None,
    columns: int = 4,
    minimal_presentation_root: str | Path = DS_MINIMAL_PRESENTATIONS_ROOT,
    curvature_percentiles_dir: str | Path = DS_CURVATURE_PERCENTILES_DIR,
    publication_save_dir: str | Path | None = None,
    figure_size: tuple[float, float] = (7.0, 9.5),
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Compare mesh-specific survival curves across the full dendrite cohort."""
    selected_file_nums = tuple(file_nums)
    principal_radii = _validated_principal_radii(principal_radius_by_mesh)
    if isinstance(columns, bool) or not float(columns).is_integer() or columns < 1:
        raise ValueError("columns must be a positive integer.")
    columns = int(columns)
    if curvature_filtration not in {"superlevel", "sublevel"}:
        raise ValueError(
            "curvature_filtration must be either 'superlevel' or 'sublevel'."
        )

    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")
    minimal_presentation_root = Path(minimal_presentation_root)
    curvature_percentiles_dir = Path(curvature_percentiles_dir)
    if publication_save_dir is None:
        publication_save_dir = DS_PUBLICATION_FIGURES_DIR
    publication_save_dir = Path(publication_save_dir)

    curvature_data = {}
    for mesh_type in MESH_TYPES:
        curvature_data[mesh_type] = curvature_range_from_saved_percentiles(
            mesh_type=mesh_type,
            principal_radius=principal_radii[mesh_type],
            curvature_type=curvature_type,
            curvature_percentiles=curvature_percentiles,
            curvature_percentiles_dir=curvature_percentiles_dir,
        )

    loaded = {}
    for file_num in selected_file_nums:
        loaded[file_num] = {}
        for mesh_type in MESH_TYPES:
            curvature_range, curvature_percentiles_path = curvature_data[mesh_type]
            presentation_dir = minimal_presentation_directory(
                minimal_presentation_root,
                distance_filtration=distance_filtration,
                curvature_type=curvature_type,
                curvature_filtration=curvature_filtration,
                mesh_type=mesh_type,
                principal_radius=principal_radii[mesh_type],
            )
            tds = TDS(
                file_num=file_num,
                data_dir=data_dir,
                save_dir=presentation_dir,
                mesh_type=mesh_type,
                principal_radius=principal_radii[mesh_type],
                exclude_flagged_spine_annotations=exclude_flagged_spine_annotations,
                load_obj=False,
            )
            loaded[file_num][mesh_type] = {
                "file_num": file_num,
                "human_spine_counts": tuple(int(count) for count in tds.spine_counts),
                "minimal_presentation_path": presentation_dir / f"{tds.file_num}_minpres.pkl",
                "hilbert_matrix": hilbert_matrix_from_saved_minpres(
                    tds,
                    distance_filtration=distance_filtration,
                    curvature_type=curvature_type,
                    curvature_filtration=curvature_filtration,
                    distance_range=distance_range,
                    curvature_range=curvature_range,
                    hilbert_resolution=hilbert_resolution,
                ),
            }

        annotation_sets = {
            sample["human_spine_counts"] for sample in loaded[file_num].values()
        }
        if len(annotation_sets) != 1:
            raise ValueError(
                f"Human annotations differ by mesh type for {file_num}."
            )

    observed_maxima = {
        file_num: max(
            max(
                int(np.max(loaded[file_num][mesh_type]["hilbert_matrix"]))
                for mesh_type in MESH_TYPES
            ),
            max(loaded[file_num][MESH_TYPES[0]]["human_spine_counts"]),
        )
        for file_num in selected_file_nums
    }
    observed_maximum = max(observed_maxima.values())
    automatic_threshold = survival_max_threshold is None
    if automatic_threshold:
        survival_max_threshold = observed_maximum + 1
    elif (
        isinstance(survival_max_threshold, bool)
        or not float(survival_max_threshold).is_integer()
        or survival_max_threshold < 1
    ):
        raise ValueError("survival_max_threshold must be a positive integer or None.")
    survival_max_threshold = int(survival_max_threshold)
    separate_d000_axis = (
        automatic_threshold
        and set(selected_file_nums) == set(DSFiles.LARGE_FILE_NUMS)
    )
    axis_maxima = (
        cohort_comparison_axis_maxima(observed_maxima)
        if separate_d000_axis
        else {file_num: survival_max_threshold for file_num in selected_file_nums}
    )
    if separate_d000_axis:
        survival_max_threshold = max(axis_maxima.values())
    thresholds = np.arange(1, survival_max_threshold + 1, dtype=int)
    survival_curves = {
        file_num: {
            mesh_type: count_survival_function(
                loaded[file_num][mesh_type]["hilbert_matrix"],
                thresholds,
            )
            for mesh_type in MESH_TYPES
        }
        for file_num in selected_file_nums
    }

    style = {**COMPARISON_STYLE, "font.size": 9.0}
    with plt.rc_context(style):
        rows = int(np.ceil(len(selected_file_nums) / columns))
        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=figure_size,
            sharex=False,
            sharey=True,
            squeeze=False,
        )
        flat_axes = axes.ravel()
        for ax, file_num in zip(flat_axes, selected_file_nums, strict=False):
            human_spine_counts = loaded[file_num][MESH_TYPES[0]]["human_spine_counts"]
            plot_human_annotation_region(ax, human_spine_counts)
            for mesh_type in MESH_TYPES:
                ax.plot(
                    thresholds,
                    survival_curves[file_num][mesh_type],
                    color=MESH_STYLE[mesh_type]["color"],
                    linestyle=MESH_STYLE[mesh_type]["linestyle"],
                    label=MESH_LABEL[mesh_type],
                    zorder=4,
                )
            style_comparison_axis(
                ax,
                max_threshold=axis_maxima[file_num],
                show_xlabel=False,
                show_ylabel=False,
                fontsize=9.0,
            )
            if separate_d000_axis and file_num != "d000":
                ax.xaxis.set_major_locator(
                    MaxNLocator(nbins=4, integer=True, steps=(1, 2, 5, 10))
                )
            ax.set_title(file_num, fontsize=9.0, fontweight="semibold", pad=2)
            if separate_d000_axis and file_num == "d000":
                ax.tick_params(axis="x", labelbottom=True)
                ax.text(
                    0.04, 0.07, "x-axis: 0–100",
                    transform=ax.transAxes, fontsize=8.0, color="0.3",
                )

        for ax in flat_axes[len(selected_file_nums) :]:
            ax.remove()

        for column in range(columns):
            visible_axes = [
                axes[row, column]
                for row in range(rows)
                if row * columns + column < len(selected_file_nums)
            ]
            if visible_axes:
                visible_axes[-1].tick_params(axis="x", labelbottom=True)

        legend_handles = [
            Line2D(
                [0],
                [0],
                color=MESH_STYLE[mesh_type]["color"],
                linestyle=MESH_STYLE[mesh_type]["linestyle"],
                linewidth=1.3,
                label=MESH_LABEL[mesh_type],
            )
            for mesh_type in MESH_TYPES
        ]
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=HUMAN_ANNOTATION_COLOR,
                linestyle="--",
                linewidth=0.7,
                label="Human annotations",
            )
        )
        figure.legend(
            handles=legend_handles,
            title="Mesh type",
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=4,
            frameon=False,
            fontsize=9.0,
            title_fontsize=9.0,
            handlelength=2.2,
            columnspacing=1.2,
        )
        figure.supylabel(
            r"Fraction with $\geq \xi$ components",
            x=0.018,
            fontsize=9.0,
        )
        figure.supxlabel(
            r"Component-count threshold $\xi$",
            y=0.018,
            fontsize=9.0,
        )
        figure.subplots_adjust(
            left=0.09,
            right=0.985,
            bottom=0.065,
            top=0.925,
            hspace=0.36,
            wspace=0.12,
        )

    filename_stem = (
        "ds-hilbert-count-mesh-comparison-all-large-dendrites_"
        "exclude-flagged-spine-annotations-"
        f"{exclude_flagged_spine_annotations}"
    )
    png_path = publication_save_dir / f"{filename_stem}.png"
    pdf_path = publication_save_dir / f"{filename_stem}.pdf"
    metadata_path = publication_save_dir / f"{filename_stem}.json"
    provenance = {
        "figure": "dendritic_spine_hilbert_count_mesh_comparison_all_large_dendrites",
        "interpretation": (
            "Paired descriptive comparison of mesh preprocessing variants; "
            "not an optimization or validation result."
        ),
        "file_nums": list(selected_file_nums),
        "cohort": {
            "source": "DSFiles.LARGE_FILE_NUMS",
            "selection_rule": DSFiles.LARGE_SELECTION_RULE,
        },
        "data_dir": str(data_dir),
        "mesh_types": list(MESH_TYPES),
        "distance_filtration": distance_filtration,
        "curvature_type": curvature_type,
        "curvature_filtration": curvature_filtration,
        "principal_radius_by_mesh": principal_radii,
        "distance_range": list(distance_range),
        "curvature_percentiles": list(curvature_percentiles),
        "curvature_range_by_mesh": {
            mesh_type: list(curvature_data[mesh_type][0])
            for mesh_type in MESH_TYPES
        },
        "hilbert_degree": HILBERT_DEGREE,
        "hilbert_resolution": list(hilbert_resolution),
        "exclude_flagged_spine_annotations": exclude_flagged_spine_annotations,
        "human_annotation_policy": (
            "exclude rows marked exclude"
            if exclude_flagged_spine_annotations
            else "include rows marked exclude"
        ),
        "survival_max_threshold": survival_max_threshold,
        "survival_max_threshold_source": (
            "maximum displayed panel threshold"
            if separate_d000_axis
            else "maximum observed Hilbert or human count plus one"
            if automatic_threshold
            else "explicit"
        ),
        "x_axis_limits_by_dendrite": {
            file_num: [0, maximum] for file_num, maximum in axis_maxima.items()
        },
        "x_axis_scale": "linear",
        "d000_axis_range_note": separate_d000_axis,
        "thresholds": thresholds.tolist(),
        "probability_measure": "uniform_over_hilbert_matrix_grid_entries",
        "human_spine_counts": {
            file_num: list(loaded[file_num][MESH_TYPES[0]]["human_spine_counts"])
            for file_num in selected_file_nums
        },
        "survival_curves": {
            file_num: {
                mesh_type: survival_curves[file_num][mesh_type].tolist()
                for mesh_type in MESH_TYPES
            }
            for file_num in selected_file_nums
        },
        "minimal_presentations": {
            "root": str(minimal_presentation_root),
            "homological_degree": HILBERT_DEGREE,
            "quantized": False,
            "paths": {
                file_num: {
                    mesh_type: str(
                        loaded[file_num][mesh_type]["minimal_presentation_path"]
                    )
                    for mesh_type in MESH_TYPES
                }
                for file_num in selected_file_nums
            },
        },
        "curvature_percentile_artifacts": {
            mesh_type: str(curvature_data[mesh_type][1])
            for mesh_type in MESH_TYPES
        },
        "layout": {"rows": rows, "columns": columns},
        "figure_size_inches": list(figure_size),
        "output_dpi": dpi,
        "matplotlib_version": matplotlib.__version__,
        "multipers_version": mp.__version__,
        "numpy_version": np.__version__,
    }

    if save:
        publication_save_dir.mkdir(parents=True, exist_ok=True)
        figure.savefig(png_path, dpi=dpi)
        figure.savefig(pdf_path, dpi=dpi)
        metadata_path.write_text(
            json.dumps(provenance, indent=2) + "\n",
            encoding="utf-8",
        )
    if show:
        plt.show()
    if close:
        plt.close(figure)

    return {
        "figure": None if close else figure,
        "file_nums": selected_file_nums,
        "samples": loaded,
        "provenance": provenance,
        "png_path": png_path if save else None,
        "pdf_path": pdf_path if save else None,
        "metadata_path": metadata_path if save else None,
    }


def main() -> None:
    """Generate the full-cohort comparison from local data."""
    try:
        data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]).expanduser()
    except KeyError as error:
        raise RuntimeError(
            "Set DENDRITIC_SPINE_DATA_DIR to the local dendritic-spine data."
        ) from error

    result = generate_mesh_type_survival_comparison(data_dir=data_dir)
    print(f"Saved PNG: {result['png_path']}")
    print(f"Saved PDF: {result['pdf_path']}")
    print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
