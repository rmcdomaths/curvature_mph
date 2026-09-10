"""Compare Euclidean and geodesic Hilbert-count survival curves by dendrite."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import multipers as mp
import numpy as np
from matplotlib.lines import Line2D

# Direct execution adds only this subdirectory to sys.path. Add the repository
# root so local packages are imported as they are during module execution.
if not __package__:
    repository_root = Path(__file__).resolve().parents[1]
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))

from constants.data_file_information import DSFiles
from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.specifications import validated_range, validated_resolution
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR,
    DS_MINIMAL_PRESENTATIONS_ROOT,
)
from figures.ds_hilbert_count_mesh_comparison import (
    HILBERT_DEGREE,
    HUMAN_ANNOTATION_COLOR,
    _curvature_range_for_mesh,
    _load_mesh_hilbert_data,
    _plot_human_annotation_region,
    _style_axis,
    _validated_file_nums,
)
from plot.plot_meshes import plot_mesh_surface
from preprocess.bio_data import TDS
from scripts.ds.hilbert_count import count_survival_function


DISTANCE_FILTRATIONS = ("euclidean", "geodesic")
DISTANCE_STYLE = {
    "euclidean": {"color": "#7a5195", "linestyle": "--"},
    "geodesic": {"color": "#173a5e", "linestyle": "-"},
}
DISTANCE_LABEL = {
    "euclidean": "Euclidean",
    "geodesic": "Geodesic",
}
def generate_distance_filtration_survival_comparison(
    *,
    data_dir: str | Path,
    file_nums: Sequence[str] = DSFiles.LARGE_FILE_NUMS,
    mesh_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.mesh_type,
    curvature_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.curvature_type,
    curvature_filtration: str = (
        PAPER_HILBERT_COUNT_CONFIGURATION.curvature_filtration
    ),
    principal_radius: int = PAPER_HILBERT_COUNT_CONFIGURATION.principal_radius,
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
    columns: int = 3,
    minimal_presentation_root: str | Path = DS_MINIMAL_PRESENTATIONS_ROOT,
    curvature_percentiles_dir: str | Path = DS_CURVATURE_PERCENTILES_DIR,
    publication_save_dir: str | Path | None = None,
    figure_size: tuple[float, float] = (7.2, 9.5),
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Compare distance-filtration survival curves with all else held fixed."""
    selected_file_nums = _validated_file_nums(file_nums)
    distance_range = validated_range(distance_range, name="distance_range")
    curvature_percentiles = validated_range(
        curvature_percentiles,
        name="curvature_percentiles",
    )
    hilbert_resolution = validated_resolution(hilbert_resolution)
    if isinstance(principal_radius, bool) or not float(principal_radius).is_integer():
        raise ValueError("principal_radius must be a positive integer.")
    principal_radius = int(principal_radius)
    if principal_radius < 1:
        raise ValueError("principal_radius must be a positive integer.")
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
        publication_save_dir = Path(__file__).resolve().parent / "publication"
    publication_save_dir = Path(publication_save_dir)

    curvature_range, curvature_percentiles_path = _curvature_range_for_mesh(
        mesh_type=mesh_type,
        principal_radius=principal_radius,
        curvature_type=curvature_type,
        curvature_percentiles=curvature_percentiles,
        curvature_percentiles_dir=curvature_percentiles_dir,
    )

    loaded = {
        file_num: {
            distance_filtration: _load_mesh_hilbert_data(
                file_num=file_num,
                data_dir=data_dir,
                minimal_presentation_root=minimal_presentation_root,
                mesh_type=mesh_type,
                distance_filtration=distance_filtration,
                curvature_type=curvature_type,
                curvature_filtration=curvature_filtration,
                principal_radius=principal_radius,
                distance_range=distance_range,
                curvature_range=curvature_range,
                curvature_percentiles_path=curvature_percentiles_path,
                hilbert_resolution=hilbert_resolution,
                exclude_flagged_spine_annotations=(
                    exclude_flagged_spine_annotations
                ),
            )
            for distance_filtration in DISTANCE_FILTRATIONS
        }
        for file_num in selected_file_nums
    }
    for file_num in selected_file_nums:
        annotation_sets = {
            sample.human_spine_counts for sample in loaded[file_num].values()
        }
        if len(annotation_sets) != 1:
            raise ValueError(
                f"Human annotations differ by distance filtration for {file_num}."
            )

    observed_maximum = max(
        max(
            max(
                int(np.max(loaded[file_num][distance].hilbert_matrix))
                for distance in DISTANCE_FILTRATIONS
            ),
            max(loaded[file_num][DISTANCE_FILTRATIONS[0]].human_spine_counts),
        )
        for file_num in selected_file_nums
    )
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
    thresholds = np.arange(1, survival_max_threshold + 1, dtype=int)
    survival_curves = {
        file_num: {
            distance: count_survival_function(
                loaded[file_num][distance].hilbert_matrix,
                thresholds,
            )
            for distance in DISTANCE_FILTRATIONS
        }
        for file_num in selected_file_nums
    }

    rows = int(np.ceil(len(selected_file_nums) / columns))
    style = {
        "font.family": "sans-serif",
        "font.size": 7.0,
        "axes.linewidth": 0.55,
        "lines.linewidth": 1.3,
        "mathtext.fontset": "dejavusans",
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        figure, axes = plt.subplots(
            rows,
            columns,
            figsize=figure_size,
            sharex=True,
            sharey=True,
            squeeze=False,
        )
        flat_axes = axes.ravel()
        for ax, file_num in zip(flat_axes, selected_file_nums, strict=False):
            human_spine_counts = loaded[file_num][
                DISTANCE_FILTRATIONS[0]
            ].human_spine_counts
            _plot_human_annotation_region(ax, human_spine_counts)
            for distance in DISTANCE_FILTRATIONS:
                ax.plot(
                    thresholds,
                    survival_curves[file_num][distance],
                    color=DISTANCE_STYLE[distance]["color"],
                    linestyle=DISTANCE_STYLE[distance]["linestyle"],
                    zorder=5,
                )
            _style_axis(
                ax,
                max_threshold=survival_max_threshold,
                show_xlabel=False,
                show_ylabel=False,
            )
            ax.set_title(file_num, fontsize=7.5, fontweight="semibold", pad=2)

        for ax in flat_axes[len(selected_file_nums) :]:
            ax.remove()

        legend_handles = [
            Line2D(
                [0],
                [0],
                color=DISTANCE_STYLE[distance]["color"],
                linestyle=DISTANCE_STYLE[distance]["linestyle"],
                linewidth=1.3,
                label=DISTANCE_LABEL[distance],
            )
            for distance in DISTANCE_FILTRATIONS
        ]
        legend_handles.append(
            Line2D(
                [0],
                [0],
                color=HUMAN_ANNOTATION_COLOR,
                linestyle="--",
                linewidth=0.8,
                label="Human annotations",
            )
        )
        figure.legend(
            handles=legend_handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=3,
            frameon=False,
            fontsize=7.0,
            handlelength=2.2,
            columnspacing=1.8,
        )
        figure.supylabel(
            r"Fraction with $\geq \xi$ components",
            x=0.018,
            fontsize=7.25,
        )
        figure.supxlabel(
            r"Component-count threshold $\xi$",
            y=0.018,
            fontsize=7.25,
        )
        figure.subplots_adjust(
            left=0.09,
            right=0.985,
            bottom=0.065,
            top=0.95,
            hspace=0.36,
            wspace=0.12,
        )

    filename_stem = (
        "ds-hilbert-count-distance-comparison-all-large-dendrites_"
        "exclude-flagged-spine-annotations-"
        f"{exclude_flagged_spine_annotations}"
    )
    png_path = publication_save_dir / f"{filename_stem}.png"
    pdf_path = publication_save_dir / f"{filename_stem}.pdf"
    metadata_path = publication_save_dir / f"{filename_stem}.json"
    provenance = {
        "figure": (
            "dendritic_spine_hilbert_count_distance_comparison_"
            "all_large_dendrites"
        ),
        "interpretation": (
            "Paired descriptive comparison of Euclidean and geodesic distance "
            "filtrations with all other configured inputs held fixed."
        ),
        "file_nums": list(selected_file_nums),
        "cohort": {
            "source": "DSFiles.LARGE_FILE_NUMS",
            "reference_mesh_type": DSFiles.LARGE_REFERENCE_MESH_TYPE,
            "minimum_vertices": DSFiles.LARGE_MIN_VERTICES,
        },
        "data_dir": str(data_dir),
        "distance_filtrations": list(DISTANCE_FILTRATIONS),
        "mesh_type": mesh_type,
        "curvature_type": curvature_type,
        "curvature_filtration": curvature_filtration,
        "principal_radius": principal_radius,
        "distance_range": list(distance_range),
        "curvature_percentiles": list(curvature_percentiles),
        "curvature_range": list(curvature_range),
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
            "maximum observed Hilbert or human count plus one"
            if automatic_threshold
            else "explicit"
        ),
        "thresholds": thresholds.tolist(),
        "probability_measure": "uniform_over_hilbert_matrix_grid_entries",
        "human_spine_counts": {
            file_num: list(
                loaded[file_num][DISTANCE_FILTRATIONS[0]].human_spine_counts
            )
            for file_num in selected_file_nums
        },
        "survival_curves": {
            file_num: {
                distance: survival_curves[file_num][distance].tolist()
                for distance in DISTANCE_FILTRATIONS
            }
            for file_num in selected_file_nums
        },
        "minimal_presentations": {
            "root": str(minimal_presentation_root),
            "homological_degree": HILBERT_DEGREE,
            "quantized": False,
            "paths": {
                file_num: {
                    distance: str(
                        loaded[file_num][distance].minimal_presentation_path
                    )
                    for distance in DISTANCE_FILTRATIONS
                }
                for file_num in selected_file_nums
            },
        },
        "curvature_percentile_artifact": str(curvature_percentiles_path),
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


def generate_d000_distance_filtration_comparison(
    *,
    data_dir: str | Path,
    file_num: str = "d000",
    mesh_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.mesh_type,
    curvature_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.curvature_type,
    curvature_filtration: str = (
        PAPER_HILBERT_COUNT_CONFIGURATION.curvature_filtration
    ),
    principal_radius: int = PAPER_HILBERT_COUNT_CONFIGURATION.principal_radius,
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
    minimal_presentation_root: str | Path = DS_MINIMAL_PRESENTATIONS_ROOT,
    curvature_percentiles_dir: str | Path = DS_CURVATURE_PERCENTILES_DIR,
    publication_save_dir: str | Path | None = None,
    mesh_view: tuple[float, float] = (18.0, -72.0),
    mesh_zoom: float = 1.2,
    figure_size: tuple[float, float] = (6.8, 2.8),
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Show d000 curvature beside its paired distance-filtration curves."""
    file_num = str(file_num)
    if file_num != "d000":
        raise ValueError("This focused publication figure is defined for d000.")
    distance_range = validated_range(distance_range, name="distance_range")
    curvature_percentiles = validated_range(
        curvature_percentiles,
        name="curvature_percentiles",
    )
    hilbert_resolution = validated_resolution(hilbert_resolution)
    if isinstance(principal_radius, bool) or not float(principal_radius).is_integer():
        raise ValueError("principal_radius must be a positive integer.")
    principal_radius = int(principal_radius)
    if principal_radius < 1:
        raise ValueError("principal_radius must be a positive integer.")
    if curvature_filtration not in {"superlevel", "sublevel"}:
        raise ValueError(
            "curvature_filtration must be either 'superlevel' or 'sublevel'."
        )
    if len(mesh_view) != 2:
        raise ValueError("mesh_view must contain (elevation, azimuth).")
    mesh_view = float(mesh_view[0]), float(mesh_view[1])
    mesh_zoom = float(mesh_zoom)
    if not np.isfinite(mesh_zoom) or mesh_zoom <= 0:
        raise ValueError("mesh_zoom must be a positive finite value.")

    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")
    minimal_presentation_root = Path(minimal_presentation_root)
    curvature_percentiles_dir = Path(curvature_percentiles_dir)
    if publication_save_dir is None:
        publication_save_dir = Path(__file__).resolve().parent / "publication"
    publication_save_dir = Path(publication_save_dir)

    curvature_range, curvature_percentiles_path = _curvature_range_for_mesh(
        mesh_type=mesh_type,
        principal_radius=principal_radius,
        curvature_type=curvature_type,
        curvature_percentiles=curvature_percentiles,
        curvature_percentiles_dir=curvature_percentiles_dir,
    )
    loaded = {
        distance: _load_mesh_hilbert_data(
            file_num=file_num,
            data_dir=data_dir,
            minimal_presentation_root=minimal_presentation_root,
            mesh_type=mesh_type,
            distance_filtration=distance,
            curvature_type=curvature_type,
            curvature_filtration=curvature_filtration,
            principal_radius=principal_radius,
            distance_range=distance_range,
            curvature_range=curvature_range,
            curvature_percentiles_path=curvature_percentiles_path,
            hilbert_resolution=hilbert_resolution,
            exclude_flagged_spine_annotations=exclude_flagged_spine_annotations,
        )
        for distance in DISTANCE_FILTRATIONS
    }
    annotation_sets = {sample.human_spine_counts for sample in loaded.values()}
    if len(annotation_sets) != 1:
        raise ValueError("Human annotations differ by distance filtration for d000.")
    human_spine_counts = loaded[DISTANCE_FILTRATIONS[0]].human_spine_counts

    mesh_data = TDS(
        file_num=file_num,
        data_dir=data_dir,
        save_dir=None,
        mesh_type=mesh_type,
        principal_radius=principal_radius,
        load_obj=True,
        load_spine_counts=False,
    )
    observed_maximum = max(
        max(int(np.max(sample.hilbert_matrix)) for sample in loaded.values()),
        max(human_spine_counts),
    )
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
    displayed_max_threshold = int(np.ceil(1.35 * survival_max_threshold))
    thresholds = np.arange(1, survival_max_threshold + 1, dtype=int)
    survival_curves = {
        distance: count_survival_function(
            loaded[distance].hilbert_matrix,
            thresholds,
        )
        for distance in DISTANCE_FILTRATIONS
    }

    style = {
        "font.family": "sans-serif",
        "font.size": 7.0,
        "axes.linewidth": 0.55,
        "lines.linewidth": 1.3,
        "mathtext.fontset": "dejavusans",
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        figure = plt.figure(figsize=figure_size, constrained_layout=False)
        grid = figure.add_gridspec(
            1,
            2,
            width_ratios=(0.44, 0.56),
            left=0.025,
            right=0.985,
            bottom=0.19,
            top=0.82,
            wspace=0.24,
        )
        mesh_ax = figure.add_subplot(grid[0, 0], projection="3d")
        survival_ax = figure.add_subplot(grid[0, 1])

        _, _, mesh_collection = plot_mesh_surface(
            mesh=mesh_data.mesh,
            ax=mesh_ax,
            color="#c8cdd2",
            add_lighting=True,
            ambient=0.58,
            diffuse=0.42,
            view=mesh_view,
            show_axes=False,
        )
        mesh_collection.set_rasterized(True)
        try:
            mesh_ax.set_box_aspect((1, 1, 1), zoom=mesh_zoom)
        except TypeError:
            pass

        _plot_human_annotation_region(survival_ax, human_spine_counts)
        for distance in DISTANCE_FILTRATIONS:
            survival_ax.plot(
                thresholds,
                survival_curves[distance],
                color=DISTANCE_STYLE[distance]["color"],
                linestyle=DISTANCE_STYLE[distance]["linestyle"],
                zorder=5,
            )
        _style_axis(
            survival_ax,
            max_threshold=displayed_max_threshold,
            show_xlabel=True,
            show_ylabel=True,
        )
        mesh_ax.set_title(
            f"(a) Dendrite segment {file_num}",
            fontsize=7.5,
            fontweight="semibold",
            pad=4,
        )
        survival_ax.set_title(
            "(b) Hilbert-count survival",
            fontsize=7.5,
            fontweight="semibold",
            pad=4,
        )
        survival_ax.legend(
            handles=[
                *[
                    Line2D(
                        [0],
                        [0],
                        color=DISTANCE_STYLE[distance]["color"],
                        linestyle=DISTANCE_STYLE[distance]["linestyle"],
                        linewidth=1.3,
                        label=DISTANCE_LABEL[distance],
                    )
                    for distance in DISTANCE_FILTRATIONS
                ],
                Line2D(
                    [0],
                    [0],
                    color=HUMAN_ANNOTATION_COLOR,
                    linestyle="--",
                    linewidth=0.8,
                    label="Human\nannotations",
                ),
            ],
            loc="upper right",
            ncol=1,
            frameon=False,
            fontsize=6.5,
            handlelength=2.0,
            handletextpad=0.6,
            borderaxespad=0.5,
            labelspacing=0.35,
        )

    filename_stem = (
        f"ds-hilbert-count-distance-comparison-{file_num}_"
        "exclude-flagged-spine-annotations-"
        f"{exclude_flagged_spine_annotations}"
    )
    png_path = publication_save_dir / f"{filename_stem}.png"
    pdf_path = publication_save_dir / f"{filename_stem}.pdf"
    metadata_path = publication_save_dir / f"{filename_stem}.json"
    provenance = {
        "figure": "dendritic_spine_hilbert_count_distance_comparison_d000",
        "interpretation": (
            "Descriptive comparison of Euclidean and geodesic distance "
            "filtrations for d000 with all other configured inputs held fixed."
        ),
        "file_num": file_num,
        "data_dir": str(data_dir),
        "distance_filtrations": list(DISTANCE_FILTRATIONS),
        "mesh_type": mesh_type,
        "mesh_path": str(mesh_data.obj_file),
        "mesh_view": list(mesh_view),
        "mesh_zoom": mesh_zoom,
        "curvature_type": curvature_type,
        "curvature_filtration": curvature_filtration,
        "principal_radius": principal_radius,
        "distance_range": list(distance_range),
        "curvature_percentiles": list(curvature_percentiles),
        "curvature_range": list(curvature_range),
        "curvature_percentile_artifact": str(curvature_percentiles_path),
        "hilbert_degree": HILBERT_DEGREE,
        "hilbert_resolution": list(hilbert_resolution),
        "exclude_flagged_spine_annotations": exclude_flagged_spine_annotations,
        "human_annotation_policy": (
            "exclude rows marked exclude"
            if exclude_flagged_spine_annotations
            else "include rows marked exclude"
        ),
        "human_spine_counts": list(human_spine_counts),
        "survival_max_threshold": survival_max_threshold,
        "displayed_max_threshold": displayed_max_threshold,
        "survival_max_threshold_source": (
            "maximum observed Hilbert or human count plus one"
            if automatic_threshold
            else "explicit"
        ),
        "thresholds": thresholds.tolist(),
        "probability_measure": "uniform_over_hilbert_matrix_grid_entries",
        "survival_curves": {
            distance: survival_curves[distance].tolist()
            for distance in DISTANCE_FILTRATIONS
        },
        "minimal_presentations": {
            "root": str(minimal_presentation_root),
            "homological_degree": HILBERT_DEGREE,
            "quantized": False,
            "paths": {
                distance: str(loaded[distance].minimal_presentation_path)
                for distance in DISTANCE_FILTRATIONS
            },
        },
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
        "file_num": file_num,
        "samples": loaded,
        "mesh_data": mesh_data,
        "provenance": provenance,
        "png_path": png_path if save else None,
        "pdf_path": pdf_path if save else None,
        "metadata_path": metadata_path if save else None,
    }


def main() -> None:
    """Generate the cohort and focused d000 distance comparisons."""
    try:
        data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]).expanduser()
    except KeyError as error:
        raise RuntimeError(
            "Set DENDRITIC_SPINE_DATA_DIR to the local dendritic-spine data."
        ) from error

    cohort_result = generate_distance_filtration_survival_comparison(
        data_dir=data_dir
    )
    d000_result = generate_d000_distance_filtration_comparison(data_dir=data_dir)
    for label, result in (("Cohort", cohort_result), ("d000", d000_result)):
        print(f"{label} PNG: {result['png_path']}")
        print(f"{label} PDF: {result['pdf_path']}")
        print(f"{label} provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
