"""Compare Hilbert-count survival curves across four curvature definitions."""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import multipers as mp
import numpy as np
from matplotlib.lines import Line2D


from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR,
    DS_MINIMAL_PRESENTATIONS_ROOT,
    DS_PUBLICATION_FIGURES_DIR,
)
from figures.ds.style import COMPARISON_STYLE, HUMAN_ANNOTATION_COLOR
from figures.ds.survival_panels import (
    plot_human_annotation_region,
    style_comparison_axis,
)
from plot.plot_meshes import plot_mesh_surface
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


CURVATURE_TYPES = ("k1", "k2", "mean", "gaussian_prod")
CURVATURE_STYLE = {
    "k1": {"color": "#7a5195", "linestyle": "--"},
    "k2": {"color": "#4b7f52", "linestyle": ":"},
    "mean": {"color": "#b24c63", "linestyle": "-."},
    "gaussian_prod": {"color": "#173a5e", "linestyle": "-"},
}
CURVATURE_LABEL = {
    "k1": r"$\kappa_1$",
    "k2": r"$\kappa_2$",
    "mean": "Mean",
    "gaussian_prod": "Gaussian product",
}
FOCUSED_CURVATURE_LABEL = {
    **CURVATURE_LABEL,
    "gaussian_prod": "Gaussian\nproduct",
}


def generate_d000_curvature_type_comparison(
    *,
    data_dir: str | Path,
    file_num: str = "d000",
    curvature_types: Sequence[str] = CURVATURE_TYPES,
    mesh_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.mesh_type,
    distance_filtration: str = (
        PAPER_HILBERT_COUNT_CONFIGURATION.distance_filtration
    ),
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
    """Show the d000 mesh beside its four curvature-specific curves."""
    file_num = str(file_num)
    if file_num != "d000":
        raise ValueError("This focused publication figure is defined for d000.")
    selected_curvature_types = tuple(str(value) for value in curvature_types)
    if selected_curvature_types != CURVATURE_TYPES:
        raise ValueError(
            "curvature_types must contain k1, k2, mean, and gaussian_prod "
            "in the canonical order."
        )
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
        publication_save_dir = DS_PUBLICATION_FIGURES_DIR
    publication_save_dir = Path(publication_save_dir)

    curvature_data = {
        curvature_type: curvature_range_from_saved_percentiles(
            mesh_type=mesh_type,
            principal_radius=principal_radius,
            curvature_type=curvature_type,
            curvature_percentiles=curvature_percentiles,
            curvature_percentiles_dir=curvature_percentiles_dir,
        )
        for curvature_type in selected_curvature_types
    }
    loaded = {}
    for curvature_type in selected_curvature_types:
        presentation_dir = minimal_presentation_directory(
            minimal_presentation_root,
            distance_filtration=distance_filtration,
            curvature_type=curvature_type,
            curvature_filtration=curvature_filtration,
            mesh_type=mesh_type,
            principal_radius=principal_radius,
        )
        tds = TDS(
            file_num=file_num,
            data_dir=data_dir,
            save_dir=presentation_dir,
            mesh_type=mesh_type,
            principal_radius=principal_radius,
            exclude_flagged_spine_annotations=exclude_flagged_spine_annotations,
            load_obj=False,
        )
        loaded[curvature_type] = {
            "file_num": file_num,
            "human_spine_counts": tuple(int(count) for count in tds.spine_counts),
            "minimal_presentation_path": presentation_dir / f"{tds.file_num}_minpres.pkl",
            "hilbert_matrix": hilbert_matrix_from_saved_minpres(
                tds,
                distance_filtration=distance_filtration,
                curvature_type=curvature_type,
                curvature_filtration=curvature_filtration,
                distance_range=distance_range,
                curvature_range=curvature_data[curvature_type][0],
                hilbert_resolution=hilbert_resolution,
            ),
        }
    annotation_sets = {sample["human_spine_counts"] for sample in loaded.values()}
    if len(annotation_sets) != 1:
        raise ValueError("Human annotations differ by curvature type for d000.")
    human_spine_counts = loaded[selected_curvature_types[0]]["human_spine_counts"]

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
        max(int(np.max(sample["hilbert_matrix"])) for sample in loaded.values()),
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
    displayed_max_threshold = int(np.ceil(1.65 * survival_max_threshold))
    thresholds = np.arange(1, survival_max_threshold + 1, dtype=int)
    survival_curves = {
        curvature_type: count_survival_function(
            loaded[curvature_type]["hilbert_matrix"],
            thresholds,
        )
        for curvature_type in selected_curvature_types
    }

    style = COMPARISON_STYLE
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

        plot_human_annotation_region(survival_ax, human_spine_counts)
        for curvature_type in selected_curvature_types:
            survival_ax.plot(
                thresholds,
                survival_curves[curvature_type],
                color=CURVATURE_STYLE[curvature_type]["color"],
                linestyle=CURVATURE_STYLE[curvature_type]["linestyle"],
                zorder=5,
            )
        style_comparison_axis(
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
                        color=CURVATURE_STYLE[curvature_type]["color"],
                        linestyle=CURVATURE_STYLE[curvature_type]["linestyle"],
                        linewidth=1.3,
                        label=FOCUSED_CURVATURE_LABEL[curvature_type],
                    )
                    for curvature_type in selected_curvature_types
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
            fontsize=6.25,
            handlelength=2.0,
            handletextpad=0.6,
            borderaxespad=0.5,
            labelspacing=0.3,
        )

    filename_stem = (
        f"ds-hilbert-count-curvature-comparison-{file_num}_"
        "exclude-flagged-spine-annotations-"
        f"{exclude_flagged_spine_annotations}"
    )
    png_path = publication_save_dir / f"{filename_stem}.png"
    pdf_path = publication_save_dir / f"{filename_stem}.pdf"
    metadata_path = publication_save_dir / f"{filename_stem}.json"
    provenance = {
        "figure": "dendritic_spine_hilbert_count_curvature_comparison_d000",
        "interpretation": (
            "Descriptive comparison of four curvature definitions for d000 "
            "with all other configured inputs held fixed."
        ),
        "file_num": file_num,
        "data_dir": str(data_dir),
        "curvature_types": list(selected_curvature_types),
        "distance_filtration": distance_filtration,
        "mesh_type": mesh_type,
        "mesh_path": str(mesh_data.obj_file),
        "mesh_view": list(mesh_view),
        "mesh_zoom": mesh_zoom,
        "curvature_filtration": curvature_filtration,
        "principal_radius": principal_radius,
        "distance_range": list(distance_range),
        "curvature_percentiles": list(curvature_percentiles),
        "curvature_range_by_type": {
            curvature_type: list(curvature_data[curvature_type][0])
            for curvature_type in selected_curvature_types
        },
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
            curvature_type: survival_curves[curvature_type].tolist()
            for curvature_type in selected_curvature_types
        },
        "minimal_presentations": {
            "root": str(minimal_presentation_root),
            "homological_degree": HILBERT_DEGREE,
            "quantized": False,
            "paths": {
                curvature_type: str(
                    loaded[curvature_type]["minimal_presentation_path"]
                )
                for curvature_type in selected_curvature_types
            },
        },
        "curvature_percentile_artifacts": {
            curvature_type: str(curvature_data[curvature_type][1])
            for curvature_type in selected_curvature_types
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
    """Generate the appendix d000 curvature comparison."""
    try:
        data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]).expanduser()
    except KeyError as error:
        raise RuntimeError(
            "Set DENDRITIC_SPINE_DATA_DIR to the local dendritic-spine data."
        ) from error

    result = generate_d000_curvature_type_comparison(data_dir=data_dir)
    print(f"Saved PNG: {result['png_path']}")
    print(f"Saved PDF: {result['pdf_path']}")
    print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
