"""Compare Hilbert-count survival curves across dendritic-spine mesh types."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import multipers as mp
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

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
from constants.specifications import (
    PresetFiltrationSpecifications,
    Routine,
    THilbertMatrixSpecification,
    TMPHSpecification,
)
from figures.ds_publication_colors import HUMAN_ANNOTATION_COLOR
from preprocess.bio_data import TDS
from preprocess.curvature_percentiles import TCurvaturePercentiles
from scripts.ds.hilbert_count import count_survival_function
from scripts.ds.precompute_minimal_presentations import (
    minimal_presentation_directory,
)
from tda.filtrations import TFiltration
from tda.mph import TMPH
from tda.vectorizations import TVectorize

MESH_TYPES = ("original", "smooth", "smooth_resized")
DEFAULT_DENDRITE_FILE_NUMS = DSFiles.LARGE_FILE_NUMS
DEFAULT_PRINCIPAL_RADIUS_BY_MESH = {
    "original": 14,
    "smooth": 14,
    "smooth_resized": 5,
}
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
HUMAN_ANNOTATION_FILL = "#f6dfc3"
HILBERT_DEGREE = 0


@dataclass(frozen=True)
class MeshHilbertData:
    """One mesh-specific Hilbert matrix and its scientific provenance."""

    hilbert_matrix: np.ndarray
    human_spine_counts: tuple[int, ...]
    minimal_presentation_path: Path
    curvature_range: tuple[float, float]
    curvature_percentiles_path: Path


def _validated_file_nums(file_nums: Sequence[str]) -> tuple[str, ...]:
    selected = tuple(str(file_num) for file_num in file_nums)
    if not selected:
        raise ValueError("file_nums must contain at least one dendrite ID.")
    if len(set(selected)) != len(selected):
        raise ValueError("file_nums must contain distinct dendrite IDs.")
    return selected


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


def _curvature_range_for_mesh(
    *,
    mesh_type: str,
    principal_radius: int,
    curvature_type: str,
    curvature_percentiles: tuple[float, float],
    curvature_percentiles_dir: Path,
) -> tuple[tuple[float, float], Path]:
    artifact = TCurvaturePercentiles(
        save_dir=curvature_percentiles_dir,
        file_prefix=f"{mesh_type}_curvature_percentiles",
        principal_radius=principal_radius,
        routine=Routine(
            do_compute=False,
            do_save=False,
            do_load=True,
            do_plot=False,
        ),
    )
    curvature_range = tuple(
        artifact.curvature_value_at_percentile(
            curvature_type=curvature_type,
            percentile=percentile,
        )
        for percentile in curvature_percentiles
    )
    artifact_path = curvature_percentiles_dir / (
        f"{mesh_type}_curvature_percentiles_radius-{principal_radius}.csv"
    )
    return validated_range(curvature_range, name="curvature_range"), artifact_path


def _load_mesh_hilbert_data(
    *,
    file_num: str,
    data_dir: Path,
    minimal_presentation_root: Path,
    mesh_type: str,
    distance_filtration: str,
    curvature_type: str,
    curvature_filtration: str,
    principal_radius: int,
    distance_range: tuple[float, float],
    curvature_range: tuple[float, float],
    curvature_percentiles_path: Path,
    hilbert_resolution: tuple[int, int],
    exclude_flagged_spine_annotations: bool,
) -> MeshHilbertData:
    """Load an unquantized degree-0 presentation and vectorize it in memory."""
    minimal_presentation_dir = minimal_presentation_directory(
        minimal_presentation_root,
        distance_filtration=distance_filtration,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
        mesh_type=mesh_type,
        principal_radius=principal_radius,
    )
    minimal_presentation_path = (
        minimal_presentation_dir / f"{file_num}_minpres.pkl"
    )
    if not minimal_presentation_path.is_file():
        raise FileNotFoundError(
            "Degree-0 minimal presentation not found: "
            f"{minimal_presentation_path}"
        )

    filtration_specification = PresetFiltrationSpecifications(
        distance_filtration=distance_filtration,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
    ).get(data_type="DS")
    tds = TDS(
        file_num=file_num,
        data_dir=data_dir,
        save_dir=minimal_presentation_dir,
        mesh_type=mesh_type,
        exclude_flagged_spine_annotations=exclude_flagged_spine_annotations,
        principal_radius=principal_radius,
    )
    filtration = TFiltration(
        t_bio_data=tds,
        filtration_specification=filtration_specification,
    )
    mph = TMPH(
        t_filtration=filtration,
        mph_specification=TMPHSpecification(
            degrees=[HILBERT_DEGREE],
            compute_targets="minpres",
            quantize=False,
        ),
        routine=Routine(
            do_compute=False,
            do_save=False,
            do_load=True,
            do_plot=False,
        ),
    )
    if not isinstance(mph.computed_minpres, Mapping) or (
        HILBERT_DEGREE not in mph.computed_minpres
    ):
        raise ValueError(
            f"Minimal presentation {minimal_presentation_path} does not contain "
            f"homological degree {HILBERT_DEGREE}."
        )

    vectorization = TVectorize(
        t_mph=mph,
        vectorization_specification=THilbertMatrixSpecification(
            degrees=[HILBERT_DEGREE],
            distance_range=distance_range,
            curvature_range=curvature_range,
            resolution=hilbert_resolution,
        ),
        routine=Routine(
            do_compute=True,
            do_save=False,
            do_load=False,
            do_plot=False,
        ),
    )
    hilbert_matrix = np.asarray(vectorization.computed[HILBERT_DEGREE])
    if hilbert_matrix.shape != hilbert_resolution:
        raise ValueError(
            f"Hilbert matrix has shape {hilbert_matrix.shape}; "
            f"expected {hilbert_resolution}."
        )

    return MeshHilbertData(
        hilbert_matrix=hilbert_matrix,
        human_spine_counts=tuple(int(count) for count in tds.spine_counts),
        minimal_presentation_path=minimal_presentation_path,
        curvature_range=curvature_range,
        curvature_percentiles_path=curvature_percentiles_path,
    )


def _plot_human_annotation_region(
    ax,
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


def _style_axis(
    ax,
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
    """Compare mesh-specific survival curves across the full dendrite cohort."""
    selected_file_nums = _validated_file_nums(file_nums)
    principal_radii = _validated_principal_radii(principal_radius_by_mesh)
    distance_range = validated_range(distance_range, name="distance_range")
    curvature_percentiles = validated_range(
        curvature_percentiles,
        name="curvature_percentiles",
    )
    hilbert_resolution = validated_resolution(hilbert_resolution)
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

    curvature_data = {}
    for mesh_type in MESH_TYPES:
        curvature_data[mesh_type] = _curvature_range_for_mesh(
            mesh_type=mesh_type,
            principal_radius=principal_radii[mesh_type],
            curvature_type=curvature_type,
            curvature_percentiles=curvature_percentiles,
            curvature_percentiles_dir=curvature_percentiles_dir,
        )

    loaded: dict[str, dict[str, MeshHilbertData]] = {}
    for file_num in selected_file_nums:
        loaded[file_num] = {}
        for mesh_type in MESH_TYPES:
            curvature_range, curvature_percentiles_path = curvature_data[mesh_type]
            loaded[file_num][mesh_type] = _load_mesh_hilbert_data(
                file_num=file_num,
                data_dir=data_dir,
                minimal_presentation_root=minimal_presentation_root,
                mesh_type=mesh_type,
                distance_filtration=distance_filtration,
                curvature_type=curvature_type,
                curvature_filtration=curvature_filtration,
                principal_radius=principal_radii[mesh_type],
                distance_range=distance_range,
                curvature_range=curvature_range,
                curvature_percentiles_path=curvature_percentiles_path,
                hilbert_resolution=hilbert_resolution,
                exclude_flagged_spine_annotations=exclude_flagged_spine_annotations,
            )

        annotation_sets = {
            sample.human_spine_counts for sample in loaded[file_num].values()
        }
        if len(annotation_sets) != 1:
            raise ValueError(
                f"Human annotations differ by mesh type for {file_num}."
            )

    observed_maximum = max(
        max(
            max(
                int(np.max(loaded[file_num][mesh_type].hilbert_matrix))
                for mesh_type in MESH_TYPES
            ),
            max(loaded[file_num][MESH_TYPES[0]].human_spine_counts),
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
            mesh_type: count_survival_function(
                loaded[file_num][mesh_type].hilbert_matrix,
                thresholds,
            )
            for mesh_type in MESH_TYPES
        }
        for file_num in selected_file_nums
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
        rows = int(np.ceil(len(selected_file_nums) / columns))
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
            human_spine_counts = loaded[file_num][MESH_TYPES[0]].human_spine_counts
            _plot_human_annotation_region(ax, human_spine_counts)
            for mesh_type in MESH_TYPES:
                ax.plot(
                    thresholds,
                    survival_curves[file_num][mesh_type],
                    color=MESH_STYLE[mesh_type]["color"],
                    linestyle=MESH_STYLE[mesh_type]["linestyle"],
                    label=MESH_LABEL[mesh_type],
                    zorder=4,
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
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=4,
            frameon=False,
            fontsize=6.5,
            handlelength=2.2,
            columnspacing=1.2,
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
            "reference_mesh_type": DSFiles.LARGE_REFERENCE_MESH_TYPE,
            "minimum_vertices": DSFiles.LARGE_MIN_VERTICES,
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
            "maximum observed Hilbert or human count plus one"
            if automatic_threshold
            else "explicit"
        ),
        "thresholds": thresholds.tolist(),
        "probability_measure": "uniform_over_hilbert_matrix_grid_entries",
        "human_spine_counts": {
            file_num: list(loaded[file_num][MESH_TYPES[0]].human_spine_counts)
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
                        loaded[file_num][mesh_type].minimal_presentation_path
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
