"""Plot Hilbert and human count-survival curves for all large dendrites."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import multipers as mp
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

# Direct execution adds only this subdirectory to sys.path. Add the repository
# root so imports behave the same as when this file is run as a module.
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


HILBERT_DEGREE = 0
HILBERT_SURVIVAL_COLOR = "#173a5e"
HUMAN_SURVIVAL_COLOR = HUMAN_ANNOTATION_COLOR


@dataclass(frozen=True)
class DendriteCountSurvivalData:
    """Count-survival curves and provenance for one dendrite."""

    file_num: str
    human_spine_counts: tuple[int, ...]
    hilbert_matrix: np.ndarray
    minimal_presentation_path: Path


def _validated_file_nums(file_nums: Sequence[str]) -> tuple[str, ...]:
    selected = tuple(str(file_num) for file_num in file_nums)
    if not selected:
        raise ValueError("file_nums must contain at least one dendrite ID.")
    if len(selected) != len(set(selected)):
        raise ValueError("file_nums must contain distinct dendrite IDs.")
    return selected


def _curvature_range(
    *,
    curvature_percentiles_dir: Path,
    mesh_type: str,
    principal_radius: int,
    curvature_type: str,
    curvature_percentiles: tuple[float, float],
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
    selected_range = tuple(
        artifact.curvature_value_at_percentile(
            curvature_type=curvature_type,
            percentile=percentile,
        )
        for percentile in curvature_percentiles
    )
    artifact_path = curvature_percentiles_dir / (
        f"{mesh_type}_curvature_percentiles_radius-{principal_radius}.csv"
    )
    return validated_range(selected_range, name="curvature_range"), artifact_path


def _load_dendrite_data(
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
    hilbert_resolution: tuple[int, int],
    exclude_flagged_spine_annotations: bool,
) -> DendriteCountSurvivalData:
    """Load degree-0 persistence and vectorize without rebuilding a mesh."""
    presentation_dir = minimal_presentation_directory(
        minimal_presentation_root,
        distance_filtration=distance_filtration,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
        mesh_type=mesh_type,
        principal_radius=principal_radius,
    )
    presentation_path = presentation_dir / f"{file_num}_minpres.pkl"
    if not presentation_path.is_file():
        raise FileNotFoundError(
            f"Degree-0 minimal presentation not found: {presentation_path}"
        )

    filtration_specification = PresetFiltrationSpecifications(
        distance_filtration=distance_filtration,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
    ).get(data_type="DS")
    tds = TDS(
        file_num=file_num,
        data_dir=data_dir,
        save_dir=presentation_dir,
        mesh_type=mesh_type,
        principal_radius=principal_radius,
        load_obj=False,
        load_spine_counts=True,
        exclude_flagged_spine_annotations=exclude_flagged_spine_annotations,
    )
    filtration = TFiltration(
        t_bio_data=tds,
        filtration_specification=filtration_specification,
        generate_filtration=False,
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
            f"Minimal presentation {presentation_path} does not contain "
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
            f"Computed Hilbert matrix has shape {hilbert_matrix.shape}; "
            f"expected {hilbert_resolution}."
        )

    return DendriteCountSurvivalData(
        file_num=file_num,
        human_spine_counts=tuple(int(count) for count in tds.spine_counts),
        hilbert_matrix=hilbert_matrix,
        minimal_presentation_path=presentation_path,
    )


def _through_first_zero(
    thresholds: np.ndarray,
    survival: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    zero_indices = np.flatnonzero(survival == 0)
    stop = len(survival) if zero_indices.size == 0 else int(zero_indices[0]) + 1
    return thresholds[:stop], survival[:stop]


def _plot_survival_curves(
    ax,
    *,
    thresholds: np.ndarray,
    hilbert_survival: np.ndarray,
    human_survival: np.ndarray,
) -> None:
    hilbert_x, hilbert_y = _through_first_zero(thresholds, hilbert_survival)
    human_x, human_y = _through_first_zero(thresholds, human_survival)
    ax.plot(
        hilbert_x,
        hilbert_y,
        color=HILBERT_SURVIVAL_COLOR,
        linewidth=1.15,
        zorder=5,
    )
    ax.scatter(
        hilbert_x,
        hilbert_y,
        s=1.5,
        color=HILBERT_SURVIVAL_COLOR,
        edgecolors="none",
        zorder=6,
    )
    ax.fill_between(
        human_x,
        0,
        human_y,
        step="pre",
        color=HUMAN_SURVIVAL_COLOR,
        alpha=0.12,
        linewidth=0,
        zorder=2,
    )
    ax.step(
        human_x,
        human_y,
        where="pre",
        color=HUMAN_SURVIVAL_COLOR,
        linewidth=1.05,
        zorder=4,
    )


def generate_all_dendrite_hilbert_count_appendix(
    *,
    data_dir: str | Path,
    minimal_presentation_root: str | Path = DS_MINIMAL_PRESENTATIONS_ROOT,
    curvature_percentiles_dir: str | Path = DS_CURVATURE_PERCENTILES_DIR,
    file_nums: Sequence[str] = DSFiles.LARGE_FILE_NUMS,
    mesh_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.mesh_type,
    distance_filtration: str = (
        PAPER_HILBERT_COUNT_CONFIGURATION.distance_filtration
    ),
    curvature_type: str = PAPER_HILBERT_COUNT_CONFIGURATION.curvature_type,
    curvature_filtration: str = (
        PAPER_HILBERT_COUNT_CONFIGURATION.curvature_filtration
    ),
    principal_radius: int = PAPER_HILBERT_COUNT_CONFIGURATION.principal_radius,
    distance_range: tuple[float, float] | None = None,
    curvature_percentiles: tuple[float, float] | None = None,
    hilbert_resolution: tuple[int, int] = (
        PAPER_HILBERT_COUNT_CONFIGURATION.hilbert_resolution
    ),
    exclude_flagged_spine_annotations: bool = (
        PAPER_HILBERT_COUNT_CONFIGURATION.exclude_flagged_spine_annotations
    ),
    survival_max_threshold: int | None = None,
    columns: int = 3,
    figure_size: tuple[float, float] = (7.2, 9.5),
    publication_save_dir: str | Path | None = None,
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Create full-cohort appendix small multiples with common axis scales."""
    selected_file_nums = _validated_file_nums(file_nums)
    if distance_range is None:
        distance_range = PAPER_HILBERT_COUNT_CONFIGURATION.distance_range()
    distance_range = validated_range(distance_range, name="distance_range")
    if curvature_percentiles is None:
        curvature_percentiles = (
            PAPER_HILBERT_COUNT_CONFIGURATION.lower_percentile,
            PAPER_HILBERT_COUNT_CONFIGURATION.upper_percentile,
        )
    curvature_percentiles = validated_range(
        curvature_percentiles,
        name="curvature_percentiles",
    )
    hilbert_resolution = validated_resolution(hilbert_resolution)
    if isinstance(columns, bool) or not float(columns).is_integer() or columns < 1:
        raise ValueError("columns must be a positive integer.")
    columns = int(columns)

    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")
    minimal_presentation_root = Path(minimal_presentation_root)
    curvature_percentiles_dir = Path(curvature_percentiles_dir)
    if publication_save_dir is None:
        publication_save_dir = Path(__file__).resolve().parent / "publication"
    publication_save_dir = Path(publication_save_dir)

    selected_curvature_range, curvature_percentiles_path = _curvature_range(
        curvature_percentiles_dir=curvature_percentiles_dir,
        mesh_type=mesh_type,
        principal_radius=principal_radius,
        curvature_type=curvature_type,
        curvature_percentiles=curvature_percentiles,
    )
    samples = [
        _load_dendrite_data(
            file_num=file_num,
            data_dir=data_dir,
            minimal_presentation_root=minimal_presentation_root,
            mesh_type=mesh_type,
            distance_filtration=distance_filtration,
            curvature_type=curvature_type,
            curvature_filtration=curvature_filtration,
            principal_radius=principal_radius,
            distance_range=distance_range,
            curvature_range=selected_curvature_range,
            hilbert_resolution=hilbert_resolution,
            exclude_flagged_spine_annotations=exclude_flagged_spine_annotations,
        )
        for file_num in selected_file_nums
    ]

    observed_maximum = max(
        max(
            int(np.max(sample.hilbert_matrix)),
            max(sample.human_spine_counts),
        )
        for sample in samples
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
    hilbert_survival = {
        sample.file_num: count_survival_function(sample.hilbert_matrix, thresholds)
        for sample in samples
    }
    human_survival = {
        sample.file_num: count_survival_function(
            np.asarray(sample.human_spine_counts), thresholds
        )
        for sample in samples
    }

    rows = int(np.ceil(len(samples) / columns))
    style = {
        "font.family": "sans-serif",
        "font.size": 7.0,
        "axes.linewidth": 0.55,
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
        for ax, sample in zip(flat_axes, samples, strict=False):
            _plot_survival_curves(
                ax,
                thresholds=thresholds,
                hilbert_survival=hilbert_survival[sample.file_num],
                human_survival=human_survival[sample.file_num],
            )
            ax.set_title(sample.file_num, fontsize=7.5, fontweight="semibold", pad=2)
            ax.set_xlim(0, survival_max_threshold)
            ax.set_ylim(0, 1.02)
            ax.set_yticks((0.0, 0.5, 1.0))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
            ax.grid(axis="y", color="0.86", linewidth=0.35, zorder=0)
            ax.tick_params(
                axis="both",
                which="major",
                labelsize=6.25,
                length=2.25,
                width=0.5,
                pad=1.5,
            )
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            for spine_name in ("bottom", "left"):
                ax.spines[spine_name].set_color("0.25")
                ax.spines[spine_name].set_linewidth(0.55)

        for ax in flat_axes[len(samples) :]:
            ax.remove()

        figure.legend(
            handles=(
                Line2D(
                    [0],
                    [0],
                    color=HILBERT_SURVIVAL_COLOR,
                    marker="o",
                    markersize=2.5,
                    linewidth=1.15,
                    markeredgewidth=0,
                    label="Hilbert-count survival",
                ),
                Line2D(
                    [0],
                    [0],
                    color=HUMAN_SURVIVAL_COLOR,
                    linewidth=1.05,
                    drawstyle="steps-pre",
                    label="Human-count survival",
                ),
            ),
            loc="upper center",
            bbox_to_anchor=(0.5, 0.995),
            ncol=2,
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
        "ds-hilbert-count-all-large-dendrites_"
        "exclude-flagged-spine-annotations-"
        f"{exclude_flagged_spine_annotations}"
    )
    png_path = publication_save_dir / f"{filename_stem}.png"
    pdf_path = publication_save_dir / f"{filename_stem}.pdf"
    metadata_path = publication_save_dir / f"{filename_stem}.json"
    provenance = {
        "figure": "dendritic_spine_hilbert_count_all_large_dendrites",
        "file_nums": list(selected_file_nums),
        "cohort": {
            "source": "DSFiles.LARGE_FILE_NUMS",
            "reference_mesh_type": DSFiles.LARGE_REFERENCE_MESH_TYPE,
            "minimum_vertices": DSFiles.LARGE_MIN_VERTICES,
        },
        "data_dir": str(data_dir),
        "mesh_type": mesh_type,
        "distance_filtration": distance_filtration,
        "curvature_type": curvature_type,
        "curvature_filtration": curvature_filtration,
        "principal_radius": principal_radius,
        "distance_range": list(distance_range),
        "curvature_percentiles": list(curvature_percentiles),
        "curvature_range": list(selected_curvature_range),
        "curvature_percentiles_path": str(curvature_percentiles_path),
        "curvature_clipping_percentiles": 0,
        "hilbert_degree": HILBERT_DEGREE,
        "hilbert_resolution": list(hilbert_resolution),
        "probability_measure": "uniform_over_hilbert_matrix_grid_entries",
        "exclude_flagged_spine_annotations": exclude_flagged_spine_annotations,
        "human_annotation_policy": (
            "exclude rows marked exclude"
            if exclude_flagged_spine_annotations
            else "include rows marked exclude"
        ),
        "human_spine_counts": {
            sample.file_num: list(sample.human_spine_counts) for sample in samples
        },
        "survival_max_threshold": survival_max_threshold,
        "survival_max_threshold_source": (
            "maximum observed Hilbert or human count plus one"
            if automatic_threshold
            else "explicit"
        ),
        "thresholds": thresholds.tolist(),
        "hilbert_count_survival": {
            file_num: survival.tolist()
            for file_num, survival in hilbert_survival.items()
        },
        "human_count_survival": {
            file_num: survival.tolist()
            for file_num, survival in human_survival.items()
        },
        "minimal_presentations": {
            "root": str(minimal_presentation_root),
            "homological_degree": HILBERT_DEGREE,
            "quantized": False,
            "paths": {
                sample.file_num: str(sample.minimal_presentation_path)
                for sample in samples
            },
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
        "samples": samples,
        "provenance": provenance,
        "png_path": png_path if save else None,
        "pdf_path": pdf_path if save else None,
        "metadata_path": metadata_path if save else None,
    }


def main() -> None:
    """Generate the full-cohort appendix figure from local data."""
    try:
        data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]).expanduser()
    except KeyError as error:
        raise RuntimeError(
            "Set DENDRITIC_SPINE_DATA_DIR to the local dendritic-spine data."
        ) from error

    result = generate_all_dendrite_hilbert_count_appendix(data_dir=data_dir)
    print(f"Saved PNG: {result['png_path']}")
    print(f"Saved PDF: {result['pdf_path']}")
    print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
