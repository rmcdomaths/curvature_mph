"""Render fixed-grade component-localization panels for selected dendrites.

The default execution renders d009 only. Set ``DENDRITE_FILE_NUMS`` to one
comma-separated dendrite ID or to ``all`` to render the configured large-mesh
cohort. Unlike the d009 publication case study, these plots are descriptive:
the fixed higher-curvature grade is not assumed to be count-matched.
"""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Direct execution adds only this subdirectory to sys.path.
if not __package__:
    repository_root = Path(__file__).resolve().parents[1]
    if str(repository_root) not in sys.path:
        sys.path.insert(0, str(repository_root))

from constants.data_file_information import DSFiles
from constants.ds.hilbert_count_config import (
    DSHilbertCountConfiguration,
    PAPER_HILBERT_COUNT_CONFIGURATION,
)
from constants.ds.paths import DS_DENDRITE_COMPONENT_LOCALIZATION_DIR
from figures.ds_component_localization_panels import (
    ANNOTATED_COMPONENT_COLOR,
    AnnotationDisplay,
    add_annotation_legend,
    add_component_legend,
    add_count_summary,
    plot_annotation_mesh,
    plot_component_slice,
    set_panel_heading,
)
from scripts.ds.component_localization import (
    load_dendrite_annotations,
    load_dendrite_filtration,
    localize_slice,
    slice_metadata,
)


DEFAULT_FILE_NUM = "d009"
DEFAULT_FILE_NUMS = (DEFAULT_FILE_NUM,)
FILE_SELECTION_ENVIRONMENT_VARIABLE = "DENDRITE_FILE_NUMS"
DEFAULT_LOWER_GRADE = (0.5, 26.0)
DEFAULT_HIGHER_GRADE = (0.5, 80.0)
DEFAULT_MESH_VIEW = (18.0, -66.0)


def _validated_file_nums(file_nums: Sequence[str]) -> tuple[str, ...]:
    selected = tuple(str(file_num).strip() for file_num in file_nums)
    if not selected or any(not file_num for file_num in selected):
        raise ValueError("file_nums must contain at least one dendrite ID.")
    if len(selected) != len(set(selected)):
        raise ValueError("file_nums must contain distinct dendrite IDs.")
    invalid = [file_num for file_num in selected if not re.fullmatch(r"d\d{3}", file_num)]
    if invalid:
        raise ValueError(f"Invalid dendrite IDs: {invalid}")
    return selected


def _selected_file_nums_from_environment() -> tuple[str, ...]:
    selection = os.environ.get(
        FILE_SELECTION_ENVIRONMENT_VARIABLE,
        DEFAULT_FILE_NUM,
    ).strip()
    if selection.lower() == "all":
        return DSFiles.LARGE_FILE_NUMS
    return _validated_file_nums(selection.split(","))


def _component_annotation_line(component_count: int, annotation_count: int) -> str:
    relation = "=" if component_count == annotation_count else "·"
    return (
        f"{component_count} connected components {relation} "
        f"{annotation_count} annotations"
    )


def _grade_token(value: float) -> str:
    return f"{float(value):g}".replace("-", "minus-").replace(".", "p")


def generate_dendrite_component_localization_plot(
    *,
    data_dir: str | Path,
    file_num: str = DEFAULT_FILE_NUM,
    configuration: DSHilbertCountConfiguration = PAPER_HILBERT_COUNT_CONFIGURATION,
    lower_grade: tuple[float, float] = DEFAULT_LOWER_GRADE,
    higher_grade: tuple[float, float] = DEFAULT_HIGHER_GRADE,
    annotation_match_distance: float = 0.12,
    annotation_display: AnnotationDisplay = "all",
    mesh_view: tuple[float, float] = DEFAULT_MESH_VIEW,
    save_dir: str | Path = DS_DENDRITE_COMPONENT_LOCALIZATION_DIR,
    figure_size: tuple[float, float] = (9.0, 3.55),
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Generate descriptive fixed-grade localization panels for one dendrite."""
    (file_num,) = _validated_file_nums((file_num,))
    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")
    save_dir = Path(save_dir)
    annotation_match_distance = float(annotation_match_distance)
    if not np.isfinite(annotation_match_distance) or annotation_match_distance <= 0:
        raise ValueError("annotation_match_distance must be positive and finite.")
    if len(mesh_view) != 2:
        raise ValueError("mesh_view must contain (elevation, azimuth).")
    mesh_view = float(mesh_view[0]), float(mesh_view[1])
    if len(lower_grade) != 2 or len(higher_grade) != 2:
        raise ValueError("Each slice grade must contain (distance, curvature).")

    annotation_data = load_dendrite_annotations(data_dir, file_num)
    annotations = annotation_data.table
    included_psd_count = int((annotations["included_trial_count"] > 0).sum())
    tds, filtration = load_dendrite_filtration(
        data_dir=data_dir,
        file_num=file_num,
        configuration=configuration,
    )
    slice_specs = (
        ("Lower-curvature slice", *lower_grade),
        ("Higher-curvature slice", *higher_grade),
    )
    localized_slices = tuple(
        localize_slice(
            label=label,
            bifiltration=filtration.filtration,
            distance_threshold=float(distance),
            curvature_threshold=float(curvature),
            curvature_filtration=configuration.curvature_filtration,
            annotations=annotations,
            annotation_match_distance=annotation_match_distance,
        )
        for label, distance, curvature in slice_specs
    )
    lower_slice, higher_slice = localized_slices

    style = {
        "font.family": "sans-serif",
        "font.size": 7.0,
        "axes.linewidth": 0.55,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        figure = plt.figure(figsize=figure_size, constrained_layout=False)
        grid = figure.add_gridspec(
            1,
            3,
            width_ratios=(0.94, 1.03, 1.03),
            left=0.025,
            right=0.99,
            bottom=0.225,
            top=0.87,
            wspace=0.14,
        )
        annotation_ax = figure.add_subplot(grid[0], projection="3d")
        lower_ax = figure.add_subplot(grid[1], projection="3d")
        higher_ax = figure.add_subplot(grid[2], projection="3d")

        plot_annotation_mesh(
            annotation_ax,
            mesh=tds.mesh,
            annotations=annotations,
            view=mesh_view,
        )
        for ax, localized_slice in zip(
            (lower_ax, higher_ax),
            localized_slices,
            strict=True,
        ):
            plot_component_slice(
                ax,
                mesh=tds.mesh,
                bifiltration=filtration.filtration,
                localized_slice=localized_slice,
                annotations=annotations,
                view=mesh_view,
                annotation_display=annotation_display,
            )

        set_panel_heading(
            annotation_ax,
            title="(a) Human annotations",
            subtitle=f"{included_psd_count} annotated synapse locations",
        )
        set_panel_heading(
            lower_ax,
            title="(b) Lower curvature threshold",
            subtitle=(
                rf"$r \leq {lower_slice.distance_threshold:g}$, "
                rf"$c \geq {lower_slice.curvature_threshold:g}$"
            ),
        )
        set_panel_heading(
            higher_ax,
            title="(c) Higher curvature threshold",
            subtitle=(
                rf"$r \leq {higher_slice.distance_threshold:g}$, "
                rf"$c \geq {higher_slice.curvature_threshold:g}$"
            ),
        )
        add_count_summary(
            lower_ax,
            (
                f"{lower_slice.component_count} connected components\n"
                f"{lower_slice.localized_psd_count}/"
                f"{included_psd_count} annotations retained"
            ),
            facecolor="#f1f8fb",
            edgecolor=ANNOTATED_COMPONENT_COLOR,
        )
        add_count_summary(
            higher_ax,
            (
                _component_annotation_line(
                    higher_slice.component_count,
                    included_psd_count,
                )
                + "\n"
                + f"{higher_slice.matched_component_count} matched · "
                + f"{higher_slice.unmarked_component_count} extra · "
                + f"{included_psd_count - higher_slice.localized_psd_count} missed"
            ),
            facecolor="#f1f8fb",
            edgecolor=ANNOTATED_COMPONENT_COLOR,
        )

        add_annotation_legend(annotation_ax)
        add_component_legend(lower_ax, annotation_display)
        add_component_legend(higher_ax, annotation_display)

    filename_stem = (
        f"ds-{file_num}-component-localization_"
        f"r-{_grade_token(lower_slice.distance_threshold)}_"
        f"c-{_grade_token(lower_slice.curvature_threshold)}-"
        f"{_grade_token(higher_slice.curvature_threshold)}_"
        f"mesh-{configuration.mesh_type}_radius-{configuration.principal_radius}"
    )
    if annotation_display != "all":
        filename_stem += f"_annotations-{annotation_display}"
    png_path = save_dir / f"{filename_stem}.png"
    pdf_path = save_dir / f"{filename_stem}.pdf"
    metadata_path = save_dir / f"{filename_stem}.json"
    provenance = {
        "figure": "dendrite_component_localization_fixed_grades",
        "interpretation": (
            "Descriptive comparison at shared fixed grades. The higher-curvature "
            "slice is not assumed to be count-matched. Components without nearby "
            "markers are not asserted to be false positives or confirmed "
            "nonsynaptic protrusions."
        ),
        "file_num": file_num,
        "data_dir": str(data_dir),
        "mesh_path": str(tds.obj_file),
        "mesh_view": list(mesh_view),
        "filtration_configuration": asdict(configuration),
        "slice_grades": {
            localized_slice.label: slice_metadata(localized_slice)
            for localized_slice in localized_slices
        },
        "slice_grade_source": (
            "Shared explicit batch settings in natural coordinates; each pair is "
            "(distance threshold, curvature threshold)."
        ),
        "annotation_files": [str(path) for path in annotation_data.paths],
        "annotation_trial_counts": list(annotation_data.trial_counts),
        "included_psd_location_count": included_psd_count,
        "annotation_id_filter": "identifier contains '_sy'",
        "discarded_non_synapse_ids_by_trial": (
            annotation_data.discarded_ids_by_trial
        ),
        "annotation_marker_definition": "median nonzero PSD active-zone coordinate",
        "annotation_marker_style": (
            "The reference panel shows every PSD location included in at least "
            "one trial. Localization panels use annotation_display="
            f"{annotation_display!r}; trial dependence is retained only in metadata."
        ),
        "annotation_display": annotation_display,
        "annotation_summary": {
            "unique_synapse_ids": int(len(annotations)),
            "included_in_4_trials": int(
                annotations["included_trial_count"].eq(4).sum()
            ),
            "included_in_1_to_3_trials": int(
                annotations["included_trial_count"].between(1, 3).sum()
            ),
            "excluded_in_4_trials": int(
                annotations["included_trial_count"].eq(0).sum()
            ),
        },
        "annotation_match_distance": annotation_match_distance,
        "annotation_match_definition": (
            "An included PSD marker is assigned to its nearest selected vertex and "
            "matches that component when the Euclidean distance is at most the "
            "configured annotation_match_distance."
        ),
        "figure_size_inches": list(figure_size),
        "output_dpi": int(dpi),
        "matplotlib_version": matplotlib.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }

    if save:
        save_dir.mkdir(parents=True, exist_ok=True)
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
        "localized_slices": localized_slices,
        "provenance": provenance,
        "png_path": png_path if save else None,
        "pdf_path": pdf_path if save else None,
        "metadata_path": metadata_path if save else None,
    }


def generate_dendrite_component_localization_batch(
    *,
    data_dir: str | Path,
    file_nums: Sequence[str] = DEFAULT_FILE_NUMS,
    save_dir: str | Path = DS_DENDRITE_COMPONENT_LOCALIZATION_DIR,
    **plot_kwargs,
) -> dict[str, object]:
    """Generate serial per-dendrite figures and a reproducible batch manifest."""
    selected_file_nums = _validated_file_nums(file_nums)
    save_dir = Path(save_dir)
    generated: dict[str, dict[str, str]] = {}
    for file_num in selected_file_nums:
        result = generate_dendrite_component_localization_plot(
            data_dir=data_dir,
            file_num=file_num,
            save_dir=save_dir,
            **plot_kwargs,
        )
        generated[file_num] = {
            "png": str(result["png_path"]),
            "pdf": str(result["pdf_path"]),
            "json": str(result["metadata_path"]),
        }
        print(f"Generated {file_num}: {result['png_path']}", flush=True)

    manifest_path = save_dir / "batch_manifest.json"
    manifest = {
        "workflow": "dendrite_component_localization_fixed_grades",
        "requested_file_nums": list(selected_file_nums),
        "cohort": {
            "source": "DSFiles.LARGE_FILE_NUMS"
            if selected_file_nums == DSFiles.LARGE_FILE_NUMS
            else "explicit selection",
            "reference_mesh_type": DSFiles.LARGE_REFERENCE_MESH_TYPE,
            "minimum_vertices": DSFiles.LARGE_MIN_VERTICES,
        },
        "generated": generated,
        "failures": {},
    }
    save_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    return {"manifest": manifest, "manifest_path": manifest_path}


def main() -> None:
    """Render d009 by default, one selection, or the configured full cohort."""
    try:
        data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]).expanduser()
    except KeyError as error:
        raise RuntimeError(
            "Set DENDRITIC_SPINE_DATA_DIR to the local dendritic-spine data."
        ) from error

    file_nums = _selected_file_nums_from_environment()
    result = generate_dendrite_component_localization_batch(
        data_dir=data_dir,
        file_nums=file_nums,
    )
    print(f"Saved batch manifest: {result['manifest_path']}")


if __name__ == "__main__":
    main()
