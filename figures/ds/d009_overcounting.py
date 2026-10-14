"""Show why a correct component count need not identify the correct spines.

The figure overlays PSD/synapse coordinates from four annotation trials on
d009 and compares two degree-0 bifiltration slices. One slice retains every
included PSD location. The other has exactly as many connected components as
included PSD locations but misses several of those locations while retaining
components without nearby markers.

Components without a nearby marker are descriptive geometric candidates, not
confirmed nonsynaptic protrusions.
"""

from __future__ import annotations

import json
import os
import warnings
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


from constants.ds.hilbert_count_config import (
    DSHilbertCountConfiguration,
    PAPER_HILBERT_COUNT_CONFIGURATION,
)
from constants.ds.paths import DS_PUBLICATION_FIGURES_DIR
from figures.ds.component_localization_panels import (
    ANNOTATED_COMPONENT_COLOR,
    AnnotationDisplay,
    PERSPECTIVE_FOCAL_LENGTH,
    add_count_summary,
    component_legend_handles,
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


FILE_NUM = "d009"

# Natural-coordinate curvature thresholds, customized by principal radius.
CURVATURE_THRESHOLDS_BY_PRINCIPAL_RADIUS: dict[int, dict[str, float]] = {
    8: {"annotation_preserving": 26.0, "count_matched": 80.0},
    10: {"annotation_preserving": 26.0, "count_matched": 80.0},
    12: {"annotation_preserving": 26.0, "count_matched": 80.0},
    14: {"annotation_preserving": 26.0, "count_matched": 80.0},
}


def generate_d009_overcounting_plot(
    *,
    data_dir: str | Path,
    configuration: DSHilbertCountConfiguration = PAPER_HILBERT_COUNT_CONFIGURATION,
    annotation_preserving_grade: tuple[float, float] | None = None,
    count_matched_grade: tuple[float, float] | None = None,
    annotation_match_distance: float = 0.12,
    annotation_display: AnnotationDisplay = "all",
    mesh_view: tuple[float, float] = (18.0, -66.0),
    publication_save_dir: str | Path | None = None,
    figure_size: tuple[float, float] = (7.0, 3.55),
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Generate the d009 count-versus-localization case-study figure."""
    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")
    if publication_save_dir is None:
        publication_save_dir = DS_PUBLICATION_FIGURES_DIR
    publication_save_dir = Path(publication_save_dir)
    annotation_match_distance = float(annotation_match_distance)
    if not np.isfinite(annotation_match_distance) or annotation_match_distance <= 0:
        raise ValueError("annotation_match_distance must be positive and finite.")
    if len(mesh_view) != 2:
        raise ValueError("mesh_view must contain (elevation, azimuth).")
    mesh_view = float(mesh_view[0]), float(mesh_view[1])
    if annotation_preserving_grade is None or count_matched_grade is None:
        curvature_thresholds = CURVATURE_THRESHOLDS_BY_PRINCIPAL_RADIUS[
            configuration.principal_radius
        ]
        if annotation_preserving_grade is None:
            annotation_preserving_grade = (
                0.5, curvature_thresholds["annotation_preserving"]
            )
        if count_matched_grade is None:
            count_matched_grade = (0.5, curvature_thresholds["count_matched"])
    if len(annotation_preserving_grade) != 2 or len(count_matched_grade) != 2:
        raise ValueError("Each slice grade must contain (distance, curvature).")

    annotation_data = load_dendrite_annotations(data_dir, FILE_NUM)
    annotations = annotation_data.table
    included_psd_count = int((annotations["included_trial_count"] > 0).sum())
    tds, filtration = load_dendrite_filtration(
        data_dir=data_dir,
        file_num=FILE_NUM,
        configuration=configuration,
    )
    slice_specs = (
        ("Annotation-preserving slice", *annotation_preserving_grade),
        ("Count-matched slice", *count_matched_grade),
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
    annotation_preserving, count_matched = localized_slices
    if annotation_preserving.localized_psd_count != included_psd_count:
        raise ValueError(
            "The annotation-preserving slice does not localize every included PSD."
        )
    if count_matched.component_count != included_psd_count:
        warnings.warn(
            "The count-matched slice does not contain exactly as many components as "
            f"included PSD locations ({count_matched.component_count} components, "
            f"{included_psd_count} included PSD locations).",
            UserWarning,
            stacklevel=2,
        )
    if count_matched.localized_psd_count >= included_psd_count:
        warnings.warn(
            "The count-matched slice does not demonstrate a localization mismatch "
            f"({count_matched.localized_psd_count} localized PSD locations, "
            f"{included_psd_count} included PSD locations).",
            UserWarning,
            stacklevel=2,
        )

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
        preserving_ax = figure.add_subplot(grid[1], projection="3d")
        count_matched_ax = figure.add_subplot(grid[2], projection="3d")

        plot_annotation_mesh(
            annotation_ax,
            mesh=tds.mesh,
            annotations=annotations,
            view=mesh_view,
        )
        for ax, localized_slice in zip(
            (preserving_ax, count_matched_ax),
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
                color_annotations_by_match=True,
            )

        set_panel_heading(
            annotation_ax,
            title="(a) Human annotations",
            subtitle=f"{included_psd_count} annotated synapse locations",
        )
        set_panel_heading(
            preserving_ax,
            title="(b) Lower curvature threshold",
            subtitle=(
                rf"$r = {annotation_preserving.distance_threshold:g}$, "
                rf"$c = {annotation_preserving.curvature_threshold:g}$"
            ),
        )
        set_panel_heading(
            count_matched_ax,
            title="(c) Higher curvature threshold",
            subtitle=(
                rf"$r = {count_matched.distance_threshold:g}$, "
                rf"$c = {count_matched.curvature_threshold:g}$"
            ),
        )
        for ax, localized_slice in zip(
            (preserving_ax, count_matched_ax), localized_slices, strict=True
        ):
            add_count_summary(
                ax,
                (
                    f"{localized_slice.component_count} components · "
                    f"{included_psd_count} annotations\n"
                    f"{localized_slice.matched_component_count} matched · "
                    f"{localized_slice.unmarked_component_count} extra · "
                    f"{included_psd_count - localized_slice.localized_psd_count} missed"
                ),
                facecolor="#f1f8fb",
                edgecolor=ANNOTATED_COMPONENT_COLOR,
                y=-0.085,
            )

        legend_handles = component_legend_handles(
            "all", color_annotations_by_match=True,
        )
        legend_handles[2].set_label("Reference / matched annotation")
        figure.legend(
            handles=legend_handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.08),
            ncol=4,
            frameon=False,
            fontsize=8.0,
            handlelength=1.2,
            handletextpad=0.4,
            columnspacing=1.2,
        )

    filename_stem = (
        f"ds-{FILE_NUM}-count-matched-components_"
        f"mesh-{configuration.mesh_type}_radius-{configuration.principal_radius}"
    )
    png_path = publication_save_dir / f"{filename_stem}.png"
    pdf_path = publication_save_dir / f"{filename_stem}.pdf"
    metadata_path = publication_save_dir / f"{filename_stem}.json"
    provenance = {
        "figure": "d009_count_matched_components",
        "interpretation": (
            "A component total equal to the number of included PSD locations does "
            "not imply localization of those same PSD-associated protrusions. "
            "Components without nearby markers are not asserted to be false positives "
            "or confirmed nonsynaptic protrusions."
        ),
        "file_num": FILE_NUM,
        "data_dir": str(data_dir),
        "mesh_path": str(tds.obj_file),
        "mesh_view": list(mesh_view),
        "mesh_projection": {
            "type": "perspective",
            "focal_length": PERSPECTIVE_FOCAL_LENGTH,
            "rear_marker_treatment": (
                "Projection-occluded markers are softly de-emphasized and drawn "
                "beneath the mesh and filtration-component surfaces."
            ),
        },
        "filtration_configuration": asdict(configuration),
        "slice_grades": {
            localized_slice.label: slice_metadata(localized_slice)
            for localized_slice in localized_slices
        },
        "slice_grade_source": (
            "Explicit figure settings in natural coordinates; each pair is "
            "(distance threshold, curvature threshold)."
        ),
        "annotation_files": [str(path) for path in annotation_data.paths],
        "annotation_trial_counts": list(annotation_data.trial_counts),
        "included_psd_location_count": included_psd_count,
        "annotation_marker_definition": "median nonzero PSD active-zone coordinate",
        "annotation_marker_style": (
            "The reference panel shows every PSD location included in at least "
            "one trial in gold. Localization panels show matched annotations in "
            "gold and missed annotations in vermilion according to "
            f"annotation_display={annotation_display!r}; trial dependence is "
            "retained only in metadata."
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
        "localized_slices": localized_slices,
        "provenance": provenance,
        "png_path": png_path if save else None,
        "pdf_path": pdf_path if save else None,
        "metadata_path": metadata_path if save else None,
    }


def main() -> None:
    """Generate the d009 case-study figure from the local mesh and annotations."""
    try:
        data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]).expanduser()
    except KeyError as error:
        raise RuntimeError(
            "Set DENDRITIC_SPINE_DATA_DIR to the local dendritic-spine data."
        ) from error

    result = generate_d009_overcounting_plot(data_dir=data_dir)
    print(f"Saved PNG: {result['png_path']}")
    print(f"Saved PDF: {result['pdf_path']}")
    print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
