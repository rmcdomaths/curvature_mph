"""Collect dendritic-spine component-localization examples in one figure."""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from math import ceil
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

from constants.ds.hilbert_count_config import (
    DSHilbertCountConfiguration,
    PAPER_HILBERT_COUNT_CONFIGURATION,
)
from constants.ds.paths import DS_DENDRITE_COMPONENT_LOCALIZATION_GALLERY_DIR
from figures.ds_component_localization_panels import (
    ANNOTATED_COMPONENT_COLOR,
    AnnotationDisplay,
    add_count_summary,
    component_legend_handles,
    plot_component_slice,
    set_panel_heading,
)
from scripts.ds.component_localization import (
    load_dendrite_annotations,
    load_dendrite_filtration,
    localize_slice,
    slice_metadata,
)


@dataclass(frozen=True)
class ComponentLocalizationExample:
    """One explicitly selected dendrite, bifiltration grade, and view."""

    file_num: str
    grade: tuple[float, float]
    view: tuple[float, float] = (18.0, -72.0)
    title: str | None = None
    note: str | None = None


DEFAULT_EXAMPLES = (
    ComponentLocalizationExample("d014", (0.35, 25.0)),
    ComponentLocalizationExample("d009", (0.35, 25.0)),
    ComponentLocalizationExample("d000", (0.35, 25.0)),
)


def _filename_value(value: float) -> str:
    return f"{float(value):g}".replace("-", "m").replace(".", "p")


def generate_component_localization_gallery(
    *,
    data_dir: str | Path,
    examples: Sequence[ComponentLocalizationExample] = DEFAULT_EXAMPLES,
    configuration: DSHilbertCountConfiguration = PAPER_HILBERT_COUNT_CONFIGURATION,
    annotation_match_distance: float = 0.12,
    annotation_display: AnnotationDisplay = "all",
    columns: int = 3,
    panel_size: tuple[float, float] = (2.8, 3.0),
    save_dir: str | Path = DS_DENDRITE_COMPONENT_LOCALIZATION_GALLERY_DIR,
    figure_name: str = "dendrite_component_localization_gallery",
    dpi: int = 600,
    save: bool = True,
    show: bool = False,
    close: bool = True,
) -> dict[str, object]:
    """Render explicitly configured component-localization examples."""
    examples = tuple(examples)
    if not examples:
        raise ValueError("examples must contain at least one localization example.")
    if columns < 1:
        raise ValueError("columns must be positive.")
    if not np.isfinite(annotation_match_distance) or annotation_match_distance <= 0:
        raise ValueError("annotation_match_distance must be positive and finite.")
    data_dir = Path(data_dir).expanduser()
    save_dir = Path(save_dir)
    rows = ceil(len(examples) / columns)

    style = {
        "font.family": "sans-serif",
        "font.size": 7.0,
        "axes.linewidth": 0.55,
        "savefig.facecolor": "white",
    }
    with plt.rc_context(style):
        figure = plt.figure(
            figsize=(columns * panel_size[0], rows * panel_size[1]),
            constrained_layout=False,
        )
        grid = figure.add_gridspec(
            rows,
            columns,
            left=0.02,
            right=0.98,
            bottom=0.13 / rows,
            top=0.91,
            hspace=0.24,
            wspace=0.08,
        )
        axes = []
        results = []
        for index, example in enumerate(examples):
            ax = figure.add_subplot(
                grid[index // columns, index % columns],
                projection="3d",
            )
            annotation_data = load_dendrite_annotations(data_dir, example.file_num)
            tds, filtration = load_dendrite_filtration(
                data_dir=data_dir,
                file_num=example.file_num,
                configuration=configuration,
            )
            distance_threshold, curvature_threshold = example.grade
            localized_slice = localize_slice(
                label=example.file_num,
                bifiltration=filtration.filtration,
                distance_threshold=distance_threshold,
                curvature_threshold=curvature_threshold,
                curvature_filtration=configuration.curvature_filtration,
                annotations=annotation_data.table,
                annotation_match_distance=annotation_match_distance,
            )
            plot_component_slice(
                ax,
                mesh=tds.mesh,
                bifiltration=filtration.filtration,
                localized_slice=localized_slice,
                annotations=annotation_data.table,
                view=example.view,
                annotation_display=annotation_display,
            )
            set_panel_heading(
                ax,
                title=example.title or example.file_num,
                subtitle=(
                    rf"$r \leq {distance_threshold:g}$, "
                    rf"$c \geq {curvature_threshold:g}$"
                ),
            )
            annotation_count = len(localized_slice.annotation_matches)
            summary = (
                f"{localized_slice.component_count} components · "
                f"{annotation_count} annotations\n"
                f"{localized_slice.matched_component_count} matched · "
                f"{localized_slice.unmarked_component_count} extra · "
                f"{annotation_count - localized_slice.localized_psd_count} missed"
            )
            if example.note:
                summary += f"\n{example.note}"
            add_count_summary(
                ax,
                summary,
                facecolor="#f1f8fb",
                edgecolor=ANNOTATED_COMPONENT_COLOR,
            )
            axes.append(ax)
            results.append(
                {
                    "example": asdict(example),
                    "mesh_path": str(tds.obj_file),
                    "annotation_paths": [
                        str(path) for path in annotation_data.paths
                    ],
                    "annotation_trial_counts": list(annotation_data.trial_counts),
                    "discarded_non_synapse_ids_by_trial": (
                        annotation_data.discarded_ids_by_trial
                    ),
                    "localization": slice_metadata(localized_slice),
                }
            )

        for index in range(len(examples), rows * columns):
            ax = figure.add_subplot(grid[index // columns, index % columns])
            ax.set_axis_off()

        figure.legend(
            handles=component_legend_handles(annotation_display),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.015 / rows),
            ncol=3,
            frameon=False,
            fontsize=6.2,
            handlelength=1.2,
            handletextpad=0.4,
            columnspacing=1.2,
        )

    grades = {example.grade for example in examples}
    grade_token = (
        f"r-{_filename_value(next(iter(grades))[0])}_"
        f"c-{_filename_value(next(iter(grades))[1])}"
        if len(grades) == 1
        else "grades-varied"
    )
    filename_stem = (
        f"{figure_name.replace('_', '-')}_"
        f"samples-{'-'.join(example.file_num for example in examples)}_"
        f"{grade_token}_"
        f"mesh-{configuration.mesh_type}_"
        f"radius-{_filename_value(configuration.principal_radius)}"
    )
    png_path = save_dir / f"{filename_stem}.png"
    pdf_path = save_dir / f"{filename_stem}.pdf"
    metadata_path = save_dir / f"{filename_stem}.json"
    provenance = {
        "figure": figure_name,
        "interpretation": (
            "Descriptive component-localization examples. Unmarked components "
            "are geometric candidates, not confirmed false positives or "
            "nonsynaptic protrusions."
        ),
        "filtration_configuration": asdict(configuration),
        "annotation_match_distance": annotation_match_distance,
        "annotation_display": annotation_display,
        "annotation_match_definition": (
            "An included PSD marker matches the component containing its nearest "
            "selected vertex when their Euclidean distance is at most the "
            "configured annotation_match_distance."
        ),
        "annotation_policy": (
            "Median nonzero PSD active-zone coordinate per synapse ID; match "
            "locations included in at least one of four trials and display "
            f"annotation markers according to annotation_display={annotation_display!r}."
        ),
        "annotation_id_filter": "identifier contains '_sy'",
        "examples": results,
        "figure_size_inches": list(figure.get_size_inches()),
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
        "samples": results,
        "provenance": provenance,
        "png_path": png_path if save else None,
        "pdf_path": pdf_path if save else None,
        "metadata_path": metadata_path if save else None,
    }


def main() -> None:
    """Render the examples configured in ``DEFAULT_EXAMPLES``."""
    try:
        data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"])
    except KeyError as error:
        raise RuntimeError(
            "Set DENDRITIC_SPINE_DATA_DIR to the local dendritic-spine data."
        ) from error
    result = generate_component_localization_gallery(data_dir=data_dir)
    print(f"Saved PNG: {result['png_path']}")
    print(f"Saved PDF: {result['pdf_path']}")
    print(f"Saved provenance: {result['metadata_path']}")


if __name__ == "__main__":
    main()
