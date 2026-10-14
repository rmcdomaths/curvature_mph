"""Reproduce manuscript and supporting dendritic-spine figures at saved settings."""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path

from constants.ds.paths import (
    DS_DENDRITE_COMPONENT_LOCALIZATION_DIR,
    DS_DENDRITE_COMPONENT_LOCALIZATION_GALLERY_DIR,
    DS_PUBLICATION_FIGURES_DIR,
)
from constants.data_file_information import DSFiles

# Keep manuscript membership explicit, separate from supporting diagnostics.
MAIN_FIGURES = {
    "summary": ("hilbert_count_summary_plot", "generate_paper_figure"),
}
APPENDIX_FIGURES = {
    "counting-roi": ("hilbert_count_roi", "generate_hilbert_count_roi"),
    "overcounting": ("d009_overcounting", "generate_d009_overcounting_plot"),
    "localization-failures": (
        "component_localization_failure_examples",
        "generate_component_localization_failure_examples",
    ),
    "curvature-percentiles": (
        "curvature_percentile_selection", "generate_curvature_percentile_selection_figure",
    ),
    "curvature-comparison": (
        "hilbert_count_curvature_comparison", "generate_curvature_type_survival_comparison",
    ),
    "mesh-comparison": (
        "hilbert_count_mesh_comparison", "generate_mesh_type_survival_comparison",
    ),
    "distance-d000": (
        "hilbert_count_distance_comparison", "generate_d000_distance_filtration_comparison",
    ),
    "survival-construction": (
        "hilbert_count_survival_construction", "generate_d004_survival_construction",
    ),
    "human-survival-construction": (
        "human_count_survival_construction", "generate_human_count_survival_construction",
    ),
}
PAPER_FIGURES = {**MAIN_FIGURES, **APPENDIX_FIGURES}
SUPPORTING_FIGURES = {
    "bifiltration-overview": (
        "geodesic_bifiltration_overview", "generate_geodesic_bifiltration_overview",
    ),
    "curvature-distribution": (
        "curvature_distribution", "generate_curvature_distribution_figure",
    ),
    "all-dendrites": (
        "hilbert_count_all_dendrites", "generate_all_dendrite_hilbert_count_appendix",
    ),
    "bound-sensitivity": (
        "hilbert_count_bound_sensitivity", "generate_hilbert_count_bound_sensitivity",
    ),
    "localization-gallery": (
        "component_localization_gallery", "generate_component_localization_gallery",
    ),
    "localization-all": (
        "dendrite_component_localization", "generate_dendrite_component_localization_batch",
    ),
}
ALL_FIGURES = {**PAPER_FIGURES, **SUPPORTING_FIGURES}
FIGURE_GROUPS = {
    "paper": PAPER_FIGURES,
    "main": MAIN_FIGURES,
    "appendix": APPENDIX_FIGURES,
    "supporting": SUPPORTING_FIGURES,
    "all": ALL_FIGURES,
}
LOCALIZATION_OUTPUT_DIRS = {
    "localization-gallery": DS_DENDRITE_COMPONENT_LOCALIZATION_GALLERY_DIR,
    "localization-all": DS_DENDRITE_COMPONENT_LOCALIZATION_DIR,
}


def reproduce(
    selection: str = "paper",
    *,
    data_dir: str | Path | None = None,
    output_dir: str | Path | None = None,
) -> None:
    """Save selected PNG/PDF figures and their existing JSON provenance sidecars."""
    if selection in FIGURE_GROUPS:
        recipes = FIGURE_GROUPS[selection]
    elif selection in ALL_FIGURES:
        recipes = {selection: ALL_FIGURES[selection]}
    else:
        raise ValueError(f"Unknown figure selection: {selection!r}")

    if any(name != "curvature-percentiles" for name in recipes):
        data_dir = data_dir or os.environ.get("DENDRITIC_SPINE_DATA_DIR")
        if data_dir is None:
            raise ValueError("Set DENDRITIC_SPINE_DATA_DIR or pass --data-dir.")
        data_dir = Path(data_dir).expanduser()
        if not data_dir.is_dir():
            raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")

    for name, (module_name, function_name) in recipes.items():
        module = importlib.import_module(f"figures.ds.{module_name}")
        generate = getattr(module, function_name)
        destination = Path(
            output_dir if output_dir is not None else
            LOCALIZATION_OUTPUT_DIRS.get(name, DS_PUBLICATION_FIGURES_DIR)
        ).expanduser()
        output_argument = "save_dir" if name in LOCALIZATION_OUTPUT_DIRS else "publication_save_dir"
        kwargs = {output_argument: destination}
        if name != "curvature-percentiles":
            kwargs["data_dir"] = data_dir
        if name == "localization-all":
            kwargs["file_nums"] = DSFiles.LARGE_FILE_NUMS
        print(f"Rendering {name}", flush=True)
        result = generate(**kwargs)
        if name == "localization-all":
            print(f"  Manifest: {result['manifest_path']}", flush=True)
            continue
        for kind in ("png", "pdf", "json"):
            path = result.get(kind) or result.get(
                "metadata_path" if kind == "json" else f"{kind}_path"
            )
            print(f"  {kind.upper()}: {path}", flush=True)


def main() -> None:
    """Select a figure group or one figure; default to the manuscript set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "selection", nargs="?", default="paper",
        choices=(*FIGURE_GROUPS, *ALL_FIGURES),
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument(
        "--output-dir", type=Path,
        help="Override recipe output directories; otherwise use their canonical locations.",
    )
    args = parser.parse_args()
    reproduce(args.selection, data_dir=args.data_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
