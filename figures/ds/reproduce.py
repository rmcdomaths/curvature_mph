"""Reproduce the selected main-paper and appendix figures at their saved settings."""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path

from constants.ds.paths import DS_PUBLICATION_FIGURES_DIR

# Keep manuscript membership explicit. Supporting figures are run separately.
MAIN_FIGURES = {
    "summary": ("hilbert_count_summary_plot", "generate_paper_figure"),
}
APPENDIX_FIGURES = {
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
        "hilbert_count_survival_construction", "generate_d000_survival_construction",
    ),
}
PAPER_FIGURES = {**MAIN_FIGURES, **APPENDIX_FIGURES}


def reproduce(
    selection: str = "paper",
    *,
    data_dir: str | Path | None = None,
    output_dir: str | Path = DS_PUBLICATION_FIGURES_DIR,
) -> None:
    """Save selected PNG/PDF figures and their existing JSON provenance sidecars."""
    if selection == "paper":
        recipes = PAPER_FIGURES
    elif selection == "main":
        recipes = MAIN_FIGURES
    elif selection == "appendix":
        recipes = APPENDIX_FIGURES
    elif selection in PAPER_FIGURES:
        recipes = {selection: PAPER_FIGURES[selection]}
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
        kwargs = {"publication_save_dir": Path(output_dir).expanduser()}
        if name != "curvature-percentiles":
            kwargs["data_dir"] = data_dir
        print(f"Rendering {name}", flush=True)
        result = generate(**kwargs)
        for kind in ("png", "pdf", "json"):
            path = result.get(kind) or result.get(
                "metadata_path" if kind == "json" else f"{kind}_path"
            )
            print(f"  {kind.upper()}: {path}", flush=True)


def main() -> None:
    """Select all manuscript figures, a manuscript section, or one figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "selection", nargs="?", default="paper",
        choices=("paper", "main", "appendix", *PAPER_FIGURES),
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=DS_PUBLICATION_FIGURES_DIR)
    args = parser.parse_args()
    reproduce(args.selection, data_dir=args.data_dir, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
