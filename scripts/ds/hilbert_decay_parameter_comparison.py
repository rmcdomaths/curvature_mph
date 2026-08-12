"""Compare degree-0 Hilbert decays with human dendritic-spine counts."""

from __future__ import annotations

import json
import os
import pickle
import platform
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import multipers as mp
import numpy as np
import pandas as pd

from constants.data_file_information import DSFiles
from constants.ds_hilbert_decay import PRINCIPAL_RADII_BY_MESH
from scripts.ds.compute_minimal_presentations import (
    CURVATURE_TYPES,
    DISTANCE_FILTRATIONS,
    MESH_TYPES,
    minimal_presentation_directory,
    validated_principal_radius,
)
from scripts.ds.hilbert_decay import hilbert_decay_metrics
from tda.vectorizations import (
    compute_hilbert_signed_measure,
    integrate_hilbert_signed_measure,
)


HILBERT_DEGREE = 0
ANNOTATION_TRIALS = (1, 2, 3, 4)
CURVATURE_FILTRATION_BY_TYPE = {
    "k1": "superlevel",
    "k2": "superlevel",
    "mean": "superlevel",
    "gaussian_prod": "superlevel",
}
MINIMAL_PRESENTATION_PARAMETERS = (
    "distance_filtration",
    "curvature_type",
    "curvature_filtration",
    "mesh_type",
    "principal_radius",
)
RANGE_SELECTION_PARAMETERS = (
    "min_dist",
    "max_dist",
    "lower_percentile",
    "upper_percentile",
)
PARAMETER_CHOICE_KEYS = {
    "name",
    *MINIMAL_PRESENTATION_PARAMETERS,
    *RANGE_SELECTION_PARAMETERS,
    "distance_range",
    "curvature_range",
}

PRINCIPAL_RADII_BY_MESH = {
    "original": range(12, 20),
    "smooth": range(12, 20),
    "smooth_resized": range(2, 9),
}

def _validated_range(values: object, *, name: str) -> tuple[float, float]:
    try:
        lower, upper = values
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain exactly two values") from error
    lower, upper = float(lower), float(upper)
    if not np.isfinite(lower) or not np.isfinite(upper) or upper <= lower:
        raise ValueError(f"{name} must contain finite values with lower < upper")
    return lower, upper


def _validated_resolution(resolution: tuple[int, int]) -> tuple[int, int]:
    if len(resolution) != 2:
        raise ValueError("hilbert_resolution must contain exactly two values")
    values = tuple(int(value) for value in resolution)
    if any(value <= 0 for value in values) or any(
        float(original) != value for original, value in zip(resolution, values)
    ):
        raise ValueError("hilbert_resolution values must be positive integers")
    return values


def _validated_parameter_choices(
    parameter_choices: Sequence[Mapping[str, object]],
) -> tuple[dict[str, object], ...]:
    choices = []
    names = set()
    for parameter_choice in parameter_choices:
        choice = dict(parameter_choice)
        missing = PARAMETER_CHOICE_KEYS - choice.keys()
        unexpected = choice.keys() - PARAMETER_CHOICE_KEYS
        if missing or unexpected:
            raise ValueError(
                "Each parameter choice must contain exactly "
                f"{sorted(PARAMETER_CHOICE_KEYS)}; missing={sorted(missing)}, "
                f"unexpected={sorted(unexpected)}"
            )

        choice["name"] = str(choice["name"])
        if not choice["name"] or choice["name"] in names:
            raise ValueError("Parameter-choice names must be nonempty and unique")
        names.add(choice["name"])

        for parameter in MINIMAL_PRESENTATION_PARAMETERS[:-1]:
            choice[parameter] = str(choice[parameter])
        choice["principal_radius"] = validated_principal_radius(
            choice["principal_radius"]
        )
        for parameter in RANGE_SELECTION_PARAMETERS:
            choice[parameter] = float(choice[parameter])
            if not np.isfinite(choice[parameter]):
                raise ValueError(f"{parameter} must be finite")
        if choice["min_dist"] < 0:
            raise ValueError("min_dist must be nonnegative")
        if choice["max_dist"] <= 0:
            raise ValueError("max_dist must be positive")
        if choice["min_dist"] >= choice["max_dist"]:
            raise ValueError("min_dist must be strictly smaller than max_dist")
        if not 0 <= choice["lower_percentile"] < choice["upper_percentile"] <= 100:
            raise ValueError(
                "lower_percentile and upper_percentile must satisfy "
                "0 <= lower < upper <= 100"
            )
        choice["distance_range"] = _validated_range(
            choice["distance_range"],
            name="distance_range",
        )
        if not np.allclose(
            choice["distance_range"],
            (choice["min_dist"], choice["max_dist"]),
            rtol=0,
            atol=0,
        ):
            raise ValueError(
                "distance_range must equal the selected (min_dist, max_dist)"
            )
        choice["curvature_range"] = _validated_range(
            choice["curvature_range"],
            name="curvature_range",
        )
        minimal_presentation_directory(
            Path("."),
            **{
                parameter: choice[parameter]
                for parameter in MINIMAL_PRESENTATION_PARAMETERS
            },
        )
        choices.append(choice)

    if not choices:
        raise ValueError("parameter_choices must contain at least one choice")
    return tuple(choices)


def _load_human_spine_counts(
    data_dir: Path,
    file_nums: Sequence[str],
) -> dict[str, tuple[int, ...]]:
    counts = {file_num: [] for file_num in file_nums}
    for trial in ANNOTATION_TRIALS:
        annotation_path = data_dir / f"spine_head_analysis.trial_{trial}.csv"
        if not annotation_path.is_file():
            raise FileNotFoundError(f"Annotation file not found: {annotation_path}")

        annotations = pd.read_csv(annotation_path)
        missing_columns = {"sy", "exclude"} - set(annotations.columns)
        if missing_columns:
            raise ValueError(
                f"Annotation file {annotation_path} is missing columns "
                f"{sorted(missing_columns)}"
            )
        if annotations["exclude"].isna().any() or not annotations[
            "exclude"
        ].isin((True, False)).all():
            raise ValueError(
                f"Annotation file {annotation_path} has invalid exclude values"
            )

        object_ids = annotations["sy"].astype("string").str[:4]
        available_file_nums = set(object_ids.dropna())
        for file_num in file_nums:
            if file_num not in available_file_nums:
                raise ValueError(
                    f"Dendrite {file_num} is absent from annotation file "
                    f"{annotation_path}"
                )
            sample_exclusions = annotations.loc[object_ids == file_num, "exclude"]
            counts[file_num].append(int((~sample_exclusions).sum()))

    return {file_num: tuple(values) for file_num, values in counts.items()}


def _load_degree_zero_minimal_presentation(path: Path) -> object:
    if not path.is_file():
        raise FileNotFoundError(f"Minimal presentation not found: {path}")
    with path.open("rb") as file:
        minimal_presentations = pickle.load(file)
    if not isinstance(minimal_presentations, Mapping) or HILBERT_DEGREE not in (
        minimal_presentations
    ):
        raise ValueError(
            f"Minimal presentation {path} does not contain homological degree "
            f"{HILBERT_DEGREE}"
        )
    return minimal_presentations[HILBERT_DEGREE]


def compute_and_save_hilbert_decay_parameter_comparison(
    *,
    data_dir: str | Path,
    minimal_presentation_root: str | Path,
    output_dir: str | Path,
    file_nums: Sequence[str],
    parameter_choices: Sequence[Mapping[str, object]],
    hilbert_resolution: tuple[int, int] = (100, 100),
    overwrite: bool = False,
) -> dict[str, object]:
    """Compute per-dendrite Hilbert-decay parameter-comparison metrics."""
    data_dir = Path(data_dir).expanduser()
    minimal_presentation_root = Path(minimal_presentation_root).expanduser()
    output_dir = Path(output_dir).expanduser()
    file_nums = tuple(str(file_num) for file_num in file_nums)
    if not file_nums or len(set(file_nums)) != len(file_nums):
        raise ValueError("file_nums must be nonempty and contain no duplicates")
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dendritic-spine data directory not found: {data_dir}")
    if not minimal_presentation_root.is_dir():
        raise FileNotFoundError(
            "Minimal-presentation root not found: "
            f"{minimal_presentation_root}"
        )
    if not isinstance(overwrite, bool):
        raise ValueError("overwrite must be True or False")

    choices = _validated_parameter_choices(parameter_choices)
    hilbert_resolution = _validated_resolution(hilbert_resolution)
    metrics_path = output_dir / "hilbert_decay_parameter_comparison_metrics.csv"
    metadata_path = output_dir / "hilbert_decay_parameter_comparison_metadata.json"
    if not overwrite:
        existing_paths = [
            path for path in (metrics_path, metadata_path) if path.exists()
        ]
        if existing_paths:
            raise FileExistsError(
                "Parameter-comparison output already exists; set overwrite=True "
                f"to replace it: {existing_paths[0]}"
            )

    human_spine_counts = _load_human_spine_counts(data_dir, file_nums)
    grouped_choices = {}
    for choice in choices:
        key = tuple(choice[parameter] for parameter in MINIMAL_PRESENTATION_PARAMETERS)
        grouped_choices.setdefault(key, []).append(choice)

    rows = []
    processed_count = 0
    total_comparisons = len(choices) * len(file_nums)
    for key, range_choices in grouped_choices.items():
        minimal_presentation_parameters = dict(
            zip(MINIMAL_PRESENTATION_PARAMETERS, key)
        )
        presentation_dir = minimal_presentation_directory(
            minimal_presentation_root,
            **minimal_presentation_parameters,
        )
        for file_num in file_nums:
            presentation_path = presentation_dir / f"{file_num}_minpres.pkl"
            minimal_presentation = _load_degree_zero_minimal_presentation(
                presentation_path
            )
            signed_measure = compute_hilbert_signed_measure(
                minimal_presentation,
                HILBERT_DEGREE,
            )
            for choice in range_choices:
                hilbert_matrix = integrate_hilbert_signed_measure(
                    signed_measure,
                    distance_range=choice["distance_range"],
                    curvature_range=choice["curvature_range"],
                    curvature_filtration=choice["curvature_filtration"],
                    resolution=hilbert_resolution,
                )
                counts = human_spine_counts[file_num]
                rows.append(
                    {
                        "file_num": file_num,
                        "configuration": choice["name"],
                        **minimal_presentation_parameters,
                        **{
                            parameter: choice[parameter]
                            for parameter in RANGE_SELECTION_PARAMETERS
                        },
                        "distance_min": choice["distance_range"][0],
                        "distance_max": choice["distance_range"][1],
                        "curvature_min": choice["curvature_range"][0],
                        "curvature_max": choice["curvature_range"][1],
                        "hilbert_resolution_distance": hilbert_resolution[0],
                        "hilbert_resolution_curvature": hilbert_resolution[1],
                        **{
                            f"human_count_{trial}": count
                            for trial, count in zip(
                                ANNOTATION_TRIALS,
                                counts,
                                strict=True,
                            )
                        },
                        **hilbert_decay_metrics(hilbert_matrix, counts),
                    }
                )
                processed_count += 1
                if processed_count % 10_000 == 0:
                    print(
                        f"Processed {processed_count:,}/{total_comparisons:,} "
                        "comparisons"
                    )

    metrics = pd.DataFrame(rows)
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "data_dir": str(data_dir),
        "minimal_presentation_root": str(minimal_presentation_root),
        "output_dir": str(output_dir),
        "file_nums": list(file_nums),
        "annotation_files": [
            str(data_dir / f"spine_head_analysis.trial_{trial}.csv")
            for trial in ANNOTATION_TRIALS
        ],
        "parameter_choices": list(choices),
        "hilbert_degree": HILBERT_DEGREE,
        "hilbert_resolution": list(hilbert_resolution),
        "metrics_path": str(metrics_path),
        "python_version": platform.python_version(),
        "multipers_version": mp.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(metrics_path, index=False)
    with metadata_path.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    return {
        "metrics": metrics,
        "metadata": metadata,
        "metrics_path": metrics_path,
        "metadata_path": metadata_path,
    }


if __name__ == "__main__":
    from constants.specifications import Routine
    from preprocess.curvature_percentiles import TCurvaturePercentiles

    script_dir = Path(__file__).resolve().parent
    #data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"])
    data_dir = Path("/Users/renkin/Documents/data/dendritic_spine_data/Neuropil-selected")
    minimal_presentation_root = script_dir / "outputs"
    min_dist_values = [0.2, 0.25, 0.3, 0.35]
    max_dist_values = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.2]
    distance_ranges = [
        (float(min_dist), float(max_dist))
        for min_dist in min_dist_values
        for max_dist in max_dist_values
        if min_dist < max_dist
    ]
    lower_percentiles = [82.5, 85, 87.5]
    upper_percentiles = [97, 97.5, 98, 98.5, 99,99.5]
    parameter_choices = []
    overwrite = True

    curvature_percentiles_dir = script_dir / "curvature_percentiles"
    curvature_percentiles_by_mesh_and_radius = {}
    load_percentiles = Routine(
        do_compute=False,
        do_save=False,
        do_load=True,
        do_plot=False,
    )
    for mesh_type in MESH_TYPES:
        for principal_radius in PRINCIPAL_RADII_BY_MESH[mesh_type]:
            t_curvature_percentiles = TCurvaturePercentiles(
                save_dir=curvature_percentiles_dir,
                file_prefix=f"{mesh_type}_curvature_percentiles",
                principal_radius=principal_radius,
                routine=load_percentiles,
            )
            curvature_percentiles_by_mesh_and_radius[
                (mesh_type, principal_radius)
            ] = t_curvature_percentiles

    for mesh_type in MESH_TYPES:
        for principal_radius in PRINCIPAL_RADII_BY_MESH[mesh_type]:
            for curvature_type in CURVATURE_TYPES:
                curvature_filtration = CURVATURE_FILTRATION_BY_TYPE[curvature_type]
                for lower_percentile in lower_percentiles:
                    for upper_percentile in upper_percentiles:
                        t_curvature_percentiles = (
                            curvature_percentiles_by_mesh_and_radius[
                                (mesh_type, principal_radius)
                            ]
                        )
                        curvature_range = (
                            t_curvature_percentiles.curvature_value_at_percentile(
                                curvature_type=curvature_type,
                                percentile=lower_percentile,
                            ),
                            t_curvature_percentiles.curvature_value_at_percentile(
                                curvature_type=curvature_type,
                                percentile=upper_percentile,
                            ),
                        )
                        for min_dist, max_dist in distance_ranges:
                            distance_range = (min_dist, max_dist)
                            for distance_filtration in DISTANCE_FILTRATIONS:
                                parameter_choices.append(
                                    {
                                        "name": (
                                            f"distance-{distance_filtration}_"
                                            f"mesh-{mesh_type}_curvature-"
                                            f"{curvature_type}-{curvature_filtration}_"
                                            f"radius-{principal_radius}_min-dist-"
                                            f"{min_dist:g}_max-dist-{max_dist:g}_"
                                            f"curvature-percentiles-"
                                            f"{lower_percentile:g}-{upper_percentile:g}"
                                        ),
                                        "distance_filtration": distance_filtration,
                                        "curvature_type": curvature_type,
                                        "curvature_filtration": curvature_filtration,
                                        "mesh_type": mesh_type,
                                        "principal_radius": principal_radius,
                                        "min_dist": min_dist,
                                        "max_dist": max_dist,
                                        "lower_percentile": lower_percentile,
                                        "upper_percentile": upper_percentile,
                                        "distance_range": distance_range,
                                        "curvature_range": curvature_range,
                                    }
                                )

    result = compute_and_save_hilbert_decay_parameter_comparison(
        data_dir=data_dir,
        minimal_presentation_root=minimal_presentation_root,
        output_dir=minimal_presentation_root / "hilbert_decay_parameter_comparison",
        file_nums=DSFiles.LARGE_FILE_NUMS,
        parameter_choices=parameter_choices,
        overwrite=overwrite,
    )
    print(f"Saved parameter-comparison metrics: {result['metrics_path']}")
    print(f"Saved parameter-comparison metadata: {result['metadata_path']}")
