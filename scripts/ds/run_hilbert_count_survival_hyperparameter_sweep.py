"""Run a Hilbert-count survival sweep against human spine counts."""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path

import multipers as mp
import numpy as np
import pandas as pd

from constants.data_file_information import DSFiles
from constants.ds.hilbert_count_config import (
    PAPER_HILBERT_COUNT_CONFIGURATION,
    PRINCIPAL_RADII_BY_MESH,
)
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR,
    DS_HILBERT_COUNT_SURVIVAL_SWEEP_ROOT,
    DS_MINIMAL_PRESENTATIONS_ROOT,
)
from constants.specifications import (
    PresetFiltrationSpecifications,
    Routine,
    THilbertMatrixSpecification,
    TMPHSpecification,
)
from preprocess.bio_data import TDS
from scripts.ds.precompute_minimal_presentations import (
    CURVATURE_TYPES,
    DISTANCE_FILTRATIONS,
    MESH_TYPES,
    minimal_presentation_directory,
)
from scripts.ds.hilbert_count import hilbert_count_survival_metrics
from tda.filtrations import TFiltration
from tda.mph import TMPH
from tda.vectorizations import TVectorize

HILBERT_DEGREE = 0
ANNOTATION_TRIALS = (1, 2, 3, 4)
CURVATURE_FILTRATION_BY_TYPE = {
    "k1": "superlevel",
    "k2": "superlevel",
    "mean": "superlevel",
    "gaussian_prod": "superlevel",
}
MINIMAL_PRESENTATION_HYPERPARAMETERS = (
    "distance_filtration",
    "curvature_type",
    "curvature_filtration",
    "mesh_type",
    "principal_radius",
)
RANGE_SELECTION_HYPERPARAMETERS = (
    "min_dist",
    "max_dist",
    "lower_percentile",
    "upper_percentile",
)


def compute_and_save_hilbert_count_survival_hyperparameter_sweep(
    *,
    data_dir: str | Path,
    minimal_presentation_root: str | Path,
    output_dir: str | Path,
    file_nums: Sequence[str],
    hyperparameter_configurations: Sequence[Mapping[str, object]],
    sweep_name: str | None = None,
    hilbert_resolution: tuple[int, int] = (100, 100),
    exclude_flagged_spine_annotations: bool = (
        PAPER_HILBERT_COUNT_CONFIGURATION.exclude_flagged_spine_annotations
    ),
    overwrite: bool = False,
) -> dict[str, object]:
    """Compute metrics for a Hilbert-count survival hyperparameter sweep."""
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
    metrics_path = output_dir / "per_dendrite_metrics.csv"
    metadata_path = output_dir / "metadata.json"
    if not overwrite:
        existing_paths = [
            path for path in (metrics_path, metadata_path) if path.exists()
        ]
        if existing_paths:
            raise FileExistsError(
                "Hyperparameter-sweep output already exists; set overwrite=True "
                f"to replace it: {existing_paths[0]}"
            )

    human_spine_counts = {}
    load = Routine(
        do_compute=False,
        do_save=False,
        do_load=True,
        do_plot=False,
    )
    compute = Routine(
        do_compute=True,
        do_save=False,
        do_load=False,
        do_plot=False,
    )
    mph_specification = TMPHSpecification(
        degrees=[HILBERT_DEGREE],
        compute_targets="minpres",
        quantize=False,
    )
    grouped_choices = {}
    for configuration in hyperparameter_configurations:
        key = tuple(
            configuration[hyperparameter]
            for hyperparameter in MINIMAL_PRESENTATION_HYPERPARAMETERS
        )
        grouped_choices.setdefault(key, []).append(configuration)

    rows = []
    processed_count = 0
    total_comparisons = len(hyperparameter_configurations) * len(file_nums)
    for key, range_choices in grouped_choices.items():
        minimal_presentation_hyperparameters = dict(
            zip(MINIMAL_PRESENTATION_HYPERPARAMETERS, key)
        )
        presentation_dir = minimal_presentation_directory(
            minimal_presentation_root,
            **minimal_presentation_hyperparameters,
        )
        filtration_specification = PresetFiltrationSpecifications(
            distance_filtration=minimal_presentation_hyperparameters[
                "distance_filtration"
            ],
            curvature_type=minimal_presentation_hyperparameters["curvature_type"],
            curvature_filtration=minimal_presentation_hyperparameters[
                "curvature_filtration"
            ],
        ).get(data_type="DS")
        for file_num in file_nums:
            presentation_path = presentation_dir / f"{file_num}_minpres.pkl"
            load_spine_counts = file_num not in human_spine_counts
            tds = TDS(
                file_num=file_num,
                data_dir=data_dir,
                save_dir=presentation_dir,
                mesh_type=minimal_presentation_hyperparameters["mesh_type"],
                principal_radius=minimal_presentation_hyperparameters[
                    "principal_radius"
                ],
                load_obj=False,
                load_spine_counts=load_spine_counts,
                exclude_flagged_spine_annotations=exclude_flagged_spine_annotations,
            )
            if load_spine_counts:
                human_spine_counts[file_num] = tds.spine_counts
            filtration = TFiltration(
                t_bio_data=tds,
                filtration_specification=filtration_specification,
                generate_filtration=False,
            )
            mph = TMPH(
                t_filtration=filtration,
                mph_specification=mph_specification,
                routine=load,
            )
            if not isinstance(mph.computed_minpres, Mapping) or (
                HILBERT_DEGREE not in mph.computed_minpres
            ):
                raise ValueError(
                    f"Minimal presentation {presentation_path} does not contain "
                    f"homological degree {HILBERT_DEGREE}"
                )

            for configuration in range_choices:
                vectorization = TVectorize(
                    t_mph=mph,
                    vectorization_specification=THilbertMatrixSpecification(
                        degrees=[HILBERT_DEGREE],
                        distance_range=configuration["distance_range"],
                        curvature_range=configuration["curvature_range"],
                        resolution=hilbert_resolution,
                    ),
                    routine=compute,
                )
                hilbert_matrix = np.asarray(
                    vectorization.computed[HILBERT_DEGREE]
                )
                counts = human_spine_counts[file_num]
                rows.append(
                    {
                        "file_num": file_num,
                        "configuration": configuration["configuration"],
                        **minimal_presentation_hyperparameters,
                        **{
                            hyperparameter: configuration[hyperparameter]
                            for hyperparameter in RANGE_SELECTION_HYPERPARAMETERS
                        },
                        "distance_min": configuration["distance_range"][0],
                        "distance_max": configuration["distance_range"][1],
                        "curvature_min": configuration["curvature_range"][0],
                        "curvature_max": configuration["curvature_range"][1],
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
                        **hilbert_count_survival_metrics(hilbert_matrix, counts),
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
        "sweep_name": sweep_name,
        "data_dir": str(data_dir),
        "minimal_presentation_root": str(minimal_presentation_root),
        "output_dir": str(output_dir),
        "file_nums": list(file_nums),
        "annotation_files": [
            str(data_dir / f"spine_head_analysis.trial_{trial}.csv")
            for trial in ANNOTATION_TRIALS
        ],
        "exclude_flagged_spine_annotations": (
            exclude_flagged_spine_annotations
        ),
        "human_annotation_policy": (
            "exclude rows marked exclude"
            if exclude_flagged_spine_annotations
            else "include rows marked exclude"
        ),
        "hyperparameter_configurations": list(hyperparameter_configurations),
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
    from preprocess.curvature_percentiles import TCurvaturePercentiles

    sweep_name = "sweep"
    data_dir = Path(os.environ["DENDRITIC_SPINE_DATA_DIR"])
    minimal_presentation_root = DS_MINIMAL_PRESENTATIONS_ROOT
    min_dist_values = [0.3, 0.35,0.4]
    max_dist_values = [0.6, 0.7, 0.8, 0.9]
    distance_ranges = [
        (float(min_dist), float(max_dist))
        for min_dist in min_dist_values
        for max_dist in max_dist_values
        if min_dist < max_dist
    ]
    lower_percentiles = [82.5, 85, 87.5]
    upper_percentiles = [93,94,95,96,97, 97.5, 98, 98.5, 99]
    hyperparameter_configurations = []
    overwrite = False

    curvature_percentiles_dir = DS_CURVATURE_PERCENTILES_DIR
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
                                hyperparameter_configurations.append(
                                    {
                                        "configuration": (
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

    result = compute_and_save_hilbert_count_survival_hyperparameter_sweep(
        data_dir=data_dir,
        minimal_presentation_root=minimal_presentation_root,
        output_dir=DS_HILBERT_COUNT_SURVIVAL_SWEEP_ROOT / sweep_name,
        file_nums=DSFiles.LARGE_FILE_NUMS,
        hyperparameter_configurations=hyperparameter_configurations,
        sweep_name=sweep_name,
        exclude_flagged_spine_annotations=(
            PAPER_HILBERT_COUNT_CONFIGURATION.exclude_flagged_spine_annotations
        ),
        overwrite=overwrite,
    )
    print(f"Saved hyperparameter-sweep metrics: {result['metrics_path']}")
    print(f"Saved hyperparameter-sweep metadata: {result['metadata_path']}")
