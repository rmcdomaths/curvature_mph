from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np


project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from preprocess.bio_data import TBioData


def edge_length_percentile_for_spine(
    t_bio_data: TBioData,
    percentile: float = 95.0,
) -> float:
    edge_lengths = np.asarray(t_bio_data.mesh.edges_unique_length, dtype=float)
    return float(np.percentile(edge_lengths, percentile))

def determine_distance_range_for_spine(
    t_bio_data: TBioData,
    edge_percentile: float = 95.0,
    edge_length_factor: float = 1.05,
    max_dist=0.8,
) -> tuple[float, float]:
    min_distance = (
        edge_length_percentile_for_spine(
            t_bio_data=t_bio_data,
            percentile=edge_percentile,
        )
        * edge_length_factor
    )
    max_distance = max_dist
    return (min_distance, max_distance)


def determine_distance_range_from_edge_length_percentiles(
    mesh_type: str,
    edge_percentile: float = 95.0,
    edge_length_factor: float = 1.05,
    max_dist=0.8,
    edge_length_percentiles_dir: Path | str = Path("edge_length_percentiles"),
) -> tuple[float, float]:
    percentiles_df = _load_edge_length_percentile_data(
        edge_length_percentiles_dir=edge_length_percentiles_dir,
    )

    if mesh_type not in percentiles_df.columns:
        raise ValueError(f"No edge-length values found for mesh_type {mesh_type!r}.")

    percentile = float(edge_percentile)
    if percentile not in percentiles_df.index:
        raise ValueError(f"Percentile {percentile} was not found.")

    min_distance = (
        float(percentiles_df.loc[percentile, mesh_type]) * edge_length_factor
    )
    return (min_distance, max_dist)


def determine_curvature_range_from_percentiles(
    mesh_type: str,
    curvature_type: str,
    principal_radius: int,
    lower_percentile: float,
    upper_percentile: float,
    curvature_percentiles_dir: Path | str = Path("curvature_percentiles"),
) -> tuple[float, float]:
    percentiles_df = _load_curvature_percentile_data(
        mesh_type=mesh_type,
        principal_radius=principal_radius,
        curvature_percentiles_dir=curvature_percentiles_dir,
    )

    return curvature_range_from_percentile_data(
        percentiles_df=percentiles_df,
        curvature_type=curvature_type,
        lower_percentile=lower_percentile,
        upper_percentile=upper_percentile,
    )


def curvature_range_from_percentile_data(
    percentiles_df,
    curvature_type: str,
    lower_percentile: float,
    upper_percentile: float,
) -> tuple[float, float]:
    """Select a curvature range from one loaded principal-radius table."""

    if curvature_type not in percentiles_df.columns:
        raise ValueError(
            f"No curvature values found for curvature_type {curvature_type!r}."
        )

    percentile_range = (float(lower_percentile), float(upper_percentile))
    missing_percentiles = [
        percentile
        for percentile in percentile_range
        if percentile not in percentiles_df.index
    ]
    if missing_percentiles:
        raise ValueError(
            f"Percentiles {tuple(missing_percentiles)} were not found."
        )

    return (
        float(percentiles_df.loc[percentile_range[0], curvature_type]),
        float(percentiles_df.loc[percentile_range[1], curvature_type]),
    )


def _fixed_t_bio_data_curvature_percentiles(
    t_bio_data: TBioData,
    curvature_type: str,
    trim_percentile: float = 0.5,
):
    curvature_values = np.asarray(t_bio_data.curvatures[curvature_type], dtype=float)
    percentiles = np.linspace(
        trim_percentile,
        100.0 - trim_percentile,
        400,
    )
    percentile_values = np.percentile(curvature_values, percentiles)
    return percentiles, percentile_values


def _load_curvature_percentile_data(
    mesh_type: str,
    principal_radius: int,
    curvature_percentiles_dir: Path | str,
):
    from constants.specifications import Routine
    from preprocess.curvature_percentiles import TCurvaturePercentiles

    t_curvature_percentiles = TCurvaturePercentiles(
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
    return t_curvature_percentiles.computed


def _load_edge_length_percentile_data(
    edge_length_percentiles_dir: Path | str,
):
    from scripts.ds.edge_length_percentiles import (
        load_edge_length_percentiles,
    )

    return load_edge_length_percentiles(
        dir=edge_length_percentiles_dir,
    )["percentile_data"]
