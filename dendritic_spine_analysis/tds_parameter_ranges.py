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

# Replace max_dist with something more principal, like 1/3 of the
# smallest diameter of a rectangle containing the mesh.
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
        curvature_percentiles_dir=curvature_percentiles_dir,
    )

    if curvature_type not in percentiles_df.columns:
        raise ValueError(
            f"No curvature values found for curvature_type {curvature_type!r}."
        )

    radius = int(principal_radius)
    percentile_range = (float(lower_percentile), float(upper_percentile))
    missing_percentiles = [
        percentile
        for percentile in percentile_range
        if (radius, percentile) not in percentiles_df.index
    ]
    if missing_percentiles:
        raise ValueError(
            f"Percentiles {tuple(missing_percentiles)} were not found for "
            f"principal_radius {radius}."
        )

    return (
        float(percentiles_df.loc[(radius, percentile_range[0]), curvature_type]),
        float(percentiles_df.loc[(radius, percentile_range[1]), curvature_type]),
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


def plot_curvature_percentiles_t_bio_data(
    t_bio_data: TBioData,
    curvature_type: str,
    curvature_filtration: str = "sublevel",
    trim_percentile: float = 0.5,
    swap_axes: bool = False,
):
    percentiles, percentile_values = _fixed_t_bio_data_curvature_percentiles(
        t_bio_data=t_bio_data,
        curvature_type=curvature_type,
        trim_percentile=trim_percentile,
    )

    if curvature_filtration == "superlevel":
        percentiles = 100 - percentiles
        label = "percentile above threshold"
    elif curvature_filtration == "sublevel":
        label = "percentile below threshold"
    else:
        raise ValueError("curvature_filtration must be 'sublevel' or 'superlevel'.")

    fig, ax = plt.subplots()
    if swap_axes:
        ax.plot(percentiles, percentile_values)
        ax.set_ylabel("curvature threshold")
        ax.set_xlabel(label)
    else:
        ax.plot(percentile_values, percentiles)
        ax.set_xlabel("curvature threshold")
        ax.set_ylabel(label)

    return fig, ax


def _load_curvature_percentile_data(
    mesh_type: str,
    curvature_percentiles_dir: Path | str,
):
    from dendritic_spine_analysis.curvature_percentiles import load_curvature_percentiles

    return load_curvature_percentiles(
        dir=curvature_percentiles_dir,
        mesh_type=mesh_type,
    )["percentile_data"]


def _load_edge_length_percentile_data(
    edge_length_percentiles_dir: Path | str,
):
    from dendritic_spine_analysis.edge_length_percentiles import (
        load_edge_length_percentiles,
    )

    return load_edge_length_percentiles(
        dir=edge_length_percentiles_dir,
    )["percentile_data"]


def _curvature_percentiles(
    percentiles_df,
    principal_radius: int,
    curvature_type: str,
):
    if curvature_type not in percentiles_df.columns:
        raise ValueError(
            f"No curvature values found for curvature_type {curvature_type!r}."
        )

    radius_df = percentiles_df.xs(int(principal_radius), level="principal_radius")
    percentiles = radius_df.index.to_numpy(dtype=float)
    percentile_values = radius_df[curvature_type].to_numpy(dtype=float)

    return percentiles, percentile_values


def plot_curvature_percentiles(
    mesh_type: str,
    curvature_type: str,
    principal_radius: int,
    curvature_percentiles_dir: Path | str = Path("curvature_percentiles"),
    curvature_filtration: str = "sublevel",
    trim_percentile: float = 0.5,
    swap_axes: bool = False,
):
    percentiles_df = _load_curvature_percentile_data(
        mesh_type=mesh_type,
        curvature_percentiles_dir=curvature_percentiles_dir,
    )
    percentiles, percentile_values = _curvature_percentiles(
        percentiles_df=percentiles_df,
        principal_radius=principal_radius,
        curvature_type=curvature_type,
    )

    keep = (
        np.isfinite(percentile_values)
        & (percentiles >= trim_percentile)
        & (percentiles <= 100.0 - trim_percentile)
    )
    percentiles = percentiles[keep]
    percentile_values = percentile_values[keep]
    if percentiles.size == 0:
        raise ValueError("No imported curvature percentiles remain after filtering.")

    if curvature_filtration == "superlevel":
        percentiles = 100 - percentiles
        label = "percentile above threshold"
    elif curvature_filtration == "sublevel":
        label = "percentile below threshold"
    else:
        raise ValueError("curvature_filtration must be 'sublevel' or 'superlevel'.")

    fig, ax = plt.subplots()
    if swap_axes:
        ax.plot(percentiles, percentile_values)
        ax.set_ylabel("curvature threshold")
        ax.set_xlabel(label)
    else:
        ax.plot(percentile_values, percentiles)
        ax.set_xlabel("curvature threshold")
        ax.set_ylabel(label)

    return fig, ax
