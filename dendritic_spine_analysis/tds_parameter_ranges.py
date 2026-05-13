from pathlib import Path
import sys
import matplotlib.pyplot as plt
import numpy as np


project_root = Path(__file__).resolve().parents[1]
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from preprocess.bio_data import TBioData


def edge_length_quantile(t_bio_data: TBioData, quantile: float = 0.95) -> float:
    edge_lengths = np.asarray(t_bio_data.mesh.edges_unique_length, dtype=float)
    return float(np.quantile(edge_lengths, quantile))

#replace max_dist with something more principal, like 1/3 of the smallest diameter of a rectangle containing the mesh
def determine_distance_range(t_bio_data: TBioData, edge_quantile: float = 0.95, edge_length_factor: float = 1.05, max_dist = 0.8) -> tuple[float, float]:
    min_distance = edge_length_quantile(t_bio_data=t_bio_data, quantile=edge_quantile) * edge_length_factor
    max_distance = max_dist
    return (min_distance, max_distance)


def _curvature_filtration_values(
    t_bio_data: TBioData,
    curvature_type: str,
    curvature_filtration: str = "sublevel",
):
    curvature_values = np.asarray(t_bio_data.curvatures[curvature_type], dtype=float)

    if curvature_filtration == "superlevel":
        curvature_values = -curvature_values
    elif curvature_filtration != "sublevel":
        raise ValueError("curvature_filtration must be 'sublevel' or 'superlevel'.")

    return np.sort(curvature_values[np.isfinite(curvature_values)])


def plot_curvature_filtration_distribution(
    t_bio_data: TBioData,
    curvature_type: str,
    curvature_filtration: str = "sublevel",
    quantile: float = 0.005,
):
    filtration_values = _curvature_filtration_values(
        t_bio_data=t_bio_data,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
    )
    relative_counts = np.arange(1, filtration_values.size + 1) / filtration_values.size

    fig, ax = plt.subplots()
    ax.plot(filtration_values, relative_counts)
    ax.set_xlim(tuple(np.quantile(filtration_values, [quantile, 1.0 - quantile])))
    ax.set_xlabel("filtration threshold")
    ax.set_ylabel("relative quantity below threshold")

    return fig, ax


def plot_curvature_filtration_quantiles(
    t_bio_data: TBioData,
    curvature_type: str,
    curvature_filtration: str = "sublevel",
    quantile: float = 0.005,
):
    filtration_values = _curvature_filtration_values(
        t_bio_data=t_bio_data,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
    )
    quantiles = np.linspace(quantile, 1.0 - quantile, filtration_values.size)

    fig, ax = plt.subplots()
    ax.plot(quantiles, np.quantile(filtration_values, quantiles))
    ax.set_xlabel("quantile")
    ax.set_ylabel("filtration value")

    return fig, ax
