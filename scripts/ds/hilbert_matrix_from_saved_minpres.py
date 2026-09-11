"""Load and vectorize degree-0 dendrite minimal presentations."""

from pathlib import Path

import numpy as np

from constants.specifications import (
    PresetFiltrationSpecifications, Routine, THilbertMatrixSpecification,
    TMPHSpecification,
)
from preprocess.bio_data import TDS
from preprocess.curvature_percentiles import TCurvaturePercentiles
from tda.filtrations import TFiltration
from tda.mph import TMPH
from tda.vectorizations import TVectorize

HILBERT_DEGREE = 0


def hilbert_matrix_from_saved_minpres(
    tds: TDS,
    *,
    distance_filtration: str,
    curvature_type: str,
    curvature_filtration: str,
    distance_range: tuple[float, float],
    curvature_range: tuple[float, float],
    hilbert_resolution: tuple[int, int],
) -> np.ndarray:
    """Return a (distance, curvature) matrix from the presentation in tds.save_dir.

    The supplied TDS need not load geometry. Vectorization runs in memory;
    the existing TMPH and TVectorize classes handle loading and computation.
    """
    filtration = TFiltration(
        t_bio_data=tds,
        filtration_specification=PresetFiltrationSpecifications(
            distance_filtration=distance_filtration,
            curvature_type=curvature_type,
            curvature_filtration=curvature_filtration,
        ).get(data_type="DS"),
        generate_filtration=False,
    )
    mph = TMPH(
        t_filtration=filtration,
        mph_specification=TMPHSpecification(
            degrees=[HILBERT_DEGREE], compute_targets="minpres", quantize=False,
        ),
        routine=Routine(do_compute=False, do_save=False, do_load=True, do_plot=False),
    )
    vectorization = TVectorize(
        t_mph=mph,
        vectorization_specification=THilbertMatrixSpecification(
            degrees=[HILBERT_DEGREE],
            distance_range=distance_range,
            curvature_range=curvature_range,
            resolution=hilbert_resolution,
        ),
        routine=Routine(do_compute=True, do_save=False, do_load=False, do_plot=False),
    )
    return np.asarray(vectorization.computed[HILBERT_DEGREE])


def curvature_range_for_mesh(
    *,
    mesh_type: str,
    principal_radius: int,
    curvature_type: str,
    curvature_percentiles: tuple[float, float],
    curvature_percentiles_dir: Path,
) -> tuple[tuple[float, float], Path]:
    """Resolve pooled percentile bounds for one mesh type and principal radius."""
    curvature_percentile_data = TCurvaturePercentiles(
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
    curvature_range = tuple(
        curvature_percentile_data.curvature_value_at_percentile(
            curvature_type=curvature_type,
            percentile=percentile,
        )
        for percentile in curvature_percentiles
    )
    curvature_percentiles_path = curvature_percentiles_dir / (
        f"{mesh_type}_curvature_percentiles_radius-{principal_radius}.csv"
    )
    return curvature_range, curvature_percentiles_path
