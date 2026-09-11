from pathlib import Path

from constants.specifications import Routine

from preprocess.curvature_percentiles import TCurvaturePercentiles


def curvature_range_from_saved_percentiles(
    mesh_type: str,
    principal_radius: int,
    curvature_type: str,
    curvature_percentiles: tuple[float, float],
    curvature_percentiles_dir: Path,
) -> tuple[tuple[float, float], Path]:
    """Resolve pooled percentile bounds for one mesh type and principal radius from precomputed curvature percentiles"""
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
