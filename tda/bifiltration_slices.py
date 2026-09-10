"""Select simplices at grades of a geodesic bifiltration."""

from __future__ import annotations

import numpy as np

from constants.bifiltration_types import SimplicialBifiltration


def required_radius_at_curvature(
    corners: list[tuple[float, float]],
    curvature_coordinate: float,
    tolerance: float = 1e-12,
) -> float:
    """Return the minimum radius at an internal curvature coordinate, or infinity.

    Corners are (radius, curvature) pairs with increasing radius and decreasing
    curvature. Superlevel coordinates are already sign-transformed. Tolerance
    applies only to curvature comparisons.
    """
    if not corners or curvature_coordinate < corners[-1][1] - tolerance:
        return np.inf
    if curvature_coordinate >= corners[0][1] - tolerance:
        return float(corners[0][0])

    lower, upper = 0, len(corners) - 1
    selected = None
    while lower <= upper:
        middle = (lower + upper) // 2
        if corners[middle][1] <= curvature_coordinate + tolerance:
            selected = middle
            upper = middle - 1
        else:
            lower = middle + 1
    return float(corners[selected][0]) if selected is not None else np.inf


def bifiltration_masks(
    bifiltration: SimplicialBifiltration,
    curvature_coordinate: float,
    distance_threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return vertex, edge, and triangle masks at an internal filtration grade.

    Radius comparison is inclusive and exact; curvature uses the helper's
    default tolerance. All three simplex grade lists must be present.
    """
    masks = tuple(
        np.asarray(
            [
                distance_threshold
                >= required_radius_at_curvature(corners, curvature_coordinate)
                for corners in filtration_values
            ],
            dtype=bool,
        )
        for filtration_values in (
            bifiltration.filtvalsV,
            bifiltration.filtvalsE,
            bifiltration.filtvalsT,
        )
    )
    return masks
