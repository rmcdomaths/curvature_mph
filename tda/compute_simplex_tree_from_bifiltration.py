from __future__ import annotations

from typing import Any

import multipers as mp
import numpy as np

from constants.bifiltration_types import GradeArray, SimplicialBifiltration


def _normalize_grade_arrays(values: list[GradeArray], tol: float) -> list[GradeArray]:
    """Snap to the existing tolerance grid, deduplicate, and sort birth grades."""
    if not values:
        return []
    lengths = np.fromiter((len(grades) for grades in values), dtype=np.int64)
    offsets = np.concatenate(([0], np.cumsum(lengths)))
    packed = np.concatenate(values, axis=0)
    if tol > 0:
        # np.rint, like Python round, uses nearest-even rounding at half steps.
        packed = np.rint(packed / tol) * tol
    result = []
    for start, stop in zip(offsets[:-1], offsets[1:]):
        grades = packed[start:stop]
        order = np.lexsort((grades[:, 1], grades[:, 0]))
        grades = grades[order]
        keep = np.ones(len(grades), dtype=bool)
        keep[1:] = np.any(grades[1:] != grades[:-1], axis=1)
        result.append(grades[keep])
    return result


def _insert_grade_batch(st: Any, simplices: np.ndarray, grades: list[GradeArray], dtype: Any) -> None:
    """Insert dense batches grouped by corner count, with bounded temporary storage."""
    by_corner_count: dict[int, list[int]] = {}
    for index, corners in enumerate(grades):
        by_corner_count.setdefault(len(corners), []).append(index)
    for corner_count, indices in by_corner_count.items():
        if corner_count == 0:
            raise ValueError("Cannot insert a simplex with no birth grades.")
        # No padding, and at most 65,536 grades per batch unless a single staircase exceeds that size. 
        # These limits affect memory use only.
        batch_size = min(4096, max(1, 65536 // corner_count))
        for start in range(0, len(indices), batch_size):
            selected = indices[start:start + batch_size]
            st.insert_batch(
                np.ascontiguousarray(simplices[selected].T, dtype=np.int64),
                np.stack([grades[index] for index in selected], dtype=dtype),
            )


def build_multipers_simplex_tree_from_bifiltration(
    bif: SimplicialBifiltration,
    *,
    dtype: Any = np.float64,
) -> Any:
    """Batch-insert (radius, internal curvature) grades from a valid bifiltration.

    Preserve tolerance snapping and deduplication. Multipers maintains face
    compatibility during insertion, creating faces or lowering their grades
    where needed; this adapter does not validate the input complex separately.
    """
    st = mp.SimplexTreeMulti(num_parameters=2, kcritical=True, dtype=dtype)
    for simplices, grades in (
        (np.arange(len(bif.V), dtype=np.int64)[:, None], bif.filtvalsV),
        (bif.E, bif.filtvalsE),
        (bif.T, bif.filtvalsT),
    ):
        _insert_grade_batch(st, simplices, _normalize_grade_arrays(grades, bif.tol), dtype)
    return st
