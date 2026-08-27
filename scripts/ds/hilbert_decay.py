from collections.abc import Sequence

import numpy as np


def hilbert_decay(
    hilbert_matrix: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Return the fraction of Hilbert-matrix entries at least each threshold."""
    matrix = np.asarray(hilbert_matrix)
    if matrix.size == 0:
        raise ValueError("hilbert matrix is empty")

    thresholds = np.asarray(thresholds)
    if thresholds.ndim != 1:
        raise ValueError("thresholds must be a one-dimensional array")

    return np.asarray(
        [np.mean(matrix >= threshold) for threshold in thresholds],
        dtype=float,
    )


def hilbert_count_probability_distribution(
    hilbert_matrix: np.ndarray,
) -> np.ndarray:
    """Return the empirical mass function of the nonnegative Hilbert counts.

    Entry ``k`` of the returned array is the fraction of parameter-grid points
    whose Hilbert value is exactly ``k``. Thus, the array sums to one and its
    survival function is the Hilbert decay curve.
    """
    matrix = np.asarray(hilbert_matrix)
    if matrix.size == 0:
        raise ValueError("hilbert matrix is empty")
    if (
        not np.all(np.isfinite(matrix))
        or np.any(matrix < 0)
        or not np.all(matrix == np.floor(matrix))
    ):
        raise ValueError("hilbert matrix must contain nonnegative integer counts")

    counts = matrix.astype(int, copy=False).ravel()
    return np.bincount(counts).astype(float) / counts.size


def hilbert_decay_metrics(
    hilbert_matrix: np.ndarray,
    human_spine_counts: Sequence[int],
) -> dict[str, float]:
    """Compare Hilbert and empirical human-count survival curves."""
    matrix = np.asarray(hilbert_matrix)
    counts = np.asarray(human_spine_counts)

    if matrix.size == 0:
        raise ValueError("hilbert matrix is empty")
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError("human spine counts must be a nonempty sequence")
    if (
        not np.all(np.isfinite(matrix))
        or np.any(matrix < 0)
        or not np.all(matrix == np.floor(matrix))
    ):
        raise ValueError("hilbert matrix must contain nonnegative integer counts")
    if (
        not np.all(np.isfinite(counts))
        or np.any(counts < 0)
        or not np.all(counts == np.floor(counts))
    ):
        raise ValueError("human spine counts must be nonnegative integers")

    maximum_threshold = int(max(np.max(matrix), np.max(counts)))
    thresholds = np.arange(1, maximum_threshold + 1, dtype=int)
    difference = hilbert_decay(matrix, thresholds) - hilbert_decay(counts,thresholds)

    squared_l2_distance = float(np.sum(difference**2))

    return {
        "squared_l2_distance": squared_l2_distance,
        "l2_distance": float(np.sqrt(squared_l2_distance)),
        "l1_distance": float(np.sum(np.abs(difference))),
        "signed_bias": float(np.sum(difference)),
    }


def estimate_spine_count_from_hilbert_matrix(
    hilbert_matrix: np.ndarray,
    percentage: float,
) -> int:
    """Estimate spine count from the floored upper-quantile Hilbert value."""
    if not 0 < percentage <= 1:
        raise ValueError("percentage must be greater than 0 and at most 1")

    values = np.asarray(hilbert_matrix).ravel()
    if values.size == 0:
        raise ValueError("hilbert matrix is empty")

    kth_largest = np.sort(values)[values.size - int(np.ceil(percentage * values.size))]
    return int(np.floor(kth_largest))
