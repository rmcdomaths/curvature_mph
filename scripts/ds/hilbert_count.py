from collections.abc import Sequence

import numpy as np


def count_survival_function(
    counts: np.ndarray,
    thresholds: np.ndarray,
) -> np.ndarray:
    """Return the fraction of count values at least each threshold."""
    count_values = np.asarray(counts)
    if count_values.size == 0:
        raise ValueError("counts are empty")

    thresholds = np.asarray(thresholds)
    if thresholds.ndim != 1:
        raise ValueError("thresholds must be a one-dimensional array")

    return np.asarray(
        [np.mean(count_values >= threshold) for threshold in thresholds],
        dtype=float,
    )


def hilbert_count_probability_distribution(
    hilbert_matrix: np.ndarray,
) -> np.ndarray:
    """Return the empirical mass function of the nonnegative Hilbert counts.

    Entry ``k`` of the returned array is the fraction of parameter-grid points
    whose Hilbert value is exactly ``k``. Thus, the array sums to one and its
    tail sums give the Hilbert-count survival function.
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


def hilbert_count_survival_metrics(
    hilbert_matrix: np.ndarray,
    human_spine_counts: Sequence[int],
) -> dict[str, float]:
    """Compare Hilbert-count and human-count survival functions."""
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
    difference = count_survival_function(
        matrix,
        thresholds,
    ) - count_survival_function(counts, thresholds)

    squared_l2_distance = float(np.sum(difference**2))

    return {
        "squared_l2_distance": squared_l2_distance,
        "l2_distance": float(np.sqrt(squared_l2_distance)),
        "l1_distance": float(np.sum(np.abs(difference))),
        "signed_bias": float(np.sum(difference)),
    }


def _checked_hilbert_counts(hilbert_matrix: np.ndarray) -> np.ndarray:
    """Return a nonempty Hilbert matrix of nonnegative integer counts."""
    matrix = np.asarray(hilbert_matrix)
    if matrix.size == 0:
        raise ValueError("hilbert matrix is empty")
    if (
        not np.all(np.isfinite(matrix))
        or np.any(matrix < 0)
        or not np.all(matrix == np.floor(matrix))
    ):
        raise ValueError("hilbert matrix must contain nonnegative integer counts")
    return matrix


def hilbert_count_survival_l1_distance(
    first_hilbert_matrix: np.ndarray,
    second_hilbert_matrix: np.ndarray,
) -> float:
    """Return sum_k |H_1(k) - H_2(k)| over integer thresholds k >= 1.

    Each H is the fraction of entries of its own matrix with count >= k, so
    the matrices may cover different parameter grids. For nonnegative integer
    counts this equals the Wasserstein-1 distance between the two Hilbert-count
    distributions, in units of counts.
    """
    first = _checked_hilbert_counts(first_hilbert_matrix)
    second = _checked_hilbert_counts(second_hilbert_matrix)
    thresholds = np.arange(1, int(max(first.max(), second.max())) + 1, dtype=int)
    if thresholds.size == 0:
        return 0.0
    difference = count_survival_function(
        first, thresholds,
    ) - count_survival_function(second, thresholds)
    return float(np.sum(np.abs(difference)))


def hilbert_count_survival_l1_norm(hilbert_matrix: np.ndarray) -> float:
    """Return sum_k H(k) over integer thresholds k >= 1.

    For nonnegative integer counts this equals the mean Hilbert count over the
    matrix entries.
    """
    matrix = _checked_hilbert_counts(hilbert_matrix)
    thresholds = np.arange(1, int(matrix.max()) + 1, dtype=int)
    if thresholds.size == 0:
        return 0.0
    return float(np.sum(count_survival_function(matrix, thresholds)))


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
