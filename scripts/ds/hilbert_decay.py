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
