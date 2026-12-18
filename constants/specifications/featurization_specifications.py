import numpy as np
from scipy import ndimage

from constants.todo import LRtoImplement
from .base import TSpecification


def split_landscape_integrals(landscape, threshold_fraction=0.2):
    # Minor is the connected component containing the peak along the max-curvature axis
    # (last column). Major is everything else. If that peak is below threshold, there is
    # no minor region and major is the whole landscape.
    threshold = landscape.max() * threshold_fraction
    mask = landscape > threshold
    labeled, n_components = ndimage.label(mask)

    i_max = int(np.argmax(landscape[:, -1]))
    min_distance_offset = int(0.05 * landscape.shape[0])
    if n_components == 0 or not mask[i_max, -1] or i_max < min_distance_offset:
        return float(landscape.sum()), 0.0

    minor_label = int(labeled[i_max, -1])
    minor = float(landscape[labeled == minor_label].sum())
    major = float(landscape.sum()) - minor
    return major, minor


def compute_basic_integrals(landscapes, vectorization_specification):
    """Full/upper/lower integral of every landscape level, for every degree present.

    Each pixel is weighted by its physical area (distance_range x curvature_range,
    divided by `resolution` per axis - multipers' `landscapes()` samples a left-edge
    grid of `resolution` points per axis over that box, i.e. step = range / resolution,
    confirmed empirically against its `grid=` argument) rather than counted as 1. This
    turns the plain pixel sum into a Riemann-sum approximation of the true integral, so
    the result stays stable as `resolution` changes instead of scaling with the number
    of pixels.
    """
    res_x, res_y = vectorization_specification.resolution
    d_lo, d_hi = vectorization_specification.distance_range
    c_lo, c_hi = vectorization_specification.curvature_range
    pixel_area = ((d_hi - d_lo) / res_x) * ((c_hi - c_lo) / res_y)

    features = {}
    for key, arr in landscapes.items():
        degree = key.removeprefix('landscape_degree_')
        for lambda_k in range(arr.shape[0]):
            lk = arr[lambda_k]
            half = lk.shape[1] // 2
            features[f'integral_degree-{degree}_lambda-{lambda_k}_all'] = float(np.sum(lk)) * pixel_area
            features[f'integral_degree-{degree}_lambda-{lambda_k}_upper'] = float(np.sum(lk[:, half:])) * pixel_area
            features[f'integral_degree-{degree}_lambda-{lambda_k}_lower'] = float(np.sum(lk[:, :half])) * pixel_area
    return features


def compute_split_major_minor(landscapes, vectorization_specification, degree=1, lambda_ks=(0, 1), threshold_fraction=0.2):
    """Major/minor connected-component integrals (see split_landscape_integrals)."""
    features = {}
    for lambda_k in lambda_ks:
        lk = landscapes[f'landscape_degree_{degree}'][lambda_k]
        major, minor = split_landscape_integrals(lk, threshold_fraction=threshold_fraction)
        features[f'bespoke-split-major_degree-{degree}_lambda-{lambda_k}'] = major
        features[f'bespoke-split-minor_degree-{degree}_lambda-{lambda_k}'] = minor
    return features


def compute_decay_summary(landscapes, vectorization_specification, degrees=(0, 1), min_integral=100.0, percentiles=(25, 50, 75)):
    """Non-parametric decay summaries (half-life + cumulative-mass percentiles), lambda_0 excluded."""
    features = {}
    for degree in degrees:
        arr = landscapes[f'landscape_degree_{degree}']
        all_integrals = np.asarray([np.sum(arr[i]) for i in range(arr.shape[0])])
        integrals = all_integrals[1:].astype(float)  # exclude lambda_0
        lambda_ks = np.arange(1, len(integrals) + 1, dtype=float)

        # If the first landscape is too small, decay features are meaningless
        if integrals[0] < min_integral or integrals[1] < min_integral:
            features[f'bespoke-halflife_degree-{degree}'] = 0.0
            for pct in percentiles:
                features[f'bespoke-pct{pct}_degree-{degree}'] = 0.0
            continue

        # Half-life: lambda_k where integral first drops below 50% of integral[lambda_1]
        ref = integrals[0]
        half_val = 0.5 * ref
        below = integrals < half_val
        if below.any():
            idx = int(np.argmax(below))
            if idx == 0:
                half_life = float(lambda_ks[0])
            else:
                x0, x1 = lambda_ks[idx - 1], lambda_ks[idx]
                y0, y1 = integrals[idx - 1], integrals[idx]
                half_life = float(x0 + (half_val - y0) / (y1 - y0) * (x1 - x0))
        else:
            half_life = float(lambda_ks[-1])
        features[f'bespoke-halflife_degree-{degree}'] = half_life

        # Cumulative mass percentiles
        cumsum = np.cumsum(integrals)
        total = float(cumsum[-1])
        for pct in percentiles:
            threshold = (pct / 100.0) * total
            above = cumsum >= threshold
            if total > 0 and above.any():
                idx = int(np.argmax(above))
                if idx == 0:
                    pct_val = float(lambda_ks[0])
                else:
                    x0, x1 = lambda_ks[idx - 1], lambda_ks[idx]
                    c0, c1 = cumsum[idx - 1], cumsum[idx]
                    pct_val = float(x0 + (threshold - c0) / (c1 - c0) * (x1 - x0))
            else:
                pct_val = float(lambda_ks[-1])
            features[f'bespoke-pct{pct}_degree-{degree}'] = pct_val
    return features


def compute_bespoke_region_integrals(landscapes, vectorization_specification, degree=1, lambda_k=0, row_split=10, col_split=75):
    """Old bespoke fixed-region integrals A/B for a single (degree, lambda_k)."""
    lk = landscapes[f'landscape_degree_{degree}'][lambda_k]
    col_end = lk.shape[1]
    return {
        f'bespoke-integral_degree-{degree}_lambda-{lambda_k}_A': float(np.sum(lk[row_split:, col_split:col_end])),
        f'bespoke-integral_degree-{degree}_lambda-{lambda_k}_B': float(
            np.sum(lk[:row_split, col_split:col_end]) + np.sum(lk[:, :col_split])),
    }


def compute_bespoke_decay_sweep(landscapes, vectorization_specification, degrees=(0, 1), min_lambdas=(0, 1, 2, 3, 4, 5), valid_fraction=0.05):
    """Old bespoke exponential-decay sweep: initial value / rate / half-life per lower cutoff lambda_k."""
    features = {}
    for degree in degrees:
        arr = landscapes[f'landscape_degree_{degree}']
        all_integrals = np.asarray([np.sum(arr[i]) for i in range(arr.shape[0])])
        for min_lam in min_lambdas:
            integrals = all_integrals[min_lam:]
            features[f'bespoke-integral_degree-{degree}_lambda-{min_lam}+_all'] = float(np.sum(integrals))
            initial_value = float(integrals[0])
            x = np.arange(len(integrals))
            valid = integrals >= all_integrals[0] * valid_fraction
            if valid.sum() >= 2 and initial_value > 1e-10:
                x_v = x[valid].astype(float)
                log_ratio = np.log(integrals[valid] / initial_value)
                gradient = np.dot(x_v, log_ratio) / np.dot(x_v, x_v)
                decay_rate = float(-gradient)
            else:
                decay_rate = 0.0
            half_life = float(np.log(2) / decay_rate) if decay_rate > 0 else float('inf')
            features[f'bespoke-decay-initial_degree-{degree}_lambda-{min_lam}+_all'] = initial_value
            features[f'bespoke-decay-rate_degree-{degree}_lambda-{min_lam}+_all'] = decay_rate
            features[f'bespoke-decay-halflife_degree-{degree}_lambda-{min_lam}+_all'] = half_life
    return features


class TFeaturizationSpecification(TSpecification):
    """
    Which features to compute from a vectorization's output: `feature_functions`
    maps a feature-block name to a callable
    `(landscapes, vectorization_specification) -> dict[str, float]`.
    Only meaningful alongside a `TVectorizationSpecification` of the matching
    `vectorization_type` -- check with `check_compatible` before using one.
    """

    def __init__(self, vectorization_type, feature_functions):
        self.vectorization_type = vectorization_type
        self.feature_functions = feature_functions
        super().__init__()

    def check_compatible(self, vectorization_specification):
        if vectorization_specification.vectorization_type != self.vectorization_type:
            raise ValueError(
                f"Featurization specification is for vectorization_type="
                f"'{self.vectorization_type}', but got a vectorization "
                f"specification of type '{vectorization_specification.vectorization_type}'."
            )


class PresetFeaturizationSpecifications(object):

    def __init__(self, vectorization_type):
        self.vectorization_type = vectorization_type

    def get(self, data_type='RBC'):

        data_type = data_type.upper()
        if data_type not in {'RBC', 'DS'}:
            raise NotImplementedError(f'Unknown data type: {data_type}')

        if self.vectorization_type == 'landscapes':

            return TFeaturizationSpecification(
                vectorization_type='landscapes',
                feature_functions={
                    'basic_integrals': compute_basic_integrals,
                    'split_major_minor': compute_split_major_minor,
                    'decay_summary': compute_decay_summary,
                    'bespoke_region_integrals': compute_bespoke_region_integrals,
                    'bespoke_decay_sweep': compute_bespoke_decay_sweep,
                },
            )

        elif self.vectorization_type == 'hilbert_matrix':
            raise LRtoImplement("Hilbert matrix features not implemented yet")

        else:
            raise NotImplementedError(f'Unknown vectorization type: {self.vectorization_type}')