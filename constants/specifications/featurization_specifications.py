import numpy as np

from constants.todo import LRtoImplement
from .base import TSpecification


def compute_basic_integrals(landscapes, vectorization_specification):
    """Integral of every landscape level, for every degree present.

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
            features[f'integral_degree-{degree}_lambda-{lambda_k}_all'] = float(np.sum(arr[lambda_k])) * pixel_area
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
                },
            )

        elif self.vectorization_type == 'hilbert_matrix':
            raise LRtoImplement("Hilbert matrix features not implemented yet")

        else:
            raise NotImplementedError(f'Unknown vectorization type: {self.vectorization_type}')