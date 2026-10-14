from dataclasses import dataclass

from .base import TSpecification


class TVectorizationSpecification(TSpecification):
    def __init__(self, vectorization_type, distance_range, curvature_range):
        self.vectorization_type = vectorization_type
        self.distance_range = distance_range
        self.curvature_range = curvature_range
        super().__init__()


@dataclass(frozen=False)
class TLandscapeSpecification(TVectorizationSpecification):
    degrees: list[int]
    max_levels: list[int]
    distance_range: tuple[float, float]
    curvature_range: tuple[float, float]
    resolution: tuple[int, int] = (100, 100)

    def __post_init__(self):
        if len(self.degrees) != len(self.max_levels):
            raise ValueError(
                f"`max_levels` must have the same length as `degrees`. "
                f"Got {len(self.degrees)=} and {len(self.max_levels)=}."
            )
        TVectorizationSpecification.__init__(self, 'landscapes', self.distance_range, self.curvature_range)


@dataclass(frozen=False)
class THilbertMatrixSpecification(TVectorizationSpecification):
    degrees: list[int]
    distance_range: tuple[float, float]
    curvature_range: tuple[float, float]
    resolution: tuple[int, int] = (100, 100)
    plot_vmax: float | None = None
    # Curvature range to display (same scaled units as curvature_range); None shows the full computed range
    plot_curvature_range: tuple[float, float] | None = None

    def __post_init__(self):
        TVectorizationSpecification.__init__(self, 'hilbert_matrix', self.distance_range, self.curvature_range)


# Curvature ranges used to build filtration/vectorization specs (padded beyond the
# true observed range below, for margin in the TDA filtration parameter space)
RBC_CURVATURE_RANGES = {
    'k1': (-0.18, 0.25),
    'k2': (-0.23, 0.10),
    'mean': (-0.2, 0.16),
    'gaussian_prod': (-0.01, 0.04),
}

# True range of curvature values observed in the RBC data (unscaled units) - use
# this (rather than RBC_CURVATURE_RANGES) for display, e.g. plot colorbars
# k2 is hand-tuned; the others copy its tightness (k2's +-0.05 is ~ the 5th-95th percentiles
# pooled over the 7 SDE example meshes), rounded to end in a 5 or 0.
PLOT_RBC_CURVATURE_RANGES = {
    'k1': (0, 0.15),
    'k2': (-0.05, 0.05),  # narrowed from the true (-0.085, 0.085) to show +-15 once scaled (x300, geodesic)
    'mean': (-0.02, 0.08),
    'gaussian_prod': (-0.0015, 0.0045),
}

# Geodesic radius range worth displaying: most of the informative persistence-landscape
# structure sits well inside the full (0, 100) computation range (see analysis of radius
# needed to cover the low-curvature sublevel set) - flat (0, 50) placeholder for now
PLOT_RBC_GEODESIC_DISTANCE_RANGES = {
    'k1': (0, 50),
    'k2': (0, 50),
    'mean': (0, 50),
    'gaussian_prod': (0, 50),
}

# Curvature range to display on DS Hilbert matrices (unscaled units) - placeholder for now
PLOT_DS_CURVATURE_RANGES = {
    'gaussian_prod': (-0.1, 2),
}

# Curvature range to display on DS mesh plots (unscaled units, flat meshes, principal_radius=5
# as in widgets/generate_images_ds.ipynb) - roughly the 2nd-98th percentiles pooled over
# d009/d011/d014/d016, rounded. Placeholder for now
PLOT_DS_MESH_CURVATURE_RANGES = {
    'k1': (-0.5, 15),
    'k2': (-3.5, 4),
    'mean': (-1.5, 8),
    'gaussian_prod': (-10, 30),
}


class PresetVectorizationSpecifications(object):

    def __init__(self, vectorization_type):
        self.vectorization_type = vectorization_type

    def get(self, curvature_type, distance_filtration, curvature_scaling=None, data_type='RBC'):

        data_type = data_type.upper()

        if data_type == 'RBC':
            degrees=[0, 1, 2]
            max_levels=[50, 50, 5]

            if distance_filtration == 'euclidean':
                distance_range = (0, 40)
                distance_scaling = 1
                if curvature_scaling is None:
                    curvature_scaling = 100
            elif distance_filtration == 'geodesic':
                distance_scaling = 1
                distance_range = (0, 100)
                if curvature_scaling is None:
                    curvature_scaling = 300
            else:
                raise NotImplementedError(f'Unknown filtration type: {distance_filtration}')

            if curvature_type not in RBC_CURVATURE_RANGES:
                raise NotImplementedError(f'Unknown curvature type: {curvature_type}')
            curvature_range = RBC_CURVATURE_RANGES[curvature_type]
            if curvature_type == 'gaussian_prod':
                # Need to multiply curvature scaling by 10 as the product is smaller
                curvature_scaling = curvature_scaling * 10

            scaled_distance_range = (distance_range[0] * distance_scaling, distance_range[1] * distance_scaling)
            scaled_curvature_range = (curvature_range[0] * curvature_scaling,
                                      curvature_range[1] * curvature_scaling)
        elif data_type == 'DS':
            degrees= [0]
            max_levels=[80]

            if curvature_scaling is None:
                curvature_scaling = 1

            if curvature_type == 'k1':
                # True range is ?
                curvature_range = (-1, 15)
            elif curvature_type == 'k2':
                # True range is ?
                curvature_range = (-5, 5)
            elif curvature_type == 'mean':
                # True range is ?
                curvature_range = (-3, 10)
            elif curvature_type == 'gaussian_prod':
                # True range is ?
                curvature_range = (-10, 50)
            else:
                raise NotImplementedError(f'Unknown curvature type: {curvature_type}')

            scaled_distance_range = (0, 2)
            scaled_curvature_range = (curvature_range[0] * curvature_scaling,
                                      curvature_range[1] * curvature_scaling)
        else:
            raise NotImplementedError(f'Unknown data type: {data_type}')

        if self.vectorization_type == 'landscapes':

            return TLandscapeSpecification(
                degrees=degrees,
                max_levels=max_levels,
                distance_range=scaled_distance_range,
                curvature_range=scaled_curvature_range,
                resolution=(100, 100))

        elif self.vectorization_type == 'hilbert_matrix':

            plot_curvature_range = None
            if data_type == 'DS' and curvature_type in PLOT_DS_CURVATURE_RANGES:
                plot_curvature_range = tuple(v * curvature_scaling for v in PLOT_DS_CURVATURE_RANGES[curvature_type])

            return THilbertMatrixSpecification(
                degrees=degrees,
                distance_range=scaled_distance_range,
                curvature_range=scaled_curvature_range,
                resolution=(100,100),
                plot_vmax=20,
                plot_curvature_range=plot_curvature_range)

        else:
            raise NotImplementedError(f'Unknown vectorization type: {self.vectorization_type}')