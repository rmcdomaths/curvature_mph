from dataclasses import dataclass
from itertools import chain
from typing import Literal
from constants.todo import LRtoImplement


@dataclass(frozen=True)
class Routine:
    do_compute: bool
    do_save: bool
    do_load: bool
    do_plot: bool

    def __post_init__(self):

        if not self.do_compute and self.do_save:
            raise ValueError('You cannot save if you have not computed first')

        if self.do_compute and not self.do_save and self.do_load:
            raise ValueError('You should not compute, not save, and load')

        if self.do_save and not (self.do_compute or self.do_load):
            raise ValueError('Can not plot as have not computed/loaded anything')


class TSpecification(object):
    def __init__(self):
        pass


class TFiltrationSpecification(TSpecification):
    def __init__(self, distance_filtration, scale_points,
                 curvature_filtration, curvature_type, scale_curvature):
        self.distance_filtration = distance_filtration
        self.scale_points = scale_points
        self.curvature_filtration = curvature_filtration
        self.curvature_type = curvature_type
        self.scale_curvature = scale_curvature
        super().__init__()

    def name(self) -> str:
        return (f'distance-{self.distance_filtration}-{self.scale_points}'
                f'_curvature-{self.curvature_type}-{self.curvature_filtration}-{self.scale_curvature}')


class TMPHSpecification(TSpecification):

    def __init__(self, 
                 degrees, 
                 compute_targets: Literal["both", "bimod", "minpres"] = "both",
                 quantize: bool = False,
                 c_bin_size: float | None = None,
                 r_bin_size: float | None = None,
                 c_bin_origin: float | None = None,
                 r_bin_origin: float | None = None):
        self.degrees = degrees
        self.compute_targets = compute_targets
        self.quantize = quantize
        self.c_bin_size = c_bin_size
        self.r_bin_size = r_bin_size
        self.c_bin_origin = c_bin_origin
        self.r_bin_origin = r_bin_origin

        if self.compute_targets not in {"both", "bimod", "minpres"}:
            raise ValueError(
                f"Unknown compute_targets value: {self.compute_targets}. "
                "Expected one of {'both', 'bimod', 'minpres'}."
            )

        if quantize:
            if c_bin_size is None or r_bin_size is None:
                raise ValueError("For quantize=True, specification of c_bin_size and r_bin_size is needed")
            if c_bin_origin is None:
                self.c_bin_origin = 0
            if r_bin_origin is None:
                self.r_bin_origin = 0
            
        super().__init__()


class TPlotSpecification(object):

    def __init__(self, feature_list, name, transform=None):
        self.feature_list = feature_list
        self.name = name
        self.transform = transform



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

    def __post_init__(self):
        TVectorizationSpecification.__init__(self, 'hilbert_matrix', self.distance_range, self.curvature_range)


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
                raise NotImplementedError(f'Unknown vectorization type: {self.vectorization_type}')

            # Set the true range of curvature values observed in data
            if curvature_type == 'k1':
                # True range is -.1 to .1
                curvature_range = (-0.16, 0.16)
            elif curvature_type == 'k2':
                # True range is -.2 to .1
                curvature_range = (-0.26, 0.16)
            elif curvature_type == 'mean':
                # True range is -.15 to .1
                curvature_range = (-0.21, 0.16)
            elif curvature_type == 'gaussian_prod':
                # True range is -.005 to .015
                curvature_range = (-0.01, 0.02)
                # Need to multiply curvature scaling by 10 as the product is smaller
                curvature_scaling = curvature_scaling * 10
            else:
                raise NotImplementedError(f'Unknown curvature type: {curvature_type}')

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

            return THilbertMatrixSpecification(
                degrees=degrees,
                distance_range=scaled_distance_range,
                curvature_range=scaled_curvature_range,
                resolution=(100,100),
                plot_vmax=20)

        else:
            raise NotImplementedError(f'Unknown vectorization type: {self.vectorization_type}')


class PresetFiltrationSpecifications(object):

    def __init__(self, distance_filtration, curvature_type, curvature_filtration):

        self.distance_filtration = distance_filtration
        self.curvature_type = curvature_type
        self.curvature_filtration = curvature_filtration

    def get(self, data_type='RBC'):

        data_type = data_type.upper()

        if data_type == 'RBC':
            if self.distance_filtration == 'euclidean':
                distance_scaling = 1
                curvature_scaling = 100
            elif self.distance_filtration == 'geodesic':
                distance_scaling = 1
                curvature_scaling = 300
            else:
                raise NotImplementedError(f'Unknown distance filtration: {self.distance_filtration}')

            if self.curvature_type == 'gaussian_prod':
                curvature_scaling = curvature_scaling * 10
        elif data_type == 'DS':
            distance_scaling = 1
            curvature_scaling = 1
        else:
            raise NotImplementedError(f'Unknown data type: {data_type}')

        return TFiltrationSpecification(
            distance_filtration=self.distance_filtration,
            scale_points=distance_scaling,
            curvature_type=self.curvature_type,
            curvature_filtration=self.curvature_filtration,
            scale_curvature=curvature_scaling
        )

class FeatureLists(object):
    def __init__(self, mph_specification):

        self.get = {'integrals': list(chain.from_iterable([[f'mph_{mph_specification.name()}_integral_degree-{degree}_lambda-{lambda_k}' for lambda_k in range(mph_specification.max_levels[di])]
                                                     for di, degree in enumerate(mph_specification.degrees)]))
                    # 'five_landscapes': list(chain.from_iterable([[f'mph_{mph_specification.name()}_integral_degree-{degree}_lambda-{lambda_k}' for lambda_k in range(5)]
                    #                                  for di, degree in enumerate(mph_specification.degrees)])),
                    # 'bespoke_A': [f'mph_{mph_specification.name()}_integral_degree-1_lambda-0',
                    #               f'mph_{mph_specification.name()}_integral_degree-1_lambda-1',
                    #               f'mph_{mph_specification.name()}_bespoke_degree-0_lambda-1+_all'],
                    # 'bespoke_B': [f'mph_{mph_specification.name()}_bespoke_degree-1_lambda-0_upper',
                    #               f'mph_{mph_specification.name()}_bespoke_degree-1_lambda-0_lower',
                    #               f'mph_{mph_specification.name()}_bespoke_degree-0_lambda-1+_all'],
                    # 'bespoke_C': [f'mph_{mph_specification.name()}_integral_degree-0_lambda-0',
                    #               f'mph_{mph_specification.name()}_integral_degree-1_lambda-0',
                    #               f'mph_{mph_specification.name()}_integral_degree-2_lambda-0']
        }
