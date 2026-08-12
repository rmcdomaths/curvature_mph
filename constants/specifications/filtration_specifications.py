from .base import TSpecification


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