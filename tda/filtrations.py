from constants.todo import LRtoImplement
import multipers as mp

class TFiltration(object):

    def __init__(self, t_bio_data, filtration_specification):
        self.t_bio_data = t_bio_data
        self.filtration_specification = filtration_specification
        self.filtration = self.generate()

    def generate(self):

        if self.filtration_specification.distance_filtration == 'euclidean':

            points = self.t_bio_data.points
            scaled_points = self.filtration_specification.scale_points * points
            scaled_curvatures = self.t_bio_data.curvatures[self.filtration_specification.curvature_type] * self.filtration_specification.scale_curvature
            if self.filtration_specification.curvature_filtration == "superlevel":
                scaled_curvatures = scaled_curvatures * -1

            function_delaunay = mp.filtrations.DelaunayLowerstar(points=scaled_points, function=scaled_curvatures, vineyard=True) ## needs function_delaunay C++ package in conda environment

            return function_delaunay

        elif self.filtration_specification.distance_filtration == 'geodesic':
            raise LRtoImplement('Here should be the code that computes the geodesic filtration')

        else:
            raise NotImplementedError(f'A filtration of type {self.filtration_specification.distance_filtration} is not implemented')

    def view(self):

        if self.filtration_specification.distance_filtration == 'euclidean':

            raise NotImplementedError(f'We have not implemented a function to view the Euclidean filtration (yet)')

        elif self.filtration_specification.distance_filtration == 'geodesic':

            raise LRtoImplement(f'Here should be the code that visualizes the geodesic filtration')

        else:
            raise NotImplementedError(f'A filtration of type {self.filtration_specification.distance_filtration} is not implemented')
