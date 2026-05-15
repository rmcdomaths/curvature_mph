import multipers as mp

class TFiltration(object):

    def __init__(self, t_bio_data, filtration_specification, generate_filtration=True):
        self.t_bio_data = t_bio_data
        self.filtration_specification = filtration_specification
        if generate_filtration:
            self.filtration = self.generate()

    def generate(self):

        scaled_curvatures = self.t_bio_data.curvatures[self.filtration_specification.curvature_type] * self.filtration_specification.scale_curvature
        if self.filtration_specification.curvature_filtration == "superlevel":
            scaled_curvatures = scaled_curvatures * -1

        if self.filtration_specification.distance_filtration == 'euclidean':

            points = self.t_bio_data.points
            scaled_points = self.filtration_specification.scale_points * points

            function_delaunay = mp.filtrations.DelaunayLowerstar(points=scaled_points, function=scaled_curvatures, vineyard=True) ## needs function_delaunay C++ package in conda environment
            return function_delaunay

        elif self.filtration_specification.distance_filtration == 'geodesic':

            from tda.compute_geodesic_bifiltration import compute_geodesic_bifiltration

            bifilt = compute_geodesic_bifiltration(mesh=self.t_bio_data.mesh, vertex_values=scaled_curvatures)
            if self.filtration_specification.scale_points != 1:
                bifilt = bifilt.scale_radius(self.filtration_specification.scale_points)
            return bifilt

        else:
            raise NotImplementedError(f'A filtration of type {self.filtration_specification.distance_filtration} is not implemented')

    def view(self, **plot_kwargs):

        if self.filtration_specification.distance_filtration == 'euclidean':

            raise NotImplementedError(f'We have not implemented a function to view the Euclidean filtration (yet)')

        elif self.filtration_specification.distance_filtration == 'geodesic':

            from plot.plot_filtrations import plot_mesh_bifiltration_interactive

            return plot_mesh_bifiltration_interactive(
                bifiltration=self.filtration,
                mesh=self.t_bio_data.mesh,
                **plot_kwargs,
            )

        else:
            raise NotImplementedError(f'A filtration of type {self.filtration_specification.distance_filtration} is not implemented')

    def plot(self, radius_threshold, curvature_threshold, **plot_kwargs):

        if self.filtration_specification.distance_filtration == 'euclidean':

            raise NotImplementedError('Static bifiltration plotting is only implemented for geodesic filtrations')

        elif self.filtration_specification.distance_filtration == 'geodesic':

            if 'curvature_filtration' in plot_kwargs:
                raise ValueError(
                    'curvature_filtration is determined by the TFiltration specification; '
                    'do not pass it to TFiltration.plot().'
                )

            from plot.plot_filtrations import plot_mesh_bifiltration_slice

            return plot_mesh_bifiltration_slice(
                bifiltration=self.filtration,
                mesh=self.t_bio_data.mesh,
                radius_threshold=radius_threshold,
                curvature_threshold=curvature_threshold,
                curvature_filtration=self.filtration_specification.curvature_filtration,
                **plot_kwargs,
            )

        else:
            raise NotImplementedError(f'A filtration of type {self.filtration_specification.distance_filtration} is not implemented')
