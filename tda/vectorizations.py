import numpy as np
from constants.functions import get_box
from constants.todo import LRtoImplement
from constants.functions import do_routine
from matplotlib import pyplot as plt


class TVectorize(object):

    def __init__(self, t_mph, vectorization_specification, routine):
        self.t_mph = t_mph
        self.vectorization_specification = vectorization_specification
        self.routine = routine
        self.computed = do_routine(self, routine)

    def compute(self):

        if self.vectorization_specification.vectorization_type == 'landscapes':

            resolution = self.vectorization_specification.resolution
            res_x, res_y = resolution
            box = get_box(self.t_mph.t_filtration.filtration_specification)

            mph_landscapes_by_degree = {}
            bi_modules = self.t_mph.computed

            # Compute landscapes
            for di, degree in enumerate(self.vectorization_specification.degrees):
                max_level = self.vectorization_specification.max_levels[di]
                bi_module = bi_modules[degree]
                landscape_arrays = bi_module.landscapes(
                    degree=degree,
                    ks=range(max_level),
                    box=box,
                    resolution=resolution,
                    plot=False
                )

                degree_mph_landscapes = np.empty((max_level, res_x, res_y), dtype=np.float32)

                for li in range(max_level):
                    degree_mph_landscapes[li] = np.asarray(landscape_arrays[li])

                mph_landscapes_by_degree[f'landscape_degree_{degree}'] = degree_mph_landscapes

            return mph_landscapes_by_degree

        elif self.vectorization_specification.vectorization_type == 'hilbert_matrix':
            raise LRtoImplement(f'Here should go the code to compute hilbert matrix from bimod')

        else:
            raise NotImplementedError(f'Vectorization type {self.vectorization_specification.vectorization_type} not implemented')

    def save(self, computed):

        if self.vectorization_specification.vectorization_type == 'landscapes':

            mph_landscapes_by_degree = computed
            landscape_params = self.vectorization_specification
            t_bio_data = self.t_mph.t_filtration.t_bio_data

            save_to = t_bio_data.save_dir / f'{t_bio_data.file_num}_mpl.npz'

            np.savez_compressed(
                save_to,
                **mph_landscapes_by_degree,
                degrees=np.array(landscape_params.degrees),
                max_levels=np.array(landscape_params.max_levels, dtype=np.int32),
                resolution=np.array(landscape_params.resolution, dtype=np.int32),
                distance_range=np.array(self.t_mph.t_filtration.filtration_specification.distance_range, dtype=float),
                curvature_range=np.array(self.t_mph.t_filtration.filtration_specification.curvature_range, dtype=float),
                scale_curvature=np.int32(self.t_mph.t_filtration.filtration_specification.scale_curvature),
                scale_points=np.int32(self.t_mph.t_filtration.filtration_specification.scale_points)
            )
            print(f"Saved to {save_to}")

        elif self.vectorization_specification.vectorization_type == 'hilbert_matrix':
            raise LRtoImplement(f'Here should go the code to compute load the matrix from file')

        else:
            raise NotImplementedError(f'Vectorization type {self.vectorization_specification.vectorization_type} not implemented')


    def load(self):
        if self.vectorization_specification.vectorization_type == 'landscapes':

            # Code to copy from example if necessary
            # landscape_path = self.trbc.save_dir / f'{self.trbc.file_num}_mpl_separated.npz'
            # str(landscape_path).replace('training', 'example')
            # example_dir = str(landscape_path.parent).replace('training', 'example')
            # if os.path.isdir(example_dir):
            #     if f'{self.trbc.file_num}_mpl.npz' in os.listdir(example_dir):
            #         shutil.copyfile(landscape_path, Path(example_dir) / f'{self.trbc.file_num}_mpl_separated.npz')
            #         print('copied', str(Path(example_dir) / f'{self.trbc.file_num}_mpl_separated.npz'))
            #         return None
            #     else:
            #         return None
            # else:
            #     return None
            landscape_path = self.t_mph.t_filtration.t_bio_data.save_dir / f'{self.t_mph.t_filtration.t_bio_data.file_num}_mpl.npz'
            landscape_params = self.vectorization_specification

            if landscape_path.is_file():
                loaded_data = np.load(landscape_path)
                landscapes = {f'landscape_degree_{di}': loaded_data[f'landscape_degree_{di}'] for di in
                              landscape_params.degrees}

                # Check you are loading the right thing
                if not set(loaded_data['degrees']) == set(landscape_params.degrees):
                    print("suitable landscape array found but degree list differs")
                    return
                if not np.all(loaded_data["max_levels"] == landscape_params.max_levels):
                    print("suitable landscape array found but max_levels list differs")
                    return
                if not np.all(loaded_data["resolution"] == np.array(landscape_params.resolution)):
                    print("suitable landscape array found but resolution differs")
                    return

                return landscapes

            else:
                print("No suitable landscape array found", landscape_path)
                return

        elif self.vectorization_specification.vectorization_type == 'hilbert_matrix':
            raise LRtoImplement(f'Here should go the code to compute hilbert matrix from bimod')

        else:
            raise NotImplementedError(f'Vectorization type {self.vectorization_specification.vectorization_type} not implemented')


    def plot(self, computed, axes=None, max_levels=10):

        if self.vectorization_specification.vectorization_type == 'landscapes':

            print('plotting')
            landscape_params = self.vectorization_specification
            landscapes = computed
            # create plot
            nrows = len(landscape_params.degrees)
            ncols = min(max_levels, int(np.max(landscape_params.max_levels)))
            box = get_box(self.t_mph.t_filtration.filtration_specification)
            xlim = [box[0][0], box[1][0]]
            ylim = [box[0][1], box[1][1]]
            if axes is None:
                # Create a large figure; share axes to enforce same lims
                fig, axes = plt.subplots(
                    nrows=nrows,
                    ncols=ncols,
                    figsize=(3.8 * ncols, 3.4 * nrows),
                    sharex=True,
                    sharey=True,
                    constrained_layout=True
                )
            else:
                fig = axes.get_figure()


            # Normalize axes array shapes for nrows/ncols == 1 cases
            if nrows == 1 and ncols == 1:
                axes = np.array([[axes]])
            elif nrows == 1:
                axes = axes[np.newaxis, :]
            elif ncols == 1:
                axes = axes[:, np.newaxis]

            vmax = (xlim[1] - xlim[0]) / 5

            for di, degree in enumerate(landscape_params.degrees):
                for li in range(ncols):
                    if li >= landscape_params.max_levels[di]:
                        continue

                    landscape = landscapes[f'landscape_degree_{di}'][li]

                    im = axes[di, li].imshow(
                        landscape.T,  # transpose because otherwise it is incorrectly swapped for some reason
                        origin='lower',
                        extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
                        aspect='auto',
                        cmap="viridis",
                        vmin=0,
                        vmax=vmax
                    )

                    axes[di, li].set_xlim(*xlim)
                    axes[di, li].set_ylim(*ylim)

                    if di == 0:
                        axes[di, li].set_title(f"Level {li}")

                    if li == 0:
                        axes[di, li].set_ylabel(f"Degree {degree}")

            fig.supylabel("Curvature")
            fig.supxlabel("Radius")

            # One shared colorbar for the whole grid
            cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
            cbar.set_label("Landscape value (λ_k)")

            title = (f"{self.t_mph.t_filtration.t_bio_data.file_num}_{self.t_mph.t_filtration.filtration_specification.name()}")

            fig.suptitle(title)

            save_path = self.t_mph.t_filtration.t_bio_data.save_dir / f'{self.t_mph.t_filtration.t_bio_data.file_num}_mpl.png'

            fig.savefig(save_path, dpi=300)
            print("Landscape plot saved")
            plt.close(fig)

            return axes

        elif self.vectorization_specification.vectorization_type == 'hilbert_matrix':
            raise LRtoImplement(f'Here should go the code to plot (and save to png) the hilbert matrix')

        else:
            raise NotImplementedError(f'Vectorization type {self.vectorization_specification.vectorization_type} not implemented')

    def featurize(self):

        computed = self.computed
        features = {}

        # Compute all integrals
        for di, degree in enumerate(self.vectorization_specification.degrees):
            for lambda_k in range(self.vectorization_specification.max_levels[di]):
                features[f'mph_{self.t_mph.t_filtration.filtration_specification.name()}_integral_degree-{degree}_lambda-{lambda_k}'] = np.sum(computed[f'landscape_degree_{degree}'][lambda_k])

        # Compute any special integrals
        # top and bottom part of degree 1 landscape 0
        features[f'mph_{self.t_mph.t_filtration.filtration_specification.name()}_bespoke_degree-1_lambda-0_upper'] = np.sum(computed[f'landscape_degree_{1}'][0][10:, 75:100])
        features[f'mph_{self.t_mph.t_filtration.filtration_specification.name()}_bespoke_degree-1_lambda-0_lower'] = np.sum(computed[f'landscape_degree_{1}'][0][:10, 75:100]) + np.sum(computed[f'landscape_degree_{1}'][0][:, :75])
        # total sum degree 0 (from 1 upwards)
        features[f'mph_{self.t_mph.t_filtration.filtration_specification.name()}_bespoke_degree-0_lambda-1+_all'] = np.sum(computed[f'landscape_degree_{0}'][1:])

        return features
