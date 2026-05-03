import numpy as np
import multipers as mp
from constants.functions import get_box
from constants.functions import do_routine
from matplotlib import pyplot as plt

from constants.todo import LRtoImplement


class TVectorize(object):

    def __init__(self, t_mph, vectorization_specification, routine):
        self.t_mph = t_mph
        self.vectorization_specification = vectorization_specification
        self.routine = routine
        self.computed = do_routine(self, routine)

    def _get_box(self):
        return get_box(
            distance_range=self.vectorization_specification.distance_range,
            curvature_range=self.vectorization_specification.curvature_range,
            curvature_filtration=self.t_mph.t_filtration.filtration_specification.curvature_filtration,
        )

    def compute(self):

        if self.vectorization_specification.vectorization_type == 'landscapes':

            resolution = self.vectorization_specification.resolution
            res_x, res_y = resolution
            box = self._get_box()

            mph_landscapes_by_degree = {}
            bi_modules = self.t_mph.computed_bimods
            if bi_modules is None:
                raise ValueError(
                    "Landscape vectorization requires bimodules, but TMPH has no computed bimodules. "
                    "Use TMPHSpecification(compute_targets='both' or 'bimod')."
                )

            # Compute landscapes
            for di, degree in enumerate(self.vectorization_specification.degrees):
                max_level = self.vectorization_specification.max_levels[di]
                if degree not in bi_modules.keys():
                    raise ValueError(f"Missing bimod for degree {degree}.")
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

            resolution = self.vectorization_specification.resolution
            res_x, res_y = resolution
            distance_range = self.vectorization_specification.distance_range
            curvature_range = self.vectorization_specification.curvature_range
            x = np.linspace(distance_range[0], distance_range[1], res_x)
            y = np.linspace(curvature_range[0], curvature_range[1], res_y)
            grid = [x, y]

            mph_hilbert_matrix_by_degree = {}
            minpres = self.t_mph.computed_minpres
            if minpres is None:
                raise ValueError(
                    "Hilbert matrix vectorization requires minimal presentations, but TMPH has none. "
                    "Use TMPHSpecification(compute_targets='both' or 'minpres')."
                )

            for di, degree in enumerate(self.vectorization_specification.degrees):
                if degree not in minpres.keys():
                    raise ValueError(f"Missing minimal presentation for degree {degree}.")
                minimal_presentation = minpres[degree]
                signed_measure = mp.signed_measure(
                    minimal_presentation,
                    degrees=[degree],
                    invariant="hilbert",
                    grid_strategy="regular",
                    resolution=resolution,
                    coordinate_measure=False,
                )[0]

                values = mp.point_measure.integrate_measure(
                    *signed_measure,
                    filtration_grid=grid,
                )

                mph_hilbert_matrix_by_degree[degree] = values

            return mph_hilbert_matrix_by_degree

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
                distance_range=np.array(landscape_params.distance_range, dtype=float),
                curvature_range=np.array(landscape_params.curvature_range, dtype=float),
                scale_curvature=np.int32(self.t_mph.t_filtration.filtration_specification.scale_curvature),
                scale_points=np.int32(self.t_mph.t_filtration.filtration_specification.scale_points)
            )
            print(f"Saved to {save_to}")

        elif self.vectorization_specification.vectorization_type == 'hilbert_matrix':
            hilbert_matrices = computed
            hilbert_params = self.vectorization_specification
            t_bio_data = self.t_mph.t_filtration.t_bio_data
            save_to = t_bio_data.save_dir / f'{t_bio_data.file_num}_hm.npz'

            hilbert_arrays = {
                f'hilbert_degree_{degree}': np.asarray(hilbert_matrices[degree])
                for degree in hilbert_params.degrees
            }

            np.savez_compressed(
                save_to,
                **hilbert_arrays,
                degrees=np.array(hilbert_params.degrees),
                resolution=np.array(hilbert_params.resolution, dtype=np.int32),
                distance_range=np.array(hilbert_params.distance_range, dtype=float),
                curvature_range=np.array(hilbert_params.curvature_range, dtype=float),
                scale_curvature=np.int32(self.t_mph.t_filtration.filtration_specification.scale_curvature),
                scale_points=np.int32(self.t_mph.t_filtration.filtration_specification.scale_points)
            )
            print(f"Saved to {save_to}")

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
                if not np.allclose(loaded_data["distance_range"], np.array(landscape_params.distance_range, dtype=float)):
                    print("suitable landscape array found but distance_range differs")
                    return
                if not np.allclose(loaded_data["curvature_range"], np.array(landscape_params.curvature_range, dtype=float)):
                    print("suitable landscape array found but curvature_range differs")
                    return
                filtration_spec = self.t_mph.t_filtration.filtration_specification
                if not int(loaded_data["scale_curvature"]) == int(filtration_spec.scale_curvature):
                    print("suitable landscape array found but scale_curvature differs")
                    return
                if not int(loaded_data["scale_points"]) == int(filtration_spec.scale_points):
                    print("suitable landscape array found but scale_points differs")
                    return

                return landscapes

            else:
                print("No suitable landscape array found", landscape_path)
                return

        elif self.vectorization_specification.vectorization_type == 'hilbert_matrix':
            hilbert_path = self.t_mph.t_filtration.t_bio_data.save_dir / f'{self.t_mph.t_filtration.t_bio_data.file_num}_hm.npz'
            hilbert_params = self.vectorization_specification

            if hilbert_path.is_file():
                loaded_data = np.load(hilbert_path)
                hilbert_matrices = {
                    degree: loaded_data[f'hilbert_degree_{degree}']
                    for degree in hilbert_params.degrees
                }

                if not set(loaded_data['degrees']) == set(hilbert_params.degrees):
                    print("suitable hilbert matrix found but degree list differs")
                    return
                if not np.all(loaded_data["resolution"] == np.array(hilbert_params.resolution)):
                    print("suitable hilbert matrix found but resolution differs")
                    return
                if not np.allclose(loaded_data["distance_range"], np.array(hilbert_params.distance_range, dtype=float)):
                    print("suitable hilbert matrix found but distance_range differs")
                    return
                if not np.allclose(loaded_data["curvature_range"], np.array(hilbert_params.curvature_range, dtype=float)):
                    print("suitable hilbert matrix found but curvature_range differs")
                    return
                filtration_spec = self.t_mph.t_filtration.filtration_specification
                if not int(loaded_data["scale_curvature"]) == int(filtration_spec.scale_curvature):
                    print("suitable hilbert matrix found but scale_curvature differs")
                    return
                if not int(loaded_data["scale_points"]) == int(filtration_spec.scale_points):
                    print("suitable hilbert matrix found but scale_points differs")
                    return

                return hilbert_matrices

            else:
                print("No suitable hilbert matrix found", hilbert_path)
                return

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
            box = self._get_box()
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
            hilbert_params = self.vectorization_specification
            hilbert_matrices = computed
            plot_vmax = hilbert_params.plot_vmax
            if plot_vmax is None:
                all_values = np.concatenate([
                    np.asarray(hilbert_matrices[degree]).ravel()
                    for degree in hilbert_params.degrees
                ])
                plot_vmax = float(np.percentile(all_values, 80))

            ncols = len(hilbert_params.degrees)
            box = self._get_box()
            xlim = [box[0][0], box[1][0]]
            ylim = [box[0][1], box[1][1]]

            if axes is None:
                fig, axes = plt.subplots(
                    ncols=ncols,
                    figsize=(5.0 * ncols, 3.8),
                    sharex=True,
                    sharey=True,
                    constrained_layout=True
                )
            else:
                fig = axes.get_figure()

            if ncols == 1:
                axes = np.array([axes])

            im = None
            for di, degree in enumerate(hilbert_params.degrees):
                matrix = np.asarray(hilbert_matrices[degree])
                if plot_vmax is not None:
                    matrix = np.minimum(matrix, plot_vmax)

                im = axes[di].imshow(
                    matrix.T,
                    origin='lower',
                    extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
                    aspect='auto',
                    cmap="viridis",
                    vmin=0,
                    vmax=plot_vmax
                )

                axes[di].set_xlim(*xlim)
                axes[di].set_ylim(*ylim)
                axes[di].set_ylabel(f"Degree {degree}")

            fig.supylabel("Curvature")
            fig.supxlabel("Radius")

            cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
            cbar.set_label("Hilbert value")

            title = (f"{self.t_mph.t_filtration.t_bio_data.file_num}_{self.t_mph.t_filtration.filtration_specification.name()}")
            fig.suptitle(title)

            save_path = self.t_mph.t_filtration.t_bio_data.save_dir / f'{self.t_mph.t_filtration.t_bio_data.file_num}_hm.png'
            fig.savefig(save_path, dpi=300)
            print("Hilbert matrix plot saved")
            plt.close(fig)

            return axes

        else:
            raise NotImplementedError(f'Vectorization type {self.vectorization_specification.vectorization_type} not implemented')


class TFeaturize(object):

    def __init__(self, t_vectorize, routine):

        self.t_vectorize = t_vectorize
        self.routine = routine
        self.computed = do_routine(self, routine)

    def compute(self):

        vector = self.t_vectorize.computed
        features = {}

        if self.t_vectorize.vectorization_specification.vectorization_type == 'landscapes':

            landscapes = vector

            # Compute the integral of every landscape
            for di, degree in enumerate(self.t_vectorize.vectorization_specification.degrees):
                for lambda_k in range(self.t_vectorize.vectorization_specification.max_levels[di]):
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_integral_degree-{degree}_lambda-{lambda_k}'] = np.sum(landscapes[f'landscape_degree_{degree}'][lambda_k])

            # Compute special integrals

            # Compute two sections of the integral of the 0th degree-1 landscape - finding a 'torus loop' if one exists (only possible with euclidean distance filtration)
            features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-integral_degree-1_lambda-0_upper'] = np.sum(landscapes[f'landscape_degree_{1}'][0][10:, 75:100])
            features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-integral_degree-1_lambda-0_lower'] = (np.sum(landscapes[f'landscape_degree_{1}'][0][:10, 75:100])
                                                                                                                          + np.sum(landscapes[f'landscape_degree_{1}'][0][:, :75]))

            # Compute special features for the degree-0 and degree-1 landscapes
            for di, degree in enumerate([0, 1]):
                # Compute all quantities from the ith landscape upwards
                all_integrals = np.asarray([np.sum(landscapes[f'landscape_degree_{degree}'][i]) for i in
                                        range(self.t_vectorize.vectorization_specification.max_levels[degree])])

                for min_lambda_k in [0, 1, 2, 3, 4, 5]:
                    integrals = all_integrals[min_lambda_k:]
                    # Compute the sum of all landscapes of that degree (starting from lowest_landscape)
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-integral_degree-{degree}_lambda-{min_lambda_k}+_all'] = np.sum(integrals)
                    # Constrained log-linear fit: intercept fixed at log(integrals[0]) so the
                    # fitted curve always starts at the true first value.
                    # Exclude post-cliff values (< 5% of first) before fitting the slope.
                    x = np.arange(len(integrals))
                    initial_value = float(integrals[0])
                    valid = integrals >= all_integrals[0] * .05
                    if valid.sum() >= 2 and initial_value > 1e-10:
                        x_v = x[valid].astype(float)
                        log_ratio = np.log(integrals[valid] / initial_value)
                        gradient = np.dot(x_v, log_ratio) / np.dot(x_v, x_v)
                        decay_rate = -gradient
                    else:
                        decay_rate = 0.0
                    half_life = np.log(2) / decay_rate if decay_rate > 0 else np.inf
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-decay-initial_degree-{degree}_lambda-{min_lambda_k}+_all'] = initial_value
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-decay-rate_degree-{degree}_lambda-{min_lambda_k}+_all'] = decay_rate
                    features[f'mph_{self.t_vectorize.t_mph.t_filtration.filtration_specification.name()}_bespoke-decay-halflife_degree-{degree}_lambda-{min_lambda_k}+_all'] = half_life

            return features

        elif self.t_vectorize.vectorization_type == 'hilbert_matrix':
            raise LRtoImplement

        else:
            raise NotImplementedError(f'Vectorization of type: {self.t_vectorize.vectorization_specification.vectorization_type} not implemented')

        return features

    def save(self):
        raise NotImplementedError('We do not currently save features for each dataset')

    def load(self):
        raise NotImplementedError('We do not currently save or load features for each dataset')

    def plot(self, computed):
        features = computed
        spec = self.t_vectorize.vectorization_specification
        filtration_name = self.t_vectorize.t_mph.t_filtration.filtration_specification.name()
        t_bio_data = self.t_vectorize.t_mph.t_filtration.t_bio_data
        degrees = spec.degrees
        min_lambda_ks = [0, 1, 2, 3, 4, 5]

        n_degrees = len(degrees)
        fig, axes = plt.subplots(2, n_degrees, figsize=(5 * n_degrees, 8), constrained_layout=True)
        if n_degrees == 1:
            axes = axes[:, np.newaxis]

        colors = plt.colormaps['tab10'](np.linspace(0, 0.9, len(min_lambda_ks)))

        # Row 1: integral vs lambda_k
        for di, degree in enumerate([0, 1]):
            max_level = spec.max_levels[di]
            lambdas = list(range(max_level))
            integrals = [features[f'mph_{filtration_name}_integral_degree-{degree}_lambda-{lam}']
                         for lam in lambdas]
            axes[0, di].plot(lambdas, integrals)
            axes[0, di].set_xlabel(r'$\lambda_k$')
            axes[0, di].set_ylabel('Integral')
            axes[0, di].set_title(f'Degree {degree}')

        # Row 2: actual integrals from min_lambda_k onwards + exponential fit
        for di, degree in enumerate([0, 1]):
            max_level = spec.max_levels[di]
            for ci, min_lam in enumerate(min_lambda_ks):
                color = colors[ci]
                x_abs = np.arange(min_lam, max_level)
                x_rel = x_abs - min_lam

                integrals = np.array([
                    features[f'mph_{filtration_name}_integral_degree-{degree}_lambda-{lam}']
                    for lam in x_abs
                ])
                axes[1, di].plot(x_abs, integrals, color=color, linewidth=1, label=f'k={min_lam}')

                initial_value = features[f'mph_{filtration_name}_bespoke-decay-initial_degree-{degree}_lambda-{min_lam}+_all']
                decay_rate = features[f'mph_{filtration_name}_bespoke-decay-rate_degree-{degree}_lambda-{min_lam}+_all']
                fitted = initial_value * np.exp(-decay_rate * x_rel)
                axes[1, di].plot(x_abs, fitted, color=color, linewidth=0.8, linestyle='--')

            axes[1, di].set_xlabel(r'$\lambda_k$')
            axes[1, di].set_ylabel('Integral')
            axes[1, di].legend(fontsize=7)

        fig.suptitle(f'{t_bio_data.file_num}_{filtration_name}')

        save_path = t_bio_data.save_dir / f'{t_bio_data.file_num}_features.png'
        fig.savefig(save_path, dpi=150)
        plt.close(fig)




