import numpy as np
import multipers as mp
from pathlib import Path
from constants.functions import get_box
from constants.functions import do_routine
from matplotlib import pyplot as plt

from constants.todo import LRtoImplement


def compute_hilbert_signed_measure(
    minimal_presentation: object,
    degree: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the signed measure of one Hilbert function."""
    return mp.signed_measure(
        minimal_presentation,
        degrees=[degree],
        invariant="hilbert",
        grid_strategy="exact",
    )[0]


def integrate_hilbert_signed_measure(
    signed_measure: tuple[np.ndarray, np.ndarray],
    distance_range: tuple[float, float],
    curvature_range: tuple[float, float],
    curvature_filtration: str,
    resolution: tuple[int, int],
) -> np.ndarray:
    """Integrate a Hilbert signed measure on a distance-curvature grid to obtain Hilbert matrix."""
    box = get_box(
        distance_range=distance_range,
        curvature_range=curvature_range,
        curvature_filtration=curvature_filtration,
    )
    distance_values = np.linspace(box[0][0], box[1][0], resolution[0])
    curvature_values = np.linspace(box[0][1], box[1][1], resolution[1])
    return np.asarray(
        mp.point_measure.integrate_measure(
            *signed_measure,
            filtration_grid=[distance_values, curvature_values],
        )
    )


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

    def _vectorization_filename(self, short_name):
        def format_value(value):
            return f"{float(value):.2f}".rstrip("0").rstrip(".").replace(".", "p")

        t_bio_data = self.t_mph.t_filtration.t_bio_data
        filtration_spec = self.t_mph.t_filtration.filtration_specification
        vectorization_spec = self.vectorization_specification
        degrees = "-".join(str(degree) for degree in vectorization_spec.degrees)

        return (
            f"{t_bio_data.file_num}_{short_name}"
            f"_distance-{filtration_spec.distance_filtration}"
            f"-{format_value(filtration_spec.scale_points)}"
            f"-{format_value(vectorization_spec.distance_range[0])}"
            f"-{format_value(vectorization_spec.distance_range[1])}"
            f"_curvature-{filtration_spec.curvature_type}"
            f"-{filtration_spec.curvature_filtration}"
            f"-{format_value(filtration_spec.scale_curvature)}"
            f"-{format_value(vectorization_spec.curvature_range[0])}"
            f"-{format_value(vectorization_spec.curvature_range[1])}"
            f"_degrees-{degrees}"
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

            hilbert_specification = self.vectorization_specification
            resolution = hilbert_specification.resolution
            curvature_filtration = self.t_mph.t_filtration.filtration_specification.curvature_filtration

            mph_hilbert_matrix_by_degree = {}
            minpres = self.t_mph.computed_minpres
            if minpres is None:
                raise ValueError(
                    "Hilbert matrix vectorization requires minimal presentations, but TMPH has none. "
                    "Use TMPHSpecification(compute_targets='both' or 'minpres')."
                )

            for degree in self.vectorization_specification.degrees:
                if degree not in minpres.keys():
                    raise ValueError(f"Missing minimal presentation for degree {degree}.")
                minimal_presentation = minpres[degree]
                signed_measure = compute_hilbert_signed_measure(
                    minimal_presentation,
                    degree,
                )
                mph_hilbert_matrix_by_degree[degree] = integrate_hilbert_signed_measure(
                    signed_measure,
                    distance_range=hilbert_specification.distance_range,
                    curvature_range=hilbert_specification.curvature_range,
                    curvature_filtration=curvature_filtration,
                    resolution=resolution,
                )

            return mph_hilbert_matrix_by_degree

        else:
            raise NotImplementedError(f'Vectorization type {self.vectorization_specification.vectorization_type} not implemented')

    def save(self, computed):

        if self.vectorization_specification.vectorization_type == 'landscapes':

            mph_landscapes_by_degree = computed
            landscape_params = self.vectorization_specification
            t_bio_data = self.t_mph.t_filtration.t_bio_data

            save_to = t_bio_data.save_dir / f'{self._vectorization_filename("mpl")}.npz'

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
            save_to = t_bio_data.save_dir / f'{self._vectorization_filename("hm")}.npz'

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
            t_bio_data = self.t_mph.t_filtration.t_bio_data
            landscape_path = t_bio_data.save_dir / f'{self._vectorization_filename("mpl")}.npz'
            legacy_landscape_path = t_bio_data.save_dir / f'{t_bio_data.file_num}_mpl.npz'
            if not landscape_path.is_file() and legacy_landscape_path.is_file():
                landscape_path = legacy_landscape_path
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
            t_bio_data = self.t_mph.t_filtration.t_bio_data
            hilbert_path = t_bio_data.save_dir / f'{self._vectorization_filename("hm")}.npz'
            legacy_hilbert_path = t_bio_data.save_dir / f'{t_bio_data.file_num}_hm.npz'
            if not hilbert_path.is_file() and legacy_hilbert_path.is_file():
                hilbert_path = legacy_hilbert_path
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

            save_path = self.t_mph.t_filtration.t_bio_data.save_dir / f'{self._vectorization_filename("mpl")}.png'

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

            save_path = self.t_mph.t_filtration.t_bio_data.save_dir / f'{self._vectorization_filename("hm")}_vmax-{int(plot_vmax)}.png'
            fig.savefig(save_path, dpi=300)
            print("Hilbert matrix plot saved")
            plt.close(fig)

            return axes

        else:
            raise NotImplementedError(f'Vectorization type {self.vectorization_specification.vectorization_type} not implemented')
