import numpy as np
import multipers as mp
from pathlib import Path
from constants.functions import get_box
from constants.functions import do_routine
from constants.functions import mid_anchor
from constants.functions import curvature_axis_symbol
from constants.specifications import PLOT_RBC_CURVATURE_RANGES, PLOT_RBC_GEODESIC_DISTANCE_RANGES
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter

from constants.todo import LRtoImplement


def mark_colorbar_max(cbar, vmax):
    """
    Put a tick exactly at `vmax` and label it '≥vmax' -- values above vmax are clipped to
    the top colour, so that end of the colorbar stands for everything at or above it.
    Ticks too close below vmax are dropped so the labels don't collide.
    """
    ticks = [t for t in cbar.get_ticks() if t < vmax * 0.9]
    ticks.append(vmax)
    formatter = cbar.ax.yaxis.get_major_formatter()
    formatter.set_locs(ticks)
    labels = [formatter(t) for t in ticks]
    labels[-1] = f'≥{labels[-1]}'
    cbar.set_ticks(ticks, labels=labels)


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

    def _get_zoomed_lims(self, xlim, ylim):
        """
        Crop the plot view down to the "true"/informative data range from
        PLOT_RBC_CURVATURE_RANGES / PLOT_RBC_GEODESIC_DISTANCE_RANGES, rather than
        the full (padded) box the landscape was computed over -- falling back to
        the full box wherever no preset is available for this curvature type /
        distance filtration. Does not change `xlim`/`ylim` used as the imshow
        `extent`, only the axis view limits, so the data-to-pixel mapping stays
        correct while cropping out the uninformative margin.
        """
        filtration_spec = self.t_mph.t_filtration.filtration_specification
        curvature_type = filtration_spec.curvature_type

        if curvature_type in PLOT_RBC_CURVATURE_RANGES:
            scaled_curvature_range = tuple(
                v * filtration_spec.scale_curvature for v in PLOT_RBC_CURVATURE_RANGES[curvature_type]
            )
            zoom_box = get_box(
                distance_range=xlim,
                curvature_range=scaled_curvature_range,
                curvature_filtration=filtration_spec.curvature_filtration,
            )
            ylim = [zoom_box[0][1], zoom_box[1][1]]

        if filtration_spec.distance_filtration == 'geodesic' and curvature_type in PLOT_RBC_GEODESIC_DISTANCE_RANGES:
            d_lo, d_hi = PLOT_RBC_GEODESIC_DISTANCE_RANGES[curvature_type]
            xlim = [d_lo * filtration_spec.scale_points, d_hi * filtration_spec.scale_points]

        return xlim, ylim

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
                signed_measure = self.t_mph.get_signed_measure(
                    degree=degree,
                    invariant="hilbert",
                    grid_strategy="exact",
                )

                box = get_box(
                    distance_range=hilbert_specification.distance_range,
                    curvature_range=hilbert_specification.curvature_range,
                    curvature_filtration=curvature_filtration,
                )
                distance_values = np.linspace(box[0][0], box[1][0], resolution[0])
                curvature_values = np.linspace(box[0][1], box[1][1], resolution[1])
                mph_hilbert_matrix_by_degree[degree] =  np.asarray(
                    mp.point_measure.integrate_measure(*signed_measure, filtration_grid=[distance_values, curvature_values],)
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


    def plot(self, computed, axes=None, max_levels=10, add_title=False, save_and_close=True, show_colorbar=True,
              show_integral=True, column_label='level $k$', cax=None, colorbar_pad=0.12):

        if self.vectorization_specification.vectorization_type == 'landscapes':

            print('plotting')
            landscape_params = self.vectorization_specification
            landscapes = computed
            # create plot
            nrows = len(landscape_params.degrees)
            ncols = min(max_levels, int(np.max(landscape_params.max_levels)))
            box = self._get_box()
            full_xlim = [box[0][0], box[1][0]]
            full_ylim = [box[0][1], box[1][1]]
            # view_xlim/view_ylim crop the visible axes to the informative data
            # range; full_xlim/full_ylim stay on the actual computed box for the
            # imshow extent below, since the landscape array spans that full box
            view_xlim, view_ylim = self._get_zoomed_lims(full_xlim, full_ylim)
            standalone_figure = axes is None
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
                axes = np.asarray(axes).reshape(nrows, ncols)
            else:
                # axes may be a bare Axes, a plain nested list (e.g. built from a
                # caller's own GridSpec), or an ndarray -- reshape to (nrows, ncols)
                # up front so both fig-lookup and axes[di, li] indexing below work
                # regardless of what the caller passed in.
                axes = np.array(axes, dtype=object).reshape(nrows, ncols)
                fig = axes.flat[0].get_figure()

            vmax = (full_xlim[1] - full_xlim[0]) / 10

            # Riemann-sum pixel area for the per-panel integral annotation below --
            # same convention as compute_basic_integrals in featurization_specifications.py.
            res_x, res_y = landscape_params.resolution
            pixel_area = ((full_xlim[1] - full_xlim[0]) / res_x) * ((full_ylim[1] - full_ylim[0]) / res_y)

            # For superlevel filtrations, the landscape is computed on negated curvature
            # (see TFiltration.generate()), so full_ylim/view_ylim are in that negated
            # coordinate system -- flip the tick *labels* only (not the axis limits or
            # imshow extent, which must stay in the negated coordinate the data is
            # actually laid out in) so displayed values read as true curvature, large at
            # the bottom of the plot down to small/negative at the top.
            filtration_spec = self.t_mph.t_filtration.filtration_specification
            curvature_filtration = filtration_spec.curvature_filtration
            curvature_symbol = curvature_axis_symbol(filtration_spec.curvature_type)

            for di, degree in enumerate(landscape_params.degrees):
                for li in range(ncols):
                    if li >= landscape_params.max_levels[di]:
                        continue

                    landscape = landscapes[f'landscape_degree_{di}'][li]

                    im = axes[di, li].imshow(
                        landscape.T,  # transpose because otherwise it is incorrectly swapped for some reason
                        origin='lower',
                        extent=(full_xlim[0], full_xlim[1], full_ylim[0], full_ylim[1]),
                        aspect='auto',
                        cmap="viridis",
                        vmin=0,
                        vmax=vmax
                    )

                    axes[di, li].set_xlim(*view_xlim)
                    axes[di, li].set_ylim(*view_ylim)

                    if show_integral:
                        integral = float(np.sum(landscape)) * pixel_area
                        axes[di, li].text(
                            0.95, 0.93, f'$\\int$ = {integral:.3g}',
                            transform=axes[di, li].transAxes, ha='right', va='top', fontsize=9,
                            bbox=dict(facecolor='white', edgecolor='none', boxstyle='round,pad=0.4'),
                            zorder=5,
                        )

                    if curvature_filtration == 'superlevel':
                        axes[di, li].yaxis.set_major_formatter(FuncFormatter(lambda val, pos: f'{-val + 0.0:g}'))

                    # Only show tick labels on the outer edges of the grid (bottom row,
                    # left column) -- every panel shares the same xlim/ylim, so interior
                    # tick labels are redundant. Done manually (not via label_outer())
                    # since the "Degree" label below lives on the right column, not the
                    # conventional left one that label_outer() assumes.
                    if di != nrows - 1:
                        axes[di, li].tick_params(labelbottom=False)
                    if li != 0:
                        axes[di, li].tick_params(labelleft=False)
                    axes[di, li].tick_params(labelsize=13)

                    # Bare axis-unit symbols, only where that axis' tick numbers are
                    # actually shown -- bottom row for $r$, leftmost column for curvature.
                    if di == nrows - 1:
                        axes[di, li].set_xlabel('$r$', fontsize=17)
                    if li == 0:
                        axes[di, li].set_ylabel(curvature_symbol, fontsize=22)

                    if di == 0:
                        axes[di, li].set_title(f"$k={li}$", fontsize=15)

                    if li == ncols - 1:
                        axes[di, li].yaxis.set_label_position('right')
                        # rotation=270 (default 90, flipped 180) so it reads sitting
                        # against the right-hand wall of the plot instead of upside down.
                        axes[di, li].set_ylabel(f"$p={degree}$", rotation=270, labelpad=19, fontsize=15)

            # "level $k$"/"dimension $p$" name what the columns/rows vary over, shown
            # once for the whole block; the per-panel "$k={li}$"/"$p={degree}$" labels
            # above/right of each panel (set above) give the specific value. Anchored to
            # a representative axis, just outside those per-panel labels. Same fontsize
            # as the $r$/curvature axis-unit symbols, for a consistent label hierarchy.
            idx, is_center = mid_anchor(ncols)
            top_ax = axes[0, idx]
            if column_label:
                top_ax.text(0.5 if is_center else 1.0, 1.18, column_label, transform=top_ax.transAxes,
                            ha='center', va='bottom', fontsize=17)

            # idx, is_center = mid_anchor(nrows)
            # right_ax = axes[idx, ncols - 1]
            # right_ax.text(1.24, 0.5 if is_center else 0.0, 'dimension $p$', transform=right_ax.transAxes,
            #               ha='left', va='center', rotation=270, fontsize=17)

            # One shared colorbar for the whole grid. pad is larger than the matplotlib
            # default so it clears the right-hand "$p={degree}$" labels instead of overlapping them.
            # Callers plotting several same-scale blocks side by side (e.g. a 2x2 figure of
            # cell types) can suppress all but one to avoid redundant colorbars -- always
            # created (never skipped) so every block reserves the same space and shrinks
            # its axes by the same amount; when suppressed, just hide it after the fact.
            cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=colorbar_pad)
            if show_colorbar:
                # rotation=270 (default 90, flipped 180) so it reads top-to-bottom;
                # va='bottom' keeps the rotated text clear of the tick labels.
                cbar.set_label(r'landscape value $\lambda_k^p$', fontsize=17, rotation=270, va='bottom')
                cbar.ax.tick_params(labelsize=13)
                mark_colorbar_max(cbar, vmax)
            else:
                cbar.ax.set_visible(False)

            if add_title:
                title = f"{self.t_mph.t_filtration.t_bio_data.file_num}_{self.t_mph.t_filtration.filtration_specification.name()}"
                fig.suptitle(title)

            if save_and_close:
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
            # Crop the view (not the imshow extent, which must span the computed box) to
            # the spec's display range, converted to filtration coordinates like the box.
            view_ylim = ylim
            if hilbert_params.plot_curvature_range is not None:
                view_box = get_box(
                    distance_range=xlim,
                    curvature_range=hilbert_params.plot_curvature_range,
                    curvature_filtration=self.t_mph.t_filtration.filtration_specification.curvature_filtration,
                )
                view_ylim = [view_box[0][1], view_box[1][1]]
            standalone_figure = axes is None

            if axes is None:
                fig, axes = plt.subplots(
                    ncols=ncols,
                    figsize=(5.0 * ncols, 3.8),
                    sharex=True,
                    sharey=True,
                    constrained_layout=True
                )
                axes = np.asarray(axes).reshape(ncols)
            else:
                # axes may be a bare Axes, a plain list, or an ndarray -- reshape to
                # (ncols,) up front so both fig-lookup and axes[di] indexing below
                # work regardless of what the caller passed in.
                axes = np.array(axes, dtype=object).reshape(ncols)
                fig = axes.flat[0].get_figure()

            curvature_symbol = curvature_axis_symbol(self.t_mph.t_filtration.filtration_specification.curvature_type)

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
                axes[di].set_ylim(*view_ylim)
                axes[di].tick_params(labelsize=13)

                # Same as the landscapes: for superlevel filtrations the box is in negated
                # curvature (see get_box), so flip only the tick labels to read as true curvature.
                if self.t_mph.t_filtration.filtration_specification.curvature_filtration == 'superlevel':
                    axes[di].yaxis.set_major_formatter(FuncFormatter(lambda val, pos: f'{-val + 0.0:g}'))

                # Same axis-unit-symbol / per-column-degree labeling convention as the
                # landscapes plot above: bare $r$/curvature symbol on every panel (there's
                # only one row here), curvature symbol only on the leftmost column, and the
                # degree as a rotated label on the right of the last column. A twin axis
                # (rather than reusing set_ylabel like the landscapes plot does) is needed
                # here because with a single degree/column the left symbol and the right
                # degree label would otherwise land on the very same ylabel.
                axes[di].set_xlabel('$r$', fontsize=17)
                if di == 0:
                    axes[di].set_ylabel(curvature_symbol, fontsize=22)
                if di == ncols - 1:
                    right_ax = axes[di].twinx()
                    right_ax.set_yticks([])
                    right_ax.set_ylabel(f"$p={degree}$", rotation=270, labelpad=19, fontsize=15)

            # `cax`, when given, is used as-is instead of the automatic ax=...
            # shrink-and-place: needed when `axes` was built with fig.add_axes() rather
            # than a gridspec subplot spec, where the automatic placement produces a
            # degenerate (near-zero-height) colorbar.
            if cax is not None:
                cbar = fig.colorbar(im, cax=cax)
            else:
                cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=colorbar_pad)
            # Flipped 180 degrees from the default, same as the landscapes colorbar label.
            cbar.set_label(r'Hilbert value $h^p_{m,n}$', fontsize=17, rotation=270, va='bottom')
            cbar.ax.tick_params(labelsize=13)
            mark_colorbar_max(cbar, plot_vmax)

            if add_title:
                title = f"{self.t_mph.t_filtration.t_bio_data.file_num}_{self.t_mph.t_filtration.filtration_specification.name()}"
                fig.suptitle(title)

            if save_and_close:
                save_path = self.t_mph.t_filtration.t_bio_data.save_dir / f'{self._vectorization_filename("hm")}_vmax-{int(plot_vmax)}.png'
                fig.savefig(save_path, dpi=300)
                print("Hilbert matrix plot saved")
                plt.close(fig)

            return axes

        else:
            raise NotImplementedError(f'Vectorization type {self.vectorization_specification.vectorization_type} not implemented')
