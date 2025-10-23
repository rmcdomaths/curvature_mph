from constants import Routine, Specification, MPHLandscapeSpecification, PHSpecification
import multipers as mp
from TRBC import TRBC

import numpy as np
from gudhi import AlphaComplex, plot_persistence_diagram
import pandas as pd
from itertools import chain
from matplotlib import pyplot as plt


class Compute(object):

    def __init__(self, trbc: TRBC, routine: Routine, specification: Specification):

        self.trbc = trbc
        self.routine = routine
        self.specification = specification

        if self.routine.do_compute:
            self.computed = self.compute()

        if self.routine.do_save:
            self.save()

        if self.routine.do_load:
            self.computed = self.load()

        if self.routine.do_plot:
            self.plot()

    def compute(self):

        pass

    def save(self):

        pass

    def load(self):

        pass

    def plot(self):

        pass

    def vectorize(self):

        pass


class MPHCompute(Compute):

    def __init__(self, trbc: TRBC, routine: Routine, specification: MPHLandscapeSpecification):

        landscape_params = specification
        self.output_name = f'{trbc.file_num}_mpl_{landscape_params.curvature_type}-curvature_curvature-scaling{landscape_params.scale_color}_point-scaling{landscape_params.scale_points}_{landscape_params.filtration_type}'

        super().__init__(trbc, routine, specification)


    def compute(self):
        """
        Computer Bipersistence module of fixed homology degrees given by sublevelfiltration of coloring.
        To compute superlevel, switch sign of color input.
        Points and Color are arrays of the same length.

        Returns:
            dict of bipersistence modules onjects (class from multipers module)
        """

        # Set up computation
        landscape_specification = self.specification
        degrees = landscape_specification.degrees
        points = np.asarray(self.trbc.mesh.vertices, dtype=float)
        scaled_points = landscape_specification.scale_points * points
        curvatures = self.trbc.compute_curvatures()
        color = curvatures[landscape_specification.curvature_type] * landscape_specification.scale_color
        xlim = landscape_specification.xlim
        if landscape_specification.filtration_type == "superlevel":
            color = color * -1
            new_ylim = (-landscape_specification.ylim[1],-landscape_specification.ylim[0])
        else:
            new_ylim = landscape_specification.ylim

        box = np.array([[xlim[0], new_ylim[0]], [xlim[1], new_ylim[1]]])

        # Compute bifiltration
        function_delaunay = mp.filtrations.DelaunayLowerstar(points=scaled_points, function=color) ## needs function_delaunay C++ package in conda environment

        # Compute bipersistence modules
        bimod_dict = {}
        for degree in degrees:
            minimal_presentation = function_delaunay.minpres(degree=degree).to_colexical() ## needs mpfree C++ package in conda environment
            bimod = mp.module_approximation(minimal_presentation, box=box)
            bimod_dict[degree]=bimod

        # Set up landscape
        n_degrees = len(degrees)
        resolution = landscape_specification.resolution
        res_x, res_y = resolution
        max_level = landscape_specification.max_level
        xlim = landscape_specification.xlim
        ks = range(max_level)
        # fix box such that all landscapes have the same domain
        box = [[xlim[0], new_ylim[0]], [xlim[1], new_ylim[1]]]

        # Compute landscapes
        mph_landscapes = np.empty((n_degrees, max_level, res_x, res_y), dtype=np.float32)
        for i, degree in enumerate(degrees):
            bimod = bimod_dict[degree]
            landscape_arrays = bimod.landscapes(
                degree=degree,
                ks=ks,
                box=box,
                resolution=resolution,
                plot=False
        )

            for j in range(max_level):
                mph_landscapes[i,j] = np.asarray(landscape_arrays[j])

        return mph_landscapes


    def save(self):

        computed = self.computed
        landscape_params = self.specification
        trbc = self.trbc

        save_to = self.trbc.save_dir / (self.output_name + '.npz')
        np.savez_compressed(  # load back landscapes with np.load(filepath)["landscapes"]
            save_to,
            landscapes=computed,  # shape: [n_degrees, max_level, res_x, res_y]
            degrees=np.array(landscape_params.degrees),
            max_level=np.int32(landscape_params.max_level),
            resolution=np.array(landscape_params.resolution, dtype=np.int32),
            xlim=np.array(landscape_params.xlim, dtype=float),
            ylim=np.array(landscape_params.ylim, dtype=float),
            scale_curvature=np.int32(landscape_params.scale_color),
            scale_points=np.int32(landscape_params.scale_points)
        )
        print(f"Saved to {save_to}")


    def load(self):

        landscape_path = self.trbc.save_dir / (self.output_name + '.npz')
        landscape_params = self.specification

        if landscape_path.is_file():
            landscapes = np.load(landscape_path)["landscapes"]
            # a sanity check if name parameters and metadata match here might be a good idea in case problem arise
            if not np.load(landscape_path)["degrees"].all() == np.array(landscape_params.degrees).all():
                print("suitable landscape array found but degree list differs")
                return
            if not np.load(landscape_path)["max_level"] == landscape_params.max_level:
                print("suitable landscape array found but max_level list differs")
                return
            if not np.load(landscape_path)["resolution"].all() == np.array(landscape_params.resolution).all():
                print("suitable landscape array found but max_level list differs")
                return

            return landscapes

        else:
            print("No suitable landscape array found", landscape_path)
            return

    def plot(self, vmax=None, ax=None):

        landscape_params = self.specification
        landscapes = self.computed

        # create plot
        nrows = len(landscape_params.degrees)
        ncols = landscape_params.max_level

        if ax is None:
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
            fig = ax.get_figure()


        # Normalize axes array shapes for nrows/ncols == 1 cases
        if nrows == 1 and ncols == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = axes[np.newaxis, :]
        elif ncols == 1:
            axes = axes[:, np.newaxis]

        xlim = landscape_params.xlim
        if landscape_params.filtration_type == "superlevel":
            ylim = (-landscape_params.ylim[1], -landscape_params.ylim[0])
        else:
            ylim = landscape_params.ylim

        if vmax is None:
            vmax = (landscape_params.xlim[1] - landscape_params.xlim[0]) / 5

        for i, degree in enumerate(landscape_params.degrees):
            for j in range(landscape_params.max_level):
                landscape = landscapes[i, j]

                im = axes[i, j].imshow(
                    landscape.T,  # transpose because otherwise it is incorrectly swapped for some reason
                    origin='lower',
                    extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
                    aspect='auto',
                    cmap="viridis",
                    vmin=0,
                    vmax=vmax
                )

                axes[i, j].set_xlim(*xlim)
                axes[i, j].set_ylim(*ylim)

                if i == 0:
                    axes[i, j].set_title(f"Level {j}")

                if j == 0:
                    axes[i, j].set_ylabel(f"Degree {degree}")

        fig.supylabel("Curvature")
        fig.supxlabel("Radius")

        # One shared colorbar for the whole grid
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
        cbar.set_label("Landscape value (λ_k)")

        title = f"{self.trbc.file_num}, {landscape_params.curvature_type} curvature, filtration type {landscape_params.filtration_type}, curvature-scaling:{landscape_params.scale_color}, point_scaling: {landscape_params.scale_points}"

        fig.suptitle(title, y=1.02)

        save_path = self.trbc.save_dir / (self.output_name + '.png')

        fig.savefig(save_path, dpi=300)
        print("Landscape plot saved")
        plt.close(fig)

        return axes

    def vectorize(self):

        landscapes = self.computed

        features = {}

        # Compute integrals
        for degree in self.specification.degrees:
            for lambda_k in range(self.specification.max_level):
                features[f'integral_degree-{degree}_lambda-{lambda_k}'] = np.sum(landscapes[degree][lambda_k])

        return features


class PHCompute(Compute):

    def __init__(self, trbc, routine: Routine, specification: PHSpecification):

        self.output_name = f'{trbc.file_num}_pd_minpers-{specification.min_persistence:03d}'

        super().__init__(trbc, routine, specification)

    def compute(self):

        # Compute alpha persistence
        points = self.trbc.mesh.vertices
        ac = AlphaComplex(points=np.array(points))
        stree = ac.create_simplex_tree()
        stree.compute_persistence()
        diagrams = stree.persistence()

        # Format and sort points
        min_persistence = self.specification.min_persistence
        df = pd.DataFrame(
            [list(chain.from_iterable((x,) if not isinstance(x, tuple) else x for x in row)) for row in diagrams],
            columns=['dim', 'birth', 'death'])

        df['dim'] = df['dim'].astype(int)
        df['persistence'] = df['death'] - df['birth']
        df_sorted = df.sort_values(
            by=['dim', 'persistence'],
            ascending=[True, False],
            ignore_index=True
        )

        df_filtered = df_sorted[df_sorted['persistence'] >= min_persistence].reset_index(drop=True)

        return df_filtered

    def save(self):

        self.computed.to_csv(self.trbc.save_dir / (self.output_name + '.csv'), index=False)

    def load(self):

        return pd.read_csv(self.trbc.save_dir / (self.output_name + '.csv'))

    def plot(self, ax=None, max_value=500):

        if ax is None:
            fig, ax = plt.subplots()
        else:
            fig = ax.get_figure()

        ph = ph_df_to_dictionary(self.computed)

        colors = ['k', 'b', 'r']

        # Plot points
        for dim in ph.keys():
            points = np.array(ph[dim])
            points_modified = np.minimum(points, max_value)
            ax.scatter(points_modified[:, 0], points_modified[:, 1], color=colors[dim], label=f'dimension {dim}', clip_on=False)

        # Add b = d line
        ax.plot([0, max_value], [0, max_value], 'k--')

        # Add d = inf line
        ax.plot([0, max_value], [max_value, max_value], 'k--')

        # Set axes
        ax.set_xlim([0, max_value])
        ax.set_ylim([0, max_value * 1.2])
        ax.set_xlabel('birth')
        ax.set_ylabel('death')
        ax.set_title('Persistence Diagram')

        # Add inf text
        ax.text(-max_value/5, max_value, r'$\infty$', fontsize=16, va='center')  # place manually

        ax.legend()

        fig.savefig(self.trbc.save_dir / (self.output_name + '.png'))

        return ax

    def vectorize(self):

        pd_df = self.computed
        pd = ph_df_to_dictionary(pd_df)

        features = {'max_h2_death': max(pd[2], key=lambda x: x[1] - x[0])[1],
                    'max_h1_death': max(pd[1], key=lambda x: x[1] - x[0])[1] if len(pd[1]) > 1 else 0}

        return features



def ph_df_to_dictionary(ph_df):

    # Convert "inf" to np.inf and ensure numeric columns
    def to_float_or_inf(x):
        if isinstance(x, str) and x.strip().lower() == 'inf':
            return np.inf
        try:
            return float(x)
        except:
            return x

    for col in ['birth', 'death']:
        ph_df[col] = ph_df[col].apply(to_float_or_inf)

    # Group by dim and convert to list of tuples
    points_by_dim = {
        int(dim): [
            (float(row['birth']), float(row['death']))
            for _, row in group.iterrows()
        ]
        for dim, group in ph_df.groupby('dim')
    }

    return points_by_dim


