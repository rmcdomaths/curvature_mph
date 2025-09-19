import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
from gudhi import AlphaComplex, plot_persistence_diagram
import trimesh
import numpy as np
import os
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import igl
from itertools import chain
import multipers as mp
from typing import Optional, Literal, List
import constants


class TRBC(object):

    def __init__(self, file_num, file_dir, save_dir):

        self.file_num = file_num
        self.file_dir = file_dir
        self.save_dir = save_dir

        self.obj_file = file_dir / f'{file_num}.obj'
        self.mesh = trimesh.load_mesh(self.obj_file)


    def compute_alpha_persistence(self):

        points = self.mesh.vertices

        ac = AlphaComplex(points=np.array(points))
        stree = ac.create_simplex_tree()
        stree.compute_persistence()
        diagrams = stree.persistence()

        self.diagrams = diagrams

        return diagrams

    def sort_persistence_points(self):

        diagrams = self.diagrams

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
        df_filtered = df_sorted[df_sorted['persistence'] >= 2].reset_index(drop=True)

        self.pd_df = df_filtered

        return df_filtered

    def compute_curvatures(self, principal_radius=5):

        # Get vertices and faces
        V = np.asarray(self.mesh.vertices, dtype=float)
        F = np.asarray(self.mesh.faces, dtype=int)

        # Get principle curvatures pv1, pv2
        # Also save principle curvature durections pd1, pd2
        # Principal radius determines the radius (measured in average edge length) around the vertex you use to approximate curvatre
        pd1, pd2, pv1, pv2, _success = igl.principal_curvature(V, F, principal_radius, True)

        # pv1, pv2 come back as column vectors; flatten them
        k1 = np.asarray(pv1).flatten()
        k2 = np.asarray(pv2).flatten()

        # By convention libigl returns "max" and "min" curvature values (pv1,pv2).
        # Compute mean and gaussian from them:
        mean = 0.5 * (k1 + k2)
        gaussian_prod = k1 * k2

        # libigl also provides discrete angle-deficit gaussian curvature:
        gaussian_igl = igl.gaussian_curvature(V, F).flatten()  # angle deficit (not area-normalized)

        curvatures = {
            "k1": k1,
            "k2": k2,
            "mean": mean,
            "gaussian_prod": gaussian_prod,
            "gaussian_igl": gaussian_igl,
            "pd1": np.asarray(pd1),
            "pd2": np.asarray(pd2),
        }

        self.curvatures = curvatures

        return curvatures   
    

    def compute_module_dict(self,points, color, degrees=[0,1,2]):
        """
        Computer Bipersistence module of fixed homology degrees given by sublevelfiltration of coloring. 
        To compute superlevel, switch sign of color input.
        Points and Color are arrays of the same length.

        Returns:
            dict of bipersistence modules onjects (class from multipers module)
        """

        bimod_dict = {}

        #compute filtration
        function_delaunay = mp.filtrations.DelaunayLowerstar(points = points, function = color) ## needs function_delaunay C++ package in conda environment

        for degree in degrees:
            minimal_presentation = function_delaunay.minpres(degree=degree).to_colexical() ## needs mpfree C++ package in conda environment
            bimod = mp.module_approximation(minimal_presentation)
            bimod_dict[degree]=bimod
            
        return bimod_dict


    def landscape_array_from_module_dict(self, 
                                         bimod_dict, 
                                         max_level: int,
                                         xlim: tuple[float,float],
                                         ylim: tuple[float,float],
                                         resolution: tuple[int,int] = (100,100),
                                         ):
        """
        returns 4dim numpy tensors containing landscape arrays
        degrees x max_level x resulution[0] x resultion[1]
        """

        degrees = bimod_dict.keys()
        n_degrees = len(degrees)

        res_x, res_y = resolution

        landscapes = np.empty((n_degrees, max_level, res_x, res_y), dtype=np.float32)

        ks = range(max_level)

        #fix box such that all landscapes have the same domain
        box = [[xlim[0], ylim[0]], [xlim[1], ylim[1]]]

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
                landscapes[i,j] = np.asarray(landscape_arrays[j])

        return landscapes


    def compute_landscapes(self, 
                        landscape_params: constants.LandscapeParams,
                        save: bool = False,
                        ):
        
        mesh = self.mesh
        points = mesh.vertices
        points = np.array(points) * landscape_params.scale_points

        curvature_dict = self.compute_curvatures()
        color = curvature_dict[landscape_params.curvature_type] * landscape_params.scale_color

        if landscape_params.filtration_type == "superlevel": 
            color = color * -1
            new_ylim = (-landscape_params.ylim[1],-landscape_params.ylim[0])
        else:
            new_ylim = landscape_params.ylim

        bimod_dict=self.compute_module_dict(points=points, color=color, degrees=landscape_params.degrees)
        landscapes = self.landscape_array_from_module_dict(bimod_dict=bimod_dict,
                                                           max_level=landscape_params.max_level,
                                                           xlim=landscape_params.xlim,
                                                           ylim=new_ylim,
                                                           resolution=landscape_params.resolution
                                                           )

        self.landscapes = landscapes
        self.landscape_params = landscape_params


        if save:
            file_name = f"{self.file_num}_{landscape_params.curvature_type}-curvature_curvature-scaling{landscape_params.scale_color}_point-scaling{landscape_params.scale_points}_{landscape_params.filtration_type}.npz"

            filepath = self.save_dir / file_name      
            filepath.parent.mkdir(parents=True, exist_ok=True) 

            np.savez_compressed(                        #load back landscapes with np.load(filepath)["landscapes"]
                filepath,
                landscapes=landscapes,                  #shape: [n_degrees, max_level, res_x, res_y]
                degrees=np.array(landscape_params.degrees),
                max_level=np.int32(landscape_params.max_level),
                resolution=np.array(landscape_params.resolution, dtype=np.int32),
                xlim=np.array(landscape_params.xlim, dtype=float),
                ylim=np.array(landscape_params.ylim, dtype=float),
                scale_curvature=np.int32(landscape_params.scale_color),
                scale_points=np.int32(landscape_params.scale_points)
            )
            print(f"Saved to {filepath}")

        return landscapes


    def import_landscape(self, landscape_params: constants.LandscapeParams):

        landscape_file = f"{self.file_num}_{landscape_params.curvature_type}-curvature_curvature-scaling{landscape_params.scale_color}_point-scaling{landscape_params.scale_points}_{landscape_params.filtration_type}.npz"
        landscape_path = self.save_dir / landscape_file

        if landscape_path.is_file():
            landscapes= np.load(landscape_path)["landscapes"]
            #a sanity check if name parameters and metadata match here might be a good idea in case problem arise
            if not np.load(landscape_path)["degrees"].all() == np.array(landscape_params.degrees).all():
                print("suitable landscape array found but degree list differs")
                return
            if not np.load(landscape_path)["max_level"] == landscape_params.max_level:
                print("suitable landscape array found but max_level list differs")
                return
            if not np.load(landscape_path)["resolution"].all() == np.array(landscape_params.resolution).all():
                print("suitable landscape array found but max_level list differs")
                return
            
            
            self.landscapes = landscapes
            self.params = landscape_params
        else:
            print("No suitable landscape array found")
            return
        
        return landscapes

class PRBC(object):

    def __init__(self, trbc):

        self.trbc = trbc

    def plot_mesh(self):
        mesh = self.trbc.mesh
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.plot_trisurf(
            mesh.vertices[:, 0],
            mesh.vertices[:, 1],
            mesh.vertices[:, 2],
            triangles=mesh.faces)

        return fig, ax

    def plot_pointcloud(self):

        fig = plt.figure()
        ax = fig.add_subplot(projection='3d')
        points = self.trbc.mesh.vertices
        ax.scatter([points[:, 0]], [points[:, 1]], [points[:, 2]], s=2)
        return fig, ax

    def plot_pd(self):

        ax = plot_persistence_diagram(self.trbc.diagrams)

        return ax

    def plot_curvatures(self):

        mesh = self.trbc.mesh
        curvatures = self.trbc.curvatures
        titles = ["k1", "k2", "mean", "gaussian_prod", "gaussian_igl"]
        V = np.array(mesh.vertices)
        F = np.array(mesh.faces)
        fig, axes = plt.subplots(1, len(titles), figsize=(20, 4),
                                 subplot_kw={"projection": "3d"})
        for ax, title in zip(axes, titles):
            # Normalize values for colormap
            values = curvatures[title]
            c = values
            vmin, vmax = np.percentile(c, [5, 95])  # robust scaling
            colors = plt.cm.viridis((c - vmin) / (vmax - vmin + 1e-12))

            # Build Poly3DCollection with vertex colors
            face_colors = np.mean(colors[F], axis=1)
            mesh = Poly3DCollection(V[F], facecolors=face_colors,
                                    linewidths=0.0, edgecolors='none')
            ax.add_collection3d(mesh)

            ax.set_xlim(V[:, 0].min(), V[:, 0].max())
            ax.set_ylim(V[:, 1].min(), V[:, 1].max())
            ax.set_zlim(V[:, 2].min(), V[:, 2].max())
            ax.set_title(title)
            ax.axis("off")

            # Add a colorbar
            mappable = plt.cm.ScalarMappable(cmap="viridis")
            mappable.set_array(c)
            mappable.set_clim(vmin, vmax)
            fig.colorbar(mappable, ax=ax, shrink=0.6)

        return fig, ax
    

    def plot_landscapes(self,
                        vmax: Optional[float] = None,
                        save_plot: bool = False):
        
        landscape_params = self.trbc.landscape_params
            
        #create plot
        nrows = len(landscape_params.degrees)
        ncols = landscape_params.max_level

        # Create a large figure; share axes to enforce same lims
        fig, axes = plt.subplots(
            nrows=nrows,
            ncols=ncols,
            figsize=(3.8 * ncols, 3.4 * nrows),
            sharex=True,
            sharey=True,
            constrained_layout=True
        )

        # Normalize axes array shapes for nrows/ncols == 1 cases
        if nrows == 1 and ncols == 1:
            axes = np.array([[axes]])
        elif nrows == 1:
            axes = axes[np.newaxis, :]
        elif ncols == 1:
            axes = axes[:, np.newaxis]

        xlim = landscape_params.xlim
        if landscape_params.filtration_type == "superlevel":
            ylim = (-landscape_params.ylim[1],-landscape_params.ylim[0])
        else:
            ylim = landscape_params.ylim
    
        if vmax is None:
            vmax = (landscape_params.xlim[1] - landscape_params.xlim[0]) / 5

        for i, degree in enumerate(landscape_params.degrees):
            for j in range(landscape_params.max_level):
                landscape = self.trbc.landscapes[i,j]

                im = axes[i,j].imshow(
                landscape.T,        #transpose because otherwise it is incorrectly swapped for some reason
                origin='lower',
                extent=(xlim[0], xlim[1], ylim[0], ylim[1]),
                aspect='auto',
                cmap="viridis",
                vmin=0,
                vmax=vmax
                )

                axes[i,j].set_xlim(*xlim)
                axes[i,j].set_ylim(*ylim)

                if i == 0:
                    axes[i, j].set_title(f"Level {j}")

                if j == 0:
                    axes[i, j].set_ylabel(f"Degree {degree}")
                    

        fig.supylabel("Density")
        fig.supxlabel("Radius")

                
        # One shared colorbar for the whole grid
        cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02)
        cbar.set_label("Landscape value (λ_k)")


        title = f"{self.trbc.file_num}, {landscape_params.curvature_type} curvature, filtration type {landscape_params.filtration_type}, curvature-scaling:{landscape_params.scale_color}, point_scaling: {landscape_params.scale_points}"

        fig.suptitle(title, y=1.02)

        if save_plot:
           
            file_name = f"{self.trbc.file_num}_{landscape_params.curvature_type}-curvature_curvature-scaling{landscape_params.scale_color}_point-scaling{landscape_params.scale_points}_{landscape_params.filtration_type}.png"
            save_path = self.trbc.save_dir / file_name

            fig.savefig(save_path, dpi =300)
            print("Landscape plot saved")

        return fig, axes


if __name__ == '__main__':

    base_dir = Path()

    data_dir = base_dir / 'data'
    save_dir = base_dir / 'results'

    cell_types_files = {
            "0.00_discocyte": [136, 137],
            "-0.33_stomatocyte_I": [0, 1],
            "-0.67_stomatocyte_II": [30, 31],
            "-1.00_spherocyte": [43, 44],
            "0.33_echinocyte_I": [312, 313],
            "0.67_echinocyte_II": [359, 360],
            "1.00_echinocyte_III": [436, 437],
    }

    do_pd = False
    do_curvatures = True

    for cell_type in cell_types_files.keys():

        os.makedirs(save_dir / cell_type, exist_ok=True)

        for n in cell_types_files[cell_type]:

            file_num = f'{n:06d}'

            trbc = TRBC(file_num=file_num, file_dir=data_dir / cell_type, save_dir=save_dir / cell_type)

            if do_pd:
                trbc.compute_alpha_persistence()
                trbc.sort_persistence_points()
            if do_curvatures:
                trbc.compute_curvatures()

            prbc = PRBC(trbc)

            # Save mesh plot
            if False:
                fig, ax = prbc.plot_mesh()
                fig.savefig(save_dir / cell_type / f'{file_num}_mesh.png')

            # Save pointcloud
            if False:
                fig, ax = prbc.plot_pointcloud()
                fig.savefig(save_dir / cell_type / f'{file_num}_points.png')

            # Save PD
            if False:
                # Save PD plot
                ax = prbc.plot_pd()
                ax.get_figure().savefig(save_dir / cell_type / f'{file_num}_pd_plot.png')

                # Save PD csv
                trbc.sort_persistence_points().to_csv(save_dir / cell_type / f'{file_num}_pd.csv')

            # Save curvature plots
            if False:
                fig, ax = prbc.plot_curvatures()
                fig.savefig(save_dir / cell_type / f'{file_num}_curvature_plot.pdf')

    if True:

        params = constants.LandscapeParams(curvature_type="mean",
                                   degrees=[0,1,2],
                                   max_level=5,
                                   xlim = (0,40),
                                   ylim = (-100, 50,),
                                   scale_color=300,
                                   filtration_type="sublevel",
                                   resolution=(100,100)
                                   )

        cell_type =  "0.00_discocyte"
        file_num = f'{136:06d}'

        trbc = TRBC(file_num=file_num, file_dir=data_dir / cell_type, save_dir=save_dir / cell_type)
        prbc = PRBC(trbc)

        os.makedirs(save_dir / cell_type, exist_ok=True)

        trbc.compute_landscapes(landscape_params=params, save=True)

        prbc.plot_landscapes(save_plot=True)



















