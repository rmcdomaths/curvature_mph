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
            if True:
                # Save PD plot
                ax = prbc.plot_pd()
                ax.get_figure().savefig(save_dir / cell_type / f'{file_num}_pd_plot.png')

                # Save PD csv
                trbc.sort_persistence_points().to_csv(save_dir / cell_type / f'{file_num}_pd.csv')

            # Save curvature plots
            if True:
                fig, ax = prbc.plot_curvatures()
                fig.savefig(save_dir / cell_type / f'{file_num}_curvature_plot.pdf')





















