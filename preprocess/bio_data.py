import matplotlib.pyplot as plt
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import igl
from constants.todo import LRtoImplement


class TBioData(object):

    def __init__(self, file_name, data_dir, save_dir):
        self.file_name = file_name
        self.data_dir = data_dir
        self.save_dir = save_dir
        self.obj_file = data_dir / f'{file_name}'
        self.mesh = trimesh.load_mesh(self.obj_file)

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

    def plot_mesh(self, ax=None, save=False):
        mesh = self.mesh
        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        else:
            fig = ax.get_figure()

        ax.plot_trisurf(
            mesh.vertices[:, 0],
            mesh.vertices[:, 1],
            mesh.vertices[:, 2],
            triangles=mesh.faces)

        if save:
            fig.savefig(f"{self.save_dir}/{self.file_name}_mesh.png")

        return fig, ax

    def plot_pointcloud(self, ax=None, save=False):

        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        else:
            fig = ax.get_figure()

        points = self.mesh.vertices
        ax.scatter([points[:, 0]], [points[:, 1]], [points[:, 2]], s=2)

        if save:
            fig.savefig(f"{self.save_dir}/{self.file_num}_pointcloud.png")

        return fig, ax

    def plot_single_curvature(self, curvature_type, ax=None, save=False):

        if ax is None:
            fig, ax = plt.subplots(1, 1, subplot_kw={"projection": "3d"})
        else:
            fig = ax.get_figure()

        mesh = self.mesh

        V = np.array(mesh.vertices)
        F = np.array(mesh.faces)
        curvatures = self.compute_curvatures()

        # Normalize values for colormap
        values = curvatures[curvature_type]
        c = values
        vmin, vmax = np.percentile(c, [5, 95])  # robust scaling
        colors = plt.cm.magma((c - vmin) / (vmax - vmin + 1e-12))

        # Build Poly3DCollection with vertex colors
        face_colors = np.mean(colors[F], axis=1)
        mesh = Poly3DCollection(V[F], facecolors=face_colors,
                                linewidths=0.0, edgecolors='none')

        ax.add_collection3d(mesh)

        ax.set_xlim(V[:, 0].min(), V[:, 0].max())
        ax.set_ylim(V[:, 1].min(), V[:, 1].max())
        ax.set_zlim(V[:, 2].min(), V[:, 2].max())
        ax.set_title(curvature_type)
        ax.axis("off")

        # Add a colorbar
        mappable = plt.cm.ScalarMappable(cmap="magma")
        mappable.set_array(c)
        mappable.set_clim(vmin, vmax)
        fig.colorbar(mappable, ax=ax, shrink=0.6)
        if save:
            fig.savefig(f"{self.save_dir}/{self.file_name}_curvature-{curvature_type}.png", bbox_inches='tight')

    def plot_all_curvatures(self, save=False, axes=None):

        titles = self.curvatures.keys()

        if axes is None:
            fig, axes = plt.subplots(1, len(titles), figsize=(20, 4),
                                     subplot_kw={"projection": "3d"})
        else:
            fig = axes.figure()

        for ax, title in zip(axes, titles):
            self.plot_single_curvature(fig, ax, title)

        fig.suptitle(f'{str(self.file_dir).split('/')[-1]}_{self.file_num}')
        if save:
            fig.savefig(f"{self.save_dir}/{self.file_num}_curvatures.png", bbox_inches='tight')

        return fig, axes



class TRBC(TBioData):

    def __init__(self, file_name, data_dir, save_dir):

        super().__init__(file_name, data_dir, save_dir)
        self.compute_curvatures(principal_radius=5)
        self.points = self.mesh.vertices
        self.file_num = self.file_name.split('.')[0]

class TDS(TBioData):
    def __init__(self, file_name, data_dir, save_dir):
        super().__init__(file_name, data_dir, save_dir)
        # Option to compute curvature in a different way for different dataset if desired for Dendritic Spines
        self.compute_curvatures(principal_radius=5)
        raise LRtoImplement('Here should be any other information needed to load the DS')


    def view_mesh(self, curvature_type='k1'):

        raise LRtoImplement('Here could be a function to view an interactive mesh of the DS')




    
























