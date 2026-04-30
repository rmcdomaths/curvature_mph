import matplotlib.pyplot as plt
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import igl
from constants.todo import LRtoImplement



class TBioData(object):

    def __init__(self, file_name, data_dir, save_dir, principal_radius=None):
        self.file_name = file_name
        self.data_dir = data_dir
        self.save_dir = save_dir
        self.obj_file = data_dir / f'{file_name}'
        self.mesh = trimesh.load_mesh(self.obj_file)
        # Option to compute curvature in a different way for different dataset if desired for Dendritic Spines
        if principal_radius is None:
            principal_radius = 5
        self.principal_radius = principal_radius

    def compute_curvatures(self, clip_percentiles=3):

        principal_radius = self.principal_radius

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

        from preprocess.curvature import compute_mesh_curvatures

        all_curvatures = [k1, k2, mean, gaussian_prod, gaussian_igl]
        clipped_curvatures = []

        if clip_percentiles is not None:
            for c in all_curvatures:
                finite = np.isfinite(c)
                vmin, vmax = np.percentile(c[finite], [clip_percentiles, 100-clip_percentiles])
                clipped_curvatures.append(np.clip(c, vmin, vmax))
        else:
            clipped_curvatures = all_curvatures


        curvatures = {
            "k1": clipped_curvatures[0],
            "k2": clipped_curvatures[1],
            "mean": clipped_curvatures[2],
            "gaussian_prod": clipped_curvatures[3],
            "gaussian_igl": clipped_curvatures[4],
            "pd1": np.asarray(pd1),
            "pd2": np.asarray(pd2),
        }

        return

        return curvatures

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

    def plot_single_curvature(self, curvature_type, ax=None, save=False, curvature_range=None):

        if ax is None:
            fig, ax = plt.subplots(1, 1, subplot_kw={"projection": "3d"})
        else:
            fig = ax.get_figure()

        mesh = self.mesh

        V = np.array(mesh.vertices)
        F = np.array(mesh.faces)
        curvatures = self.compute_curvatures()
        c = curvatures[curvature_type]

        # Determine color range
        if curvature_range is not None:
            vmin, vmax = curvature_range
        else:
            vmin = np.nanmin(c)
            vmax = np.nanmax(c)

        # Avoid divide-by-zero if all values are identical
        denom = vmax - vmin
        if np.isclose(denom, 0):
            norm = np.zeros_like(c, dtype=float)
        else:
            norm = (c - vmin) / denom

        norm = np.clip(norm, 0.0, 1.0)
        colors = plt.cm.magma(norm)

        # Build Poly3DCollection with vertex colors
        face_colors = np.mean(colors[F], axis=1)
        mesh = Poly3DCollection(
            V[F],
            facecolors=face_colors,
            linewidths=0.0,
            edgecolors="none",
        )


        ax.add_collection3d(mesh)

        ax.set_xlim(V[:, 0].min(), V[:, 0].max())
        ax.set_ylim(V[:, 1].min(), V[:, 1].max())
        ax.set_zlim(V[:, 2].min(), V[:, 2].max())
        # ax.axis("off")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.xaxis.pane.set_visible(False)
        ax.yaxis.pane.set_visible(False)
        ax.zaxis.pane.set_visible(False)
        ax.grid(False)
        ax.xaxis.line.set_color((0, 0, 0, 0))
        ax.yaxis.line.set_color((0, 0, 0, 0))
        ax.zaxis.line.set_color((0, 0, 0, 0))

        # Colorbar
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

    def plot_curvature_interactive(
        self,
        curvature_type,
        radius_min: int =2,
        radius_max: int =10,
        step_size: int =1,
        width: int =700,
        height: int =650,
        colorscale='Viridis',
        robust_percentile=(5.0, 95.0),
        title=None,
        scale_curvature =1,
        clip_percentiles=3
    ):
        from preprocess.curvature import plot_mesh_curvature_vs_principal_radius_interactive

        if title is None:
            title = f'{self.file_name}: curvature vs principal radius'
        return plot_mesh_curvature_vs_principal_radius_interactive(
            mesh=self.mesh,
            curvature_type=curvature_type,
            radius_min=radius_min,
            radius_max=radius_max,
            step_size=step_size,
            width=width,
            height=height,
            colorscale=colorscale,
            robust_percentile=robust_percentile,
            title=title,
            scale_curvature =scale_curvature,
            clip_percentiles=clip_percentiles
        )



class TRBC(TBioData):

    def __init__(self, file_name, data_dir, save_dir, principal_radius=None):

        super().__init__(file_name, data_dir, save_dir, principal_radius)
        self.compute_curvatures()
        self.points = self.mesh.vertices
        self.file_num = self.file_name.split('.')[0]

class TDS(TBioData):
    def __init__(self, file_name, data_dir, save_dir, principal_radius=None):
        super().__init__(file_name, data_dir, save_dir, principal_radius)

        raise LRtoImplement('Here should be any other information needed to load the DS')


    def view_mesh(self, curvature_type='k1'):

        raise LRtoImplement('Here could be a function to view an interactive mesh of the DS')




    






















