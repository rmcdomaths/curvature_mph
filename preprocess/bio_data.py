import matplotlib.pyplot as plt
import trimesh
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import pandas as pd
from typing import Literal
from pathlib import Path
from constants.functions import curvature_axis_symbol



class TBioData(object):

    def __init__(self, file_num, obj_file, save_dir, principal_radius, load_obj=True, clip_curvature_percentiles = 0):
        self.file_num = file_num
        self.save_dir = save_dir
        self.clip_curvature_percentiles = clip_curvature_percentiles
        self.obj_file = obj_file
        self.mesh = None
        self.points = None
        self.curvatures = None
        self.principal_radius = principal_radius

        if load_obj:
            self.mesh = trimesh.load_mesh(self.obj_file)
            self.points = self.mesh.vertices
            self.orient_mesh()

    def compute_curvatures(self):
        if self.mesh is None:
            raise RuntimeError(
                "Cannot compute curvatures because no mesh is loaded. "
                "Load mesh with load_obj=True."
            )

        from preprocess.curvature import compute_mesh_curvatures

        curvatures = compute_mesh_curvatures(self.mesh, clip_percentiles=self.clip_curvature_percentiles, principal_radius=self.principal_radius)
        self.curvatures = curvatures
        return curvatures

    def _mesh_signed_volume(self):
        '''
        Signed volume of the mesh via the divergence theorem, computed purely
        from face winding order (no normal computation needed). Positive for a
        closed mesh wound so its faces' normals point outward - the convention
        igl.principal_curvature assumes when signing k1/k2 - negative if every
        face is wound the other way round.
        '''
        V = np.asarray(self.mesh.vertices, dtype=float)
        F = np.asarray(self.mesh.faces, dtype=int)
        v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        return np.sum(np.einsum('ij,ij->i', v0, np.cross(v1, v2))) / 6.0

    def orient_mesh(self):
        '''
        Different datasets can hand us meshes wound with inward-facing normals,
        which flips the sign of the principal/mean curvature relative to the
        outward-normal convention this codebase assumes elsewhere. Call this
        before compute_curvatures() (not after) so the expensive curvature
        computation only ever runs once: detects inward winding from the mesh's
        signed volume and flips it via mesh.invert() if necessary. Idempotent -
        a second call finds the (already-correct) mesh has positive signed
        volume and does nothing.
        '''
        if self._mesh_signed_volume() < 0:
            self.mesh.invert()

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
            fig.savefig(f"{self.save_dir}/{self.file_num}_mesh.png")

        return fig, ax

    def plot_pointcloud(self, ax=None, save=False, curvature=None, cmap='inferno_r', downsample=None, random_seed=0, point_size=2, flip_curvature=False):

        if ax is None:
            fig = plt.figure()
            ax = fig.add_subplot(111, projection='3d')
        else:
            fig = ax.get_figure()

        points = self.mesh.vertices

        if curvature is not None:
            curvatures = self.compute_curvatures()
            c = curvatures[curvature]
            if flip_curvature:
                c = -c
            color_kwargs = dict(c=c, cmap=cmap)
        else:
            color_kwargs = {}

        if downsample is not None:
            n_points = len(points)
            n_sample = int(n_points * downsample)
            rng = np.random.default_rng(random_seed)
            idx = rng.choice(n_points, size=n_sample, replace=False)
            points = points[idx]
            if curvature is not None:
                color_kwargs['c'] = color_kwargs['c'][idx]

        ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=point_size, **color_kwargs)

        if save:
            fig.savefig(f"{self.save_dir}/{self.file_num}_pointcloud.png")

        return fig, ax

    def plot_single_curvature(self, curvature_type, ax=None, save=False, curvature_range=None, curvature_scale=1.0, flip_vertical=False, show_colorbar=True, cax=None):

        if ax is None:
            fig, ax = plt.subplots(1, 1, subplot_kw={"projection": "3d"})
        else:
            fig = ax.get_figure()

        mesh = self.mesh

        V = np.array(mesh.vertices)
        if flip_vertical:
            # Meshes have no canonical "up" -- mirror the z-axis for individual files
            # whose default orientation hides the interesting side.
            V = V.copy()
            V[:, 2] = -V[:, 2]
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
        colors = plt.cm.magma_r(norm)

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

        # Colorbar -- ticks are shown in "scaled" units (curvature_scale, e.g. the same
        # scale_curvature factor used for the persistence-landscape curvature axis) so
        # they're comparable to that axis; the mesh face colors above are unaffected,
        # since they're computed from the unscaled vmin/vmax/norm.
        mappable = plt.cm.ScalarMappable(cmap="magma_r")
        mappable.set_array(c * curvature_scale)
        mappable.set_clim(vmin * curvature_scale, vmax * curvature_scale)
        # If the caller hands in a dedicated cax, draw into that instead of letting
        # fig.colorbar steal space from `ax` -- for a 3D axes, that auto-shrink doesn't
        # just trim one edge, it recomputes the whole box_aspect-constrained box and can
        # visibly shift the mesh off-centre, even when the resulting colorbar is hidden
        # right after. A pre-allocated cax is always the same size, so `ax` never moves
        # regardless of whether its colorbar ends up shown.
        if cax is not None:
            cbar = fig.colorbar(mappable, cax=cax)
        else:
            cbar = fig.colorbar(mappable, ax=ax, shrink=0.6, fraction=0.04, pad=0.02)
        if show_colorbar:
            cbar.set_label(curvature_axis_symbol(curvature_type), fontsize=17)
            cbar.ax.tick_params(labelsize=13)
        else:
            cbar.ax.set_visible(False)

        if save:
            fig.savefig(f"{self.save_dir}/{self.file_num}_curvature-{curvature_type}.png", bbox_inches='tight')

    def plot_all_curvatures(self, save=False, axes=None):

        # Scalar curvatures only; pd1/pd2 are principal-direction vectors.
        titles = [name for name, values in self.compute_curvatures().items() if np.ndim(values) == 1]

        if axes is None:
            fig, axes = plt.subplots(1, len(titles), figsize=(20, 4),
                                     subplot_kw={"projection": "3d"})
        else:
            fig = axes[0].get_figure()

        for ax, title in zip(axes, titles):
            self.plot_single_curvature(title, ax=ax)

        fig.suptitle(f'{Path(self.obj_file).parent.name}_{self.file_num}')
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
        update_color_range: bool = False,
        title=None,
        scale_curvature =1,
        clip_percentiles=3,
    ):
        from plot.plot_curvature import plot_mesh_curvature_vs_principal_radius_interactive

        if title is None:
            title = f'{self.file_num}: curvature vs principal radius'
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
            update_color_range=update_color_range,
            title=title,
            scale_curvature =scale_curvature,
            clip_percentiles=clip_percentiles,
        )

    def plot_curvature_plotly(
        self,
        curvature_type,
        width: int = 700,
        height: int = 650,
        colorscale='Viridis',
        robust_percentile=(5.0, 95.0),
        curvature_range=None,
        show_axes=False,
        show_colorbar=False,
        title=None,
    ):
        from plot.plot_curvature import plot_mesh_curvature_interactive

        if title is None:
            title = f'{self.file_num}'

        return plot_mesh_curvature_interactive(
            mesh=self.mesh,
            curvature_values=self.curvatures[curvature_type],
            curvature_type=curvature_type,
            width=width,
            height=height,
            colorscale=colorscale,
            robust_percentile=robust_percentile,
            curvature_range=curvature_range,
            show_axes=show_axes,
            show_colorbar=show_colorbar,
            title=title,
        )

class TRBC(TBioData):

    def __init__(self, file_num, data_dir, save_dir, principal_radius=8, load_obj=True, clip_curvature_percentiles = 3):
        self.file_num = file_num

        self.data_dir = data_dir
        obj_file = data_dir / f'{file_num}.obj'

        super().__init__(file_num=file_num, obj_file=obj_file, save_dir=save_dir, principal_radius=principal_radius, load_obj=load_obj, clip_curvature_percentiles=clip_curvature_percentiles)

        if load_obj:
            self.compute_curvatures()
            self.orient_mesh()


class TDS(TBioData):
    def __init__(self, 
                 file_num, 
                 data_dir, 
                 save_dir, 
                 mesh_type: Literal["original", "smooth", "smooth_resized", "flat"] = "smooth_resized",
                 principal_radius=None,
                 load_obj=True,
                 load_spine_counts: bool = True,
                 exclude_flagged_spine_annotations: bool = True):

        self.data_dir = data_dir

        if mesh_type == "smooth_resized":
            obj_file = data_dir / f"neuropil_recon_1_resized/{file_num}/data_org/{file_num}.obj"
            if principal_radius is None:
                principal_radius = 5
        elif mesh_type == "smooth":
            obj_file = data_dir / f"neuropil_recon_1/{file_num}/data_smooth/{file_num}.obj"
            if principal_radius is None:
                principal_radius = 15
        elif mesh_type == "original":
            obj_file = data_dir / f"neuropil_recon_1/{file_num}/data_org/{file_num}.obj"
            if principal_radius is None:
                principal_radius = 15
        elif mesh_type == "flat":
            # For data not (yet) organised into the neuropil_recon_1(_resized) layout above
            obj_file = data_dir / f"{file_num}.obj"
            if principal_radius is None:
                raise ValueError(f"principal_radius = None is not allowed for mesh_type={"flat"}")
        else: raise ValueError(f"mesh type {mesh_type} unknow, use option from {["original", "smooth", "smooth_resized", "flat"]}")

        super().__init__(file_num=file_num, obj_file=obj_file, save_dir=save_dir, principal_radius=principal_radius, clip_curvature_percentiles=0, load_obj=load_obj)

        if load_obj:
            self.compute_curvatures() 

        if load_spine_counts:
            self.read_spine_counts(exclude_flagged_spine_annotations=exclude_flagged_spine_annotations)

    def read_spine_counts(self,exclude_flagged_spine_annotations):
        spine_counts = []
        for i in [1, 2, 3, 4]:
            path = Path(self.data_dir) /  f"spine_head_analysis.trial_{i}.csv"
            df = pd.read_csv(path)

            # Extract object IDs
            obj_ids = df['sy'].str[:4]

            if exclude_flagged_spine_annotations:
                # Count measurements where exclude == False
                counts = df.loc[df['exclude'] == False].groupby(obj_ids).size()
            else:
                counts = df.groupby(obj_ids).size()
            # Append count for this object ID (0 if missing)
            spine_counts.append(int(counts.get(self.file_num, 0)))
        
        self.spine_counts = spine_counts






    













