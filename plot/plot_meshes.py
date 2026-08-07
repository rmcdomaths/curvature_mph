from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import trimesh
from matplotlib import cm, colors
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def set_3d_axes_equal(ax, vertices) -> None:
    """Set equal x/y/z scale for a 3D axis containing mesh vertices."""
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (n, 3).")
    if len(vertices) == 0:
        raise ValueError("vertices must contain at least one point.")

    mins = np.nanmin(vertices, axis=0)
    maxs = np.nanmax(vertices, axis=0)
    centers = (mins + maxs) / 2.0
    radius = float(np.nanmax(maxs - mins) / 2.0)
    if not np.isfinite(radius):
        raise ValueError("vertices must contain finite coordinates.")
    if np.isclose(radius, 0.0):
        raise ValueError("vertices must span a nonzero 3D range.")

    ax.set_xlim(centers[0] - radius, centers[0] + radius)
    ax.set_ylim(centers[1] - radius, centers[1] + radius)
    ax.set_zlim(centers[2] - radius, centers[2] + radius)


def style_3d_mesh_axis(ax, show_axes: bool = False) -> None:
    """Apply clean 3D axis styling suitable for mesh panels."""
    if not show_axes:
        ax.set_axis_off()
        return

    ax.grid(False)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_zlabel("z")
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_visible(False)
        axis.line.set_color((0, 0, 0, 0))


def plot_mesh_surface(
    mesh: trimesh.Trimesh,
    ax=None,
    color="0.75",
    alpha: float = 1.0,
    view=None,
    add_lighting: bool = False,
    show_axes: bool = False,
    linewidth: float = 0.0,
    edgecolor="none",
    light_direction=None,
    ambient: float = 0.55,
    diffuse: float = 0.45,
):
    """
    Plot a triangular mesh surface on a Matplotlib 3D axis.

    Returns
    -------
    fig, ax, collection
    """
    vertices, faces = _mesh_arrays(mesh)
    fig, ax = _get_3d_axis(ax)

    facecolor = np.asarray(colors.to_rgba(color, alpha=alpha), dtype=float)
    facecolors = np.tile(facecolor, (faces.shape[0], 1))
    if add_lighting:
        facecolors = _shade_facecolors(
            vertices,
            faces,
            facecolors,
            light_direction=light_direction,
            ambient=ambient,
            diffuse=diffuse,
        )

    collection = Poly3DCollection(
        vertices[faces],
        facecolors=facecolors,
        edgecolors=edgecolor,
        linewidths=linewidth,
        alpha=alpha,
    )
    ax.add_collection3d(collection)
    set_3d_axes_equal(ax, vertices)
    _apply_view(ax, view)
    style_3d_mesh_axis(ax, show_axes=show_axes)
    return fig, ax, collection


def plot_mesh_vertex_values(
    mesh: trimesh.Trimesh,
    values,
    ax=None,
    cmap: str = "magma",
    value_range=None,
    colorbar: bool = True,
    colorbar_label: str | None = None,
    colorbar_pad: float = 0.02,
    view=None,
    show_axes: bool = False,
    linewidth: float = 0.0,
    edgecolor="none",
):
    """
    Plot a triangular mesh colored by scalar values defined at vertices.

    Returns
    -------
    fig, ax, collection, cbar
    """
    vertices, faces = _mesh_arrays(mesh)
    values = np.asarray(values, dtype=float)
    if values.shape[0] != vertices.shape[0]:
        raise ValueError(
            "values must contain one scalar per mesh vertex; "
            f"got {values.shape[0]} values for {vertices.shape[0]} vertices."
        )

    fig, ax = _get_3d_axis(ax)
    vmin, vmax = _value_limits(values, value_range)
    norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    colormap = plt.get_cmap(cmap)
    vertex_colors = colormap(norm(values))
    facecolors = np.nanmean(vertex_colors[faces], axis=1)

    collection = Poly3DCollection(
        vertices[faces],
        facecolors=facecolors,
        edgecolors=edgecolor,
        linewidths=linewidth,
    )
    ax.add_collection3d(collection)
    set_3d_axes_equal(ax, vertices)
    _apply_view(ax, view)
    style_3d_mesh_axis(ax, show_axes=show_axes)

    cbar = None
    if colorbar:
        mappable = cm.ScalarMappable(norm=norm, cmap=colormap)
        mappable.set_array(values[np.isfinite(values)])
        cbar = fig.colorbar(
            mappable,
            ax=ax,
            fraction=0.045,
            pad=colorbar_pad,
            shrink=0.72,
        )
        if colorbar_label is not None:
            cbar.set_label(colorbar_label)

    return fig, ax, collection, cbar


def _mesh_arrays(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray]:
    vertices = np.asarray(mesh.vertices, dtype=float)
    faces = np.asarray(mesh.faces, dtype=int)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("mesh.vertices must have shape (n, 3).")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("mesh.faces must have shape (m, 3).")
    if len(vertices) == 0:
        raise ValueError("mesh must contain at least one vertex.")
    if len(faces) == 0:
        raise ValueError("mesh must contain at least one triangular face.")
    return vertices, faces


def _get_3d_axis(ax):
    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.get_figure()
        if getattr(ax, "name", None) != "3d":
            raise ValueError("ax must be a Matplotlib 3D axis.")
    return fig, ax


def _apply_view(ax, view) -> None:
    if view is None:
        return
    if len(view) != 2:
        raise ValueError("view must be a two-value sequence: (elev, azim).")
    ax.view_init(elev=float(view[0]), azim=float(view[1]))


def _value_limits(values, value_range) -> tuple[float, float]:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if value_range is None:
        if finite.size == 0:
            raise ValueError("values must contain at least one finite value.")
        vmin = float(np.nanmin(finite))
        vmax = float(np.nanmax(finite))
    else:
        if len(value_range) != 2:
            raise ValueError("value_range must contain exactly two values.")
        vmin, vmax = float(value_range[0]), float(value_range[1])

    if not np.isfinite(vmin) or not np.isfinite(vmax) or not vmin < vmax:
        raise ValueError("value_range must contain finite values with min < max.")
    return vmin, vmax


def _shade_facecolors(
    vertices,
    faces,
    facecolors,
    light_direction=None,
    ambient: float = 0.55,
    diffuse: float = 0.45,
):
    triangles = vertices[faces]
    normals = np.cross(
        triangles[:, 1] - triangles[:, 0],
        triangles[:, 2] - triangles[:, 0],
    )
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 0
    normals[valid] = normals[valid] / lengths[valid, None]

    if light_direction is None:
        light_direction = [0.2, -0.4, 0.9]
    light = np.asarray(light_direction, dtype=float)
    if light.shape != (3,) or not np.all(np.isfinite(light)):
        raise ValueError("light_direction must contain three finite values.")
    light_norm = np.linalg.norm(light)
    if np.isclose(light_norm, 0.0):
        raise ValueError("light_direction must have nonzero length.")
    light = light / light_norm

    ambient = float(ambient)
    diffuse = float(diffuse)
    if (
        not np.isfinite(ambient)
        or not np.isfinite(diffuse)
        or ambient < 0.0
        or diffuse < 0.0
    ):
        raise ValueError("ambient and diffuse must be finite nonnegative values.")

    intensity = np.clip(normals @ light, 0.0, 1.0)
    shade = np.clip(ambient + diffuse * intensity, 0.0, 1.0)
    shaded = facecolors.copy()
    shaded[:, :3] *= shade[:, None]
    return shaded
