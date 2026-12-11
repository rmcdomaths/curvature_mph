from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
import numpy as np
import trimesh
from matplotlib import cm, colors
from mpl_toolkits.mplot3d import proj3d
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
    """Apply ``(elev, azim)`` or ``(elev, azim, roll)`` in degrees."""
    if view is None:
        return
    if len(view) not in (2, 3):
        raise ValueError(
            "view must be a sequence (elev, azim) or (elev, azim, roll)."
        )
    ax.view_init(*(float(angle) for angle in view))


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


def fit_3d_axis_to_vertices(
    ax: Axes,
    vertices: np.ndarray,
    *,
    initial_zoom: float,
    target_fraction: float,
    maximum_zoom: float,
    fit_region: Literal["axes", "figure"] = "axes",
) -> float:
    """Fit a fixed-view 3D mesh within its panel without distorting it.

    ``fit_region="figure"`` fits the mesh to the whole figure rather than the
    square 3D axes, for panels created with ``rectangular_3d_panel``.
    """
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError("vertices must have shape (n, 3) with n > 0.")
    if not np.all(np.isfinite(vertices)):
        raise ValueError("vertices must contain only finite coordinates.")

    initial_zoom = float(initial_zoom)
    target_fraction = float(target_fraction)
    maximum_zoom = float(maximum_zoom)
    if not np.isfinite(initial_zoom) or initial_zoom <= 0:
        raise ValueError("initial_zoom must be a positive finite value.")
    if not np.isfinite(target_fraction) or not 0 < target_fraction <= 1:
        raise ValueError("target_fraction must be in (0, 1].")
    if not np.isfinite(maximum_zoom) or maximum_zoom < initial_zoom:
        raise ValueError("maximum_zoom must be finite and at least initial_zoom.")

    figure = ax.get_figure()
    zoom = initial_zoom
    for _ in range(2):
        figure.canvas.draw()
        projected_x, projected_y, _ = proj3d.proj_transform(
            vertices[:, 0],
            vertices[:, 1],
            vertices[:, 2],
            ax.get_proj(),
        )
        projected_xy = ax.transData.transform(
            np.column_stack((projected_x, projected_y))
        )
        projected_span = np.ptp(projected_xy, axis=0)
        axis_bounds = (
            figure.bbox if fit_region == "figure" else ax.get_window_extent()
        )
        axis_span = np.asarray((axis_bounds.width, axis_bounds.height), dtype=float)
        if np.any(projected_span <= 0) or np.any(axis_span <= 0):
            raise ValueError(
                "The projected mesh and 3D panel must span two dimensions."
            )

        scale = float(np.min(target_fraction * axis_span / projected_span))
        fitted_zoom = min(maximum_zoom, zoom * scale)
        if np.isclose(fitted_zoom, zoom, rtol=1e-3, atol=1e-3):
            break
        try:
            ax.set_box_aspect((1, 1, 1), zoom=fitted_zoom)
        except TypeError:
            # Older Matplotlib versions retain the initial view.
            return initial_zoom
        zoom = fitted_zoom

    return float(zoom)


def rectangular_3d_panel(
    width_inches: float,
    height_inches: float,
) -> tuple[Figure, Axes]:
    """Create an off-screen figure for a rectangular, undistorted 3D panel.

    Matplotlib keeps 3D axes square. The returned 3D axes is a centred square
    whose side is the panel's longer dimension; the figure edges crop it to the
    requested rectangle. Render with ``render_figure_rgb``.
    """
    width_inches = float(width_inches)
    height_inches = float(height_inches)
    if not (width_inches > 0 and height_inches > 0):
        raise ValueError("Panel width and height must be positive.")
    side = max(width_inches, height_inches)
    figure = Figure(figsize=(width_inches, height_inches), facecolor="white")
    FigureCanvasAgg(figure)
    ax = figure.add_axes(
        (
            (width_inches - side) / 2 / width_inches,
            (height_inches - side) / 2 / height_inches,
            side / width_inches,
            side / height_inches,
        ),
        projection="3d",
    )
    return figure, ax


def center_projected_vertices(ax: Axes, vertices: np.ndarray) -> None:
    """Translate a 3D axes so the projected vertex bounding box is centred.

    Intended for ``rectangular_3d_panel`` figures: moving the axes within its
    figure changes neither the view nor the displayed scale.
    """
    vertices = np.asarray(vertices, dtype=float)
    figure = ax.get_figure()
    figure.canvas.draw()
    projected_x, projected_y, _ = proj3d.proj_transform(
        vertices[:, 0], vertices[:, 1], vertices[:, 2], ax.get_proj()
    )
    projected_xy = ax.transData.transform(np.column_stack((projected_x, projected_y)))
    projected_center = (projected_xy.min(axis=0) + projected_xy.max(axis=0)) / 2
    figure_center = np.asarray(
        ((figure.bbox.x0 + figure.bbox.x1) / 2, (figure.bbox.y0 + figure.bbox.y1) / 2)
    )
    shift = (figure_center - projected_center) / np.asarray(
        (figure.bbox.width, figure.bbox.height)
    )
    position = ax.get_position(original=True)
    ax.set_position(
        (position.x0 + shift[0], position.y0 + shift[1], position.width, position.height)
    )


def render_figure_rgb(figure: Figure, *, dpi: int) -> np.ndarray:
    """Render a figure to an opaque RGB array of shape (height, width, 3)."""
    dpi = int(dpi)
    if dpi < 1:
        raise ValueError("dpi must be a positive integer.")
    figure.set_dpi(dpi)
    canvas = FigureCanvasAgg(figure)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[..., :3].copy()


def projected_inches_per_unit(ax: Axes, vertices: np.ndarray) -> float:
    """Return displayed inches per mesh-coordinate unit at the mesh's box centre.

    The scale applies to lengths in the image plane at the depth of the
    vertex bounding-box centre, which is the centre of the axes view. Under a
    perspective projection, nearer geometry appears larger and farther geometry
    smaller. Call after the figure has been drawn with the final view and zoom.
    """
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) == 0:
        raise ValueError("vertices must have shape (n, 3) with n > 0.")
    lower = np.nanmin(vertices, axis=0)
    upper = np.nanmax(vertices, axis=0)
    centre = (lower + upper) / 2.0
    step = 1e-4 * float(np.max(upper - lower))
    samples = np.vstack((centre, centre + step * np.eye(3)))
    projected_x, projected_y, _ = proj3d.proj_transform(
        samples[:, 0], samples[:, 1], samples[:, 2], ax.get_proj()
    )
    display_xy = ax.transData.transform(np.column_stack((projected_x, projected_y)))
    jacobian = (display_xy[1:] - display_xy[0]).T / step
    image_plane_scales = np.linalg.svd(jacobian, compute_uv=False)
    if not np.isclose(image_plane_scales[0], image_plane_scales[1], rtol=1e-2):
        raise ValueError("The projected image-plane scale is not isotropic.")
    return float(image_plane_scales.mean() / ax.get_figure().dpi)


def replace_3d_panels_with_rasters(
    figure: Figure,
    mesh_axes: Sequence[Axes],
    *,
    dpi: int,
) -> list[Axes]:
    """Replace 3D axes with high-resolution images, retaining vector 2D panels."""
    dpi = int(dpi)
    if dpi < 1:
        raise ValueError("dpi must be a positive integer.")

    original_canvas = figure.canvas
    figure.set_dpi(dpi)
    raster_canvas = FigureCanvasAgg(figure)
    raster_canvas.draw()
    # The panels have an opaque white background. Store RGB rather than RGBA
    # so PDF readers do not need to interpret an unnecessary soft mask.
    rendered_figure = np.asarray(raster_canvas.buffer_rgba())[..., :3]
    canvas_height, canvas_width = rendered_figure.shape[:2]

    panel_images = []
    panel_positions = []
    for mesh_ax in mesh_axes:
        bounds = mesh_ax.get_window_extent()
        x0 = max(0, int(np.floor(bounds.x0)))
        x1 = min(canvas_width, int(np.ceil(bounds.x1)))
        y0 = max(0, canvas_height - int(np.ceil(bounds.y1)))
        y1 = min(canvas_height, canvas_height - int(np.floor(bounds.y0)))
        if x1 <= x0 or y1 <= y0:
            raise ValueError("A component-localization panel has an empty extent.")
        panel_images.append(rendered_figure[y0:y1, x0:x1].copy())
        panel_positions.append(mesh_ax.get_position().frozen())

    for mesh_ax in mesh_axes:
        mesh_ax.remove()

    raster_axes = []
    for panel_image, panel_position in zip(
        panel_images,
        panel_positions,
        strict=True,
    ):
        raster_ax = figure.add_axes(panel_position)
        raster_ax.imshow(panel_image, interpolation="nearest", aspect="auto")
        raster_ax.set_axis_off()
        raster_axes.append(raster_ax)

    figure.set_canvas(original_canvas)
    return raster_axes
