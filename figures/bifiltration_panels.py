"""Compact orthographic views of actual simplices in a mesh bifiltration."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import Normalize, to_rgb
from matplotlib.figure import Figure
from matplotlib.patches import FancyArrowPatch

from constants.bifiltration_types import SimplicialBifiltration
from tda.bifiltration_slices import bifiltration_masks


@dataclass(frozen=True)
class BifiltrationMeshStyle:
    """Display only: widths in points, vertex area in points squared.

    Zero edge width hides edges; zero vertex size hides every point, including
    isolated vertices. Lighting is specified in camera coordinates.
    ``interior_color`` (None disables it) marks faces seen from inside the mesh,
    i.e. through gaps in the slice; it assumes outward-oriented faces. Interior
    faces are near-flat lit, with no highlight, to read as matte.
    """

    edge_width: float = 0.12
    edge_color: str = "#58252b"
    vertex_size: float = 0.0
    vertex_color: str = "#421c22"
    ambient: float = 0.58
    diffuse: float = 0.42
    light_direction: tuple[float, float, float] = (-0.3, 0.4, 0.8660254)
    interior_color: str | None = None
    interior_edge_color: str | None = None
    interior_ambient: float = 0.85
    interior_diffuse: float = 0.15

    def __post_init__(self) -> None:
        for name in ("edge_width", "vertex_size", "ambient", "diffuse",
                     "interior_ambient", "interior_diffuse"):
            value = getattr(self, name)
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative.")
        light = np.asarray(self.light_direction)
        if light.shape != (3,) or not np.isfinite(light).all() or np.linalg.norm(light) == 0:
            raise ValueError("light_direction must contain three finite values with nonzero length.")


def _visible_vertices(points: np.ndarray, triangles: np.ndarray) -> np.ndarray:
    """Hide points behind selected triangles; larger camera depth is nearer.

    Spatial bins limit barycentric depth tests to nearby projected triangles.
    The ghost surface is deliberately excluded from these occlusion tests.
    """
    visible = np.ones(len(points), dtype=bool)
    if not len(triangles) or not len(points):
        return visible
    lower = triangles[:, :, :2].min(axis=(0, 1))
    span = np.maximum(np.ptp(triangles[:, :, :2], axis=(0, 1)), 1e-15)
    bins: dict[tuple[int, int], list[int]] = {}
    lo = np.clip(((triangles[:, :, :2].min(axis=1) - lower) / span * 31).astype(int), 0, 31)
    hi = np.clip(((triangles[:, :, :2].max(axis=1) - lower) / span * 31).astype(int), 0, 31)
    for index, (start, end) in enumerate(zip(lo, hi)):
        for x in range(start[0], end[0] + 1):
            for y in range(start[1], end[1] + 1):
                bins.setdefault((x, y), []).append(index)
    tolerance = 1e-8 * max(float(np.ptp(triangles[:, :, 2])), 1.0)
    for index, point in enumerate(points):
        cell = tuple(np.clip(((point[:2] - lower) / span * 31).astype(int), 0, 31))
        candidates = bins.get(cell)
        if not candidates:
            continue
        a, b, c = triangles[candidates].transpose(1, 0, 2)
        denominator = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
        valid = np.abs(denominator) > 1e-15
        denominator = np.where(valid, denominator, 1.0)
        first = ((b[:, 1] - c[:, 1]) * (point[0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (point[1] - c[:, 1])) / denominator
        second = ((c[:, 1] - a[:, 1]) * (point[0] - c[:, 0]) + (a[:, 0] - c[:, 0]) * (point[1] - c[:, 1])) / denominator
        third = 1 - first - second
        inside = valid & (first >= -1e-9) & (second >= -1e-9) & (third >= -1e-9)
        depth = first * a[:, 2] + second * b[:, 2] + third * c[:, 2]
        visible[index] = not np.any(inside & (depth > point[2] + tolerance))
    return visible


def project_vertices(
    vertices: np.ndarray, view: tuple[float, float, float],
) -> np.ndarray:
    """Return camera (horizontal, vertical, depth) coordinates; angles are degrees.

    ``view`` is elevation, azimuth, and in-plane roll. This rigid display transform
    never changes mesh distances or the coordinates used to compute filtrations.
    """
    elevation, azimuth, roll = np.deg2rad(view)
    right = np.array([-np.sin(azimuth), np.cos(azimuth), 0.0])
    up = np.array([-np.sin(elevation) * np.cos(azimuth),
                   -np.sin(elevation) * np.sin(azimuth), np.cos(elevation)])
    toward = np.cross(right, up)
    basis = np.column_stack((np.cos(roll) * right + np.sin(roll) * up,
                             -np.sin(roll) * right + np.cos(roll) * up, toward))
    vertices = np.asarray(vertices, dtype=float)
    return (vertices - vertices.mean(axis=0)) @ basis


def plot_projected_bifiltration_slice(
    ax: Axes,
    bifiltration: SimplicialBifiltration,
    masks: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    color: str,
    view: tuple[float, float, float],
    smooth_lighting: bool = False,
    style: BifiltrationMeshStyle = BifiltrationMeshStyle(),
) -> None:
    """Draw faceted faces, triangle edges, and optional vertices over a ghost mesh.

    All panels using one mesh/view have identical limits. The full mesh is faint
    context only; it does not occlude selected simplices. Selected faces are
    depth-sorted and lit in camera coordinates. Geometry is rasterized on PDF
    export, retaining vector text and axes in the surrounding figure.
    Optional smooth lighting uses full-mesh vertex normals for shading only;
    the geometry and selected simplices are unchanged.
    """
    vertices = project_vertices(bifiltration.V, view)
    faces = np.asarray(bifiltration.T)
    edges = np.asarray(bifiltration.E)
    vertex_mask, edge_mask, face_mask = masks
    vertex_normals = None
    if smooth_lighting:
        xyz = vertices[faces]
        face_normals = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
        vertex_normals = np.zeros_like(vertices)
        for corner in range(3):
            np.add.at(vertex_normals, faces[:, corner], face_normals)
        vertex_normals /= np.maximum(np.linalg.norm(vertex_normals, axis=1, keepdims=True), 1e-15)

    def surface(triangles: np.ndarray, rgb: str, ghost: bool = False) -> None:
        if not len(triangles):
            return
        xyz = vertices[triangles]
        interior = np.zeros(len(triangles), dtype=bool)
        if not ghost and style.interior_color is not None:
            # Outward faces pointing away from the camera (larger depth is nearer)
            # show their inner side. Drop those hidden behind selected outer faces
            # so depth-sorting errors cannot expose them.
            interior = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])[:, 2] < 0
            keep = ~interior
            keep[interior] = _visible_vertices(xyz[interior].mean(axis=1), xyz[~interior])
            triangles, xyz, interior = triangles[keep], xyz[keep], interior[keep]
        normals = (vertex_normals[triangles].mean(axis=1) if smooth_lighting else
                   np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]))
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
        light = np.asarray(style.light_direction, dtype=float)
        light = light / np.linalg.norm(light)
        # Two-sided lighting also makes the rear side of an open patch readable.
        intensity = np.clip(style.ambient + style.diffuse * np.abs(normals @ light), 0, 1)
        colors = np.asarray(to_rgb(rgb))[None, :] * intensity[:, None]
        if smooth_lighting:
            normals *= np.where(normals[:, 2:] < 0, -1.0, 1.0)
            intensity = np.clip(style.ambient + style.diffuse * np.maximum(normals @ light, 0), 0, 1)
            half_vector = light + np.array([0.0, 0.0, 1.0])
            half_vector /= np.linalg.norm(half_vector)
            highlight = 0.16 * np.maximum(normals @ half_vector, 0) ** 24
            colors = np.asarray(to_rgb(rgb))[None, :] * intensity[:, None]
            colors = colors * (1 - highlight[:, None]) + highlight[:, None]
        edge_colors = np.tile(to_rgb(style.edge_color), (len(triangles), 1))
        if np.any(interior):
            camera_normals = normals[interior] * np.where(normals[interior, 2:] < 0, -1.0, 1.0)
            interior_intensity = np.clip(
                style.interior_ambient + style.interior_diffuse * np.maximum(camera_normals @ light, 0), 0, 1)
            colors[interior] = np.asarray(to_rgb(style.interior_color))[None, :] * interior_intensity[:, None]
            edge_colors[interior] = to_rgb(style.interior_edge_color or style.edge_color)
        if ghost:
            colors = 0.82 + 0.18 * colors
        order = np.argsort(xyz[:, :, 2].mean(axis=1), kind="stable")
        ax.add_collection(PolyCollection(
            xyz[order, :, :2], facecolors=colors[order],
            edgecolors=edge_colors[order] if not ghost and style.edge_width > 0 else "none",
            linewidths=style.edge_width if not ghost else 0,
            antialiaseds=True, rasterized=True, zorder=0 if ghost else 1,
        ))

    surface(faces, "#a1adb6", ghost=True)
    surface(faces[face_mask], color)

    # Triangle outlines are depth-sorted with their faces, so rear outlines
    # cannot show through the front surface. Draw remaining edges separately.
    face_edges = faces[face_mask][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    n = len(vertices)
    face_keys = np.sort(face_edges, axis=1)
    edge_keys = np.sort(edges, axis=1)
    in_face = np.isin(edge_keys[:, 0] * n + edge_keys[:, 1],
                      face_keys[:, 0] * n + face_keys[:, 1])
    residual_edges = edges[edge_mask & ~in_face]
    if len(residual_edges) and style.edge_width > 0:
        ax.add_collection(LineCollection(vertices[residual_edges, :2],
                          colors=style.edge_color, linewidths=style.edge_width, rasterized=True, zorder=2))
    if style.vertex_size > 0 and np.any(vertex_mask):
        points = vertices[vertex_mask]
        points = points[_visible_vertices(points, vertices[faces[face_mask]])]
        ax.scatter(*points[:, :2].T, s=style.vertex_size, c=style.vertex_color,
                   linewidths=0, rasterized=True, zorder=3)

    lower, upper = vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0)
    padding = 0.035 * max(upper - lower)
    ax.set_xlim(lower[0] - padding, upper[0] + padding)
    ax.set_ylim(lower[1] - padding, upper[1] + padding)
    ax.set_aspect("equal")
    ax.set_axis_off()


# Shared publication appearance of bifiltration slices (main-text pipeline and SI pages).
BIFILTRATION_COLOR = "#527b9b"
BIFILTRATION_STYLE = BifiltrationMeshStyle(
    edge_width=.035, edge_color="#23435a", vertex_size=.22,
    vertex_color="#173a5e", ambient=.68, diffuse=.32,
    # Inner sides seen through gaps in a slice: a pale, matte tint of the same blue.
    interior_color="#b7cde0", interior_edge_color="#7d99b0",
)
GRID_ARROW_COLOR = "#707070"


def horizontal_view(vertices: np.ndarray) -> tuple[float, float, float]:
    """Rigid camera only: put the first PCA direction along the horizontal axis."""
    _, _, basis = np.linalg.svd(vertices - vertices.mean(axis=0), full_matrices=False)
    toward = np.cross(basis[0], basis[1])
    if toward[2] < 0:
        toward = -toward
    elev = float(np.degrees(np.arcsin(np.clip(toward[2], -1, 1))))
    azim = float(np.degrees(np.arctan2(toward[1], toward[0])))
    projected = project_vertices(vertices, (elev, azim, 0))
    horizontal = (vertices - vertices.mean(axis=0)) @ basis[0]
    direction = horizontal @ projected[:, :2]
    roll = float(np.degrees(np.arctan2(direction[1], direction[0])))
    return elev, azim, roll


def plot_curvature_mesh(
    ax: Axes, vertices: np.ndarray, faces: np.ndarray, values: np.ndarray,
    view: tuple[float, float, float], color_range: tuple[float, float],
) -> ScalarMappable:
    """Depth-sorted mesh coloured by per-vertex curvature in reversed inferno.

    ``color_range`` is display only: colours saturate outside it while the
    curvature values used for computation are unchanged.
    """
    projected = project_vertices(np.asarray(vertices), view)
    faces = np.asarray(faces)
    triangles = projected[faces]
    norm = Normalize(*color_range, clip=True)
    cmap = plt.get_cmap("inferno_r")
    colors = cmap(norm(np.asarray(values)))[faces].mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    colors[:, :3] *= (.68 + .32 * np.abs(normals @ np.array([-.3, .4, .866])))[:, None]
    order = np.argsort(triangles[:, :, 2].mean(axis=1), kind="stable")
    ax.add_collection(PolyCollection(triangles[order, :, :2], facecolors=colors[order],
                                     edgecolors="none", rasterized=True))
    lo, hi = projected[:, :2].min(axis=0), projected[:, :2].max(axis=0)
    margin = .03 * (hi - lo)
    ax.set(xlim=(lo[0] - margin[0], hi[0] + margin[0]), ylim=(lo[1] - margin[1], hi[1] + margin[1]), aspect="equal")
    ax.axis("off")
    return ScalarMappable(norm=norm, cmap=cmap)


def isolated_vertex_masks(
    bifiltration: SimplicialBifiltration, masks: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Display masks: keep only vertices not already drawn as part of an edge or face."""
    covered = np.zeros(len(masks[0]), dtype=bool)
    covered[bifiltration.T[masks[2]].ravel()] = True
    covered[bifiltration.E[masks[1]].ravel()] = True
    return masks[0] & ~covered, masks[1], masks[2]


def plot_slice_grid(
    fig: Figure, bifiltration: SimplicialBifiltration, *,
    rect: tuple[float, float, float, float], radii: tuple[float, ...],
    curvatures: tuple[float, ...], view: tuple[float, float, float],
    style: BifiltrationMeshStyle = BIFILTRATION_STYLE, arrow_width: float = .7,
    tick_fontsize: float = 6.0, label_fontsize: float = 7.0,
    tick_offset: float = .035, xlabel_offset: float = .14, ylabel_offset: float = .22,
    tick_format: str = "{:g}", curvature_labels: list[str] | None = None,
    curvature_axis_label: str = "Curvature $c$",
) -> tuple[list[dict], list[list[Axes]]]:
    """Grid of slices G_{r,c} laid out like a plot axis; ``rect`` is (left, bottom, width, height) inches.

    ``radii`` run left to right and natural ``curvatures`` bottom to top; the
    internal superlevel coordinate is ``-c``. Arrows along the left and bottom
    edges point in the directions that grow the subcomplex. ``curvature_labels``
    replaces the formatted curvature values, bottom to top. Records keep the
    full simplex masks' counts; axes are returned as ``axes[row][col]``.
    """
    size = fig.get_size_inches()
    left, bottom, width, height = rect
    cell_w, cell_h = width / len(radii), height / len(curvatures)

    def text(x: float, y: float, label: str, **kwargs) -> None:
        fig.text(x / size[0], y / size[1], label, **kwargs)

    records, axes = [], []
    for row, curvature in enumerate(curvatures):
        y = bottom + row * cell_h
        label = curvature_labels[row] if curvature_labels else tick_format.format(curvature)
        text(left - tick_offset, y + cell_h / 2, label, ha="right", va="center", fontsize=tick_fontsize)
        axes.append([])
        for col, radius in enumerate(radii):
            ax = fig.add_axes(((left + col * cell_w) / size[0], y / size[1], cell_w / size[0], cell_h / size[1]))
            masks = bifiltration_masks(bifiltration, -curvature, radius)
            plot_projected_bifiltration_slice(
                ax, bifiltration, isolated_vertex_masks(bifiltration, masks), color=BIFILTRATION_COLOR,
                view=view, smooth_lighting=True, style=style,
            )
            axes[-1].append(ax)
            records.append({"r": radius, "c": curvature, "simplex_counts": [int(m.sum()) for m in masks]})
            if row == 0:
                text(left + (col + .5) * cell_w, bottom - tick_offset, tick_format.format(radius),
                     ha="center", va="top", fontsize=tick_fontsize)
    # Each shaft starts half a line width before the shared origin, closing the corner;
    # butt caps keep the shaft ends inside the arrowheads.
    origin = (left - .015, bottom - .015)
    pad = arrow_width / 72 / 2
    for start, end in (((origin[0] - pad, origin[1]), (left + width, origin[1])),
                       ((origin[0], origin[1] - pad), (origin[0], bottom + height))):
        fig.add_artist(FancyArrowPatch(
            np.divide(start, size), np.divide(end, size), transform=fig.transFigure,
            arrowstyle="-|>", mutation_scale=7, linewidth=arrow_width, color=GRID_ARROW_COLOR,
            shrinkA=0, shrinkB=0, capstyle="butt",
        ))
    text(left + width / 2, bottom - xlabel_offset, "Radius $r$", ha="center", va="top", fontsize=label_fontsize)
    text(left - ylabel_offset, bottom + height / 2, curvature_axis_label,
         rotation=90, ha="center", va="center", fontsize=label_fontsize)
    return records, axes
