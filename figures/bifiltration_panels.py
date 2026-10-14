"""Compact orthographic views of actual simplices in a mesh bifiltration."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb

from constants.bifiltration_types import SimplicialBifiltration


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
