"""Compact orthographic views of actual simplices in a mesh bifiltration."""

from __future__ import annotations

import numpy as np
from matplotlib.axes import Axes
from matplotlib.collections import LineCollection, PolyCollection
from matplotlib.colors import to_rgb

from constants.bifiltration_types import SimplicialBifiltration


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
) -> None:
    """Draw selected faces, residual edges, and isolated vertices over a ghost mesh.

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
        normals = (vertex_normals[triangles].mean(axis=1) if smooth_lighting else
                   np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]))
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
        light = np.array([-0.3, 0.4, 0.8660254])
        # Two-sided lighting also makes the rear side of an open patch readable.
        intensity = 0.55 + 0.45 * np.abs(normals @ light)
        colors = np.asarray(to_rgb(rgb))[None, :] * intensity[:, None]
        if smooth_lighting:
            normals *= np.where(normals[:, 2:] < 0, -1.0, 1.0)
            light = np.array([-0.55, 0.45, 0.70])
            light /= np.linalg.norm(light)
            intensity = 0.30 + 0.70 * np.maximum(normals @ light, 0)
            half_vector = light + np.array([0.0, 0.0, 1.0])
            half_vector /= np.linalg.norm(half_vector)
            highlight = 0.16 * np.maximum(normals @ half_vector, 0) ** 24
            colors = np.asarray(to_rgb(rgb))[None, :] * intensity[:, None]
            colors = colors * (1 - highlight[:, None]) + highlight[:, None]
        if ghost:
            colors = 0.82 + 0.18 * colors
        order = np.argsort(xyz[:, :, 2].mean(axis=1), kind="stable")
        ax.add_collection(PolyCollection(
            xyz[order, :, :2], facecolors=colors[order], edgecolors="none",
            antialiaseds=False, rasterized=True, zorder=0 if ghost else 1,
        ))

    surface(faces, "#a1adb6", ghost=True)
    surface(faces[face_mask], color)

    # Filled triangles already display their boundaries. Draw only edges that
    # are not part of a selected face, and vertices not covered by selected edges.
    face_edges = faces[face_mask][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    n = len(vertices)
    face_keys = np.sort(face_edges, axis=1)
    edge_keys = np.sort(edges, axis=1)
    in_face = np.isin(edge_keys[:, 0] * n + edge_keys[:, 1],
                      face_keys[:, 0] * n + face_keys[:, 1])
    residual_edges = edges[edge_mask & ~in_face]
    if len(residual_edges):
        ax.add_collection(LineCollection(vertices[residual_edges, :2],
                          colors=color, linewidths=0.22, rasterized=True, zorder=2))
    isolated = vertex_mask.copy()
    isolated[np.unique(edges[edge_mask])] = False
    if np.any(isolated):
        ax.scatter(*vertices[isolated, :2].T, s=0.3, c=color,
                   linewidths=0, rasterized=True, zorder=3)

    lower, upper = vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0)
    padding = 0.035 * max(upper - lower)
    ax.set_xlim(lower[0] - padding, upper[0] + padding)
    ax.set_ylim(lower[1] - padding, upper[1] + padding)
    ax.set_aspect("equal")
    ax.set_axis_off()
