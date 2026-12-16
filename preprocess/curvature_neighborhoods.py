"""Physical support of libigl's k-ring principal-curvature fitting neighborhoods.

Mirrors getKRing and the projectionPlaneCheck in libigl/principal_curvature.cpp.
No curvatures are recomputed or scientific settings changed.
"""

from __future__ import annotations

from collections.abc import Iterable

import igl
import numpy as np
from numpy.typing import NDArray
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def fitting_neighborhood_indices(
    neighborhood: NDArray[np.int64],
    vertex_normals: NDArray[np.float64],
    center: int,
) -> NDArray[np.int64]:
    """Apply libigl's normal filter to a k-ring, including its central vertex.

Keep vertices with normal dot central normal > 0, but only adopt that subset
when it contains at least six vertices. Fewer than six initial vertices cannot
support the current libigl curvature fit and are rejected explicitly.
"""
    if len(neighborhood) < 6:
        raise ValueError(f"Vertex {center} has fewer than six k-ring vertices.")
    filtered = neighborhood[
        vertex_normals[neighborhood] @ vertex_normals[center] > 0.0
    ]
    return filtered if len(filtered) >= 6 else neighborhood


def edge_length_weighted_graph(
    vertices: NDArray[np.float64], faces: NDArray[np.int64]
) -> csr_matrix:
    """Undirected full-mesh graph with unique edges weighted in input units."""
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
        raise ValueError("Expected finite (n, 3) vertex coordinates.")
    edges = igl.edges(np.asarray(faces, dtype=np.int64))
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    return csr_matrix(
        (np.tile(lengths, 2),
         (np.concatenate((edges[:, 0], edges[:, 1])),
          np.concatenate((edges[:, 1], edges[:, 0])))),
        shape=(len(vertices), len(vertices)),
    )


def edge_weighted_graph_diameter(
    graph: csr_matrix, vertex_indices: Iterable[int]
) -> float:
    """Maximum full-graph shortest-path distance between selected vertices.

    Paths may pass through unselected vertices. This is an edge-constrained
    surface-distance measurement, not a straight-line or exact surface geodesic.
    Disconnected endpoints are rejected rather than assigned a finite diameter.
    """
    indices = np.asarray(tuple(vertex_indices), dtype=np.int64)
    if len(indices) == 0:
        raise ValueError("Supply at least one endpoint vertex.")
    return _graph_diameters(graph, {0: indices}, int(indices[0]))[0]


def _graph_diameters(
    graph: csr_matrix, neighborhoods: dict[int, NDArray[np.int64]], center: int
) -> dict[int, float]:
    """Exact subset diameters using eccentricity bounds and shared Dijkstra rows."""
    endpoints = np.unique(np.concatenate(list(neighborhoods.values())))
    center_distances = dijkstra(graph, indices=center)[endpoints]
    if not np.isfinite(center_distances).all():
        raise ValueError("Fitting vertices lie in disconnected graph components.")
    # Every endpoint pair has a route through center of length <= 2R. Limiting
    # Dijkstra to this distance preserves shortest paths on the full mesh, even
    # when those paths leave the k-ring or cross vertices removed by the filter.
    distance_limit = np.nextafter(2 * center_distances.max(), np.inf)
    rows = {center: center_distances}
    result = {}
    for radius, indices in sorted(neighborhoods.items(), reverse=True):
        positions = np.searchsorted(endpoints, indices)
        upper = np.full(len(indices), np.inf)
        diameter = 0.0
        evaluated = set()

        def update_bounds(source: int, distances: NDArray[np.float64]) -> None:
            nonlocal diameter, upper
            distances = distances[positions]
            eccentricity = float(distances.max())
            upper = np.minimum(upper, distances + eccentricity)
            if source in indices:
                diameter = max(diameter, eccentricity)
                evaluated.add(source)

        for source, distances in rows.items():
            update_bounds(source, distances)
        while float(upper.max()) > diameter:
            candidates = np.where(np.isin(indices, tuple(evaluated)), -np.inf, upper)
            position = int(np.argmax(candidates))
            if candidates[position] <= diameter:
                break
            source = int(indices[position])
            distances = dijkstra(graph, indices=source, limit=distance_limit)[endpoints]
            rows[source] = distances
            update_bounds(source, distances)
        result[radius] = diameter
    return result


def curvature_neighborhood_diameters(
    vertices: NDArray[np.float64],
    faces: NDArray[np.int64],
    *,
    principal_radii: Iterable[int],
    vertex_indices: Iterable[int],
) -> dict[int, NDArray[np.float64]]:
    """Measure edge-length-weighted graph diameters of fitting neighborhoods.

    Returns one diameter array per radius, in the supplied vertex-index order.
    Radii are integer mesh-edge hops, not physical distances. Normals use the
    same libigl default area weighting as principal_curvature(useKring=True).
    Endpoints are fitting vertices; shortest paths traverse the full mesh graph.
    """
    radii = tuple(principal_radii)
    centers = tuple(vertex_indices)
    if not radii or any(not isinstance(r, (int, np.integer)) or r < 2 for r in radii):
        raise ValueError("Principal radii must be integers >= 2.")
    if not centers or any(
        not isinstance(v, (int, np.integer)) or not 0 <= v < len(vertices)
        for v in centers
    ):
        raise ValueError("Supply nonempty, valid vertex indices.")
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=np.int64)
    adjacency = igl.adjacency_list(faces)
    graph = edge_length_weighted_graph(vertices, faces)
    normals = igl.per_vertex_normals(vertices, faces)
    if not np.isfinite(normals).all():
        raise ValueError("Mesh has nonfinite vertex normals.")
    diameters = {int(r): np.empty(len(centers), dtype=float) for r in radii}
    for sample_index, center in enumerate(centers):
        visited = {center}
        frontier = [center]
        neighborhoods = {}
        for radius in range(1, max(radii) + 1):
            next_frontier = []
            for vertex in frontier:
                for neighbor in adjacency[vertex] if vertex < len(adjacency) else ():
                    if neighbor not in visited:
                        visited.add(neighbor)
                        next_frontier.append(neighbor)
            frontier = next_frontier
            if radius in diameters:
                neighborhood = np.asarray(sorted(visited), dtype=np.int64)
                neighborhoods[radius] = fitting_neighborhood_indices(neighborhood, normals, center)
        for radius, diameter in _graph_diameters(graph, neighborhoods, center).items():
            diameters[radius][sample_index] = diameter
    return diameters
