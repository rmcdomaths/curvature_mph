from __future__ import annotations

import numpy as np
import heapq
import trimesh

from constants.bifiltration_types import SimplicialBifiltration

def edges_from_trimesh(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract unique undirected edges and their Euclidean lengths.

    Return ``(E, eu, ev, el)``: E is int32 with shape (m, 2), eu/ev are
    endpoint views of length m, and el is float64 in mesh-coordinate units.
    """
    if mesh.vertices is None or len(mesh.vertices) == 0:
        raise ValueError("Mesh has no vertices.")
    if mesh.faces is None or len(mesh.faces) == 0:
        raise ValueError("Mesh has no faces (triangles).")

    E = np.asarray(mesh.edges_unique, dtype=np.int32)  # (m,2)
    eu = E[:, 0]
    ev = E[:, 1]

    el = np.asarray(mesh.edges_unique_length, dtype=np.float64)

    return E, eu, ev, el

def build_csr(n: int, eu: np.ndarray, ev: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR adjacency arrays for an undirected weighted mesh graph.

    Inputs eu, ev, and w have length m; w contains nonnegative Euclidean edge
    lengths. Return int32 indptr (n+1,), int32 indices (2m,), and float64 data
    (2m,). Store both edge directions, retaining input edge order within rows.
    """
    m = eu.shape[0]
    deg = np.zeros(n, dtype=np.int32)
    np.add.at(deg, eu, 1)
    np.add.at(deg, ev, 1)

    indptr = np.empty(n + 1, dtype=np.int32)
    indptr[0] = 0
    np.cumsum(deg, out=indptr[1:])

    indices = np.empty(2 * m, dtype=np.int32)
    data = np.empty(2 * m, dtype=np.float64)

    # current fill position per row
    cur = indptr[:-1].copy()

    # fill both directions
    for a, b, ww in zip(eu, ev, w):
        pa = cur[a]
        indices[pa] = b
        data[pa] = ww
        cur[a] += 1

        pb = cur[b]
        indices[pb] = a
        data[pb] = ww
        cur[b] += 1

    return indptr, indices, data


def value_batches(values: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """Group vertex indices by identical scalar values, in ascending order.

    Return (value, indices) pairs, preserving vertex order within equal-value
    batches. Empty input raises ValueError.
    """
    values = np.asarray(values, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")  # stable
    vs = values[order]

    # split positions where value changes
    if len(vs) == 0:
        raise ValueError("List of value batches is empty")

    change = np.nonzero(np.diff(vs))[0] + 1
    splits = np.split(order, change)
    cs = [float(values[s[0]]) for s in splits]
    return list(zip(cs, splits))

def _append_filt_value_compressed(filtvals: list[tuple[float, float]], c: float, r: float, tol: float) -> None:
    """Append a (curvature, radius) corner while preserving Pareto form.

    Curvature is nondecreasing and radius strictly decreasing up to tol. For
    curvature within tol of the last corner, retain its threshold and replace
    its radius only on a strict improvement.
    """
    if len(filtvals)==0:
        filtvals.append((c, r))
        return

    last_c, last_r = filtvals[-1]

    if abs(c - last_c) <= tol:
        # same c-batch: keep the best (smallest) r only
        if r < last_r - tol:
            filtvals[-1] = (last_c, r)
        return

    # new c (should be increasing)
    # append only if it is a genuine improvement in r
    if r < last_r - tol:
        filtvals.append((c, r))


def compute_vertex_staircases(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    vertex_values: np.ndarray,
    *,
    tol: float = 1e-12,
) -> list[list[tuple[float, float]]]:
    """Build (curvature, radius) staircases by incremental multi-source Dijkstra.

    CSR data contains Euclidean mesh-edge lengths; vertex_values has shape (n,)
    and contains internal scalar thresholds. Activate equal-value sources
    together. tol controls distance relaxation and staircase compression.
    """
    vertex_values = np.asarray(vertex_values, dtype=np.float64)
    n = vertex_values.shape[0]
    filtvalsV: list[list[tuple[float, float]]] = [[] for _ in range(n)]

    dist = np.full(n, np.inf, dtype=np.float64)

    batches = value_batches(vertex_values)

    heap: list[tuple[float, int]] = []
    for c, srcs in batches:
        # Add newly activated centers as sources at distance 0.
        # Note: every vertex becomes a center exactly once (when its value is processed).
        heap.clear()
        for s in srcs:
            if dist[s] == 0.0:
                raise ValueError("Distance already 0 before activation; this should not happen.")
            dist[s] = 0.0
            _append_filt_value_compressed(filtvalsV[s], c, 0.0, tol)
            heapq.heappush(heap, (0.0, int(s)))

        # Multi-source Dijkstra that only applies improvements over current dist[]
        while heap:
            du, u = heapq.heappop(heap)
            if du > dist[u] + tol:
                continue  # stale

            start = indptr[u]
            end = indptr[u + 1]
            nbrs = indices[start:end]
            ws = data[start:end]

            # iterate neighbors; numpy arrays sliced, but loop in Python
            for v, w_uv in zip(nbrs, ws):
                nd = du + float(w_uv)
                if nd < dist[v] - tol:
                    dist[v] = nd
                    _append_filt_value_compressed(filtvalsV[int(v)], c, nd, tol)
                    heapq.heappush(heap, (nd, int(v)))

    return filtvalsV

def _merge_vertex_staircases_to_edge_staircase(
    cu: list[tuple[float, float]],
    cv: list[tuple[float, float]],
    w_uv: float,
    *,
    tol: float = 1e-12
) -> list[tuple[float, float]]:
    """Merge endpoint staircases using re(c) = min(ru(c), rv(c)) + w_uv.

    w_uv is the Euclidean edge length. Input and output corners are
    (curvature, radius), with curvature increasing and radius decreasing
    up to tol.
    """
    i = j = 0
    ru = np.inf
    rv = np.inf
    prev_re = np.inf
    out: list[tuple[float, float]] = []
    nu, nv = len(cu), len(cv)

    while i < nu or j < nv:
        if j == nv or (i < nu and cu[i][0] <= cv[j][0] + tol):
            c, ru = cu[i]
            i += 1
            # absorb any cv filtvals at the same c
            while j < nv and abs(cv[j][0] - c) <= tol:
                _, rv = cv[j]
                j += 1
        else:
            c, rv = cv[j]
            j += 1

        re = min(ru, rv) + w_uv
        if max(ru, rv) > re + tol:
            raise ValueError(f"Vertex filtration values were not computed correctly, ru={ru}, rv={rv}, w_uv={w_uv}")
        if re < prev_re - tol:
            out.append((c, re))
            prev_re = re

    return out

def compute_edge_staircases(
    eu: np.ndarray,
    ev: np.ndarray,
    elength: np.ndarray,
    filtvalsV: list[list[tuple[float, float]]],
    *,
    tol: float = 1e-12
) -> list[list[tuple[float, float]]]:
    """Merge each edge's endpoint staircases in (curvature, radius) order.

    eu, ev, and elength have one entry per edge; elength contains Euclidean
    mesh-edge lengths. filtvalsV is indexed by vertex.
    """
    return [
        _merge_vertex_staircases_to_edge_staircase(
            filtvalsV[int(eu[index])], filtvalsV[int(ev[index])],
            w_uv=float(elength[index]), tol=tol,
        )
        for index in range(eu.shape[0])
    ]


def _merge_edge_staircases_to_triangle_staircase(
    ce0: list[tuple[float, float]],
    ce1: list[tuple[float, float]],
    ce2: list[tuple[float, float]],
    *,
    tol: float = 1e-12,
) -> list[tuple[float, float]]:
    """Merge boundary-edge staircases using rt(c) = max(re_0(c), re_1(c), re_2(c)).

    A triangle appears exactly when all three boundary edges are present.
    Return (curvature, radius) Pareto corners where radius strictly decreases,
    grouping curvature thresholds within tol.
    """
    i = j = k = 0
    r0 = np.inf
    r1 = np.inf
    r2 = np.inf
    prev_rt = np.inf
    out: list[tuple[float, float]] = []
    n0, n1, n2 = len(ce0), len(ce1), len(ce2)

    while i < n0 or j < n1 or k < n2:
        c = min(
            ce0[i][0] if i < n0 else np.inf,
            ce1[j][0] if j < n1 else np.inf,
            ce2[k][0] if k < n2 else np.inf,
        )

        while i < n0 and abs(ce0[i][0] - c) <= tol:
            _, r0 = ce0[i]
            i += 1
        while j < n1 and abs(ce1[j][0] - c) <= tol:
            _, r1 = ce1[j]
            j += 1
        while k < n2 and abs(ce2[k][0] - c) <= tol:
            _, r2 = ce2[k]
            k += 1

        rt = max(r0, r1, r2)
        if rt < prev_rt - tol and rt < np.inf:
            out.append((c, rt))
            prev_rt = rt

    return out

def compute_triangle_staircases(
    face_edge_indices: np.ndarray,
    filtvalsE: list[list[tuple[float, float]]],
    *,
    tol: float = 1e-12,
) -> list[list[tuple[float, float]]]:
    """Merge each triangle's three boundary-edge staircases in (curvature, radius).

    ``face_edge_indices`` has shape (n_triangles, 3), indexing ``filtvalsE`` in
    the same order as ``mesh.edges_unique``. Reuse ``mesh.faces_unique_edges``
    rather than reconstructing boundary-edge lookups.
    """
    return [
        _merge_edge_staircases_to_triangle_staircase(
            filtvalsE[e0], filtvalsE[e1], filtvalsE[e2], tol=tol,
        )
        for e0, e1, e2 in face_edge_indices
    ]


def compute_geodesic_bifiltration(
    mesh: trimesh.Trimesh,
    vertex_values: np.ndarray,
    *,
    tol: float = 1e-10,
) -> SimplicialBifiltration:
    """Compute a multicritical bifiltration using weighted mesh-edge distances.

    vertex_values has shape (n_vertices,) and contains internal scalar
    thresholds, already sign-transformed for superlevel filtrations. tol
    controls distance relaxation and staircase compression. Export float64
    (radius, curvature) arrays with radius increasing and curvature decreasing;
    construction helpers use the opposite coordinate order.
    """


    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    n_vertices = vertices.shape[0]

    edges, eu, ev, edge_lengths_arr = edges_from_trimesh(mesh)
    triangles = np.asarray(mesh.faces, dtype=np.int32)

    vertex_values = np.asarray(vertex_values, dtype=np.float64)
    if vertex_values.shape != (n_vertices,):
        raise ValueError(f"`vertex_values` must have shape ({n_vertices},), got {vertex_values.shape}")

    indptr, indices, data = build_csr(n_vertices, eu, ev, edge_lengths_arr)
    filtvalsV = compute_vertex_staircases(indptr, indices, data, vertex_values, tol=tol)
    filtvalsE = compute_edge_staircases(eu=eu, ev=ev, filtvalsV=filtvalsV, elength=edge_lengths_arr, tol=tol)
    filtvalsT = compute_triangle_staircases(mesh.faces_unique_edges, filtvalsE, tol=tol)

    # Intentional coordinate swap: export filtration grades as (r, c) instead of (c, r).
    def _export_staircases(values: list[list[tuple[float, float]]]) -> list[np.ndarray]:
        return [np.ascontiguousarray(np.asarray(corners, dtype=np.float64).reshape(-1, 2)[::-1, ::-1])
                for corners in values]

    filtvalsV = _export_staircases(filtvalsV)
    filtvalsE = _export_staircases(filtvalsE)
    filtvalsT = _export_staircases(filtvalsT)
    return SimplicialBifiltration(
        V=vertices,
        E=edges,
        T=triangles,
        filtvalsV=filtvalsV,
        filtvalsE=filtvalsE,
        filtvalsT=filtvalsT,
        tol=tol,
    )
