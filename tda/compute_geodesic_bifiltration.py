from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple, Dict
import numpy as np
import heapq
import trimesh


Grade = Tuple[float, float]

def grade_join(a: Grade, b: Grade) -> Grade:
    """Join in (R^2, product order): componentwise max."""
    return (max(a[0], b[0]), max(a[1], b[1]))


def _quantize(value: float, tol: float) -> float:
    """
    Snap a float to a tolerance grid for stable comparisons.

    If `tol <= 0`, the input value is returned unchanged.
    """
    if tol <= 0:
        return float(value)
    return float(round(float(value) / tol) * tol)


# ============================================================
# Main data class
# ============================================================

@dataclass
class SimplicialBifiltration:
    """
    Multicritical geodesic simplicial bifiltration stored as staircase grades per simplex.

    Filtration coordinates:
    - first coordinate (`c`): scalar value threshold
    - second coordinate (`r`): geodesic radius

    Each simplex has a staircase list of grades `(c, r)` with increasing `c` and
    decreasing `r` (Pareto-minimal corners).
    """
    V: np.ndarray  # vertices, shape (n, 3)
    E: np.ndarray  # unique undirected edges, shape (m, 2)
    T: np.ndarray  # triangles, shape (t, 3)
    eu: np.ndarray  # edge first endpoints, shape (m,)
    ev: np.ndarray  # edge second endpoints, shape (m,)
    filtvalsV: list[list[tuple[float, float]]]  # vertex staircase grades
    filtvalsE: list[list[tuple[float, float]]]  # edge staircase grades
    filtvalsT: list[list[tuple[float, float]]]  # triangle staircase grades
    tol: float = 1e-10

    def check_filtval_order(self):
        """
        Validate staircase ordering on vertices, edges, and triangles.

        In every staircase list, `c` must be nondecreasing and `r` nonincreasing
        up to `tol`.
        """
        for u, vals in enumerate(self.filtvalsV):
            last_c = -np.inf
            last_r = np.inf
            for c, r in vals:
                if c < last_c - self.tol:
                    raise ValueError(f"Vertex {u} has non-increasing c in filtvals: {c} < {last_c}")
                if r > last_r + self.tol:
                    raise ValueError(f"Vertex {u} has non-decreasing r in filtvals: {r} > {last_r}")
                last_c = c
                last_r = r

        for e, vals in enumerate(self.filtvalsE):
            last_c = -np.inf
            last_r = np.inf
            for c, r in vals:
                if c < last_c - self.tol:
                    raise ValueError(f"Edge {e} has non-increasing c in filtvals: {c} < {last_c}")
                if r > last_r + self.tol:
                    raise ValueError(f"Edge {e} has non-decreasing r in filtvals: {r} > {last_r}")
                last_c = c
                last_r = r

        for t, vals in enumerate(self.filtvalsT):
            last_c = -np.inf
            last_r = np.inf
            for c, r in vals:
                if c < last_c - self.tol:
                    raise ValueError(f"Triangle {t} has non-increasing c in filtvals: {c} < {last_c}")
                if r > last_r + self.tol:
                    raise ValueError(f"Triangle {t} has non-decreasing r in filtvals: {r} > {last_r}")
                last_c = c
                last_r = r

        return

    def count_filtration_values(
        self,
        *,
        include_vertices: bool = True,
        include_edges: bool = True,
        include_triangles: bool = True,
    ) -> Dict[str, int]:
        """
        Count filtration grades (c, r) for selected simplex types.

        Returns
        -------
        dict
            Requested counts as keys from {"vertices", "edges", "triangles"},
            plus "total".
        """
        counts: Dict[str, int] = {}

        if include_vertices:
            counts["vertices"] = sum(len(vals) for vals in self.filtvalsV)
        if include_edges:
            counts["edges"] = sum(len(vals) for vals in self.filtvalsE)
        if include_triangles:
            counts["triangles"] = sum(len(vals) for vals in self.filtvalsT)

        counts["total"] = sum(counts.values())
        return counts

    def quantize(
            self,
            c_bin_size: float,
            r_bin_size: float,
            *,
            c_origin: float = 0,
            r_origin: float = 0,
        ) -> "SimplicialBifiltration":
            """
            Return a new bifiltration with staircase grades quantized to a grid.

            For a grid with origins (c_origin, r_origin) and bin sizes
            (c_bin_size, r_bin_size), each grade is mapped to

                c' = c_origin + floor((c - c_origin) / c_bin_size) * c_bin_size
                r' = r_origin + floor((r - r_origin) / r_bin_size) * r_bin_size

            After quantization, each per-simplex staircase is recompressed:
            - duplicate grades are removed,
            - if several corners quantize to the same c-value, only the smallest r is kept,
            - any corner that is no longer a strict Pareto improvement is removed.

            Coordinates are:
            - `c`: scalar value threshold
            - `r`: geodesic radius

            This method does not recompute geometry; it only coarsens existing
            staircase grades.

            Parameters
            ----------
            c_bin_size : float
                Bin width for the first filtration coordinate.
            r_bin_size : float
                Bin width for the second filtration coordinate.
            c_origin : float | None, optional
                Grid origin for the value coordinate. If None, inferred from data.
            r_origin : float | None, optional
                Grid origin for the radius coordinate. If None, inferred from data.

            Returns
            -------
            SimplicialBifiltration
                A new bifiltration with quantized vertex, edge, and triangle filtration
                value lists.
            """
            if c_bin_size <= 0:
                raise ValueError(f"`c_bin_size` must be positive, got {c_bin_size}")
            if r_bin_size <= 0:
                raise ValueError(f"`r_bin_size` must be positive, got {r_bin_size}")

            # Ensure the current object is well-formed before coarsening.
            self.check_filtval_order()

            def _all_grades() -> list[Grade]:
                grades: list[Grade] = []
                for vals in self.filtvalsV:
                    grades.extend(vals)
                for vals in self.filtvalsE:
                    grades.extend(vals)
                for vals in self.filtvalsT:
                    grades.extend(vals)
                return grades

            all_grades = _all_grades()
            if len(all_grades) == 0:
                raise ValueError("Cannot quantize an empty bifiltration.")

            tol = self.tol

            def _floor_to_grid(x: float, *, origin: float, step: float) -> float:
                # Small tolerance offset to reduce numerical issues right at bin boundaries.
                return float(origin + np.floor((float(x) - origin + tol) / step) * step)

            def _quantize_grade(g: Grade) -> Grade:
                return (
                    _floor_to_grid(g[0], origin=c_origin, step=c_bin_size),
                    _floor_to_grid(g[1], origin=r_origin, step=r_bin_size),
                )

            def _compress_staircase(vals: list[Grade]) -> list[Grade]:
                """
                Quantize a staircase and remove duplicates / dominated corners.

                Input is assumed sorted by increasing c and decreasing r.
                Output has the same property, with strict improvements only.
                """
                out: list[Grade] = []

                for g in vals:
                    cq, rq = _quantize_grade(g)

                    if not out:
                        out.append((cq, rq))
                        continue

                    last_c, last_r = out[-1]

                    # Same quantized c-bin: keep only the best (smallest) r.
                    if abs(cq - last_c) <= tol:
                        if rq < last_r - tol:
                            out[-1] = (cq, rq)
                        continue

                    # New c-bin: keep only strict Pareto improvements in r.
                    if rq < last_r - tol:
                        out.append((cq, rq))
                    # else: dominated after quantization, so skip it

                return out

            filtvalsV_q = [_compress_staircase(vals) for vals in self.filtvalsV]
            filtvalsE_q = [_compress_staircase(vals) for vals in self.filtvalsE]
            filtvalsT_q = [_compress_staircase(vals) for vals in self.filtvalsT]

            out = SimplicialBifiltration(
                V=np.array(self.V, copy=True),
                E=np.array(self.E, copy=True),
                T=np.array(self.T, copy=True),
                eu=np.array(self.eu, copy=True),
                ev=np.array(self.ev, copy=True),
                filtvalsV=filtvalsV_q,
                filtvalsE=filtvalsE_q,
                filtvalsT=filtvalsT_q,
                tol=self.tol,
            )

            # Sanity check after quantization.
            out.check_filtval_order()
            return out


# ============================================================
# Mesh / graph helpers
# ============================================================

def edges_from_trimesh(mesh: trimesh.Trimesh) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract unique undirected edges and Euclidean edge lengths from a mesh.

    Returns `(E, eu, ev, el)` where:
    - `E` has shape `(m, 2)` with edge endpoints.
    - `eu` and `ev` are endpoint arrays of length `m`.
    - `el` contains edge lengths of length `m`.
    """
    if mesh.vertices is None or len(mesh.vertices) == 0:
        raise ValueError("Mesh has no vertices.")
    if mesh.faces is None or len(mesh.faces) == 0:
        raise ValueError("Mesh has no faces (triangles).")

    E = np.asarray(mesh.edges_unique, dtype=np.int32)  # (m,2)
    eu = E[:, 0].astype(np.int32, copy=False)
    ev = E[:, 1].astype(np.int32, copy=False)

    # Trimesh can compute these; it uses the Euclidean length of each edge.
    el = np.asarray(mesh.edges_unique_length, dtype=np.float64)

    return E, eu, ev, el

def build_csr(n: int, eu: np.ndarray, ev: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a directed CSR (Compressed Sparse Row) adjacency structure for a weighted
    undirected graph.

    Parameters
    ----------
    n:
        Number of vertices.
    eu, ev:
        Arrays of length m describing the undirected edge list. Each edge k connects
        eu[k] <-> ev[k]. (Dtype typically int32.)
    w:
        Array of length m with nonnegative edge weights. Here typically the Euclidean
        edge lengths (float64).

    Returns
    -------
    indptr: (n+1,) int32
        Row pointer offsets. For each vertex u, its neighbor list is stored in the
        half-open interval:
            start = indptr[u]
            end   = indptr[u+1]
        so u's neighbors are `indices[start:end]` with corresponding weights
        `data[start:end]`.
    indices: (2m,) int32
        Column indices / neighbor vertex IDs, concatenated across rows. 
        Usage: indices[indptr[u]:indptr[u+1]]
        Since the input graph is undirected, we store both directions, so there are 2m directed adjacency
        entries in total.
    data: (2m,) float64
        Edge weights aligned with `indices`. For a given u, the entry at position k in
        `indices[indptr[u]:indptr[u+1]]` has weight `data[k]`, representing a directed
        edge u -> indices[k] with weight data[k].

    Notes
    -----
    This is the same representation used by SciPy's CSR sparse matrices, but returned as
    raw arrays to avoid overhead.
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

# ============================================================
# Staircase construction helpers
# ============================================================

def value_batches(values: np.ndarray) -> list[tuple[float, np.ndarray]]:
    """
    Group indices by identical scalar values in ascending value order.

    Returns a list `[(value_0, idxs_0), (value_1, idxs_1), ...]`.
    Raises `ValueError` for empty input.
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
    """
    Append a corner to a staircase while preserving Pareto-minimal form.

    Invariants:
    - `c` is nondecreasing (up to `tol`).
    - stored `r` values strictly decrease (up to `tol`).
    - for repeated `c`, only the smallest `r` is kept.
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
    
    return

def compute_vertex_staircases(
    indptr: np.ndarray,
    indices: np.ndarray,
    data: np.ndarray,
    vertex_values: np.ndarray,
    *,
    tol: float = 1e-12,
) -> list[list[tuple[float, float]]]:
    """
    Compute per-vertex staircase grades from scalar values and graph distances.

    Parameters
    ----------
    indptr, indices, data:
        CSR adjacency arrays for the weighted graph.
    vertex_values:
        Per-vertex scalar values. This is the first filtration coordinate
        ("value" threshold).
    tol:
        Numerical tolerance.

    Returns
    -------
    list[list[tuple[float, float]]]
        Vertex staircase grades `(c, r)` where:
        - `c` = scalar value threshold
        - `r` = geodesic radius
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
            else:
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
    """
    Compute the edge staircase from endpoint vertex staircases.

    With endpoint required radii `ru(c)` and `rv(c)`, this routine uses:
    `re(c) = min(ru(c), rv(c)) + w_uv`.

    The output is Pareto-minimal with increasing `c` and decreasing `r`.
    """
    i = j = 0
    ru = np.inf
    rv = np.inf
    prev_re = np.inf
    out: list[tuple[float, float]] = []

    while i < len(cu) or j < len(cv):
        if j == len(cv) or (i < len(cu) and cu[i][0] <= cv[j][0] + tol):
            c = cu[i][0]
            ru = cu[i][1]
            i += 1
            # absorb any cv filtvals at the same c
            while j < len(cv) and abs(cv[j][0] - c) <= tol:
                rv = cv[j][1]
                j += 1
        else:
            c = cv[j][0]
            rv = cv[j][1]
            j += 1

        if max(ru,rv) > min(ru,rv)+w_uv + tol:
            raise ValueError(f"Vertex filtration values were not computed correctly, ru={ru}, rv={rv}, w_uv={w_uv}")
        re = min(ru,rv)+w_uv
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
    """
    Compute per-edge staircase grades by merging endpoint vertex staircases.

    The returned edge grades `(c, r)` use the same coordinates:
    - `c` = scalar value threshold
    - `r` = geodesic radius
    """
    edge_count = eu.shape[0]
    filtvalsE: list[list[tuple[float, float]]] = [[] for _ in range(edge_count)]  # type: ignore

    for edge_idx in range(edge_count):
        u = int(eu[edge_idx])
        v = int(ev[edge_idx])
        w_uv = float(elength[edge_idx])
        filtvalsE[edge_idx] = _merge_vertex_staircases_to_edge_staircase(filtvalsV[u], filtvalsV[v], w_uv=w_uv, tol=tol)

    return filtvalsE

def _merge_edge_staircases_to_triangle_staircase(
    ce0: list[tuple[float, float]],
    ce1: list[tuple[float, float]],
    ce2: list[tuple[float, float]],
    *,
    tol: float = 1e-12,
) -> list[tuple[float, float]]:
    """
    Compute the Pareto-minimal staircase for a triangle from the staircases of its
    three boundary edges.

    A triangle is present at grade (c, r) if and only if all three of its edges are
    present at (c, r). Equivalently, if re_i(c) denotes the required radius of edge i
    at scalar level c, then the triangle required radius is

        rt(c) = max(re_0(c), re_1(c), re_2(c)).

    The returned list contains exactly the corner grades where this required radius
    strictly decreases, stored with increasing c and decreasing r.
    """
    i = j = k = 0
    r0 = np.inf
    r1 = np.inf
    r2 = np.inf
    prev_rt = np.inf
    out: list[tuple[float, float]] = []

    while i < len(ce0) or j < len(ce1) or k < len(ce2):
        c = min(
            ce0[i][0] if i < len(ce0) else np.inf,
            ce1[j][0] if j < len(ce1) else np.inf,
            ce2[k][0] if k < len(ce2) else np.inf,
        )

        while i < len(ce0) and abs(ce0[i][0] - c) <= tol:
            r0 = ce0[i][1]
            i += 1
        while j < len(ce1) and abs(ce1[j][0] - c) <= tol:
            r1 = ce1[j][1]
            j += 1
        while k < len(ce2) and abs(ce2[k][0] - c) <= tol:
            r2 = ce2[k][1]
            k += 1

        rt = max(r0, r1, r2)
        if rt < prev_rt - tol and rt < np.inf:
            out.append((c, rt))
            prev_rt = rt

    return out

def compute_triangle_staircases(
    T: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    filtvalsE: list[list[tuple[float, float]]],
    *,
    tol: float = 1e-12,
) -> list[list[tuple[float, float]]]:
    """
    Compute triangle staircase grades from edge staircase grades.

    Returns
    -------
    list[list[tuple[float, float]]]
        Triangle staircase grades `(c, r)` where:
        - `c` = scalar value threshold
        - `r` = geodesic radius
    """
    T = np.asarray(T, dtype=np.int32)
    if T.ndim != 2 or T.shape[1] != 3:
        raise ValueError(f"`T` must have shape (t, 3), got {T.shape}")

    # Map each undirected edge {u,v} to its unique edge index in filtvalsE.
    edge_index: dict[tuple[int, int], int] = {}
    for e_idx, (u, v) in enumerate(zip(eu, ev)):
        a = int(u)
        b = int(v)
        if a > b:
            a, b = b, a
        key = (a, b)
        if key in edge_index:
            raise ValueError(f"Duplicate edge encountered for key {key}")
        edge_index[key] = e_idx

    filtvalsT: list[list[tuple[float, float]]] = [[] for _ in range(T.shape[0])]

    for t_idx, (a, b, c) in enumerate(T):
        a = int(a)
        b = int(b)
        c = int(c)

        eab = edge_index.get((a, b) if a < b else (b, a))
        ebc = edge_index.get((b, c) if b < c else (c, b))
        eca = edge_index.get((a, c) if a < c else (c, a))

        if eab is None or ebc is None or eca is None:
            raise ValueError(
                f"Face {t_idx} = ({a}, {b}, {c}) is missing at least one boundary edge "
                "from the unique edge list."
            )

        filtvalsT[t_idx] = _merge_edge_staircases_to_triangle_staircase(
            filtvalsE[eab],
            filtvalsE[ebc],
            filtvalsE[eca],
            tol=tol,
        )

    return filtvalsT


# ============================================================
# Geodesic bifiltration construction
# ============================================================

def compute_geodesic_bifiltration(
    mesh: trimesh.Trimesh,
    vertex_values: np.ndarray,
    *,
    tol: float = 1e-10,
)-> "SimplicialBifiltration":
    """
    Compute a multicritical geodesic bifiltration from a triangular mesh.

    Parameters
    ----------
    mesh:
        Input triangular mesh.
    vertex_values:
        Scalar values on vertices, shape `(n_vertices,)`.
        These are the first filtration coordinate ("value" threshold).
    tol:
        Numerical tolerance used by staircase updates.


    Returns
    -------
    SimplicialBifiltration
        Multicritical staircase representation:
        first coordinate = scalar value threshold,
        second coordinate = geodesic radius.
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
    filtvalsT = compute_triangle_staircases(T=triangles, eu=eu, ev=ev, filtvalsE=filtvalsE, tol=tol)

    bifilt = SimplicialBifiltration(
                V=vertices,
                E=edges,
                T=triangles,
                eu=eu,
                ev=ev,
                filtvalsV=filtvalsV,
                filtvalsE=filtvalsE,
                filtvalsT=filtvalsT,
                tol=tol,
                )

    return bifilt
