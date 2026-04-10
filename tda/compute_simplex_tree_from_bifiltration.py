from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple, Dict, Iterable, Optional, Any
import numpy as np

from constants.bifiltration_types import SimplicialBifiltration, Grade


def _quantize(value: float, tol: float) -> float:
    """
    Snap a float to a tolerance grid for stable comparisons.

    If `tol <= 0`, the input value is returned unchanged.
    """
    if tol <= 0:
        return float(value)
    # Round to nearest multiple of tol; stable and hashable.
    return float(round(float(value) / tol) * tol)

# ============================================================
# Simplex tree helpers
# ============================================================

def _quantize_grade(g: Tuple[float, float], tol: float) -> Grade:
    return (_quantize(float(g[0]), tol), _quantize(float(g[1]), tol))

def _normalize_grade_list(
    grades: Iterable[Tuple[float, float]],
    tol: float,
) -> List[Grade]:
    """
    Deduplicate and lexicographically sort a list of bigrades.
    """
    out = {_quantize_grade(g, tol) for g in grades}
    return sorted(out)

def _grade_leq(a: Grade, b: Grade, tol: float) -> bool:
    """
    Product-order comparison a <= b in R^2, with tolerance.
    """
    return (a[0] <= b[0] + tol) and (a[1] <= b[1] + tol)

def _exists_face_grade_below(
    simplex_grade: Grade,
    face_grades: List[Grade],
    tol: float,
) -> bool:
    return any(_grade_leq(g_face, simplex_grade, tol) for g_face in face_grades)

# ============================================================
# Build k-critical simplex tree (multipers)
# ============================================================
def build_multipers_simplex_tree_from_bifiltration(
    bif: "SimplicialBifiltration",
    *,
    dtype: Any = np.float64,
    validate: bool = True,
):
    """
    Build a multicritical multipers SimplexTreeMulti from a Bifiltration.

    This uses the documented multipers multicritical interface:
    simplices are inserted multiple times, once for each birth bigrade.

    Parameters
    ----------
    bif:
        A Bifiltration carrying per-simplex grade lists in
        `filtvalsV`, `filtvalsE`, and `filtvalsT`.
    dtype:
        Numeric dtype for multipers, typically np.float64.
    validate:
        If True, perform filtration-compatibility checks before insertion.

    Returns
    -------
    st:
        A `multipers.SimplexTreeMulti` with `kcritical=True`.
    """
    try:
        import multipers as mp
    except ImportError as e:
        raise ImportError(
            "multipers is not installed. Install it first, e.g. `pip install multipers`, "
            "together with its documented dependencies."
        ) from e

    bif.check_filtval_order()

    # Normalize all grade lists once.
    vertex_grades: List[List[Grade]] = [
        _normalize_grade_list(gs, bif.tol) for gs in bif.filtvalsV
    ]
    edge_grades: List[List[Grade]] = [
        _normalize_grade_list(gs, bif.tol) for gs in bif.filtvalsE
    ]
    tri_grades: List[List[Grade]] = [
        _normalize_grade_list(gs, bif.tol) for gs in bif.filtvalsT
    ]

    st = mp.SimplexTreeMulti(
        num_parameters=2,
        kcritical=True,
        dtype=dtype,
    )

    # Insert vertices first.
    for v, grades_v in enumerate(vertex_grades):
        if len(grades_v) == 0:
            raise ValueError(f"Vertex {v} has no filtration grades.")
        for g in grades_v:
            st.insert([int(v)], list(g))

    eu = bif.E[:,0]
    ev = bif.E[:,1]
    # Insert edges next.
    for e_idx, (u, v) in enumerate(zip(eu, ev)):
        u = int(u)
        v = int(v)
        grades_e = edge_grades[e_idx]
        if len(grades_e) == 0:
            raise ValueError(f"Edge {e_idx} = ({u}, {v}) has no filtration grades.")

        if validate:
            gu = vertex_grades[u]
            gv = vertex_grades[v]
            for g in grades_e:
                if not _exists_face_grade_below(g, gu, bif.tol):
                    raise ValueError(
                        f"Edge {e_idx} grade {g} is incompatible with vertex {u} grades {gu}."
                    )
                if not _exists_face_grade_below(g, gv, bif.tol):
                    raise ValueError(
                        f"Edge {e_idx} grade {g} is incompatible with vertex {v} grades {gv}."
                    )

        for g in grades_e:
            st.insert(sorted([u, v]), list(g))

    
    # Build a lookup for boundary edges of triangles.
    edge_index: Dict[Tuple[int, int], int] = {}
    for e_idx, (u, v) in enumerate(zip(eu, ev)):
        a, b = int(u), int(v)
        if a > b:
            a, b = b, a
        key = (a, b)
        if key in edge_index:
            raise ValueError(f"Duplicate undirected edge {key} in edge list.")
        edge_index[key] = e_idx

    # Insert triangles last.
    T = np.asarray(bif.T, dtype=np.int32)
    if T.ndim != 2 or T.shape[1] != 3:
        raise ValueError(f"`bif.T` must have shape (n_triangles, 3), got {T.shape}.")

    for t_idx, (a, b, c) in enumerate(T):
        a = int(a)
        b = int(b)
        c = int(c)
        simplex = tuple(sorted((a, b, c)))
        grades_t = tri_grades[t_idx]
        if len(grades_t) == 0:
            raise ValueError(f"Triangle {t_idx} = {simplex} has no filtration grades.")

        eab = edge_index.get((a, b) if a < b else (b, a))
        ebc = edge_index.get((b, c) if b < c else (c, b))
        eac = edge_index.get((a, c) if a < c else (c, a))
        if eab is None or ebc is None or eac is None:
            raise ValueError(
                f"Triangle {t_idx} = {simplex} is missing at least one boundary edge."
            )

        if validate:
            gab = edge_grades[eab]
            gbc = edge_grades[ebc]
            gac = edge_grades[eac]
            for g in grades_t:
                if not _exists_face_grade_below(g, gab, bif.tol):
                    raise ValueError(
                        f"Triangle {t_idx} grade {g} is incompatible with edge {(a, b)} grades {gab}."
                    )
                if not _exists_face_grade_below(g, gbc, bif.tol):
                    raise ValueError(
                        f"Triangle {t_idx} grade {g} is incompatible with edge {(b, c)} grades {gbc}."
                    )
                if not _exists_face_grade_below(g, gac, bif.tol):
                    raise ValueError(
                        f"Triangle {t_idx} grade {g} is incompatible with edge {(a, c)} grades {gac}."
                    )

        for g in grades_t:
            st.insert(list(simplex), list(g))

    return st

