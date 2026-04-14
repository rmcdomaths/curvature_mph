from dataclasses import dataclass
from typing import Tuple, Dict
import numpy as np


Grade = Tuple[float, float]

def grade_join(a: Grade, b: Grade) -> Grade:
    """Join in (R^2, product order): componentwise max."""
    return (max(a[0], b[0]), max(a[1], b[1]))


@dataclass
class SimplicialBifiltration:
    """
    Multicritical geodesic simplicial bifiltration stored as staircase grades per simplex.

    Filtration coordinates:
    - first coordinate (`r`): geodesic radius 
    - second coordinate (`c`): scalar value threshold

    Each simplex has a staircase list of grades `(r, c)` with increasing `r` and
    decreasing `c` (Pareto-minimal corners).
    """
    V: np.ndarray  # vertices, shape (n, 3)
    E: np.ndarray  # unique undirected edges, shape (m, 2)
    T: np.ndarray  # triangles, shape (t, 3)
    filtvalsV: list[list[tuple[float, float]]]  # vertex staircase grades
    filtvalsE: list[list[tuple[float, float]]]  # edge staircase grades
    filtvalsT: list[list[tuple[float, float]]]  # triangle staircase grades
    tol: float = 1e-10

    def scale_radius(self, factor: float) -> "SimplicialBifiltration":
        """
        Return a new bifiltration with the radius coordinate scaled by `factor`.

        Filtration grades are stored as `(r, c)`, so this scales only the first
        coordinate and leaves the second coordinate c thresholds unchanged.
        """
        if factor <= 0:
            raise ValueError(f"`factor` must be positive, got {factor}") #negative factor breaks staircase order, so order of lists in filtvalsV/filtvalsE/filtvalsT would have to be reversed

        def _scale(vals: list[list[Grade]]) -> list[list[Grade]]:
            return [[(factor * r, c) for (r, c) in simplex_vals] for simplex_vals in vals]

        return SimplicialBifiltration(
            V=np.array(self.V, copy=True),
            E=np.array(self.E, copy=True),
            T=np.array(self.T, copy=True),
            filtvalsV=_scale(self.filtvalsV),
            filtvalsE=_scale(self.filtvalsE),
            filtvalsT=_scale(self.filtvalsT),
            tol=self.tol,
        )

    def scale_scalar_value(self, factor: float) -> "SimplicialBifiltration":
        """
        Return a new bifiltration with the scalar-value coordinate scaled by `factor`.

        Filtration grades are stored as `(r, c)`, so this scales only the second
        coordinate c and leaves radii unchanged.
        """
        if factor <= 0:
            raise ValueError(f"`factor` must be positive, got {factor}") #negative factor breaks staircase order, so order of lists in filtvalsV/filtvalsE/filtvalsT would have to be reversed
 
        def _scale(vals: list[list[Grade]]) -> list[list[Grade]]:
            return [[(r, factor * c) for (r, c) in simplex_vals] for simplex_vals in vals]

        return SimplicialBifiltration(
            V=np.array(self.V, copy=True),
            E=np.array(self.E, copy=True),
            T=np.array(self.T, copy=True),
            filtvalsV=_scale(self.filtvalsV),
            filtvalsE=_scale(self.filtvalsE),
            filtvalsT=_scale(self.filtvalsT),
            tol=self.tol,
        )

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
                filtvalsV=filtvalsV_q,
                filtvalsE=filtvalsE_q,
                filtvalsT=filtvalsT_q,
                tol=self.tol,
            )

            # Sanity check after quantization.
            out.check_filtval_order()
            return out
