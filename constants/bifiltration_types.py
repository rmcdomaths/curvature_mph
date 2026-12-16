from dataclasses import dataclass
from typing import Tuple, Dict
import numpy as np
from numpy.typing import NDArray


Grade = Tuple[float, float]
GradeArray = NDArray[np.float64]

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

    Each simplex has a float64 array of grades `(r, c)` with increasing `r` and
    decreasing `c` (Pareto-minimal corners).
    """
    V: np.ndarray  # vertices, shape (n, 3)
    E: np.ndarray  # unique undirected edges, shape (m, 2)
    T: np.ndarray  # triangles, shape (t, 3)
    filtvalsV: list[GradeArray]  # each array has shape (n_corners, 2)
    filtvalsE: list[GradeArray]
    filtvalsT: list[GradeArray]
    tol: float = 1e-10

    def __post_init__(self) -> None:
        # Accept existing list-based callers, but store only numeric grade arrays.
        for name in ("filtvalsV", "filtvalsE", "filtvalsT"):
            arrays = []
            for index, values in enumerate(getattr(self, name)):
                array = np.asarray(values, dtype=np.float64)
                if array.shape == (0,):
                    array = array.reshape(0, 2)
                if array.ndim != 2 or array.shape[1] != 2:
                    raise ValueError(f"{name}[{index}] must have shape (n_corners, 2), got {array.shape}.")
                arrays.append(np.ascontiguousarray(array))
            setattr(self, name, arrays)

    def scale_radius(self, factor: float) -> "SimplicialBifiltration":
        """
        Return a new bifiltration with the radius coordinate scaled by `factor`.

        Filtration grades are stored as `(r, c)`, so this scales only the first
        coordinate and leaves the second coordinate c thresholds unchanged.
        """
        if factor <= 0:
            raise ValueError(f"`factor` must be positive, got {factor}") #negative factor breaks staircase order, so order of lists in filtvalsV/filtvalsE/filtvalsT would have to be reversed

        def _scale(vals: list[GradeArray]) -> list[GradeArray]:
            scale = np.array([factor, 1.0])
            return [grades * scale for grades in vals]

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
 
        def _scale(vals: list[GradeArray]) -> list[GradeArray]:
            scale = np.array([1.0, factor])
            return [grades * scale for grades in vals]

        return SimplicialBifiltration(
            V=np.array(self.V, copy=True),
            E=np.array(self.E, copy=True),
            T=np.array(self.T, copy=True),
            filtvalsV=_scale(self.filtvalsV),
            filtvalsE=_scale(self.filtvalsE),
            filtvalsT=_scale(self.filtvalsT),
            tol=self.tol,
        )

    def check_filtval_order(self) -> None:
        """
        Validate staircase ordering on vertices, edges, and triangles.

        In every staircase, radius must be nondecreasing and curvature nonincreasing
        up to `tol`.
        """
        for label, values in (("Vertex", self.filtvalsV), ("Edge", self.filtvalsE), ("Triangle", self.filtvalsT)):
            if not values:
                continue
            lengths = np.fromiter((len(grades) for grades in values), dtype=np.int64)
            offsets = np.cumsum(lengths)
            grades = np.concatenate(values, axis=0)
            invalid = ((grades[1:, 0] < grades[:-1, 0] - self.tol)
                       | (grades[1:, 1] > grades[:-1, 1] + self.tol))
            # Adjacent rows belonging to different simplices need no comparison.
            boundaries = offsets[:-1] - 1
            invalid[boundaries[(boundaries >= 0) & (boundaries < invalid.size)]] = False
            if np.any(invalid):
                row = int(np.flatnonzero(invalid)[0]) + 1
                index = int(np.searchsorted(offsets, row, side="right"))
                raise ValueError(f"{label} {index} has invalid (radius, curvature) staircase order.")

    def count_filtration_values(
        self,
        *,
        include_vertices: bool = True,
        include_edges: bool = True,
        include_triangles: bool = True,
    ) -> Dict[str, int]:
        """
        Count filtration grades (radius, curvature) for selected simplex types.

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
        """Floor grades to a grid and recompress each Pareto staircase.

        Preserve the historical argument mapping: ``c_bin_size``/``c_origin``
        apply to coordinate 0 (radius), and ``r_bin_size``/``r_origin`` to
        coordinate 1 (internal curvature). The names predate the coordinate swap.
        The tolerance offset at bin boundaries and compression comparisons are
        unchanged. Geometry is not recomputed.
        """
        if c_bin_size <= 0:
            raise ValueError(f"`c_bin_size` must be positive, got {c_bin_size}")
        if r_bin_size <= 0:
            raise ValueError(f"`r_bin_size` must be positive, got {r_bin_size}")
        self.check_filtval_order()
        if self.count_filtration_values()["total"] == 0:
            raise ValueError("Cannot quantize an empty bifiltration.")

        origin = np.array([c_origin, r_origin], dtype=np.float64)
        step = np.array([c_bin_size, r_bin_size], dtype=np.float64)
        tol = self.tol

        def _quantize_staircases(values: list[GradeArray]) -> list[GradeArray]:
            if not values:
                return []
            lengths = np.fromiter((len(grades) for grades in values), dtype=np.int64)
            offsets = np.concatenate(([0], np.cumsum(lengths)))
            grades = np.concatenate(values, axis=0)
            quantized = origin + np.floor((grades - origin + tol) / step) * step
            result = []
            for start, stop in zip(offsets[:-1], offsets[1:]):
                corners = quantized[start:stop]
                differences = np.diff(corners, axis=0)
                if (np.all((differences[:, 0] == 0) | (differences[:, 0] > tol))
                        and np.all((differences[:, 1] == 0) | (differences[:, 1] < -tol))):
                    # On a monotone grid whose distinct steps exceed tolerance,
                    # keep the last (lowest-curvature) corner of each radius bin,
                    # then discard bins with no strict curvature improvement.
                    keep = np.ones(len(corners), dtype=bool)
                    keep[:-1] = differences[:, 0] != 0
                    compressed = corners[keep]
                    keep = np.ones(len(compressed), dtype=bool)
                    keep[1:] = compressed[1:, 1] < compressed[:-1, 1] - tol
                    result.append(compressed[keep])
                    continue
                # Compression retains the same tolerance-anchored comparisons as
                # the original algorithm for small steps or near-monotone input.
                out = np.empty_like(corners)
                count = 0
                for first, second in corners:
                    if count == 0:
                        out[count] = first, second
                        count += 1
                    elif abs(first - out[count - 1, 0]) <= tol:
                        if second < out[count - 1, 1] - tol:
                            out[count - 1] = first, second
                    elif second < out[count - 1, 1] - tol:
                        out[count] = first, second
                        count += 1
                result.append(out[:count].copy())
            return result

        out = SimplicialBifiltration(
            V=np.array(self.V, copy=True),
            E=np.array(self.E, copy=True),
            T=np.array(self.T, copy=True),
            filtvalsV=_quantize_staircases(self.filtvalsV),
            filtvalsE=_quantize_staircases(self.filtvalsE),
            filtvalsT=_quantize_staircases(self.filtvalsT),
            tol=self.tol,
        )
        out.check_filtval_order()
        return out
