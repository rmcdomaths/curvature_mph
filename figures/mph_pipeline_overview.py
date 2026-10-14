"""Two-domain main-text pipeline, with an explicitly synthetic RBC feature panel.

Run ``python -m figures.mph_pipeline_overview`` with DENDRITIC_SPINE_DATA_DIR.
Set RBC_FEATURE_CSV to replace the synthetic feature cloud; see figures/README.md.
No classifier is fitted here. All computed quantities and placeholder status are
retained in the JSON/NPZ sidecars, even though placeholder text is omitted in art.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize, to_rgb
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter
import multipers as mp
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR, DS_MINIMAL_PRESENTATIONS_ROOT,
    DS_PUBLICATION_FIGURES_DIR, REPOSITORY_ROOT,
)
from constants.specifications import (
    PresetFiltrationSpecifications, Routine, TLandscapeSpecification,
    TMPHSpecification,
)
from figures.ds.bifiltration_panels import (
    BifiltrationMeshStyle, plot_projected_bifiltration_slice, project_vertices,
)
from figures.ds.survival_panels import plot_human_annotation_region, style_comparison_axis
from figures.ds.style import (
    HUMAN_ANNOTATION_COLOR, HILBERT_SURVIVAL_LINE_COLOR, HILBERT_SURVIVAL_MARKER_COLOR,
)
from preprocess.bio_data import TRBC, TDS
from scripts.ds.curvature_range_from_saved_percentiles import curvature_range_from_saved_percentiles
from scripts.ds.hilbert_count import count_survival_function
from scripts.ds.hilbert_matrix_from_saved_minpres import hilbert_matrix_from_saved_minpres
from scripts.ds.precompute_minimal_presentations import minimal_presentation_directory
from tda.bifiltration_slices import bifiltration_masks
from tda.filtrations import TFiltration
from tda.mph import TMPH
from tda.vectorizations import TVectorize


# Scientific settings: RBC changes requested for this figure only.
RBC_FILE = "000136"
RBC_CLASS = "0.00_discocyte"
RBC_PRINCIPAL_RADIUS = 8
RBC_CLIP_PERCENTILES = 3
RBC_CURVATURE_SCALE = 300.0
RBC_RADIUS_BIN = 0.5
RBC_CURVATURE_BIN = 0.5
RBC_DISTANCE_RANGE = (0.0, 50.0)
RBC_CURVATURE_RANGE = (0.0, 50.0)  # natural c = 300 k1; decreases upwards
RBC_RESOLUTION = (100, 100)
DENDRITE_FILE = "d011"

# Display grades and cameras do not change the vectorization/integration boxes.
RBC_RADII = (0.0, 6.0, 12.0)
RBC_CURVATURES = (25.0, 15.0, 5.0)  # bottom to top
DS_RADII = (0.1, 0.5, 0.8)
DS_CURVATURES = (60.0, 30.0, 5.0)  # bottom to top
RBC_VIEW = (25.0, -60.0, 0.0)
DS_CONTEXT_DISTANCE_RANGE = (0, 0.9)
DS_CONTEXT_CURVATURE_RANGE = (0.0, 80.0)
DS_CONTEXT_RESOLUTION = (160, 160)
SURVIVAL_MAX_THRESHOLD = 25
HILBERT_DISPLAY_MAX = 20  # Colour saturation only; matrix counts stay unchanged.
FIGURE_SIZE = (7.0, 3.15)
RBC_CURVATURE_MESH_COLOR_RANGE = (0.0, 50.0)  # Display only.
DS_CURVATURE_MESH_COLOR_RANGE = (-5.0, 50.0)  # Display only.
BIFILTRATION_COLOR = "#527b9b"
BIFILTRATION_STYLE = BifiltrationMeshStyle(
    edge_width=.035, edge_color="#23435a", vertex_size=.22,
    vertex_color="#173a5e", ambient=.68, diffuse=.32,
)
# Match the lower panel of the user-supplied classification figure.
CLASS_COLORS = {"spherocyte": "#f6d746", "stomatocyte": "#f88932", "discocyte": "#c74d69"}
# Hand-drawn layout placeholders in axes fractions, NOT fitted decision regions.
# Applied only with synthetic data; real CSV mode never adds these polygons.
PLACEHOLDER_REGIONS = {
    "spherocyte": [(0, 0), (.30, 0), (.27, .13), (.20, .25), (.11, .34), (0, .49)],
    "stomatocyte": [(.41, 0), (1, 0), (1, 1), (.86, .86), (.76, .70),
                    (.66, .57), (.55, .49), (.47, .35), (.40, .20)],
}
RBC_FEATURE_CSV: Path | None = None  # Or set the RBC_FEATURE_CSV environment variable.
PLACEHOLDER_SEED = 24
COMPUTE = Routine(True, False, False, False)


@dataclass
class PipelineData:
    """Arrays use (distance, internal curvature); natural curvature decreases."""

    rbc: TFiltration
    dendrite: TFiltration
    landscapes: np.ndarray  # (level, distance, curvature), homological degree 1
    loop_integrals: np.ndarray  # unscaled area-weighted integrals, levels 1 and 2
    hilbert_roi: np.ndarray
    hilbert_context: np.ndarray
    ds_curvature_range: tuple[float, float]
    ds_view: tuple[float, float, float]
    features: list[dict]
    metadata: dict


def _input_record(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest()}


def landscape_integrals(
    landscapes: np.ndarray,
    distance_range: tuple[float, float],
    curvature_range: tuple[float, float],
) -> np.ndarray:
    """Rectangle quadrature on multipers' endpoint-excluded uniform grid.

    Input axes are (level, distance, internal curvature). Positive cell area
    integrates in natural c despite its decreasing sampling order. These are
    physical parameter-area integrals, distinct from the legacy raw grid sums.
    """
    values = np.asarray(landscapes, dtype=float)
    if values.ndim != 3 or 0 in values.shape or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Landscapes must be finite nonnegative (level, distance, curvature) arrays.")
    bounds = np.asarray([distance_range, curvature_range], dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(np.diff(bounds, axis=1) <= 0):
        raise ValueError("Integral bounds must be finite increasing pairs.")
    cell_area = float(np.prod(bounds[:, 1] - bounds[:, 0]) / np.prod(values.shape[1:]))
    return values.sum(axis=(1, 2)) * cell_area


def load_rbc_feature_csv(path: str | Path) -> list[dict]:
    """Read raw loop integrals, preserving sample IDs and merging stomatocyte I/II.

    Required columns: sample_id, class, loop_score_1, loop_score_2. Optional
    is_example is true for exactly one discocyte corresponding to the mesh.
    CSV scores must be unscaled area integrals over this recipe's box; no feature
    scaling or classifier is applied. The highlighted row is used as supplied.
    """
    aliases = {"stomatocyte_i": "stomatocyte", "stomatocyte_ii": "stomatocyte",
               "stomatocyte_1": "stomatocyte", "stomatocyte_2": "stomatocyte"}
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "class", "loop_score_1", "loop_score_2"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"RBC CSV requires columns {sorted(required)}.")
        for line, raw in enumerate(reader, start=2):
            label = raw["class"].strip().lower().replace(" ", "_")
            label = aliases.get(label, label)
            if label not in CLASS_COLORS:
                raise ValueError(f"RBC CSV line {line}: unsupported class {label!r}.")
            scores = np.array([float(raw["loop_score_1"]), float(raw["loop_score_2"])])
            if not np.isfinite(scores).all() or np.any(scores < 0) or scores[1] > scores[0] + 1e-8:
                raise ValueError(f"RBC CSV line {line}: raw integrals must satisfy 0 <= I2 <= I1.")
            sample_id = raw["sample_id"].strip()
            if not sample_id:
                raise ValueError(f"RBC CSV line {line}: sample_id must not be empty.")
            flag = (raw.get("is_example") or "").strip().lower()
            if flag not in {"", "0", "1", "false", "true"}:
                raise ValueError(f"RBC CSV line {line}: is_example must be true/false or 1/0.")
            rows.append({"sample_id": sample_id, "class": label,
                         "loop_score_1": float(scores[0]), "loop_score_2": float(scores[1]),
                         "is_example": flag in {"1", "true"}})
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("RBC CSV must contain nonempty, unique sample IDs.")
    highlighted = [r for r in rows if r["is_example"]]
    if len(highlighted) != 1 or highlighted[0]["class"] != "discocyte":
        raise ValueError("Mark exactly one discocyte row is_example=true.")
    if highlighted[0]["sample_id"] != RBC_FILE:
        raise ValueError(f"The highlighted sample_id must match the displayed mesh: {RBC_FILE}.")
    if {r["class"] for r in rows} != set(CLASS_COLORS):
        raise ValueError("RBC CSV must contain discocyte, stomatocyte, and spherocyte classes.")
    return rows


def placeholder_rbc_features(loop_integrals: np.ndarray) -> list[dict]:
    """SYNTHETIC cloud for layout only; the highlighted discocyte is computed.

    Clusters encode the user's qualitative class arrangement, not measured
    separation, a trained classifier, predictions, or performance. I2 <= I1 is
    retained because ordered nonnegative landscapes imply ordered raw integrals.
    """
    first, second = map(float, loop_integrals)
    if not np.isfinite([first, second]).all() or not 0 < second <= first:
        raise ValueError("The illustrative discocyte needs positive ordered loop integrals.")
    rng = np.random.default_rng(PLACEHOLDER_SEED)
    rows = []
    # Positive lognormal clouds echo the reference's compact spherocytes,
    # horizontally spread stomatocytes, and vertically spread discocytes.
    for label, center, spread, count in (
        ("spherocyte", (.065 * first, .065 * second), (.12, .16), 18),
        ("stomatocyte", (2.0 * first, .40 * second), (.42, .42), 24),
        ("discocyte", (.70 * first, 1.0 * second), (.24, .52), 64),
    ):
        for index, values in enumerate(rng.lognormal(np.log(center), spread, size=(count, 2))):
            x, y = values
            rows.append({"sample_id": f"SYNTHETIC-{label}-{index:02d}", "class": label,
                         "loop_score_1": float(x), "loop_score_2": float(min(y, x)),
                         "is_example": False})
    rows.append({"sample_id": RBC_FILE, "class": "discocyte", "loop_score_1": first,
                 "loop_score_2": second, "is_example": True})
    return rows


def _horizontal_view(vertices: np.ndarray) -> tuple[float, float, float]:
    """Rigid camera only: put the first PCA direction along the horizontal shaft."""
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


def _component_count(filtration: TFiltration, masks: tuple[np.ndarray, ...]) -> int:
    vertices, edges, _ = masks
    selected_edges = filtration.filtration.E[edges]
    graph = coo_matrix((np.ones(len(selected_edges)), (selected_edges[:, 0], selected_edges[:, 1])),
                       shape=(len(vertices), len(vertices))).tocsr()
    return int(connected_components(graph[vertices][:, vertices], directed=False, return_labels=False))


def prepare_pipeline(data_dir: str | Path, rbc_feature_csv: str | Path | None = None) -> PipelineData:
    """Compute the example RBC and verify nine d011 slices against saved H0 MPH."""
    # Reject malformed supplied data before any expensive mesh computation.
    features = load_rbc_feature_csv(rbc_feature_csv) if rbc_feature_csv is not None else None
    config = PAPER_HILBERT_COUNT_CONFIGURATION
    if (config.distance_filtration, config.curvature_type, config.curvature_filtration) != (
        "geodesic", "gaussian_prod", "superlevel"
    ):
        raise ValueError("This recipe requires the geodesic Gaussian-product superlevel paper configuration.")
    print("Computing discocyte k1-superlevel bifiltration and two loop landscapes", flush=True)
    rbc_data = TRBC(RBC_FILE, REPOSITORY_ROOT / "data" / RBC_CLASS, None,
                   principal_radius=RBC_PRINCIPAL_RADIUS, clip_curvature_percentiles=RBC_CLIP_PERCENTILES)
    rbc_spec = PresetFiltrationSpecifications("geodesic", "k1", "superlevel").get("RBC")
    rbc_spec.scale_curvature = RBC_CURVATURE_SCALE
    rbc = TFiltration(rbc_data, rbc_spec)
    # Legacy quantize argument names are swapped relative to stored (r, -c).
    rbc.filtration = rbc.filtration.quantize(c_bin_size=RBC_RADIUS_BIN, r_bin_size=RBC_CURVATURE_BIN)
    mph = TMPH(rbc, TMPHSpecification([1], quantize=False), COMPUTE)
    spec = TLandscapeSpecification([1], [2], RBC_DISTANCE_RANGE, RBC_CURVATURE_RANGE, RBC_RESOLUTION)
    landscapes = TVectorize(mph, spec, COMPUTE).computed["landscape_degree_1"]
    if np.any(landscapes[1] > landscapes[0] + 1e-5):
        raise ValueError("Landscape levels are not ordered.")
    integrals = landscape_integrals(landscapes, RBC_DISTANCE_RANGE, RBC_CURVATURE_RANGE)

    print("Computing d011 bifiltration and loading saved Hilbert counts", flush=True)
    directory = minimal_presentation_directory(
        DS_MINIMAL_PRESENTATIONS_ROOT, config.distance_filtration, config.curvature_type,
        config.curvature_filtration, config.mesh_type, config.principal_radius,
    )
    dendrite_data = TDS(DENDRITE_FILE, Path(data_dir), directory, mesh_type=config.mesh_type,
                        principal_radius=config.principal_radius, load_spine_counts=True,
                        exclude_flagged_spine_annotations=config.exclude_flagged_spine_annotations)
    dendrite = TFiltration(dendrite_data, PresetFiltrationSpecifications(
        config.distance_filtration, config.curvature_type, config.curvature_filtration).get("DS"))
    curvature_range, percentile_path = curvature_range_from_saved_percentiles(
        config.mesh_type, config.principal_radius, config.curvature_type,
        (config.lower_percentile, config.upper_percentile), DS_CURVATURE_PERCENTILES_DIR,
    )
    for display, roi in ((DS_CONTEXT_DISTANCE_RANGE, config.distance_range()),
                         (DS_CONTEXT_CURVATURE_RANGE, curvature_range)):
        if not display[0] < roi[0] < roi[1] < display[1]:
            raise ValueError("Display ranges must strictly enclose the paper ROI.")
    def hilbert(distance: tuple, curvature: tuple, resolution: tuple) -> np.ndarray:
        return hilbert_matrix_from_saved_minpres(
            dendrite_data, config.distance_filtration, config.curvature_type,
            config.curvature_filtration, distance, curvature, resolution,
        )
    roi = hilbert(config.distance_range(), curvature_range, config.hilbert_resolution)
    context = hilbert(DS_CONTEXT_DISTANCE_RANGE, DS_CONTEXT_CURVATURE_RANGE, DS_CONTEXT_RESOLUTION)
    saved = TMPH(dendrite, TMPHSpecification([0], compute_targets="minpres"), Routine(False, False, True, False))
    exact = np.asarray(mp.point_measure.integrate_measure(
        *saved.get_signed_measure(0, "hilbert", "exact"),
        filtration_grid=[np.asarray(DS_RADII), -np.asarray(DS_CURVATURES)],
    ))
    checks = []
    for i, radius in enumerate(DS_RADII):
        for j, curvature in enumerate(DS_CURVATURES):
            masks = bifiltration_masks(dendrite.filtration, -curvature, radius)
            count = _component_count(dendrite, masks)
            if count != exact[i, j]:
                raise ValueError(f"d011 slice {(radius, curvature)}: {count} components != saved H0 {exact[i, j]}.")
            checks.append({"r": radius, "c": curvature, "components": count,
                           "simplex_counts": [int(mask.sum()) for mask in masks]})
    ds_view = _horizontal_view(np.asarray(dendrite_data.mesh.vertices))
    if features is None:
        features = placeholder_rbc_features(integrals)
    highlight = next(row for row in features if row["is_example"])
    if rbc_feature_csv is not None and not np.allclose(
        [highlight["loop_score_1"], highlight["loop_score_2"]], integrals, rtol=.01, atol=.5,
    ):
        raise ValueError(
            f"CSV example scores disagree with the displayed landscapes: expected {integrals.tolist()}. "
            "Supply unscaled parameter-area integrals (not raw grid sums or standardized scores). "
            "Matching tolerance is 1% plus 0.5 for rounding."
        )
    metadata = {
        "figure": "mph_pipeline_overview", "array_coordinate_order": ["distance", "internal curvature"],
        "recipe_source": _input_record(Path(__file__)),
        "geodesic_definition": "Mesh-edge shortest paths weighted by Euclidean edge lengths.",
        "rbc": {
            "sample": RBC_FILE, "mesh": _input_record(rbc_data.obj_file), "class": RBC_CLASS,
            "principal_radius": RBC_PRINCIPAL_RADIUS, "clip_percentiles": RBC_CLIP_PERCENTILES,
            "filtration": vars(rbc_spec), "homological_degree": 1, "levels": [1, 2],
            "quantization": {"method": "floor", "coordinate_order": ["r", "-300 k1"],
                             "bin_widths": [RBC_RADIUS_BIN, RBC_CURVATURE_BIN], "origins": [0, 0]},
            "vectorization": vars(spec), "module_approximation": "multipers default module approximation",
            "sampling": "r lower-inclusive/upper-exclusive; natural c upper-inclusive/lower-exclusive",
            "integral_definition": "sum(lambda) * delta_r * abs(delta_c); unscaled rectangle quadrature",
            "loop_integrals": integrals.tolist(), "raw_grid_sums": landscapes.sum(axis=(1, 2), dtype=float).tolist(),
            "view": RBC_VIEW, "slice_radii": RBC_RADII, "slice_curvatures": RBC_CURVATURES,
        },
        "rbc_feature_panel": {
            "is_placeholder": rbc_feature_csv is None,
            "source": _input_record(Path(rbc_feature_csv)) if rbc_feature_csv is not None else "synthetic class clouds",
            "seed": PLACEHOLDER_SEED if rbc_feature_csv is None else None,
            "interpretation": "Feature scatter only; no classifier, decision boundaries, predictions, or accuracy computed.",
            "feature_scaling": "none; input CSV must contain raw parameter-area integrals",
            "example_matching_tolerance": {"relative": .01, "absolute": .5},
            "excluded_feature": "spike score; echinocytes omitted",
            "highlight_minus_computed_integrals": [highlight[f"loop_score_{i+1}"] - float(integrals[i]) for i in range(2)],
            "rows": features,
        },
        "dendrite": {
            "sample": DENDRITE_FILE, "mesh": _input_record(dendrite_data.obj_file),
            "human_spine_counts": [int(count) for count in dendrite_data.spine_counts],
            "human_annotation_files": [_input_record(Path(data_dir) / f"spine_head_analysis.trial_{trial}.csv")
                                       for trial in (1, 2, 3, 4)],
            "human_count_display": "four trial counts: dashed lines and top markers; shading spans their min/max",
            "configuration": asdict(config), "curvature_range": list(curvature_range), "degree": 0,
            "minimal_presentation": _input_record(directory / f"{DENDRITE_FILE}_minpres.pkl"),
            "percentile_table": _input_record(percentile_path), "view": ds_view,
            "view_method": "PCA-aligned camera; original geometry and filtration unchanged",
            "slice_checks": checks, "hilbert_sampling": "both endpoints included",
            "context_distance_range": DS_CONTEXT_DISTANCE_RANGE, "context_curvature_range": DS_CONTEXT_CURVATURE_RANGE,
            "context_resolution": DS_CONTEXT_RESOLUTION,
            "survival_definition": "fraction of configured ROI matrix entries >= integer threshold; equal grid weights",
        },
        "versions": {name: version(name) for name in ("numpy", "matplotlib", "multipers", "libigl", "scipy", "trimesh")},
    }
    return PipelineData(rbc, dendrite, landscapes, integrals, roi, context,
                        tuple(curvature_range), ds_view, features, metadata)


def _axes(fig, x: float, y: float, width: float, height: float):
    return fig.add_axes((x / FIGURE_SIZE[0], y / FIGURE_SIZE[1], width / FIGURE_SIZE[0], height / FIGURE_SIZE[1]))


def _text(fig, x: float, y: float, label: str, **kwargs) -> None:
    fig.text(x / FIGURE_SIZE[0], y / FIGURE_SIZE[1], label, **kwargs)


def _arrow(fig, start: tuple, end: tuple, color: str = "#707070", *,
           arrowstyle: str = "-|>", mutation_scale: float = 7,
           linewidth: float = .7, **kwargs) -> None:
    fig.add_artist(FancyArrowPatch(
        (start[0] / FIGURE_SIZE[0], start[1] / FIGURE_SIZE[1]),
        (end[0] / FIGURE_SIZE[0], end[1] / FIGURE_SIZE[1]), transform=fig.transFigure,
        arrowstyle=arrowstyle, mutation_scale=mutation_scale,
        linewidth=linewidth, color=color, **kwargs,
    ))


def _curvature_mesh(ax, filtration: TFiltration, view: tuple) -> tuple:
    """Depth-sorted curvature-coloured input mesh; colour limits are display-only."""
    data = filtration.t_bio_data
    spec = filtration.filtration_specification
    vertices = project_vertices(np.asarray(data.mesh.vertices), view)
    triangles = vertices[np.asarray(data.mesh.faces)]
    values = np.asarray(data.curvatures[spec.curvature_type]) * spec.scale_curvature
    # Saturate colours outside the display range without changing filtration values.
    low, high = (RBC_CURVATURE_MESH_COLOR_RANGE if isinstance(data, TRBC)
                 else DS_CURVATURE_MESH_COLOR_RANGE)
    norm = Normalize(low, high, clip=True)
    cmap = plt.get_cmap("magma_r")
    colors = cmap(norm(values))[np.asarray(data.mesh.faces)].mean(axis=1)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-15)
    colors[:, :3] *= (.68 + .32 * np.abs(normals @ np.array([-.3, .4, .866])))[:, None]
    order = np.argsort(triangles[:, :, 2].mean(axis=1), kind="stable")
    ax.add_collection(PolyCollection(triangles[order, :, :2], facecolors=colors[order],
                                     edgecolors="none", rasterized=True))
    lo, hi = vertices[:, :2].min(axis=0), vertices[:, :2].max(axis=0)
    margin = .03 * (hi - lo)
    ax.set(xlim=(lo[0] - margin[0], hi[0] + margin[0]), ylim=(lo[1] - margin[1], hi[1] + margin[1]), aspect="equal")
    ax.axis("off")
    return matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), (float(low), float(high))


def _mesh_grid(fig, filtration: TFiltration, *, bottom: float, radii: tuple,
               curvatures: tuple, view: tuple) -> list[dict]:
    # Reserve the right gutter for the curvature direction and its full label.
    left, width, height = 1.25, 1.80, 1.00
    records = []
    for row, curvature in enumerate(curvatures):
        y = bottom + row * height / 3
        _text(fig, left - .005, y + height / 6, f"{curvature:g}", ha="right", va="center", fontsize=7)
        for col, radius in enumerate(radii):
            ax = _axes(fig, left + col * width / 3, y, width / 3, height / 3)
            masks = bifiltration_masks(filtration.filtration, -curvature, radius)
            # Faces/edges already represent their incident vertices. Draw only
            # residual isolated points, retaining all original masks in checks.
            covered = np.zeros(len(masks[0]), dtype=bool)
            covered[filtration.filtration.T[masks[2]].ravel()] = True
            covered[filtration.filtration.E[masks[1]].ravel()] = True
            display_masks = (masks[0] & ~covered, masks[1], masks[2])
            plot_projected_bifiltration_slice(
                ax, filtration.filtration, display_masks, color=BIFILTRATION_COLOR,
                view=view, smooth_lighting=True, style=BIFILTRATION_STYLE,
            )
            records.append({"r": radius, "c": curvature, "simplex_counts": [int(m.sum()) for m in masks]})
            if row == 0:
                _text(fig, left + (col + .5) * width / 3, bottom - .09,
                      f"{radius:g}", ha="center", fontsize=7)
    _arrow(fig, (left, bottom + height + .025), (left + width, bottom + height + .025))
    _text(fig, left + width / 2, bottom + height + .055, "radius", ha="center", fontsize=7.5)
    arrow_x = left + width + .07
    _arrow(fig, (arrow_x, bottom + .02), (arrow_x, bottom + height - .02))
    curvature_label = (r"curvature $\kappa_1$" if filtration.filtration_specification.curvature_type == "k1"
                       else r"curvature $\kappa_1\kappa_2$")
    _text(fig, arrow_x + .085, bottom + height / 2, curvature_label,
          rotation=270, ha="center", va="center", fontsize=7.5)
    return records


def _feature_panel(ax, rows: list[dict], *, is_placeholder: bool) -> dict:
    """Reference-style log feature plane; decorative regions only for placeholders.

    Zero scores from a future real CSV are retained using symlog on the affected
    axis, with its linear threshold recorded. Positive scores use ordinary log.
    Only tick labels are divided by powers of ten; source scores stay unscaled.
    """
    display = {"class_colors": CLASS_COLORS, "marker": "o", "tick_divisors": [1000, 100],
               "background_is_placeholder": is_placeholder,
               "background_method": "hand-drawn axes-fraction polygons; no classifier" if is_placeholder else "none",
               "background_regions_axes_fraction": PLACEHOLDER_REGIONS if is_placeholder else None}
    if is_placeholder:
        def pastel(color: str) -> np.ndarray:
            return .26 * np.asarray(to_rgb(color)) + .74
        ax.set_facecolor(pastel(CLASS_COLORS["discocyte"]))
        for label, coordinates in PLACEHOLDER_REGIONS.items():
            ax.add_patch(Polygon(coordinates, transform=ax.transAxes, facecolor=pastel(CLASS_COLORS[label]),
                                 edgecolor="none", zorder=0, rasterized=True))
    for dimension, divisor, axis in ((1, 1000, ax.xaxis), (2, 100, ax.yaxis)):
        values = np.array([row[f"loop_score_{dimension}"] for row in rows])
        positive = values[values > 0]
        threshold = float(positive.min() / 2) if positive.size else 1.0
        scale = "log" if np.all(values > 0) else "symlog"
        setter = ax.set_xscale if dimension == 1 else ax.set_yscale
        setter(scale, **({"linthresh": threshold} if scale == "symlog" else {}))
        if scale == "log":
            axis.set_major_locator(LogLocator(base=10, subs=(1, 5), numticks=8))
        else:
            axis.set_major_locator(MaxNLocator(3))
        axis.set_major_formatter(FuncFormatter(lambda value, position, d=divisor: f"{value/d:g}"))
        axis.set_minor_formatter(NullFormatter())
        axis.set_minor_locator(matplotlib.ticker.NullLocator())
        lower = float(values.min() / 1.65) if scale == "log" else 0
        upper = float(max(values.max() * 1.5, threshold * 2))
        (ax.set_xlim if dimension == 1 else ax.set_ylim)(lower, upper)
        display[f"axis_{dimension}"] = {"scale": scale, "limits": [lower, upper],
                                        "linear_threshold": threshold if scale == "symlog" else None}
    for label, color in CLASS_COLORS.items():
        subset = [r for r in rows if r["class"] == label and not r["is_example"]]
        ax.scatter([r["loop_score_1"] for r in subset], [r["loop_score_2"] for r in subset],
                   color=color, marker="o", s=5, alpha=.9, linewidths=0, label=label, zorder=2)
    highlighted = next(r for r in rows if r["is_example"])
    ax.scatter(highlighted["loop_score_1"], highlighted["loop_score_2"], marker="*", s=65,
               facecolor="white", edgecolor="#222222", linewidth=.8, zorder=5)
    ax.set(xlabel=r"$I_1\;(\times 10^3)$", ylabel=r"$I_2\;(\times 10^2)$")
    ax.xaxis.labelpad = 1
    ax.yaxis.labelpad = 1
    # In this much narrower panel, upper-left leaves the example star visible.
    ax.legend(loc="upper left", fontsize=5.5, frameon=True, fancybox=True,
              facecolor="white", edgecolor="#d2c9cc", framealpha=.9,
              handlelength=.65, handletextpad=.35, borderpad=.35, labelspacing=.3,
              borderaxespad=.35, markerscale=1)
    return display


def render_pipeline(data: PipelineData, output_dir: str | Path, dpi: int = 600) -> dict[str, Path]:
    """Export an exactly seven-inch canvas; no tight crop changes its dimensions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {ext: output_dir / f"mph-pipeline-overview.{ext}" for ext in ("png", "pdf", "json", "npz")}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.labelsize": 7.5,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "axes.linewidth": .55,
                         "xtick.major.pad": 1, "ytick.major.pad": 1,
                         "xtick.major.size": 2, "ytick.major.size": 2,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        fig = plt.figure(figsize=FIGURE_SIZE)
        summary_title_style = {"fontsize": 7.5, "color": "black", "fontweight": "normal"}
        for x, label in ((.48, "Data"), (2.28, "Bifiltration"), (4.24, "Vectorisation"), (6.17, "Insight")):
            _text(fig, x, 2.99, label, ha="center", fontsize=9, fontweight="bold")
        for start, end in ((.87, 1.33), (3.06, 3.51), (4.99, 5.49)):
            _arrow(fig, (start, 3.025), (end, 3.025), color="#222222",
                   arrowstyle="simple", mutation_scale=12, linewidth=.5)
        for y, label in ((2.24, "RBC"), (.80, "Dendrite")):
            _text(fig, .08, y, label, color="black", fontweight="bold", fontsize=8,
                  rotation=90, ha="center", va="center")

        rbc_map, rbc_limits = _curvature_mesh(_axes(fig, .17, 1.96, .79, .68), data.rbc, RBC_VIEW)
        ds_map, ds_limits = _curvature_mesh(_axes(fig, .17, .57, .79, .60), data.dendrite, data.ds_view)
        for mappable, y, label in ((rbc_map, 1.78, r"$300\kappa_1$"), (ds_map, .39, r"$\kappa_1\kappa_2$")):
            cb = fig.colorbar(mappable, cax=_axes(fig, .25, y, .64, .045), orientation="horizontal")
            cb.set_ticks([mappable.norm.vmin, 25, mappable.norm.vmax])
            cb.ax.tick_params(length=1.5, pad=1)
            cb.set_label(label, labelpad=0)
        data.metadata["rbc"]["rendered_slices"] = _mesh_grid(
            fig, data.rbc, bottom=1.72, radii=RBC_RADII, curvatures=RBC_CURVATURES, view=RBC_VIEW)
        rendered_ds = _mesh_grid(fig, data.dendrite, bottom=.28, radii=DS_RADII,
                                 curvatures=DS_CURVATURES, view=data.ds_view)
        # Compare by grade; metadata checks use the opposite loop nesting order.
        expected = {(r["r"], r["c"]): r["simplex_counts"] for r in data.metadata["dendrite"]["slice_checks"]}
        assert all(r["simplex_counts"] == expected[(r["r"], r["c"])] for r in rendered_ds)

        vector_center, landscape_size, hilbert_size = 4.21, .54, .78
        landscape_center = 4.37  # Midpoint between grid right edge 3.05 and feature left edge 5.69.
        landscape_gap = .12
        landscape_bottom = 2.00
        landscape_left = landscape_center - (2 * landscape_size + landscape_gap) / 2
        hilbert_left = vector_center - hilbert_size / 2
        colorbar_left = 5.06
        maximum = float(data.landscapes.max())
        heatmap_axes = []
        _text(fig, landscape_center, landscape_bottom + landscape_size + .22, "Landscapes",
              ha="center", **summary_title_style)
        for level in range(2):
            ax = _axes(fig, landscape_left + level * (landscape_size + landscape_gap),
                       landscape_bottom, landscape_size, landscape_size)
            heatmap_axes.append(ax)
            image = ax.imshow(data.landscapes[level].T, origin="lower", extent=(0, 50, 50, 0),
                              cmap="viridis", vmin=0, vmax=maximum,
                              interpolation="nearest", aspect="auto", rasterized=True)
            ax.set(xticks=[0, 25, 50], yticks=[0, 25, 50])
            if level == 1:
                ax.tick_params(labelleft=False)
            ax.tick_params(length=1.5, pad=1, labelsize=6)
            ax.xaxis.labelpad = 1
            ax.set_title(rf"$\lambda^1_{level + 1}$", fontsize=9, pad=3)
            # Display-only floor: exact integrals still supply the feature point.
            ax.text(.94, .08, rf"$I_{level + 1}={int(np.floor(data.loop_integrals[level]))}$",
                    transform=ax.transAxes, ha="right", va="bottom", color="white", fontsize=6.5)
        _text(fig, landscape_left - .22, landscape_bottom + landscape_size / 2, "curvature $c$", rotation=90,
              ha="center", va="center", fontsize=7.5)
        _text(fig, landscape_center, landscape_bottom - .23, "radius $r$", ha="center", fontsize=7.5)
        cb = fig.colorbar(image, cax=_axes(fig, colorbar_left, landscape_bottom, .045, landscape_size))
        cb.ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        cb.ax.tick_params(length=1.5, pad=1, labelsize=6)

        hilbert_ax = _axes(fig, hilbert_left, .37, hilbert_size, hilbert_size)
        heatmap_axes.append(hilbert_ax)
        hilbert_ax.set_title("Hilbert matrix", pad=5, **summary_title_style)
        hr = DS_CONTEXT_DISTANCE_RANGE
        hc = DS_CONTEXT_CURVATURE_RANGE
        image = hilbert_ax.imshow(data.hilbert_context.T, origin="lower", extent=(*hr, hc[1], hc[0]),
                                 interpolation="nearest", cmap="viridis", vmin=0, vmax=HILBERT_DISPLAY_MAX,
                                 aspect="auto", rasterized=True)
        config = data.metadata["dendrite"]["configuration"]
        r0, r1 = config["min_dist"], config["max_dist"]
        c0, c1 = data.ds_curvature_range
        hilbert_ax.add_patch(Rectangle((r0, c0), r1-r0, c1-c0, fill=False, edgecolor="white", linewidth=1))
        # Natural curvature increases downwards, so c0 is the displayed top.
        hilbert_ax.annotate("ROI", (r0, c0), xytext=(1.5, -1.5), textcoords="offset points",
                            color="white", fontsize=7, ha="left", va="top")
        for r in DS_RADII:
            hilbert_ax.scatter([r]*3, DS_CURVATURES, s=4, facecolors="none", edgecolors="white", linewidths=.4)
        hilbert_ax.set(xlabel="radius $r$", ylabel="curvature $c$", xticks=[.2, .5, .8], yticks=[0, 40, 80])
        hilbert_ax.xaxis.labelpad = 0
        hilbert_ax.tick_params(length=1.5)
        hilbert_ax.yaxis.labelpad = -1
        hilbert_ax.yaxis.set_label_coords(-.19 / hilbert_size, .5)
        cb = fig.colorbar(image, cax=_axes(fig, 4.72, .37, .055, .78))
        cb.set_ticks([0, HILBERT_DISPLAY_MAX // 2, HILBERT_DISPLAY_MAX])
        cb.set_ticklabels(["0", "10", r"$\geq 20$"])
        cb.ax.tick_params(length=1.5, pad=1)
        cb.set_label("Components", rotation=270, labelpad=3)

        feature_ax = _axes(fig, 5.69, 1.91, 1.18, .92)
        data.metadata["rbc_feature_panel"]["display"] = _feature_panel(
            feature_ax, data.features, is_placeholder=data.metadata["rbc_feature_panel"]["is_placeholder"],
        )
        human_spine_counts = np.asarray(data.metadata["dendrite"]["human_spine_counts"], dtype=int)
        # Retain complete tails if future inputs exceed the requested display limit.
        max_threshold = max(SURVIVAL_MAX_THRESHOLD, int(data.hilbert_roi.max()) + 1,
                            int(human_spine_counts.max()) + 1)
        thresholds = np.arange(max_threshold + 1)
        survival = count_survival_function(data.hilbert_roi, thresholds)
        assert survival[0] == 1 and survival[-1] == 0 and np.all(np.diff(survival) <= 0)
        ax = _axes(fig, 5.78, .37, 1.09, .87)
        plot_human_annotation_region(ax, human_spine_counts)
        ax.plot(thresholds, survival, color=HILBERT_SURVIVAL_LINE_COLOR, linewidth=1.3, zorder=5)
        ax.scatter(thresholds, survival, s=2.5, color=HILBERT_SURVIVAL_MARKER_COLOR,
                   edgecolors="none", zorder=6)
        style_comparison_axis(ax, max_threshold=max_threshold,
                              show_xlabel=True, show_ylabel=True, fontsize=6.5)
        ax.set_xlabel(r"Count threshold $\xi$", fontsize=7.5, labelpad=1)
        ax.set_ylabel(r"Fraction $\geq \xi$", fontsize=7.5, labelpad=1)
        ax.tick_params(length=2, pad=1)
        hilbert_line = Line2D([], [], color=HILBERT_SURVIVAL_LINE_COLOR, linewidth=.9,
                              marker="o", markersize=2, markerfacecolor=HILBERT_SURVIVAL_MARKER_COLOR,
                              markeredgewidth=0, label="Hilbert\ncount")
        ax.legend(handles=[hilbert_line, Line2D([], [], color=HUMAN_ANNOTATION_COLOR,
                                               linestyle="--", linewidth=.8, label="human\ncounts")],
                  loc="upper right", frameon=False, fontsize=5.75, handlelength=.4,
                  handletextpad=.3, borderaxespad=.2, labelspacing=.3)
        ax.spines[["top", "right"]].set_visible(False)
        data.metadata["dendrite"]["survival"] = {"thresholds": thresholds.tolist(), "values": survival.tolist()}
        data.metadata["dendrite"]["survival_axis_range"] = [0, max_threshold]
        data.metadata["dendrite"]["survival_y_axis_range"] = [0, 1.02]
        data.metadata["dendrite"]["survival_legend_label"] = "Hilbert\ncount"
        data.metadata["dendrite"]["survival_human_legend_label"] = "human\ncounts"
        data.metadata["dendrite"]["survival_axis_labels"] = ["Count threshold xi", "Fraction >= xi"]
        data.metadata["dendrite"]["survival_legend_position"] = "inside upper right"
        data.metadata["display"] = {"figure_inches": FIGURE_SIZE, "dpi": dpi, "bbox_inches": None,
                                    "rbc_curvature_color_limits": rbc_limits, "ds_curvature_color_limits": ds_limits,
                                    "curvature_mesh_colormap": "magma_r",
                                    "landscape_colormap": "viridis", "landscape_colorbar": "shared vertical",
                                    "domain_labels": "vertical left row labels", "landscape_layout": "side by side",
                                    "domain_label_color": "black", "bifiltration_face_color": BIFILTRATION_COLOR,
                                    "data_mesh_left_inches": .17,
                                    "bifiltration_row_value_gutter_inches": .005,
                                    "bifiltration_style": asdict(BIFILTRATION_STYLE),
                                    "bifiltration_smooth_lighting": True,
                                    "bifiltration_color_semantics": "shared included geometry; pale full-mesh context",
                                    "landscape_level_labels": "above", "parameter_axis_labels": ["radius r", "curvature c"],
                                    "vectorisation_panel_center_x_inches": vector_center,
                                    "landscape_pair_center_x_inches": landscape_center,
                                    "landscape_panel_bottom_inches": landscape_bottom,
                                    "landscape_heading_offset_inches": .22,
                                    "landscape_radius_label_offset_inches": .23,
                                    "landscape_panel_size_inches": landscape_size,
                                    "hilbert_panel_size_inches": hilbert_size,
                                    "vectorisation_panel_titles": ["Landscapes", "Hilbert matrix"],
                                    "summary_title_style": summary_title_style,
                                    "major_tick_label_padding_points": 1,
                                    "pipeline_arrow_style": {"arrowstyle": "simple", "color": "#222222",
                                                             "mutation_scale": 12, "linewidth": .5},
                                    "bifiltration_arrow_style": {"arrowstyle": "-|>", "color": "#707070",
                                                                  "mutation_scale": 7, "linewidth": .7},
                                    "major_tick_lengths_points": {"heatmaps_and_colorbars": 1.5, "insight": 2},
                                    "hilbert_colorbar_label_padding_points": 3,
                                    "survival_style_reference": "figures.ds.hilbert_count_summary_plot",
                                    "survival_line_color": HILBERT_SURVIVAL_LINE_COLOR,
                                    "survival_marker_color": HILBERT_SURVIVAL_MARKER_COLOR,
                                    "hilbert_panel_title": "Hilbert matrix",
                                    "hilbert_color_limits": [0, HILBERT_DISPLAY_MAX],
                                    "hilbert_colorbar_label": "vertical right",
                                    "hilbert_roi_label_position": "top left; 1.5-point inset",
                                    "landscape_ticks": [0, 25, 50], "integral_annotation": "floor; display only",
                                    "landscape_colorbar_ticks": "integer automatic",
                                    "hilbert_colorbar_ticks": [0, 10, HILBERT_DISPLAY_MAX],
                                    "hilbert_colorbar_top_label": ">= 20",
                                    "vectorisation_curvature_label_offset_inches": {"landscapes": .22, "hilbert": .19},
                                    "landscape_colorbar_left_inches": colorbar_left,
                                    "bifiltration_labels": {"radius_arrow": "top", "radius_values": "bottom",
                                                            "curvature_arrow": "right", "curvature_values": "left",
                                                            "rbc": "curvature kappa_1", "dendrite": "curvature kappa_1 kappa_2"},
                                    "landscape_shared_color_limits": [0, maximum], "placeholder_text_in_art": False}
        fig.canvas.draw()
        data.metadata["display"]["heatmap_bounds_inches"] = [
            (ax.get_position().bounds * np.array([*FIGURE_SIZE, *FIGURE_SIZE])).tolist()
            for ax in heatmap_axes
        ]
        fig.savefig(paths["png"], dpi=dpi, bbox_inches=None)
        fig.savefig(paths["pdf"], dpi=dpi, bbox_inches=None)
        plt.close(fig)
    np.savez_compressed(paths["npz"], landscapes=data.landscapes, loop_integrals=data.loop_integrals,
                        hilbert_roi=data.hilbert_roi, hilbert_context=data.hilbert_context,
                        survival_thresholds=thresholds, survival_values=survival,
                        human_spine_counts=human_spine_counts)
    paths["json"].write_text(json.dumps(data.metadata, indent=2) + "\n")
    return paths


def generate_pipeline_overview(
    data_dir: str | Path, *, rbc_feature_csv: str | Path | None = None,
    output_dir: str | Path = DS_PUBLICATION_FIGURES_DIR, dpi: int = 600,
) -> dict[str, Path]:
    """Render the scientific pipeline with optional collaborator feature CSV."""
    return render_pipeline(prepare_pipeline(data_dir, rbc_feature_csv), output_dir, dpi)


def main() -> None:
    data_dir = os.environ.get("DENDRITIC_SPINE_DATA_DIR")
    if not data_dir:
        raise SystemExit("Set DENDRITIC_SPINE_DATA_DIR to the local Neuropil-selected directory.")
    for kind, path in generate_pipeline_overview(
        data_dir, rbc_feature_csv=os.environ.get("RBC_FEATURE_CSV") or RBC_FEATURE_CSV,
    ).items():
        print(f"{kind}: {path}")


if __name__ == "__main__":
    main()
