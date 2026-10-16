"""Two-domain main-text pipeline with a kNN-coloured RBC feature plane.

Run ``python -m figures.mph_pipeline_overview`` with DENDRITIC_SPINE_DATA_DIR.
RBC loop scores come from ``RBC_FEATURE_CSV`` (override with the environment variable
of the same name); the plane is coloured by ``KNN_NEIGHBORS`` nearest neighbours.
The kNN is display-only: no accuracy or predictions are computed. All computed
quantities are retained in the JSON/NPZ sidecars.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize, to_rgb
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, MaxNLocator
import multipers as mp
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from constants.values import CellTypeColors
from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR, DS_MINIMAL_PRESENTATIONS_ROOT,
    DS_PUBLICATION_FIGURES_DIR, REPOSITORY_ROOT,
)
from constants.specifications import (
    PresetFiltrationSpecifications, PresetVectorizationSpecifications, Routine,
    TLandscapeSpecification, TMPHSpecification, compute_basic_integrals,
)
from figures.bifiltration_panels import (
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
RBC_RESOLUTION = (100, 100)  # Display grid; loop scores use the feature grid instead.
DENDRITE_FILE = "d011"

# Display grades and cameras do not change the vectorization/integration boxes.
RBC_RADII = (5, 15, 25)
RBC_CURVATURES = (30.0, 20.0, 10.0)  # bottom to top
DS_RADII = (0.1, 0.5, 0.9)
DS_CURVATURES = (60.0, 30.0, 5.0)  # bottom to top
RBC_VIEW = (30.0, -60.0, 0.0)
DS_CONTEXT_DISTANCE_RANGE = (0, 1)
DS_CONTEXT_CURVATURE_RANGE = (0.0, 80.0)
DS_CONTEXT_RESOLUTION = (160, 160)
SURVIVAL_MAX_THRESHOLD = 22
HILBERT_DISPLAY_MAX = 20  # Colour saturation only; matrix counts stay unchanged.
# Rings marking the displayed bifiltration grades on the landscape and Hilbert heatmaps.
GRADE_MARKER_SIZE = 7
GRADE_MARKER_WIDTH = .5
GRADE_MARKER_HALO = "#202020"
GRADE_MARKER_HALO_WIDTH = .3
FIGURE_SIZE = (7.0, 2.95)
# Layout in inches. Every panel in a row shares one bottom and one height; each
# column shares one x-extent across both rows, so edges align on a single grid.
PANEL_HEIGHT = .88
ROW_BOTTOMS = {"rbc": 1.66, "dendrite": .30}
DATA_X = (.17, .96)
GRID_X = (1.35, 3.00)
VECTOR_X = (3.45, 4.89)  # Heatmap block; its colourbar sits to the right.
VECTOR_COLORBAR_X = 4.95
COLORBAR_WIDTH = .05
INSIGHT_X = (5.76, 6.90)
TITLE_OFFSET = .07  # Panel titles sit this far above a row.
XLABEL_OFFSET = .14  # Top of every x label sits this far below its axes.
YLABEL_OFFSET = .18  # Right edge of every y label sits this far left of its axes.
VECTOR_YLABEL_OFFSET = .15  # Closer for the narrower heatmap tick labels.
LANDSCAPE_SIZE = .66  # Square landscape panels, vertically centred in their row.
HEADER_Y = 2.84
# Pipeline header: connected chevrons, each spanning its column from the panel-letter edge.
CHEVRON_HEIGHT = .19
CHEVRON_TIP = .09  # Horizontal depth of each point and matching notch.
CHEVRON_GAP = .04  # White space between consecutive chevrons.
CHEVRON_RIGHT = 6.98
CHEVRON_COLOR = "#c6d6e3"  # Tint of BIFILTRATION_COLOR.
CHEVRON_TEXT_COLOR = "#1d3a52"
# Three type sizes: column headers/row labels/panel letters, labels/titles, ticks/legends.
HEADER_FONTSIZE, LABEL_FONTSIZE, TICK_FONTSIZE = 8.0, 7.0, 6.0
RBC_CURVATURE_MESH_COLOR_RANGE = (0.0, 50.0)  # Display only.
# Display only: most dendrite vertices lie near zero, so a negative lower bound keeps
# the shaft visible on white; the upper bound matches the RBC display scale.
DS_CURVATURE_MESH_COLOR_RANGE = (-5.0, 65.0)
BIFILTRATION_COLOR = "#527b9b"
BIFILTRATION_ARROW_WIDTH = .7  # Points; parameter-axis arrows in (b) and (f).
BIFILTRATION_STYLE = BifiltrationMeshStyle(
    edge_width=.035, edge_color="#23435a", vertex_size=.22,
    vertex_color="#173a5e", ambient=.68, diffuse=.32,
    # Inner sides seen through gaps in a slice: a pale, matte tint of the same blue.
    interior_color="#b7cde0", interior_edge_color="#7d99b0",
)
# Class colours come from the shared RBC palette in constants/values.py; the pooled
# stomatocyte colour is that palette's own '-0.50_stomatocyte' entry.
_PALETTE = CellTypeColors().colors
CLASS_SOURCE_LABELS = {"spherocyte": "-1.00_spherocyte", "stomatocyte": "-0.50_stomatocyte",
                       "discocyte": "0.00_discocyte"}
CLASS_COLORS = {label: matplotlib.colors.to_hex(_PALETTE[key]) for label, key in CLASS_SOURCE_LABELS.items()}
# Stomatocytes I and II are pooled; echinocytes (separate spike score) are not shown.
CSV_CELL_TYPES = {"-1.00_spherocyte": "spherocyte", "-0.67_stomatocyte_II": "stomatocyte",
                  "-0.33_stomatocyte_I": "stomatocyte", "0.00_discocyte": "discocyte"}
RBC_FEATURE_COLUMNS = ("mph_distance-geodesic-1_curvature-k1-superlevel-300_integral_degree-1_lambda-0_all",
                       "mph_distance-geodesic-1_curvature-k1-superlevel-300_integral_degree-1_lambda-1_all")
RBC_FEATURE_CSV = Path(__file__).parent / "features_distance-geodesic-1_curvature-k1-superlevel-300.csv"
# Neighbours used to colour the feature plane. Change this (or pass knn_neighbors to
# render_figure) to use another k.
KNN_NEIGHBORS = 3
KNN_GRID_SIZE = 500  # Display resolution of the coloured plane.
FEATURE_VIEW_PERCENTILES = (.5, 99.5)  # Upper display limit uses the second value; every point enters the kNN.
# Display-only caps on (I1, I2): larger scores are drawn at the cap, whose tick reads ">=".
# None leaves an axis uncapped (upper limit from the percentile above).
FEATURE_DISPLAY_CAPS = (8000.0, 1400.0)
FEATURE_CAP_LABELS = (True, False)  # Whether the cap tick reads '>=' (else it is a plain axis limit).
# Tick values are divided by 10**exponent, which the axis label states; avoids a 'k' suffix.
FEATURE_TICK_EXPONENTS = (3, 2)
# Landscape integral Lambda(p, k): homological degree p, landscape level k.
LOOP_INTEGRAL_LABELS = (r"$\Lambda(1,1)$", r"$\Lambda(1,2)$")
FEATURE_AXIS_MARGIN = .05  # Fraction of the axis span left below zero, so the origin is off the corner.
COMPUTE = Routine(True, False, False, False)


@dataclass
class PipelineData:
    """Arrays use (distance, internal curvature); natural curvature decreases."""

    rbc: TFiltration
    dendrite: TFiltration
    landscapes: np.ndarray  # (level, distance, curvature), homological degree 1, display grid
    loop_integrals: np.ndarray  # feature definition (raw sums on the feature grid), levels 1 and 2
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
    physical parameter-area integrals over the display window, recorded for
    provenance only; the loop scores use ``feature_loop_integrals``.
    """
    values = np.asarray(landscapes, dtype=float)
    if values.ndim != 3 or 0 in values.shape or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("Landscapes must be finite nonnegative (level, distance, curvature) arrays.")
    bounds = np.asarray([distance_range, curvature_range], dtype=float)
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(np.diff(bounds, axis=1) <= 0):
        raise ValueError("Integral bounds must be finite increasing pairs.")
    cell_area = float(np.prod(bounds[:, 1] - bounds[:, 0]) / np.prod(values.shape[1:]))
    return values.sum(axis=(1, 2)) * cell_area


def rbc_feature_vectorization() -> TLandscapeSpecification:
    """Landscape box of the RBC feature table, restricted to degree 1, levels 1 and 2.

    Box and resolution come from the shared RBC geodesic k1 preset that generates
    ``RBC_FEATURE_CSV``; each landscape level is independent of how many are requested.
    """
    preset = PresetVectorizationSpecifications("landscapes").get(
        "k1", "geodesic", curvature_scaling=RBC_CURVATURE_SCALE, data_type="RBC")
    return TLandscapeSpecification([1], [2], preset.distance_range, preset.curvature_range, preset.resolution)


def feature_loop_integrals(landscapes: np.ndarray) -> np.ndarray:
    """Degree-1 ``_all`` integrals of levels 1 and 2 via the shared feature helper.

    Input axes are (level, distance, internal curvature) on the feature grid. The
    helper uses raw grid sums without a cell-area factor, matching the feature CSV.
    """
    features = compute_basic_integrals({"landscape_degree_1": np.asarray(landscapes)})
    return np.array([features[f"integral_degree-1_lambda-{level}_all"] for level in (0, 1)])


def load_rbc_feature_csv(path: str | Path) -> list[dict]:
    """Read the two raw degree-1 loop integrals (levels 1 and 2) per cell.

    Required columns: filenum, cell_type, and ``RBC_FEATURE_COLUMNS``. Stomatocytes
    I/II are pooled; other cell types (echinocytes) are skipped. Scores are raw
    landscape grid sums over the shared feature box. The sample whose zero-padded filenum
    equals ``RBC_FILE`` is the displayed mesh and is highlighted.
    """
    rows = []
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"filenum", "cell_type", *RBC_FEATURE_COLUMNS}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"RBC CSV requires columns {sorted(required)}.")
        for line, raw in enumerate(reader, start=2):
            label = CSV_CELL_TYPES.get(raw["cell_type"].strip())
            if label is None:
                continue
            scores = [float(raw[column]) for column in RBC_FEATURE_COLUMNS]
            if not np.isfinite(scores).all() or min(scores) <= 0 or scores[1] > scores[0] + 1e-8:
                raise ValueError(f"RBC CSV line {line}: integrals must satisfy 0 < I2 <= I1.")
            sample_id = f"{int(raw['filenum']):06d}"
            rows.append({"sample_id": sample_id, "source_cell_type": raw["cell_type"].strip(),
                         "class": label, "loop_score_1": scores[0], "loop_score_2": scores[1],
                         "is_example": sample_id == RBC_FILE})
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("RBC CSV sample IDs must be unique.")
    highlighted = [r for r in rows if r["is_example"]]
    if len(highlighted) != 1 or highlighted[0]["class"] != "discocyte":
        raise ValueError(f"The CSV must contain the displayed discocyte {RBC_FILE} exactly once.")
    if {r["class"] for r in rows} != set(CLASS_COLORS):
        raise ValueError("RBC CSV must contain discocyte, stomatocyte, and spherocyte classes.")
    return rows


def knn_class_plane(rows: list[dict], knn_neighbors: int, limits: tuple, size: int = KNN_GRID_SIZE) -> dict:
    """Class index of a k-nearest-neighbour vote on a uniform (I1, I2) grid.

    Display only: the classifier is fitted on all plotted cells (including the
    highlighted one), with unweighted Euclidean distance in log10 coordinates
    (the grid is linear in I1, I2 but is classified at log10 of each cell centre),
    and is neither validated nor used to predict anything else. Vote ties go to
    the class listed first in ``CLASS_COLORS``.
    """
    from sklearn.neighbors import KNeighborsClassifier

    labels = list(CLASS_COLORS)
    points = np.log10([[r["loop_score_1"], r["loop_score_2"]] for r in rows])
    targets = [labels.index(r["class"]) for r in rows]
    edges = [np.linspace(low, high, size + 1) for low, high in limits]
    centres = [(e[:-1] + e[1:]) / 2 for e in edges]
    # The margin below zero is classified as the smallest observed score (nearest data).
    floor = np.array([min(r[f"loop_score_{d}"] for r in rows) for d in (1, 2)])
    grid = np.log10(np.maximum(np.stack(np.meshgrid(*centres), axis=-1).reshape(-1, 2), floor))
    model = KNeighborsClassifier(n_neighbors=knn_neighbors).fit(points, targets)
    return {"labels": labels, "classes": model.predict(grid).reshape(size, size), "edges": edges}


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


def prepare_pipeline(data_dir: str | Path, rbc_feature_csv: str | Path = RBC_FEATURE_CSV) -> PipelineData:
    """Compute the example RBC and verify nine d011 slices against saved H0 MPH."""
    # Reject malformed supplied data before any expensive mesh computation.
    features = load_rbc_feature_csv(rbc_feature_csv)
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
    landscapes = TVectorize(mph, spec, COMPUTE).computed["landscape_degree_1"]  # display only
    if np.any(landscapes[1] > landscapes[0] + 1e-5):
        raise ValueError("Landscape levels are not ordered.")
    display_integrals = landscape_integrals(landscapes, RBC_DISTANCE_RANGE, RBC_CURVATURE_RANGE)
    # Loop scores follow the feature table's box and integral, not the display window.
    feature_spec = rbc_feature_vectorization()
    feature_landscapes = TVectorize(mph, feature_spec, COMPUTE).computed["landscape_degree_1"]
    integrals = feature_loop_integrals(feature_landscapes)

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
    highlight = next(row for row in features if row["is_example"])
    example_matches = bool(np.allclose(
        [highlight["loop_score_1"], highlight["loop_score_2"]], integrals, rtol=.01, atol=.5,
    ))
    if not example_matches:
        warnings.warn(
            f"CSV scores of the displayed cell {RBC_FILE} {[highlight['loop_score_1'], highlight['loop_score_2']]} "
            f"disagree with the recomputed feature integrals {integrals.tolist()} "
            "(tolerance 1% + 0.5). The star is plotted at the CSV values.", stacklevel=2,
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
            "display_vectorization": vars(spec), "feature_vectorization": vars(feature_spec),
            "module_approximation": "multipers default module approximation",
            "sampling": "r lower-inclusive/upper-exclusive; natural c upper-inclusive/lower-exclusive",
            "integral_definition": "compute_basic_integrals '_all': raw sum(lambda) on the feature_vectorization "
                                   "grid, no cell-area factor; the display window is not the integration box",
            "loop_integrals": integrals.tolist(),
            "display_window_area_integrals": display_integrals.tolist(),
            "display_raw_grid_sums": landscapes.sum(axis=(1, 2), dtype=float).tolist(),
            "view": RBC_VIEW, "slice_radii": RBC_RADII, "slice_curvatures": RBC_CURVATURES,
        },
        "rbc_feature_panel": {
            "source": _input_record(Path(rbc_feature_csv)),
            "feature_columns": list(RBC_FEATURE_COLUMNS),
            "interpretation": "Feature scatter over a kNN-coloured plane for display; no accuracy, "
                              "cross-validation, or predictions for new cells are computed.",
            "feature_scaling": "none; raw landscape grid sums over the feature box (kNN uses log10 of them)",
            "example_matching_tolerance": {"relative": .01, "absolute": .5},
            "example_matches_recomputed_features": example_matches,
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


def _stage_chevrons(fig, edges: tuple, labels: tuple) -> list[tuple[float, float]]:
    """Draw the pipeline stages as connected chevrons in the header band.

    ``edges`` holds each stage's left edge plus the final right edge (inches).
    Each chevron's point fills the next one's notch, separated by ``CHEVRON_GAP``.
    Returns the (left, right) extent of each chevron body, excluding the point.
    """
    top, bottom = HEADER_Y + CHEVRON_HEIGHT / 2, HEADER_Y - CHEVRON_HEIGHT / 2
    bounds = []
    for i, label in enumerate(labels):
        first, last = i == 0, i == len(labels) - 1
        left = edges[i]
        right = edges[i + 1] - (0 if last else CHEVRON_GAP + CHEVRON_TIP)
        points = [(left, top), (right, top)]
        points += [] if last else [(right + CHEVRON_TIP, HEADER_Y)]
        points += [(right, bottom), (left, bottom)]
        points += [] if first else [(left + CHEVRON_TIP, HEADER_Y)]
        fig.add_artist(Polygon(np.divide(points, FIGURE_SIZE), closed=True, transform=fig.transFigure,
                               facecolor=CHEVRON_COLOR, edgecolor="none", zorder=0))
        # Centre the label on the visible body, between the notch and the point.
        body_left = left + (0 if first else CHEVRON_TIP)
        _text(fig, (body_left + right) / 2, HEADER_Y, label, ha="center", va="center_baseline",
              fontsize=HEADER_FONTSIZE, fontweight="bold", color=CHEVRON_TEXT_COLOR)
        bounds.append((left, right))
    return bounds


def _grade_markers(ax, radii: tuple, curvatures: tuple) -> None:
    """Mark the displayed bifiltration grades (natural r, c) on a heatmap.

    A white ring over a slightly wider dark ring stays visible on both ends of
    viridis. Markers are unclipped so grades on an axis edge (e.g. r = 0) show fully.
    """
    r, c = np.meshgrid(radii, curvatures)
    for edge, width in ((GRADE_MARKER_HALO, GRADE_MARKER_WIDTH + 2 * GRADE_MARKER_HALO_WIDTH),
                        ("white", GRADE_MARKER_WIDTH)):
        ax.scatter(r.ravel(), c.ravel(), s=GRADE_MARKER_SIZE, facecolors="none",
                   edgecolors=edge, linewidths=width, clip_on=False, zorder=3)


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
    cmap = plt.get_cmap("inferno_r")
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
    # Axis-like layout matching the heatmaps: arrows run along the left and bottom
    # edges, values sit just outside them, and labels sit outside the values.
    left, width, height = GRID_X[0], GRID_X[1] - GRID_X[0], PANEL_HEIGHT
    records = []
    for row, curvature in enumerate(curvatures):
        y = bottom + row * height / 3
        _text(fig, left - .035, y + height / 6, f"{curvature:g}", ha="right", va="center",
              fontsize=TICK_FONTSIZE)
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
                _text(fig, left + (col + .5) * width / 3, bottom - .035,
                      f"{radius:g}", ha="center", va="top", fontsize=TICK_FONTSIZE)
    # Each shaft starts half a line width before the shared origin, closing the corner;
    # butt caps keep the shaft ends inside the arrowheads.
    origin = (left - .015, bottom - .015)
    pad = BIFILTRATION_ARROW_WIDTH / 72 / 2
    for start, end in (((origin[0] - pad, origin[1]), (left + width, origin[1])),
                       ((origin[0], origin[1] - pad), (origin[0], bottom + height))):
        _arrow(fig, start, end, linewidth=BIFILTRATION_ARROW_WIDTH, shrinkA=0, shrinkB=0, capstyle="butt")
    _text(fig, left + width / 2, bottom - XLABEL_OFFSET, "Radius $r$",
          ha="center", va="top", fontsize=LABEL_FONTSIZE)
    _text(fig, left - .22, bottom + height / 2, "Curvature $c$",
          rotation=90, ha="center", va="center", fontsize=LABEL_FONTSIZE)
    return records


def _feature_panel(ax, rows: list[dict], *, knn_neighbors: int) -> dict:
    """Linear feature plane coloured by a k-nearest-neighbour vote, with the cells on top.

    Scores above FEATURE_DISPLAY_CAPS are drawn at the cap (listed in the metadata); an
    uncapped axis takes its upper limit from FEATURE_VIEW_PERCENTILES.
    """
    display = {"class_colors": CLASS_COLORS, "marker": "o", "knn_neighbors": knn_neighbors,
               "knn_metric": "euclidean in log10(I1), log10(I2); uniform weights",
               "view_percentiles": list(FEATURE_VIEW_PERCENTILES)}
    limits, caps, clamped = [], FEATURE_DISPLAY_CAPS, set()
    for dimension, axis in ((1, ax.xaxis), (2, ax.yaxis)):
        values = np.array([row[f"loop_score_{dimension}"] for row in rows])
        cap = caps[dimension - 1]
        top = cap if cap else float(np.percentile(values, FEATURE_VIEW_PERCENTILES[1]))
        # Headroom keeps markers drawn at the cap, or at the percentile limit, fully visible.
        limit = (-FEATURE_AXIS_MARGIN * top, top * (1 + FEATURE_AXIS_MARGIN))
        limits.append(limit)
        (ax.set_xlim if dimension == 1 else ax.set_ylim)(*limit)
        if cap and FEATURE_CAP_LABELS[dimension - 1]:
            axis.set_major_locator(FixedLocator(np.arange(0, cap + 1, cap / 4)))  # Last tick is the cap.
        else:
            axis.set_major_locator(MaxNLocator(4, min_n_ticks=3, steps=[1, 2, 4, 5, 10]))

        def tick_label(v, _, cap=cap, labelled=FEATURE_CAP_LABELS[dimension - 1],
                       scale=10 ** FEATURE_TICK_EXPONENTS[dimension - 1]):
            text = f"{v / scale:g}"
            return r"$\geq$" + text if cap and labelled and np.isclose(v, cap) else ("" if v < 0 else text)

        axis.set_major_formatter(FuncFormatter(tick_label))
        display[f"axis_{dimension}"] = {"scale": "linear", "limits": list(limit), "display_cap": cap,
                                        "tick_exponent": FEATURE_TICK_EXPONENTS[dimension - 1]}
        if cap:
            clamped |= {r["sample_id"] for r in rows if r[f"loop_score_{dimension}"] > cap}
    plane = knn_class_plane(rows, knn_neighbors, tuple(limits))
    tint = np.array([.30 * np.asarray(to_rgb(CLASS_COLORS[label])) + .70 for label in plane["labels"]])
    ax.pcolormesh(*plane["edges"], tint[plane["classes"]], shading="flat", zorder=0, rasterized=True)
    ax.set_xlim(*limits[0])
    ax.set_ylim(*limits[1])

    def shown(row: dict) -> list[float]:  # Display position only; the kNN uses the true scores.
        return [min(row[f"loop_score_{d}"], caps[d - 1] or np.inf) for d in (1, 2)]

    def beyond_both_caps(row: dict) -> bool:  # Not drawn: such a corner cell would sit on the legend.
        return all(cap and row[f"loop_score_{d}"] > cap for d, cap in enumerate(caps, start=1))

    for label, color in CLASS_COLORS.items():
        subset = [shown(r) for r in rows if r["class"] == label and not r["is_example"] and not beyond_both_caps(r)]
        ax.scatter(*np.transpose(subset), color=color, marker="o", s=5, alpha=1, edgecolors="#333333",
                   linewidths=.25, label=label.capitalize(), zorder=2)
    highlighted = next(r for r in rows if r["is_example"])
    ax.scatter(*shown(highlighted), marker="*", s=60,
               facecolor="white", edgecolor="#222222", linewidth=.7, zorder=5)
    display["clamped_to_cap"] = sorted(clamped)
    display["not_drawn_beyond_both_caps"] = [r["sample_id"] for r in rows if beyond_both_caps(r)]
    display["outside_view"] = [r["sample_id"] for r in rows
                               if not (limits[0][0] <= shown(r)[0] <= limits[0][1]
                                       and limits[1][0] <= shown(r)[1] <= limits[1][1])]
    ax.set(xlabel=rf"{LOOP_INTEGRAL_LABELS[0]} ($\times 10^{FEATURE_TICK_EXPONENTS[0]}$)",
           ylabel=rf"{LOOP_INTEGRAL_LABELS[1]} ($\times 10^{FEATURE_TICK_EXPONENTS[1]}$)")
    ax.legend(loc="upper right", ncol=1, fontsize=TICK_FONTSIZE, frameon=True, framealpha=.85,
              facecolor="white", edgecolor="none", handlelength=.6, handletextpad=.3, borderpad=.25,
              labelspacing=.12, borderaxespad=.2, markerscale=1.2)
    for spine in ax.spines.values():
        spine.set_linewidth(.5)
    return display


def render_pipeline(data: PipelineData, output_dir: str | Path, dpi: int = 600,
                    knn_neighbors: int = KNN_NEIGHBORS) -> dict[str, Path]:
    """Export an exactly seven-inch canvas; no tight crop changes its dimensions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {ext: output_dir / f"mph-pipeline-overview.{ext}" for ext in ("png", "pdf", "json", "npz")}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": LABEL_FONTSIZE,
                         "axes.labelsize": LABEL_FONTSIZE, "axes.titlesize": LABEL_FONTSIZE,
                         "xtick.labelsize": TICK_FONTSIZE, "ytick.labelsize": TICK_FONTSIZE,
                         "legend.fontsize": TICK_FONTSIZE, "axes.linewidth": .55,
                         "xtick.major.width": .55, "ytick.major.width": .55,
                         "xtick.major.pad": 1, "ytick.major.pad": 1,
                         "xtick.major.size": 2, "ytick.major.size": 2,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        fig = plt.figure(figsize=FIGURE_SIZE)
        rbc_bottom, ds_bottom = ROW_BOTTOMS["rbc"], ROW_BOTTOMS["dendrite"]
        vector_width, insight_width = VECTOR_X[1] - VECTOR_X[0], INSIGHT_X[1] - INSIGHT_X[0]
        column_headers = ("Data", "Bifiltration", "Vectorization", "Analysis")
        # Letters sit at each column's left content edge; titles follow on the same baseline.
        letter_x = (.02, GRID_X[0] - .30, VECTOR_X[0] - .30, INSIGHT_X[0] - .36)
        chevron_bounds = _stage_chevrons(fig, (*letter_x, CHEVRON_RIGHT), column_headers)
        columns = (DATA_X, GRID_X, VECTOR_X, INSIGHT_X)
        renderer = fig.canvas.get_renderer()
        letter_ends = {}
        for row, (name, label) in enumerate((("rbc", "RBC"), ("dendrite", "Dendrite"))):
            bottom = ROW_BOTTOMS[name]
            _text(fig, .08, bottom + PANEL_HEIGHT / 2, label, fontweight="bold",
                  fontsize=HEADER_FONTSIZE, rotation=90, ha="center", va="center")
            for col, x in enumerate(letter_x):
                letter = fig.text(x / FIGURE_SIZE[0], (bottom + PANEL_HEIGHT + TITLE_OFFSET) / FIGURE_SIZE[1],
                                  f"({'abcdefgh'[4 * row + col]})", ha="left", va="baseline",
                                  fontsize=HEADER_FONTSIZE, fontweight="bold")
                letter_ends[(bottom, columns[col])] = letter.get_window_extent(renderer).x1 / fig.dpi

        def title(x: tuple, bottom: float, label: str) -> None:
            _text(fig, letter_ends[(bottom, x)] + .05, bottom + PANEL_HEIGHT + TITLE_OFFSET, label,
                  ha="left", va="baseline", fontsize=LABEL_FONTSIZE)

        def place_axis_labels(ax, width: float, ylabel_offset: float = YLABEL_OFFSET) -> None:
            # Fixed inch offsets align labels across panels regardless of tick-label widths.
            ax.xaxis.set_label_coords(.5, -XLABEL_OFFSET / PANEL_HEIGHT)
            ax.yaxis.set_label_coords(-ylabel_offset / width, .5)

        def style_colorbar(cb, label: str, *, offset: float = .26, rotation: float = 270) -> None:
            cb.ax.tick_params(length=1.5, pad=1)
            cb.outline.set_linewidth(.55)
            cb.set_label(label, rotation=rotation, ha="center", va="center")
            cb.ax.yaxis.set_label_coords((COLORBAR_WIDTH + offset) / COLORBAR_WIDTH, .5)

        # Centre each input mesh on its row; the margin clears the colourbar at the row bottom.
        mesh_margin = .10
        data_width = DATA_X[1] - DATA_X[0]
        rbc_map, rbc_limits = _curvature_mesh(
            _axes(fig, DATA_X[0], rbc_bottom + mesh_margin, data_width, PANEL_HEIGHT - 2 * mesh_margin),
            data.rbc, RBC_VIEW)
        ds_map, ds_limits = _curvature_mesh(
            _axes(fig, DATA_X[0], ds_bottom + mesh_margin, data_width, PANEL_HEIGHT - 2 * mesh_margin),
            data.dendrite, data.ds_view)
        for mappable, bottom, label in ((rbc_map, rbc_bottom, r"$c = 300\kappa_1$"),
                                        (ds_map, ds_bottom, r"$c = \kappa_1\kappa_2$")):
            cb = fig.colorbar(mappable, cax=_axes(fig, DATA_X[0] + .08, bottom, data_width - .16, .045),
                              orientation="horizontal")
            cb.set_ticks(np.linspace(mappable.norm.vmin, mappable.norm.vmax, 3))
            cb.ax.tick_params(length=1.5, pad=1)
            cb.outline.set_linewidth(.55)
            cb.set_label(label)
            cb.ax.xaxis.set_label_coords(.5, -XLABEL_OFFSET / .045)
        data.metadata["rbc"]["rendered_slices"] = _mesh_grid(
            fig, data.rbc, bottom=rbc_bottom, radii=RBC_RADII, curvatures=RBC_CURVATURES, view=RBC_VIEW)
        rendered_ds = _mesh_grid(fig, data.dendrite, bottom=ds_bottom, radii=DS_RADII,
                                 curvatures=DS_CURVATURES, view=data.ds_view)
        # Compare by grade; metadata checks use the opposite loop nesting order.
        expected = {(r["r"], r["c"]): r["simplex_counts"] for r in data.metadata["dendrite"]["slice_checks"]}
        assert all(r["simplex_counts"] == expected[(r["r"], r["c"])] for r in rendered_ds)
        for bottom in (rbc_bottom, ds_bottom):
            title(DATA_X, bottom, "Surface mesh")
            title(GRID_X, bottom, r"Geodesic bifiltration $G_{r,c}$")

        landscape_gap = vector_width - 2 * LANDSCAPE_SIZE
        landscape_bottom = rbc_bottom + (PANEL_HEIGHT - LANDSCAPE_SIZE) / 2
        maximum = float(data.landscapes.max())
        heatmap_axes, integral_labels = [], []
        title(VECTOR_X, rbc_bottom, "Persistence landscapes")
        for level in range(2):
            ax = _axes(fig, VECTOR_X[0] + level * (LANDSCAPE_SIZE + landscape_gap),
                       landscape_bottom, LANDSCAPE_SIZE, LANDSCAPE_SIZE)
            heatmap_axes.append(ax)
            image = ax.imshow(data.landscapes[level].T, origin="lower", extent=(0, 50, 50, 0),
                              cmap="viridis", vmin=0, vmax=maximum,
                              interpolation="nearest", aspect="auto", rasterized=True)
            _grade_markers(ax, RBC_RADII, RBC_CURVATURES)
            ax.set(xticks=[0, 25, 50], yticks=[0, 25, 50])
            ax.tick_params(length=1.5)
            if level == 0:
                ax.set_ylabel("Curvature $c$")
                place_axis_labels(ax, LANDSCAPE_SIZE, VECTOR_YLABEL_OFFSET)
            else:
                ax.tick_params(labelleft=False)
            ax.text(.93, .94, rf"$\lambda^1_{level + 1}$", transform=ax.transAxes,
                    ha="right", va="top", color="white", fontsize=LABEL_FONTSIZE)
            # Display-only floor of the feature-box score, not of this display window.
            integral_labels.append(ax.text(
                0, .05, rf"$\Lambda(1,{level + 1})={int(np.floor(data.loop_integrals[level]))}$",
                transform=ax.transAxes, ha="left", va="bottom", color="white", fontsize=TICK_FONTSIZE))
        # Shared left edge that centres the widest integral label, so both start at the same x.
        widest = max(label.get_window_extent(renderer).width for label in integral_labels)
        integral_left = (1 - widest / (LANDSCAPE_SIZE * fig.dpi)) / 2
        for label in integral_labels:
            label.set_x(integral_left)
        _text(fig, float(np.mean(VECTOR_X)), landscape_bottom - XLABEL_OFFSET, "Radius $r$",
              ha="center", va="top", fontsize=LABEL_FONTSIZE)
        cb = fig.colorbar(image, cax=_axes(fig, VECTOR_COLORBAR_X, landscape_bottom, COLORBAR_WIDTH, LANDSCAPE_SIZE))
        cb.ax.yaxis.set_major_locator(MaxNLocator(3, integer=True))
        style_colorbar(cb, r"$\lambda^1_k$", offset=.17, rotation=0)

        hilbert_ax = _axes(fig, VECTOR_X[0], ds_bottom, vector_width, PANEL_HEIGHT)
        heatmap_axes.append(hilbert_ax)
        title(VECTOR_X, ds_bottom, r"Hilbert matrix $h^0$")
        hr = DS_CONTEXT_DISTANCE_RANGE
        hc = DS_CONTEXT_CURVATURE_RANGE
        image = hilbert_ax.imshow(data.hilbert_context.T, origin="lower", extent=(*hr, hc[1], hc[0]),
                                 interpolation="nearest", cmap="viridis", vmin=0, vmax=HILBERT_DISPLAY_MAX,
                                 aspect="auto", rasterized=True)
        config = data.metadata["dendrite"]["configuration"]
        r0, r1 = config["min_dist"], config["max_dist"]
        c0, c1 = data.ds_curvature_range
        hilbert_ax.add_patch(Rectangle((r0, c0), r1-r0, c1-c0, fill=False, edgecolor="white", linewidth=.9))
        # Natural curvature increases downwards, so c0 is the displayed top.
        hilbert_ax.annotate("ROI", (r0, c0), xytext=(1.5, -1.5), textcoords="offset points",
                            color="white", fontsize=TICK_FONTSIZE, ha="left", va="top")
        _grade_markers(hilbert_ax, DS_RADII, DS_CURVATURES)
        hilbert_ax.set(xlabel="Radius $r$", ylabel="Curvature $c$", xticks=[.2, .5, .8], yticks=[0, 40, 80])
        hilbert_ax.tick_params(length=1.5)
        place_axis_labels(hilbert_ax, vector_width, VECTOR_YLABEL_OFFSET)
        cb = fig.colorbar(image, cax=_axes(fig, VECTOR_COLORBAR_X, ds_bottom, COLORBAR_WIDTH, PANEL_HEIGHT))
        cb.set_ticks([0, HILBERT_DISPLAY_MAX // 2, HILBERT_DISPLAY_MAX])
        cb.set_ticklabels(["0", "10", r"$\geq$20"])
        style_colorbar(cb, "Number of\ncomponents", offset=.24)

        feature_ax = _axes(fig, INSIGHT_X[0], rbc_bottom, insight_width, PANEL_HEIGHT)
        title(INSIGHT_X, rbc_bottom, "RBC classification features")
        data.metadata["rbc_feature_panel"]["display"] = _feature_panel(
            feature_ax, data.features, knn_neighbors=knn_neighbors,
        )
        place_axis_labels(feature_ax, insight_width)
        human_spine_counts = np.asarray(data.metadata["dendrite"]["human_spine_counts"], dtype=int)
        # Retain complete tails if future inputs exceed the requested display limit.
        max_threshold = max(SURVIVAL_MAX_THRESHOLD, int(data.hilbert_roi.max()) + 1,
                            int(human_spine_counts.max()) + 1)
        thresholds = np.arange(max_threshold + 1)
        survival = count_survival_function(data.hilbert_roi, thresholds)
        assert survival[0] == 1 and survival[-1] == 0 and np.all(np.diff(survival) <= 0)
        ax = _axes(fig, INSIGHT_X[0], ds_bottom, insight_width, PANEL_HEIGHT)
        title(INSIGHT_X, ds_bottom, "Hilbert-count survival")
        plot_human_annotation_region(ax, human_spine_counts)
        ax.plot(thresholds, survival, color=HILBERT_SURVIVAL_LINE_COLOR, linewidth=1.2, zorder=5)
        ax.scatter(thresholds, survival, s=2.5, color=HILBERT_SURVIVAL_MARKER_COLOR,
                   edgecolors="none", zorder=6)
        style_comparison_axis(ax, max_threshold=max_threshold,
                              show_xlabel=True, show_ylabel=True, fontsize=TICK_FONTSIZE)
        ax.grid(False)
        survival_labels = (r"Count threshold $\xi$", r"Fraction$\,\geq\xi$")
        ax.set_xlabel(survival_labels[0], fontsize=LABEL_FONTSIZE)
        ax.set_ylabel(survival_labels[1], fontsize=LABEL_FONTSIZE)
        ax.tick_params(length=2, pad=1)
        for spine in ("bottom", "left"):
            ax.spines[spine].set_color("black")
        place_axis_labels(ax, insight_width)
        hilbert_line = Line2D([], [], color=HILBERT_SURVIVAL_LINE_COLOR, linewidth=1.2,
                              marker="o", markersize=2, markerfacecolor=HILBERT_SURVIVAL_MARKER_COLOR,
                              markeredgewidth=0, label="Hilbert\ncount")
        human_line = Line2D([], [], color=HUMAN_ANNOTATION_COLOR, linestyle="--", linewidth=.8,
                            label="Human\ncounts")
        # Above the drop and right of the largest human count, clear of both curves.
        ax.legend(handles=[hilbert_line, human_line], loc="upper right", frameon=False,
                  fontsize=TICK_FONTSIZE, handlelength=.9, handletextpad=.3,
                  borderaxespad=0, borderpad=.1, labelspacing=.25)
        data.metadata["dendrite"]["survival"] = {"thresholds": thresholds.tolist(), "values": survival.tolist()}
        data.metadata["dendrite"]["survival_axis_range"] = [0, max_threshold]
        data.metadata["dendrite"]["survival_y_axis_range"] = [0, 1.02]
        data.metadata["dendrite"]["survival_legend_label"] = "Hilbert\ncount"
        data.metadata["dendrite"]["survival_human_legend_label"] = "Human\ncounts"
        data.metadata["dendrite"]["survival_axis_labels"] = ["Count threshold xi", "Fraction >= xi"]
        data.metadata["dendrite"]["survival_legend_position"] = "inside upper right"
        data.metadata["display"] = {
            "figure_inches": FIGURE_SIZE, "dpi": dpi, "bbox_inches": None,
            "layout_inches": {"panel_height": PANEL_HEIGHT, "row_bottoms": ROW_BOTTOMS,
                              "data_x": DATA_X, "grid_x": GRID_X, "vector_x": VECTOR_X,
                              "vector_colorbar_x": VECTOR_COLORBAR_X, "colorbar_width": COLORBAR_WIDTH,
                              "insight_x": INSIGHT_X, "title_offset": TITLE_OFFSET,
                              "xlabel_offset": XLABEL_OFFSET, "ylabel_offset": YLABEL_OFFSET,
                              "vector_ylabel_offset": VECTOR_YLABEL_OFFSET, "landscape_size": LANDSCAPE_SIZE},
            "font_sizes_points": {"headers_row_labels_panel_letters": HEADER_FONTSIZE,
                                  "labels_titles": LABEL_FONTSIZE, "ticks_legends_annotations": TICK_FONTSIZE},
            "column_headers": column_headers,
            "header_style": {"type": "connected chevrons", "color": CHEVRON_COLOR, "text_color": CHEVRON_TEXT_COLOR,
                             "height": CHEVRON_HEIGHT, "tip": CHEVRON_TIP, "gap": CHEVRON_GAP,
                             "body_bounds_inches": chevron_bounds}, "panel_title_placement": "left-aligned after the panel letter, shared baseline", "panel_letters": "(a)-(d) RBC row, (e)-(h) dendrite row",
            "panel_titles": ["Surface mesh", "Geodesic bifiltration G_{r,c}", "Persistence landscapes", "Hilbert matrix", "RBC classification features",
                             "Hilbert-count survival"],
            "parameter_axis_labels": ["Radius r", "Curvature c"],
            "bifiltration_axes": "arrows along left/bottom edges; values and labels outside",
            "rbc_curvature_color_limits": rbc_limits, "ds_curvature_color_limits": ds_limits,
            "curvature_mesh_colormap": "inferno_r", "landscape_colormap": "viridis",
            "landscape_shared_color_limits": [0, maximum], "landscape_colorbar_ticks": "integer automatic",
            "landscape_ticks": [0, 25, 50], "integral_annotation": "floor; display only",
            "grade_markers": {"panels": ["landscapes", "hilbert"], "rbc_grades": [RBC_RADII, RBC_CURVATURES],
                              "dendrite_grades": [DS_RADII, DS_CURVATURES],
                              "style": "white ring with dark halo, unclipped"},
            "hilbert_color_limits": [0, HILBERT_DISPLAY_MAX],
            "hilbert_colorbar_ticks": [0, 10, HILBERT_DISPLAY_MAX], "hilbert_colorbar_top_label": ">= 20",
            "class_colors": CLASS_COLORS, "bifiltration_face_color": BIFILTRATION_COLOR,
            "bifiltration_style": asdict(BIFILTRATION_STYLE), "bifiltration_smooth_lighting": True,
            "bifiltration_color_semantics": "shared included geometry; pale full-mesh context",
            "survival_style_reference": "figures.ds.hilbert_count_summary_plot",
            "survival_line_color": HILBERT_SURVIVAL_LINE_COLOR,
            "survival_marker_color": HILBERT_SURVIVAL_MARKER_COLOR,
        }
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
    data_dir: str | Path, *, rbc_feature_csv: str | Path = RBC_FEATURE_CSV,
    output_dir: str | Path = DS_PUBLICATION_FIGURES_DIR, dpi: int = 600,
    knn_neighbors: int = KNN_NEIGHBORS,
) -> dict[str, Path]:
    """Render the pipeline; ``knn_neighbors`` sets k for the feature-plane colouring."""
    return render_pipeline(prepare_pipeline(data_dir, rbc_feature_csv), output_dir, dpi, knn_neighbors)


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
