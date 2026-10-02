"""Cross-domain paper overview: geodesic bifiltrations and their vectorizations.

Run ``python -m figures.geodesic_bifiltration_overview`` with
DENDRITIC_SPINE_DATA_DIR set. Scientific computation uses the existing core;
only selection, composition, and provenance belong to this publication recipe.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import Bbox
import numpy as np
import multipers as mp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.bifiltration_types import SimplicialBifiltration
from constants.functions import get_box
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR, DS_MINIMAL_PRESENTATIONS_ROOT,
    DS_PUBLICATION_FIGURES_DIR, REPOSITORY_ROOT,
)
from constants.specifications import (
    PresetFiltrationSpecifications, PresetVectorizationSpecifications, Routine,
    TMPHSpecification, TLandscapeSpecification,
)
from figures.bifiltration_panels import BifiltrationMeshStyle, plot_projected_bifiltration_slice
from preprocess.bio_data import TRBC, TDS
from scripts.ds.curvature_range_from_saved_percentiles import curvature_range_from_saved_percentiles
from scripts.ds.hilbert_matrix_from_saved_minpres import hilbert_matrix_from_saved_minpres
from scripts.ds.precompute_minimal_presentations import minimal_presentation_directory
from tda.bifiltration_slices import bifiltration_masks
from tda.filtrations import TFiltration
from tda.mph import TMPH
from tda.vectorizations import TVectorize

RBC_FILE = "000136"
RBC_CLASS = "0.00_discocyte"
# Floor quantization, anchored at zero, shared by RBC slices and landscapes.
# Curvature bins are in the internal superlevel coordinate -c = -300 k2;
# radius bins are in mesh-coordinate units. Both widths must be positive.
RBC_CURVATURE_BIN_SIZE = 0.5
RBC_RADIUS_BIN_SIZE = 0.5
RBC_RADII = (3, 6, 12)
RBC_CURVATURES = (5, 1, -4)  # c = 300 k2, superlevel; bottom to top
RBC_VIEW = (50.0, -60.0, 0.0)
RBC_LANDSCAPE_RADIUS_RANGE = (0.0, 40.0)
RBC_LANDSCAPE_CURVATURE_RANGE = (15.0, -15.0)  # natural c = 300 k2
LANDSCAPE_VMAX = ((25, 5), (5, 5))

DENDRITE_FILE = "d009"
# Manual mesh-panel grades: radius increases left to right; natural curvature
# decreases bottom to top. RBC curvature uses c = 300 k2.
# Set three values, or leave None for the paper ROI endpoints and midpoint.
DS_RADII: tuple[float, float, float] | None = (0.2,0.5,0.8)  # increasing, left to right
DS_CURVATURES: tuple[float, float, float] | None = (50,25,5)  # decreasing, bottom to top
# Must enclose the paper ROI, which retains its configured scientific bounds.
HILBERT_CONTEXT_DISTANCE_RANGE = (0.15, 0.9)
HILBERT_CONTEXT_CURVATURE_RANGE = (0.0, 80.0)
HILBERT_CONTEXT_RESOLUTION = (160, 160)
# Rows: degrees 0, 1. Columns: landscape levels 1, 2. None = automatic maximum.
DS_VIEW = (18.0, -66.0, -18.0)
RBC_COLOR = "#ac3c49"
DS_COLOR = "#127c91"
# Display settings only. Widths are in points; vertex_size is in points squared.
# Set vertex_size=0 for no points, or e.g. 0.4 to show selected vertices.
# Set edge_width=0 for the presentation-style faceted surface without outlines.
RBC_MESH_STYLE = BifiltrationMeshStyle(
    edge_width=0.10, edge_color="#652831", vertex_size=0.0,
    vertex_color="#421c22", ambient=0.42, diffuse=0.58,
    # Camera-space (right, up, toward viewer): oblique upper-left lighting.
    light_direction=(-0.65, 0.45, 0.60),
)
DS_MESH_STYLE = BifiltrationMeshStyle(
    edge_width=0.08, edge_color="#075461", vertex_size=0.0,
    vertex_color="#04343d", ambient=0.58, diffuse=0.42,
)
FIGURE_SIZE = (7.4, 3.35)
COMPUTE = Routine(True, False, False, False)


@dataclass
class OverviewData:
    """Vectorization arrays in (distance, internal curvature) order.

    Curvature coordinate arrays expose natural thresholds, decreasing for
    superlevels; array entries retain their internal-coordinate sampling order.
    """

    rbc: TFiltration
    dendrite: TFiltration
    landscapes: np.ndarray  # (degree 0/1, level, distance, curvature)
    landscape_radius: np.ndarray
    landscape_curvature: np.ndarray  # natural scaled k2, decreasing
    hilbert: np.ndarray
    hilbert_radius: np.ndarray
    hilbert_curvature: np.ndarray  # natural coordinates, decreasing
    hilbert_context: np.ndarray
    hilbert_context_radius: np.ndarray
    hilbert_context_curvature: np.ndarray
    ds_radii: np.ndarray
    ds_curvatures: np.ndarray
    metadata: dict


def _input_record(path: Path) -> dict[str, str]:
    return {"path": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest()}


def _component_count(filtration: TFiltration, masks: tuple[np.ndarray, ...]) -> int:
    """Count active connected components, including isolated vertices."""
    vertex_mask, edge_mask, _ = masks
    edges = filtration.filtration.E[edge_mask]
    n = len(vertex_mask)
    graph = coo_matrix((np.ones(len(edges)), (edges[:, 0], edges[:, 1])), shape=(n, n)).tocsr()
    selected_graph = graph[vertex_mask][:, vertex_mask]
    return int(connected_components(selected_graph, directed=False, return_labels=False))


def _dendrite_grades(
    distance_range: tuple[float, float], curvature_range: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve three ordered natural-coordinate grades for the display grid."""
    radii = np.asarray(DS_RADII if DS_RADII is not None else np.linspace(*distance_range, 3), dtype=float)
    curvatures = np.asarray(DS_CURVATURES if DS_CURVATURES is not None else
                            np.linspace(curvature_range[1], curvature_range[0], 3), dtype=float)
    if radii.shape != (3,) or not np.isfinite(radii).all() or np.any(radii < 0) or not np.all(np.diff(radii) > 0):
        raise ValueError("DS_RADII must contain three finite, nonnegative, strictly increasing values.")
    if curvatures.shape != (3,) or not np.isfinite(curvatures).all() or not np.all(np.diff(curvatures) < 0):
        raise ValueError("DS_CURVATURES must contain three finite, strictly decreasing natural curvature values.")
    return radii, curvatures


def _landscape_color_limits(visible_landscapes: np.ndarray) -> np.ndarray:
    """Resolve positive color maxima in (degree, level) order without changing data."""
    settings = np.asarray(LANDSCAPE_VMAX, dtype=object)
    if settings.shape != (2, 2):
        raise ValueError("LANDSCAPE_VMAX must have two rows (degrees) and two columns (levels).")
    limits = np.empty((2, 2))
    for degree, level in np.ndindex(2, 2):
        requested = settings[degree, level]
        if requested is None:
            maximum = float(visible_landscapes[degree, level].max())
            limits[degree, level] = maximum if maximum > 0 else 1.0
        else:
            maximum = float(requested)
            if not np.isfinite(maximum) or maximum <= 0:
                raise ValueError("Each LANDSCAPE_VMAX value must be positive and finite, or None.")
            limits[degree, level] = maximum
    return limits


def _rbc_landscape_specification() -> TLandscapeSpecification:
    """Convert decreasing natural curvature bounds to the vectorizer's bounds."""
    radius = np.asarray(RBC_LANDSCAPE_RADIUS_RANGE, dtype=float)
    curvature = np.asarray(RBC_LANDSCAPE_CURVATURE_RANGE, dtype=float)
    if (radius.shape != (2,) or not np.isfinite(radius).all()
            or not 0 <= radius[0] < radius[1]):
        raise ValueError("RBC_LANDSCAPE_RADIUS_RANGE must contain two finite, increasing, nonnegative values.")
    if (curvature.shape != (2,) or not np.isfinite(curvature).all()
            or not curvature[0] > curvature[1]):
        raise ValueError("RBC_LANDSCAPE_CURVATURE_RANGE must contain two finite, decreasing natural curvature values.")
    spec = PresetVectorizationSpecifications("landscapes").get("k2", "geodesic", data_type="RBC")
    spec.degrees, spec.max_levels = [0, 1], [2, 2]
    spec.distance_range = tuple(radius.tolist())
    spec.curvature_range = tuple(curvature[::-1].tolist())
    return spec


def _quantize_rbc_filtration(filtration: SimplicialBifiltration) -> SimplicialBifiltration:
    """Coarsen RBC grades using the manually selected positive bin widths."""
    for name, width in (("RBC_CURVATURE_BIN_SIZE", RBC_CURVATURE_BIN_SIZE),
                        ("RBC_RADIUS_BIN_SIZE", RBC_RADIUS_BIN_SIZE)):
        if not np.isfinite(width) or width <= 0:
            raise ValueError(f"{name} must be positive and finite.")
    return filtration.quantize(c_bin_size=RBC_CURVATURE_BIN_SIZE,
                               r_bin_size=RBC_RADIUS_BIN_SIZE)


def prepare_overview(data_dir: str | Path) -> OverviewData:
    """Compute RBC landscapes and load the paper-configured DS presentation.

    RBC uses geodesic k2 superlevels and configurable floor quantization.
    The displayed RBC slices use that same quantized filtration.
    DS uses the unquantized paper filtration. Nine independently counted slices
    must agree with its saved degree-0 minimal presentation before rendering.
    """
    configuration = PAPER_HILBERT_COUNT_CONFIGURATION
    if (configuration.distance_filtration, configuration.curvature_type,
            configuration.curvature_filtration) != ("geodesic", "gaussian_prod", "superlevel"):
        raise ValueError("This overview requires geodesic / Gaussian-product / superlevel DS settings.")
    data_dir = Path(data_dir).expanduser()
    rbc_spec = PresetFiltrationSpecifications("geodesic", "k2", "superlevel").get("RBC")
    rbc_data = TRBC(RBC_FILE, REPOSITORY_ROOT / "data" / RBC_CLASS,
                   save_dir=None, principal_radius=8, clip_curvature_percentiles=3)
    print("Computing discocyte bifiltration and landscapes", flush=True)
    rbc = TFiltration(rbc_data, rbc_spec)
    rbc.filtration = _quantize_rbc_filtration(rbc.filtration)
    # Quantization was already applied, so slices and persistence use one object.
    rbc_mph = TMPH(rbc, TMPHSpecification([0, 1], quantize=False), COMPUTE)
    landscape_spec = _rbc_landscape_specification()
    vectorization = TVectorize(rbc_mph, landscape_spec, COMPUTE).computed
    landscapes = np.stack([vectorization[f"landscape_degree_{degree}"] for degree in (0, 1)])
    # multipers' box sampler uses step (upper - lower) / resolution.
    landscape_radius = np.linspace(*landscape_spec.distance_range, landscape_spec.resolution[0], endpoint=False)
    landscape_box = get_box(landscape_spec.distance_range, landscape_spec.curvature_range,
                            rbc_spec.curvature_filtration)
    # The vectorizer negates natural curvature bounds for superlevel sampling.
    # Expose natural c = 300 k2 without reversing the associated array entries.
    landscape_curvature = -np.linspace(*landscape_box[:, 1], landscape_spec.resolution[1], endpoint=False)

    print("Computing dendrite bifiltration and loading its Hilbert matrix", flush=True)
    presentation_dir = minimal_presentation_directory(
        DS_MINIMAL_PRESENTATIONS_ROOT, configuration.distance_filtration,
        configuration.curvature_type, configuration.curvature_filtration,
        configuration.mesh_type, configuration.principal_radius,
    )
    dendrite_data = TDS(DENDRITE_FILE, data_dir, presentation_dir,
                       mesh_type=configuration.mesh_type,
                       principal_radius=configuration.principal_radius,
                       load_spine_counts=False)
    ds_spec = PresetFiltrationSpecifications("geodesic", "gaussian_prod", "superlevel").get("DS")
    dendrite = TFiltration(dendrite_data, ds_spec)
    curvature_range, percentile_path = curvature_range_from_saved_percentiles(
        configuration.mesh_type, configuration.principal_radius, configuration.curvature_type,
        (configuration.lower_percentile, configuration.upper_percentile), DS_CURVATURE_PERCENTILES_DIR,
    )
    def hilbert(resolution: tuple[int, int],
                distance_range: tuple[float, float] = configuration.distance_range(),
                natural_curvature_range: tuple[float, float] = curvature_range) -> np.ndarray:
        return hilbert_matrix_from_saved_minpres(
            dendrite_data, "geodesic", "gaussian_prod", "superlevel",
            distance_range, natural_curvature_range, resolution,
        )
    matrix = hilbert(configuration.hilbert_resolution)
    radii = np.linspace(*configuration.distance_range(), configuration.hilbert_resolution[0])
    curvatures = np.linspace(curvature_range[1], curvature_range[0], configuration.hilbert_resolution[1])
    for context, roi in ((HILBERT_CONTEXT_DISTANCE_RANGE, configuration.distance_range()),
                         (HILBERT_CONTEXT_CURVATURE_RANGE, curvature_range)):
        if not context[0] < roi[0] < roi[1] < context[1]:
            raise ValueError("Hilbert context bounds must strictly enclose the current paper ROI.")
    context_matrix = hilbert(HILBERT_CONTEXT_RESOLUTION, HILBERT_CONTEXT_DISTANCE_RANGE,
                             HILBERT_CONTEXT_CURVATURE_RANGE)
    context_radii = np.linspace(*HILBERT_CONTEXT_DISTANCE_RANGE, HILBERT_CONTEXT_RESOLUTION[0])
    context_curvatures = np.linspace(*HILBERT_CONTEXT_CURVATURE_RANGE[::-1], HILBERT_CONTEXT_RESOLUTION[1])
    ds_radii, ds_curvatures = _dendrite_grades(configuration.distance_range(), curvature_range)
    # Integrate at the exact selected grades, including nonuniform manual grids.
    ds_mph = TMPH(dendrite, TMPHSpecification([0], compute_targets="minpres", quantize=False),
                  Routine(False, False, True, False))
    slice_matrix = np.asarray(mp.point_measure.integrate_measure(
        *ds_mph.get_signed_measure(degree=0, invariant="hilbert", grid_strategy="exact"),
        filtration_grid=[ds_radii, -ds_curvatures],
    ))
    slice_records = []
    for j, curvature in enumerate(ds_curvatures):
        for i, radius in enumerate(ds_radii):
            masks = bifiltration_masks(dendrite.filtration, -curvature, radius)
            count = _component_count(dendrite, masks)
            if count != slice_matrix[i, j]:
                raise ValueError(f"Saved DS presentation disagrees with mesh at {(radius, curvature)}: {slice_matrix[i, j]} != {count}")
            slice_records.append({"radius": float(radius), "curvature": float(curvature),
                                  "degree_0_hilbert": count,
                                  "simplex_counts": [int(m.sum()) for m in masks]})
    metadata = {
        "figure": "geodesic_bifiltration_overview",
        "purpose": "Illustrative bifiltrations and their vectorizations; not classification or annotation validation.",
        "coordinate_order": ["geodesic radius", "internal curvature"],
        "geodesic_definition": "Shortest paths on mesh edges weighted by Euclidean edge length.",
        "rbc": {
            "sample": RBC_FILE, "class": RBC_CLASS, "mesh": _input_record(rbc_data.obj_file),
            "principal_radius": 8, "clip_curvature_percentiles": 3,
            "filtration": vars(rbc_spec), "quantization": {
                "method": "floor", "bin_sizes": [RBC_CURVATURE_BIN_SIZE, RBC_RADIUS_BIN_SIZE],
                "coordinate_order": ["internal curvature (-300 k2)", "geodesic radius"],
                "origins": [0, 0],
            },
            "slice_radii": RBC_RADII, "slice_scaled_curvatures": RBC_CURVATURES,
            "vectorization": vars(landscape_spec), "multipers_level_indices": [0, 1],
            "display_level_labels": [1, 2], "landscape_sampling": "lower-inclusive, upper-exclusive",
            "landscape_internal_box": landscape_box.tolist(),
            "landscape_curvature_coordinates": "natural c = 300 k2; decreasing; upper-inclusive, lower-exclusive",
            "landscape_method": "multipers module approximations of degree-0 and degree-1 minimal presentations",
            "display_distance_range": RBC_LANDSCAPE_RADIUS_RANGE,
            "display_scaled_curvature_range": RBC_LANDSCAPE_CURVATURE_RANGE[::-1],
            "view": RBC_VIEW, "smooth_lighting": False,
            "landscape_array_order": ["degree", "level", "distance", "curvature"],
        },
        "dendrite": {
            "sample": DENDRITE_FILE, "mesh": _input_record(dendrite_data.obj_file),
            "configuration": asdict(configuration), "clip_curvature_percentiles": 0,
            "minimal_presentation": _input_record(presentation_dir / f"{DENDRITE_FILE}_minpres.pkl"),
            "percentile_table": _input_record(percentile_path),
            "curvature_range": curvature_range, "degree": 0, "quantization": None,
            "hilbert_sampling": "both endpoints included; increasing r, decreasing natural c",
            "slice_checks": slice_records, "view": DS_VIEW,
            "slice_radii": ds_radii.tolist(), "slice_curvatures": ds_curvatures.tolist(),
            "slice_selection": {"radii": "automatic" if DS_RADII is None else "manual",
                                "curvatures": "automatic" if DS_CURVATURES is None else "manual"},
            "hilbert_display_context": {
                "distance_range": HILBERT_CONTEXT_DISTANCE_RANGE,
                "curvature_range": HILBERT_CONTEXT_CURVATURE_RANGE,
                "resolution": HILBERT_CONTEXT_RESOLUTION,
                "role": "display context only; outlined ROI retains paper bounds",
            },
        },
        "rendering": {"projection": "orthographic", "context": "ghost full mesh behind selected simplices",
                      "figure_size_inches": FIGURE_SIZE,
                      "vectorization_panel_box_aspect": 1.0,
                      "filtration_growth_direction": "bottom left to top right",
                      "landscape_display": "heatmaps with individual linear color scales"},
        "recipe": _input_record(Path(__file__)),
        "mesh_renderer": _input_record(REPOSITORY_ROOT / "figures" / "bifiltration_panels.py"),
        "software": {name: version(name) for name in ("numpy", "matplotlib", "multipers", "scipy", "trimesh", "libigl")},
    }
    return OverviewData(rbc, dendrite, landscapes, landscape_radius, landscape_curvature,
                        matrix, radii, curvatures, context_matrix, context_radii, context_curvatures,
                        ds_radii, ds_curvatures, metadata)


def _text(fig, x: float, y: float, text: str, **kwargs) -> None:
    fig.text(x, y, text, transform=fig.transFigure, **kwargs)


def _arrow(fig, start: tuple[float, float], end: tuple[float, float], color: str) -> None:
    fig.add_artist(FancyArrowPatch(start, end, transform=fig.transFigure,
                                  arrowstyle="-|>", mutation_scale=6, lw=0.6, color=color))


def _panel_title(fig, x: float, y: float, letter: str, title: str, color: str) -> None:
    """Center the complete heading at x, retaining a bold panel letter."""
    heading = HPacker(children=[
        TextArea(f"({letter})", textprops={"color": color, "weight": "bold", "fontsize": 7.5}),
        TextArea(title, textprops={"color": color, "weight": "medium", "fontsize": 7.5}),
    ], align="baseline", pad=0, sep=5)
    fig.add_artist(AnchoredOffsetbox(
        loc="lower center", child=heading, bbox_to_anchor=(x, y),
        bbox_transform=fig.transFigure, frameon=False, pad=0, borderpad=0,
    ))


def _grid(fig, filtration: TFiltration, radii, curvatures, *, left: float,
          color: str, view: tuple[float, float, float], superlevel: bool,
          right_axis: bool | None = None) -> list[dict]:
    """Draw natural-coordinate slices; axis placement is independent of direction."""
    if right_axis is None:
        right_axis = superlevel
    width, height, bottom = 0.250 if right_axis else 0.282, 0.745, 0.09
    cell_w, cell_h = width / 3, height / 3
    right = left + width
    tick_x = right + 0.007 if right_axis else left - 0.009
    arrow_x = tick_x + 0.015 if right_axis else tick_x - 0.015
    label_x = arrow_x + 0.011 if right_axis else arrow_x - 0.011
    records = []
    for row, c in enumerate(curvatures):
        y = bottom + row * cell_h
        _text(fig, tick_x, y + cell_h / 2, f"$c={c:.3g}$",
              rotation=270 if right_axis else 90, ha="center", va="center", fontsize=6)
        for col, r in enumerate(radii):
            x = left + col * cell_w
            ax = fig.add_axes((x, y, cell_w, cell_h))
            masks = bifiltration_masks(filtration.filtration, -c if superlevel else c, r)
            plot_projected_bifiltration_slice(ax, filtration.filtration, masks, color=color, view=view,
                                             style=DS_MESH_STYLE if right_axis else RBC_MESH_STYLE)
            records.append({"radius": float(r), "curvature": float(c),
                            "simplex_counts": [int(m.sum()) for m in masks]})
            if row == 0:
                _text(fig, x + cell_w / 2, bottom + height + 0.017, f"$r={r:g}$", ha="center", fontsize=6)
    _arrow(fig, (left, 0.887), (left + width, 0.887), color)
    _text(fig, left + width / 2, 0.898, "geodesic radius r increases", ha="center", fontsize=6)
    _arrow(fig, (arrow_x, bottom), (arrow_x, bottom + height), color)
    _text(fig, label_x, bottom + height / 2,
          "curvature threshold " + ("$c$ decreases" if superlevel else "$c$ increases"),
          rotation=270 if right_axis else 90, ha="center", va="center", fontsize=6)
    return records


def render_overview(data: OverviewData, output_dir: str | Path, dpi: int = 600) -> dict[str, Path]:
    """Save a compact PNG/PDF and a JSON provenance sidecar."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = output_dir / "geodesic-bifiltration-vectorizations"
    rlo, rhi = RBC_LANDSCAPE_RADIUS_RANGE
    chi, clo = RBC_LANDSCAPE_CURVATURE_RANGE
    rr = (data.landscape_radius >= rlo) & (data.landscape_radius <= rhi)
    cc = (data.landscape_curvature >= clo) & (data.landscape_curvature <= chi)
    color_limits = _landscape_color_limits(data.landscapes[:, :, rr][:, :, :, cc])
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 6.5,
                         "axes.linewidth": 0.5, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=FIGURE_SIZE, facecolor="white")
        _panel_title(fig, 0.075 + 0.282 / 2, 0.950, "a", "Discocyte bifiltration", RBC_COLOR)
        _panel_title(fig, 0.675 + 0.250 / 2, 0.950, "d", "Dendrite bifiltration", DS_COLOR)
        data.metadata["rbc"]["slice_records"] = _grid(
            fig, data.rbc, RBC_RADII, RBC_CURVATURES, left=0.075,
            color=RBC_COLOR, view=RBC_VIEW, superlevel=True, right_axis=False)
        _grid(fig, data.dendrite, data.ds_radii, data.ds_curvatures, left=0.675,
              color=DS_COLOR, view=DS_VIEW, superlevel=True)
        _text(fig, 0.215, 0.045, r"$\kappa_2$ curvature · superlevel", ha="center", fontsize=6)
        _text(fig, 0.800, 0.045, "Gaussian-product curvature · superlevel", ha="center", fontsize=6)

        _panel_title(fig, (0.421 + 0.535 + 0.075) / 2, 0.950, "b", "Discocyte landscapes", RBC_COLOR)
        # Figure-relative widths and heights differ for physically square axes.
        landscape_width = 0.075
        landscape_height = landscape_width * FIGURE_SIZE[0] / FIGURE_SIZE[1]
        cmap = LinearSegmentedColormap.from_list("rbc_landscape", ["#fff4f0", "#d77b83", "#7c1835"])
        color_ranges = {}
        for degree, y in enumerate((0.730, 0.525)):
            _text(fig, 0.649, y + landscape_height / 2, f"degree {degree}",
                  rotation=270, ha="center", va="center", fontsize=6)
            for level, x in enumerate((0.421, 0.535)):
                ax = fig.add_axes((x, y, landscape_width, landscape_height))
                z = data.landscapes[degree, level][np.ix_(rr, cc)]
                vmax = float(color_limits[degree, level])
                color_ranges[f"degree_{degree}_level_{level + 1}"] = [0, vmax]
                # Keep neighboring sample centers so their cells cover the view
                # boundary; cropping centers first can leave an unpainted strip.
                im = ax.pcolormesh(data.landscape_radius, data.landscape_curvature,
                                   data.landscapes[degree, level].T,
                                   shading="nearest", cmap=cmap, vmin=0, vmax=vmax, rasterized=True)
                ax.set(xlim=(rlo, rhi), ylim=(chi, clo))
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3))
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
                if degree == 0:
                    ax.set_title(f"level {level + 1}", fontsize=6, pad=1)
                ax.tick_params(labelsize=5, pad=2, length=2, width=0.5, direction="out",
                               labelbottom=degree == 1, labelleft=level == 0)
                cax = fig.add_axes((x + landscape_width + 0.005, y, 0.005, landscape_height))
                cb = fig.colorbar(im, cax=cax, ticks=[0, vmax],
                                  extend="max" if np.any(z > vmax) else "neither")
                cb.ax.set_yticklabels(["0", f"{vmax:.3g}"])
                cb.ax.tick_params(labelsize=5, pad=2, length=2, width=0.5, direction="out")
                cb.set_label(rf"$\lambda_{{{level + 1}}}^{{{degree}}}$", fontsize=6,
                             rotation=0, ha="center", va="center")
                cb.ax.yaxis.set_label_coords(3.5, 0.5)
        _text(fig, 0.5155, 0.466, "radius $r$", ha="center", fontsize=6)
        _text(fig, 0.389, 0.710, "curvature threshold $c$", rotation=90,
              ha="center", va="center", fontsize=6)
        data.metadata["rbc"]["landscape_display_color_ranges"] = color_ranges
        data.metadata["rbc"]["landscape_vmax_requested"] = np.asarray(LANDSCAPE_VMAX, dtype=object).tolist()

        _panel_title(fig, 0.512, 0.408, "c", "Dendrite Hilbert matrix", DS_COLOR)
        hilbert_bottom = 0.100
        # Grow upward into the title gap, retaining the bottom and square aspect.
        hilbert_height = 0.265 * 1.05
        hilbert_width = hilbert_height * FIGURE_SIZE[1] / FIGURE_SIZE[0]
        hilbert_left = 0.512 - hilbert_width / 2
        ax = fig.add_axes((hilbert_left, hilbert_bottom, hilbert_width, hilbert_height))
        cmap = LinearSegmentedColormap.from_list("ds_hilbert", ["#f2f9fb", "#51aebc", "#064653"])
        # Transpose (r,c) -> (vertical c,horizontal r); natural c is decreasing.
        im = ax.pcolormesh(data.hilbert_context_radius, data.hilbert_context_curvature, data.hilbert_context.T,
                           shading="nearest", cmap=cmap, rasterized=True,
                           vmin=float(data.hilbert_context.min()), vmax=float(data.hilbert_context.max()))
        ax.set(xlim=HILBERT_CONTEXT_DISTANCE_RANGE, ylim=HILBERT_CONTEXT_CURVATURE_RANGE[::-1])
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.tick_params(labelsize=5.5, pad=2, length=2, width=0.5, direction="out")
        ax.set_ylabel("curvature threshold $c$", labelpad=1)
        ax.set_xlabel("radius $r$", labelpad=1)
        # The paper ROI is independent of manually selected mesh-panel grades.
        rlo, rhi = data.hilbert_radius[[0, -1]]
        chi, clo = data.hilbert_curvature[[0, -1]]
        outline = Rectangle((rlo, clo), rhi - rlo, chi - clo, fill=False,
                            edgecolor="white", linewidth=0.85, zorder=4)
        ax.add_patch(outline)
        ax.text(rlo + 0.018, chi - 3, "ROI", ha="left", va="bottom", fontsize=5.5,
                color="white", zorder=5)
        cax = fig.add_axes((hilbert_left + hilbert_width + 0.009, hilbert_bottom, 0.008, hilbert_height))
        cb = fig.colorbar(im, cax=cax)
        cb.locator = MaxNLocator(nbins=5, steps=[1, 2, 5, 10], integer=True)
        cb.update_ticks()
        cb.ax.tick_params(labelsize=5.5, pad=2, length=2, width=0.5, direction="out")
        cb.set_label("components", fontsize=5.5, rotation=270, labelpad=7)
        png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
        # Trim only unused bottom space; preserve the publication width and all
        # panel positions, with a small margin below the lowest text.
        fig.canvas.draw()
        bottom_trim = max(0.0, fig.get_tightbbox(fig.canvas.get_renderer()).y0 - 0.04)
        export_box = Bbox.from_extents(0.0, bottom_trim, *FIGURE_SIZE)
        fig.savefig(png, dpi=dpi, facecolor="white", bbox_inches=export_box, pad_inches=0)
        fig.savefig(pdf, dpi=dpi, facecolor="white", bbox_inches=export_box, pad_inches=0)
        data.metadata["rendering"]["bottom_trim_inches"] = bottom_trim
        data.metadata["rendering"]["export_size_inches"] = [FIGURE_SIZE[0], FIGURE_SIZE[1] - bottom_trim]
        plt.close(fig)
    data.metadata["recipe"] = _input_record(Path(__file__))
    data.metadata["mesh_renderer"] = _input_record(Path(__file__).with_name("bifiltration_panels.py"))
    data.metadata["rendering"]["mesh_styles"] = {
        "rbc": asdict(RBC_MESH_STYLE), "dendrite": asdict(DS_MESH_STYLE),
    }
    data.metadata["rbc"]["smooth_lighting"] = False
    data.metadata["rendering"]["dpi"] = dpi
    data.metadata["dendrite"]["hilbert_value_range"] = [int(data.hilbert.min()), int(data.hilbert.max())]
    data.metadata["dendrite"]["hilbert_display_context"]["value_range"] = [int(data.hilbert_context.min()), int(data.hilbert_context.max())]
    metadata_path = stem.with_suffix(".json")
    metadata_path.write_text(json.dumps(data.metadata, indent=2) + "\n")
    return {"png_path": png, "pdf_path": pdf, "metadata_path": metadata_path}


def generate_geodesic_bifiltration_overview(
    *, data_dir: str | Path, publication_save_dir: str | Path = DS_PUBLICATION_FIGURES_DIR,
    dpi: int = 600,
) -> dict[str, Path]:
    """Prepare and export the cross-domain manuscript overview."""
    return render_overview(prepare_overview(data_dir), publication_save_dir, dpi)


def main() -> None:
    """Use the existing publication output directory and local DS data setting."""
    data_dir = os.environ.get("DENDRITIC_SPINE_DATA_DIR")
    if data_dir is None:
        raise RuntimeError("Set DENDRITIC_SPINE_DATA_DIR to the local Neuropil-selected directory.")
    for kind, path in generate_geodesic_bifiltration_overview(data_dir=data_dir).items():
        print(f"{kind}: {path}")


if __name__ == "__main__":
    main()
