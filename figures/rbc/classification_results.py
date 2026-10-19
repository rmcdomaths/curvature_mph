"""Main-text RBC results: degree-0 spike curves and degree-1 loop features.

Run ``python -m figures.rbc.classification_results`` from the repository root.
Both halves read mesh - landscapes - plot. The left half shows echinocyte meshes,
their degree-0 landscapes and the per-class spike curves Lambda(0, k); the right
half shows discocyte, stomatocyte and spherocyte meshes, their degree-1 landscapes
and the display-only kNN loop-feature plane of the pipeline figure. Example cells
and their cached landscapes are those of the SI pages (``figures.rbc.bifiltration_si``).
No classifier is trained or evaluated here; accuracies belong to the text and SI.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_hex
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator
import numpy as np

from constants.ds.paths import DS_PUBLICATION_FIGURES_DIR, REPOSITORY_ROOT
from constants.specifications import TLandscapeSpecification, TMPHSpecification, compute_basic_integrals
from figures.bifiltration_panels import plot_curvature_mesh
from figures.mph_pipeline_overview import (
    CLASS_COLORS, HEADER_FONTSIZE, KNN_NEIGHBORS, LABEL_FONTSIZE, TICK_FONTSIZE, _PALETTE,
    _feature_panel, load_rbc_feature_csv,
)
from figures.rbc.bifiltration_si import (
    CLIP_PERCENTILES, COMPUTE, MESH_COLOR_RANGE, PRINCIPAL_RADIUS, RBC_FEATURE_CSV, RBCPage, VIEW,
    feature_landscape_specification, prepare_cell,
)
from tda.mph import TMPH
from tda.vectorizations import TVectorize


# Spike curves: landscape levels k (1-based; CSV column lambda-(k-1)). Levels 1-2 reflect
# the cell body and rims rather than spikes and are deliberately omitted.
SPIKE_LEVELS = tuple(range(3, 36))
SPIKE_QUANTILES = (25.0, 50.0, 75.0)  # Band, line, band.
FEATURE_COLUMN = "mph_distance-geodesic-1_curvature-k1-superlevel-300_integral_degree-{}_lambda-{}_all"
SPIKE_COLUMN = FEATURE_COLUMN.format(0, "{}")
# Display classes, top to bottom along the shape spectrum; stomatocytes I/II are pooled.
SPIKE_CLASSES = {
    "echinocyte III": ("1.00_echinocyte_III",),
    "echinocyte II": ("0.67_echinocyte_II",),
    "echinocyte I": ("0.33_echinocyte_I",),
    "discocyte": ("0.00_discocyte",),
    "stomatocyte": ("-0.33_stomatocyte_I", "-0.67_stomatocyte_II"),
    "spherocyte": ("-1.00_spherocyte",),
}
SPIKE_COLORS = {
    **{label: to_hex(_PALETTE[sources[0]]) for label, sources in SPIKE_CLASSES.items() if len(sources) == 1},
    **CLASS_COLORS,
}

# Example cells. Loop cells: the SI cells, except that the pooled stomatocyte class uses
# the SI selection rule on the pooled class, which selects stomatocyte II 000030.
# Echinocytes are selected in code by their spike curves (``select_spike_cells``).
SPIKE_CELL_CLASSES = ("echinocyte III", "echinocyte II", "echinocyte I")
LOOP_CELLS = {"discocyte": ("0.00_discocyte", "000136"),
              "stomatocyte": ("-0.67_stomatocyte_II", "000030"),
              "spherocyte": ("-1.00_spherocyte", "000044")}
CELL_SELECTION_RULE = {
    "loops": ("Tracked example closest to the class median of standardised log10(Lambda(1,1), "
              "Lambda(1,2)); stomatocytes I/II pooled (the SI rule)."),
    "spikes": ("Tracked example whose Lambda(0, k), k = 3-35, is closest to the class median curve "
               "in relative L1 distance: sum_k |Lambda - median| / sum_k median."),
}
# Degree-0 landscapes of the spike examples are recomputed to this level (the SI cache
# holds levels 1-3) from the cached SI bifiltrations, and cached separately.
SPIKE_LANDSCAPE_MAX_LEVEL = 15
RESULTS_CACHE_ROOT = REPOSITORY_ROOT / "outputs" / "rbc" / "classification_results"
# Landscape levels shown per half: degree 0 for the echinocytes (levels 1-3 are cached),
# degree 1 for the loop cells.
# Spikes: k = 3, the first spike level of (b), and k = 15, where the classes are still
# well apart (at k = 20 the echinocyte III example is near the common plateau).
LANDSCAPE_LEVELS = {"spikes": (0, (3, 15)), "loops": (1, (1, 2))}
# The cells of (c) are starred in the feature plane (d); stars are small so that the one
# in the tight spherocyte cluster does not hide its neighbours.
STAR_SIZE = 32  # Points squared; the pipeline figure uses 60.
# Display windows of the landscapes, natural (r, c), with their ticks; the integrals shown
# are still those of the whole feature box (c from -54 to 75). Loops: the pipeline-figure
# window, extended to c = -10 so the top of the discocyte loop is not cut, and to c = 65
# so that the integral annotation sits below the stomatocyte loop. Spikes: the
# spike signal of the shown levels lies at r <= 14 and 17 <= c <= 58 (spike tips); outside
# it there is only a thin column at r < 2 spanning all c (the persisting cell body). The
# spike window is fitted to the signal with a small margin (r <= 17) and extends to c = 80, past the feature box
# (c <= 75), so that the bottom band holding the integral is empty: no vertex of the shown
# cells has c above 62.5, so every landscape is exactly zero there, and the panel
# background beyond the box is the colour of zero. The JSON records the mass fraction
# inside each window.
LANDSCAPE_WINDOW = {"spikes": ((0.0, 17.0), (10.0, 80.0)), "loops": ((0.0, 50.0), (-10.0, 65.0))}
LANDSCAPE_TICKS = {"spikes": ((0, 10), (25, 50, 75)), "loops": ((0, 20, 40), (0, 30, 60))}
# Integral annotation (axes x, y, ha, va): bottom centre, empty in every panel (high
# curvature at large radius); centred so that the side margins are equal at every width.
INTEGRAL_POSITION = (.5, .05, "center", "bottom")
# Spike-curve y limit: this factor times the largest class median; bands may clip at low k.
SPIKE_YLIM_FACTOR = 1.12

# Layout in inches; exact 7.0-inch canvas, no tight crop.
# Each 3 x 2 landscape block is made of squares and sets the panel height of the plots.
LANDSCAPE_GAP = .04  # Between landscape panels, horizontally and vertically.
LANDSCAPE_WIDTH = LANDSCAPE_HEIGHT = .40
LANDSCAPE_BLOCK_WIDTH = 2 * LANDSCAPE_WIDTH + LANDSCAPE_GAP
PANEL_BOTTOM, PANEL_HEIGHT = .30, 3 * LANDSCAPE_HEIGHT + 2 * LANDSCAPE_GAP
ROW_HEIGHT = PANEL_HEIGHT / 3
ROW_LABEL_HEIGHT = .09  # Class name above each mesh row.
# Each half reads mesh - landscapes - plot; the two plots have equal widths. The gap
# between the halves (spike plot to loop mesh column) is wider than any gap inside a half.
# Mesh columns fit the widest centred row label; each landscape block leaves room for its
# curvature label to the right of the row labels.
PLOT_WIDTH = .95
MESH_X = {"spikes": (.04, .66)}
LANDSCAPE_X = {"spikes": 1.00}
SPIKE_X = (LANDSCAPE_X["spikes"] + LANDSCAPE_BLOCK_WIDTH + .67,
           LANDSCAPE_X["spikes"] + LANDSCAPE_BLOCK_WIDTH + .67 + PLOT_WIDTH)
PLANE_X = (6.96 - PLOT_WIDTH, 6.96)
LANDSCAPE_X["loops"] = PLANE_X[0] - .62 - LANDSCAPE_BLOCK_WIDTH
MESH_X["loops"] = (LANDSCAPE_X["loops"] - .92, LANDSCAPE_X["loops"] - .30)
# Above each half: its panel letter (left) and a header (centred) over a thin rule. The
# caption refers to the parts of a half as left (meshes), middle (landscapes) and right.
RULE_OFFSET = .07  # Rule above the panel tops.
HEADER_OFFSET = .045  # Letter and header baseline above the rule.
HALF_HEADERS = {"spikes": ("a", "Degree-0 landscapes quantify spikes"),
                "loops": ("b", "Degree-1 landscapes quantify loops and dents")}
FIGURE_SIZE = (7.0, PANEL_BOTTOM + PANEL_HEIGHT + RULE_OFFSET + HEADER_OFFSET + .12)
COLORBAR_WIDTH = .05
XLABEL_OFFSET = .14  # Top of every bottom label (x and colourbar labels) below PANEL_BOTTOM.
YLABEL_OFFSET = {"spike": .22, "plane": .15, "landscape": .17}
MESH_COLORBAR = (.275, .025)  # Bottom, height; ticks and label sit below.
LINE_WIDTH = .5  # Points; spines, colourbar outlines and tick marks throughout.
MESH_COLORBAR_WIDTH = .52  # Shared by both mesh columns, centred under each.


@dataclass
class ResultsData:
    spike_summary: dict
    spike_pages: dict[str, RBCPage]
    loop_pages: dict[str, RBCPage]
    features: list[dict]
    metadata: dict


def _input_record(path: Path) -> dict:
    return {"path": str(Path(path).resolve()), "sha256": sha256(Path(path).read_bytes()).hexdigest()}


def load_spike_curves(path: str | Path, levels: tuple[int, ...] = SPIKE_LEVELS) -> dict[str, np.ndarray]:
    """Degree-0 ``_all`` landscape integrals per display class, shape (cells, levels).

    ``levels`` are 1-based landscape levels k; level k is CSV column ``lambda-(k-1)``.
    Values are raw grid sums over the shared RBC feature box, as in the CSV.
    """
    source_to_label = {source: label for label, sources in SPIKE_CLASSES.items() for source in sources}
    curves = {label: [] for label in SPIKE_CLASSES}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        columns = [SPIKE_COLUMN.format(k - 1) for k in levels]
        missing = set(columns) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"RBC CSV lacks spike columns {sorted(missing)}.")
        for raw in reader:
            label = source_to_label.get(raw["cell_type"].strip())
            if label is not None:
                curves[label].append([float(raw[column]) for column in columns])
    arrays = {label: np.asarray(rows, dtype=float) for label, rows in curves.items()}
    for label, values in arrays.items():
        if not len(values) or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError(f"{label}: spike integrals must be present, finite and nonnegative.")
    return arrays


def spike_curve_summary(curves: dict[str, np.ndarray], quantiles: tuple[float, ...] = SPIKE_QUANTILES) -> dict:
    """Per-class percentiles of Lambda(0, k) at every level; arrays are (quantile, level)."""
    return {label: {"cells": int(len(values)), "quantiles": list(quantiles),
                    "values": np.percentile(values, quantiles, axis=0)}
            for label, values in curves.items()}


def _csv_rows(path: str | Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _csv_integral(path: str | Path, file_num: str, degree: int, level: int) -> float:
    """Whole-box integral Lambda(degree, level) of one cell from the feature CSV (1-based level)."""
    row = next(r for r in _csv_rows(path) if f"{int(r['filenum']):06d}" == file_num)
    return float(row[FEATURE_COLUMN.format(degree, level - 1)])


def select_spike_cells(path: str | Path) -> tuple[dict[str, tuple[str, str]], dict]:
    """Per echinocyte class, the tracked mesh (in ``data/``) whose spike curve Lambda(0, k),
    k in ``SPIKE_LEVELS``, is closest to the class median in relative L1 distance."""
    rows = _csv_rows(path)
    columns = [SPIKE_COLUMN.format(k - 1) for k in SPIKE_LEVELS]
    cells, record = {}, {}
    for label in SPIKE_CELL_CLASSES:
        (cell_class,) = SPIKE_CLASSES[label]
        curves = {f"{int(r['filenum']):06d}": np.array([float(r[c]) for c in columns])
                  for r in rows if r["cell_type"].strip() == cell_class}
        median = np.median(np.stack(list(curves.values())), axis=0)
        tracked = sorted(p.stem for p in (REPOSITORY_ROOT / "data" / cell_class).glob("*.obj"))
        distances = {num: float(np.abs(curves[num] - median).sum() / median.sum()) for num in tracked}
        chosen = min(distances, key=distances.get)
        cells[label] = (cell_class, chosen)
        record[label] = {"class": cell_class, "sample": chosen, "relative_l1_to_median": distances}
    return cells, record


def _with_spike_landscapes(page: RBCPage, max_level: int = SPIKE_LANDSCAPE_MAX_LEVEL) -> RBCPage:
    """``page`` with degree-0 landscapes for levels 1..``max_level`` on the SI feature box,
    computed from its cached quantized bifiltration and cached under ``RESULTS_CACHE_ROOT``."""
    si_spec = feature_landscape_specification()
    spec = TLandscapeSpecification([0], [max_level], si_spec.distance_range, si_spec.curvature_range,
                                   si_spec.resolution)
    settings = {"si_settings": page.metadata["settings"], "vectorization": vars(spec)}
    cache_dir = RESULTS_CACHE_ROOT / page.cell_class
    paths = {"settings": cache_dir / f"{page.file_num}_degree-0_levels-{max_level}_settings.json",
             "landscapes": cache_dir / f"{page.file_num}_degree-0_levels-{max_level}.npz"}
    if (all(path.is_file() for path in paths.values())
            and json.loads(paths["settings"].read_text()) == json.loads(json.dumps(settings))):
        with np.load(paths["landscapes"]) as stored:
            landscape = stored["landscape_degree_0"]
    else:
        print(f"Computing degree-0 landscapes of {page.cell_class} {page.file_num} "
              f"to level {max_level} (several minutes)", flush=True)
        mph = TMPH(page.filtration, TMPHSpecification([0], quantize=False), COMPUTE)
        landscape = TVectorize(mph, spec, COMPUTE).computed["landscape_degree_0"]
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(paths["landscapes"], landscape_degree_0=landscape)
        paths["settings"].write_text(json.dumps(settings, indent=2) + "\n")
    # Landscape levels do not depend on how many are requested: the SI levels must agree.
    si_levels = page.landscapes["landscape_degree_0"]
    if landscape.shape[0] != max_level or not np.allclose(landscape[:len(si_levels)], si_levels):
        raise ValueError(f"{page.file_num}: recomputed degree-0 landscapes disagree with the SI cache.")
    landscapes = {**page.landscapes, "landscape_degree_0": landscape}
    integrals = {**page.integrals, **{k: v for k, v in compute_basic_integrals(
        {"landscape_degree_0": landscape}).items() if k.endswith("_all")}}
    metadata = {**page.metadata, "spike_landscape_cache": {k: str(v) for k, v in paths.items()}}
    return replace(page, landscapes=landscapes, integrals=integrals, metadata=metadata)


def prepare_results(rbc_feature_csv: str | Path = RBC_FEATURE_CSV) -> ResultsData:
    """Load CSV features and the cached SI landscapes; check shown integrals against the CSV."""
    spike_summary = spike_curve_summary(load_spike_curves(rbc_feature_csv))
    features = load_rbc_feature_csv(rbc_feature_csv)
    marked = set(LOOP_CELLS.values())  # (source cell type, sample) of the cells of (c).
    for row in features:
        row["is_example"] = (row["source_cell_type"], row["sample_id"]) in marked
    if sum(row["is_example"] for row in features) != len(marked):
        raise ValueError("Every cell of (c) must be present in the feature CSV.")
    spike_cells, selection = select_spike_cells(rbc_feature_csv)
    spike_pages = {label: _with_spike_landscapes(prepare_cell(*cell)) for label, cell in spike_cells.items()}
    loop_pages = {label: prepare_cell(*cell) for label, cell in LOOP_CELLS.items()}
    integral_checks = {}
    for half, pages in (("spikes", spike_pages), ("loops", loop_pages)):
        degree, levels = LANDSCAPE_LEVELS[half]
        keys = [_integral_key(degree, k) for k in levels]
        for page in pages.values():
            csv_values = [_csv_integral(rbc_feature_csv, page.file_num, degree, k) for k in levels]
            integral_checks[page.file_num] = bool(np.allclose(
                [page.integrals[k] for k in keys], csv_values, rtol=1e-3, atol=.5))
    if not all(integral_checks.values()):
        raise ValueError(f"Cached landscape integrals disagree with the feature CSV: {integral_checks}.")
    metadata = {
        "figure": "rbc_classification_results", "recipe_source": _input_record(Path(__file__)),
        "feature_csv": _input_record(Path(rbc_feature_csv)),
        "settings": {"distance": "geodesic", "curvature": "c = 300 k1, superlevel",
                     "principal_radius": PRINCIPAL_RADIUS, "clip_percentiles": CLIP_PERCENTILES,
                     "feature_box": vars(feature_landscape_specification())},
        "spike_curves": {
            "homological_degree": 0, "levels_1_based": list(SPIKE_LEVELS),
            "csv_columns": [SPIKE_COLUMN.format(k - 1) for k in SPIKE_LEVELS],
            "statistic": "per-class median (line) and 25th-75th percentile band (shading)",
            "omitted_levels": "1-2: cell body and rims, not spikes",
            "plateau": "constant tail from unconnected high-curvature vertices at small radius",
            "classes": {label: {"source_cell_types": list(SPIKE_CLASSES[label]), "cells": s["cells"],
                                "color": SPIKE_COLORS[label]} for label, s in spike_summary.items()},
        },
        "example_cells": {label: {"class": cls, "sample": num}
                          for label, (cls, num) in {**spike_cells, **LOOP_CELLS}.items()},
        "cell_selection_rule": CELL_SELECTION_RULE,
        "spike_cell_selection": selection,
        "landscapes": {
            half: {"homological_degree": degree, "levels": list(levels),
                   "integrals": {p.file_num: [p.integrals[_integral_key(degree, k)] for k in levels]
                                 for p in pages.values()}}
            for half, pages in (("spikes", spike_pages), ("loops", loop_pages))
            for degree, levels in [LANDSCAPE_LEVELS[half]]},
        "landscape_integrals_match_csv": integral_checks,
        "cache": {p.file_num: p.metadata["cache"] for p in {**spike_pages, **loop_pages}.values()},
        "classifier": "none; the background is a display-only kNN vote as in the pipeline figure",
        "versions": {name: version(name) for name in ("numpy", "matplotlib", "multipers", "scipy", "scikit-learn")},
    }
    return ResultsData(spike_summary, spike_pages, loop_pages, features, metadata)


def _integral_key(degree: int, level: int) -> str:
    """Integral key of the 1-based landscape level ``level``."""
    return f"integral_degree-{degree}_lambda-{level - 1}_all"


def _axes(fig, x: float, y: float, width: float, height: float):
    return fig.add_axes((x / FIGURE_SIZE[0], y / FIGURE_SIZE[1], width / FIGURE_SIZE[0], height / FIGURE_SIZE[1]))


def _text(fig, x: float, y: float, label: str, **kwargs):
    return fig.text(x / FIGURE_SIZE[0], y / FIGURE_SIZE[1], label, **kwargs)


def _row_bottom(row: int) -> float:
    return PANEL_BOTTOM + (2 - row) * ROW_HEIGHT


def _row_label(fig, x: tuple, row: int, label: str) -> Line2D:
    """Class name above a mesh row, keyed by a marker in the class colour, centred on the
    column ``x``; returns the marker."""
    y = _row_bottom(row) + ROW_HEIGHT - ROW_LABEL_HEIGHT / 2
    marker_width, gap = .045, .03  # Inches; marker diameter and marker-to-text gap.
    text = _text(fig, 0, y, label[0].upper() + label[1:], ha="left", va="center", fontsize=TICK_FONTSIZE)
    width = text.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    left = (x[0] + x[1] - marker_width - gap - width) / 2
    text.set_x((left + marker_width + gap) / FIGURE_SIZE[0])
    return fig.add_artist(Line2D([(left + marker_width / 2) / FIGURE_SIZE[0]], [y / FIGURE_SIZE[1]],
                                 transform=fig.transFigure, marker="o", markersize=3.2,
                                 color=SPIKE_COLORS[label], markeredgecolor="#333333",
                                 markeredgewidth=.25, linestyle="none"))


def _mesh(fig, page: RBCPage, x: tuple, row: int):
    data = page.filtration.t_bio_data
    spec = page.filtration.filtration_specification
    ax = _axes(fig, x[0], _row_bottom(row), x[1] - x[0], ROW_HEIGHT - ROW_LABEL_HEIGHT)
    return plot_curvature_mesh(ax, data.mesh.vertices, data.mesh.faces,
                               np.asarray(data.curvatures[spec.curvature_type]) * spec.scale_curvature,
                               VIEW, MESH_COLOR_RANGE)


def _mesh_colorbar(fig, mappable, x: tuple):
    bottom, height = MESH_COLORBAR
    left = (x[0] + x[1] - MESH_COLORBAR_WIDTH) / 2
    cb = fig.colorbar(mappable, cax=_axes(fig, left, bottom, MESH_COLORBAR_WIDTH, height),
                      orientation="horizontal")
    cb.set_ticks(np.linspace(*MESH_COLOR_RANGE, 3))
    cb.ax.tick_params(width=LINE_WIDTH, pad=1)
    cb.outline.set_linewidth(LINE_WIDTH)
    # Label below the tick labels, level with the x labels of (b) and (c).
    _text(fig, (x[0] + x[1]) / 2, PANEL_BOTTOM - XLABEL_OFFSET, r"$c = 300\kappa_1$",
          ha="center", va="top", fontsize=LABEL_FONTSIZE)
    return cb.ax


def _spike_panel(ax, summary: dict) -> None:
    levels = np.asarray(SPIKE_LEVELS)
    # Classes later in the shape order are drawn first, so echinocyte III lies on top;
    # every band lies below every line.
    for order, (label, stats) in enumerate(summary.items()):
        low, median, high = stats["values"]
        color = SPIKE_COLORS[label]
        ax.fill_between(levels, low, high, color=color, alpha=.25, linewidth=0, zorder=1 + .01 * -order)
        ax.plot(levels, median, color=color, linewidth=1.0, zorder=3 + .01 * -order,
                label=label[0].upper() + label[1:])
    top = max(float(stats["values"][1].max()) for stats in summary.values())
    ax.set(xlim=(levels[0], levels[-1]), ylim=(0, SPIKE_YLIM_FACTOR * top))
    ax.xaxis.set_major_locator(FixedLocator([3, 10, 20, 30]))
    ax.yaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 2.5, 5, 10]))
    ax.set(xlabel="Landscape level $k$", ylabel=r"$\Lambda(0,k)$")
    # Anchored at the top-right corner of the axes, above the echinocyte III band.
    ax.legend(loc="upper right", bbox_to_anchor=(1.03, 1.06), frameon=False, handlelength=.7,
              handletextpad=.3, borderaxespad=0, labelspacing=.1)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def _landscape_block(fig, pages: dict[str, RBCPage], half: str) -> dict:
    """Landscapes of ``LANDSCAPE_LEVELS[half]`` in ``LANDSCAPE_WINDOW``, one shared linear colour scale."""
    degree, levels = LANDSCAPE_LEVELS[half]
    x0 = LANDSCAPE_X[half]
    spec = feature_landscape_specification()
    (r0, r1), (c0, c1) = spec.distance_range, spec.curvature_range
    (wr0, wr1), (wc0, wc1) = LANDSCAPE_WINDOW[half]
    arrays = {label: page.landscapes[f"landscape_degree_{degree}"] for label, page in pages.items()}
    vmax = max(float(a[[k - 1 for k in levels]].max()) for a in arrays.values())
    norm = Normalize(0, vmax)
    # Fraction of each landscape's mass inside the window (natural c_j decreases with j).
    radii = r0 + (r1 - r0) * np.arange(spec.resolution[0]) / spec.resolution[0]
    curvatures = c1 - (c1 - c0) * np.arange(spec.resolution[1]) / spec.resolution[1]
    inside = ((radii >= wr0) & (radii <= wr1))[:, None] & ((curvatures >= wc0) & (curvatures <= wc1))[None, :]
    window_mass = {page.file_num: [float((arrays[label][k - 1] * inside).sum() / max(arrays[label][k - 1].sum(), 1e-12))
                                   for k in levels] for label, page in pages.items()}
    image = None
    for row, (label, page) in enumerate(pages.items()):
        bottom = PANEL_BOTTOM + (len(pages) - 1 - row) * (LANDSCAPE_HEIGHT + LANDSCAPE_GAP)
        for col, level in enumerate(levels):
            ax = _axes(fig, x0 + col * (LANDSCAPE_WIDTH + LANDSCAPE_GAP), bottom, LANDSCAPE_WIDTH, LANDSCAPE_HEIGHT)
            # Arrays are (distance, -c) with -c increasing, so natural c decreases upwards (as in the SI).
            image = ax.imshow(arrays[label][level - 1].T, origin="lower", extent=(r0, r1, c1, c0),
                              cmap="viridis", norm=norm, interpolation="nearest",
                              aspect="auto", rasterized=True)
            ax.set_facecolor(image.cmap(0.0))  # Beyond the feature box every landscape is zero.
            ax.set(xlim=(wr0, wr1), ylim=(wc1, wc0), xticks=LANDSCAPE_TICKS[half][0],
                   yticks=LANDSCAPE_TICKS[half][1])
            # Tick marks only on the outer edges of the block, where they are labelled.
            ax.tick_params(bottom=row == len(pages) - 1, left=col == 0,
                           labelbottom=row == len(pages) - 1, labelleft=col == 0)
            ax.text(.94, .93, rf"$\lambda^{{{degree}}}_{{{level}}}$", transform=ax.transAxes, ha="right", va="top",
                    color="white", fontsize=TICK_FONTSIZE)
            value = page.integrals[_integral_key(degree, level)]
            x, y, ha, va = INTEGRAL_POSITION
            ax.text(x, y, rf"$\Lambda = {int(np.floor(value))}$", transform=ax.transAxes, ha=ha, va=va,
                    color="white", fontsize=TICK_FONTSIZE)
            if row == 1 and col == 0:
                ax.set_ylabel("Curvature $c$")
                ax.yaxis.set_label_coords(-YLABEL_OFFSET["landscape"] / LANDSCAPE_WIDTH, .5)
    block_right = x0 + len(levels) * LANDSCAPE_WIDTH + (len(levels) - 1) * LANDSCAPE_GAP
    _text(fig, (x0 + block_right) / 2, PANEL_BOTTOM - XLABEL_OFFSET,
          "Radius $r$", ha="center", va="top", fontsize=LABEL_FONTSIZE)
    cb = fig.colorbar(image, cax=_axes(fig, block_right + .05, PANEL_BOTTOM, COLORBAR_WIDTH, PANEL_HEIGHT))
    # Ticks near mid-height are dropped so that the label, vertically centred beside the
    # bar, sits just past the tick marks.
    cb.set_ticks([t for t in MaxNLocator(3, integer=True).tick_values(0, vmax)
                  if 0 <= t <= vmax and abs(float(norm(t)) - .5) >= .1])
    cb.ax.tick_params(pad=1)
    cb.outline.set_linewidth(LINE_WIDTH)
    cb.ax.set_ylabel(rf"$\lambda^{degree}_k$", rotation=0, ha="left", va="center")
    cb.ax.yaxis.set_label_coords((COLORBAR_WIDTH + .035) / COLORBAR_WIDTH, .5)
    return {"homological_degree": degree, "levels": list(levels),
            "box": {"distance_range": [r0, r1], "curvature_range": [c0, c1], "resolution": list(spec.resolution)},
            "display_window_natural_r_c": [list(LANDSCAPE_WINDOW[half][0]), list(LANDSCAPE_WINDOW[half][1])],
            "window_mass_fraction": window_mass,
            "beyond_feature_box": "drawn as zero; no shown vertex exceeds natural c = 62.5",
            "colormap": "viridis", "color_limits": [0, vmax], "norm": "linear, shared by all six panels",
            "integral_annotation": f"floor of the CSV-matching '_all' integral Lambda({degree}, k)"}


def render_results(data: ResultsData, output_dir: str | Path = DS_PUBLICATION_FIGURES_DIR,
                   dpi: int = 600, knn_neighbors: int = KNN_NEIGHBORS) -> dict[str, Path]:
    """Export an exactly 7.0-inch-wide canvas; no tight crop changes its dimensions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {ext: output_dir / f"rbc-classification-results.{ext}" for ext in ("png", "pdf", "json", "npz")}
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": LABEL_FONTSIZE,
                         "axes.labelsize": LABEL_FONTSIZE, "xtick.labelsize": TICK_FONTSIZE,
                         "ytick.labelsize": TICK_FONTSIZE, "legend.fontsize": TICK_FONTSIZE,
                         "axes.linewidth": LINE_WIDTH, "xtick.major.width": LINE_WIDTH,
                         "ytick.major.width": LINE_WIDTH,
                         "xtick.major.pad": 1, "ytick.major.pad": 1, "xtick.major.size": 2,
                         "ytick.major.size": 2, "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        fig = plt.figure(figsize=FIGURE_SIZE)
        renderer = fig.canvas.get_renderer()
        panel_top = PANEL_BOTTOM + PANEL_HEIGHT

        def left_edge(artists: list) -> float:
            return min(a.get_tightbbox(renderer).x0 for a in artists) / fig.dpi

        def half_header(left_artists: list, right: float, half: str) -> None:
            """Letter and centred header over one half, above a rule spanning its drawn content."""
            left, y = left_edge(left_artists), panel_top + RULE_OFFSET
            fig.add_artist(Line2D([left / FIGURE_SIZE[0], right / FIGURE_SIZE[0]], [y / FIGURE_SIZE[1]] * 2,
                                  transform=fig.transFigure, color="0.35", linewidth=LINE_WIDTH))
            letter, header = HALF_HEADERS[half]
            _text(fig, left, y + HEADER_OFFSET, f"({letter})", ha="left", va="baseline",
                  fontsize=HEADER_FONTSIZE, fontweight="bold")
            _text(fig, (left + right) / 2, y + HEADER_OFFSET, header, ha="center",
                  va="baseline", fontsize=HEADER_FONTSIZE)

        def mesh_column(pages: dict[str, RBCPage], half: str) -> list:
            """Mesh rows with centred class labels and the shared colourbar; returns left-edge artists."""
            artists, mappable = [], None
            for row, (label, page) in enumerate(pages.items()):
                artists.append(_row_label(fig, MESH_X[half], row, label))
                mappable = _mesh(fig, page, MESH_X[half], row)
            return artists + [_mesh_colorbar(fig, mappable, MESH_X[half])]

        spike_left = mesh_column(data.spike_pages, "spikes")
        spike_landscapes = _landscape_block(fig, data.spike_pages, "spikes")
        spike_ax = _axes(fig, SPIKE_X[0], PANEL_BOTTOM, SPIKE_X[1] - SPIKE_X[0], PANEL_HEIGHT)
        _spike_panel(spike_ax, data.spike_summary)
        loop_left = mesh_column(data.loop_pages, "loops")
        loop_landscapes = _landscape_block(fig, data.loop_pages, "loops")
        plane_ax = _axes(fig, PLANE_X[0], PANEL_BOTTOM, PLANE_X[1] - PLANE_X[0], PANEL_HEIGHT)
        plane_display = _feature_panel(plane_ax, data.features, knn_neighbors=knn_neighbors,
                                       star_size=STAR_SIZE)
        # Legend entries in the row order of (c); the shared panel orders them otherwise.
        old_legend = plane_ax.get_legend()
        entries = {t.get_text().lower(): (h, t.get_text())
                   for t, h in zip(old_legend.get_texts(), old_legend.legend_handles)}
        plane_ax.legend(*zip(*(entries[label] for label in LOOP_CELLS)),
                        loc="upper right", ncol=1, fontsize=TICK_FONTSIZE, frameon=True, framealpha=.85,
                        facecolor="white", edgecolor="none", handlelength=.6, handletextpad=.3,
                        borderpad=.25, labelspacing=.12, borderaxespad=.2, markerscale=1.2)
        for ax, key, width in ((spike_ax, "spike", SPIKE_X[1] - SPIKE_X[0]),
                               (plane_ax, "plane", PLANE_X[1] - PLANE_X[0])):
            # Fixed inch offsets align labels regardless of tick-label widths.
            ax.xaxis.set_label_coords(.5, -XLABEL_OFFSET / PANEL_HEIGHT)
            ax.yaxis.set_label_coords(-YLABEL_OFFSET[key] / width, .5)

        half_header(spike_left, max(spike_ax.get_tightbbox(renderer).x1 / fig.dpi, SPIKE_X[1]), "spikes")
        half_header(loop_left, PLANE_X[1], "loops")

        data.metadata["display"] = {
            "figure_inches": FIGURE_SIZE, "dpi": dpi, "bbox_inches": None, "view": VIEW,
            "mesh_colormap": "inferno_r", "mesh_color_limits": MESH_COLOR_RANGE,
            "font_sizes_points": [HEADER_FONTSIZE, LABEL_FONTSIZE, TICK_FONTSIZE],
            "half_headers": HALF_HEADERS,
            "caption_parts": "each half: left meshes, middle landscapes, right plot",
            "layout": "each half reads mesh - landscapes - plot",
            "column_alignment": "row labels, colourbars and their labels centred on the mesh column",
            "spike_colors": SPIKE_COLORS, "spike_band_alpha": .25,
            "feature_plane": plane_display,
            "landscapes": {"spikes": spike_landscapes, "loops": loop_landscapes},
            "marked_cells": [{"class": cls, "sample": num} for cls, num in LOOP_CELLS.values()],
        }
        fig.savefig(paths["png"], dpi=dpi, bbox_inches=None)
        fig.savefig(paths["pdf"], dpi=dpi, bbox_inches=None)
        plt.close(fig)
    data.metadata["spike_curves"]["summary"] = {
        label: {"cells": s["cells"], **{f"q{q:g}": s["values"][i].tolist() for i, q in enumerate(s["quantiles"])}}
        for label, s in data.spike_summary.items()}
    np.savez_compressed(
        paths["npz"], spike_levels=np.asarray(SPIKE_LEVELS),
        **{f"spike_quantiles_{label.replace(' ', '_')}": s["values"] for label, s in data.spike_summary.items()},
        **{f"landscapes_degree-{degree}_{p.file_num}":
           p.landscapes[f"landscape_degree_{degree}"][[k - 1 for k in levels]]
           for half, pages in (("spikes", data.spike_pages), ("loops", data.loop_pages))
           for degree, levels in [LANDSCAPE_LEVELS[half]] for p in pages.values()},
    )
    paths["json"].write_text(json.dumps(data.metadata, indent=2) + "\n")
    return paths


def generate_classification_results(
    rbc_feature_csv: str | Path = RBC_FEATURE_CSV, output_dir: str | Path = DS_PUBLICATION_FIGURES_DIR,
    dpi: int = 600, knn_neighbors: int = KNN_NEIGHBORS,
) -> dict[str, Path]:
    return render_results(prepare_results(rbc_feature_csv), output_dir, dpi, knn_neighbors)


def main() -> None:
    csv_path = os.environ.get("RBC_FEATURE_CSV") or RBC_FEATURE_CSV
    for kind, path in generate_classification_results(csv_path).items():
        print(f"{kind}: {path}")


if __name__ == "__main__":
    main()
