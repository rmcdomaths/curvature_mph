"""SI pages: one geodesic k1-superlevel bifiltration page per RBC class.

Run ``python -m figures.rbc.bifiltration_si`` from the repository root. Each page
shows the curvature-coloured input mesh, the 3 x 3 degree-0/1/2 persistence
landscapes (levels 1-3) on the RBC feature box, and a shared grid of
bifiltration slices. Each page is a half-page figure, so two fit on one SI page. Grades, quantization, colour limits and the curvature
scaling are identical for every class; only the camera follows each cell's shape.
The quantized bifiltration and landscapes are cached under ``RBC_SI_CACHE_ROOT``
because multiparameter persistence in degrees 0-2 takes several minutes per cell.
"""

from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib.metadata import version
import json
import pickle
from pathlib import Path

import os
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import Normalize
import numpy as np

from constants.rbc.paths import RBC_DATA_DIR
from constants.ds.paths import DS_PUBLICATION_FIGURES_DIR, REPOSITORY_ROOT
from constants.specifications import (
    PresetFiltrationSpecifications, PresetVectorizationSpecifications, Routine,
    TLandscapeSpecification, TMPHSpecification, compute_basic_integrals,
)
from figures.bifiltration_panels import (
    BIFILTRATION_COLOR, BIFILTRATION_STYLE, plot_curvature_mesh, plot_slice_grid,
)
from preprocess.bio_data import TRBC
from tda.filtrations import TFiltration
from tda.mph import TMPH
from tda.vectorizations import TVectorize


# Scientific settings: identical to the RBC feature table (scripts/rbc/compute_mph.py).
CURVATURE_TYPE = "k1"
CURVATURE_FILTRATION = "superlevel"
DISTANCE_FILTRATION = "geodesic"
PRINCIPAL_RADIUS = 8
CLIP_PERCENTILES = 3
# Floor quantization of (r, -c), anchored at zero, as in the feature table.
RADIUS_BIN = 0.5
CURVATURE_BIN = 0.5
DEGREES = (0, 1, 2)
LEVELS = 3  # Landscape levels shown per degree; levels do not depend on how many are requested.

# One representative tracked mesh per class, the example cells of the main-text results
# figure (``figures.rbc.classification_results``) where it shows the class.
RBC_SI_CELLS = {
    "-1.00_spherocyte": "000044",
    "-0.67_stomatocyte_II": "000030",
    "-0.33_stomatocyte_I": "000001",
    "0.00_discocyte": "000194",
    "0.33_echinocyte_I": "000336",
    "0.67_echinocyte_II": "000408",
    "1.00_echinocyte_III": "000567",
}
CELL_SELECTION_RULE = (
    "Echinocytes: the main-text examples, closest to the class median spike curve "
    "Lambda(0, k), k = 3-35, in relative L1 distance (single-component meshes only). "
    "Discocyte: closest to the class median of per-class standardised log10(Lambda(1,1), "
    "Lambda(1,2)). Stomatocytes and spherocyte: the earlier examples chosen by that rule "
    "before further tracked cells were added; not necessarily the closest now.")
# Feature tables per curvature type; k1 is the main-text setting, mean an SI comparison.
RBC_FEATURE_CSVS = {curvature: REPOSITORY_ROOT / "figures" / f"features_distance-geodesic-1_curvature-{curvature}-superlevel-300.csv"
                    for curvature in ("k1", "mean")}
RBC_FEATURE_CSV = RBC_FEATURE_CSVS[CURVATURE_TYPE]
RBC_SI_CACHE_ROOT = REPOSITORY_ROOT / "outputs" / "rbc" / "si_bifiltrations"
COMPUTE = Routine(True, False, False, False)

# Display grades, identical for every class. Natural c = 300 k1, bottom to top.
SLICE_RADII = (0, 4, 8, 15, 25, 40)
SLICE_CURVATURES = (55, 35, 18, 5)
VIEW = (30.0, -60.0, 0.0)  # Shared camera of the main-text RBC panel; display only.
MESH_COLOR_RANGE = (0.0, 50.0)  # Display only; colours saturate outside.
# Shared landscape colour scale for all panels and classes. Degree-0 and degree-2
# level-1 landscapes (heights ~70-100) saturate so that the remaining landscapes
# (heights mostly 0.5-13) stay visible. Linear colour scale.
LANDSCAPE_VMAX = 10.0
# Displayed part of the feature box, natural ((r0, r1), (c0, c1)); display only. The integral
# labels are the feature-table '_all' values, i.e. sums over the full feature box.
LANDSCAPE_DISPLAY_WINDOW = ((0.0, 50.0), (0.0, 50.0))
SLICE_STYLE = BIFILTRATION_STYLE

# Half-page layout in inches (7.0-inch width): mesh and landscapes on the left, slices on the right.
FIGURE_SIZE = (7.0, 3.7)
LABEL_FONTSIZE, TICK_FONTSIZE = 7.0, 6.0
INTEGRAL_FONTSIZE = 5.5  # fits the widest label, e.g. 2.6 x 10^5, in a 0.5-inch panel
TITLE_Y = 3.58  # baseline of the (a) and (b) titles
GRID_RECT = (2.90, .34, 4.02, 3.08)  # left, bottom, width, height
SLICE_XLABEL_OFFSET = .13  # radius-label offset below the grid, shared with the landscapes
LANDSCAPE_SIZE = .50
LANDSCAPE_GAP = .05
LANDSCAPE_LEFT = .42
LANDSCAPE_BOTTOM = GRID_RECT[1]  # tick labels level with the slice grid's
COLORBAR_X = 2.20  # shared by the mesh and landscape colour bars
COLORBAR_WIDTH = .05
COLORBAR_LABEL_X = 4.2  # both colour-bar labels, in colour-bar axes widths
MESH_RECT = (.02, 2.46, 2.12, 1.02)
MESH_COLORBAR_RECT = (COLORBAR_X, 2.54, COLORBAR_WIDTH, .86)


@dataclass
class RBCPage:
    """One cell; landscape arrays are (level, distance, internal curvature = -c)."""

    cell_class: str
    file_num: str
    filtration: TFiltration
    landscapes: dict[str, np.ndarray]
    integrals: dict[str, float]
    csv_integrals: dict[str, float]
    metadata: dict


def filtration_specification(curvature_type: str = CURVATURE_TYPE):
    """RBC geodesic superlevel preset; its default scaling is c = 300 x curvature (k1 or mean)."""
    return PresetFiltrationSpecifications(DISTANCE_FILTRATION, curvature_type, CURVATURE_FILTRATION).get("RBC")


def feature_landscape_specification(curvature_type: str = CURVATURE_TYPE) -> TLandscapeSpecification:
    """Feature box and grid of the shared RBC preset, restricted to ``LEVELS`` levels."""
    preset = PresetVectorizationSpecifications("landscapes").get(
        curvature_type, DISTANCE_FILTRATION, data_type="RBC")
    return TLandscapeSpecification(list(DEGREES), [LEVELS] * len(DEGREES), preset.distance_range,
                                   preset.curvature_range, preset.resolution)


def _input_record(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest()}


def _settings(mesh: dict, curvature_type: str = CURVATURE_TYPE) -> dict:
    """Everything the cached arrays depend on; a mismatch forces recomputation."""
    return {"mesh_sha256": mesh["sha256"], "principal_radius": PRINCIPAL_RADIUS,
            "clip_percentiles": CLIP_PERCENTILES, "filtration": vars(filtration_specification(curvature_type)),
            "quantization": {"method": "floor", "coordinate_order": ["r", "-c"],
                             "bin_widths": [RADIUS_BIN, CURVATURE_BIN], "origins": [0, 0]},
            "vectorization": vars(feature_landscape_specification(curvature_type))}


def _feature_csv_integrals(file_num: str, curvature_type: str = CURVATURE_TYPE) -> dict[str, float]:
    path = RBC_FEATURE_CSVS[curvature_type]
    prefix = f"mph_{filtration_specification(curvature_type).name()}_"
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            if f"{int(row['filenum']):06d}" == file_num:
                return {key: float(row[prefix + key]) for key in _integral_keys()}
    raise ValueError(f"{file_num} is missing from {path}.")


def _integral_keys() -> list[str]:
    return [f"integral_degree-{d}_lambda-{level}_all" for d in DEGREES for level in range(LEVELS)]


def prepare_cell(cell_class: str, file_num: str, cache_root: Path = RBC_SI_CACHE_ROOT,
                 curvature_type: str = CURVATURE_TYPE) -> RBCPage:
    """Quantized bifiltration and feature-box landscapes of one cell, cached on disk."""
    data = TRBC(file_num, RBC_DATA_DIR / cell_class, None,
                principal_radius=PRINCIPAL_RADIUS, clip_curvature_percentiles=CLIP_PERCENTILES)
    mesh = _input_record(data.obj_file)
    settings = _settings(mesh, curvature_type)
    spec = filtration_specification(curvature_type)
    cache_dir = Path(cache_root) / cell_class / spec.name()
    paths = {"settings": cache_dir / f"{file_num}_settings.json",
             "bifiltration": cache_dir / f"{file_num}_quantized_bifiltration.pkl",
             "landscapes": cache_dir / f"{file_num}_landscapes.npz"}
    cached = (all(path.is_file() for path in paths.values())
              and json.loads(paths["settings"].read_text()) == json.loads(json.dumps(settings)))
    filtration = TFiltration(data, spec, generate_filtration=False)
    if cached:
        with paths["bifiltration"].open("rb") as stream:
            filtration.filtration = pickle.load(stream)
        with np.load(paths["landscapes"]) as stored:
            landscapes = {key: stored[key] for key in stored.files}
    else:
        print(f"Computing {cell_class} {file_num}: degrees {DEGREES} (several minutes)", flush=True)
        # Legacy quantize argument names are swapped relative to stored (r, -c).
        filtration.filtration = filtration.generate().quantize(c_bin_size=RADIUS_BIN, r_bin_size=CURVATURE_BIN)
        mph = TMPH(filtration, TMPHSpecification(list(DEGREES), quantize=False), COMPUTE)
        landscapes = TVectorize(mph, feature_landscape_specification(curvature_type), COMPUTE).computed
        cache_dir.mkdir(parents=True, exist_ok=True)
        with paths["bifiltration"].open("wb") as stream:
            pickle.dump(filtration.filtration, stream)
        np.savez_compressed(paths["landscapes"], **landscapes)
        paths["settings"].write_text(json.dumps(settings, indent=2) + "\n")
    for degree in DEGREES:
        levels = landscapes[f"landscape_degree_{degree}"]
        if levels.shape[0] != LEVELS or np.any(np.diff(levels, axis=0) > 1e-5):
            raise ValueError(f"{file_num}: degree-{degree} landscape levels are missing or unordered.")
    integrals = compute_basic_integrals(landscapes, feature_landscape_specification(curvature_type))
    metadata = {"class": cell_class, "sample": file_num, "mesh": mesh, "settings": settings,
                "cache": {key: str(path) for key, path in paths.items()}, "loaded_from_cache": cached}
    return RBCPage(cell_class, file_num, filtration, landscapes,
                   {key: integrals[key] for key in _integral_keys()},
                   _feature_csv_integrals(file_num, curvature_type), metadata)


def _class_label(cell_class: str) -> str:
    name = cell_class.split("_", 1)[1].replace("_", " ")
    return name[0].upper() + name[1:]


def _check_feature_integrals(page: RBCPage) -> bool:
    """Recomputed integrals must reproduce the feature CSV; a mismatch is recorded and warned."""
    keys = list(page.integrals)
    matches = bool(np.allclose([page.integrals[k] for k in keys], [page.csv_integrals[k] for k in keys],
                               rtol=1e-3, atol=.5))
    if not matches:
        warnings.warn(f"{page.file_num}: recomputed landscape integrals differ from {RBC_FEATURE_CSV.name}.",
                      stacklevel=2)
    return matches


def _integral_label(value: float) -> str:
    """Display-only: floor below 10^4, two significant digits in powers of ten above."""
    if value < 1e4:
        return rf"$\Lambda\!=\!{int(np.floor(value))}$"
    mantissa, exponent = f"{value:.1e}".split("e")
    # Negative spaces keep the label inside a 0.5-inch panel.
    return rf"$\Lambda\!=\!{mantissa}\!\times\!10^{{{int(exponent)}}}$"


def _landscape_panels(fig, page: RBCPage) -> dict:
    """3 x 3 landscapes (rows: degree p; columns: level k), cropped to the display window.

    Each panel is labelled with the floor of its integral over the full feature box.
    """
    spec = feature_landscape_specification()
    (r0, r1), (c0, c1) = spec.distance_range, spec.curvature_range
    (wr0, wr1), (wc0, wc1) = LANDSCAPE_DISPLAY_WINDOW
    size = np.asarray(FIGURE_SIZE)
    norm = Normalize(vmin=0, vmax=LANDSCAPE_VMAX, clip=True)
    stroke = [patheffects.withStroke(linewidth=.8, foreground="#202020")]
    block_height = 3 * LANDSCAPE_SIZE + 2 * LANDSCAPE_GAP
    top = LANDSCAPE_BOTTOM + block_height
    image = None
    for row, degree in enumerate(DEGREES):
        bottom = LANDSCAPE_BOTTOM + (len(DEGREES) - 1 - row) * (LANDSCAPE_SIZE + LANDSCAPE_GAP)
        for level in range(LEVELS):
            left = LANDSCAPE_LEFT + level * (LANDSCAPE_SIZE + LANDSCAPE_GAP)
            ax = fig.add_axes((left / size[0], bottom / size[1], LANDSCAPE_SIZE / size[0], LANDSCAPE_SIZE / size[1]))
            # Arrays are (distance, -c) with -c increasing, so natural c decreases upwards.
            image = ax.imshow(page.landscapes[f"landscape_degree_{degree}"][level].T, origin="lower",
                              extent=(r0, r1, c1, c0), cmap="viridis", norm=norm,
                              interpolation="nearest", aspect="auto", rasterized=True)
            ax.set(xlim=(wr0, wr1), ylim=(wc1, wc0), xticks=[0, 20, 40], yticks=[0, 20, 40])
            ax.tick_params(length=1.5, pad=1, labelsize=TICK_FONTSIZE,
                           labelbottom=row == len(DEGREES) - 1, labelleft=level == 0)
            for spine in ax.spines.values():
                spine.set_linewidth(.5)
            value = page.integrals[f"integral_degree-{degree}_lambda-{level}_all"]
            # Display-only rounding; full precision is kept in the JSON.
            ax.text(.97, .94, _integral_label(value), transform=ax.transAxes, ha="right", va="top",
                    color="white", fontsize=INTEGRAL_FONTSIZE, path_effects=stroke)
            if row == 0:
                fig.text((left + LANDSCAPE_SIZE / 2) / size[0], (top + .04) / size[1], f"$k={level + 1}$",
                         ha="center", va="bottom", fontsize=TICK_FONTSIZE)
            if level == LEVELS - 1:
                fig.text((left + LANDSCAPE_SIZE + .04) / size[0], (bottom + LANDSCAPE_SIZE / 2) / size[1],
                         f"$p={degree}$", rotation=270, ha="left", va="center", fontsize=TICK_FONTSIZE)
            if row == len(DEGREES) - 1 and level == 1:
                # Same baseline as the slice-grid radius label.
                fig.text((left + LANDSCAPE_SIZE / 2) / size[0], (GRID_RECT[1] - SLICE_XLABEL_OFFSET) / size[1],
                         "Radius $r$", ha="center", va="top", fontsize=LABEL_FONTSIZE)
            if row == 1 and level == 0:
                ax.set_ylabel("Curvature $c$", fontsize=LABEL_FONTSIZE, labelpad=1)
    cax = fig.add_axes((COLORBAR_X / size[0], LANDSCAPE_BOTTOM / size[1],
                        COLORBAR_WIDTH / size[0], block_height / size[1]))
    cb = fig.colorbar(image, cax=cax)
    ticks = [0, LANDSCAPE_VMAX / 2, LANDSCAPE_VMAX]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{t:g}" for t in ticks[:-1]] + [rf"$\geq${LANDSCAPE_VMAX:g}"])
    cb.ax.tick_params(length=1.5, pad=1, labelsize=TICK_FONTSIZE)
    cb.outline.set_linewidth(.5)
    cb.set_label(r"Landscape value $\lambda^p_k$", fontsize=TICK_FONTSIZE, rotation=270, va="bottom")
    cb.ax.yaxis.set_label_coords(COLORBAR_LABEL_X, .5)
    return {"box": {"distance_range": [r0, r1], "curvature_range": [c0, c1], "resolution": list(spec.resolution)},
            "display_window": {"distance_range": [wr0, wr1], "curvature_range": [wc0, wc1]},
            "colormap": "viridis", "norm": "linear",
            "color_limits": [0, LANDSCAPE_VMAX], "colorbar_ticks": ticks,
            "saturation": "values above vmax are drawn at vmax; arrays are unchanged",
            "integral_annotation": "Lambda = compute_basic_integrals '_all' over the full feature box, not only "
                                   "the displayed window; floored below 1e4, else two significant digits",
            "markers": None}


def render_page(page: RBCPage, output_dir: str | Path = DS_PUBLICATION_FIGURES_DIR, dpi: int = 600) -> dict[str, Path]:
    """Export one exactly 7.0 x 3.7-inch half page; no tight crop changes its dimensions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # Class name without its SDE value: dots in filenames trouble LaTeX graphicx.
    stem = f"si-rbc-bifiltration-{page.cell_class.split('_', 1)[1]}-{page.file_num}"
    paths = {ext: output_dir / f"{stem}.{ext}" for ext in ("png", "pdf", "json")}
    size = np.asarray(FIGURE_SIZE)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": LABEL_FONTSIZE,
                         "axes.linewidth": .5, "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        fig = plt.figure(figsize=FIGURE_SIZE)

        def title(x: float, y: float, letter: str, label: str) -> None:
            fig.text(x / size[0], y / size[1], rf"$\bf{{({letter})}}$ {label}", ha="left", va="baseline",
                     fontsize=LABEL_FONTSIZE)

        mesh_ax = fig.add_axes(tuple(np.divide(MESH_RECT, np.tile(size, 2))))
        data = page.filtration.t_bio_data
        spec = page.filtration.filtration_specification
        mappable = plot_curvature_mesh(mesh_ax, data.mesh.vertices, data.mesh.faces,
                                       np.asarray(data.curvatures[spec.curvature_type]) * spec.scale_curvature,
                                       VIEW, MESH_COLOR_RANGE)
        cb = fig.colorbar(mappable, cax=fig.add_axes(tuple(np.divide(MESH_COLORBAR_RECT, np.tile(size, 2)))),
                          orientation="vertical")
        cb.set_ticks(np.linspace(*MESH_COLOR_RANGE, 3))
        cb.ax.tick_params(length=1.5, pad=1, labelsize=TICK_FONTSIZE)
        cb.outline.set_linewidth(.5)
        cb.set_label(rf"$c = {spec.scale_curvature:g}\kappa_1$", fontsize=TICK_FONTSIZE, rotation=270,
                     va="bottom")
        cb.ax.yaxis.set_label_coords(COLORBAR_LABEL_X, .5)
        title(.02, TITLE_Y, "a", f"{_class_label(page.cell_class)} (cell {page.file_num})")
        title(.02, LANDSCAPE_BOTTOM + 3 * LANDSCAPE_SIZE + 2 * LANDSCAPE_GAP + .20, "c",
              r"Landscapes $\lambda^p_k$ and integrals $\Lambda(p,k)$")
        landscape_display = _landscape_panels(fig, page)
        # Left-aligned with the curvature arrow of the slice grid.
        title(GRID_RECT[0] - .015, TITLE_Y, "b", r"Geodesic bifiltration slices $G_{r,c}$")
        records, _ = plot_slice_grid(
            fig, page.filtration.filtration, rect=GRID_RECT, radii=SLICE_RADII, curvatures=SLICE_CURVATURES,
            view=VIEW, style=SLICE_STYLE, tick_fontsize=TICK_FONTSIZE, label_fontsize=LABEL_FONTSIZE,
            xlabel_offset=SLICE_XLABEL_OFFSET, ylabel_offset=.17,
        )
        fig.savefig(paths["png"], dpi=dpi, bbox_inches=None)
        fig.savefig(paths["pdf"], dpi=dpi, bbox_inches=None)
        plt.close(fig)
    metadata = {
        "figure": "rbc_bifiltration_si", "recipe_source": _input_record(Path(__file__)),
        "renderer_source": _input_record(REPOSITORY_ROOT / "figures" / "bifiltration_panels.py"),
        **page.metadata, "cell_selection_rule": CELL_SELECTION_RULE,
        "feature_csv": _input_record(RBC_FEATURE_CSV),
        "array_coordinate_order": ["distance", "internal curvature (-c)"],
        "geodesic_definition": "Mesh-edge shortest paths weighted by Euclidean edge lengths.",
        "homological_degrees": list(DEGREES), "landscape_levels": list(range(1, LEVELS + 1)),
        "level_naming": "lambda_k with k = csv lambda index + 1",
        "module_approximation": "multipers default module approximation",
        "integrals": page.integrals, "csv_integrals": page.csv_integrals,
        "integrals_match_csv": _check_feature_integrals(page),
        "slices": {"radii": SLICE_RADII, "curvatures_bottom_to_top": SLICE_CURVATURES,
                   "bifiltration": "the quantized bifiltration used for the landscapes",
                   "membership": "r inclusive; natural c >= threshold", "records": records},
        "display": {"figure_inches": FIGURE_SIZE, "dpi": dpi, "bbox_inches": None, "view": VIEW,
                    "mesh_colormap": "inferno_r", "mesh_color_limits": MESH_COLOR_RANGE,
                    "landscapes": landscape_display, "bifiltration_face_color": BIFILTRATION_COLOR,
                    "bifiltration_style": asdict(SLICE_STYLE), "smooth_lighting": True,
                    "font_sizes_points": [LABEL_FONTSIZE, TICK_FONTSIZE]},
        "versions": {name: version(name) for name in ("numpy", "matplotlib", "multipers", "libigl", "scipy", "trimesh")},
    }
    paths["json"].write_text(json.dumps(metadata, indent=2) + "\n")
    return paths


def generate_rbc_bifiltration_si(
    cells: dict[str, str] | None = None, output_dir: str | Path = DS_PUBLICATION_FIGURES_DIR, dpi: int = 600,
) -> list[dict[str, Path]]:
    """Render one page per class; ``cells`` maps class directory to file number."""
    return [render_page(prepare_cell(cell_class, file_num), output_dir, dpi)
            for cell_class, file_num in (cells or RBC_SI_CELLS).items()]


def main() -> None:
    # Optional comma-separated class subset for drafts, e.g. RBC_SI_CLASSES=0.00_discocyte.
    selected = os.environ.get("RBC_SI_CLASSES")
    cells = {c: RBC_SI_CELLS[c] for c in selected.split(",")} if selected else None
    for paths in generate_rbc_bifiltration_si(cells):
        print(paths["png"])


if __name__ == "__main__":
    main()
