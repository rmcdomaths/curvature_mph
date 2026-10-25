"""SI pages: one geodesic Gaussian-product bifiltration page per selected dendrite.

Run ``python -m figures.ds.bifiltration_si`` from the repository root with
DENDRITIC_SPINE_DATA_DIR set. Each page shows the curvature-coloured mesh, the
degree-0 Hilbert matrix with the paper ROI, and a grid of bifiltration slices
whose grades are shared by every dendrite. Curvature grades are cohort-pooled
percentiles, so their natural values are also shared. Every slice's
connected-component count is checked against the saved degree-0 minimal
presentation. Counts are Hilbert counts, not human annotation counts.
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
from matplotlib.patches import Rectangle
import multipers as mp
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from constants.ds.hilbert_count_config import PAPER_HILBERT_COUNT_CONFIGURATION
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR, DS_MINIMAL_PRESENTATIONS_ROOT, DS_PUBLICATION_FIGURES_DIR, REPOSITORY_ROOT,
)
from constants.specifications import PresetFiltrationSpecifications, Routine, TMPHSpecification
from figures.bifiltration_panels import (
    BIFILTRATION_COLOR, BIFILTRATION_STYLE, horizontal_view, plot_curvature_mesh, plot_slice_grid,
)
from preprocess.bio_data import TDS
from scripts.ds.curvature_range_from_saved_percentiles import curvature_range_from_saved_percentiles
from scripts.ds.hilbert_matrix_from_saved_minpres import hilbert_matrix_from_saved_minpres
from scripts.ds.precompute_minimal_presentations import minimal_presentation_directory
from tda.bifiltration_slices import bifiltration_masks
from tda.filtrations import TFiltration
from tda.mph import TMPH


DENDRITES = ("d011", "d009", "d014")
# Display grades shared by every dendrite. Radii in mesh-coordinate units; the
# curvature grades are cohort-pooled percentiles of c = k1 k2 (bottom to top).
# Both include the ROI bounds of the paper configuration and points outside it.
SLICE_RADII = (0.0, 0.1, 0.32, 0.5, 0.69, 0.9)
SLICE_CURVATURE_PERCENTILES = (99.0, 98.0, 94.0, 90.0, 85.0, 80.0)
HILBERT_DISTANCE_RANGE = (0.0, 1.0)
HILBERT_CURVATURE_RANGE = (0.0, 85.0)  # natural c; decreases upwards
HILBERT_RESOLUTION = (160, 160)
HILBERT_DISPLAY_MAX = 30  # Colour saturation only; matrix counts stay unchanged.
MESH_COLOR_RANGE = (-5.0, 65.0)  # Display only; matches the main-text dendrite panel.

FIGURE_SIZE = (7.0, 8.0)
HEADER_FONTSIZE, LABEL_FONTSIZE, TICK_FONTSIZE = 8.0, 7.0, 6.0
TITLE_OFFSET = .07
GRID_RECT = (.62, .42, 6.30, 4.50)  # left, bottom, width, height in inches
MESH_RECT = (.15, 5.75, 3.55, 1.65)
MESH_COLORBAR_RECT = (.85, 5.52, 2.15, .045)
HILBERT_RECT = (4.45, 5.55, 1.80, 1.85)
HILBERT_COLORBAR_X = 6.33
COLORBAR_WIDTH = .05
ROI_COLOR = "#d55e00"


@dataclass
class DendritePage:
    """Hilbert matrix axes are (distance, internal curvature = -c)."""

    file_num: str
    filtration: TFiltration
    curvatures: tuple[float, ...]
    roi_curvature_range: tuple[float, float]
    hilbert: np.ndarray
    component_counts: np.ndarray  # (curvature row, radius column)
    human_spine_counts: list[int]
    view: tuple[float, float, float]
    metadata: dict


def _input_record(path: Path) -> dict:
    return {"path": str(path.resolve()), "sha256": sha256(path.read_bytes()).hexdigest()}


def _component_count(bifiltration, masks: tuple[np.ndarray, ...]) -> int:
    vertices, edges, _ = masks
    selected = bifiltration.E[edges]
    graph = coo_matrix((np.ones(len(selected)), (selected[:, 0], selected[:, 1])),
                       shape=(len(vertices), len(vertices))).tocsr()
    return int(connected_components(graph[vertices][:, vertices], directed=False, return_labels=False))


def prepare_dendrite(data_dir: str | Path, file_num: str) -> DendritePage:
    """Bifiltration, context Hilbert matrix, and verified slice component counts."""
    config = PAPER_HILBERT_COUNT_CONFIGURATION
    if (config.distance_filtration, config.curvature_filtration) != ("geodesic", "superlevel"):
        raise ValueError("This recipe requires a geodesic superlevel configuration.")
    print(f"Computing {file_num} bifiltration and saved Hilbert counts", flush=True)
    directory = minimal_presentation_directory(
        DS_MINIMAL_PRESENTATIONS_ROOT, config.distance_filtration, config.curvature_type,
        config.curvature_filtration, config.mesh_type, config.principal_radius,
    )
    data = TDS(file_num, Path(data_dir), directory, mesh_type=config.mesh_type,
               principal_radius=config.principal_radius, load_spine_counts=True,
               exclude_flagged_spine_annotations=config.exclude_flagged_spine_annotations)
    spec = PresetFiltrationSpecifications(
        config.distance_filtration, config.curvature_type, config.curvature_filtration).get("DS")
    filtration = TFiltration(data, spec)

    def percentile_values(percentiles: tuple[float, ...]) -> tuple[tuple[float, ...], Path]:
        values, path = curvature_range_from_saved_percentiles(
            config.mesh_type, config.principal_radius, config.curvature_type, percentiles,
            DS_CURVATURE_PERCENTILES_DIR)
        return tuple(float(v) for v in values), path

    curvatures, percentile_path = percentile_values(SLICE_CURVATURE_PERCENTILES)
    roi_curvature_range, _ = percentile_values((config.lower_percentile, config.upper_percentile))
    if not all(c in curvatures for c in roi_curvature_range) or not all(
            r in SLICE_RADII for r in config.distance_range()):
        raise ValueError("The slice grades must contain the configured ROI bounds.")
    if max(curvatures) >= HILBERT_CURVATURE_RANGE[1] or max(SLICE_RADII) >= HILBERT_DISTANCE_RANGE[1]:
        raise ValueError("The Hilbert display range must enclose every slice grade.")
    hilbert = hilbert_matrix_from_saved_minpres(
        data, config.distance_filtration, config.curvature_type, config.curvature_filtration,
        HILBERT_DISTANCE_RANGE, HILBERT_CURVATURE_RANGE, HILBERT_RESOLUTION,
    )
    saved = TMPH(filtration, TMPHSpecification([0], compute_targets="minpres"), Routine(False, False, True, False))
    exact = np.asarray(mp.point_measure.integrate_measure(
        *saved.get_signed_measure(0, "hilbert", "exact"),
        filtration_grid=[np.asarray(SLICE_RADII), -np.asarray(curvatures)],
    ))  # (radius, curvature)
    counts = np.zeros((len(curvatures), len(SLICE_RADII)), dtype=int)
    for row, curvature in enumerate(curvatures):
        for col, radius in enumerate(SLICE_RADII):
            counts[row, col] = _component_count(
                filtration.filtration, bifiltration_masks(filtration.filtration, -curvature, radius))
            if counts[row, col] != exact[col, row]:
                raise ValueError(f"{file_num} slice {(radius, curvature)}: {counts[row, col]} components "
                                 f"!= saved H0 {exact[col, row]}.")
    view = horizontal_view(np.asarray(data.mesh.vertices))
    metadata = {
        "sample": file_num, "mesh": _input_record(data.obj_file),
        "configuration": asdict(config), "homological_degree": 0,
        "minimal_presentation": _input_record(directory / f"{file_num}_minpres.pkl"),
        "percentile_table": _input_record(percentile_path),
        "human_spine_counts": [int(c) for c in data.spine_counts],
        "human_annotation_files": [_input_record(Path(data_dir) / f"spine_head_analysis.trial_{t}.csv")
                                   for t in (1, 2, 3, 4)],
    }
    return DendritePage(file_num, filtration, curvatures, roi_curvature_range, np.asarray(hilbert), counts,
                        metadata["human_spine_counts"], view, metadata)


def _hilbert_panel(fig, page: DendritePage) -> dict:
    size = np.asarray(FIGURE_SIZE)
    ax = fig.add_axes(tuple(np.divide(HILBERT_RECT, np.tile(size, 2))))
    (r0, r1), (c0, c1) = HILBERT_DISTANCE_RANGE, HILBERT_CURVATURE_RANGE
    # Arrays are (distance, -c) with -c increasing, so natural c decreases upwards.
    image = ax.imshow(page.hilbert.T, origin="lower", extent=(r0, r1, c1, c0), cmap="viridis",
                      vmin=0, vmax=HILBERT_DISPLAY_MAX, interpolation="nearest", aspect="auto", rasterized=True)
    config = PAPER_HILBERT_COUNT_CONFIGURATION
    (rr0, rr1), (rc0, rc1) = config.distance_range(), page.roi_curvature_range
    ax.add_patch(Rectangle((rr0, rc0), rr1 - rr0, rc1 - rc0, fill=False, edgecolor="white", linewidth=.9))
    ax.annotate("ROI", (rr0, rc0), xytext=(1.5, -1.5), textcoords="offset points",
                color="white", fontsize=TICK_FONTSIZE, ha="left", va="top")
    r, c = np.meshgrid(SLICE_RADII, page.curvatures)
    for edge, width in (("#202020", 1.1), ("white", .5)):
        ax.scatter(r.ravel(), c.ravel(), s=7, facecolors="none", edgecolors=edge, linewidths=width,
                   clip_on=False, zorder=3)
    ax.set(xlim=(r0, r1), ylim=(c1, c0), xticks=[0, .5, 1], yticks=[0, 40, 80])
    ax.set_xlabel("Radius $r$", fontsize=LABEL_FONTSIZE, labelpad=1.5)
    ax.set_ylabel("Curvature $c$", fontsize=LABEL_FONTSIZE, labelpad=1)
    ax.tick_params(length=1.5, pad=1, labelsize=TICK_FONTSIZE)
    for spine in ax.spines.values():
        spine.set_linewidth(.5)
    cax = fig.add_axes((HILBERT_COLORBAR_X / size[0], HILBERT_RECT[1] / size[1],
                        COLORBAR_WIDTH / size[0], HILBERT_RECT[3] / size[1]))
    cb = fig.colorbar(image, cax=cax)
    cb.set_ticks([0, HILBERT_DISPLAY_MAX // 2, HILBERT_DISPLAY_MAX])
    cb.set_ticklabels(["0", f"{HILBERT_DISPLAY_MAX // 2}", rf"$\geq${HILBERT_DISPLAY_MAX}"])
    cb.ax.tick_params(length=1.5, pad=1, labelsize=TICK_FONTSIZE)
    cb.outline.set_linewidth(.5)
    cb.set_label("Number of components", fontsize=LABEL_FONTSIZE, rotation=270, labelpad=8)
    return {"distance_range": HILBERT_DISTANCE_RANGE, "curvature_range": HILBERT_CURVATURE_RANGE,
            "resolution": HILBERT_RESOLUTION, "sampling": "both endpoints included",
            "color_limits": [0, HILBERT_DISPLAY_MAX], "colormap": "viridis",
            "roi": {"distance_range": [rr0, rr1], "curvature_range": list(page.roi_curvature_range)},
            "markers": "slice grades"}


def render_page(page: DendritePage, output_dir: str | Path = DS_PUBLICATION_FIGURES_DIR,
                dpi: int = 600) -> dict[str, Path]:
    """Export one exactly 7.0 x 8.0-inch page; no tight crop changes its dimensions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {ext: output_dir / f"si-ds-bifiltration-{page.file_num}.{ext}" for ext in ("png", "pdf", "json")}
    size = np.asarray(FIGURE_SIZE)
    config = PAPER_HILBERT_COUNT_CONFIGURATION
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": LABEL_FONTSIZE,
                         "axes.linewidth": .5, "pdf.fonttype": 42, "savefig.facecolor": "white"}):
        fig = plt.figure(figsize=FIGURE_SIZE)
        fig.text(.02, 1 - .12 / size[1], f"Dendrite {page.file_num}", ha="left", va="top",
                 fontsize=HEADER_FONTSIZE, fontweight="bold")
        fig.text(.98, 1 - .12 / size[1],
                 "Human annotation counts (trials 1-4): " + ", ".join(map(str, page.human_spine_counts)),
                 ha="right", va="top", fontsize=TICK_FONTSIZE)

        def title(x: float, y: float, letter: str, label: str) -> None:
            fig.text(x / size[0], y / size[1], rf"$\bf{{({letter})}}$ {label}", ha="left", va="baseline",
                     fontsize=LABEL_FONTSIZE)

        top = HILBERT_RECT[1] + HILBERT_RECT[3] + TITLE_OFFSET
        title(.02, top, "a", "Surface mesh")
        title(HILBERT_RECT[0] - .40, top, "b", r"Hilbert matrix $h^0$")
        data = page.filtration.t_bio_data
        mappable = plot_curvature_mesh(fig.add_axes(tuple(np.divide(MESH_RECT, np.tile(size, 2)))),
                                       data.mesh.vertices, data.mesh.faces,
                                       np.asarray(data.curvatures[config.curvature_type]), page.view,
                                       MESH_COLOR_RANGE)
        cb = fig.colorbar(mappable, cax=fig.add_axes(tuple(np.divide(MESH_COLORBAR_RECT, np.tile(size, 2)))),
                          orientation="horizontal")
        cb.set_ticks([MESH_COLOR_RANGE[0], 30, MESH_COLOR_RANGE[1]])
        cb.ax.tick_params(length=1.5, pad=1, labelsize=TICK_FONTSIZE)
        cb.outline.set_linewidth(.5)
        cb.set_label(r"$c = \kappa_1\kappa_2$", fontsize=LABEL_FONTSIZE, labelpad=1.5)
        hilbert_display = _hilbert_panel(fig, page)

        grid_top = GRID_RECT[1] + GRID_RECT[3]
        title(.02, grid_top + TITLE_OFFSET + .05, "c", r"Geodesic bifiltration $G_{r,c}$")
        labels = [f"{c:.3g}\n({p:g}%)" for c, p in zip(page.curvatures, SLICE_CURVATURE_PERCENTILES)]
        records, axes = plot_slice_grid(
            fig, page.filtration.filtration, rect=GRID_RECT, radii=SLICE_RADII, curvatures=page.curvatures,
            view=page.view, style=BIFILTRATION_STYLE, tick_fontsize=TICK_FONTSIZE,
            label_fontsize=LABEL_FONTSIZE, xlabel_offset=.13, ylabel_offset=.42, curvature_labels=labels,
        )
        for row, row_axes in enumerate(axes):
            for col, ax in enumerate(row_axes):
                ax.text(.02, .97, f"{page.component_counts[row, col]}", transform=ax.transAxes,
                        ha="left", va="top", fontsize=TICK_FONTSIZE, color="#173a5e")
                records[row * len(SLICE_RADII) + col]["components"] = int(page.component_counts[row, col])
        # Outline the slices on the ROI bounds and inside it.
        roi_cols = [i for i, r in enumerate(SLICE_RADII) if config.min_dist <= r <= config.max_dist]
        roi_rows = [i for i, c in enumerate(page.curvatures)
                    if page.roi_curvature_range[0] <= c <= page.roi_curvature_range[1]]
        cell_w, cell_h = GRID_RECT[2] / len(SLICE_RADII), GRID_RECT[3] / len(page.curvatures)
        x0, y0 = GRID_RECT[0] + min(roi_cols) * cell_w, GRID_RECT[1] + min(roi_rows) * cell_h
        fig.add_artist(Rectangle((x0 / size[0], y0 / size[1]), len(roi_cols) * cell_w / size[0],
                                 len(roi_rows) * cell_h / size[1], transform=fig.transFigure, fill=False,
                                 edgecolor=ROI_COLOR, linewidth=.7, linestyle=(0, (3, 2))))
        fig.text((x0 + len(roi_cols) * cell_w - .03) / size[0], (y0 + len(roi_rows) * cell_h - .03) / size[1],
                 "ROI", ha="right", va="top", fontsize=TICK_FONTSIZE, color=ROI_COLOR)
        fig.savefig(paths["png"], dpi=dpi, bbox_inches=None)
        fig.savefig(paths["pdf"], dpi=dpi, bbox_inches=None)
        plt.close(fig)
    metadata = {
        "figure": "ds_bifiltration_si", "recipe_source": _input_record(Path(__file__)),
        "renderer_source": _input_record(REPOSITORY_ROOT / "figures" / "bifiltration_panels.py"),
        **page.metadata,
        "geodesic_definition": "Mesh-edge shortest paths weighted by Euclidean edge lengths.",
        "array_coordinate_order": ["distance", "internal curvature (-c)"],
        "slices": {"radii": SLICE_RADII, "curvature_percentiles_bottom_to_top": SLICE_CURVATURE_PERCENTILES,
                   "curvatures_bottom_to_top": page.curvatures, "quantization": "none",
                   "membership": "r inclusive; natural c >= threshold",
                   "component_check": "equal to the saved degree-0 minimal presentation's exact Hilbert function",
                   "count_interpretation": "Hilbert counts of geometric components, not annotated spines",
                   "records": records, "roi_outline_rows": roi_rows, "roi_outline_columns": roi_cols},
        "display": {"figure_inches": FIGURE_SIZE, "dpi": dpi, "bbox_inches": None, "view": page.view,
                    "view_method": "PCA-aligned camera; original geometry and filtration unchanged",
                    "mesh_colormap": "inferno_r", "mesh_color_limits": MESH_COLOR_RANGE,
                    "hilbert": hilbert_display, "bifiltration_face_color": BIFILTRATION_COLOR,
                    "bifiltration_style": asdict(BIFILTRATION_STYLE), "smooth_lighting": True},
        "versions": {name: version(name) for name in ("numpy", "matplotlib", "multipers", "libigl", "scipy", "trimesh")},
    }
    paths["json"].write_text(json.dumps(metadata, indent=2) + "\n")
    return paths


def generate_ds_bifiltration_si(
    data_dir: str | Path, *, dendrites: tuple[str, ...] = DENDRITES,
    publication_save_dir: str | Path = DS_PUBLICATION_FIGURES_DIR, dpi: int = 600,
) -> dict[str, list[Path]]:
    """Render one page per dendrite; returns the output paths grouped by file type."""
    pages = [render_page(prepare_dendrite(data_dir, file_num), publication_save_dir, dpi) for file_num in dendrites]
    return {kind: [page[kind] for page in pages] for kind in ("png", "pdf", "json")}


def main() -> None:
    data_dir = os.environ.get("DENDRITIC_SPINE_DATA_DIR")
    if not data_dir:
        raise SystemExit("Set DENDRITIC_SPINE_DATA_DIR to the local Neuropil-selected directory.")
    for path in generate_ds_bifiltration_si(data_dir)["png"]:
        print(path)


if __name__ == "__main__":
    main()
