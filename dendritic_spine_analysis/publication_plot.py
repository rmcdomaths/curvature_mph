from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm as _cm
from matplotlib import colors as _colors
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from constants.specifications import (
    PresetFiltrationSpecifications,
    PresetVectorizationSpecifications,
    Routine,
    TMPHSpecification,
)
from plot.plot_filtrations import plot_mesh_bifiltration_slice
from plot.plot_meshes import plot_mesh_surface, plot_mesh_vertex_values
from preprocess.bio_data import TDS
from tda.filtrations import TFiltration
from tda.mph import TMPH
from tda.vectorizations import TVectorize


def format_value(value):
    return f"{float(value):.2f}".rstrip("0").rstrip(".").replace(".", "p")


def counted_spines_from_hilbert_matrix(t_vectorize, percentage, degree=0):
    if t_vectorize.vectorization_specification.vectorization_type != "hilbert_matrix":
        raise ValueError("Spine counts require a hilbert_matrix vectorization")
    if not 0 < percentage <= 1:
        raise ValueError("percentage must be greater than 0 and at most 1")

    values = np.asarray(t_vectorize.computed[degree]).ravel()
    if values.size == 0:
        raise ValueError("hilbert matrix is empty")

    kth_largest = np.sort(values)[values.size - int(np.ceil(percentage * values.size))]
    return int(np.floor(kth_largest))


def panel_label(ax, label, x=None, y=None):
    if getattr(ax, "name", None) == "3d":
        ax.text2D(
            0.02 if x is None else x,
            0.98 if y is None else y,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=11,
            fontweight="bold",
            clip_on=False,
        )
    else:
        ax.text(
            -0.12 if x is None else x,
            1.08 if y is None else y,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=11,
            fontweight="bold",
            clip_on=False,
        )


def enlarge_3d_panel(ax, zoom=1.18):
    try:
        ax.set_box_aspect((1, 1, 1), zoom=zoom)
    except TypeError:
        ax.set_box_aspect((1, 1, 1))
    except AttributeError:
        pass


def curvature_title(curvature_type):
    return {
        "gaussian_prod": "Gaussian Product Curvature",
        "mean": "Mean Curvature",
        "k1": "Principal Curvature K1",
        "k2": "Principal Curvature K2",
    }.get(curvature_type, curvature_type.replace("_", " ").title())


def add_threshold_label(ax, label):
    ax.text2D(
        0.96,
        0.04,
        label,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=8,
        fontweight="medium",
        color="0.12",
        linespacing=1.35,
        bbox={
            "boxstyle": "round,pad=0.38,rounding_size=0.18",
            "facecolor": "white",
            "edgecolor": "0.65",
            "linewidth": 0.6,
            "alpha": 0.92,
        },
    )


def style_publication_colorbar(colorbar, label):
    colorbar.set_label(label, fontsize=8, labelpad=6)
    colorbar.ax.tick_params(labelsize=7, length=2.5, width=0.5, pad=2)
    colorbar.outline.set_linewidth(0.5)


def plot_hilbert_matrix_panel(
    ax,
    t_vectorize,
    degree,
    vmax,
    slice_radius,
    slice_curvature,
    mask_threshold=None,
    cmap="viridis",
):
    matrix = np.asarray(t_vectorize.computed[degree], dtype=float)
    display_values = matrix
    if vmax is not None:
        display_values = np.minimum(display_values, vmax)

    params = t_vectorize.vectorization_specification
    filtration_spec = t_vectorize.t_mph.t_filtration.filtration_specification
    extent = (
        params.distance_range[0],
        params.distance_range[1],
        params.curvature_range[0],
        params.curvature_range[1],
    )
    display_matrix = display_values.T
    if filtration_spec.curvature_filtration == "superlevel":
        display_matrix = np.flipud(display_matrix)
        extent = (
            params.distance_range[0],
            params.distance_range[1],
            params.curvature_range[1],
            params.curvature_range[0],
        )

    image = ax.imshow(
        display_matrix,
        origin="lower",
        extent=extent,
        aspect="auto",
        cmap=cmap,
        vmin=0,
        vmax=vmax,
    )
    if mask_threshold is not None:
        display_mask = (matrix >= mask_threshold).T
        if filtration_spec.curvature_filtration == "superlevel":
            display_mask = np.flipud(display_mask)

        if np.any(display_mask):
            x_min, x_max, y_min, y_max = extent
            rows, cols = display_mask.shape
            x_step = (x_max - x_min) / cols
            y_step = (y_max - y_min) / rows
            x_padded_centers = np.linspace(
                x_min - 0.5 * x_step,
                x_max + 0.5 * x_step,
                cols + 2,
            )
            y_padded_centers = np.linspace(
                y_min - 0.5 * y_step,
                y_max + 0.5 * y_step,
                rows + 2,
            )
            padded_mask = np.pad(
                display_mask.astype(float),
                pad_width=1,
                mode="constant",
                constant_values=0.0,
            )
            ax.contour(
                x_padded_centers,
                y_padded_centers,
                padded_mask,
                levels=[0.5],
                colors="white",
                linestyles="--",
                linewidths=1.0,
                zorder=2.5,
            )

    ax.scatter(
        [slice_radius],
        [slice_curvature],
        s=18,
        color="white",
        edgecolor="black",
        linewidth=0.4,
        zorder=3,
    )
    ax.set_xlim(params.distance_range)
    ax.set_ylim(extent[2], extent[3])
    ax.set_xlabel("Geodesic radius", fontsize=9)
    ax.set_ylabel("Curvature threshold", fontsize=9)
    ax.set_title("Hilbert Function in Degree 0", fontsize=10)
    return image


def plot_hilbert_decay_panel(
    ax,
    t_vectorize,
    degree,
    max_threshold,
    count_spines_percentage=None,
):
    matrix = np.asarray(t_vectorize.computed[degree], dtype=float)
    thresholds = np.arange(1, int(max_threshold) + 1)
    decay = np.asarray([np.mean(matrix >= threshold) for threshold in thresholds])
    ax.plot(
        thresholds,
        decay,
        color="#1f77b4",
        linewidth=1.3,
        marker="o",
        markersize=2.5,
        #label=f"Degree {degree}",
        zorder=2,
    )
    vertical_line_zorder = 1

    counted_spines_threshold = None
    if count_spines_percentage is not None:
        counted_spines_threshold = counted_spines_from_hilbert_matrix(
            t_vectorize,
            count_spines_percentage,
            degree=degree,
        )
        ax.axvline(
            x=counted_spines_threshold,
            color="black",
            linestyle=":",
            linewidth=1,
            label="counted spines",
            zorder=vertical_line_zorder,
        )

    tds = t_vectorize.t_mph.t_filtration.t_bio_data
    if hasattr(tds, "spine_counts"):
        for i, x_pos in enumerate(tds.spine_counts):
            ax.axvline(
                x=x_pos,
                color="#e69f00",
                linestyle="--",
                linewidth=0.8,
                alpha=0.8,
                label="human spine counts" if i == 0 else None,
                zorder=vertical_line_zorder,
            )
        if len(tds.spine_counts) > 0:
            ax.axvline(
                x=sum(tds.spine_counts) / len(tds.spine_counts),
                color="grey",
                linestyle="--",
                linewidth=0.8,
                alpha=0.8,
                label="avg human spine count",
                zorder=vertical_line_zorder,
            )

    ax.set_xlim(0, max_threshold)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Hilbert value threshold", fontsize=9)
    ax.set_ylabel("Fraction Hilbert function values >= threshold", fontsize=9)
    ax.set_title("Hilbert Threshold Decay", fontsize=10)
    ax.grid(True, linewidth=0.3, alpha=0.35)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    return counted_spines_threshold


def load_publication_vectorize(
    file_num,
    data_dir,
    spine_save_dir,
    mesh_type,
    curvature_type,
    curvature_filtration,
    principal_radius,
    distance_range,
    curvature_range,
    hilbert_vmax,
):
    distance_filtration = "geodesic"
    degrees = [0]
    compute_targets = "minpres"

    filtration_specification = PresetFiltrationSpecifications(
        distance_filtration=distance_filtration,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
    ).get(data_type="DS")

    mph_specification = TMPHSpecification(
        degrees=degrees,
        compute_targets=compute_targets,
        quantize=False,
        r_bin_size=0.5,
        c_bin_size=0.5,
    )

    vectorization_specification = PresetVectorizationSpecifications(
        "hilbert_matrix"
    ).get(
        distance_filtration=distance_filtration,
        curvature_type=curvature_type,
        curvature_scaling=filtration_specification.scale_curvature,
        data_type="DS",
    )
    vectorization_specification.distance_range = distance_range
    vectorization_specification.curvature_range = curvature_range
    vectorization_specification.plot_vmax = hilbert_vmax

    param_save_dir = (
        Path(spine_save_dir)
        / f"{curvature_type}"
        / f"mesh-type-{mesh_type}"
        / f"principal-curvature-radius-{principal_radius}"
        / (
            f"distance-{filtration_specification.distance_filtration}"
            f"-{format_value(filtration_specification.scale_points)}"
            f"-{format_value(vectorization_specification.distance_range[0])}"
            f"-{format_value(vectorization_specification.distance_range[1])}"
            f"_curvature-{filtration_specification.curvature_type}"
            f"-{filtration_specification.curvature_filtration}"
            f"-{format_value(filtration_specification.scale_curvature)}"
            f"-{format_value(vectorization_specification.curvature_range[0])}"
            f"-{format_value(vectorization_specification.curvature_range[1])}"
        )
    )
    param_save_dir.mkdir(parents=True, exist_ok=True)

    tds = TDS(
        file_num=file_num,
        data_dir=data_dir,
        save_dir=param_save_dir,
        mesh_type=mesh_type,
        principal_radius=principal_radius,
    )
    filtration = TFiltration(
        t_bio_data=tds,
        filtration_specification=filtration_specification,
    )

    load_routine = Routine(do_compute=False, do_save=False, do_load=True, do_plot=False)
    compute_routine = Routine(do_compute=True, do_save=True, do_load=False, do_plot=False)
    try:
        mph = TMPH(
            t_filtration=filtration,
            mph_specification=mph_specification,
            routine=load_routine,
        )
    except FileNotFoundError:
        mph = TMPH(
            t_filtration=filtration,
            mph_specification=mph_specification,
            routine=compute_routine,
        )

    try:
        vectorize = TVectorize(
            t_mph=mph,
            vectorization_specification=vectorization_specification,
            routine=load_routine,
        )
        if vectorize.computed is None:
            raise FileNotFoundError("No matching Hilbert matrix cache was loaded.")
    except FileNotFoundError:
        vectorize = TVectorize(
            t_mph=mph,
            vectorization_specification=vectorization_specification,
            routine=compute_routine,
        )

    return filtration, param_save_dir, tds, vectorize


def generate_publication_plot(
    file_num,
    data_dir,
    spine_save_dir,
    mesh_type,
    curvature_type,
    curvature_filtration,
    principal_radius,
    distance_range,
    curvature_range,
    slice_radius=0.4,
    slice_curvature=20.0,
    hilbert_degree=0,
    hilbert_vmax=40,
    hilbert_mask_threshold=None,
    count_spines_percentage=0.6,
    decay_max_threshold=40,
    view=(18, -72),
    curvature_cmap="viridis",
    hilbert_cmap="magma",
    vertex_size=0.3,
    context_alpha=0.4,
    vertex_alpha=0.65,
    edge_alpha=0.5,
    edge_width=0.3,
    triangle_alpha=0.3,
    figure_size=(12.0, 8.2),
    dpi=600,
    save=True,
    show=False,
    close=True,
):
    filtration, param_save_dir, tds, vectorize = load_publication_vectorize(
        file_num=file_num,
        data_dir=data_dir,
        spine_save_dir=spine_save_dir,
        mesh_type=mesh_type,
        curvature_type=curvature_type,
        curvature_filtration=curvature_filtration,
        principal_radius=principal_radius,
        distance_range=distance_range,
        curvature_range=curvature_range,
        hilbert_vmax=hilbert_vmax,
    )
    publication_save_dir = Path(spine_save_dir).parent / "publication"
    publication_save_dir.mkdir(parents=True, exist_ok=True)

    counted_spines_threshold = None
    if count_spines_percentage is not None:
        counted_spines_threshold = counted_spines_from_hilbert_matrix(
            vectorize,
            count_spines_percentage,
            degree=hilbert_degree,
        )
    if hilbert_mask_threshold is None:
        hilbert_mask_threshold = counted_spines_threshold

    figure = plt.figure(figsize=figure_size, constrained_layout=False)
    grid = figure.add_gridspec(
        2,
        1,
        height_ratios=(1.18, 1.0),
        left=0.06,
        right=0.97,
        bottom=0.08,
        top=0.90,
        hspace=0.12,
    )
    mesh_grid = grid[0, 0].subgridspec(
        1,
        3,
        wspace=0.03,
    )
    hilbert_grid = grid[1, 0].subgridspec(
        1,
        2,
        wspace=0.28,
    )

    ax_mesh = figure.add_subplot(mesh_grid[0, 0], projection="3d")
    ax_curvature = figure.add_subplot(mesh_grid[0, 1], projection="3d")
    ax_bifiltration = figure.add_subplot(mesh_grid[0, 2], projection="3d")
    ax_hilbert = figure.add_subplot(hilbert_grid[0, 0])
    ax_decay = figure.add_subplot(hilbert_grid[0, 1])

    bifiltration_title = "Geodesic Superlevel Curvature Bifiltration"
    bifiltration_threshold_label = (
        "Filtration at \n"
        f"radius = {slice_radius:.1f}\n"
        f"curvature = {slice_curvature:.0f}"
    )
    plot_mesh_surface(
        tds.mesh,
        ax=ax_mesh,
        color="0.72",
        alpha=1.0,
        view=view,
        add_lighting=True,
    )
    enlarge_3d_panel(ax_mesh)
    ax_mesh.set_title("Mesh of Dendrite Segment", fontsize=10)
    panel_label(ax_mesh, "A")

    curvature_values = tds.curvatures[curvature_type]
    finite_curvature_values = curvature_values[np.isfinite(curvature_values)]
    curvature_color_range = tuple(np.percentile(finite_curvature_values, [2, 98]))
    plot_mesh_vertex_values(
        tds.mesh,
        curvature_values,
        ax=ax_curvature,
        cmap=curvature_cmap,
        value_range=curvature_color_range,
        colorbar=False,
        view=view,
    )
    enlarge_3d_panel(ax_curvature)
    curvature_colorbar_axis = inset_axes(
        ax_curvature,
        width="3.0%",
        height="58%",
        loc="center right",
        bbox_to_anchor=(-0.08, 0.0, 1.0, 1.0),
        bbox_transform=ax_curvature.transAxes,
        borderpad=0,
    )
    curvature_norm = _colors.Normalize(
        vmin=curvature_color_range[0],
        vmax=curvature_color_range[1],
        clip=True,
    )
    curvature_mappable = _cm.ScalarMappable(
        norm=curvature_norm,
        cmap=plt.get_cmap(curvature_cmap),
    )
    curvature_mappable.set_array(finite_curvature_values)
    curvature_colorbar = figure.colorbar(
        curvature_mappable,
        cax=curvature_colorbar_axis,
    )
    curvature_colorbar.set_label("Curvature")
    curvature_colorbar.ax.tick_params(labelsize=7)
    ax_curvature.set_title(curvature_title(curvature_type), fontsize=10)
    panel_label(ax_curvature, "B")

    _, _, slice_counts = plot_mesh_bifiltration_slice(
        bifiltration=filtration.filtration,
        mesh=tds.mesh,
        radius_threshold=slice_radius,
        curvature_threshold=slice_curvature,
        curvature_filtration=curvature_filtration,
        ax=ax_bifiltration,
        view=view,
        vertex_size=vertex_size,
        context_alpha=context_alpha,
        vertex_alpha=vertex_alpha,
        edge_alpha=edge_alpha,
        edge_width=edge_width,
        triangle_alpha=triangle_alpha,
        title=bifiltration_title,
    )
    enlarge_3d_panel(ax_bifiltration)
    ax_bifiltration.set_title(bifiltration_title, fontsize=10)
    add_threshold_label(ax_bifiltration, bifiltration_threshold_label)
    panel_label(ax_bifiltration, "C")

    hilbert_image = plot_hilbert_matrix_panel(
        ax_hilbert,
        vectorize,
        degree=hilbert_degree,
        vmax=hilbert_vmax,
        slice_radius=slice_radius,
        slice_curvature=slice_curvature,
        mask_threshold=hilbert_mask_threshold,
        cmap=hilbert_cmap,
    )
    hilbert_colorbar = figure.colorbar(
        hilbert_image,
        ax=ax_hilbert,
        fraction=0.046,
        pad=0.02,
    )
    hilbert_colorbar.set_label("Hilbert value")
    hilbert_colorbar.ax.tick_params(labelsize=7)
    ax_hilbert.tick_params(labelsize=8)
    panel_label(ax_hilbert, "D")

    decay_counted_spines_threshold = plot_hilbert_decay_panel(
        ax_decay,
        vectorize,
        degree=hilbert_degree,
        max_threshold=decay_max_threshold,
        count_spines_percentage=count_spines_percentage,
    )
    if counted_spines_threshold is None:
        counted_spines_threshold = decay_counted_spines_threshold
    ax_decay.tick_params(labelsize=8)
    panel_label(ax_decay, "E")
    figure.suptitle(None, fontsize=12, y=0.98)

    vectorization_spec = vectorize.vectorization_specification

    def _filename_value(value):
        if value is None:
            return "none"
        return format_value(value).replace("-", "m")

    filename_stem = "_".join(
        (
            tds.file_num,
            "publication_pipeline",
            f"mesh-{mesh_type}",
            f"curv-{curvature_type}-{curvature_filtration}",
            f"principal-radius-{_filename_value(principal_radius)}",
            (
                f"-dist-range-{_filename_value(vectorization_spec.distance_range[0])}"
                f"-{_filename_value(vectorization_spec.distance_range[1])}"
            ),
            (
                f"-curv-range-{_filename_value(vectorization_spec.curvature_range[0])}"
                f"-{_filename_value(vectorization_spec.curvature_range[1])}"
            ),
            (
                f"bifilt-r-{_filename_value(slice_radius)}"
                f"-c-{_filename_value(slice_curvature)}"
            ),
            (
                f"view-elev-{_filename_value(view[0])}"
                f"-azim-{_filename_value(view[1])}"
            ),
            f"deg-{hilbert_degree}",
            f"vmax-{_filename_value(hilbert_vmax)}",
            f"maskthreshold-{_filename_value(hilbert_mask_threshold)}",
            f"countspinespct-{_filename_value(count_spines_percentage)}",
            f"decaymax-{_filename_value(decay_max_threshold)}",
        )
    )

    png_path = publication_save_dir / f"{filename_stem}.png"
    pdf_path = publication_save_dir / f"{filename_stem}.pdf"
    if save:
        figure.savefig(png_path, dpi=dpi, bbox_inches="tight")
        figure.savefig(pdf_path, bbox_inches="tight")
    if show:
        plt.show()
    if close:
        plt.close(figure)

    return {
        "figure": None if close else figure,
        "file_num": tds.file_num,
        "hilbert_mask_threshold": hilbert_mask_threshold,
        "count_spines_percentage": count_spines_percentage,
        "counted_spines_threshold": counted_spines_threshold,
        "slice_counts": slice_counts,
        "param_save_dir": param_save_dir,
        "png_path": png_path if save else None,
        "pdf_path": pdf_path if save else None,
    }
