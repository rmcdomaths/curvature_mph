import marimo

__generated_with = "0.23.6"
app = marimo.App(width="columns")


@app.cell
def _():
    import marimo as mo

    return (mo,)


@app.cell
def _():
    import sys
    from pathlib import Path
    print(sys.executable)

    REPO_ROOT = Path.cwd().resolve()
    print(REPO_ROOT)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    return (Path,)


@app.cell
def _():
    import os
    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")
    from preprocess.bio_data import TDS
    from constants.specifications import TFiltrationSpecification, TMPHSpecification, PresetFiltrationSpecifications, Routine, PresetVectorizationSpecifications
    from tda.mph import TMPH
    from tda.filtrations import TFiltration
    from tda.vectorizations import TVectorize
    import numpy as _np
    import matplotlib.pyplot as plt

    return (
        PresetFiltrationSpecifications,
        PresetVectorizationSpecifications,
        Routine,
        TDS,
        TFiltration,
        TMPH,
        TMPHSpecification,
        TVectorize,
        os,
        plt,
    )


@app.cell
def _():
    import multipers as mp
    print(mp.__version__)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Curvature of Dendritic spines
    """)
    return


@app.cell
def _(Path, os):
    spine_data_dir = Path("/Users/renkin/Documents/data/dendritic_spine_data/Neuropil-selected")
    spine_file_nums = [f'd{str(number).zfill(3)}' for number in range(0,152)]
    base_dir = Path() / "dendritic_spine_analysis/"
    spine_save_dir = base_dir / 'outputs' 
    os.makedirs(spine_save_dir, exist_ok=True)
    print(spine_file_nums)
    return spine_data_dir, spine_save_dir


@app.cell
def _():
    file_num = "d009"
    mesh_type = 'smooth_resized'
    curvature_filtration = 'superlevel'
    curvature_type = 'gaussian_prod'
    principal_radius = 5
    return (
        curvature_filtration,
        curvature_type,
        file_num,
        mesh_type,
        principal_radius,
    )


@app.cell
def _():
    LARGE_SPINE_FILE_NUMS=[
            "d000",
            "d001",
            "d002",
            "d003",
            "d004",
            "d005",
            "d006",
            "d007",
            "d008",
            "d009",
            "d010",
            "d011",
            "d012",
            "d014",
            "d016",
            "d017",
            "d018",
            "d019",
            "d020",
            "d021",
            "d022",
            "d030",
            "d031",
            "d032",
            "d037",
            "d040",
            "d059",
            "d062",
            "d063",
            "d078",
            "d104",
            "d105",
            "d109",
            "d117",
            "d118",
            "d127",
            "d132",
            "d136"] #at least 100 vertices in the smooth_resized mesh
    return (LARGE_SPINE_FILE_NUMS,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Plotting Hilbert Matrix Decay
    """)
    return


@app.cell
def _(file_num):
    from spine_parameter_testing import interactive_spine_hilbert_decay
    ui = interactive_spine_hilbert_decay(filenum=file_num, curvature_filtration="superlevel", principal_radius_range=(2,18), curvature_slider_range=(-10,80), width=1600, height=600, render_in_browser=False, max_threshold=90)
    ui
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Determine curvature and distance ranges
    """)
    return


@app.cell
def _(curvature_filtration, curvature_type, mesh_type, plt, principal_radius):
    from tds_parameter_ranges import plot_curvature_percentiles, determine_curvature_range_from_percentiles


    curvature_range = determine_curvature_range_from_percentiles(mesh_type=mesh_type, principal_radius=principal_radius, curvature_type=curvature_type, lower_percentile=85, upper_percentile=98, curvature_percentiles_dir= "dendritic_spine_analysis/curvature_percentiles/")
    print(curvature_range)

    title = f'{curvature_type} percentiles for {mesh_type} (principal radius={principal_radius})'
    _, ax = plot_curvature_percentiles(mesh_type=mesh_type, principal_radius=principal_radius, curvature_type=curvature_type, curvature_filtration=curvature_filtration, curvature_percentiles_dir= "dendritic_spine_analysis/curvature_percentiles/")
    ax.set_ylim(bottom=0, top=100)
    ax.axvline(curvature_range[0], color='red', linestyle='--', label=f'15th Percentile ({curvature_range[0]:.2f})')
    ax.axvline(curvature_range[1], color='blue', linestyle='--', label=f'2nd Percentile ({curvature_range[1]:.2f})')
    ax.set_title(title)
    ax.legend()
    plt.show()

    _, ax = plot_curvature_percentiles(mesh_type=mesh_type, principal_radius=principal_radius, curvature_type=curvature_type, curvature_filtration=curvature_filtration, trim_percentile=0.1, curvature_percentiles_dir= "dendritic_spine_analysis/curvature_percentiles/")
    ax.set_ylim(bottom=0, top=10)
    ax.axvline(curvature_range[1], color='blue', linestyle='--', label=f'2nd Percentile ({curvature_range[1]:.2f})')
    ax.set_title(title)
    ax.legend()
    plt.show()

    _, ax = plot_curvature_percentiles(mesh_type=mesh_type, principal_radius=principal_radius, curvature_type=curvature_type, curvature_filtration=curvature_filtration, swap_axes=True, curvature_percentiles_dir= "dendritic_spine_analysis/curvature_percentiles/")
    ax.axhline(curvature_range[0], color='red', linestyle='--', label=f'15th Percentile ({curvature_range[0]:.2f})')
    ax.axhline(curvature_range[1], color='blue', linestyle='--', label=f'2nd Percentile ({curvature_range[1]:.2f})')
    ax.set_title(title)
    ax.legend()
    plt.show()
    return (curvature_range,)


@app.cell
def _():
    from tds_parameter_ranges import determine_distance_range_from_edge_length_percentiles
    _mesh_type = 'smooth_resized'
    distance_range = determine_distance_range_from_edge_length_percentiles(mesh_type=_mesh_type, edge_percentile=95, edge_length_factor=1.1, edge_length_percentiles_dir="dendritic_spine_analysis/edge_length_percentiles/")
    print(distance_range)
    return (distance_range,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Compute and save hilbert matrices
    """)
    return


@app.function
def format_value(value):
    return f"{float(value):.2f}".rstrip("0").rstrip(".").replace(".", "p")


@app.cell
def _(
    LARGE_SPINE_FILE_NUMS,
    PresetFiltrationSpecifications,
    PresetVectorizationSpecifications,
    Routine,
    TDS,
    TFiltration,
    TMPH,
    TMPHSpecification,
    TVectorize,
    curvature_range,
    distance_range,
    os,
    spine_data_dir,
    spine_save_dir,
):
    mph_routine = Routine(do_compute=False, do_save=False, do_load=True, do_plot=False)
    vectorization_routine = Routine(do_compute=False, do_save=False, do_load=True, do_plot=True)
    distance_filtration = 'geodesic'  # #['euclidean']and geodesic
    _curvature_type = 'gaussian_prod'  #['k1', 'k2', 'mean']:
    _curvature_filtration = 'superlevel'  #['sublevel', 'superlevel']: 
    degrees = [0]
    compute_targets = 'minpres'
    _mesh_type = 'smooth_resized'
    _principal_radius = 5
    filtration_specification = PresetFiltrationSpecifications(distance_filtration=distance_filtration, curvature_type=_curvature_type, curvature_filtration=_curvature_filtration).get(data_type='DS')
    mph_specification = TMPHSpecification(degrees=degrees, compute_targets=compute_targets, quantize=False, r_bin_size=0.5, c_bin_size=0.5)
    vectorization_specification = PresetVectorizationSpecifications('hilbert_matrix').get(distance_filtration=distance_filtration, curvature_type=_curvature_type, curvature_scaling=filtration_specification.scale_curvature, data_type='DS')
    vectorization_specification.distance_range = distance_range
    vectorization_specification.curvature_range = curvature_range
    vectorization_specification.plot_vmax = 50
    param_save_dir = spine_save_dir / f'{_curvature_type}' / f'mesh-type-{_mesh_type}' / f'principal-curvature-radius-{_principal_radius}' / f'distance-{filtration_specification.distance_filtration}-{format_value(filtration_specification.scale_points)}-{format_value(vectorization_specification.distance_range[0])}-{format_value(vectorization_specification.distance_range[1])}_curvature-{filtration_specification.curvature_type}-{filtration_specification.curvature_filtration}-{format_value(filtration_specification.scale_curvature)}-{format_value(vectorization_specification.curvature_range[0])}-{format_value(vectorization_specification.curvature_range[1])}'
    print(param_save_dir)
    os.makedirs(param_save_dir, exist_ok=True)
    for _file_num in LARGE_SPINE_FILE_NUMS[:1]:
        tds = TDS(file_num=_file_num, data_dir=spine_data_dir, save_dir=param_save_dir, mesh_type=_mesh_type, principal_radius=_principal_radius)
        t_spine_filtration = TFiltration(t_bio_data=tds, filtration_specification=filtration_specification)
        t_spine_mph = TMPH(t_filtration=t_spine_filtration, mph_specification=mph_specification, routine=mph_routine)
        t_spine_vectorize = TVectorize(t_mph=t_spine_mph, vectorization_specification=vectorization_specification, routine=vectorization_routine)
    return t_spine_filtration, t_spine_vectorize


@app.cell
def _(t_spine_filtration):
    t_spine_filtration.view()
    return


@app.cell
def _(t_spine_vectorize):
    t_spine_vectorize.plot(computed=t_spine_vectorize.computed)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Publication figure
    """)
    return


@app.cell
def _(
    curvature_filtration,
    curvature_type,
    file_num,
    mesh_type,
    principal_radius,
):
    publication_file_num = file_num
    publication_mesh_type = mesh_type
    publication_curvature_type = curvature_type
    publication_curvature_filtration = curvature_filtration
    publication_principal_radius = principal_radius
    publication_slice_radius = 0.4
    publication_slice_curvature = 20.0
    publication_hilbert_degree = 0
    publication_hilbert_vmax = 40
    publication_hilbert_mask_threshold = 25
    publication_decay_max_threshold = 40
    publication_view = (18, -72)
    publication_curvature_cmap = "viridis"
    publication_hilbert_cmap = "magma"
    vertex_size=0.3
    context_alpha=0.4
    vertex_alpha=0.65
    edge_alpha=0.5
    edge_width=0.3
    triangle_alpha=0.3
    return (
        context_alpha,
        edge_alpha,
        edge_width,
        publication_curvature_cmap,
        publication_curvature_filtration,
        publication_curvature_type,
        publication_decay_max_threshold,
        publication_file_num,
        publication_hilbert_cmap,
        publication_hilbert_degree,
        publication_hilbert_mask_threshold,
        publication_hilbert_vmax,
        publication_mesh_type,
        publication_principal_radius,
        publication_slice_curvature,
        publication_slice_radius,
        publication_view,
        triangle_alpha,
        vertex_alpha,
        vertex_size,
    )


@app.cell(hide_code=True)
def _(
    PresetFiltrationSpecifications,
    PresetVectorizationSpecifications,
    Routine,
    TDS,
    TFiltration,
    TMPH,
    TMPHSpecification,
    TVectorize,
    curvature_range,
    distance_range,
    os,
    publication_curvature_filtration,
    publication_curvature_type,
    publication_file_num,
    publication_hilbert_vmax,
    publication_mesh_type,
    publication_principal_radius,
    spine_data_dir,
    spine_save_dir,
):
    publication_distance_filtration = "geodesic"
    publication_degrees = [0]
    publication_compute_targets = "minpres"

    publication_filtration_specification = PresetFiltrationSpecifications(
        distance_filtration=publication_distance_filtration,
        curvature_type=publication_curvature_type,
        curvature_filtration=publication_curvature_filtration,
    ).get(data_type="DS")

    publication_mph_specification = TMPHSpecification(
        degrees=publication_degrees,
        compute_targets=publication_compute_targets,
        quantize=False,
        r_bin_size=0.5,
        c_bin_size=0.5,
    )

    publication_vectorization_specification = PresetVectorizationSpecifications(
        "hilbert_matrix"
    ).get(
        distance_filtration=publication_distance_filtration,
        curvature_type=publication_curvature_type,
        curvature_scaling=publication_filtration_specification.scale_curvature,
        data_type="DS",
    )
    publication_vectorization_specification.distance_range = distance_range
    publication_vectorization_specification.curvature_range = curvature_range
    publication_vectorization_specification.plot_vmax = publication_hilbert_vmax
    publication_save_dir = spine_save_dir.parent / "publication"

    publication_param_save_dir = (
        spine_save_dir
        / f"{publication_curvature_type}"
        / f"mesh-type-{publication_mesh_type}"
        / f"principal-curvature-radius-{publication_principal_radius}"
        / (
            f"distance-{publication_filtration_specification.distance_filtration}"
            f"-{format_value(publication_filtration_specification.scale_points)}"
            f"-{format_value(publication_vectorization_specification.distance_range[0])}"
            f"-{format_value(publication_vectorization_specification.distance_range[1])}"
            f"_curvature-{publication_filtration_specification.curvature_type}"
            f"-{publication_filtration_specification.curvature_filtration}"
            f"-{format_value(publication_filtration_specification.scale_curvature)}"
            f"-{format_value(publication_vectorization_specification.curvature_range[0])}"
            f"-{format_value(publication_vectorization_specification.curvature_range[1])}"
        )
    )
    os.makedirs(publication_param_save_dir, exist_ok=True)
    os.makedirs(publication_save_dir, exist_ok=True)

    publication_tds = TDS(
        file_num=publication_file_num,
        data_dir=spine_data_dir,
        save_dir=publication_param_save_dir,
        mesh_type=publication_mesh_type,
        principal_radius=publication_principal_radius,
    )
    publication_filtration = TFiltration(
        t_bio_data=publication_tds,
        filtration_specification=publication_filtration_specification,
    )

    mph_load_routine = Routine(
        do_compute=False,
        do_save=False,
        do_load=True,
        do_plot=False,
    )
    mph_compute_routine = Routine(
        do_compute=True,
        do_save=True,
        do_load=False,
        do_plot=False,
    )
    try:
        publication_mph = TMPH(
            t_filtration=publication_filtration,
            mph_specification=publication_mph_specification,
            routine=mph_load_routine,
        )
    except FileNotFoundError:
        publication_mph = TMPH(
            t_filtration=publication_filtration,
            mph_specification=publication_mph_specification,
            routine=mph_compute_routine,
        )

    vectorization_load_routine = Routine(
        do_compute=False,
        do_save=False,
        do_load=True,
        do_plot=False,
    )
    vectorization_compute_routine = Routine(
        do_compute=True,
        do_save=True,
        do_load=False,
        do_plot=False,
    )
    try:
        publication_vectorize = TVectorize(
            t_mph=publication_mph,
            vectorization_specification=publication_vectorization_specification,
            routine=vectorization_load_routine,
        )
        if publication_vectorize.computed is None:
            raise FileNotFoundError("No matching Hilbert matrix cache was loaded.")
    except FileNotFoundError:
        publication_vectorize = TVectorize(
            t_mph=publication_mph,
            vectorization_specification=publication_vectorization_specification,
            routine=vectorization_compute_routine,
        )

    print(publication_param_save_dir)
    print(
        {
            "file_num": publication_tds.file_num,
            "vertices": len(publication_tds.mesh.vertices),
            "faces": len(publication_tds.mesh.faces),
        }
    )
    return (
        publication_filtration,
        publication_param_save_dir,
        publication_save_dir,
        publication_tds,
        publication_vectorize,
    )


@app.cell
def _(
    context_alpha,
    edge_alpha,
    edge_width,
    plot_mesh_bifiltration_slice,
    plt,
    publication_curvature_filtration,
    publication_filtration,
    publication_param_save_dir,
    publication_slice_curvature,
    publication_slice_radius,
    publication_tds,
    publication_view,
    triangle_alpha,
    vertex_alpha,
    vertex_size,
):
    _fig, _ax, publication_slice_counts = plot_mesh_bifiltration_slice(
        bifiltration=publication_filtration.filtration,
        mesh=publication_tds.mesh,
        radius_threshold=publication_slice_radius,
        curvature_threshold=publication_slice_curvature,
        curvature_filtration=publication_curvature_filtration,
        view=publication_view,
        title="Static bifiltration slice test",
        vertex_size=vertex_size,
        context_alpha=context_alpha,
        vertex_alpha=vertex_alpha,
        edge_alpha=edge_alpha,
        edge_width=edge_width,
        triangle_alpha=triangle_alpha,
    )
    _fig.set_size_inches(8, 8)
    publication_slice_test_path = (
        publication_param_save_dir
        / f"{publication_tds.file_num}_static_bifiltration_slice_test.png"
    )
    plt.show()
    #_fig.savefig(publication_slice_test_path, dpi=300, bbox_inches="tight")
    plt.close(_fig)
    print(publication_slice_counts)
    print(publication_slice_test_path)
    return


@app.cell(hide_code=True)
def _(curvature_range, distance_range):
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
        import numpy as np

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
        #ax.axvline(slice_radius, color="white", linestyle="--", linewidth=1.0)
        #ax.axhline(slice_curvature, color="white", linestyle="--", linewidth=1.0)
        ax.scatter(
            [slice_radius],
            [slice_curvature],
            s=18,
            color="white",
            edgecolor="black",
            linewidth=0.4,
            zorder=3,
        )
        ax.set_xlim(distance_range)
        ax.set_ylim(curvature_range)
        ax.set_xlabel("Geodesic radius", fontsize=9)
        ax.set_ylabel("Curvature threshold", fontsize=9)
        ax.set_title("Hilbert Function", fontsize=10)
        return image

    def plot_hilbert_decay_panel(ax, t_vectorize, degree, max_threshold):
        import numpy as np

        matrix = np.asarray(t_vectorize.computed[degree], dtype=float)
        thresholds = np.arange(1, int(max_threshold) + 1)
        decay = np.asarray([np.mean(matrix >= threshold) for threshold in thresholds])
        ax.plot(
            thresholds,
            decay,
            color="#1f77b4",
            linewidth=1.8,
            marker="o",
            markersize=2.5,
            label=f"Degree {degree}",
            zorder=2,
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
                    zorder=1,
                )

        ax.set_xlim(0, max_threshold)
        ax.set_ylim(0, 1.05)
        ax.set_xlabel("Hilbert value threshold", fontsize=9)
        ax.set_ylabel("Fraction Hilbert function values >= threshold", fontsize=9)
        ax.set_title("Hilbert Threshold Decay", fontsize=10)
        ax.grid(True, linewidth=0.3, alpha=0.35)
        ax.legend(frameon=False, fontsize=7, loc="upper right")

    return panel_label, plot_hilbert_decay_panel, plot_hilbert_matrix_panel


@app.cell
def _(
    context_alpha,
    edge_alpha,
    edge_width,
    panel_label,
    plot_hilbert_decay_panel,
    plot_hilbert_matrix_panel,
    plt,
    publication_curvature_cmap,
    publication_curvature_filtration,
    publication_curvature_type,
    publication_decay_max_threshold,
    publication_hilbert_cmap,
    publication_hilbert_degree,
    publication_hilbert_mask_threshold,
    publication_hilbert_vmax,
    publication_mesh_type,
    publication_principal_radius,
    publication_save_dir,
    publication_slice_curvature,
    publication_slice_radius,
    publication_tds,
    publication_vectorize,
    publication_view,
    triangle_alpha,
    vertex_alpha,
    vertex_size,
):
    import numpy as _np
    from matplotlib import cm as _cm
    from matplotlib import colors as _colors
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    from plot.plot_meshes import plot_mesh_surface
    from plot.plot_meshes import plot_mesh_vertex_values
    from plot.plot_filtrations import plot_mesh_bifiltration_slice

    figure = plt.figure(figsize=(12.0, 8.2), constrained_layout=False)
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
    mesh_grid = grid[0, 0].subgridspec(1, 3, wspace=0.03)
    hilbert_grid = grid[1, 0].subgridspec(1, 2, wspace=0.28)

    ax_mesh = figure.add_subplot(mesh_grid[0, 0], projection="3d")
    ax_curvature = figure.add_subplot(mesh_grid[0, 1], projection="3d")
    ax_bifiltration = figure.add_subplot(mesh_grid[0, 2], projection="3d")
    ax_hilbert = figure.add_subplot(hilbert_grid[0, 0])
    ax_decay = figure.add_subplot(hilbert_grid[0, 1])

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


    bifiltration_title = "Geodesic Superlevel Curvature Bifiltration"
    bifiltration_threshold_label = (
        "Filtration at \n"
        f"radius = {publication_slice_radius:.2f}\n"
        f"curvature = {publication_slice_curvature:.2f}"
    )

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

    plot_mesh_surface(
        publication_tds.mesh,
        ax=ax_mesh,
        color="0.72",
        alpha=1.0,
        view=publication_view,
        add_lighting=True,
    )
    enlarge_3d_panel(ax_mesh)
    ax_mesh.set_title("Mesh of Dendrite Segment", fontsize=10)
    panel_label(ax_mesh, "A")

    curvature_values = publication_tds.curvatures[publication_curvature_type]
    finite_curvature_values = curvature_values[
        _np.isfinite(curvature_values)
    ]
    publication_curvature_color_range = tuple(
        _np.percentile(finite_curvature_values, [2, 98])
    )
    _, _, _, curvature_colorbar = plot_mesh_vertex_values(
        publication_tds.mesh,
        curvature_values,
        ax=ax_curvature,
        cmap=publication_curvature_cmap,
        value_range=publication_curvature_color_range,
        colorbar=False,
        view=publication_view,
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
        vmin=publication_curvature_color_range[0],
        vmax=publication_curvature_color_range[1],
        clip=True,
    )
    curvature_mappable = _cm.ScalarMappable(
        norm=curvature_norm,
        cmap=plt.get_cmap(publication_curvature_cmap),
    )
    curvature_mappable.set_array(finite_curvature_values)
    curvature_colorbar = figure.colorbar(
        curvature_mappable,
        cax=curvature_colorbar_axis,
    )
    curvature_colorbar.set_label("Curvature")
    curvature_colorbar.ax.tick_params(labelsize=7)
    ax_curvature.set_title(curvature_title(publication_curvature_type), fontsize=10)
    panel_label(ax_curvature, "B")

    _, _, publication_panel_slice_counts = plot_mesh_bifiltration_slice(
        bifiltration=publication_vectorize.t_mph.t_filtration.filtration,
        mesh=publication_tds.mesh,
        radius_threshold=publication_slice_radius,
        curvature_threshold=publication_slice_curvature,
        curvature_filtration=publication_curvature_filtration,
        ax=ax_bifiltration,
        view=publication_view,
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
        publication_vectorize,
        degree=publication_hilbert_degree,
        vmax=publication_hilbert_vmax,
        slice_radius=publication_slice_radius,
        slice_curvature=publication_slice_curvature,
        mask_threshold=publication_hilbert_mask_threshold,
        cmap=publication_hilbert_cmap,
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

    plot_hilbert_decay_panel(
        ax_decay,
        publication_vectorize,
        degree=publication_hilbert_degree,
        max_threshold=publication_decay_max_threshold,
    )
    ax_decay.tick_params(labelsize=8)
    panel_label(ax_decay, "E")

    figure.suptitle(None, fontsize=12, y=0.98)

    publication_filtration_spec = (
        publication_vectorize.t_mph.t_filtration.filtration_specification
    )
    publication_vectorization_spec = publication_vectorize.vectorization_specification

    def _filename_value(value):
        return format_value(value).replace("-", "m")

    publication_filename_stem = "_".join(
        (
            publication_tds.file_num,
            "publication_pipeline",
            f"mesh-{publication_mesh_type}",
            f"curv-{publication_curvature_type}-{publication_curvature_filtration}",
            f"principal-radius-{_filename_value(publication_principal_radius)}",
            (
                f"-dist-range-{_filename_value(publication_vectorization_spec.distance_range[0])}"
                f"-{_filename_value(publication_vectorization_spec.distance_range[1])}"
            ),
            (
                f"-curv-range-{_filename_value(publication_vectorization_spec.curvature_range[0])}"
                f"-{_filename_value(publication_vectorization_spec.curvature_range[1])}"
            ),
            (
                f"bifilt-r-{_filename_value(publication_slice_radius)}"
                f"-c-{_filename_value(publication_slice_curvature)}"
            ),
            (
                f"view-elev-{_filename_value(publication_view[0])}"
                f"-azim-{_filename_value(publication_view[1])}"
            ),
            f"deg-{publication_hilbert_degree}",
            f"vmax-{_filename_value(publication_hilbert_vmax)}",
            f"maskthreshold-{_filename_value(publication_hilbert_mask_threshold)}",
            f"decaymax-{_filename_value(publication_decay_max_threshold)}",
        )
    )

    publication_png_path = publication_save_dir / f"{publication_filename_stem}.png"
    publication_pdf_path = publication_save_dir / f"{publication_filename_stem}.pdf"
    figure.savefig(publication_png_path, dpi=600, bbox_inches="tight")
    figure.savefig(publication_pdf_path, bbox_inches="tight")
    plt.show()
    plt.close(figure)
    print(publication_panel_slice_counts)
    print(publication_png_path)
    print(publication_pdf_path)
    return (plot_mesh_bifiltration_slice,)


@app.cell
def _():
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
