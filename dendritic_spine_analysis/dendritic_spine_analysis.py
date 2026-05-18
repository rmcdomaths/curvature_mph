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


@app.cell
def _(
    context_alpha,
    curvature_range,
    distance_range,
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
    spine_data_dir,
    spine_save_dir,
    triangle_alpha,
    vertex_alpha,
    vertex_size,
):
    from publication_plot import generate_publication_plot

    generate_publication_plot(
        file_num=publication_file_num,
        data_dir=spine_data_dir,
        spine_save_dir=spine_save_dir,
        mesh_type=publication_mesh_type,
        curvature_type=publication_curvature_type,
        curvature_filtration=publication_curvature_filtration,
        principal_radius=publication_principal_radius,
        distance_range=distance_range,
        curvature_range=curvature_range,
        slice_radius=publication_slice_radius,
        slice_curvature=publication_slice_curvature,
        hilbert_degree=publication_hilbert_degree,
        hilbert_vmax=publication_hilbert_vmax,
        hilbert_mask_threshold=publication_hilbert_mask_threshold,
        decay_max_threshold=publication_decay_max_threshold,
        view=publication_view,
        curvature_cmap=publication_curvature_cmap,
        hilbert_cmap=publication_hilbert_cmap,
        vertex_size=vertex_size,
        context_alpha=context_alpha,
        vertex_alpha=vertex_alpha,
        edge_alpha=edge_alpha,
        edge_width=edge_width,
        triangle_alpha=triangle_alpha,\
        show=True,
    )
    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
