import marimo

__generated_with = "0.23.6"
app = marimo.App(width="columns")


@app.cell
def _():
    import os
    import re
    import sys
    from pathlib import Path

    os.environ.setdefault("MPLCONFIGDIR", "/private/tmp/mplconfig")

    REPO_ROOT = Path.cwd().resolve()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import cm, colors

    from constants.specifications import (
        PresetFiltrationSpecifications,
        PresetVectorizationSpecifications,
        Routine,
        TMPHSpecification,
    )
    from constants.data_file_information import RBCFiles
    from plot.plot_meshes import (
        plot_mesh_surface,
        plot_mesh_vertex_values,
        set_3d_axes_equal,
        style_3d_mesh_axis,
    )
    from preprocess.bio_data import TRBC
    from tda.filtrations import TFiltration
    from tda.mph import TMPH
    from tda.vectorizations import TVectorize

    return (
        Path,
        PresetFiltrationSpecifications,
        PresetVectorizationSpecifications,
        RBCFiles,
        Routine,
        TFiltration,
        TMPH,
        TMPHSpecification,
        TRBC,
        TVectorize,
        cm,
        colors,
        mo,
        np,
        plot_mesh_surface,
        plot_mesh_vertex_values,
        plt,
        re,
        set_3d_axes_equal,
        style_3d_mesh_axis,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Presentation Plots

    ## Red Blood Cells
    """)
    return


@app.cell
def _(Path, RBCFiles):
    DATA_DIR = Path.cwd() / "data"
    LANDSCAPE_OUTPUT_BASE_DIR = Path.cwd() / "outputs" / "rbc"
    OUTPUT_DIR = Path.cwd() / "presentation_plots" / "plots"
    rbc_files = RBCFiles(DATA_DIR)
    RBC_CELL_TYPES = tuple(rbc_files.examples.keys())
    RBC_LABELS = {
        "-1.00_spherocyte": "Spherocyte",
        "-0.67_stomatocyte_II": "Stomatocyte II",
        "-0.33_stomatocyte_I": "Stomatocyte I",
        "0.00_discocyte": "Discocyte",
        "0.33_echinocyte_I": "Echinocyte I",
        "0.67_echinocyte_II": "Echinocyte II",
        "1.00_echinocyte_III": "Echinocyte III",
    }
    CURVATURE_TYPES = ("k1", "k2", "mean", "gaussian_prod")
    return (
        CURVATURE_TYPES,
        DATA_DIR,
        LANDSCAPE_OUTPUT_BASE_DIR,
        OUTPUT_DIR,
        RBC_CELL_TYPES,
        RBC_LABELS,
        rbc_files,
    )


@app.cell(hide_code=True)
def _(DATA_DIR, RBC_CELL_TYPES, rbc_files):
    def _available_file_numbers(cell_type):
        cell_dir = DATA_DIR / cell_type
        discovered = []
        if cell_dir.exists():
            discovered = sorted(path.stem for path in cell_dir.glob("*.obj"))
        examples = list(rbc_files.examples[cell_type])
        known = list(rbc_files.training.get(cell_type, []))
        return sorted(set(examples + known + discovered))

    RBC_FILE_OPTIONS = {
        cell_type: _available_file_numbers(cell_type)
        for cell_type in RBC_CELL_TYPES
    }
    DEFAULT_RBC_FILES = {
        cell_type: rbc_files.examples[cell_type][0]
        for cell_type in RBC_CELL_TYPES
    }
    return DEFAULT_RBC_FILES, RBC_FILE_OPTIONS


@app.cell(hide_code=True)
def _(RBC_CELL_TYPES, RBC_LABELS, re):
    def ordered_cell_types(selected):
        selected_set = set(selected)
        return [
            cell_type
            for cell_type in RBC_CELL_TYPES
            if cell_type in selected_set
        ]

    def display_label(cell_type):
        return RBC_LABELS.get(cell_type, cell_type)

    def curvature_display_label(curvature_type):
        return f"{curvature_type.replace('_', ' ')} curvature"

    def parameter_token(value):
        token = f"{value:g}" if isinstance(value, float) else str(value)
        token = token.replace(".", "p")
        token = re.sub(r"[^A-Za-z0-9_-]+", "-", token)
        return token or "value"

    def file_token(file_numbers):
        return "-".join(str(file_number) for file_number in file_numbers)

    def cell_count_token(cell_types):
        return f"cells-{len(cell_types)}"

    def view_token(elevation, azimuth):
        return f"view-{parameter_token(float(elevation))}-{parameter_token(float(azimuth))}"

    def lighting_token(lighting_preset):
        return f"lighting-{parameter_token(lighting_preset)}"

    return (
        cell_count_token,
        curvature_display_label,
        display_label,
        file_token,
        lighting_token,
        ordered_cell_types,
        parameter_token,
        view_token,
    )


@app.cell(hide_code=True)
def _(DEFAULT_RBC_FILES, RBC_CELL_TYPES, RBC_FILE_OPTIONS, RBC_LABELS, mo):
    cell_type_options = {
        f"{cell_type}  {RBC_LABELS[cell_type]}": cell_type
        for cell_type in RBC_CELL_TYPES
    }
    selected_cell_types_ui = mo.ui.multiselect(
        options=cell_type_options,
        value=list(cell_type_options.keys()),
        label="Cell types",
    )
    file_selectors = {
        cell_type: mo.ui.dropdown(
            options=RBC_FILE_OPTIONS[cell_type],
            value=DEFAULT_RBC_FILES[cell_type],
            label=RBC_LABELS[cell_type],
        )
        for cell_type in RBC_CELL_TYPES
    }
    return file_selectors, selected_cell_types_ui


@app.cell(hide_code=True)
def _(CURVATURE_TYPES, mo):
    principal_radius_ui = mo.ui.slider(
        start=1,
        stop=20,
        step=1,
        value=8,
        label="principal_radius",
    )
    curvature_type_ui = mo.ui.dropdown(
        options=list(CURVATURE_TYPES),
        value="mean",
        label="curvature_type",
    )
    curvature_scale_ui = mo.ui.number(
        start=1,
        stop=1000,
        step=1,
        value=300,
        label="curvature_scale",
    )
    curvature_vmin_ui = mo.ui.number(
        start=-10000,
        stop=10000,
        step=1,
        value=-25,
        label="curvature_vmin",
    )
    curvature_vmax_ui = mo.ui.number(
        start=-10000,
        stop=10000,
        step=1,
        value=10,
        label="curvature_vmax",
    )
    colormap_ui = mo.ui.dropdown(
        options=["magma", "viridis", "plasma", "inferno", "cividis", "coolwarm"],
        value="viridis",
        label="colormap",
    )
    view_elev_ui = mo.ui.slider(
        start=-90,
        stop=90,
        step=1,
        value=20,
        label="view elevation",
    )
    view_azim_ui = mo.ui.slider(
        start=-180,
        stop=180,
        step=1,
        value=35,
        label="view azimuth",
    )
    point_size_ui = mo.ui.slider(
        start=0.25,
        stop=10,
        step=0.25,
        value=2,
        label="point size",
    )
    mesh_alpha_ui = mo.ui.slider(
        start=0.1,
        stop=1.0,
        step=0.05,
        value=1.0,
        label="mesh alpha",
    )
    mesh_lighting_ui = mo.ui.dropdown(
        options=[
            "view-aware soft",
            "view-aware contrast",
            "top soft",
            "top contrast",
            "custom",
            "fixed classic",
            "off",
        ],
        value="view-aware soft",
        label="mesh lighting",
    )
    mesh_light_elev_ui = mo.ui.slider(
        start=-90,
        stop=90,
        step=1,
        value=-70,
        label="light elevation",
    )
    mesh_light_azim_ui = mo.ui.slider(
        start=-180,
        stop=180,
        step=1,
        value=-60,
        label="light azimuth",
    )
    mesh_light_ambient_ui = mo.ui.slider(
        start=0.0,
        stop=1.0,
        step=0.02,
        value=0.58,
        label="light ambient",
    )
    mesh_light_diffuse_ui = mo.ui.slider(
        start=0.0,
        stop=1.0,
        step=0.02,
        value=0.42,
        label="light diffuse",
    )
    figure_dpi_ui = mo.ui.slider(
        start=100,
        stop=400,
        step=25,
        value=300,
        label="figure DPI",
    )
    preview_mesh_surface_button = mo.ui.run_button(
        label="Generate mesh preview",
        tooltip="Generate only the RBC mesh surface preview.",
    )
    preview_point_cloud_button = mo.ui.run_button(
        label="Generate point preview",
        tooltip="Generate only the RBC point cloud preview.",
    )
    preview_mesh_curvature_button = mo.ui.run_button(
        label="Generate mesh curvature preview",
        tooltip="Generate only the RBC mesh curvature preview.",
    )
    preview_points_curvature_button = mo.ui.run_button(
        label="Generate point curvature preview",
        tooltip="Generate only the RBC point curvature preview.",
    )
    save_button = mo.ui.run_button(
        label="Save PNGs",
        kind="success",
        tooltip="Save the current preview settings as high-DPI PNG files.",
    )
    return (
        colormap_ui,
        curvature_scale_ui,
        curvature_type_ui,
        curvature_vmax_ui,
        curvature_vmin_ui,
        figure_dpi_ui,
        mesh_alpha_ui,
        mesh_light_ambient_ui,
        mesh_light_azim_ui,
        mesh_light_diffuse_ui,
        mesh_light_elev_ui,
        mesh_lighting_ui,
        point_size_ui,
        preview_mesh_curvature_button,
        preview_mesh_surface_button,
        preview_point_cloud_button,
        preview_points_curvature_button,
        principal_radius_ui,
        save_button,
        view_azim_ui,
        view_elev_ui,
    )


@app.cell(hide_code=True)
def _(
    colormap_ui,
    curvature_scale_ui,
    curvature_type_ui,
    curvature_vmax_ui,
    curvature_vmin_ui,
    figure_dpi_ui,
    file_selectors,
    mesh_alpha_ui,
    mesh_light_ambient_ui,
    mesh_light_azim_ui,
    mesh_light_diffuse_ui,
    mesh_light_elev_ui,
    mesh_lighting_ui,
    mo,
    point_size_ui,
    preview_mesh_curvature_button,
    preview_mesh_surface_button,
    preview_point_cloud_button,
    preview_points_curvature_button,
    principal_radius_ui,
    save_button,
    selected_cell_types_ui,
    view_azim_ui,
    view_elev_ui,
):
    mo.vstack(
        [
            selected_cell_types_ui,
            mo.md("### Manual RBC files"),
            mo.vstack(list(file_selectors.values())),
            mo.md("### Plot controls"),
            mo.hstack([principal_radius_ui, curvature_type_ui, curvature_scale_ui]),
            mo.hstack([curvature_vmin_ui, curvature_vmax_ui, colormap_ui]),
            mo.hstack([view_elev_ui, view_azim_ui]),
            mo.hstack([point_size_ui, mesh_alpha_ui, mesh_lighting_ui, figure_dpi_ui]),
            mo.hstack(
                [
                    mesh_light_elev_ui,
                    mesh_light_azim_ui,
                    mesh_light_ambient_ui,
                    mesh_light_diffuse_ui,
                ]
            ),
            mo.hstack(
                [
                    preview_mesh_surface_button,
                    preview_point_cloud_button,
                    preview_mesh_curvature_button,
                    preview_points_curvature_button,
                ]
            ),
            save_button,
        ],
        gap=1,
    )
    return


@app.cell(hide_code=True)
def _(
    DATA_DIR,
    OUTPUT_DIR,
    TRBC,
    display_label,
    file_selectors,
    ordered_cell_types,
    principal_radius_ui,
    selected_cell_types_ui,
):
    selected_cell_types = ordered_cell_types(selected_cell_types_ui.value)
    selected_file_numbers = {
        cell_type: file_selectors[cell_type].value
        for cell_type in selected_cell_types
    }

    def load_selected_rbc():
        return [
            {
                "cell_type": cell_type,
                "label": display_label(cell_type),
                "file_num": selected_file_numbers[cell_type],
                "data": TRBC(
                    file_num=selected_file_numbers[cell_type],
                    data_dir=DATA_DIR / cell_type,
                    save_dir=OUTPUT_DIR,
                    principal_radius=principal_radius_ui.value,
                ),
            }
            for cell_type in selected_cell_types
        ]

    selected_rbc = load_selected_rbc()
    return selected_cell_types, selected_file_numbers, selected_rbc


@app.cell(hide_code=True)
def _(
    OUTPUT_DIR,
    cell_count_token,
    file_token,
    lighting_token,
    parameter_token,
    selected_cell_types,
    selected_file_numbers,
    view_token,
):
    def save_figure(fig, stem, dpi):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / f"{stem}_dpi-{parameter_token(float(dpi))}.png"
        fig.savefig(
            path,
            dpi=int(dpi),
            transparent=True,
            bbox_inches="tight",
        )
        return path

    def base_rbc_stem(
        prefix,
        elevation,
        azimuth,
        point_size=None,
        lighting_preset=None,
    ):
        cell_types = selected_cell_types
        file_numbers = [
            selected_file_numbers[cell_type]
            for cell_type in cell_types
        ]
        parts = [
            prefix,
            cell_count_token(cell_types),
            f"files-{file_token(file_numbers)}",
        ]
        if point_size is not None:
            parts.append(f"pointsize-{parameter_token(float(point_size))}")
        if lighting_preset is not None:
            parts.append(lighting_token(lighting_preset))
        parts.append(view_token(elevation, azimuth))
        return "_".join(parts)

    def curvature_rbc_stem(
        prefix,
        curvature_type,
        curvature_scale,
        curvature_vmin,
        curvature_vmax,
        elevation,
        azimuth,
        point_size=None,
    ):
        curvature_part = (
            f"curvature-{curvature_type}"
            f"_scale-{parameter_token(float(curvature_scale))}"
            f"_vmin-{parameter_token(float(curvature_vmin))}"
            f"_vmax-{parameter_token(float(curvature_vmax))}"
        )
        return base_rbc_stem(
            f"{prefix}_{curvature_part}",
            elevation,
            azimuth,
            point_size=point_size,
        )

    return base_rbc_stem, curvature_rbc_stem, save_figure


@app.cell(hide_code=True)
def _(
    np,
    plot_mesh_surface,
    plt,
    selected_rbc,
    set_3d_axes_equal,
    style_3d_mesh_axis,
):
    _SLIDE_BACKGROUND = "#F5F8FC"
    _RBC_MESH_COLOR = "#C7433E"
    _RBC_POINT_COLOR = "#8E1F2F"
    _MESH_LIGHTING_PRESETS = (
        "view-aware soft",
        "view-aware contrast",
        "top soft",
        "top contrast",
        "custom",
        "fixed classic",
        "off",
    )

    def _new_panel_figure(items, dpi, panel_width=2.7, panel_height=2.7):
        if not items:
            raise ValueError("Select at least one RBC cell type.")
        fig = plt.figure(
            figsize=(panel_width * len(items), panel_height),
            dpi=int(dpi),
            constrained_layout=True,
        )
        fig.patch.set_facecolor(_SLIDE_BACKGROUND)
        axes = [
            fig.add_subplot(1, len(items), index + 1, projection="3d")
            for index in range(len(items))
        ]
        for ax in axes:
            ax.set_facecolor(_SLIDE_BACKGROUND)
        return fig, axes

    def style_panel_axis(ax, vertices, label, view):
        ax.set_title(label, fontsize=10, color="#172033", pad=0)
        set_3d_axes_equal(ax, vertices)
        ax.view_init(elev=float(view[0]), azim=float(view[1]))
        style_3d_mesh_axis(ax, show_axes=False)
        ax.set_box_aspect((1, 1, 1))

    def _spherical_direction(elevation, azimuth):
        elevation_rad = np.deg2rad(float(elevation))
        azimuth_rad = np.deg2rad(float(azimuth))
        return np.asarray(
            [
                np.cos(elevation_rad) * np.cos(azimuth_rad),
                np.cos(elevation_rad) * np.sin(azimuth_rad),
                np.sin(elevation_rad),
            ],
            dtype=float,
        )

    def _view_light_direction(view, elevation_offset=10.0, azimuth_offset=-95.0):
        light_elev = np.clip(-(float(view[0]) + elevation_offset), -85.0, 85.0)
        light_azim = float(view[1]) + azimuth_offset
        return _spherical_direction(light_elev, light_azim)

    def mesh_lighting_kwargs(
        view,
        lighting_preset,
        light_elevation=-70.0,
        light_azimuth=-60.0,
        ambient=0.58,
        diffuse=0.42,
    ):
        if lighting_preset not in _MESH_LIGHTING_PRESETS:
            raise ValueError(
                "lighting_preset must be one of "
                f"{', '.join(_MESH_LIGHTING_PRESETS)}."
            )
        if lighting_preset == "off":
            return {"add_lighting": False}
        if lighting_preset == "fixed classic":
            return {"add_lighting": True}
        if lighting_preset == "view-aware contrast":
            return {
                "add_lighting": True,
                "light_direction": _view_light_direction(
                    view,
                    elevation_offset=16.0,
                    azimuth_offset=-110.0,
                ),
                "ambient": 0.42,
                "diffuse": 0.58,
            }
        if lighting_preset == "top soft":
            return {
                "add_lighting": True,
                "light_direction": _spherical_direction(-76.0, float(view[1]) - 65.0),
                "ambient": 0.55,
                "diffuse": 0.45,
            }
        if lighting_preset == "top contrast":
            return {
                "add_lighting": True,
                "light_direction": _spherical_direction(-68.0, float(view[1]) - 85.0),
                "ambient": 0.38,
                "diffuse": 0.62,
            }
        if lighting_preset == "custom":
            return {
                "add_lighting": True,
                "light_direction": _spherical_direction(light_elevation, light_azimuth),
                "ambient": ambient,
                "diffuse": diffuse,
            }
        return {
            "add_lighting": True,
            "light_direction": _view_light_direction(view),
            "ambient": 0.58,
            "diffuse": 0.42,
        }

    def plot_rbc_mesh_surfaces(
        view,
        mesh_alpha,
        mesh_lighting,
        dpi,
        light_elevation=-70.0,
        light_azimuth=-60.0,
        light_ambient=0.58,
        light_diffuse=0.42,
    ):
        fig, axes = _new_panel_figure(selected_rbc, dpi)
        lighting_kwargs = mesh_lighting_kwargs(
            view,
            mesh_lighting,
            light_elevation=light_elevation,
            light_azimuth=light_azimuth,
            ambient=light_ambient,
            diffuse=light_diffuse,
        )
        for ax, item in zip(axes, selected_rbc):
            plot_mesh_surface(
                item["data"].mesh,
                ax=ax,
                color=_RBC_MESH_COLOR,
                alpha=float(mesh_alpha),
                view=view,
                **lighting_kwargs,
                show_axes=False,
                linewidth=0.0,
                edgecolor="none",
            )
            style_panel_axis(ax, np.asarray(item["data"].mesh.vertices), item["label"], view)
        return fig

    def plot_rbc_point_clouds(view, point_size, dpi):
        fig, axes = _new_panel_figure(selected_rbc, dpi)
        for ax, item in zip(axes, selected_rbc):
            points = np.asarray(item["data"].points)
            ax.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                s=float(point_size),
                c=_RBC_POINT_COLOR,
                alpha=0.92,
                linewidths=0,
                depthshade=True,
            )
            style_panel_axis(ax, points, item["label"], view)
        return fig

    return plot_rbc_mesh_surfaces, plot_rbc_point_clouds, style_panel_axis


@app.cell(hide_code=True)
def _(
    cm,
    colors,
    curvature_display_label,
    curvature_scale_ui,
    curvature_type_ui,
    curvature_vmax_ui,
    curvature_vmin_ui,
    np,
    plot_mesh_vertex_values,
    plt,
    selected_rbc,
    style_panel_axis,
):
    _SLIDE_BACKGROUND = "#F5F8FC"

    def scaled_curvature(item):
        return (
            np.asarray(
                item["data"].curvatures[curvature_type_ui.value],
                dtype=float,
            )
            * float(curvature_scale_ui.value)
        )

    def _validate_curvature_limits():
        vmin = float(curvature_vmin_ui.value)
        vmax = float(curvature_vmax_ui.value)
        if not vmin < vmax:
            raise ValueError("curvature_vmin must be smaller than curvature_vmax.")
        return vmin, vmax

    def plot_rbc_mesh_curvature(view, colormap, dpi):
        vmin, vmax = _validate_curvature_limits()
        fig = plt.figure(
            figsize=(2.9 * len(selected_rbc), 3.0),
            dpi=int(dpi),
            constrained_layout=True,
        )
        fig.patch.set_facecolor(_SLIDE_BACKGROUND)
        axes = [
            fig.add_subplot(1, len(selected_rbc), index + 1, projection="3d")
            for index in range(len(selected_rbc))
        ]
        for ax in axes:
            ax.set_facecolor(_SLIDE_BACKGROUND)
        for ax, item in zip(axes, selected_rbc):
            plot_mesh_vertex_values(
                item["data"].mesh,
                scaled_curvature(item),
                ax=ax,
                cmap=colormap,
                value_range=(vmin, vmax),
                colorbar=False,
                view=view,
                show_axes=False,
                linewidth=0.0,
                edgecolor="none",
            )
            style_panel_axis(
                ax,
                np.asarray(item["data"].mesh.vertices),
                item["label"],
                view,
            )
        norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
        mappable = cm.ScalarMappable(norm=norm, cmap=plt.get_cmap(colormap))
        mappable.set_array([])
        cbar = fig.colorbar(mappable, ax=axes, fraction=0.025, pad=0.01)
        cbar.set_label(curvature_display_label(curvature_type_ui.value))
        return fig

    def plot_rbc_points_curvature(view, point_size, colormap, dpi):
        vmin, vmax = _validate_curvature_limits()
        fig = plt.figure(
            figsize=(2.9 * len(selected_rbc), 3.0),
            dpi=int(dpi),
            constrained_layout=True,
        )
        fig.patch.set_facecolor(_SLIDE_BACKGROUND)
        axes = [
            fig.add_subplot(1, len(selected_rbc), index + 1, projection="3d")
            for index in range(len(selected_rbc))
        ]
        for ax in axes:
            ax.set_facecolor(_SLIDE_BACKGROUND)
        for ax, item in zip(axes, selected_rbc):
            points = np.asarray(item["data"].points)
            ax.scatter(
                points[:, 0],
                points[:, 1],
                points[:, 2],
                s=float(point_size),
                c=scaled_curvature(item),
                cmap=colormap,
                vmin=vmin,
                vmax=vmax,
                alpha=0.95,
                linewidths=0,
                depthshade=False,
            )
            style_panel_axis(ax, points, item["label"], view)
        norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
        mappable = cm.ScalarMappable(norm=norm, cmap=plt.get_cmap(colormap))
        mappable.set_array([])
        cbar = fig.colorbar(mappable, ax=axes, fraction=0.025, pad=0.01)
        cbar.set_label(curvature_display_label(curvature_type_ui.value))
        return fig

    return plot_rbc_mesh_curvature, plot_rbc_points_curvature


@app.cell(hide_code=True)
def _(
    mesh_alpha_ui,
    mesh_light_ambient_ui,
    mesh_light_azim_ui,
    mesh_light_diffuse_ui,
    mesh_light_elev_ui,
    mesh_lighting_ui,
    mo,
    plot_rbc_mesh_surfaces,
    preview_mesh_surface_button,
    view_azim_ui,
    view_elev_ui,
):
    mo.stop(
        not preview_mesh_surface_button.value,
        mo.md("Click **Generate mesh preview** to render the RBC mesh surface preview."),
    )
    _view = (view_elev_ui.value, view_azim_ui.value)
    _preview_dpi = 100

    mesh_surface_preview_fig = plot_rbc_mesh_surfaces(
        view=_view,
        mesh_alpha=mesh_alpha_ui.value,
        mesh_lighting=mesh_lighting_ui.value,
        dpi=_preview_dpi,
        light_elevation=mesh_light_elev_ui.value,
        light_azimuth=mesh_light_azim_ui.value,
        light_ambient=mesh_light_ambient_ui.value,
        light_diffuse=mesh_light_diffuse_ui.value,
    )
    mo.vstack([mo.md("### Mesh surface preview"), mesh_surface_preview_fig], gap=1)
    return


@app.cell(hide_code=True)
def _(
    mo,
    plot_rbc_point_clouds,
    point_size_ui,
    preview_point_cloud_button,
    view_azim_ui,
    view_elev_ui,
):
    mo.stop(
        not preview_point_cloud_button.value,
        mo.md("Click **Generate point preview** to render the RBC point cloud preview."),
    )
    _view = (view_elev_ui.value, view_azim_ui.value)
    _preview_dpi = 100

    point_cloud_preview_fig = plot_rbc_point_clouds(
        view=_view,
        point_size=point_size_ui.value,
        dpi=_preview_dpi,
    )
    mo.vstack([mo.md("### Point cloud preview"), point_cloud_preview_fig], gap=1)
    return


@app.cell(hide_code=True)
def _(
    colormap_ui,
    mo,
    plot_rbc_mesh_curvature,
    preview_mesh_curvature_button,
    view_azim_ui,
    view_elev_ui,
):
    mo.stop(
        not preview_mesh_curvature_button.value,
        mo.md(
            "Click **Generate mesh curvature preview** to render the RBC mesh curvature preview."
        ),
    )
    _view = (view_elev_ui.value, view_azim_ui.value)
    _preview_dpi = 100

    mesh_curvature_preview_fig = plot_rbc_mesh_curvature(
        view=_view,
        colormap=colormap_ui.value,
        dpi=_preview_dpi,
    )
    mo.vstack(
        [mo.md("### Mesh curvature preview"), mesh_curvature_preview_fig],
        gap=1,
    )
    return


@app.cell(hide_code=True)
def _(
    colormap_ui,
    mo,
    plot_rbc_points_curvature,
    point_size_ui,
    preview_points_curvature_button,
    view_azim_ui,
    view_elev_ui,
):
    mo.stop(
        not preview_points_curvature_button.value,
        mo.md(
            "Click **Generate point curvature preview** to render the RBC point curvature preview."
        ),
    )
    _view = (view_elev_ui.value, view_azim_ui.value)
    _preview_dpi = 100

    points_curvature_preview_fig = plot_rbc_points_curvature(
        view=_view,
        point_size=point_size_ui.value,
        colormap=colormap_ui.value,
        dpi=_preview_dpi,
    )
    mo.vstack(
        [mo.md("### Point curvature preview"), points_curvature_preview_fig],
        gap=1,
    )
    return


@app.cell(hide_code=True)
def _(
    base_rbc_stem,
    colormap_ui,
    curvature_rbc_stem,
    curvature_scale_ui,
    curvature_type_ui,
    curvature_vmax_ui,
    curvature_vmin_ui,
    figure_dpi_ui,
    mesh_alpha_ui,
    mesh_light_ambient_ui,
    mesh_light_azim_ui,
    mesh_light_diffuse_ui,
    mesh_light_elev_ui,
    mesh_lighting_ui,
    mo,
    plot_rbc_mesh_curvature,
    plot_rbc_mesh_surfaces,
    plot_rbc_point_clouds,
    plot_rbc_points_curvature,
    plt,
    point_size_ui,
    save_button,
    save_figure,
    view_azim_ui,
    view_elev_ui,
):
    mo.stop(
        not save_button.value,
        mo.md("No files saved yet. Click **Save PNGs** when the preview looks right."),
    )

    _view = (view_elev_ui.value, view_azim_ui.value)
    _figure_dpi = int(figure_dpi_ui.value)

    def _save_and_close(fig, stem):
        _path = save_figure(fig, stem, _figure_dpi)
        plt.close(fig)
        return _path

    _mesh_surface_path = _save_and_close(
        plot_rbc_mesh_surfaces(
            view=_view,
            mesh_alpha=mesh_alpha_ui.value,
            mesh_lighting=mesh_lighting_ui.value,
            dpi=_figure_dpi,
            light_elevation=mesh_light_elev_ui.value,
            light_azimuth=mesh_light_azim_ui.value,
            light_ambient=mesh_light_ambient_ui.value,
            light_diffuse=mesh_light_diffuse_ui.value,
        ),
        base_rbc_stem(
            "rbc_mesh",
            _view[0],
            _view[1],
            lighting_preset=mesh_lighting_ui.value,
        ),
    )
    _point_cloud_path = _save_and_close(
        plot_rbc_point_clouds(
            view=_view,
            point_size=point_size_ui.value,
            dpi=_figure_dpi,
        ),
        base_rbc_stem(
            "rbc_points",
            _view[0],
            _view[1],
            point_size=point_size_ui.value,
        ),
    )
    _mesh_curvature_path = _save_and_close(
        plot_rbc_mesh_curvature(
            view=_view,
            colormap=colormap_ui.value,
            dpi=_figure_dpi,
        ),
        curvature_rbc_stem(
            "rbc_mesh",
            curvature_type_ui.value,
            curvature_scale_ui.value,
            curvature_vmin_ui.value,
            curvature_vmax_ui.value,
            _view[0],
            _view[1],
        ),
    )
    _points_curvature_path = _save_and_close(
        plot_rbc_points_curvature(
            view=_view,
            point_size=point_size_ui.value,
            colormap=colormap_ui.value,
            dpi=_figure_dpi,
        ),
        curvature_rbc_stem(
            "rbc_points",
            curvature_type_ui.value,
            curvature_scale_ui.value,
            curvature_vmin_ui.value,
            curvature_vmax_ui.value,
            _view[0],
            _view[1],
            point_size=point_size_ui.value,
        ),
    )

    mo.vstack(
        [
            mo.md("### Saved PNGs"),
            mo.md(f"`{_mesh_surface_path}`"),
            mo.md(f"`{_point_cloud_path}`"),
            mo.md(f"`{_mesh_curvature_path}`"),
            mo.md(f"`{_points_curvature_path}`"),
        ],
        gap=0.5,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Geodesic filtration slice
    """)
    return


@app.cell(hide_code=True)
def _(RBC_CELL_TYPES, RBC_LABELS, mo):
    filtration_cell_type_options = {
        f"{cell_type}  {RBC_LABELS[cell_type]}": cell_type
        for cell_type in RBC_CELL_TYPES
    }
    filtration_cell_type_ui = mo.ui.dropdown(
        options=filtration_cell_type_options,
        value="0.00_discocyte  Discocyte",
        label="RBC cell type",
    )
    return (filtration_cell_type_ui,)


@app.cell(hide_code=True)
def _(DEFAULT_RBC_FILES, RBC_FILE_OPTIONS, filtration_cell_type_ui, mo):
    filtration_file_number_ui = mo.ui.dropdown(
        options=RBC_FILE_OPTIONS[filtration_cell_type_ui.value],
        value=DEFAULT_RBC_FILES[filtration_cell_type_ui.value],
        label="RBC file",
    )
    return (filtration_file_number_ui,)


@app.cell(hide_code=True)
def _(CURVATURE_TYPES, mo):
    filtration_radius_ui = mo.ui.slider(
        start=0,
        stop=100,
        step=1,
        value=10,
        label="radius r",
    )
    filtration_curvature_threshold_ui = mo.ui.number(
        start=-10000,
        stop=10000,
        step=1,
        value=0,
        label="curvature c",
    )
    filtration_type_ui = mo.ui.dropdown(
        options=["superlevel", "sublevel"],
        value="sublevel",
        label="filtration type",
    )
    filtration_curvature_type_ui = mo.ui.dropdown(
        options=list(CURVATURE_TYPES),
        value="mean",
        label="curvature type",
    )
    preview_filtration_points_button = mo.ui.run_button(
        label="Generate filtration points preview",
        tooltip="Generate only the geodesic filtration point curvature preview.",
    )
    preview_filtration_slice_button = mo.ui.run_button(
        label="Generate filtration slice preview",
        tooltip="Generate only the geodesic filtration slice preview.",
    )
    save_filtration_button = mo.ui.run_button(
        label="Save filtration PNGs",
        kind="success",
        tooltip="Save the current geodesic filtration preview as PNG files.",
    )
    return (
        filtration_curvature_threshold_ui,
        filtration_curvature_type_ui,
        filtration_radius_ui,
        filtration_type_ui,
        preview_filtration_points_button,
        preview_filtration_slice_button,
        save_filtration_button,
    )


@app.cell(hide_code=True)
def _(
    colormap_ui,
    figure_dpi_ui,
    filtration_cell_type_ui,
    filtration_curvature_threshold_ui,
    filtration_curvature_type_ui,
    filtration_file_number_ui,
    filtration_radius_ui,
    filtration_type_ui,
    mo,
    point_size_ui,
    preview_filtration_points_button,
    preview_filtration_slice_button,
    save_filtration_button,
    view_azim_ui,
    view_elev_ui,
):
    mo.vstack(
        [
            mo.hstack([filtration_cell_type_ui, filtration_file_number_ui]),
            mo.hstack(
                [
                    filtration_radius_ui,
                    filtration_curvature_threshold_ui,
                    filtration_type_ui,
                    filtration_curvature_type_ui,
                ]
            ),
            mo.hstack([view_elev_ui, view_azim_ui]),
            mo.hstack([point_size_ui, colormap_ui, figure_dpi_ui]),
            mo.hstack(
                [preview_filtration_points_button, preview_filtration_slice_button]
            ),
            save_filtration_button,
        ],
        gap=1,
    )
    return


@app.cell(hide_code=True)
def _(
    DATA_DIR,
    OUTPUT_DIR,
    PresetFiltrationSpecifications,
    TFiltration,
    TRBC,
    display_label,
    filtration_cell_type_ui,
    filtration_curvature_type_ui,
    filtration_file_number_ui,
    filtration_type_ui,
    principal_radius_ui,
):
    filtration_cell_type = filtration_cell_type_ui.value
    filtration_file_number = filtration_file_number_ui.value
    filtration_rbc = {
        "cell_type": filtration_cell_type,
        "label": display_label(filtration_cell_type),
        "file_num": filtration_file_number,
        "data": TRBC(
            file_num=filtration_file_number,
            data_dir=DATA_DIR / filtration_cell_type,
            save_dir=OUTPUT_DIR,
            principal_radius=principal_radius_ui.value,
        ),
    }
    filtration_specification = PresetFiltrationSpecifications(
        distance_filtration="geodesic",
        curvature_type=filtration_curvature_type_ui.value,
        curvature_filtration=filtration_type_ui.value,
    ).get(data_type="RBC")
    geodesic_filtration = TFiltration(
        t_bio_data=filtration_rbc["data"],
        filtration_specification=filtration_specification,
    )
    return (
        filtration_cell_type,
        filtration_file_number,
        filtration_rbc,
        filtration_specification,
        geodesic_filtration,
    )


@app.cell(hide_code=True)
def _(
    cm,
    colors,
    curvature_display_label,
    curvature_vmax_ui,
    curvature_vmin_ui,
    filtration_curvature_type_ui,
    filtration_specification,
    np,
    plt,
    style_panel_axis,
):
    _FILTRATION_BACKGROUND = "#F5F8FC"

    def _validate_filtration_thresholds(radius_threshold, curvature_threshold):
        radius_threshold = float(radius_threshold)
        curvature_threshold = float(curvature_threshold)
        if not np.isfinite(radius_threshold) or not np.isfinite(curvature_threshold):
            raise ValueError("radius r and curvature c must be finite.")
        if radius_threshold < 0:
            raise ValueError("radius r must be nonnegative.")
        return radius_threshold, curvature_threshold

    def _scaled_filtration_curvature(item):
        return (
            np.asarray(
                item["data"].curvatures[filtration_curvature_type_ui.value],
                dtype=float,
            )
            * float(filtration_specification.scale_curvature)
        )

    def _filtration_curvature_limits(values):
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            raise ValueError("curvature values must contain at least one finite value.")
        return tuple(np.percentile(finite, [2, 98]))

    def plot_filtration_point_curvature(item, view, point_size, colormap, dpi):
        points = np.asarray(item["data"].points)
        curvature_values = _scaled_filtration_curvature(item)
        vmin = curvature_vmin_ui.value
        vmax = curvature_vmax_ui.value
        fig = plt.figure(figsize=(5.3, 4), dpi=int(dpi), constrained_layout=True)
        fig.patch.set_facecolor(_FILTRATION_BACKGROUND)
        ax = fig.add_subplot(111, projection="3d")
        ax.set_facecolor(_FILTRATION_BACKGROUND)
        ax.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            s=float(point_size),
            c=curvature_values,
            cmap=colormap,
            vmin=vmin,
            vmax=vmax,
            alpha=0.95,
            linewidths=0,
            depthshade=False,
        )
        style_panel_axis(ax, points, item["label"], view)
        norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
        mappable = cm.ScalarMappable(norm=norm, cmap=plt.get_cmap(colormap))
        mappable.set_array([])
        cbar = fig.colorbar(mappable, ax=ax, fraction=0.045, pad=0.02, shrink=0.72)
        cbar.set_label(
            f"{curvature_display_label(filtration_curvature_type_ui.value)} "
        )
        return fig

    def plot_geodesic_filtration_slice(
        filtration,
        view,
        radius_threshold,
        curvature_threshold,
        dpi,
        ax=None,
        title=None,
    ):
        radius_threshold, curvature_threshold = _validate_filtration_thresholds(
            radius_threshold,
            curvature_threshold,
        )
        if ax is None:
            fig = plt.figure(figsize=(4, 4), dpi=int(dpi), constrained_layout=True)
            fig.patch.set_facecolor(_FILTRATION_BACKGROUND)
            ax = fig.add_subplot(111, projection="3d")
            ax.set_facecolor(_FILTRATION_BACKGROUND)
        else:
            fig = ax.get_figure()
        fig, ax, counts = filtration.plot(
            radius_threshold=radius_threshold,
            curvature_threshold=curvature_threshold,
            ax=ax,
            view=view,
            show_axes=False,
            show_context_mesh=True,
            context_color="#A8B4C2",
            context_alpha=0.18,
            vertex_size=0.7,
            vertex_color="#7f1d1d",
            vertex_alpha=0.8,
            edge_color="#2563eb",
            edge_alpha=0.7,
            edge_width=0.25,
            triangle_color="#f97316",
            triangle_alpha=0.4,
            title="" if title is None else title,
        )
        return fig

    return plot_filtration_point_curvature, plot_geodesic_filtration_slice


@app.cell(hide_code=True)
def _(
    colormap_ui,
    filtration_rbc,
    mo,
    plot_filtration_point_curvature,
    point_size_ui,
    preview_filtration_points_button,
    view_azim_ui,
    view_elev_ui,
):
    mo.stop(
        not preview_filtration_points_button.value,
        mo.md(
            "Click **Generate filtration points preview** to render the point curvature preview."
        ),
    )
    _filtration_view = (view_elev_ui.value, view_azim_ui.value)
    _filtration_preview_dpi = 100
    filtration_point_preview_fig = plot_filtration_point_curvature(
        filtration_rbc,
        view=_filtration_view,
        point_size=point_size_ui.value,
        colormap=colormap_ui.value,
        dpi=_filtration_preview_dpi,
    )
    mo.vstack(
        [
            mo.md("#### Geodesic filtration point preview"),
            filtration_point_preview_fig,
        ],
        gap=1,
    )
    return


@app.cell(hide_code=True)
def _(
    filtration_curvature_threshold_ui,
    filtration_radius_ui,
    geodesic_filtration,
    mo,
    plot_geodesic_filtration_slice,
    preview_filtration_slice_button,
    view_azim_ui,
    view_elev_ui,
):
    mo.stop(
        not preview_filtration_slice_button.value,
        mo.md(
            "Click **Generate filtration slice preview** to render the geodesic filtration slice."
        ),
    )
    _filtration_view = (view_elev_ui.value, view_azim_ui.value)
    _filtration_preview_dpi = 100
    filtration_slice_preview_fig = plot_geodesic_filtration_slice(
        geodesic_filtration,
        view=_filtration_view,
        radius_threshold=filtration_radius_ui.value,
        curvature_threshold=filtration_curvature_threshold_ui.value,
        dpi=_filtration_preview_dpi,
    )
    mo.vstack(
        [
            mo.md("#### Geodesic filtration slice preview"),
            filtration_slice_preview_fig,
        ],
        gap=1,
    )
    return


@app.cell(hide_code=True)
def _(
    colormap_ui,
    figure_dpi_ui,
    filtration_cell_type,
    filtration_curvature_threshold_ui,
    filtration_curvature_type_ui,
    filtration_file_number,
    filtration_radius_ui,
    filtration_rbc,
    filtration_specification,
    filtration_type_ui,
    geodesic_filtration,
    mo,
    parameter_token,
    plot_filtration_point_curvature,
    plot_geodesic_filtration_slice,
    plt,
    point_size_ui,
    principal_radius_ui,
    save_figure,
    save_filtration_button,
    view_azim_ui,
    view_elev_ui,
    view_token,
):
    mo.stop(
        not save_filtration_button.value,
        mo.md(
            "No filtration files saved yet. Click **Save filtration PNGs** when the preview looks right."
        ),
    )

    _filtration_view = (view_elev_ui.value, view_azim_ui.value)
    _filtration_dpi = int(figure_dpi_ui.value)

    def _filtration_stem(prefix, point_size=None):
        parts = [
            prefix,
            f"cell-{parameter_token(filtration_cell_type)}",
            f"file-{parameter_token(filtration_file_number)}",
            f"principal-radius-{parameter_token(float(principal_radius_ui.value))}",
            f"r-{parameter_token(float(filtration_radius_ui.value))}",
            f"c-{parameter_token(float(filtration_curvature_threshold_ui.value))}",
            f"filtration-{parameter_token(filtration_type_ui.value)}",
            f"curvature-{parameter_token(filtration_curvature_type_ui.value)}",
            f"scale-{parameter_token(float(filtration_specification.scale_curvature))}",
        ]
        if point_size is not None:
            parts.append(f"pointsize-{parameter_token(float(point_size))}")
        parts.append(view_token(_filtration_view[0], _filtration_view[1]))
        return "_".join(parts)

    def _save_and_close(fig, stem):
        _path = save_figure(fig, stem, _filtration_dpi)
        plt.close(fig)
        return _path

    _filtration_points_path = _save_and_close(
        plot_filtration_point_curvature(
            filtration_rbc,
            view=_filtration_view,
            point_size=point_size_ui.value,
            colormap=colormap_ui.value,
            dpi=_filtration_dpi,
        ),
        _filtration_stem(
            "rbc_points_geodesic_filtration_curvature",
            point_size=point_size_ui.value,
        ),
    )
    _filtration_slice_path = _save_and_close(
        plot_geodesic_filtration_slice(
            geodesic_filtration,
            view=_filtration_view,
            radius_threshold=filtration_radius_ui.value,
            curvature_threshold=filtration_curvature_threshold_ui.value,
            dpi=_filtration_dpi,
        ),
        _filtration_stem("rbc_geodesic_filtration_slice"),
    )

    mo.vstack(
        [
            mo.md("#### Saved geodesic filtration PNGs"),
            mo.md(f"`{_filtration_points_path}`"),
            mo.md(f"`{_filtration_slice_path}`"),
        ],
        gap=0.5,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    #### Geodesic filtration grid
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    filtration_grid_radii_ui = mo.ui.text_area(
        value="0, 5, 10, 20",
        rows=2,
        label="Radius values",
        full_width=True,
    )
    filtration_grid_curvatures_ui = mo.ui.text_area(
        value="-20, -10, 0, 10",
        rows=2,
        label="Curvature values",
        full_width=True,
    )
    preview_filtration_grid_button = mo.ui.run_button(
        label="Generate filtration grid preview",
        tooltip="Generate only the geodesic filtration grid preview.",
    )
    save_filtration_grid_button = mo.ui.run_button(
        label="Save filtration grid PNG",
        kind="success",
        tooltip="Save the current geodesic filtration grid as a PNG file.",
    )
    return (
        filtration_grid_curvatures_ui,
        filtration_grid_radii_ui,
        preview_filtration_grid_button,
        save_filtration_grid_button,
    )


@app.cell(hide_code=True)
def _(
    filtration_grid_curvatures_ui,
    filtration_grid_radii_ui,
    mo,
    preview_filtration_grid_button,
    save_filtration_grid_button,
):
    mo.vstack(
        [
            mo.hstack([filtration_grid_radii_ui, filtration_grid_curvatures_ui]),
            preview_filtration_grid_button,
            save_filtration_grid_button,
        ],
        gap=1,
    )
    return


@app.cell(hide_code=True)
def _(
    base_landscape_vectorization_specification,
    landscape_curvature_max_ui,
    landscape_curvature_min_ui,
    landscape_radius_max_ui,
    landscape_radius_min_ui,
    np,
):
    def _validated_landscape_range(min_value, max_value, label):
        min_value = float(min_value)
        max_value = float(max_value)
        if not np.isfinite(min_value) or not np.isfinite(max_value):
            raise ValueError(f"Landscape {label} range values must be finite.")
        if max_value <= min_value:
            raise ValueError(
                f"Landscape {label} max must be greater than {label} min."
            )
        return min_value, max_value

    _landscape_distance_range = _validated_landscape_range(
        landscape_radius_min_ui.value,
        landscape_radius_max_ui.value,
        "radius",
    )
    _landscape_curvature_range = _validated_landscape_range(
        landscape_curvature_min_ui.value,
        landscape_curvature_max_ui.value,
        "curvature",
    )
    landscape_vectorization_specification = type(
        base_landscape_vectorization_specification
    )(
        degrees=list(base_landscape_vectorization_specification.degrees),
        max_levels=list(base_landscape_vectorization_specification.max_levels),
        distance_range=_landscape_distance_range,
        curvature_range=_landscape_curvature_range,
        resolution=tuple(base_landscape_vectorization_specification.resolution),
    )
    return (landscape_vectorization_specification,)


@app.cell(hide_code=True)
def _(
    landscape_curvature_max_ui,
    landscape_curvature_min_ui,
    landscape_radius_max_ui,
    landscape_radius_min_ui,
    mo,
):
    _radius_min = float(landscape_radius_min_ui.value)
    _radius_max = float(landscape_radius_max_ui.value)
    _curvature_min = float(landscape_curvature_min_ui.value)
    _curvature_max = float(landscape_curvature_max_ui.value)
    if _radius_max <= _radius_min:
        _radius_max = _radius_min + 0.5
    if _curvature_max <= _curvature_min:
        _curvature_max = _curvature_min + 0.5
    landscape_radius_ui = mo.ui.slider(
        start=_radius_min,
        stop=_radius_max,
        step=0.5,
        value=min(max(10.0, _radius_min), _radius_max),
        label="landscape radius r",
    )
    landscape_curvature_threshold_ui = mo.ui.slider(
        start=_curvature_min,
        stop=_curvature_max,
        step=0.5,
        value=min(max(0.0, _curvature_min), _curvature_max),
        label="landscape curvature c",
    )
    return landscape_curvature_threshold_ui, landscape_radius_ui


@app.cell(hide_code=True)
def _(np, re):
    def parse_filtration_grid_values(text, label):
        tokens = [
            token
            for token in re.split(r"[\s,;]+", str(text).strip())
            if token
        ]
        if not tokens:
            raise ValueError(f"Provide at least one {label} value.")
        values = np.asarray([float(token) for token in tokens], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"All {label} values must be finite.")
        return values

    def filtration_grid_values(radii_text, curvatures_text):
        radii = parse_filtration_grid_values(radii_text, "radius")
        curvatures = parse_filtration_grid_values(curvatures_text, "curvature")
        if np.any(radii < 0):
            raise ValueError("All radius values must be nonnegative.")
        return radii.tolist(), sorted(curvatures.tolist(), reverse=True)

    return (filtration_grid_values,)


@app.cell(hide_code=True)
def _(
    filtration_grid_curvatures_ui,
    filtration_grid_radii_ui,
    filtration_grid_values,
):
    selected_filtration_grid_radii, selected_filtration_grid_curvatures = filtration_grid_values(
        filtration_grid_radii_ui.value,
        filtration_grid_curvatures_ui.value,
    )
    return selected_filtration_grid_curvatures, selected_filtration_grid_radii


@app.cell(hide_code=True)
def _(curvature_type_ui, plt):
    _FILTRATION_GRID_BACKGROUND = "#F5F8FC"

    def plot_geodesic_filtration_grid(
        filtration,
        radii,
        curvatures,
        view,
        dpi,
    ):
        if not radii:
            raise ValueError("Provide at least one radius value.")
        if not curvatures:
            raise ValueError("Provide at least one Curvature value.")
        columns = len(radii)
        rows = len(curvatures)
        fig, axes = plt.subplots(
            ncols=columns,
            nrows=rows,
            figsize=(2.0 * columns, 2.0 * rows),
            dpi=int(dpi),
            constrained_layout=True,
            squeeze=False,
            subplot_kw={"projection": "3d"},
        )
        fig.patch.set_facecolor(_FILTRATION_GRID_BACKGROUND)
        for ax in axes.flat:
            ax.set_facecolor(_FILTRATION_GRID_BACKGROUND)

        for row_index, curvature_threshold in enumerate(curvatures):
            for column_index, radius_threshold in enumerate(radii):
                ax = axes[row_index, column_index]
                fig, ax, _counts = filtration.plot(
                    radius_threshold=radius_threshold,
                    curvature_threshold=curvature_threshold,
                    ax=ax,
                    view=view,
                    show_axes=False,
                    show_context_mesh=True,
                    context_color="#A8B4C2",
                    context_alpha=0.18,
                    vertex_size=0.3,
                    vertex_color="#7f1d1d",
                    vertex_alpha=0.4,
                    edge_color="#2563eb",
                    edge_alpha=0.7,
                    edge_width=0.2,
                    triangle_color="#f97316",
                    triangle_alpha=0.4,
                    title="",
                )
                if row_index == 0:
                    ax.set_title(
                        f"radius = {radius_threshold:g}",
                        fontsize=10,
                        color="#172033",
                    )
                if column_index == 0:
                    ax.text2D(
                        -0.08,
                        0.5,
                        f"{curvature_type_ui.value} curvature = {curvature_threshold:g}",
                        transform=ax.transAxes,
                        rotation=90,
                        va="center",
                        ha="center",
                        fontsize=10,
                        color="#172033",
                    )

        return fig

    return (plot_geodesic_filtration_grid,)


@app.cell(hide_code=True)
def _(
    geodesic_filtration,
    mo,
    plot_geodesic_filtration_grid,
    preview_filtration_grid_button,
    selected_filtration_grid_curvatures,
    selected_filtration_grid_radii,
    view_azim_ui,
    view_elev_ui,
):
    mo.stop(
        not preview_filtration_grid_button.value,
        mo.md("Click **Generate filtration grid preview** to render the grid."),
    )
    _filtration_grid_view = (view_elev_ui.value, view_azim_ui.value)
    filtration_grid_preview_fig = plot_geodesic_filtration_grid(
        geodesic_filtration,
        radii=selected_filtration_grid_radii,
        curvatures=selected_filtration_grid_curvatures,
        view=_filtration_grid_view,
        dpi=100,
    )
    mo.vstack(
        [
            mo.md("##### Filtration grid preview"),
            filtration_grid_preview_fig,
        ],
        gap=1,
    )
    return


@app.cell(hide_code=True)
def _(
    figure_dpi_ui,
    filtration_cell_type,
    filtration_curvature_type_ui,
    filtration_file_number,
    filtration_specification,
    filtration_type_ui,
    geodesic_filtration,
    mo,
    parameter_token,
    plot_geodesic_filtration_grid,
    plt,
    principal_radius_ui,
    save_figure,
    save_filtration_grid_button,
    selected_filtration_grid_curvatures,
    selected_filtration_grid_radii,
    view_azim_ui,
    view_elev_ui,
    view_token,
):
    mo.stop(
        not save_filtration_grid_button.value,
        mo.md(
            "No filtration grid saved yet. Click **Save filtration grid PNG** when the grid looks right."
        ),
    )

    _filtration_grid_view = (view_elev_ui.value, view_azim_ui.value)
    _filtration_grid_dpi = int(figure_dpi_ui.value)

    _radii_part = "-".join(
        parameter_token(float(radius_threshold))
        for radius_threshold in selected_filtration_grid_radii
    )
    _curvatures_part = "-".join(
        parameter_token(float(curvature_threshold))
        for curvature_threshold in selected_filtration_grid_curvatures
    )
    _grid_stem = "_".join(
        [
            "rbc_geodesic_filtration_grid",
            f"cell-{parameter_token(filtration_cell_type)}",
            f"file-{parameter_token(filtration_file_number)}",
            f"principal-radius-{parameter_token(float(principal_radius_ui.value))}",
            f"radii-{_radii_part}",
            f"curvatures-{_curvatures_part}",
            f"filtration-{parameter_token(filtration_type_ui.value)}",
            f"curvature-{parameter_token(filtration_curvature_type_ui.value)}",
            f"scale-{parameter_token(float(filtration_specification.scale_curvature))}",
            view_token(_filtration_grid_view[0], _filtration_grid_view[1]),
        ]
    )

    _filtration_grid_fig = plot_geodesic_filtration_grid(
        geodesic_filtration,
        radii=selected_filtration_grid_radii,
        curvatures=selected_filtration_grid_curvatures,
        view=_filtration_grid_view,
        dpi=_filtration_grid_dpi,
    )
    _filtration_grid_path = save_figure(
        _filtration_grid_fig,
        _grid_stem,
        _filtration_grid_dpi,
    )
    plt.close(_filtration_grid_fig)

    mo.vstack(
        [
            mo.md("##### Saved geodesic filtration grid PNG"),
            mo.md(f"`{_filtration_grid_path}`"),
        ],
        gap=0.5,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Persistence landscape vectorization
    """)
    return


@app.cell(hide_code=True)
def _(base_landscape_vectorization_specification, mo):
    _distance_min, _distance_max = base_landscape_vectorization_specification.distance_range
    _curvature_min, _curvature_max = base_landscape_vectorization_specification.curvature_range
    landscape_radius_min_ui = mo.ui.number(
        start=0,
        stop=10000,
        step=0.5,
        value=0,
        label="radius min",
    )
    landscape_radius_max_ui = mo.ui.number(
        start=0,
        stop=10000,
        step=0.5,
        value=50,
        label="radius max",
    )
    landscape_curvature_min_ui = mo.ui.number(
        start=-100000,
        stop=100000,
        step=0.5,
        value=-40,
        label="curvature min",
    )
    landscape_curvature_max_ui = mo.ui.number(
        start=-100000,
        stop=100000,
        step=0.5,
        value=20,
        label="curvature max",
    )
    landscape_degree_options = {"H0": 0, "H1": 1, "H2": 2}
    landscape_degrees_ui = mo.ui.multiselect(
        options=landscape_degree_options,
        value=list(landscape_degree_options.keys()),
        label="plotted degrees",
    )
    landscape_levels_ui = mo.ui.text(
        value="0, 1, 2",
        label="plotted levels",
    )
    landscape_colormap_ui = mo.ui.dropdown(
        options=["viridis", "magma", "plasma", "inferno", "cividis"],
        value="plasma",
        label="landscape colormap",
    )
    landscape_vmax_ui = mo.ui.number(
        start=0,
        stop=100000,
        step=0.1,
        value=15,
        label="landscape vmax (0 = auto)",
    )
    compute_landscape_button = mo.ui.run_button(
        label="Compute landscapes",
        tooltip="Load existing landscape arrays, or compute them in memory from an existing bimodule.",
    )
    preview_landscape_button = mo.ui.run_button(
        label="Generate landscape preview",
        tooltip="Render a static filtration and persistence landscape preview from loaded files.",
    )
    save_landscape_button = mo.ui.run_button(
        label="Save landscape PNG",
        kind="success",
        tooltip="Save the current persistence landscape figure as a PNG file.",
    )
    return (
        compute_landscape_button,
        landscape_colormap_ui,
        landscape_curvature_max_ui,
        landscape_curvature_min_ui,
        landscape_degrees_ui,
        landscape_levels_ui,
        landscape_radius_max_ui,
        landscape_radius_min_ui,
        landscape_vmax_ui,
        preview_landscape_button,
        save_landscape_button,
    )


@app.cell(hide_code=True)
def _(
    compute_landscape_button,
    landscape_colormap_ui,
    landscape_curvature_max_ui,
    landscape_curvature_min_ui,
    landscape_curvature_threshold_ui,
    landscape_degrees_ui,
    landscape_levels_ui,
    landscape_radius_max_ui,
    landscape_radius_min_ui,
    landscape_radius_ui,
    landscape_vmax_ui,
    mo,
    preview_landscape_button,
    save_landscape_button,
):
    mo.vstack(
        [
            mo.hstack([landscape_radius_ui, landscape_curvature_threshold_ui]),
            mo.hstack(
                [
                    landscape_radius_min_ui,
                    landscape_radius_max_ui,
                    landscape_curvature_min_ui,
                    landscape_curvature_max_ui,
                ]
            ),
            mo.hstack([landscape_degrees_ui, landscape_levels_ui]),
            mo.hstack([landscape_colormap_ui, landscape_vmax_ui]),
            mo.hstack(
                [
                    compute_landscape_button,
                    preview_landscape_button,
                    save_landscape_button,
                ]
            ),
        ],
        gap=1,
    )
    return


@app.cell(hide_code=True)
def _(np, re):
    def parse_landscape_levels(text):
        tokens = [
            token
            for token in re.split(r"[\s,;]+", str(text).strip())
            if token
        ]
        if not tokens:
            raise ValueError("Provide at least one landscape level.")
        levels = [int(token) for token in tokens]
        if any(level < 0 for level in levels):
            raise ValueError("Landscape levels must be nonnegative integers.")
        return list(dict.fromkeys(levels))

    def selected_landscape_plot_values(degrees, levels_text):
        selected_degrees = [int(degree) for degree in degrees]
        if not selected_degrees:
            raise ValueError("Select at least one landscape degree.")
        selected_levels = parse_landscape_levels(levels_text)
        if not np.all(np.isfinite(selected_degrees + selected_levels)):
            raise ValueError("Landscape degrees and levels must be finite.")
        return selected_degrees, selected_levels

    return (selected_landscape_plot_values,)


@app.cell(hide_code=True)
def _(
    landscape_degrees_ui,
    landscape_levels_ui,
    selected_landscape_plot_values,
):
    selected_landscape_degrees, selected_landscape_levels = selected_landscape_plot_values(
        landscape_degrees_ui.value,
        landscape_levels_ui.value,
    )
    return selected_landscape_degrees, selected_landscape_levels


@app.cell(hide_code=True)
def _(
    PresetVectorizationSpecifications,
    filtration_curvature_type_ui,
    filtration_specification,
):
    base_landscape_vectorization_specification = PresetVectorizationSpecifications(
        "landscapes"
    ).get(
        curvature_type=filtration_curvature_type_ui.value,
        distance_filtration=filtration_specification.distance_filtration,
        curvature_scaling=filtration_specification.scale_curvature,
        data_type="RBC",
    )
    return (base_landscape_vectorization_specification,)


@app.cell(hide_code=True)
def _(
    LANDSCAPE_OUTPUT_BASE_DIR,
    Routine,
    TMPH,
    TMPHSpecification,
    TVectorize,
    filtration_cell_type,
    geodesic_filtration,
    landscape_vectorization_specification,
):
    class _LandscapeBioDataProxy:
        def __init__(self, source, save_dir):
            self.__dict__.update(source.__dict__)
            self.save_dir = save_dir

    class _LandscapeFiltrationProxy:
        def __init__(self, source, save_dir):
            self.t_bio_data = _LandscapeBioDataProxy(source.t_bio_data, save_dir)
            self.filtration_specification = source.filtration_specification
            self.filtration = source.filtration

    def _landscape_artifact_dir():
        return (
            LANDSCAPE_OUTPUT_BASE_DIR
            / filtration_cell_type
            / geodesic_filtration.filtration_specification.name()
        )

    def _new_landscape_filtration():
        return _LandscapeFiltrationProxy(
            geodesic_filtration,
            _landscape_artifact_dir(),
        )

    def _new_landscape_mph(routine):
        return TMPH(
            t_filtration=_new_landscape_filtration(),
            mph_specification=TMPHSpecification(
                degrees=list(landscape_vectorization_specification.degrees),
                compute_targets="bimod",
            ),
            routine=routine,
        )

    def _new_landscape_vectorize(t_mph, routine):
        return TVectorize(
            t_mph=t_mph,
            vectorization_specification=landscape_vectorization_specification,
            routine=routine,
        )

    def _landscape_expected_paths(t_vectorize):
        t_bio_data = t_vectorize.t_mph.t_filtration.t_bio_data
        return {
            "bimod": t_bio_data.save_dir / f"{t_bio_data.file_num}_bimod.pkl",
            "landscapes": t_bio_data.save_dir
            / f"{t_vectorize._vectorization_filename('mpl')}.npz",
        }

    def build_landscape_vectorization_state(*, compute_from_existing=False):
        noop = Routine(
            do_compute=False,
            do_save=False,
            do_load=False,
            do_plot=False,
        )
        state = {
            "t_vectorize": None,
            "paths": {},
            "loaded_mph": False,
            "loaded_landscapes": False,
            "computed": False,
            "messages": [],
        }

        t_mph = _new_landscape_mph(noop)
        t_vectorize = _new_landscape_vectorize(t_mph, noop)
        state["t_vectorize"] = t_vectorize
        state["paths"] = _landscape_expected_paths(t_vectorize)

        try:
            t_vectorize.computed = t_vectorize.load()
            state["loaded_landscapes"] = t_vectorize.computed is not None
        except Exception as exc:
            state["messages"].append(
                f"Could not load landscape arrays: {type(exc).__name__}: {exc}"
            )

        if not state["loaded_landscapes"]:
            state["messages"].append(
                "No matching landscape arrays were loaded. They may be missing or stale for the current RBC, filtration, curvature type, scale, or vectorization range."
            )
            try:
                t_mph.load()
                missing_degrees = [
                    degree
                    for degree in landscape_vectorization_specification.degrees
                    if degree not in t_mph.computed_bimods
                ]
                if missing_degrees:
                    raise ValueError(
                        f"Loaded bimodule file is missing degrees {missing_degrees}."
                    )
                state["loaded_mph"] = True
            except FileNotFoundError as exc:
                state["messages"].append(str(exc))
            except Exception as exc:
                state["messages"].append(
                    f"Could not load MPH bimodules: {type(exc).__name__}: {exc}"
                )
            if state["loaded_mph"]:
                try:
                    t_vectorize.computed = t_vectorize.compute()
                    state["loaded_landscapes"] = t_vectorize.computed is not None
                    state["computed"] = state["loaded_landscapes"]
                    state["messages"].append(
                        "Loaded existing MPH bimodules from outputs/rbc and computed matching landscape arrays in memory without saving them."
                    )
                except Exception as exc:
                    state["messages"].append(
                        f"Loaded MPH bimodules from outputs/rbc, but landscape computation failed: {type(exc).__name__}: {exc}"
                    )
            else:
                state["messages"].append(
                    "Cannot compute landscapes because neither a matching landscape array nor a matching bimodule exists in outputs/rbc."
                )
        return state

    return (build_landscape_vectorization_state,)


@app.cell(hide_code=True)
def _(build_landscape_vectorization_state):
    loaded_landscape_vectorization_state = build_landscape_vectorization_state(
        compute_from_existing=False
    )
    return (loaded_landscape_vectorization_state,)


@app.cell(hide_code=True)
def _(build_landscape_vectorization_state, compute_landscape_button):
    if compute_landscape_button.value:
        computed_landscape_vectorization_state = build_landscape_vectorization_state(
            compute_from_existing=True
        )
    else:
        computed_landscape_vectorization_state = None
    return (computed_landscape_vectorization_state,)


@app.cell(hide_code=True)
def _(
    computed_landscape_vectorization_state,
    loaded_landscape_vectorization_state,
):
    if computed_landscape_vectorization_state is not None:
        landscape_vectorization_state = computed_landscape_vectorization_state
    else:
        landscape_vectorization_state = loaded_landscape_vectorization_state
    return (landscape_vectorization_state,)


@app.cell(hide_code=True)
def _(landscape_vectorization_state, mo):
    _landscape_status_lines = []
    _landscape_paths = landscape_vectorization_state.get("paths", {})
    if _landscape_paths:
        _landscape_status_lines.extend(
            [
                f"- MPH bimodules: `{_landscape_paths['bimod']}`",
                f"- Landscape arrays: `{_landscape_paths['landscapes']}`",
            ]
        )
    _landscape_status_lines.extend(
        f"- {message}" for message in landscape_vectorization_state["messages"]
    )
    if landscape_vectorization_state["loaded_landscapes"]:
        _landscape_status_lines.append("- Landscape arrays are available for plotting.")
    mo.md("\n".join(_landscape_status_lines))
    return


@app.cell(hide_code=True)
def _(colors, np, plot_geodesic_filtration_slice, plt):
    _LANDSCAPE_BACKGROUND = "#F5F8FC"

    def _landscape_grid_values(specification):
        resolution = tuple(int(value) for value in specification.resolution)
        radius_values = np.linspace(
            float(specification.distance_range[0]),
            float(specification.distance_range[1]),
            resolution[0],
        )
        curvature_values = np.linspace(
            float(specification.curvature_range[0]),
            float(specification.curvature_range[1]),
            resolution[1],
        )
        return radius_values, curvature_values

    def _display_landscape_array(values, curvature_filtration):
        display_values = np.asarray(values, dtype=float).T
        if curvature_filtration == "superlevel":
            display_values = np.flipud(display_values)
        return display_values

    def _nearest_landscape_value(
        values,
        radius_values,
        curvature_values,
        radius_threshold,
        curvature_threshold,
    ):
        radius_index = int(
            np.argmin(np.abs(radius_values - float(radius_threshold)))
        )
        curvature_index = int(
            np.argmin(np.abs(curvature_values - float(curvature_threshold)))
        )
        return float(np.asarray(values, dtype=float)[radius_index, curvature_index])

    def landscape_point_range_message(
        vectorization_specification,
        radius_threshold,
        curvature_threshold,
    ):
        radius_values, curvature_values = _landscape_grid_values(
            vectorization_specification
        )
        radius_threshold = float(radius_threshold)
        curvature_threshold = float(curvature_threshold)
        if not (
            radius_values[0] <= radius_threshold <= radius_values[-1]
            and curvature_values[0] <= curvature_threshold <= curvature_values[-1]
        ):
            return (
                "The selected `(r, c)` pair is outside the landscape vectorization range. "
                f"Use r in [{radius_values[0]:g}, {radius_values[-1]:g}] and "
                f"c in [{curvature_values[0]:g}, {curvature_values[-1]:g}], or "
                "select a vectorization range that includes this point."
            )
        return None

    def _landscape_arrays_for_plot(t_vectorize, selected_degrees, selected_levels):
        if t_vectorize is None or t_vectorize.computed is None:
            raise ValueError("Load or compute landscape arrays before plotting.")
        arrays = {}
        for degree in selected_degrees:
            key = f"landscape_degree_{int(degree)}"
            if key not in t_vectorize.computed:
                raise ValueError(f"Missing landscape array {key!r}.")
            degree_arrays = np.asarray(t_vectorize.computed[key], dtype=float)
            if degree_arrays.ndim != 3:
                raise ValueError(f"{key} must have shape (levels, x, y).")
            max_level = degree_arrays.shape[0] - 1
            for level in selected_levels:
                if int(level) > max_level:
                    raise ValueError(
                        f"H{degree} has levels 0 through {max_level}; level {level} is unavailable."
                    )
            arrays[int(degree)] = degree_arrays
        return arrays

    def _selected_landscape_vmax(arrays, selected_degrees, selected_levels, vmax):
        if vmax is not None and float(vmax) > 0:
            return float(vmax)
        values = []
        for degree in selected_degrees:
            degree_arrays = arrays[int(degree)]
            for level in selected_levels:
                display_values = np.asarray(degree_arrays[int(level)], dtype=float)
                finite_values = display_values[np.isfinite(display_values)]
                if finite_values.size:
                    values.append(float(np.nanmax(finite_values)))
        if not values:
            return 1.0
        auto_vmax = max(values)
        if not np.isfinite(auto_vmax) or auto_vmax <= 0:
            return 1.0
        return auto_vmax

    def plot_persistence_landscape_figure(
        t_vectorize,
        filtration,
        selected_degrees,
        selected_levels,
        radius_threshold,
        curvature_threshold,
        view,
        dpi,
        colormap,
        landscape_vmax=None,
        include_filtration=True,
        show_crosshair=True,
    ):
        vectorization_specification = t_vectorize.vectorization_specification
        range_message = landscape_point_range_message(
            vectorization_specification,
            radius_threshold,
            curvature_threshold,
        )
        if range_message is not None:
            raise ValueError(range_message)

        arrays = _landscape_arrays_for_plot(
            t_vectorize,
            selected_degrees,
            selected_levels,
        )
        radius_values, curvature_values = _landscape_grid_values(
            vectorization_specification
        )
        extent = (
            float(radius_values[0]),
            float(radius_values[-1]),
            float(curvature_values[0]),
            float(curvature_values[-1]),
        )
        vmax = _selected_landscape_vmax(
            arrays,
            selected_degrees,
            selected_levels,
            landscape_vmax,
        )

        rows = len(selected_degrees)
        columns = len(selected_levels)
        filtration_columns = 1 if include_filtration else 0
        heatmap_offset = 1 if include_filtration else 0
        fig = plt.figure(
            figsize=(
                (5.9 if include_filtration else 0.75) + 1.9 * columns,
                max(3.9, 1.9 * rows),
            ),
            dpi=int(dpi),
        )
        fig.subplots_adjust(
            left=0.04 if include_filtration else 0.14,
            right=0.92,
            bottom=0.1,
            top=0.93,
        )
        fig.patch.set_facecolor(_LANDSCAPE_BACKGROUND)
        grid_spec = fig.add_gridspec(
            nrows=rows,
            ncols=columns + filtration_columns,
            width_ratios=([2.85] if include_filtration else []) + [1.0] * columns,
            wspace=0.085,
            hspace=0.1,
        )

        if include_filtration:
            slice_ax = fig.add_subplot(grid_spec[:, 0], projection="3d")
            slice_ax.set_facecolor(_LANDSCAPE_BACKGROUND)
            plot_geodesic_filtration_slice(
                filtration,
                view=view,
                radius_threshold=radius_threshold,
                curvature_threshold=curvature_threshold,
                dpi=dpi,
                ax=slice_ax,
                title="Geodesic Bifiltration",
            )
            slice_ax.text2D(
                0.5,
                0.94,
                f"Radius = {float(radius_threshold):g}, "
                f"Curvature = {float(curvature_threshold):g}",
                transform=slice_ax.transAxes,
                ha="center",
                va="top",
                fontsize=8,
                color="#172033",
            )

        heatmap_axes = []
        image = None
        norm = colors.Normalize(vmin=0, vmax=vmax)
        for row_index, degree in enumerate(selected_degrees):
            for column_index, level in enumerate(selected_levels):
                ax = fig.add_subplot(
                    grid_spec[row_index, column_index + heatmap_offset]
                )
                ax.set_facecolor(_LANDSCAPE_BACKGROUND)
                heatmap_axes.append(ax)
                display_values = _display_landscape_array(
                    arrays[int(degree)][int(level)],
                    filtration.filtration_specification.curvature_filtration,
                )
                image = ax.imshow(
                    display_values,
                    origin="lower",
                    extent=extent,
                    aspect="auto",
                    cmap=colormap,
                    norm=norm,
                )
                if show_crosshair:
                    ax.axvline(
                        float(radius_threshold),
                        color="white",
                        linestyle="--",
                        linewidth=0.9,
                        alpha=0.75,
                    )
                    ax.axhline(
                        float(curvature_threshold),
                        color="white",
                        linestyle="--",
                        linewidth=0.9,
                        alpha=0.75,
                    )
                    ax.scatter(
                        [float(radius_threshold)],
                        [float(curvature_threshold)],
                        s=22,
                        marker="o",
                        facecolor="#F5F8FC",
                        edgecolor="#172033",
                        linewidth=0.9,
                        zorder=5,
                    )
                    landscape_value = _nearest_landscape_value(
                        arrays[int(degree)][int(level)],
                        radius_values,
                        curvature_values,
                        radius_threshold,
                        curvature_threshold,
                    )
                    ax.annotate(
                        f"{landscape_value:.2f}",
                        xy=(float(radius_threshold), float(curvature_threshold)),
                        xytext=(5, 5),
                        textcoords="offset points",
                        fontsize=7,
                        color="#172033",
                        bbox={
                            "boxstyle": "round,pad=0.18",
                            "facecolor": "#F5F8FC",
                            "edgecolor": "#172033",
                            "linewidth": 0.6,
                            "alpha": 0.9,
                        },
                        zorder=6,
                    )
                if row_index == 0:
                    ax.set_title(
                        f"Level {int(level)}",
                        fontsize=9,
                        color="#172033",
                        pad=4,
                    )
                ax.set_xlim(extent[0], extent[1])
                ax.set_ylim(extent[2], extent[3])
                ax.tick_params(labelsize=7, colors="#172033", length=2)
                ax.tick_params(
                    axis="x",
                    labelbottom=row_index == rows - 1,
                    labeltop=False,
                )
                ax.tick_params(
                    axis="y",
                    labelleft=column_index == 0,
                    labelright=False,
                )
                if column_index == 0:
                    ax.set_ylabel(
                        f"Degree {int(degree)}",
                        fontsize=9,
                        color="#172033",
                        labelpad=6,
                    )

        colorbar = fig.colorbar(
            image,
            ax=heatmap_axes,
            fraction=0.026,
            pad=0.018,
        )
        colorbar.set_label("Landscape value", fontsize=8, color="#172033")
        colorbar.ax.tick_params(labelsize=7, colors="#172033")
        fig.canvas.draw()
        landscape_left = min(ax.get_position().x0 for ax in heatmap_axes)
        landscape_right = max(ax.get_position().x1 for ax in heatmap_axes)
        landscape_bottom = min(ax.get_position().y0 for ax in heatmap_axes)
        landscape_top = max(ax.get_position().y1 for ax in heatmap_axes)
        fig.text(
            (landscape_left + landscape_right) / 2,
            max(0.012, landscape_bottom - 0.06),
            "Radius",
            ha="center",
            va="top",
            fontsize=9,
            color="#172033",
        )
        fig.text(
            landscape_left - (0.055 if include_filtration else 0.1),
            (landscape_bottom + landscape_top) / 2,
            "Curvature",
            ha="center",
            va="center",
            rotation=90,
            fontsize=9,
            color="#172033",
        )
        return fig

    return landscape_point_range_message, plot_persistence_landscape_figure


@app.cell(hide_code=True)
def _(
    landscape_curvature_threshold_ui,
    landscape_point_range_message,
    landscape_radius_ui,
    landscape_vectorization_specification,
):
    landscape_range_message = landscape_point_range_message(
        landscape_vectorization_specification,
        landscape_radius_ui.value,
        landscape_curvature_threshold_ui.value,
    )
    return (landscape_range_message,)


@app.cell(hide_code=True)
def _(
    geodesic_filtration,
    landscape_colormap_ui,
    landscape_curvature_threshold_ui,
    landscape_radius_ui,
    landscape_range_message,
    landscape_vectorization_state,
    landscape_vmax_ui,
    mo,
    plot_persistence_landscape_figure,
    preview_landscape_button,
    selected_landscape_degrees,
    selected_landscape_levels,
    view_azim_ui,
    view_elev_ui,
):
    mo.stop(
        not preview_landscape_button.value,
        mo.md("Click **Generate landscape preview** to render the static landscape figure."),
    )
    mo.stop(
        not landscape_vectorization_state["loaded_landscapes"],
        mo.md(
            "No matching landscape arrays are loaded. Click **Compute landscapes** or choose a RBC/filtration with existing landscape files."
        ),
    )
    mo.stop(
        landscape_range_message is not None,
        mo.md(landscape_range_message or ""),
    )

    _landscape_preview_view = (view_elev_ui.value, view_azim_ui.value)
    landscape_preview_fig = plot_persistence_landscape_figure(
        landscape_vectorization_state["t_vectorize"],
        geodesic_filtration,
        selected_degrees=selected_landscape_degrees,
        selected_levels=selected_landscape_levels,
        radius_threshold=landscape_radius_ui.value,
        curvature_threshold=landscape_curvature_threshold_ui.value,
        view=_landscape_preview_view,
        dpi=100,
        colormap=landscape_colormap_ui.value,
        landscape_vmax=landscape_vmax_ui.value,
    )
    mo.vstack(
        [
            mo.md("#### Persistence landscape preview"),
            landscape_preview_fig,
        ],
        gap=1,
    )
    return


@app.cell(hide_code=True)
def _(
    figure_dpi_ui,
    filtration_cell_type,
    filtration_curvature_type_ui,
    filtration_file_number,
    filtration_specification,
    filtration_type_ui,
    geodesic_filtration,
    landscape_colormap_ui,
    landscape_curvature_max_ui,
    landscape_curvature_min_ui,
    landscape_curvature_threshold_ui,
    landscape_radius_max_ui,
    landscape_radius_min_ui,
    landscape_radius_ui,
    landscape_range_message,
    landscape_vectorization_state,
    landscape_vmax_ui,
    mo,
    parameter_token,
    plot_persistence_landscape_figure,
    plt,
    principal_radius_ui,
    save_figure,
    save_landscape_button,
    selected_landscape_degrees,
    selected_landscape_levels,
    view_azim_ui,
    view_elev_ui,
    view_token,
):
    mo.stop(
        not save_landscape_button.value,
        mo.md(
            "No landscape PNG saved yet. Click **Save landscape PNG** when the preview looks right."
        ),
    )
    mo.stop(
        not landscape_vectorization_state["loaded_landscapes"],
        mo.md(
            "No matching landscape arrays are loaded. Click **Compute landscapes** or choose a RBC/filtration with existing landscape files."
        ),
    )
    mo.stop(
        landscape_range_message is not None,
        mo.md(landscape_range_message or ""),
    )

    _landscape_save_view = (view_elev_ui.value, view_azim_ui.value)
    _landscape_save_dpi = int(figure_dpi_ui.value)
    _degrees_part = "-".join(
        parameter_token(int(degree)) for degree in selected_landscape_degrees
    )
    _levels_part = "-".join(
        parameter_token(int(level)) for level in selected_landscape_levels
    )
    _landscape_stem = "_".join(
        [
            "rbc_persistence_landscape",
            f"cell-{parameter_token(filtration_cell_type)}",
            f"file-{parameter_token(filtration_file_number)}",
            f"principal-radius-{parameter_token(float(principal_radius_ui.value))}",
            f"r-{parameter_token(float(landscape_radius_ui.value))}",
            f"c-{parameter_token(float(landscape_curvature_threshold_ui.value))}",
            f"filtration-{parameter_token(filtration_type_ui.value)}",
            f"curvature-{parameter_token(filtration_curvature_type_ui.value)}",
            f"scale-{parameter_token(float(filtration_specification.scale_curvature))}",
            f"radius-range-{parameter_token(float(landscape_radius_min_ui.value))}-{parameter_token(float(landscape_radius_max_ui.value))}",
            f"curvature-range-{parameter_token(float(landscape_curvature_min_ui.value))}-{parameter_token(float(landscape_curvature_max_ui.value))}",
            f"degrees-{_degrees_part}",
            f"levels-{_levels_part}",
            view_token(_landscape_save_view[0], _landscape_save_view[1]),
        ]
    )

    _landscape_fig = plot_persistence_landscape_figure(
        landscape_vectorization_state["t_vectorize"],
        geodesic_filtration,
        selected_degrees=selected_landscape_degrees,
        selected_levels=selected_landscape_levels,
        radius_threshold=landscape_radius_ui.value,
        curvature_threshold=landscape_curvature_threshold_ui.value,
        view=_landscape_save_view,
        dpi=_landscape_save_dpi,
        colormap=landscape_colormap_ui.value,
        landscape_vmax=landscape_vmax_ui.value,
    )
    _landscape_path = save_figure(
        _landscape_fig,
        _landscape_stem,
        _landscape_save_dpi,
    )
    plt.close(_landscape_fig)

    _landscape_only_stem = _landscape_stem.replace(
        "rbc_persistence_landscape",
        "rbc_persistence_landscape_only",
        1,
    )
    _landscape_only_fig = plot_persistence_landscape_figure(
        landscape_vectorization_state["t_vectorize"],
        geodesic_filtration,
        selected_degrees=selected_landscape_degrees,
        selected_levels=selected_landscape_levels,
        radius_threshold=landscape_radius_ui.value,
        curvature_threshold=landscape_curvature_threshold_ui.value,
        view=_landscape_save_view,
        dpi=_landscape_save_dpi,
        colormap=landscape_colormap_ui.value,
        landscape_vmax=landscape_vmax_ui.value,
        include_filtration=False,
        show_crosshair=False,
    )
    _landscape_only_path = save_figure(
        _landscape_only_fig,
        _landscape_only_stem,
        _landscape_save_dpi,
    )
    plt.close(_landscape_only_fig)

    mo.vstack(
        [
            mo.md("#### Saved persistence landscape PNGs"),
            mo.md(f"`{_landscape_path}`"),
            mo.md(f"`{_landscape_only_path}`"),
        ],
        gap=0.5,
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Dendritic Spines

    Placeholder for dendritic spine presentation plots.
    """)
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
