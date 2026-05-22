from collections import OrderedDict
from pathlib import Path
import sys

import numpy as np


CURVATURE_TYPES = ("k1", "k2", "mean", "gaussian_prod")
MESH_TYPES = ("original", "smooth", "smooth_resized")
SPINE_FILE_NUMS = tuple(f"d{number:03d}" for number in range(0, 152))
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


def _as_marimo_anywidget(widget):
    if hasattr(widget, "_esm"):
        import marimo as mo

        return mo.ui.anywidget(widget)
    for child in getattr(widget, "children", ()):
        try:
            return _as_marimo_anywidget(child)
        except TypeError:
            pass
    raise TypeError("No anywidget-compatible child was found.")


def _require_interactive_dependencies():
    try:
        import ipywidgets as widgets
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError(
            "interactive_spine_hilbert_decay requires plotly and ipywidgets."
        ) from exc

    return widgets, go, make_subplots


def _require_analysis_dependencies():
    project_root = Path(__file__).resolve().parents[1]
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    try:
        from constants.specifications import (
            PresetFiltrationSpecifications,
            PresetVectorizationSpecifications,
            Routine,
            TMPHSpecification,
        )
        from preprocess.bio_data import TDS
        from tda.filtrations import TFiltration
        from tda.mph import TMPH
        from tda.vectorizations import TVectorize
    except ImportError as exc:
        raise ImportError(
            "interactive_spine_hilbert_decay requires the dendritic spine "
            "analysis dependencies, including matplotlib, trimesh, multipers, "
            "and libigl."
        ) from exc

    return {
        "PresetFiltrationSpecifications": PresetFiltrationSpecifications,
        "PresetVectorizationSpecifications": PresetVectorizationSpecifications,
        "Routine": Routine,
        "TMPHSpecification": TMPHSpecification,
        "TDS": TDS,
        "TFiltration": TFiltration,
        "TMPH": TMPH,
        "TVectorize": TVectorize,
    }


def _validate_range(name, value):
    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values.")
    low, high = float(value[0]), float(value[1])
    if not low < high:
        raise ValueError(f"{name} must satisfy low < high, got {value}.")
    return low, high


def _range_with_value_bounds(name, slider_range, initial_range):
    slider_low, slider_high = _validate_range(name, slider_range)
    initial_low, initial_high = _validate_range(f"initial_{name}", initial_range)
    return (
        min(slider_low, initial_low),
        max(slider_high, initial_high),
    )


def _default_curvature_slider_range(initial_curvature_range):
    deps = _require_analysis_dependencies()
    preset_vectorization_specifications = deps["PresetVectorizationSpecifications"]

    lows = [float(initial_curvature_range[0])]
    highs = [float(initial_curvature_range[1])]

    for curvature_type in CURVATURE_TYPES:
        spec = preset_vectorization_specifications("hilbert_matrix").get(
            distance_filtration="geodesic",
            curvature_type=curvature_type,
            data_type="DS",
        )
        lows.append(float(spec.curvature_range[0]))
        highs.append(float(spec.curvature_range[1]))

    return min(lows), max(highs)


def _mesh_colorscale_bounds(curvature_values, percentile=(5.0, 95.0)):
    finite = np.asarray(curvature_values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return 0.0, 1.0

    cmin, cmax = np.percentile(finite, percentile)
    if np.isclose(cmin, cmax):
        cmin = float(np.min(finite))
        cmax = float(np.max(finite))

    if np.isclose(cmin, cmax):
        cmin -= 0.5
        cmax += 0.5

    return float(cmin), float(cmax)


def _hilbert_decay_values(hilbert_matrix, max_threshold):
    matrix = np.asarray(hilbert_matrix)
    thresholds = np.arange(int(max_threshold) + 1)
    decay = np.asarray([np.mean(matrix >= threshold) for threshold in thresholds])
    return thresholds, decay


def _validate_max_threshold(max_threshold):
    if int(max_threshold) < 1:
        raise ValueError("max_threshold must be at least 1.")
    return int(max_threshold)


def hilbert_heatmap_payload(hilbert_matrix, threshold, binary=False):
    """
    Build display arrays for the interactive Hilbert matrix heatmap.

    Plotly heatmaps receive transposed arrays so the first matrix axis maps to
    distance/x and the second axis maps to curvature/y. Clipping and binary
    thresholding are display-only transformations.
    """
    matrix = np.asarray(hilbert_matrix)
    threshold = int(threshold)

    if binary:
        binary_matrix = matrix >= threshold
        return {
            "z": binary_matrix.astype(int).T,
            "customdata": matrix.T.copy(),
            "text": np.where(
                binary_matrix,
                "At or above threshold",
                "Below threshold",
            ).T,
            "zmin": 0,
            "zmax": 1,
        }

    return {
        "z": np.minimum(matrix, threshold).T,
        "customdata": None,
        "text": None,
        "zmin": 0,
        "zmax": max(threshold, 1),
    }


def interactive_spine_hilbert_decay(
    filenum,
    curvature_filtration,
    data_dir=Path("/Users/renkin/Documents/data/dendritic_spine_data/Neuropil-selected"),
    save_dir=Path("outputs/dendritic_spines"),
    *,
    file_nums=None,
    initial_mesh_type="smooth_resized",
    initial_curvature_type="gaussian_prod",
    initial_principal_radius=5,
    principal_radius_range=(2, 15),
    initial_distance_range=(0.26, 0.8),
    initial_curvature_range=(4.3, 34.9),
    distance_slider_range=(0.0, 2.0),
    curvature_slider_range=None,
    resolution=(100, 100),
    max_threshold=30,
    max_cached_states=2,
    width=1100,
    height=560,
    render_in_browser=False,
    show_browser_button=True,
    as_marimo=False,
):
    """
    Build a Jupyter widget for dendritic spine curvature and Hilbert decay sweeps.

    The expensive state, consisting of TDS, TFiltration, and TMPH, is cached by
    mesh type, principal radius, curvature type, and curvature filtration. Range
    slider changes only recompute the Hilbert vectorization for the cached MPH.
    """
    if file_nums is None:
        file_nums = LARGE_SPINE_FILE_NUMS
    file_nums = tuple(str(file_num) for file_num in file_nums)
    if not file_nums:
        raise ValueError("file_nums must contain at least one file number.")
    if str(filenum) not in file_nums:
        raise ValueError("filenum must be included in file_nums.")
    if curvature_filtration not in {"sublevel", "superlevel"}:
        raise ValueError("curvature_filtration must be 'sublevel' or 'superlevel'.")
    if initial_mesh_type not in MESH_TYPES:
        raise ValueError(f"initial_mesh_type must be one of {MESH_TYPES}.")
    if initial_curvature_type not in CURVATURE_TYPES:
        raise ValueError(f"initial_curvature_type must be one of {CURVATURE_TYPES}.")
    if max_cached_states < 1:
        raise ValueError("max_cached_states must be at least 1.")
    max_threshold = _validate_max_threshold(max_threshold)

    radius_min, radius_max = _validate_range(
        "principal_radius_range", principal_radius_range
    )
    if not float(initial_principal_radius).is_integer():
        raise ValueError("initial_principal_radius must be an integer value.")
    initial_principal_radius = int(initial_principal_radius)
    if not int(radius_min) <= initial_principal_radius <= int(radius_max):
        raise ValueError("initial_principal_radius must lie inside principal_radius_range.")

    initial_distance_range = _validate_range(
        "initial_distance_range", initial_distance_range
    )
    initial_curvature_range = _validate_range(
        "initial_curvature_range", initial_curvature_range
    )
    distance_slider_range = _range_with_value_bounds(
        "distance_slider_range", distance_slider_range, initial_distance_range
    )
    if len(resolution) != 2 or int(resolution[0]) <= 0 or int(resolution[1]) <= 0:
        raise ValueError("resolution must contain two positive integers.")
    resolution = (int(resolution[0]), int(resolution[1]))
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("width and height must be positive integers.")
    width = int(width)
    height = int(height)

    widgets, go, make_subplots = _require_interactive_dependencies()
    deps = _require_analysis_dependencies()
    preset_filtration_specifications = deps["PresetFiltrationSpecifications"]
    preset_vectorization_specifications = deps["PresetVectorizationSpecifications"]
    routine_cls = deps["Routine"]
    mph_specification_cls = deps["TMPHSpecification"]
    tds_cls = deps["TDS"]
    t_filtration_cls = deps["TFiltration"]
    t_mph_cls = deps["TMPH"]
    t_vectorize_cls = deps["TVectorize"]

    if curvature_slider_range is None:
        curvature_slider_range = _default_curvature_slider_range(initial_curvature_range)
    curvature_slider_range = _range_with_value_bounds(
        "curvature_slider_range", curvature_slider_range, initial_curvature_range
    )

    data_dir = Path(data_dir)
    save_dir = Path(save_dir)
    compute_only = routine_cls(
        do_compute=True,
        do_save=False,
        do_load=False,
        do_plot=False,
    )
    cached_mph_states = OrderedDict()
    current = {"t_spine_vectorize": None, "tds": None}

    fig = go.FigureWidget(
        make_subplots(
            rows=1,
            cols=2,
            specs=[[{"type": "scene"}, {"type": "xy"}]],
            subplot_titles=(str(filenum), ""),
            column_widths=[0.55, 0.45],
            horizontal_spacing=0.08,
        )
    )
    fig.update_layout(
        width=width,
        height=height,
        margin=dict(l=10, r=20, t=50, b=40),
        legend=dict(
            x=0.98,
            y=0.98,
            xanchor="right",
            yanchor="top",
            bgcolor="rgba(255,255,255,0.75)",
            bordercolor="rgba(0,0,0,0.15)",
            borderwidth=1,
        ),
        scene=dict(
            xaxis=dict(title="x"),
            yaxis=dict(title="y"),
            zaxis=dict(title="z"),
            aspectmode="data",
        ),
    )

    fig.add_trace(
        go.Mesh3d(
            x=[],
            y=[],
            z=[],
            i=[],
            j=[],
            k=[],
            intensity=[],
            intensitymode="vertex",
            colorscale="Viridis",
            colorbar=dict(title="curvature", x=0.47),
            showscale=True,
            name="curvature",
            hovertemplate="curvature=%{intensity:.6g}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="lines+markers",
            name="Degree 0",
            line=dict(color="#1f77b4", width=2),
            marker=dict(size=6),
        ),
        row=1,
        col=2,
    )

    status = widgets.HTML(value="")
    file_num_dropdown = widgets.Dropdown(
        options=file_nums,
        value=str(filenum),
        description="file",
        layout=widgets.Layout(width="180px"),
    )
    mesh_type_dropdown = widgets.Dropdown(
        options=MESH_TYPES,
        value=initial_mesh_type,
        description="mesh",
        layout=widgets.Layout(width="230px"),
    )
    curvature_type_dropdown = widgets.Dropdown(
        options=CURVATURE_TYPES,
        value=initial_curvature_type,
        description="curvature",
        layout=widgets.Layout(width="260px"),
    )
    radius_slider = widgets.IntSlider(
        value=initial_principal_radius,
        min=int(radius_min),
        max=int(radius_max),
        step=1,
        description="radius",
        continuous_update=False,
        layout=widgets.Layout(width="360px"),
    )
    distance_slider = widgets.FloatRangeSlider(
        value=initial_distance_range,
        min=distance_slider_range[0],
        max=distance_slider_range[1],
        step=0.01,
        description="distance",
        continuous_update=False,
        readout_format=".3f",
        layout=widgets.Layout(width="520px"),
    )
    curvature_slider = widgets.FloatRangeSlider(
        value=initial_curvature_range,
        min=curvature_slider_range[0],
        max=curvature_slider_range[1],
        step=0.1,
        description="curvature",
        continuous_update=False,
        readout_format=".3f",
        layout=widgets.Layout(width="520px"),
    )
    max_threshold_slider = widgets.IntSlider(
        value=max_threshold,
        min=1,
        max=max_threshold,
        step=1,
        description="max threshold",
        continuous_update=False,
        layout=widgets.Layout(width="520px"),
    )
    browser_button = widgets.Button(
        description="Open in browser",
        button_style="",
        tooltip="Open the current Plotly figure in a browser tab",
        layout=widgets.Layout(width="150px"),
    )

    def _state_key():
        return (
            str(file_num_dropdown.value),
            str(mesh_type_dropdown.value),
            int(radius_slider.value),
            str(curvature_type_dropdown.value),
            str(curvature_filtration),
        )

    def _get_or_compute_mph_state():
        key = _state_key()
        if key in cached_mph_states:
            cached_mph_states.move_to_end(key)
            return cached_mph_states[key]

        file_num, mesh_type, principal_radius, curvature_type, _ = key
        tds = tds_cls(
            file_num=file_num,
            data_dir=data_dir,
            save_dir=save_dir,
            mesh_type=mesh_type,
            principal_radius=principal_radius,
        )
        filtration_specification = preset_filtration_specifications(
            distance_filtration="geodesic",
            curvature_type=curvature_type,
            curvature_filtration=curvature_filtration,
        ).get(data_type="DS")
        t_spine_filtration = t_filtration_cls(
            t_bio_data=tds,
            filtration_specification=filtration_specification,
        )
        mph_specification = mph_specification_cls(
            degrees=[0],
            compute_targets="minpres",
            quantize=False,
        )
        t_spine_mph = t_mph_cls(
            t_filtration=t_spine_filtration,
            mph_specification=mph_specification,
            routine=compute_only,
        )
        state = {
            "tds": tds,
            "mph": t_spine_mph,
            "curvature_type": curvature_type,
        }
        cached_mph_states[key] = state
        cached_mph_states.move_to_end(key)

        while len(cached_mph_states) > max_cached_states:
            cached_mph_states.popitem(last=False)

        return state

    def _compute_hilbert_vectorization(t_spine_mph):
        curvature_type = str(curvature_type_dropdown.value)
        filtration_specification = t_spine_mph.t_filtration.filtration_specification
        vectorization_specification = preset_vectorization_specifications(
            "hilbert_matrix"
        ).get(
            distance_filtration="geodesic",
            curvature_type=curvature_type,
            curvature_scaling=filtration_specification.scale_curvature,
            data_type="DS",
        )
        vectorization_specification.distance_range = tuple(
            float(v) for v in distance_slider.value
        )
        vectorization_specification.curvature_range = tuple(
            float(v) for v in curvature_slider.value
        )
        vectorization_specification.resolution = resolution

        return t_vectorize_cls(
            t_mph=t_spine_mph,
            vectorization_specification=vectorization_specification,
            routine=compute_only,
        )

    def _update_mesh_trace(tds, curvature_type):
        vertices = np.asarray(tds.mesh.vertices, dtype=float)
        faces = np.asarray(tds.mesh.faces, dtype=int)
        curvature_values = np.asarray(tds.curvatures[curvature_type], dtype=float)
        cmin, cmax = _mesh_colorscale_bounds(curvature_values)

        mesh_trace = fig.data[0]
        mesh_trace.x = vertices[:, 0].tolist()
        mesh_trace.y = vertices[:, 1].tolist()
        mesh_trace.z = vertices[:, 2].tolist()
        mesh_trace.i = faces[:, 0].tolist()
        mesh_trace.j = faces[:, 1].tolist()
        mesh_trace.k = faces[:, 2].tolist()
        mesh_trace.intensity = curvature_values.tolist()
        mesh_trace.cmin = cmin
        mesh_trace.cmax = cmax
        mesh_trace.colorbar.title = curvature_type

    def _sync_spine_count_traces(tds):
        if len(fig.data) > 2:
            fig.data = tuple(
                trace
                for trace in fig.data
                if trace.name not in {"spine counts", "avg spine count"}
            )

        existing_shapes = tuple(
            shape
            for shape in (fig.layout.shapes or ())
            if shape.to_plotly_json().get("name")
            not in {"spine counts", "avg spine count"}
        )

        if not hasattr(tds, "spine_counts"):
            fig.update_layout(shapes=existing_shapes)
            return

        spine_counts = list(tds.spine_counts)
        spine_count_shapes = [
            dict(
                type="line",
                xref="x",
                yref="y",
                x0=x_pos,
                x1=x_pos,
                y0=0,
                y1=1,
                line=dict(color="orange", dash="dash", width=1),
                layer="below",
                name="spine counts",
            )
            for x_pos in spine_counts
        ]

        if spine_counts:
            avg_spine_count = float(np.mean(spine_counts))
            spine_count_shapes.append(
                dict(
                    type="line",
                    xref="x",
                    yref="y",
                    x0=avg_spine_count,
                    x1=avg_spine_count,
                    y0=0,
                    y1=1,
                    line=dict(color="grey", width=2),
                    layer="below",
                    name="avg spine count",
                )
            )

        fig.update_layout(shapes=existing_shapes + tuple(spine_count_shapes))

    def _update_decay_trace(t_spine_vectorize):
        thresholds, decay = _hilbert_decay_values(
            t_spine_vectorize.computed[0],
            max_threshold=max_threshold_slider.value,
        )
        decay_trace = fig.data[1]
        decay_trace.x = thresholds.tolist()
        decay_trace.y = decay.tolist()

    def _update_titles_and_axes():
        fig.update_layout(title=None)
        fig.update_xaxes(
            title_text="Threshold",
            range=[0, int(max_threshold_slider.value)],
            row=1,
            col=2,
        )
        fig.update_yaxes(
            title_text="Relative frequency at or above threshold",
            range=[0, 1],
            row=1,
            col=2,
        )
        if len(fig.layout.annotations) >= 1:
            fig.layout.annotations[0].text = str(file_num_dropdown.value)
        if len(fig.layout.annotations) >= 2:
            fig.layout.annotations[1].text = ""

    def _refresh_decay_display(*_):
        if current["t_spine_vectorize"] is None:
            return

        with fig.batch_update():
            _update_decay_trace(current["t_spine_vectorize"])
            if current["tds"] is not None:
                _sync_spine_count_traces(current["tds"])
            _update_titles_and_axes()

    def _refresh(*_):
        distance_range = _validate_range("distance_range", distance_slider.value)
        curvature_range = _validate_range("curvature_range", curvature_slider.value)
        distance_slider.value = distance_range
        curvature_slider.value = curvature_range

        status.value = "<b>Computing...</b>"
        try:
            state = _get_or_compute_mph_state()
            t_spine_vectorize = _compute_hilbert_vectorization(state["mph"])
            current["t_spine_vectorize"] = t_spine_vectorize
            current["tds"] = state["tds"]

            with fig.batch_update():
                _update_mesh_trace(state["tds"], state["curvature_type"])
                _update_decay_trace(t_spine_vectorize)
                _sync_spine_count_traces(state["tds"])
                _update_titles_and_axes()

            status.value = (
                "<b>Ready.</b> "
                f"Cached MPH states: {len(cached_mph_states)}/{max_cached_states}"
            )
        except Exception as exc:
            status.value = (
                "<b style='color: #b00020'>Error:</b> "
                f"<code>{type(exc).__name__}: {exc}</code>"
            )
            raise

    def _open_current_plot_in_browser(*_):
        try:
            go.Figure(fig).show(renderer="browser")
        except Exception as exc:
            status.value = (
                "<b style='color: #b00020'>Browser render error:</b> "
                f"<code>{type(exc).__name__}: {exc}</code>"
            )
            raise

    for control in (
        file_num_dropdown,
        mesh_type_dropdown,
        curvature_type_dropdown,
        radius_slider,
        distance_slider,
        curvature_slider,
    ):
        control.observe(_refresh, names="value")

    max_threshold_slider.observe(_refresh_decay_display, names="value")
    browser_button.on_click(_open_current_plot_in_browser)

    first_row = [
        file_num_dropdown,
        mesh_type_dropdown,
        curvature_type_dropdown,
        radius_slider,
    ]
    if show_browser_button:
        first_row.append(browser_button)

    controls = widgets.VBox(
        [
            widgets.HBox(first_row),
            widgets.HBox([distance_slider, curvature_slider]),
            widgets.HBox([max_threshold_slider]),
            status,
        ]
    )

    _refresh()
    if render_in_browser:
        _open_current_plot_in_browser()
    widget = widgets.VBox([controls, fig])
    if as_marimo:
        return _as_marimo_anywidget(widget)
    return widget


def interactive_hilbert_matrix_decay(
    filenum,
    curvature_filtration,
    data_dir=Path("/Users/renkin/Documents/data/dendritic_spine_data/Neuropil-selected"),
    save_dir=Path("outputs/dendritic_spines"),
    *,
    file_nums=None,
    initial_mesh_type="smooth_resized",
    initial_curvature_type="gaussian_prod",
    initial_principal_radius=5,
    principal_radius_range=(2, 12),
    initial_distance_range=(0.26, 0.8),
    initial_curvature_range=(4.3, 34.9),
    distance_slider_range=(0.0, 2.0),
    curvature_slider_range=None,
    resolution=(100, 100),
    max_threshold=30,
    initial_threshold=None,
    max_cached_states=2,
    width=1100,
    height=560,
    render_in_browser=False,
    show_browser_button=True,
    as_marimo=False,
):
    """
    Build a Jupyter widget for Hilbert matrix and Hilbert decay sweeps.

    The expensive state, consisting of TDS, TFiltration, and TMPH, is cached by
    mesh type, principal radius, curvature type, and curvature filtration. Range
    slider changes recompute the Hilbert vectorization for the cached MPH;
    threshold and display-mode changes only redraw the existing Hilbert matrix.
    """
    if file_nums is None:
        file_nums = LARGE_SPINE_FILE_NUMS
    file_nums = tuple(str(file_num) for file_num in file_nums)
    if not file_nums:
        raise ValueError("file_nums must contain at least one file number.")
    if str(filenum) not in file_nums:
        raise ValueError("filenum must be included in file_nums.")
    if curvature_filtration not in {"sublevel", "superlevel"}:
        raise ValueError("curvature_filtration must be 'sublevel' or 'superlevel'.")
    if initial_mesh_type not in MESH_TYPES:
        raise ValueError(f"initial_mesh_type must be one of {MESH_TYPES}.")
    if initial_curvature_type not in CURVATURE_TYPES:
        raise ValueError(f"initial_curvature_type must be one of {CURVATURE_TYPES}.")
    if max_cached_states < 1:
        raise ValueError("max_cached_states must be at least 1.")
    max_threshold = _validate_max_threshold(max_threshold)

    if initial_threshold is None:
        initial_threshold = max_threshold
    if not 1 <= int(initial_threshold) <= max_threshold:
        raise ValueError("initial_threshold must lie between 1 and max_threshold.")
    initial_threshold = int(initial_threshold)

    radius_min, radius_max = _validate_range(
        "principal_radius_range", principal_radius_range
    )
    if not float(initial_principal_radius).is_integer():
        raise ValueError("initial_principal_radius must be an integer value.")
    initial_principal_radius = int(initial_principal_radius)
    if not int(radius_min) <= initial_principal_radius <= int(radius_max):
        raise ValueError("initial_principal_radius must lie inside principal_radius_range.")

    initial_distance_range = _validate_range(
        "initial_distance_range", initial_distance_range
    )
    initial_curvature_range = _validate_range(
        "initial_curvature_range", initial_curvature_range
    )
    distance_slider_range = _range_with_value_bounds(
        "distance_slider_range", distance_slider_range, initial_distance_range
    )
    if len(resolution) != 2 or int(resolution[0]) <= 0 or int(resolution[1]) <= 0:
        raise ValueError("resolution must contain two positive integers.")
    resolution = (int(resolution[0]), int(resolution[1]))
    if int(width) <= 0 or int(height) <= 0:
        raise ValueError("width and height must be positive integers.")
    width = int(width)
    height = int(height)

    widgets, go, make_subplots = _require_interactive_dependencies()
    deps = _require_analysis_dependencies()
    preset_filtration_specifications = deps["PresetFiltrationSpecifications"]
    preset_vectorization_specifications = deps["PresetVectorizationSpecifications"]
    routine_cls = deps["Routine"]
    mph_specification_cls = deps["TMPHSpecification"]
    tds_cls = deps["TDS"]
    t_filtration_cls = deps["TFiltration"]
    t_mph_cls = deps["TMPH"]
    t_vectorize_cls = deps["TVectorize"]

    if curvature_slider_range is None:
        curvature_slider_range = _default_curvature_slider_range(initial_curvature_range)
    curvature_slider_range = _range_with_value_bounds(
        "curvature_slider_range", curvature_slider_range, initial_curvature_range
    )

    data_dir = Path(data_dir)
    save_dir = Path(save_dir)
    compute_only = routine_cls(
        do_compute=True,
        do_save=False,
        do_load=False,
        do_plot=False,
    )
    cached_mph_states = OrderedDict()
    current = {"hilbert_matrix": None, "tds": None}

    fig = go.FigureWidget(
        make_subplots(
            rows=1,
            cols=2,
            specs=[[{"type": "xy"}, {"type": "xy"}]],
            subplot_titles=("Hilbert matrix", "Hilbert matrix decay"),
            column_widths=[0.47, 0.53],
            horizontal_spacing=0.14,
        )
    )
    fig.update_layout(
        width=width,
        height=height,
        margin=dict(l=10, r=20, t=50, b=40),
        legend=dict(
            x=0.98,
            y=0.98,
            xanchor="right",
            yanchor="top",
            bgcolor="rgba(255,255,255,0.75)",
            bordercolor="rgba(0,0,0,0.15)",
            borderwidth=1,
        ),
    )

    fig.add_trace(
        go.Heatmap(
            x=[],
            y=[],
            z=[],
            zmin=0,
            zmax=max(initial_threshold, 1),
            colorscale="Viridis",
            colorbar=dict(
                title="Hilbert value",
                x=0.425,
                xanchor="left",
                len=0.78,
                thickness=14,
            ),
            name="Hilbert matrix",
            hovertemplate=(
                "distance=%{x:.6g}<br>"
                "curvature=%{y:.6g}<br>"
                "value=%{z:.6g}<extra></extra>"
            ),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="lines+markers",
            name="Degree 0",
            line=dict(color="#1f77b4", width=2),
            marker=dict(size=6),
        ),
        row=1,
        col=2,
    )

    status = widgets.HTML(value="")
    file_num_dropdown = widgets.Dropdown(
        options=file_nums,
        value=str(filenum),
        description="file",
        layout=widgets.Layout(width="180px"),
    )
    mesh_type_dropdown = widgets.Dropdown(
        options=MESH_TYPES,
        value=initial_mesh_type,
        description="mesh",
        layout=widgets.Layout(width="230px"),
    )
    curvature_type_dropdown = widgets.Dropdown(
        options=CURVATURE_TYPES,
        value=initial_curvature_type,
        description="curvature",
        layout=widgets.Layout(width="260px"),
    )
    radius_slider = widgets.IntSlider(
        value=initial_principal_radius,
        min=int(radius_min),
        max=int(radius_max),
        step=1,
        description="radius",
        continuous_update=False,
        layout=widgets.Layout(width="360px"),
    )
    distance_slider = widgets.FloatRangeSlider(
        value=initial_distance_range,
        min=distance_slider_range[0],
        max=distance_slider_range[1],
        step=0.01,
        description="distance",
        continuous_update=False,
        readout_format=".3f",
        layout=widgets.Layout(width="520px"),
    )
    curvature_slider = widgets.FloatRangeSlider(
        value=initial_curvature_range,
        min=curvature_slider_range[0],
        max=curvature_slider_range[1],
        step=0.1,
        description="curvature",
        continuous_update=False,
        readout_format=".3f",
        layout=widgets.Layout(width="520px"),
    )
    threshold_slider = widgets.IntSlider(
        value=initial_threshold,
        min=1,
        max=max_threshold,
        step=1,
        description="threshold",
        continuous_update=False,
        layout=widgets.Layout(width="520px"),
    )
    max_threshold_slider = widgets.IntSlider(
        value=max_threshold,
        min=1,
        max=max_threshold,
        step=1,
        description="max threshold",
        continuous_update=False,
        layout=widgets.Layout(width="520px"),
    )
    binary_toggle = widgets.ToggleButton(
        value=False,
        description="Binary matrix",
        tooltip="Show whether each Hilbert matrix pixel is at or above the threshold",
        layout=widgets.Layout(width="150px"),
    )
    browser_button = widgets.Button(
        description="Open in browser",
        button_style="",
        tooltip="Open the current Plotly figure in a browser tab",
        layout=widgets.Layout(width="150px"),
    )

    def _state_key():
        return (
            str(file_num_dropdown.value),
            str(mesh_type_dropdown.value),
            int(radius_slider.value),
            str(curvature_type_dropdown.value),
            str(curvature_filtration),
        )

    def _get_or_compute_mph_state():
        key = _state_key()
        if key in cached_mph_states:
            cached_mph_states.move_to_end(key)
            return cached_mph_states[key]

        file_num, mesh_type, principal_radius, curvature_type, _ = key
        tds = tds_cls(
            file_num=file_num,
            data_dir=data_dir,
            save_dir=save_dir,
            mesh_type=mesh_type,
            principal_radius=principal_radius,
        )
        filtration_specification = preset_filtration_specifications(
            distance_filtration="geodesic",
            curvature_type=curvature_type,
            curvature_filtration=curvature_filtration,
        ).get(data_type="DS")
        t_spine_filtration = t_filtration_cls(
            t_bio_data=tds,
            filtration_specification=filtration_specification,
        )
        mph_specification = mph_specification_cls(
            degrees=[0],
            compute_targets="minpres",
            quantize=False,
        )
        t_spine_mph = t_mph_cls(
            t_filtration=t_spine_filtration,
            mph_specification=mph_specification,
            routine=compute_only,
        )
        state = {
            "tds": tds,
            "mph": t_spine_mph,
            "curvature_type": curvature_type,
        }
        cached_mph_states[key] = state
        cached_mph_states.move_to_end(key)

        while len(cached_mph_states) > max_cached_states:
            cached_mph_states.popitem(last=False)

        return state

    def _compute_hilbert_vectorization(t_spine_mph):
        curvature_type = str(curvature_type_dropdown.value)
        filtration_specification = t_spine_mph.t_filtration.filtration_specification
        vectorization_specification = preset_vectorization_specifications(
            "hilbert_matrix"
        ).get(
            distance_filtration="geodesic",
            curvature_type=curvature_type,
            curvature_scaling=filtration_specification.scale_curvature,
            data_type="DS",
        )
        vectorization_specification.distance_range = tuple(
            float(v) for v in distance_slider.value
        )
        vectorization_specification.curvature_range = tuple(
            float(v) for v in curvature_slider.value
        )
        vectorization_specification.resolution = resolution

        return t_vectorize_cls(
            t_mph=t_spine_mph,
            vectorization_specification=vectorization_specification,
            routine=compute_only,
        )

    def _hilbert_axes():
        distance_range = tuple(float(v) for v in distance_slider.value)
        curvature_range = tuple(float(v) for v in curvature_slider.value)
        return (
            np.linspace(distance_range[0], distance_range[1], resolution[0]),
            np.linspace(curvature_range[0], curvature_range[1], resolution[1]),
        )

    def _threshold_shape():
        threshold = int(threshold_slider.value)
        return dict(
            type="line",
            xref="x2",
            yref="y2",
            x0=threshold,
            x1=threshold,
            y0=0,
            y1=1,
            line=dict(color="#d62728", dash="dot", width=3),
            layer="above",
            name="threshold",
        )

    def _sync_decay_guides(tds):
        existing_shapes = tuple(
            shape
            for shape in (fig.layout.shapes or ())
            if shape.to_plotly_json().get("name")
            not in {"spine counts", "avg spine count", "threshold"}
        )
        decay_shapes = [_threshold_shape()]

        if hasattr(tds, "spine_counts"):
            spine_counts = list(tds.spine_counts)
            decay_shapes.extend(
                dict(
                    type="line",
                    xref="x2",
                    yref="y2",
                    x0=x_pos,
                    x1=x_pos,
                    y0=0,
                    y1=1,
                    line=dict(color="orange", dash="dash", width=1),
                    layer="below",
                    name="spine counts",
                )
                for x_pos in spine_counts
            )

            if spine_counts:
                avg_spine_count = float(np.mean(spine_counts))
                decay_shapes.append(
                    dict(
                        type="line",
                        xref="x2",
                        yref="y2",
                        x0=avg_spine_count,
                        x1=avg_spine_count,
                        y0=0,
                        y1=1,
                        line=dict(color="grey", width=2),
                        layer="below",
                        name="avg spine count",
                    )
                )

        fig.update_layout(shapes=existing_shapes + tuple(decay_shapes))

    def _update_matrix_trace():
        matrix = current["hilbert_matrix"]
        if matrix is None:
            return

        threshold = int(threshold_slider.value)
        x_values, y_values = _hilbert_axes()
        matrix_trace = fig.data[0]
        matrix_trace.x = x_values.tolist()
        matrix_trace.y = y_values.tolist()
        payload = hilbert_heatmap_payload(
            matrix,
            threshold=threshold,
            binary=bool(binary_toggle.value),
        )
        matrix_trace.z = payload["z"].tolist()
        matrix_trace.customdata = (
            None if payload["customdata"] is None else payload["customdata"].tolist()
        )
        matrix_trace.text = None if payload["text"] is None else payload["text"].tolist()
        matrix_trace.zmin = payload["zmin"]
        matrix_trace.zmax = payload["zmax"]

        if binary_toggle.value:
            matrix_trace.colorscale = [
                [0.0, "#f1f5f9"],
                [0.499, "#f1f5f9"],
                [0.5, "#0f766e"],
                [1.0, "#0f766e"],
            ]
            matrix_trace.colorbar.title = "Hilbert value"
            matrix_trace.colorbar.x = 0.425
            matrix_trace.colorbar.xanchor = "left"
            matrix_trace.colorbar.len = 0.78
            matrix_trace.colorbar.thickness = 14
            matrix_trace.colorbar.tickmode = "array"
            matrix_trace.colorbar.tickvals = [0, 1]
            matrix_trace.colorbar.ticktext = [f"< {threshold}", f">= {threshold}"]
            matrix_trace.hovertemplate = (
                "distance=%{x:.6g}<br>"
                "curvature=%{y:.6g}<br>"
                "%{text}<br>"
                "value=%{customdata:.6g}<extra></extra>"
            )
        else:
            matrix_trace.colorscale = "Viridis"
            matrix_trace.colorbar.title = "Hilbert value"
            matrix_trace.colorbar.x = 0.425
            matrix_trace.colorbar.xanchor = "left"
            matrix_trace.colorbar.len = 0.78
            matrix_trace.colorbar.thickness = 14
            matrix_trace.colorbar.tickmode = None
            matrix_trace.colorbar.tickvals = None
            matrix_trace.colorbar.ticktext = None
            matrix_trace.hovertemplate = (
                "distance=%{x:.6g}<br>"
                "curvature=%{y:.6g}<br>"
                "value=%{z:.6g}<extra></extra>"
            )

    def _update_decay_trace(t_spine_vectorize):
        thresholds, decay = _hilbert_decay_values(
            t_spine_vectorize.computed[0],
            max_threshold=max_threshold_slider.value,
        )
        decay_trace = fig.data[1]
        decay_trace.x = thresholds.tolist()
        decay_trace.y = decay.tolist()

    def _update_titles_and_axes():
        fig.update_layout(title=None)
        fig.update_xaxes(
            title_text="Distance",
            range=list(distance_slider.value),
            automargin=True,
            row=1,
            col=1,
        )
        fig.update_yaxes(
            title_text="Curvature",
            range=list(curvature_slider.value),
            automargin=True,
            row=1,
            col=1,
        )
        fig.update_xaxes(
            title_text="Threshold",
            range=[0, int(max_threshold_slider.value)],
            row=1,
            col=2,
        )
        fig.update_yaxes(
            title_text="Relative frequency at or above threshold",
            range=[0, 1],
            row=1,
            col=2,
        )
        if len(fig.layout.annotations) >= 1:
            fig.layout.annotations[0].text = (
                f"{file_num_dropdown.value} degree 0 Hilbert matrix"
            )
        if len(fig.layout.annotations) >= 2:
            fig.layout.annotations[1].text = "Hilbert matrix decay"

    def _refresh_threshold_display(*_):
        if current["hilbert_matrix"] is None:
            return

        with fig.batch_update():
            _update_matrix_trace()
            if current["tds"] is not None:
                _sync_decay_guides(current["tds"])

    def _refresh_max_threshold_display(*_):
        max_threshold_value = int(max_threshold_slider.value)
        if int(threshold_slider.value) > max_threshold_value:
            threshold_slider.value = max_threshold_value
        threshold_slider.max = max_threshold_value
        if current["hilbert_matrix"] is None:
            return

        with fig.batch_update():
            thresholds, decay = _hilbert_decay_values(
                current["hilbert_matrix"],
                max_threshold=max_threshold_value,
            )
            decay_trace = fig.data[1]
            decay_trace.x = thresholds.tolist()
            decay_trace.y = decay.tolist()
            if current["tds"] is not None:
                _sync_decay_guides(current["tds"])
            _update_titles_and_axes()

    def _refresh(*_):
        distance_range = _validate_range("distance_range", distance_slider.value)
        curvature_range = _validate_range("curvature_range", curvature_slider.value)
        distance_slider.value = distance_range
        curvature_slider.value = curvature_range

        status.value = "<b>Computing...</b>"
        try:
            state = _get_or_compute_mph_state()
            t_spine_vectorize = _compute_hilbert_vectorization(state["mph"])
            current["hilbert_matrix"] = np.asarray(t_spine_vectorize.computed[0])
            current["tds"] = state["tds"]

            with fig.batch_update():
                _update_matrix_trace()
                _update_decay_trace(t_spine_vectorize)
                _sync_decay_guides(state["tds"])
                _update_titles_and_axes()

            status.value = (
                "<b>Ready.</b> "
                f"Cached MPH states: {len(cached_mph_states)}/{max_cached_states}"
            )
        except Exception as exc:
            status.value = (
                "<b style='color: #b00020'>Error:</b> "
                f"<code>{type(exc).__name__}: {exc}</code>"
            )
            raise

    def _open_current_plot_in_browser(*_):
        try:
            go.Figure(fig).show(renderer="browser")
        except Exception as exc:
            status.value = (
                "<b style='color: #b00020'>Browser render error:</b> "
                f"<code>{type(exc).__name__}: {exc}</code>"
            )
            raise

    for control in (
        file_num_dropdown,
        mesh_type_dropdown,
        curvature_type_dropdown,
        radius_slider,
        distance_slider,
        curvature_slider,
    ):
        control.observe(_refresh, names="value")

    threshold_slider.observe(_refresh_threshold_display, names="value")
    max_threshold_slider.observe(_refresh_max_threshold_display, names="value")
    binary_toggle.observe(_refresh_threshold_display, names="value")
    browser_button.on_click(_open_current_plot_in_browser)

    first_row = [
        file_num_dropdown,
        mesh_type_dropdown,
        curvature_type_dropdown,
        radius_slider,
    ]
    if show_browser_button:
        first_row.append(browser_button)

    controls = widgets.VBox(
        [
            widgets.HBox(first_row),
            widgets.HBox([distance_slider, curvature_slider]),
            widgets.HBox([threshold_slider, max_threshold_slider, binary_toggle]),
            status,
        ]
    )

    _refresh()
    if render_in_browser:
        _open_current_plot_in_browser()
    widget = widgets.VBox([controls, fig])
    if as_marimo:
        return _as_marimo_anywidget(widget)
    return widget
