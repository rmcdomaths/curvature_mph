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
    decay = np.asarray([np.mean(matrix > threshold) for threshold in thresholds])
    return thresholds, decay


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
    principal_radius_range=(2, 12),
    initial_distance_range=(0.3, 0.8),
    initial_curvature_range=(15.0, 25.0),
    distance_slider_range=(0.0, 2.0),
    curvature_slider_range=None,
    resolution=(100, 100),
    max_threshold=30,
    max_cached_states=2,
    width=1100,
    height=560,
    render_in_browser=False,
    show_browser_button=True,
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
            max_threshold=max_threshold,
        )
        decay_trace = fig.data[1]
        decay_trace.x = thresholds.tolist()
        decay_trace.y = decay.tolist()

    def _update_titles_and_axes(t_spine_vectorize):
        fig.update_layout(title=None)
        fig.update_xaxes(
            title_text="Threshold",
            range=[0, int(max_threshold)],
            row=1,
            col=2,
        )
        fig.update_yaxes(
            title_text="Relative frequency above threshold",
            range=[0, 1],
            row=1,
            col=2,
        )
        if len(fig.layout.annotations) >= 1:
            fig.layout.annotations[0].text = str(file_num_dropdown.value)
        if len(fig.layout.annotations) >= 2:
            fig.layout.annotations[1].text = ""

    def _refresh(*_):
        distance_range = _validate_range("distance_range", distance_slider.value)
        curvature_range = _validate_range("curvature_range", curvature_slider.value)
        distance_slider.value = distance_range
        curvature_slider.value = curvature_range

        status.value = "<b>Computing...</b>"
        try:
            state = _get_or_compute_mph_state()
            t_spine_vectorize = _compute_hilbert_vectorization(state["mph"])

            with fig.batch_update():
                _update_mesh_trace(state["tds"], state["curvature_type"])
                _update_decay_trace(t_spine_vectorize)
                _sync_spine_count_traces(state["tds"])
                _update_titles_and_axes(t_spine_vectorize)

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
            status,
        ]
    )

    _refresh()
    if render_in_browser:
        _open_current_plot_in_browser()
    return widgets.VBox([controls, fig])
