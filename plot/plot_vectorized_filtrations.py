from __future__ import annotations

import numpy as np

from plot.plot_filtrations import (
    _as_marimo_anywidget,
    _bifiltration_arrays,
    _curvature_to_bifiltration_coordinate,
    plot_mesh_bifiltration_interactive,
)
from tda.bifiltration_slices import required_radius_at_curvature


def plot_interactive_filtration_with_vectorization(t_vectorize, **kwargs):
    """
    Plot a geodesic bifiltration slice beside its vectorization.

    The shared radius and curvature sliders are exactly the vectorization grid,
    so the filtration slice and vectorization marker always refer to the same
    sampled parameter value. Pass ``renderer="browser"`` to also open a
    standalone HTML version in the default browser.
    """
    vectorization_type = t_vectorize.vectorization_specification.vectorization_type

    if vectorization_type == "hilbert_matrix":
        return plot_interactive_filtration_with_hilbert_matrix(t_vectorize, **kwargs)
    if vectorization_type == "landscapes":
        return plot_interactive_filtration_with_landscape(t_vectorize, **kwargs)
    raise NotImplementedError(
        f"Vectorization type {vectorization_type!r} is not supported."
    )


def plot_interactive_filtration_with_hilbert_matrix(
    t_vectorize,
    *,
    initial_degree=None,
    initial_radius=None,
    initial_curvature=None,
    width: int = 1100,
    height: int = 650,
    title: str = "Filtration and Hilbert matrix",
    colorscale: str = "Magma",
    hilbert_vmax=None,
    show_context_mesh: bool = True,
    context_opacity: float = 0.12,
    context_color: str = "lightgrey",
    show_vertices: bool = True,
    show_edges: bool = True,
    show_triangles: bool = True,
    vertex_size: float = 2.0,
    vertex_color: str = "crimson",
    vertex_opacity: float = 0.95,
    edge_width: float = 2.0,
    edge_color: str = "royalblue",
    edge_opacity: float = 0.95,
    triangle_color: str = "#E4572E",
    triangle_opacity: float = 0.45,
    triangle_flatshading: bool = False,
    show_axes: bool = False,
    background_color: str = "white",
    as_marimo: bool = False,
    renderer: str | None = None,
):
    """Interactive geodesic bifiltration slice beside a Hilbert matrix."""
    widgets, go = _require_interactive_dependencies()
    context = _build_context(t_vectorize)
    degrees = [int(degree) for degree in context.spec.degrees]
    selected_degree = _select_degree(degrees, initial_degree)
    matrices = _hilbert_arrays(t_vectorize, degrees, context.resolution)

    if hilbert_vmax is None:
        hilbert_vmax = getattr(context.spec, "plot_vmax", None)
    if hilbert_vmax is None:
        hilbert_vmax = _finite_percentile(
            [matrices[degree] for degree in degrees],
            percentile=80,
            default=1.0,
        )
    if not np.isfinite(hilbert_vmax) or hilbert_vmax <= 0:
        hilbert_vmax = 1.0

    filtration_view = _create_filtration_view_widget(
        context=context,
        width=_panel_width(width, 0.52),
        height=height,
        title="Filtration slice",
        show_context_mesh=show_context_mesh,
        context_opacity=context_opacity,
        context_color=context_color,
        show_vertices=show_vertices,
        show_edges=show_edges,
        show_triangles=show_triangles,
        vertex_size=vertex_size,
        vertex_color=vertex_color,
        vertex_opacity=vertex_opacity,
        edge_width=edge_width,
        edge_color=edge_color,
        edge_opacity=edge_opacity,
        triangle_color=triangle_color,
        triangle_opacity=triangle_opacity,
        triangle_flatshading=triangle_flatshading,
        show_axes=show_axes,
        background_color=background_color,
    )
    vector_fig = _create_vector_figure(
        go=go,
        vector_title="Hilbert matrix",
        width=_panel_width(width, 0.48),
        height=height,
        background_color=background_color,
    )

    initial_matrix = _display_vector_grid(
        matrices[selected_degree],
        context.curvature_filtration,
    )
    heatmap_idx = len(vector_fig.data)
    vector_fig.add_trace(
        go.Heatmap(
            x=context.radius_values.tolist(),
            y=context.curvature_values.tolist(),
            z=initial_matrix.tolist(),
            zmin=0,
            zmax=hilbert_vmax,
            colorscale=colorscale,
            colorbar=dict(title="Hilbert value", thickness=14, tickformat="d"),
            name="Hilbert matrix",
            hovertemplate=(
                "radius=%{x:.2f}<br>"
                "curvature=%{y:.2f}<br>"
                "value=%{z:.0f}<extra></extra>"
            ),
        )
    )
    guide_indices = _add_parameter_guides(vector_fig, go)

    controls = _build_shared_controls(
        widgets=widgets,
        context=context,
        initial_radius=initial_radius,
        initial_curvature=initial_curvature,
    )
    degree_dropdown = _degree_dropdown(widgets, degrees, selected_degree)
    value_label = widgets.HTML(value="")

    def _current_degree():
        if degree_dropdown is None:
            return selected_degree
        return int(degree_dropdown.value)

    def _update(*_):
        r_idx, c_idx, r_value, c_value = _slider_indices(context, controls)
        degree = _current_degree()
        matrix = matrices[degree]
        array_c_idx = _array_curvature_index(
            c_idx,
            context.resolution[1],
            context.curvature_filtration,
        )
        hilbert_value = float(matrix[r_idx, array_c_idx])
        hilbert_count = int(np.rint(hilbert_value))

        _sync_filtration_view(filtration_view, context, r_idx, c_idx)

        with vector_fig.batch_update():
            vector_fig.data[heatmap_idx].z = _display_vector_grid(
                matrix,
                context.curvature_filtration,
            ).tolist()
            _update_parameter_guides(
                fig=vector_fig,
                guide_indices=guide_indices,
                context=context,
                radius_value=r_value,
                curvature_value=c_value,
                marker_text=str(hilbert_count),
            )
            _update_vector_axes(vector_fig, context)
            _update_vector_title(vector_fig, f"Hilbert matrix (degree {degree})")

        value_label.value = (
            "<div style='font-size:18px; line-height:1.35'>"
            f"<b>Hilbert value:</b> {hilbert_count} "
            f"&nbsp;&nbsp; <span>r={r_value:.2f}, c={c_value:.2f}</span>"
            "</div>"
        )

    controls.radius_slider.observe(_update, names="value")
    controls.curvature_slider.observe(_update, names="value")
    if degree_dropdown is not None:
        degree_dropdown.observe(_update, names="value")

    _update()

    control_rows = [
        widgets.HBox([controls.radius_slider]),
        widgets.HBox([controls.curvature_slider]),
    ]
    if degree_dropdown is not None:
        control_rows.append(widgets.HBox([degree_dropdown]))
    control_rows.append(value_label)

    figure_row = widgets.HBox([filtration_view.fig, vector_fig])
    widget = widgets.VBox([widgets.VBox(control_rows), figure_row])
    if _browser_renderer_requested(renderer):
        _write_vectorized_filtration_browser_html(
            filtration_fig=filtration_view.fig,
            vector_fig=vector_fig,
            context=context,
            values=matrices,
            kind="hilbert_matrix",
            degrees=degrees,
            selected_degree=selected_degree,
            selected_level=None,
            initial_radius=float(controls.radius_slider.value),
            initial_curvature=float(controls.curvature_slider.value),
            heatmap_idx=heatmap_idx,
            guide_indices=guide_indices,
            title=title,
        )
    if as_marimo:
        return _as_marimo_anywidget(widget)
    return widget


def plot_interactive_filtration_with_landscape(
    t_vectorize,
    *,
    initial_degree=None,
    initial_level: int = 0,
    initial_radius=None,
    initial_curvature=None,
    width: int = 1100,
    height: int = 650,
    title: str = "Filtration and landscape",
    colorscale: str = "Viridis",
    landscape_vmax=None,
    show_context_mesh: bool = True,
    context_opacity: float = 0.12,
    context_color: str = "lightgrey",
    show_vertices: bool = True,
    show_edges: bool = True,
    show_triangles: bool = True,
    vertex_size: float = 2.0,
    vertex_color: str = "crimson",
    vertex_opacity: float = 0.95,
    edge_width: float = 2.0,
    edge_color: str = "royalblue",
    edge_opacity: float = 0.95,
    triangle_color: str = "#E4572E",
    triangle_opacity: float = 0.45,
    triangle_flatshading: bool = False,
    show_axes: bool = False,
    background_color: str = "white",
    as_marimo: bool = False,
    renderer: str | None = None,
):
    """Interactive geodesic bifiltration slice beside one landscape level."""
    widgets, go = _require_interactive_dependencies()
    context = _build_context(t_vectorize)
    degrees = [int(degree) for degree in context.spec.degrees]
    selected_degree = _select_degree(degrees, initial_degree)
    landscapes = _landscape_arrays(t_vectorize, degrees, context.resolution)

    if landscape_vmax is None:
        landscape_vmax = _finite_max(landscapes.values(), default=1.0)
    if not np.isfinite(landscape_vmax) or landscape_vmax <= 0:
        landscape_vmax = 1.0

    filtration_view = _create_filtration_view_widget(
        context=context,
        width=_panel_width(width, 0.52),
        height=height,
        title="Filtration slice",
        show_context_mesh=show_context_mesh,
        context_opacity=context_opacity,
        context_color=context_color,
        show_vertices=show_vertices,
        show_edges=show_edges,
        show_triangles=show_triangles,
        vertex_size=vertex_size,
        vertex_color=vertex_color,
        vertex_opacity=vertex_opacity,
        edge_width=edge_width,
        edge_color=edge_color,
        edge_opacity=edge_opacity,
        triangle_color=triangle_color,
        triangle_opacity=triangle_opacity,
        triangle_flatshading=triangle_flatshading,
        show_axes=show_axes,
        background_color=background_color,
    )
    vector_fig = _create_vector_figure(
        go=go,
        vector_title="Landscape",
        width=_panel_width(width, 0.48),
        height=height,
        background_color=background_color,
    )

    selected_level = _select_level(landscapes[selected_degree], initial_level)
    initial_landscape = _display_vector_grid(
        landscapes[selected_degree][selected_level],
        context.curvature_filtration,
    )
    heatmap_idx = len(vector_fig.data)
    vector_fig.add_trace(
        go.Heatmap(
            x=context.radius_values.tolist(),
            y=context.curvature_values.tolist(),
            z=initial_landscape.tolist(),
            zmin=0,
            zmax=landscape_vmax,
            colorscale=colorscale,
            colorbar=dict(title="Landscape value", thickness=14),
            name="Landscape",
            hovertemplate=(
                "radius=%{x:.2f}<br>"
                "curvature=%{y:.2f}<br>"
                "value=%{z:.2f}<extra></extra>"
            ),
        )
    )
    guide_indices = _add_parameter_guides(vector_fig, go)

    controls = _build_shared_controls(
        widgets=widgets,
        context=context,
        initial_radius=initial_radius,
        initial_curvature=initial_curvature,
    )
    degree_dropdown = _degree_dropdown(widgets, degrees, selected_degree)
    level_slider = widgets.SelectionSlider(
        options=_level_options(landscapes[selected_degree]),
        value=selected_level,
        description="level",
        continuous_update=True,
        readout=True,
        layout=widgets.Layout(width="420px"),
    )
    value_label = widgets.HTML(value="")

    def _current_degree():
        if degree_dropdown is None:
            return selected_degree
        return int(degree_dropdown.value)

    def _sync_level_options(*_):
        degree = _current_degree()
        options = _level_options(landscapes[degree])
        current_value = int(level_slider.value)
        level_slider.options = options
        allowed_values = [value for _label, value in options]
        if current_value in allowed_values:
            level_slider.value = current_value
        else:
            level_slider.value = allowed_values[0]

    def _update(*_):
        r_idx, c_idx, r_value, c_value = _slider_indices(context, controls)
        degree = _current_degree()
        level = int(level_slider.value)
        landscape = landscapes[degree][level]
        array_c_idx = _array_curvature_index(
            c_idx,
            context.resolution[1],
            context.curvature_filtration,
        )
        landscape_value = float(landscape[r_idx, array_c_idx])

        _sync_filtration_view(filtration_view, context, r_idx, c_idx)

        with vector_fig.batch_update():
            vector_fig.data[heatmap_idx].z = _display_vector_grid(
                landscape,
                context.curvature_filtration,
            ).tolist()
            _update_parameter_guides(
                fig=vector_fig,
                guide_indices=guide_indices,
                context=context,
                radius_value=r_value,
                curvature_value=c_value,
            )
            _update_vector_axes(vector_fig, context)
            _update_vector_title(
                vector_fig,
                f"Landscape (degree {degree}, level {level})",
            )

        value_label.value = (
            "<div style='font-size:18px; line-height:1.35'>"
            f"<b>Landscape value:</b> {landscape_value:.2f} "
            f"&nbsp;&nbsp; <span>r={r_value:.2f}, c={c_value:.2f}</span>"
            "</div>"
        )

    controls.radius_slider.observe(_update, names="value")
    controls.curvature_slider.observe(_update, names="value")
    level_slider.observe(_update, names="value")
    if degree_dropdown is not None:
        degree_dropdown.observe(_sync_level_options, names="value")
        degree_dropdown.observe(_update, names="value")

    _update()

    control_rows = [
        widgets.HBox([controls.radius_slider]),
        widgets.HBox([controls.curvature_slider]),
    ]
    vector_controls = [level_slider]
    if degree_dropdown is not None:
        vector_controls.insert(0, degree_dropdown)
    control_rows.append(widgets.HBox(vector_controls))
    control_rows.append(value_label)

    figure_row = widgets.HBox([filtration_view.fig, vector_fig])
    widget = widgets.VBox([widgets.VBox(control_rows), figure_row])
    if _browser_renderer_requested(renderer):
        _write_vectorized_filtration_browser_html(
            filtration_fig=filtration_view.fig,
            vector_fig=vector_fig,
            context=context,
            values=landscapes,
            kind="landscape",
            degrees=degrees,
            selected_degree=selected_degree,
            selected_level=int(level_slider.value),
            initial_radius=float(controls.radius_slider.value),
            initial_curvature=float(controls.curvature_slider.value),
            heatmap_idx=heatmap_idx,
            guide_indices=guide_indices,
            title=title,
        )
    if as_marimo:
        return _as_marimo_anywidget(widget)
    return widget


def _browser_renderer_requested(renderer):
    if renderer in (None, "widget"):
        return False
    if renderer == "browser":
        return True
    raise ValueError("renderer must be None, 'widget', or 'browser'.")


def _write_vectorized_filtration_browser_html(
    *,
    filtration_fig,
    vector_fig,
    context,
    values,
    kind,
    degrees,
    selected_degree,
    selected_level,
    initial_radius,
    initial_curvature,
    heatmap_idx,
    guide_indices,
    title,
):
    """Open a standalone browser version with JavaScript-backed controls."""
    import html
    import json
    import tempfile
    import webbrowser

    import plotly.graph_objects as go
    import plotly.io as pio

    def _trace_index(fig, name):
        return next(
            (idx for idx, trace in enumerate(fig.data) if trace.name == name),
            None,
        )

    def _json_safe(value):
        if isinstance(value, np.ndarray):
            return _json_safe(value.tolist())
        if isinstance(value, dict):
            return {str(key): _json_safe(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [_json_safe(item) for item in value]
        if isinstance(value, (np.integer, int)):
            return int(value)
        if isinstance(value, (np.floating, float)):
            value = float(value)
            return value if np.isfinite(value) else None
        return value

    if kind == "hilbert_matrix":
        browser_values = {
            degree: _display_vector_grid(
                values[degree], context.curvature_filtration
            )
            for degree in degrees
        }
        value_name = "Hilbert value"
    else:
        browser_values = {
            degree: [
                _display_vector_grid(level, context.curvature_filtration)
                for level in values[degree]
            ]
            for degree in degrees
        }
        value_name = "Landscape value"

    radius_idx = int(
        np.argmin(np.abs(context.radius_values - float(initial_radius)))
    )
    curvature_idx = int(
        np.argmin(np.abs(context.curvature_values - float(initial_curvature)))
    )
    state = _json_safe(
        {
            "V": context.V,
            "eu": context.eu,
            "ev": context.ev,
            "T": context.T,
            "reqV": context.reqV,
            "reqE": context.reqE,
            "reqT": context.reqT,
            "radiusValues": context.radius_values,
            "curvatureValues": context.curvature_values,
            "values": browser_values,
            "kind": kind,
            "degrees": degrees,
            "selectedDegree": selected_degree,
            "selectedLevel": selected_level,
            "initialRadiusIdx": radius_idx,
            "initialCurvatureIdx": curvature_idx,
            "triangleIdx": _trace_index(filtration_fig, "Triangles"),
            "edgeIdx": _trace_index(filtration_fig, "Edges"),
            "vertexIdx": _trace_index(filtration_fig, "Vertices"),
            "heatmapIdx": heatmap_idx,
            "radiusGuideIdx": guide_indices.radius_line,
            "curvatureGuideIdx": guide_indices.curvature_line,
            "markerIdx": guide_indices.marker,
            "valueName": value_name,
        }
    )

    filtration_html = pio.to_html(
        go.Figure(filtration_fig),
        include_plotlyjs=True,
        full_html=False,
        div_id="filtration-plot",
    )
    vector_html = pio.to_html(
        go.Figure(vector_fig),
        include_plotlyjs=False,
        full_html=False,
        div_id="vectorization-plot",
    )
    escaped_title = html.escape(str(title))
    state_json = json.dumps(state, allow_nan=False)
    html_text = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{escaped_title}</title>
  <style>
    body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 12px 24px; padding: 14px 18px 0; }}
    .control {{ align-items: center; display: grid; gap: 8px; grid-template-columns: auto minmax(180px, 360px) 70px; }}
    .plots {{ display: flex; overflow-x: auto; }}
    .value {{ flex-basis: 100%; font-size: 18px; }}
    input[type="range"] {{ width: 100%; }}
    select {{ min-width: 90px; }}
  </style>
</head>
<body>
  <div class="controls">
    <label class="control"><span>radius</span><input id="radius-slider" type="range"><output id="radius-value"></output></label>
    <label class="control"><span>curvature</span><input id="curvature-slider" type="range"><output id="curvature-value"></output></label>
    <label id="degree-control"><span>degree </span><select id="degree-select"></select></label>
    <label id="level-control"><span>level </span><select id="level-select"></select></label>
    <div id="selected-value" class="value"></div>
  </div>
  <div class="plots">{filtration_html}{vector_html}</div>
  <script>
    const state = {state_json};
    const filtrationPlot = document.getElementById("filtration-plot");
    const vectorPlot = document.getElementById("vectorization-plot");
    const radiusSlider = document.getElementById("radius-slider");
    const curvatureSlider = document.getElementById("curvature-slider");
    const degreeSelect = document.getElementById("degree-select");
    const levelSelect = document.getElementById("level-select");

    function configureSlider(slider, values, initialIndex) {{
      slider.min = 0;
      slider.max = values.length - 1;
      slider.step = 1;
      slider.value = initialIndex;
    }}

    function selectedGrid() {{
      const degreeValues = state.values[degreeSelect.value];
      return state.kind === "landscape" ? degreeValues[Number(levelSelect.value)] : degreeValues;
    }}

    function updateLevelOptions() {{
      if (state.kind !== "landscape") return;
      const previous = Number(levelSelect.value || 0);
      const count = state.values[degreeSelect.value].length;
      levelSelect.replaceChildren();
      for (let level = 0; level < count; level += 1) {{
        levelSelect.add(new Option(String(level), String(level)));
      }}
      levelSelect.value = String(Math.min(previous, count - 1));
    }}

    function visible(requiredRows, index, curvatureIdx, radiusValue) {{
      const required = requiredRows[index][curvatureIdx];
      return required !== null && radiusValue >= required;
    }}

    function update() {{
      const radiusIdx = Number(radiusSlider.value);
      const curvatureIdx = Number(curvatureSlider.value);
      const radius = state.radiusValues[radiusIdx];
      const curvature = state.curvatureValues[curvatureIdx];

      document.getElementById("radius-value").value = Number(radius).toPrecision(4);
      document.getElementById("curvature-value").value = Number(curvature).toPrecision(4);

      if (state.triangleIdx !== null) {{
        const i = [], j = [], k = [];
        for (let idx = 0; idx < state.T.length; idx += 1) {{
          if (visible(state.reqT, idx, curvatureIdx, radius)) {{
            i.push(state.T[idx][0]); j.push(state.T[idx][1]); k.push(state.T[idx][2]);
          }}
        }}
        Plotly.restyle(filtrationPlot, {{i: [i], j: [j], k: [k]}}, [state.triangleIdx]);
      }}
      if (state.edgeIdx !== null) {{
        const x = [], y = [], z = [];
        for (let idx = 0; idx < state.eu.length; idx += 1) {{
          if (visible(state.reqE, idx, curvatureIdx, radius)) {{
            const u = state.eu[idx], v = state.ev[idx];
            x.push(state.V[u][0], state.V[v][0], null);
            y.push(state.V[u][1], state.V[v][1], null);
            z.push(state.V[u][2], state.V[v][2], null);
          }}
        }}
        Plotly.restyle(filtrationPlot, {{x: [x], y: [y], z: [z]}}, [state.edgeIdx]);
      }}
      if (state.vertexIdx !== null) {{
        const x = [], y = [], z = [];
        for (let idx = 0; idx < state.V.length; idx += 1) {{
          if (visible(state.reqV, idx, curvatureIdx, radius)) {{
            x.push(state.V[idx][0]); y.push(state.V[idx][1]); z.push(state.V[idx][2]);
          }}
        }}
        Plotly.restyle(filtrationPlot, {{x: [x], y: [y], z: [z]}}, [state.vertexIdx]);
      }}

      const grid = selectedGrid();
      const value = grid[curvatureIdx][radiusIdx];
      const markerText = state.kind === "hilbert_matrix" && value !== null ? String(Math.round(value)) : "";
      Plotly.restyle(vectorPlot, {{z: [grid]}}, [state.heatmapIdx]);
      Plotly.restyle(vectorPlot, {{x: [[radius, radius]], y: [[state.curvatureValues[0], state.curvatureValues[state.curvatureValues.length - 1]]]}}, [state.radiusGuideIdx]);
      Plotly.restyle(vectorPlot, {{x: [[state.radiusValues[0], state.radiusValues[state.radiusValues.length - 1]]], y: [[curvature, curvature]]}}, [state.curvatureGuideIdx]);
      Plotly.restyle(vectorPlot, {{x: [[radius]], y: [[curvature]], text: [[markerText]], mode: state.kind === "hilbert_matrix" ? "markers+text" : "markers", textposition: "top right"}}, [state.markerIdx]);

      const degree = degreeSelect.value;
      const suffix = state.kind === "landscape" ? ` (degree ${{degree}}, level ${{levelSelect.value}})` : ` (degree ${{degree}})`;
      Plotly.relayout(filtrationPlot, {{"title.text": `Filtration slice — curvature=${{Number(curvature).toPrecision(6)}}, radius=${{Number(radius).toPrecision(6)}}`}});
      Plotly.relayout(vectorPlot, {{"title.text": `${{state.kind === "landscape" ? "Landscape" : "Hilbert matrix"}}${{suffix}}`}});
      const displayValue = value === null ? "NA" : state.kind === "hilbert_matrix" ? String(Math.round(value)) : Number(value).toFixed(2);
      document.getElementById("selected-value").innerHTML = `<b>${{state.valueName}}:</b> ${{displayValue}} &nbsp;&nbsp; r=${{Number(radius).toFixed(2)}}, c=${{Number(curvature).toFixed(2)}}`;
    }}

    configureSlider(radiusSlider, state.radiusValues, state.initialRadiusIdx);
    configureSlider(curvatureSlider, state.curvatureValues, state.initialCurvatureIdx);
    for (const degree of state.degrees) degreeSelect.add(new Option(String(degree), String(degree)));
    degreeSelect.value = String(state.selectedDegree);
    document.getElementById("degree-control").hidden = state.degrees.length === 1;
    document.getElementById("level-control").hidden = state.kind !== "landscape";
    updateLevelOptions();
    if (state.kind === "landscape") levelSelect.value = String(state.selectedLevel);
    radiusSlider.addEventListener("input", update);
    curvatureSlider.addEventListener("input", update);
    degreeSelect.addEventListener("change", () => {{ updateLevelOptions(); update(); }});
    levelSelect.addEventListener("change", update);
    update();
  </script>
</body>
</html>
"""

    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        suffix=".html",
        prefix="vectorized_filtration_",
        delete=False,
    ) as file:
        file.write(html_text)
        path = file.name

    webbrowser.open(f"file://{path}")
    return path


class _Context:
    def __init__(
        self,
        *,
        spec,
        filtration_spec,
        mesh,
        bifiltration,
        V,
        E,
        T,
        radius_values,
        curvature_values,
        internal_curvature_values,
        reqV,
        reqE,
        reqT,
    ):
        self.spec = spec
        self.filtration_spec = filtration_spec
        self.mesh = mesh
        self.bifiltration = bifiltration
        self.V = V
        self.E = E
        self.eu = np.asarray(E[:, 0], dtype=int)
        self.ev = np.asarray(E[:, 1], dtype=int)
        self.T = T
        self.radius_values = radius_values
        self.curvature_values = curvature_values
        self.internal_curvature_values = internal_curvature_values
        self.reqV = reqV
        self.reqE = reqE
        self.reqT = reqT
        self.resolution = (radius_values.size, curvature_values.size)
        self.curvature_filtration = filtration_spec.curvature_filtration
        self.n_vertices = V.shape[0]
        self.n_edges = self.eu.shape[0]
        self.n_triangles = T.shape[0]


class _Controls:
    def __init__(self, *, radius_slider, curvature_slider):
        self.radius_slider = radius_slider
        self.curvature_slider = curvature_slider


class _GuideIndices:
    def __init__(self, *, radius_line, curvature_line, marker):
        self.radius_line = radius_line
        self.curvature_line = curvature_line
        self.marker = marker


class _FiltrationView:
    def __init__(self, *, widget, fig, c_slider, r_slider):
        self.widget = widget
        self.fig = fig
        self.c_slider = c_slider
        self.r_slider = r_slider


def _require_interactive_dependencies():
    try:
        import ipywidgets as widgets
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "Interactive vectorized filtration plots require plotly and "
            "ipywidgets."
        ) from exc
    return widgets, go


def _build_context(t_vectorize):
    spec = t_vectorize.vectorization_specification
    filtration = t_vectorize.t_mph.t_filtration
    filtration_spec = filtration.filtration_specification
    if filtration_spec.distance_filtration != "geodesic":
        raise ValueError("Interactive vectorized filtration plots require a geodesic filtration.")
    mesh = filtration.t_bio_data.mesh
    V, E, T, filtvalsV, filtvalsE, filtvalsT = _bifiltration_arrays(
        filtration.filtration
    )

    radius_values, curvature_values = _vectorization_grids(spec)
    internal_curvature_values = np.asarray(
        [
            _curvature_to_bifiltration_coordinate(
                curvature_threshold=value,
                curvature_filtration=filtration_spec.curvature_filtration,
            )
            for value in curvature_values
        ],
        dtype=float,
    )

    reqV = _required_radii(filtvalsV, internal_curvature_values)
    reqE = _required_radii(filtvalsE, internal_curvature_values)
    reqT = _required_radii(filtvalsT, internal_curvature_values)

    return _Context(
        spec=spec,
        filtration_spec=filtration_spec,
        mesh=mesh,
        bifiltration=filtration.filtration,
        V=V,
        E=E,
        T=T,
        radius_values=radius_values,
        curvature_values=curvature_values,
        internal_curvature_values=internal_curvature_values,
        reqV=reqV,
        reqE=reqE,
        reqT=reqT,
    )


def _vectorization_grids(spec):
    """Sample ordered range pairs at the configured positive integer resolution."""
    distance_size, curvature_size = spec.resolution
    return (
        np.linspace(*spec.distance_range, distance_size),
        np.linspace(*spec.curvature_range, curvature_size),
    )


def _select_degree(degrees, initial_degree):
    if initial_degree is None:
        return int(degrees[0])
    initial_degree = int(initial_degree)
    if initial_degree not in degrees:
        raise ValueError(
            f"initial_degree={initial_degree} is not in available degrees {degrees}."
        )
    return initial_degree


def _hilbert_arrays(t_vectorize, degrees, resolution):
    matrices = {}
    for degree in degrees:
        matrix = np.asarray(t_vectorize.computed[degree], dtype=float)
        if matrix.shape != resolution:
            raise ValueError(
                f"Hilbert matrix for degree {degree} has shape {matrix.shape}, "
                f"expected {resolution}."
            )
        matrices[degree] = matrix
    return matrices


def _landscape_arrays(t_vectorize, degrees, resolution):
    landscapes = {}
    for degree in degrees:
        key = f"landscape_degree_{degree}"
        degree_landscapes = np.asarray(t_vectorize.computed[key], dtype=float)
        if degree_landscapes.ndim != 3:
            raise ValueError(f"{key} must have shape (levels, x, y).")
        if degree_landscapes.shape[1:] != resolution:
            raise ValueError(
                f"{key} has grid shape {degree_landscapes.shape[1:]}, "
                f"expected {resolution}."
            )
        if degree_landscapes.shape[0] < 1:
            raise ValueError(f"{key} must contain at least one landscape level.")
        landscapes[degree] = degree_landscapes
    return landscapes


def _select_level(degree_landscapes, initial_level):
    initial_level = int(initial_level)
    if initial_level < 0 or initial_level >= degree_landscapes.shape[0]:
        return 0
    return initial_level


def _level_options(degree_landscapes):
    return [(str(level), int(level)) for level in range(degree_landscapes.shape[0])]


def _required_radii(filtvals_lists, internal_curvature_values):
    required = np.full(
        (len(filtvals_lists), internal_curvature_values.size),
        np.inf,
        dtype=float,
    )
    for simplex_idx, corners in enumerate(filtvals_lists):
        for c_idx, curvature_value in enumerate(internal_curvature_values):
            required[simplex_idx, c_idx] = required_radius_at_curvature(
                corners,
                curvature_value,
            )
    return required


def _display_vector_grid(values, curvature_filtration):
    display_values = np.asarray(values, dtype=float).T
    if curvature_filtration == "superlevel":
        display_values = np.flipud(display_values)
    return display_values


def _array_curvature_index(public_c_idx, res_y, curvature_filtration):
    public_c_idx = int(public_c_idx)
    if curvature_filtration == "superlevel":
        return int(res_y - 1 - public_c_idx)
    return public_c_idx


def _panel_width(total_width, fraction):
    return int(max(320, round(float(total_width) * float(fraction))))


def _create_filtration_view_widget(
    *,
    context,
    width,
    height,
    title,
    show_context_mesh,
    context_opacity,
    context_color,
    show_vertices,
    show_edges,
    show_triangles,
    vertex_size,
    vertex_color,
    vertex_opacity,
    edge_width,
    edge_color,
    edge_opacity,
    triangle_color,
    triangle_opacity,
    triangle_flatshading,
    show_axes,
    background_color,
):
    widget = plot_mesh_bifiltration_interactive(
        bifiltration=context.bifiltration,
        mesh=context.mesh,
        c_values=context.internal_curvature_values,
        r_values=context.radius_values,
        show_vertices=show_vertices,
        show_edges=show_edges,
        show_triangles=show_triangles,
        vertex_size=vertex_size,
        vertex_color=vertex_color,
        vertex_opacity=vertex_opacity,
        edge_width=edge_width,
        edge_color=edge_color,
        edge_opacity=edge_opacity,
        triangle_color=triangle_color,
        triangle_opacity=triangle_opacity,
        triangle_flatshading=triangle_flatshading,
        title=title,
        height=height,
        width=width,
        show_context_mesh=show_context_mesh,
        context_opacity=context_opacity,
        context_color=context_color,
        show_axes=show_axes,
        background_color=background_color,
    )
    controls = widget.children[0]
    fig = widget.children[1]
    c_slider = controls.children[0].children[0]
    r_slider = controls.children[1].children[0]
    return _FiltrationView(
        widget=widget,
        fig=fig,
        c_slider=c_slider,
        r_slider=r_slider,
    )


def _sync_filtration_view(filtration_view, context, r_idx, c_idx):
    # Drive the exact sliders/update callback created by plot_mesh_bifiltration_interactive.
    filtration_view.c_slider.value = float(context.internal_curvature_values[int(c_idx)])
    filtration_view.r_slider.value = float(context.radius_values[int(r_idx)])


def _create_vector_figure(
    *,
    go,
    vector_title,
    width,
    height,
    background_color,
):
    return go.FigureWidget(
        layout=go.Layout(
            title=vector_title,
            width=width,
            height=height,
            margin=dict(l=45, r=20, t=50, b=45),
            paper_bgcolor=background_color,
            plot_bgcolor=background_color,
            showlegend=False,
        )
    )


def _add_parameter_guides(fig, go):
    radius_line_idx = len(fig.data)
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="lines",
            line=dict(color="white", width=1.8, dash="dash"),
            name="Radius guide",
            hoverinfo="skip",
            showlegend=False,
        )
    )
    curvature_line_idx = len(fig.data)
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="lines",
            line=dict(color="white", width=1.8, dash="dash"),
            name="Curvature guide",
            hoverinfo="skip",
            showlegend=False,
        )
    )
    marker_idx = len(fig.data)
    fig.add_trace(
        go.Scatter(
            x=[],
            y=[],
            mode="markers",
            marker=dict(
                color="white",
                size=7,
                symbol="circle",
                line=dict(color="black", width=1.0),
            ),
            name="Selected value",
            hovertemplate=(
                "radius=%{x:.2f}<br>"
                "curvature=%{y:.2f}<extra></extra>"
            ),
        )
    )
    return _GuideIndices(
        radius_line=radius_line_idx,
        curvature_line=curvature_line_idx,
        marker=marker_idx,
    )


def _update_parameter_guides(
    *,
    fig,
    guide_indices,
    context,
    radius_value,
    curvature_value,
    marker_text=None,
):
    fig.data[guide_indices.radius_line].x = [radius_value, radius_value]
    fig.data[guide_indices.radius_line].y = [
        float(context.curvature_values[0]),
        float(context.curvature_values[-1]),
    ]
    fig.data[guide_indices.curvature_line].x = [
        float(context.radius_values[0]),
        float(context.radius_values[-1]),
    ]
    fig.data[guide_indices.curvature_line].y = [curvature_value, curvature_value]
    fig.data[guide_indices.marker].x = [radius_value]
    fig.data[guide_indices.marker].y = [curvature_value]
    if marker_text is not None:
        fig.data[guide_indices.marker].mode = "markers+text"
        fig.data[guide_indices.marker].text = [marker_text]
        fig.data[guide_indices.marker].textposition = "top right"


def _build_shared_controls(
    *,
    widgets,
    context,
    initial_radius,
    initial_curvature,
):
    radius_value = _nearest_grid_value(context.radius_values, initial_radius)
    curvature_value = _nearest_grid_value(context.curvature_values, initial_curvature)
    radius_slider = widgets.SelectionSlider(
        options=_slider_options(context.radius_values),
        value=radius_value,
        description="radius",
        continuous_update=True,
        readout=True,
        layout=widgets.Layout(width="760px"),
    )
    curvature_slider = widgets.SelectionSlider(
        options=_slider_options(context.curvature_values),
        value=curvature_value,
        description="curvature",
        continuous_update=True,
        readout=True,
        layout=widgets.Layout(width="760px"),
    )
    return _Controls(
        radius_slider=radius_slider,
        curvature_slider=curvature_slider,
    )


def _degree_dropdown(widgets, degrees, selected_degree):
    if len(degrees) == 1:
        return None
    return widgets.Dropdown(
        options=[(f"degree {degree}", int(degree)) for degree in degrees],
        value=int(selected_degree),
        description="degree",
        layout=widgets.Layout(width="180px"),
    )


def _slider_options(values):
    return [(format(float(value), ".2f"), float(value)) for value in values]


def _nearest_grid_value(values, requested_value):
    values = np.asarray(values, dtype=float)
    if requested_value is None:
        return float(values[0])
    idx = int(np.argmin(np.abs(values - float(requested_value))))
    return float(values[idx])


def _slider_indices(context, controls):
    r_value = float(controls.radius_slider.value)
    c_value = float(controls.curvature_slider.value)
    r_idx = int(np.argmin(np.abs(context.radius_values - r_value)))
    c_idx = int(np.argmin(np.abs(context.curvature_values - c_value)))
    return r_idx, c_idx, float(context.radius_values[r_idx]), float(
        context.curvature_values[c_idx]
    )


def _update_vector_axes(fig, context):
    fig.update_xaxes(
        title_text="Geodesic radius",
        range=[float(context.radius_values[0]), float(context.radius_values[-1])],
    )
    fig.update_yaxes(
        title_text="Curvature threshold",
        range=[
            float(context.curvature_values[0]),
            float(context.curvature_values[-1]),
        ],
    )


def _update_vector_title(fig, title):
    fig.layout.title = title


def _finite_percentile(arrays, percentile, default):
    finite_values = []
    for values in arrays:
        flat = np.asarray(values, dtype=float).ravel()
        finite_values.append(flat[np.isfinite(flat)])
    finite_values = [values for values in finite_values if values.size]
    if not finite_values:
        return default
    return float(np.percentile(np.concatenate(finite_values), percentile))


def _finite_max(arrays, default):
    max_value = None
    for values in arrays:
        finite = np.asarray(values, dtype=float)
        finite = finite[np.isfinite(finite)]
        if finite.size == 0:
            continue
        value = float(np.max(finite))
        max_value = value if max_value is None else max(max_value, value)
    return default if max_value is None else max_value
