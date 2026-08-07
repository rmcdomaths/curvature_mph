import numpy as np
import trimesh
from constants.bifiltration_types import SimplicialBifiltration
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from plot.plot_meshes import set_3d_axes_equal, style_3d_mesh_axis, plot_mesh_surface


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


def plot_mesh_bifiltration_slice(
    bifiltration: SimplicialBifiltration,
    mesh: trimesh.Trimesh,
    radius_threshold: float,
    curvature_threshold: float,
    ax=None,
    *,
    curvature_filtration: str = "sublevel",
    show_context_mesh: bool = True,
    context_color: str = "0.82",
    context_alpha: float = 0.2,
    show_vertices: bool = True,
    show_edges: bool = True,
    show_triangles: bool = True,
    vertex_size: float = 1.8,
    vertex_marker: str = "o",
    vertex_color: str = "#7f1d1d",
    vertex_alpha: float = 0.85,
    edge_color: str = "#1d4ed8",
    edge_alpha: float = 0.9,
    edge_width: float = 0.5,
    triangle_color: str = "#f97316",
    triangle_alpha: float = 0.62,
    view=None,
    show_axes: bool = False,
    title: str | None = None,
    box_zoom: float | None = None,
):
    """
    Plot a static geodesic bifiltration slice on a Matplotlib 3D axis.

    Parameters
    ----------
    bifiltration:
        Bifiltration object with `V`, `E`, `T`, `filtvalsV`, `filtvalsE`, and
        `filtvalsT`.
    mesh:
        Reference mesh used for optional context geometry and axis limits.
    radius_threshold:
        Geodesic radius threshold in the bifiltration.
    curvature_threshold:
        Public curvature threshold. For superlevel filtrations this is kept in
        natural curvature coordinates and converted internally.
    curvature_filtration:
        Either `"sublevel"` or `"superlevel"`.

    Returns
    -------
    fig, ax, counts
        `counts` contains selected and total vertex/edge/triangle counts.
    """
    import matplotlib.pyplot as plt

    if curvature_filtration not in {"sublevel", "superlevel"}:
        raise ValueError("curvature_filtration must be 'sublevel' or 'superlevel'.")

    V, E, T, filtvalsV, filtvalsE, filtvalsT = _bifiltration_arrays(bifiltration)
    radius_threshold = float(radius_threshold)
    curvature_threshold = float(curvature_threshold)
    if not np.isfinite(radius_threshold) or not np.isfinite(curvature_threshold):
        raise ValueError("radius_threshold and curvature_threshold must be finite.")

    bifiltration_curvature = _curvature_to_bifiltration_coordinate(
        curvature_threshold=curvature_threshold,
        curvature_filtration=curvature_filtration,
    )

    vmask = _slice_mask(
        filtvalsV,
        radius_threshold=radius_threshold,
        curvature_threshold=bifiltration_curvature,
    )
    emask = _slice_mask(
        filtvalsE,
        radius_threshold=radius_threshold,
        curvature_threshold=bifiltration_curvature,
    )
    tmask = _slice_mask(
        filtvalsT,
        radius_threshold=radius_threshold,
        curvature_threshold=bifiltration_curvature,
    )

    if ax is None:
        fig = plt.figure(figsize=(6, 6))
        ax = fig.add_subplot(111, projection="3d")
    else:
        fig = ax.get_figure()

    _prefer_slice_artists_over_context_mesh(ax)

    if show_context_mesh:
        _, _, context_collection = plot_mesh_surface(
            mesh,
            ax=ax,
            color=context_color,
            alpha=context_alpha,
            view=view,
            add_lighting=False,
            show_axes=show_axes,
        )
        context_collection.set_zorder(0)

    if show_triangles and np.any(tmask):
        selected_triangles = T[tmask]
        triangle_collection = Poly3DCollection(
            V[selected_triangles],
            facecolors=triangle_color,
            edgecolors="none",
            linewidths=0.0,
            alpha=triangle_alpha,
        )
        triangle_collection.set_zorder(2)
        ax.add_collection3d(triangle_collection)

    if show_edges and np.any(emask):
        segments = V[E[emask]]
        edge_collection = Line3DCollection(
            segments,
            colors=edge_color,
            linewidths=edge_width,
            alpha=edge_alpha,
        )
        edge_collection.set_zorder(3)
        ax.add_collection3d(edge_collection)

    if show_vertices and np.any(vmask):
        selected_vertices = V[vmask]
        vertex_collection = ax.scatter(
            selected_vertices[:, 0],
            selected_vertices[:, 1],
            selected_vertices[:, 2],
            s=vertex_size,
            marker=vertex_marker,
            c=vertex_color,
            edgecolors="none",
            linewidths=0.0,
            alpha=vertex_alpha,
            depthshade=False,
        )
        vertex_collection.set_zorder(4)

    set_3d_axes_equal(ax, np.asarray(mesh.vertices, dtype=float))
    if box_zoom is not None:
        try:
            ax.set_box_aspect((1, 1, 1), zoom=float(box_zoom))
        except TypeError:
            ax.set_box_aspect((1, 1, 1))
    if view is not None:
        if len(view) != 2:
            raise ValueError("view must be a two-value sequence: (elev, azim).")
        ax.view_init(elev=float(view[0]), azim=float(view[1]))
    style_3d_mesh_axis(ax, show_axes=show_axes)

    if title is None:
        comparator = "<=" if curvature_filtration == "sublevel" else ">="
        title = (
            f"r <= {radius_threshold:.2f}, "
            f"curvature {comparator} {float(curvature_threshold):.2f}"
        )
    ax.set_title(title)

    counts = {
        "vertices": int(np.count_nonzero(vmask)),
        "edges": int(np.count_nonzero(emask)),
        "triangles": int(np.count_nonzero(tmask)),
        "total_vertices": int(V.shape[0]),
        "total_edges": int(E.shape[0]),
        "total_triangles": int(T.shape[0]),
    }
    return fig, ax, counts


def _prefer_slice_artists_over_context_mesh(ax) -> None:
    """
    Keep selected simplices visually above the translucent context mesh.

    Matplotlib's 3D painter's algorithm sorts each collection as a whole. A
    full-mesh Poly3DCollection can therefore be drawn over vertices and edges
    that are on the visible surface. Manual z-order keeps the context mesh as
    context while preserving triangle/edge/vertex layering within the slice.
    """
    if hasattr(ax, "computed_zorder"):
        ax.computed_zorder = False


def _bifiltration_arrays(bifiltration):
    V = np.asarray(bifiltration.V, dtype=float)
    E = np.asarray(bifiltration.E, dtype=int)
    T = np.asarray(bifiltration.T, dtype=int)
    filtvalsV = bifiltration.filtvalsV
    filtvalsE = bifiltration.filtvalsE
    filtvalsT = bifiltration.filtvalsT
    if len(filtvalsV) != V.shape[0]:
        raise ValueError("bifiltration.filtvalsV must match bifiltration.V.")
    if len(filtvalsE) != E.shape[0]:
        raise ValueError("bifiltration.filtvalsE must match bifiltration.E.")
    if len(filtvalsT) != T.shape[0]:
        raise ValueError("bifiltration.filtvalsT must match bifiltration.T.")
    return V, E, T, filtvalsV, filtvalsE, filtvalsT


def _curvature_to_bifiltration_coordinate(
    curvature_threshold: float,
    curvature_filtration: str,
) -> float:
    if curvature_filtration == "superlevel":
        return -float(curvature_threshold)
    if curvature_filtration == "sublevel":
        return float(curvature_threshold)
    raise ValueError("curvature_filtration must be 'sublevel' or 'superlevel'.")


def _slice_mask(
    filtvals_lists,
    radius_threshold: float,
    curvature_threshold: float,
) -> np.ndarray:
    return np.asarray(
        [
            radius_threshold >= _required_r_at_c(corners, curvature_threshold)
            for corners in filtvals_lists
        ],
        dtype=bool,
    )


def _required_r_at_c(corners, c, tol=1e-12):
    """Return the first radius needed at curvature coordinate c."""
    if not corners:
        return np.inf
    if c < corners[-1][1] - tol:
        return np.inf
    if c >= corners[0][1] - tol:
        return float(corners[0][0])

    lo, hi = 0, len(corners) - 1
    ans = None
    while lo <= hi:
        mid = (lo + hi) // 2
        cmid = corners[mid][1]
        if cmid <= c + tol:
            ans = mid
            hi = mid - 1
        else:
            lo = mid + 1

    return float(corners[ans][0]) if ans is not None else np.inf


def _write_mesh_bifiltration_browser_html(
    *,
    fig,
    V,
    eu,
    ev,
    T,
    cs,
    rs,
    reqV,
    reqE,
    reqT,
    tri_idx,
    edge_idx,
    vert_idx,
    title,
    open_browser: bool = True,
):
    import html
    import json
    import tempfile
    import webbrowser

    import plotly.graph_objects as go
    import plotly.io as pio

    def _finite_or_none(value):
        value = float(value)
        return value if np.isfinite(value) else None

    def _json_script_value(value):
        return json.dumps(value, allow_nan=False)

    plot_div_id = "bifiltration-plot"
    plot_html = pio.to_html(
        go.Figure(fig),
        include_plotlyjs=True,
        full_html=False,
        div_id=plot_div_id,
    )
    state = {
        "V": np.asarray(V, dtype=float).tolist(),
        "eu": np.asarray(eu, dtype=int).tolist(),
        "ev": np.asarray(ev, dtype=int).tolist(),
        "T": np.asarray(T, dtype=int).tolist(),
        "cs": np.asarray(cs, dtype=float).tolist(),
        "rs": np.asarray(rs, dtype=float).tolist(),
        "reqV": [[_finite_or_none(x) for x in row] for row in reqV],
        "reqE": [[_finite_or_none(x) for x in row] for row in reqE],
        "reqT": [[_finite_or_none(x) for x in row] for row in reqT],
        "triIdx": tri_idx,
        "edgeIdx": edge_idx,
        "vertIdx": vert_idx,
        "title": str(title),
    }

    escaped_title = html.escape(str(title))
    html_text = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>{escaped_title}</title>
  <style>
    body {{
      margin: 0;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #fff;
      color: #111;
    }}
    .controls {{
      box-sizing: border-box;
      display: grid;
      gap: 10px;
      max-width: 760px;
      padding: 14px 16px 4px;
    }}
    .control-row {{
      align-items: center;
      display: grid;
      gap: 10px;
      grid-template-columns: 24px minmax(180px, 1fr) 90px;
    }}
    input[type="range"] {{
      width: 100%;
    }}
    .counts {{
      font-size: 14px;
      padding-top: 2px;
    }}
  </style>
</head>
<body>
  <div class="controls">
    <label class="control-row">
      <span>c</span>
      <input id="c-slider" type="range" min="0" max="{len(cs) - 1}" step="1" value="0">
      <output id="c-value"></output>
    </label>
    <label class="control-row">
      <span>r</span>
      <input id="r-slider" type="range" min="0" max="{len(rs) - 1}" step="1" value="0">
      <output id="r-value"></output>
    </label>
    <div id="counts" class="counts"></div>
  </div>
  {plot_html}
  <script>
    const state = {_json_script_value(state)};
    const plotDiv = document.getElementById("{plot_div_id}");
    const cSlider = document.getElementById("c-slider");
    const rSlider = document.getElementById("r-slider");
    const cValue = document.getElementById("c-value");
    const rValue = document.getElementById("r-value");
    const counts = document.getElementById("counts");

    function formatValue(value) {{
      return Number(value).toPrecision(4).replace(/\\.0+$/, "");
    }}

    function isVisible(requiredRows, index, cIdx, rVal) {{
      const required = requiredRows[index][cIdx];
      return required !== null && rVal >= required;
    }}

    function updateBrowserFiltration() {{
      const cIdx = Number(cSlider.value);
      const rIdx = Number(rSlider.value);
      const cVal = state.cs[cIdx];
      const rVal = state.rs[rIdx];
      let nv = 0;
      let ne = 0;
      let nt = 0;

      cValue.value = formatValue(cVal);
      rValue.value = formatValue(rVal);

      if (state.triIdx !== null) {{
        const ti = [];
        const tj = [];
        const tk = [];
        for (let idx = 0; idx < state.T.length; idx += 1) {{
          if (isVisible(state.reqT, idx, cIdx, rVal)) {{
            const face = state.T[idx];
            ti.push(face[0]);
            tj.push(face[1]);
            tk.push(face[2]);
            nt += 1;
          }}
        }}
        Plotly.restyle(plotDiv, {{i: [ti], j: [tj], k: [tk]}}, [state.triIdx]);
      }}

      if (state.edgeIdx !== null) {{
        const x = [];
        const y = [];
        const z = [];
        for (let idx = 0; idx < state.eu.length; idx += 1) {{
          if (isVisible(state.reqE, idx, cIdx, rVal)) {{
            const u = state.eu[idx];
            const v = state.ev[idx];
            x.push(state.V[u][0], state.V[v][0], null);
            y.push(state.V[u][1], state.V[v][1], null);
            z.push(state.V[u][2], state.V[v][2], null);
            ne += 1;
          }}
        }}
        Plotly.restyle(plotDiv, {{x: [x], y: [y], z: [z]}}, [state.edgeIdx]);
      }}

      if (state.vertIdx !== null) {{
        const x = [];
        const y = [];
        const z = [];
        for (let idx = 0; idx < state.V.length; idx += 1) {{
          if (isVisible(state.reqV, idx, cIdx, rVal)) {{
            x.push(state.V[idx][0]);
            y.push(state.V[idx][1]);
            z.push(state.V[idx][2]);
            nv += 1;
          }}
        }}
        Plotly.restyle(plotDiv, {{x: [x], y: [y], z: [z]}}, [state.vertIdx]);
      }}

      Plotly.relayout(plotDiv, {{
        "title.text": `${{state.title}} — c=${{Number(cVal).toPrecision(6)}}, r=${{Number(rVal).toPrecision(6)}}`
      }});
      counts.innerHTML = `<b>|V|</b>=${{nv}} &nbsp;&nbsp; <b>|E|</b>=${{ne}} &nbsp;&nbsp; <b>|T|</b>=${{nt}}`;
    }}

    cSlider.addEventListener("input", updateBrowserFiltration);
    rSlider.addEventListener("input", updateBrowserFiltration);
    updateBrowserFiltration();
  </script>
</body>
</html>
"""

    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        suffix=".html",
        prefix="bifiltration_",
        delete=False,
    ) as file:
        file.write(html_text)
        path = file.name

    if open_browser:
        webbrowser.open(f"file://{path}")
    return path


def plot_mesh_bifiltration_interactive(
    bifiltration: SimplicialBifiltration,
    mesh: trimesh.Trimesh,
    *,
    # --- Slider grids / ranges ---
    c_values=None,              # if None: np.linspace(c_min, c_max, c_steps)
    r_values=None,              # if None: np.linspace(0.0, r_max, r_steps)
    c_min=None,                 # if None: inferred from corner lists
    c_max=None,                 # if None: inferred from corner lists
    r_max=None,                 # if None: inferred from corner lists
    c_steps: int = 100,
    r_steps: int = 100,

    # --- Display options ---
    show_vertices: bool = True,
    show_edges: bool = True,
    show_triangles: bool = True,
    vertex_size: float = 1.5,
    vertex_color: str = "crimson",
    vertex_opacity: float = 0.95,
    edge_width: float = 2.0,
    edge_color: str = "royalblue",
    edge_opacity: float = 0.95,
    triangle_color: str = "#E4572E",
    triangle_opacity: float = 0.45,
    triangle_flatshading: bool = False,
    title: str = "Bifiltration",
    height: int = 600,
    width: int = 600,
    show_context_mesh: bool = True,
    context_opacity: float = 0.12,
    context_color: str = "lightgrey",
    show_axes: bool = True,
    background_color: str = "white",
    browser: bool = False,
    as_marimo=False,
):
    """
    Interactive Jupyter viewer for bifiltration slices with Plotly + ipywidgets.

    The function renders vertices/edges/triangles present at slider-selected
    `(c, r)` values from an already-computed bifiltration.

    Parameters
    ----------
    bifiltration:
        A simplicial bifiltration object with attributes `V`, 'E', `T`,
        `filtvalsV`, `filtvalsE`, and optionally `filtvalsT`.
    mesh:
        Reference mesh (e.g., `trimesh.Trimesh`) used only for optional
        background context rendering.
    c_values:
        Optional iterable of c-grid values used by the c slider.
        If None, the grid is built as np.linspace(c_min, c_max, c_steps),
        where c_min/c_max are inferred from filtration corners unless provided.
    r_values:
        Optional iterable of r-grid values used by the r slider.
        If None, the grid is built as np.linspace(0.0, r_max, r_steps),
        where r_max is inferred from filtration corners unless provided.
    c_min, c_max:
        Optional c-range bounds used only when c_values is None.
    r_max:
        Optional upper bound for the auto r-grid.
        The lower bound for r is always fixed at 0.0.
    c_steps, r_steps:
        Number of samples for auto-generated c and r linspace grids.
    show_triangles, show_edges, show_vertices:
        Toggle visibility of simplex layers.
    triangle_opacity:
        Opacity for triangle surface layer (0.0 to 1.0).
    triangle_color, edge_color, vertex_color:
        Colors for each rendered simplex type.
    triangle_flatshading:
        If True, uses flat shading for triangles.
    edge_width, edge_opacity:
        Line width and opacity for edge layer.
    vertex_size, vertex_opacity:
        Marker size and opacity for vertex layer.
    show_context_mesh, context_opacity, context_color:
        Optional reference mesh in the background.
    show_axes, background_color:
        Scene styling controls for cleaner presentation/publication figures.
    browser:
        If True, also open a temporary standalone HTML version in the default
        browser while returning the normal widget unchanged.

    Returns
    -------
    ui : ipywidgets.VBox
        A widget containing sliders + the figure.
    """

    import plotly.graph_objects as go
    import ipywidgets as widgets

    bifilt = bifiltration


    V = np.asarray(bifilt.V, dtype=float)
    eu = np.asarray(bifilt.E[:,0], dtype=int)
    ev = np.asarray(bifilt.E[:,1], dtype=int)
    T = np.asarray(bifilt.T, dtype=int)
    filtvalsV = bifilt.filtvalsV
    filtvalsE = bifilt.filtvalsE
    filtvalsT = getattr(bifilt, "filtvalsT", None)
    if filtvalsT is None:
        filtvalsT = [[] for _ in range(T.shape[0])]

    n = V.shape[0]
    m = eu.shape[0]
    t = T.shape[0]

    # ----------------------------
    # Helpers
    # ----------------------------
    def _collect_c_bounds(filtvals_lists):
        cmin = None
        cmax = None
        for corners in filtvals_lists:
            for _r, c in corners:
                c = float(c)
                cmin = c if cmin is None else min(cmin, c)
                cmax = c if cmax is None else max(cmax, c)
        if cmin is None or cmax is None:
            return None, None
        return float(cmin), float(cmax)

    def _collect_r_max(filtvals_lists):
        rmax = 0.0
        for corners in filtvals_lists:
            for r, _c in corners:
                r = float(r)
                rmax = max(rmax, r)
        return float(rmax)

    def _edges_as_segments(mask):
        """Return x,y,z lists with JSON-safe separators for masked edges."""
        if not np.any(mask):
            return [], [], []
        uu = eu[mask]
        vv = ev[mask]
        x = []
        y = []
        z = []
        for u, v in zip(uu, vv):
            x.extend([float(V[u, 0]), float(V[v, 0]), None])
            y.extend([float(V[u, 1]), float(V[v, 1]), None])
            z.extend([float(V[u, 2]), float(V[v, 2]), None])
        return x, y, z

    # ----------------------------
    # Choose c grid and r range
    # ----------------------------
    if c_values is None:
        cmin_v, cmax_v = _collect_c_bounds(filtvalsV)
        cmin_e, cmax_e = _collect_c_bounds(filtvalsE)
        cmin_t, cmax_t = _collect_c_bounds(filtvalsT)

        cmins = [x for x in [cmin_v, cmin_e, cmin_t] if x is not None]
        cmaxs = [x for x in [cmax_v, cmax_e, cmax_t] if x is not None]

        inferred_cmin = min(cmins) if cmins else 0.0
        inferred_cmax = max(cmaxs) if cmaxs else 0.0

        cmin = inferred_cmin if c_min is None else float(c_min)
        cmax = inferred_cmax if c_max is None else float(c_max)
        if cmax < cmin:
            raise ValueError(f"c_max ({cmax}) must be >= c_min ({cmin}).")

        c_steps = int(max(1, c_steps))
        if np.isclose(cmin, cmax) or c_steps == 1:
            cs = np.array([cmin], dtype=float)
        else:
            cs = np.linspace(cmin, cmax, c_steps, dtype=float)
    else:
        cs = np.array(list(c_values), dtype=float)
        cs.sort()
        if cs.size == 0:
            cs = np.array([0.0], dtype=float)
        cs = np.unique(cs)

    if r_values is None:
        rmax_v = _collect_r_max(filtvalsV)
        rmax_e = _collect_r_max(filtvalsE)
        rmax_t = _collect_r_max(filtvalsT)
        inferred_rmax = max(rmax_v, rmax_e, rmax_t)
        rmax = inferred_rmax if r_max is None else float(r_max)
        if rmax < 0:
            raise ValueError(f"r_max ({rmax}) must be >= 0.")

        r_steps = int(max(1, r_steps))
        if np.isclose(rmax, 0.0) or r_steps == 1:
            rs = np.array([0.0], dtype=float)
        else:
            rs = np.linspace(0.0, rmax, r_steps, dtype=float)
    else:
        rs = np.array(list(r_values), dtype=float)
        rs.sort()
        if rs.size == 0:
            rs = np.array([0.0], dtype=float)
        if np.any(rs < 0):
            raise ValueError("All r_values must be >= 0. The r grid always starts at 0.")
        rs = np.unique(rs)

    # ----------------------------
    # Precompute required radii for each vertex/edge at each c in cs
    # ----------------------------
    reqV = np.full((n, cs.size), np.inf, dtype=float)
    for i in range(n):
        corners = filtvalsV[i]
        for k, c in enumerate(cs):
            reqV[i, k] = _required_r_at_c(corners, c)

    reqE = np.full((m, cs.size), np.inf, dtype=float)
    for j in range(m):
        corners = filtvalsE[j]
        for k, c in enumerate(cs):
            reqE[j, k] = _required_r_at_c(corners, c)

    reqT = np.full((t, cs.size), np.inf, dtype=float)
    for i in range(t):
        corners = filtvalsT[i]
        for k, c in enumerate(cs):
            reqT[i, k] = _required_r_at_c(corners, c)

    # ----------------------------
    # FigureWidget + initial traces
    # ----------------------------
    fig = go.FigureWidget(
        layout=go.Layout(
            title=f"{title}",
            width=width, 
            height=height,
            margin=dict(l=0, r=0, t=50, b=0),
            scene=dict(
                xaxis=dict(title="x", visible=bool(show_axes), showgrid=bool(show_axes), zeroline=False),
                yaxis=dict(title="y", visible=bool(show_axes), showgrid=bool(show_axes), zeroline=False),
                zaxis=dict(title="z", visible=bool(show_axes), showgrid=bool(show_axes), zeroline=False),
                bgcolor=background_color,
                aspectmode="data",
            ),
            paper_bgcolor=background_color,
            plot_bgcolor=background_color,
            showlegend=True,
            legend=dict(
                x=0.01, y=0.99,
                bgcolor="rgba(255,255,255,0.65)",
                bordercolor="rgba(0,0,0,0.12)",
                borderwidth=1,
            ),
        )
    )

    if show_context_mesh:
        Vctx = np.asarray(mesh.vertices, dtype=float)
        Fctx = np.asarray(mesh.faces, dtype=int)

        if Fctx.size > 0:
            context_trace = go.Mesh3d(
                x=Vctx[:, 0].tolist(), y=Vctx[:, 1].tolist(), z=Vctx[:, 2].tolist(),
                i=Fctx[:, 0].tolist(), j=Fctx[:, 1].tolist(), k=Fctx[:, 2].tolist(),
                color=context_color,
                opacity=float(context_opacity),
                name="Mesh",
                showscale=False,
                hoverinfo="skip",
            )
            fig.add_trace(context_trace)

    # Keep trace indices stable
    tri_idx = None
    edge_idx = None
    vert_idx = None

    if show_triangles:
        tri_trace = go.Mesh3d(
            x=V[:, 0].tolist(), y=V[:, 1].tolist(), z=V[:, 2].tolist(),
            i=[],
            j=[],
            k=[],
            color=triangle_color,
            opacity=float(triangle_opacity),
            flatshading=bool(triangle_flatshading),
            lighting=dict(ambient=0.55, diffuse=0.8, specular=0.2, roughness=0.6, fresnel=0.15),
            name="Triangles",
            showscale=False,
            hoverinfo="skip",
        )
        fig.add_trace(tri_trace)
        tri_idx = len(fig.data) - 1

    if show_edges:
        edge_trace = go.Scatter3d(
            mode="lines",
            line=dict(color=edge_color, width=edge_width),
            opacity=float(edge_opacity),
            name="Edges",
            hoverinfo="skip",
        )
        fig.add_trace(edge_trace)
        edge_idx = len(fig.data) - 1

    if show_vertices:
        vert_trace = go.Scatter3d(
            mode="markers",
            marker=dict(color=vertex_color, size=vertex_size, opacity=float(vertex_opacity)),
            name="Vertices",
            hoverinfo="skip",
        )
        fig.add_trace(vert_trace)
        vert_idx = len(fig.data) - 1

    # ----------------------------
    # Widgets (Jupyter-friendly)
    # ----------------------------
    # Use explicit grids for both sliders for predictable, publication-friendly snapshots.
    c_slider = widgets.SelectionSlider(
        options=[(format(float(x), ".3f"), float(x)) for x in cs],
        value=float(cs[0]),
        description="c",
        continuous_update=True,
        readout=True,
        layout=widgets.Layout(width="700px"),
        readout_format=".3f"
    )

    r_slider = widgets.SelectionSlider(
        options=[(format(float(x), ".3f"), float(x)) for x in rs],
        value=float(rs[0]),
        description="r",
        continuous_update=True,
        readout=True,
        layout=widgets.Layout(width="700px"),
        readout_format=".3f"
    )

    counts_label = widgets.HTML(value="")

    # ----------------------------
    # Update function
    # ----------------------------
    def _update(*_):
        c_val = float(c_slider.value)
        # c_val is one of cs exactly (SelectionSlider), but keep robust:
        c_idx = int(np.argmin(np.abs(cs - c_val)))
        r_val = float(r_slider.value)

        vmask = (r_val >= reqV[:, c_idx])
        emask = (r_val >= reqE[:, c_idx])
        tmask = (r_val >= reqT[:, c_idx])

        with fig.batch_update():
            if show_triangles and tri_idx is not None:
                Tsub = T[tmask]
                fig.data[tri_idx].i = Tsub[:, 0].tolist() if Tsub.size else []
                fig.data[tri_idx].j = Tsub[:, 1].tolist() if Tsub.size else []
                fig.data[tri_idx].k = Tsub[:, 2].tolist() if Tsub.size else []

            if show_edges:
                x, y, z = _edges_as_segments(emask)
                fig.data[edge_idx].x = x
                fig.data[edge_idx].y = y
                fig.data[edge_idx].z = z

            if show_vertices:
                Vsub = V[vmask]
                fig.data[vert_idx].x = Vsub[:, 0].tolist()
                fig.data[vert_idx].y = Vsub[:, 1].tolist()
                fig.data[vert_idx].z = Vsub[:, 2].tolist()

            fig.layout.title = f"{title} — c={cs[c_idx]:.6g}, r={r_val:.6g}"

        nv = int(np.count_nonzero(vmask))
        ne = int(np.count_nonzero(emask))
        nt = int(np.count_nonzero(tmask))
        counts_label.value = f"<b>|V|</b>={nv} &nbsp;&nbsp; <b>|E|</b>={ne} &nbsp;&nbsp; <b>|T|</b>={nt}"

    # Attach callbacks
    c_slider.observe(_update, names="value")
    r_slider.observe(_update, names="value")

    # Initialize once
    _update()

    controls = widgets.VBox(
        [
            widgets.HBox([c_slider]),
            widgets.HBox([r_slider]),
            counts_label,
        ]
    )

    widget = widgets.VBox([controls, fig])
    if browser:
        _write_mesh_bifiltration_browser_html(
            fig=fig,
            V=V,
            eu=eu,
            ev=ev,
            T=T,
            cs=cs,
            rs=rs,
            reqV=reqV,
            reqE=reqE,
            reqT=reqT,
            tri_idx=tri_idx,
            edge_idx=edge_idx,
            vert_idx=vert_idx,
            title=title,
        )
    if as_marimo:
        return _as_marimo_anywidget(widget)
    return widget


def collect_c_bounds(filtvals_lists):
    cmin = None
    cmax = None
    for corners in filtvals_lists:
        for _r, c in corners:
            c = float(c)
            cmin = c if cmin is None else min(cmin, c)
            cmax = c if cmax is None else max(cmax, c)
    if cmin is None or cmax is None:
        return None, None
    return float(cmin), float(cmax)


def collect_r_max(filtvals_lists):
    rmax = 0.0
    for corners in filtvals_lists:
        for r, _c in corners:
            r = float(r)
            rmax = max(rmax, r)
    return float(rmax)


def _get_filtvalsT(bifiltration):
    filtvalsT = getattr(bifiltration, "filtvalsT", None)
    if filtvalsT is None:
        T = np.asarray(bifiltration.T, dtype=int)
        filtvalsT = [[] for _ in range(T.shape[0])]
    return filtvalsT


def infer_bifiltration_bounds(bifiltration: SimplicialBifiltration):
    """Infer (c_min, c_max, r_max) from a bifiltration's vertex/edge/triangle corner lists."""
    filtvalsT = _get_filtvalsT(bifiltration)

    cmin_v, cmax_v = collect_c_bounds(bifiltration.filtvalsV)
    cmin_e, cmax_e = collect_c_bounds(bifiltration.filtvalsE)
    cmin_t, cmax_t = collect_c_bounds(filtvalsT)

    cmins = [x for x in [cmin_v, cmin_e, cmin_t] if x is not None]
    cmaxs = [x for x in [cmax_v, cmax_e, cmax_t] if x is not None]
    c_min = min(cmins) if cmins else 0.0
    c_max = max(cmaxs) if cmaxs else 0.0

    r_max = max(
        collect_r_max(bifiltration.filtvalsV),
        collect_r_max(bifiltration.filtvalsE),
        collect_r_max(filtvalsT),
    )

    return c_min, c_max, r_max


def bifiltration_masks(bifiltration: SimplicialBifiltration, c: float, r: float):
    """Boolean masks (vmask, emask, tmask) for vertices/edges/triangles present at (c, r)."""
    filtvalsT = _get_filtvalsT(bifiltration)

    vmask = np.array([r >= _required_r_at_c(corners, c) for corners in bifiltration.filtvalsV])
    emask = np.array([r >= _required_r_at_c(corners, c) for corners in bifiltration.filtvalsE])
    tmask = np.array([r >= _required_r_at_c(corners, c) for corners in filtvalsT])
    return vmask, emask, tmask


def plot_mesh_bifiltration_static(
    ax,
    bifiltration: SimplicialBifiltration,
    c: float,
    r: float,
    *,
    vertex_values: np.ndarray,
    mesh: trimesh.Trimesh = None,
    show_context_mesh: bool = True,
    context_color: str = "lightgrey",
    context_opacity: float = 0.12,
    show_vertices: bool = True,
    show_edges: bool = True,
    show_triangles: bool = False,
    vertex_size: float = 0.3,
    vertex_opacity: float = 0.95,
    edge_width: float = 2.0,
    edge_opacity: float = 0.95,
    triangle_color: str = "#E4572E",
    triangle_opacity: float = 0.45,
    cmap: str = "inferno",
    vmin: float = None,
    vmax: float = None,
):
    """
    Draw a single static (c, r) snapshot of a bifiltration onto a matplotlib 3D axis.

    Vertices and edges are colored by `vertex_values` (a per-vertex scalar, e.g.
    curvature, index-aligned with `bifiltration.V`) through `cmap` -- each edge takes
    the average of its two endpoints' values. `vmin`/`vmax` default to the full range
    of `vertex_values` (not just the vertices visible at this (c, r)), so separate
    calls sharing the same `vertex_values` get a consistent color scale across panels.

    No sliders — for embedding fixed snapshots in a static multi-panel figure. `mesh`
    is only used to draw the faint full-surface context outline (pass the original
    `trimesh.Trimesh`, not the bifiltration's own simplices).
    """
    V = np.asarray(bifiltration.V, dtype=float)
    eu = np.asarray(bifiltration.E[:, 0], dtype=int)
    ev = np.asarray(bifiltration.E[:, 1], dtype=int)
    T = np.asarray(bifiltration.T, dtype=int)
    vertex_values = np.asarray(vertex_values, dtype=float)
    if vmin is None:
        vmin = float(np.min(vertex_values))
    if vmax is None:
        vmax = float(np.max(vertex_values))

    vmask, emask, tmask = bifiltration_masks(bifiltration, c, r)

    if show_context_mesh and mesh is not None:
        Vctx = np.asarray(mesh.vertices, dtype=float)
        Fctx = np.asarray(mesh.faces, dtype=int)
        if Fctx.size:
            ax.add_collection3d(Poly3DCollection(
                Vctx[Fctx],
                facecolor=context_color,
                edgecolor='none',
                alpha=context_opacity,
            ))

    if show_triangles:
        Tsub = T[tmask]
        triangles = [V[tri] for tri in Tsub]
        if triangles:
            ax.add_collection3d(Poly3DCollection(
                triangles,
                facecolor=triangle_color,
                alpha=triangle_opacity,
            ))

    if show_edges:
        uu = eu[emask]
        vv = ev[emask]
        segments = list(zip(V[uu], V[vv]))
        if segments:
            edge_collection = Line3DCollection(
                segments,
                linewidths=edge_width,
                alpha=edge_opacity,
                cmap=cmap,
            )
            edge_collection.set_array((vertex_values[uu] + vertex_values[vv]) / 2)
            edge_collection.set_clim(vmin, vmax)
            ax.add_collection3d(edge_collection)

    if show_vertices:
        Vsub = V[vmask]
        ax.scatter(Vsub[:, 0], Vsub[:, 1], Vsub[:, 2], s=vertex_size,
                   c=vertex_values[vmask], cmap=cmap, vmin=vmin, vmax=vmax,
                   alpha=vertex_opacity, depthshade=False)

    return ax
