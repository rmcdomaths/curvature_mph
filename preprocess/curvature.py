import numpy as np
import igl


def compute_mesh_curvatures(mesh, principal_radius=5, clip_percentiles=3):
    """
    Compute principal and derived curvatures for a triangular mesh.

    Parameters
    ----------
    mesh : trimesh.Trimesh
        Input triangular mesh with vertices and faces.
    principal_radius : float
        Radius (in average edge-length units) used by libigl for
        principal curvature estimation.
    clip_percentiles : float
        Percentage of the highest/lowest curvature values to snip out in case of outliers

    Returns
    -------
    dict
        Curvature arrays keyed by:
        `k1`, `k2`, `mean`, `gaussian_prod`, `gaussian_igl`, `pd1`, `pd2`.
    """
    # Get vertices and faces
    V = np.asarray(mesh.vertices, dtype=float)
    F = np.asarray(mesh.faces, dtype=int)

    # Get principle curvatures pv1, pv2
    # Also save principle curvature durections pd1, pd2
    # Principal radius determines the radius (measured in average edge length) around the vertex you use to approximate curvatre
    pd1, pd2, pv1, pv2, _success = igl.principal_curvature(V, F, principal_radius, True)

    # pv1, pv2 come back as column vectors; flatten them
    k1 = np.asarray(pv1).flatten()
    k2 = np.asarray(pv2).flatten()

    # By convention libigl returns "max" and "min" curvature values (pv1,pv2).
    # Compute mean and gaussian from them:
    mean = 0.5 * (k1 + k2)
    gaussian_prod = k1 * k2

    # libigl also provides discrete angle-deficit gaussian curvature:
    gaussian_igl = igl.gaussian_curvature(V, F).flatten()  # angle deficit (not area-normalized)

    all_curvatures = [k1, k2, mean, gaussian_prod, gaussian_igl]
    clipped_curvatures = []

    if clip_percentiles is not None:
        for c in all_curvatures:
            finite = np.isfinite(c)
            vmin, vmax = np.percentile(c[finite], [clip_percentiles, 100-clip_percentiles])
            clipped_curvatures.append(np.clip(c, vmin, vmax))
    else:
        clipped_curvatures = all_curvatures


    curvatures = {
        "k1": clipped_curvatures[0],
        "k2": clipped_curvatures[1],
        "mean": clipped_curvatures[2],
        "gaussian_prod": clipped_curvatures[3],
        "gaussian_igl": clipped_curvatures[4],
        "pd1": np.asarray(pd1),
        "pd2": np.asarray(pd2),
    }

    return curvatures

def plot_mesh_curvature_vs_principal_radius_interactive(
    mesh,
    curvature_type,
    radius_min: int =2,
    radius_max: int =10,
    step_size: int =1,
    width: int =700,
    height: int =650,
    colorscale="Viridis",
    robust_percentile=(5.0, 95.0),
    title="Mesh Curvature vs Principal Radius",
    scale_curvature =1,
    clip_percentiles = 3,
):
    """
    Create an interactive Jupyter Plotly 3D mesh plot with a slider over principal radius.

    Returns
    -------
    ui : ipywidgets.VBox
        A widget containing the principal-radius slider and figure.
    """
    try:
        import plotly.graph_objects as go
        import ipywidgets as widgets
    except ImportError as exc:
        raise ImportError(
            "plotly and ipywidgets are required for interactive curvature visualization."
        ) from exc

    if step_size <1:
        raise ValueError("step_size needs to be at least 1")
    if radius_min<2:
        raise ValueError("radius_min needs to be at least 2") 

    principal_radii = np.asarray(range(radius_min, radius_max+1, step_size))

    if len(principal_radii) == 0:
        raise ValueError("principal_radii must contain at least one value.")

    V = np.asarray(mesh.vertices, dtype=float)
    F = np.asarray(mesh.faces, dtype=int)

    curvature_by_radius = []
    for radius in principal_radii:
        curvatures = compute_mesh_curvatures(mesh=mesh, principal_radius=radius,clip_percentiles=clip_percentiles)
        if curvature_type not in curvatures:
            raise ValueError(
                f"Unknown curvature_type '{curvature_type}'. "
                f"Available keys: {sorted(curvatures.keys())}"
            )
        curvature_by_radius.append(np.asarray(curvatures[curvature_type], dtype=float)*scale_curvature)

    stacked = np.concatenate(curvature_by_radius)
    p_lo, p_hi = robust_percentile
    cmin, cmax = np.percentile(stacked, [p_lo, p_hi])

    fig = go.FigureWidget(
        layout=go.Layout(
            title=f"{title} ({curvature_type}) - radius={float(principal_radii[0]):.3g}",
            width=int(width),
            height=int(height),
            margin=dict(l=0, r=0, t=50, b=0),
            scene=dict(
                xaxis=dict(title="x"),
                yaxis=dict(title="y"),
                zaxis=dict(title="z"),
                aspectmode="data",
            )
        )
    )

    fig.add_trace(
        go.Mesh3d(
            x=V[:, 0].tolist(),
            y=V[:, 1].tolist(),
            z=V[:, 2].tolist(),
            i=F[:, 0].tolist(),
            j=F[:, 1].tolist(),
            k=F[:, 2].tolist(),
            intensity=curvature_by_radius[0].tolist(),
            intensitymode="vertex",
            colorscale=colorscale,
            cmin=float(cmin),
            cmax=float(cmax),
            colorbar=dict(title=curvature_type),
            showscale=True,
            opacity=1.0,
            name="mesh",
            hovertemplate="curvature=%{intensity:.6g}<extra></extra>",
        )
    )

    radius_slider = widgets.SelectionSlider(
        options=[(format(float(r), ".3f"), float(r)) for r in principal_radii],
        value=float(principal_radii[0]),
        description="radius",
        continuous_update=True,
        readout=True,
        layout=widgets.Layout(width=f"{int(width)}px"),
        readout_format=".3f",
    )

    stats_label = widgets.HTML(value="")

    def _update(*_):
        selected_radius = float(radius_slider.value)
        idx = int(np.argmin(np.abs(principal_radii - selected_radius)))
        cvals = curvature_by_radius[idx]

        with fig.batch_update():
            fig.data[0].intensity = cvals.tolist()
            fig.layout.title = f"{title} ({curvature_type}) - radius={float(principal_radii[idx]):.3g}"

        stats_label.value = (
            f"<b>min</b>={float(np.min(cvals)):.6g} &nbsp;&nbsp; "
            f"<b>max</b>={float(np.max(cvals)):.6g} &nbsp;&nbsp; "
            f"<b>mean</b>={float(np.mean(cvals)):.6g}"
        )

    radius_slider.observe(_update, names="value")
    _update()

    controls = widgets.VBox([widgets.HBox([radius_slider]), stats_label])
    widget = widgets.VBox([controls, fig])
    return widget


def plot_mesh_curvature_interactive(
    mesh,
    curvature_values,
    curvature_type="curvature",
    width: int = 700,
    height: int = 650,
    colorscale="Viridis",
    robust_percentile=(5.0, 95.0),
    curvature_range=None,
    show_axes: bool = False,
    show_colorbar: bool = False,
    title="Mesh Curvature",
):
    """
    Build a single interactive Jupyter Plotly 3D mesh plot colored by a
    (precomputed) curvature array, with no radius slider. Companion to
    `plot_mesh_curvature_vs_principal_radius_interactive` for callers that
    already have curvature values and just want a rotatable colored mesh.

    curvature_range:
        Optional (cmin, cmax) to fix the colorbar, e.g. so plots of different
        meshes with the same curvature_type share one scale. If None, the
        colorbar is scaled per-plot using `robust_percentile` of this mesh's
        own curvature values.

    Returns
    -------
    fig : plotly.graph_objects.FigureWidget
    """
    try:
        import plotly.graph_objects as go
    except ImportError as exc:
        raise ImportError(
            "plotly is required for interactive curvature visualization."
        ) from exc

    V = np.asarray(mesh.vertices, dtype=float)
    F = np.asarray(mesh.faces, dtype=int)
    c = np.asarray(curvature_values, dtype=float)

    if curvature_range is not None:
        cmin, cmax = curvature_range
    else:
        p_lo, p_hi = robust_percentile
        cmin, cmax = np.percentile(c, [p_lo, p_hi])

    axis_kwargs = dict(
        visible=show_axes,
        showbackground=show_axes,
        showgrid=show_axes,
        showticklabels=show_axes,
        zeroline=show_axes,
    )

    fig = go.FigureWidget(
        layout=go.Layout(
            title=f"{title} ({curvature_type})",
            width=int(width),
            height=int(height),
            margin=dict(l=0, r=0, t=50, b=0),
            scene=dict(
                xaxis=dict(title="x" if show_axes else "", **axis_kwargs),
                yaxis=dict(title="y" if show_axes else "", **axis_kwargs),
                zaxis=dict(title="z" if show_axes else "", **axis_kwargs),
                aspectmode="data",
            ),
        )
    )

    fig.add_trace(
        go.Mesh3d(
            x=V[:, 0].tolist(),
            y=V[:, 1].tolist(),
            z=V[:, 2].tolist(),
            i=F[:, 0].tolist(),
            j=F[:, 1].tolist(),
            k=F[:, 2].tolist(),
            intensity=c.tolist(),
            intensitymode="vertex",
            colorscale=colorscale,
            cmin=float(cmin),
            cmax=float(cmax),
            colorbar=dict(title=curvature_type),
            showscale=show_colorbar,
            opacity=1.0,
            name="mesh",
            hovertemplate="curvature=%{intensity:.6g}<extra></extra>",
        )
    )

    return fig
