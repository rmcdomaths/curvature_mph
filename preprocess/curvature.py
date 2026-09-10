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

