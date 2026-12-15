"""Pairwise ROI-bound sensitivity of degree-0 Hilbert-count survival functions.

This is a descriptive stability analysis of the method's own output, not a
comparison with human annotations. Two of the four region-of-interest bounds
(minimum and maximum distance, minimum and maximum curvature) are shifted at a
time by absolute offsets, and each variant's Hilbert-count survival function
is compared with the reference-ROI survival function of the same dendrite.

The per-dendrite L1 distance between survival functions equals the
Wasserstein-1 distance between the two Hilbert-count distributions; the L1 norm
of the reference survival function equals its mean Hilbert count. The
dataset-wide relative L1 distance of one variant is the sum of per-dendrite L1
distances divided by the sum of per-dendrite reference L1 norms.
"""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from datetime import datetime, timezone
from itertools import combinations, product
from pathlib import Path

import multipers as mp
import numpy as np
import pandas as pd

from constants.data_file_information import DSFiles
from constants.ds.hilbert_count_config import (
    PAPER_HILBERT_COUNT_CONFIGURATION,
    DSHilbertCountConfiguration,
)
from constants.ds.paths import (
    DS_CURVATURE_PERCENTILES_DIR,
    DS_MINIMAL_PRESENTATIONS_ROOT,
    DS_ROI_BOUND_SENSITIVITY_ROOT,
)
from constants.specifications import Routine
from preprocess.bio_data import TDS
from preprocess.curvature_percentiles import TCurvaturePercentiles
from scripts.ds.hilbert_count import (
    hilbert_count_survival_l1_distance,
    hilbert_count_survival_l1_norm,
)
from scripts.ds.hilbert_matrix_from_saved_minpres import (
    HILBERT_DEGREE,
    hilbert_matrix_from_saved_minpres,
)
from scripts.ds.precompute_minimal_presentations import (
    minimal_presentation_directory,
)

BOUND_NAMES = ("min_dist", "max_dist", "min_curvature", "max_curvature")
BOUND_PAIRS = tuple(combinations(BOUND_NAMES, 2))

# Editable analysis settings: absolute offsets added to the reference bounds.
# Distance offsets are in mesh-coordinate units; curvature offsets are in
# natural Gaussian-product curvature units, not percentiles. Each list must
# contain 0 so that the reference ROI is the centre of every pairwise grid,
# and all lists have 13 levels so that every heatmap has square cells.
BOUND_OFFSETS = {
    "min_dist": tuple(round(0.025 * step, 3) for step in range(-6, 7)),
    "max_dist": tuple(round(0.025 * step, 3) for step in range(-6, 7)),
    "min_curvature": tuple(float(step) for step in range(-6, 7)),
    "max_curvature": tuple(float(step) for step in range(-24, 25, 4)),
}
ROI_BOUND_SENSITIVITY_ANALYSIS_NAME = "paper_roi"

GRID_KEYS = ("bound_x", "bound_y", "offset_x", "offset_y")


def roi_variant_bounds(
    reference_bounds: Mapping[str, float],
    offsets: Mapping[str, float],
) -> dict[str, float] | None:
    """Shift reference bounds by offsets; return None for an inadmissible ROI.

    An ROI is admissible when 0 <= min_dist < max_dist and
    min_curvature < max_curvature.
    """
    if set(offsets) - set(BOUND_NAMES):
        raise ValueError(f"Unknown bounds in offsets: {set(offsets) - set(BOUND_NAMES)}")
    bounds = {
        name: float(reference_bounds[name]) + float(offsets.get(name, 0.0))
        for name in BOUND_NAMES
    }
    admissible = (
        0 <= bounds["min_dist"] < bounds["max_dist"]
        and bounds["min_curvature"] < bounds["max_curvature"]
    )
    return bounds if admissible else None


def summarize_roi_bound_sensitivity(per_dendrite: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-dendrite rows to one row per ROI variant.

    ``pooled_relative_l1_distance`` is sum(l1_distance) / sum(reference norm),
    the dataset-wide relative L1 distance. Per-dendrite relative distances are
    summarized by their mean and maximum to expose dendrites that the pooled
    ratio, which is dominated by dendrites with many components, may hide.
    """
    rows = []
    for key, group in per_dendrite.groupby(list(GRID_KEYS), sort=True):
        worst = group.loc[group["relative_l1_distance"].idxmax()]
        rows.append({
            **dict(zip(GRID_KEYS, key)),
            **{name: float(group[name].iloc[0]) for name in BOUND_NAMES},
            "dendrite_count": int(group["file_num"].nunique()),
            "pooled_relative_l1_distance": float(
                group["l1_distance"].sum()
                / group["reference_hilbert_l1_norm"].sum()
            ),
            "mean_l1_distance": float(group["l1_distance"].mean()),
            "mean_relative_l1_distance": float(group["relative_l1_distance"].mean()),
            "max_relative_l1_distance": float(worst["relative_l1_distance"]),
            "max_relative_l1_file_num": str(worst["file_num"]),
        })
    return pd.DataFrame(rows)


def summarize_single_bound_changes(
    summary: pd.DataFrame,
    reference_bounds: Mapping[str, float],
    curvature_level_percentiles: Mapping[str, Mapping[str, float]] | None = None,
) -> pd.DataFrame:
    """Summarize one-bound-at-a-time variants per bound and symmetric range.

    Uses the variant rows in which only the named bound differs from the
    reference ROI; these appear in several pairwise grids and must agree.
    There is one row per bound and tested half-width ``max_abs_offset`` = h.
    ``max_pooled_relative_l1_distance`` is the largest dataset-wide relative
    L1 distance over the tested offsets with |offset| <= h. Curvature rows also
    report the pooled percentiles of the extreme bounds in that range.
    """
    rows = []
    for bound in BOUND_NAMES:
        as_x = summary[(summary.bound_x == bound) & (summary.offset_y == 0)]
        as_y = summary[(summary.bound_y == bound) & (summary.offset_x == 0)]
        line = pd.concat((
            as_x.assign(offset=as_x.offset_x),
            as_y.assign(offset=as_y.offset_y),
        ))
        if line.empty:
            raise ValueError(f"No single-bound variants for {bound}")
        spread = line.groupby("offset")["pooled_relative_l1_distance"].agg(np.ptp)
        if not np.allclose(spread, 0.0, atol=1e-12):
            raise ValueError(f"Inconsistent single-bound variants for {bound}")
        line = line.drop_duplicates("offset").sort_values("offset")
        percentiles = (curvature_level_percentiles or {}).get(bound)
        half_widths = sorted({abs(float(offset)) for offset in line.offset} - {0.0})
        for half_width in half_widths:
            in_range = line[line.offset.abs() <= half_width + 1e-9]
            at_max = in_range.loc[in_range["pooled_relative_l1_distance"].idxmax()]
            worst = in_range.loc[in_range["max_relative_l1_distance"].idxmax()]
            offset_min = float(in_range.offset.min())
            offset_max = float(in_range.offset.max())
            rows.append({
                "bound": bound,
                "max_abs_offset": half_width,
                "reference_value": float(reference_bounds[bound]),
                "offset_min": offset_min,
                "offset_max": offset_max,
                "bound_value_min": float(reference_bounds[bound]) + offset_min,
                "bound_value_max": float(reference_bounds[bound]) + offset_max,
                "percentile_min": float(percentiles[f"{offset_min:g}"]) if percentiles else np.nan,
                "percentile_max": float(percentiles[f"{offset_max:g}"]) if percentiles else np.nan,
                "tested_offset_count": int(len(in_range)),
                "max_pooled_relative_l1_distance": float(at_max["pooled_relative_l1_distance"]),
                "offset_at_max_pooled_relative_l1": float(at_max["offset"]),
                "mean_l1_distance_at_max_pooled_relative_l1": float(at_max["mean_l1_distance"]),
                "max_mean_relative_l1_distance": float(in_range["mean_relative_l1_distance"].max()),
                "max_relative_l1_distance": float(worst["max_relative_l1_distance"]),
                "max_relative_l1_file_num": str(worst["max_relative_l1_file_num"]),
                "offset_at_max_relative_l1": float(worst["offset"]),
            })
    return pd.DataFrame(rows)


def save_single_bound_summary(analysis_dir: str | Path) -> Path:
    """Write ``single_bound_summary.csv`` from a saved analysis and return its path."""
    analysis_dir = Path(analysis_dir)
    metadata = json.loads((analysis_dir / "metadata.json").read_text(encoding="utf-8"))
    summary = summarize_roi_bound_sensitivity(
        pd.read_csv(analysis_dir / "per_dendrite_metrics.csv")
    )
    single_bound = summarize_single_bound_changes(
        summary, metadata["reference_bounds"], metadata["curvature_level_percentiles"],
    )
    path = analysis_dir / "single_bound_summary.csv"
    single_bound.to_csv(path, index=False)
    return path


def compute_and_save_roi_bound_sensitivity(
    *,
    data_dir: str | Path,
    output_dir: str | Path,
    file_nums: Sequence[str],
    configuration: DSHilbertCountConfiguration = PAPER_HILBERT_COUNT_CONFIGURATION,
    bound_offsets: Mapping[str, Sequence[float]] = BOUND_OFFSETS,
    analysis_name: str | None = None,
    minimal_presentation_root: str | Path = DS_MINIMAL_PRESENTATIONS_ROOT,
    curvature_percentiles_dir: str | Path = DS_CURVATURE_PERCENTILES_DIR,
    overwrite: bool = False,
) -> dict[str, object]:
    """Compute pairwise ROI-bound sensitivity for each dendrite and save it.

    Writes ``per_dendrite_metrics.csv`` (one row per dendrite and variant),
    ``configuration_summary.csv`` (one row per variant),
    ``single_bound_summary.csv`` (one row per bound and symmetric range),
    and ``metadata.json``.
    The reference curvature bounds are resolved once from the configured pooled
    percentiles; every variant then uses absolute curvature bounds.
    """
    data_dir = Path(data_dir).expanduser()
    output_dir = Path(output_dir).expanduser()
    file_nums = tuple(str(file_num) for file_num in file_nums)
    if not file_nums or len(set(file_nums)) != len(file_nums):
        raise ValueError("file_nums must be nonempty and contain no duplicates")
    if configuration.curvature_filtration != "superlevel":
        raise ValueError("ROI sensitivity requires a superlevel curvature filtration")
    if set(bound_offsets) != set(BOUND_NAMES):
        raise ValueError(f"bound_offsets must define exactly {BOUND_NAMES}")
    for name, offsets in bound_offsets.items():
        if 0 not in offsets or len(set(offsets)) != len(offsets):
            raise ValueError(f"Offsets for {name} must be distinct and contain 0")

    metrics_path = output_dir / "per_dendrite_metrics.csv"
    summary_path = output_dir / "configuration_summary.csv"
    metadata_path = output_dir / "metadata.json"
    existing_paths = [
        path for path in (metrics_path, summary_path, metadata_path) if path.exists()
    ]
    if existing_paths and not overwrite:
        raise FileExistsError(
            "ROI-sensitivity output already exists; set overwrite=True to "
            f"replace it: {existing_paths[0]}"
        )

    curvature_percentiles = TCurvaturePercentiles(
        save_dir=Path(curvature_percentiles_dir),
        file_prefix=f"{configuration.mesh_type}_curvature_percentiles",
        principal_radius=configuration.principal_radius,
        routine=Routine(do_compute=False, do_save=False, do_load=True, do_plot=False),
    )
    reference_bounds = {
        "min_dist": float(configuration.min_dist),
        "max_dist": float(configuration.max_dist),
        "min_curvature": curvature_percentiles.curvature_value_at_percentile(
            configuration.curvature_type, configuration.lower_percentile,
        ),
        "max_curvature": curvature_percentiles.curvature_value_at_percentile(
            configuration.curvature_type, configuration.upper_percentile,
        ),
    }

    variants = []
    inadmissible_variants = []
    for bound_x, bound_y in BOUND_PAIRS:
        for offset_x, offset_y in product(bound_offsets[bound_x], bound_offsets[bound_y]):
            grid_key = {
                "bound_x": bound_x, "bound_y": bound_y,
                "offset_x": float(offset_x), "offset_y": float(offset_y),
            }
            bounds = roi_variant_bounds(
                reference_bounds, {bound_x: offset_x, bound_y: offset_y},
            )
            if bounds is None:
                inadmissible_variants.append(grid_key)
            else:
                variants.append((grid_key, bounds))

    presentation_dir = minimal_presentation_directory(
        minimal_presentation_root,
        distance_filtration=configuration.distance_filtration,
        curvature_type=configuration.curvature_type,
        curvature_filtration=configuration.curvature_filtration,
        mesh_type=configuration.mesh_type,
        principal_radius=configuration.principal_radius,
    )

    def hilbert_matrix(tds: TDS, bounds: Mapping[str, float]) -> np.ndarray:
        return hilbert_matrix_from_saved_minpres(
            tds,
            distance_filtration=configuration.distance_filtration,
            curvature_type=configuration.curvature_type,
            curvature_filtration=configuration.curvature_filtration,
            distance_range=(bounds["min_dist"], bounds["max_dist"]),
            curvature_range=(bounds["min_curvature"], bounds["max_curvature"]),
            hilbert_resolution=configuration.hilbert_resolution,
        )

    rows = []
    for index, file_num in enumerate(file_nums, start=1):
        print(f"[{index}/{len(file_nums)}] {file_num}", flush=True)
        tds = TDS(
            file_num=file_num, data_dir=data_dir, save_dir=presentation_dir,
            mesh_type=configuration.mesh_type,
            principal_radius=configuration.principal_radius,
            load_obj=False, load_spine_counts=False,
        )
        reference_matrix = hilbert_matrix(tds, reference_bounds)
        reference_norm = hilbert_count_survival_l1_norm(reference_matrix)
        cache = {tuple(reference_bounds.values()): reference_matrix}
        for grid_key, bounds in variants:
            cache_key = tuple(bounds.values())
            if cache_key not in cache:
                cache[cache_key] = hilbert_matrix(tds, bounds)
            matrix = cache[cache_key]
            l1_distance = hilbert_count_survival_l1_distance(matrix, reference_matrix)
            rows.append({
                "file_num": file_num,
                **grid_key,
                **bounds,
                "hilbert_l1_norm": hilbert_count_survival_l1_norm(matrix),
                "reference_hilbert_l1_norm": reference_norm,
                "l1_distance": l1_distance,
                "relative_l1_distance": (
                    l1_distance / reference_norm if reference_norm > 0 else np.nan
                ),
            })

    per_dendrite = pd.DataFrame(rows)
    summary = summarize_roi_bound_sensitivity(per_dendrite)
    curvature_level_percentiles = {
        name: {
            f"{offset:g}": curvature_percentiles.percentile_at_curvature_value(
                configuration.curvature_type, reference_bounds[name] + offset,
            )
            for offset in bound_offsets[name]
        }
        for name in ("min_curvature", "max_curvature")
    }
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "analysis_name": analysis_name,
        "interpretation": (
            "Descriptive stability of the Hilbert-count survival function under "
            "ROI-bound changes; no annotation-based scoring or parameter selection"
        ),
        "data_dir": str(data_dir),
        "output_dir": str(output_dir),
        "file_nums": list(file_nums),
        "configuration": asdict(configuration),
        "homological_degree": HILBERT_DEGREE,
        "minimal_presentation_dir": str(presentation_dir),
        "curvature_percentiles_csv": str(curvature_percentiles._percentiles_path()),
        "reference_bounds": reference_bounds,
        "reference_curvature_source": "saved_pooled_percentiles",
        "bound_offsets": {name: list(offsets) for name, offsets in bound_offsets.items()},
        "offset_units": {
            "min_dist": "mesh-coordinate distance",
            "max_dist": "mesh-coordinate distance",
            "min_curvature": "absolute natural curvature",
            "max_curvature": "absolute natural curvature",
        },
        "curvature_level_percentiles": curvature_level_percentiles,
        "bound_pairs": [list(pair) for pair in BOUND_PAIRS],
        "variant_count": len(variants),
        "inadmissible_variants": inadmissible_variants,
        "survival_definition": "fraction of Hilbert-matrix entries >= k, k >= 1",
        "l1_distance_definition": (
            "sum_k |H_variant(k) - H_reference(k)|; equals the Wasserstein-1 "
            "distance between Hilbert-count distributions"
        ),
        "l1_norm_definition": "sum_k H(k); equals the mean Hilbert count",
        "pooled_relative_l1_definition": (
            "sum over dendrites of l1_distance / sum over dendrites of "
            "reference_hilbert_l1_norm"
        ),
        "metrics_path": str(metrics_path),
        "summary_path": str(summary_path),
        "python_version": platform.python_version(),
        "multipers_version": mp.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    per_dendrite.to_csv(metrics_path, index=False)
    summary.to_csv(summary_path, index=False)
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    single_bound_path = save_single_bound_summary(output_dir)
    return {
        "single_bound_path": single_bound_path,
        "per_dendrite": per_dendrite,
        "summary": summary,
        "metadata": metadata,
        "metrics_path": metrics_path,
        "summary_path": summary_path,
        "metadata_path": metadata_path,
    }


if __name__ == "__main__":
    analysis_name = ROI_BOUND_SENSITIVITY_ANALYSIS_NAME
    overwrite = False
    result = compute_and_save_roi_bound_sensitivity(
        data_dir=Path(os.environ["DENDRITIC_SPINE_DATA_DIR"]),
        output_dir=DS_ROI_BOUND_SENSITIVITY_ROOT / analysis_name,
        file_nums=DSFiles.LARGE_FILE_NUMS,
        analysis_name=analysis_name,
        overwrite=overwrite,
    )
    print(f"Saved per-dendrite metrics: {result['metrics_path']}")
    print(f"Saved configuration summary: {result['summary_path']}")
    print(f"Saved metadata: {result['metadata_path']}")
    print(f"Saved single-bound summary: {result['single_bound_path']}")
