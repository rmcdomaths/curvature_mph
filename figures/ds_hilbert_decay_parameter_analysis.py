"""Reproduce dendritic-spine hyperparameter-sensitivity tables and figures."""

from __future__ import annotations

# %% Setup

import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

# Direct execution adds only this subdirectory to sys.path.
ROOT = Path(__file__).resolve().parents[1]
if not __package__ and str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from constants.ds_hilbert_decay import PAPER_HILBERT_DECAY_CONFIGURATION
from constants.ds_paths import (
    DS_HILBERT_DECAY_SWEEP_ANALYSIS_DIR,
    DS_HILBERT_DECAY_SWEEP_ROOT,
    hilbert_decay_sweep_directory,
    validated_sweep_name,
)


SWEEP_NAME = validated_sweep_name(
    os.environ.get("HILBERT_DECAY_SWEEP_NAME", "default")
)
INPUT_DIR = hilbert_decay_sweep_directory(
    DS_HILBERT_DECAY_SWEEP_ROOT,
    SWEEP_NAME,
)
OUTPUT_DIR = DS_HILBERT_DECAY_SWEEP_ANALYSIS_DIR / SWEEP_NAME
TABLE_DIR = OUTPUT_DIR / "tables"
FIGURE_DIR = OUTPUT_DIR / "figures"
TABLE_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PRIMARY_SCORE = "squared_l2_distance"
BEST_SETTINGS_COUNT = 10
SCORES = (
    "squared_l2_distance",
    "l2_distance",
    "l1_distance",
    "signed_bias",
    "absolute_signed_bias",
)
PAPER_METRICS = {
    "squared_l2_distance": "Squared L2",
    "l1_distance": "L1",
}
CORE = (
    "distance_filtration",
    "mesh_type",
    "curvature_type",
    "curvature_filtration",
    "principal_radius",
)
RANGE = (
    "min_dist",
    "max_dist",
    "lower_percentile",
    "upper_percentile",
)
PARAMETERS = (*CORE, *RANGE)
PROVENANCE_COLUMNS = (
    "distance_min",
    "distance_max",
    "curvature_min",
    "curvature_max",
    "hilbert_resolution_distance",
    "hilbert_resolution_curvature",
)
HUMAN_COUNT_COLUMNS = tuple(f"human_count_{trial}" for trial in range(1, 5))
BIAS_GRID_X_LIMITS = (-20.0, 10.0)
STYLE = {
    "font.family": "sans-serif",
    "font.size": 7,
    "axes.linewidth": 0.55,
    "savefig.facecolor": "white",
}


# %% Load and validate configuration-level scores

metrics_path = INPUT_DIR / "per_dendrite_metrics.csv"
metadata_path = INPUT_DIR / "metadata.json"
metrics = pd.read_csv(metrics_path)
if metrics.duplicated(["file_num", "configuration"]).any():
    raise ValueError("Duplicate dendrite-configuration rows found.")

dendrite_ids = tuple(sorted(metrics["file_num"].unique()))
dendrite_counts = metrics.groupby("configuration")["file_num"].nunique()
if not dendrite_counts.eq(len(dendrite_ids)).all():
    raise ValueError("Every configuration must contain the same dendrite set.")

metrics["absolute_signed_bias"] = metrics["signed_bias"].abs()
metrics["mean_human_spine_count"] = metrics[list(HUMAN_COUNT_COLUMNS)].mean(axis=1)
configuration_means = metrics.groupby(
    ["configuration", *PARAMETERS, *PROVENANCE_COLUMNS],
    as_index=False,
    sort=False,
)[list(SCORES)].mean()
if configuration_means["configuration"].duplicated().any():
    raise ValueError(
        "Configuration names do not identify unique hyperparameter settings."
    )

levels = {
    parameter: sorted(configuration_means[parameter].drop_duplicates().tolist())
    for parameter in PARAMETERS
}
mesh_types = levels["mesh_type"]
curvature_types = levels["curvature_type"]
distance_filtrations = levels["distance_filtration"]
reference_configuration = PAPER_HILBERT_DECAY_CONFIGURATION
reference_values = {
    parameter: getattr(reference_configuration, parameter)
    for parameter in PARAMETERS
}
reference_range = {
    parameter: float(reference_values[parameter]) for parameter in RANGE
}

reference_mask = np.logical_and.reduce(
    [
        configuration_means[parameter] == reference_values[parameter]
        for parameter in PARAMETERS
    ]
    + [
        configuration_means["hilbert_resolution_distance"]
        == reference_configuration.hilbert_resolution[0],
        configuration_means["hilbert_resolution_curvature"]
        == reference_configuration.hilbert_resolution[1],
    ]
)
if reference_mask.sum() != 1:
    raise ValueError(
        "The paper Hilbert-decay configuration must match exactly one generated "
        "configuration."
    )
reference_row = configuration_means.loc[reference_mask].iloc[0]

selected_bias_by_dendrite = metrics.loc[
    metrics["configuration"] == reference_row["configuration"]
].copy()
if tuple(sorted(selected_bias_by_dendrite["file_num"])) != dendrite_ids:
    raise ValueError(
        "The selected configuration must contain exactly one row for every "
        "dendrite."
    )
selected_bias_by_dendrite["bias_direction"] = np.select(
    [
        selected_bias_by_dendrite["signed_bias"] > 0,
        selected_bias_by_dendrite["signed_bias"] < 0,
    ],
    ["overcounting", "undercounting"],
    default="zero",
)
selected_bias_by_dendrite = selected_bias_by_dendrite[
    [
        "file_num",
        "configuration",
        *PARAMETERS,
        *PROVENANCE_COLUMNS,
        *HUMAN_COUNT_COLUMNS,
        "mean_human_spine_count",
        "squared_l2_distance",
        "l2_distance",
        "l1_distance",
        "signed_bias",
        "absolute_signed_bias",
        "bias_direction",
    ]
].sort_values("file_num")

selected_bias_values = selected_bias_by_dendrite["signed_bias"]
selected_bias_summary = pd.DataFrame(
    [
        {
            "configuration": reference_row["configuration"],
            **{
                parameter: reference_row[parameter]
                for parameter in PARAMETERS
            },
            "dendrite_count": len(selected_bias_values),
            "mean_signed_bias": selected_bias_values.mean(),
            "median_signed_bias": selected_bias_values.median(),
            "q10_signed_bias": selected_bias_values.quantile(0.10),
            "q90_signed_bias": selected_bias_values.quantile(0.90),
            "mean_absolute_signed_bias": selected_bias_values.abs().mean(),
            "overcounting_dendrite_count": int(
                (selected_bias_values > 0).sum()
            ),
            "undercounting_dendrite_count": int(
                (selected_bias_values < 0).sum()
            ),
            "zero_bias_dendrite_count": int((selected_bias_values == 0).sum()),
            "overcounting_dendrite_fraction": (selected_bias_values > 0).mean(),
            "undercounting_dendrite_fraction": (selected_bias_values < 0).mean(),
        }
    ]
)

fixed_method_mask = np.logical_and.reduce(
    [
        metrics["mesh_type"] == reference_configuration.mesh_type,
        metrics["curvature_filtration"]
        == reference_configuration.curvature_filtration,
        metrics["principal_radius"] == reference_configuration.principal_radius,
        metrics["min_dist"] == reference_configuration.min_dist,
        metrics["max_dist"] == reference_configuration.max_dist,
        metrics["lower_percentile"]
        == reference_configuration.lower_percentile,
        metrics["upper_percentile"]
        == reference_configuration.upper_percentile,
        metrics["hilbert_resolution_distance"]
        == reference_configuration.hilbert_resolution[0],
        metrics["hilbert_resolution_curvature"]
        == reference_configuration.hilbert_resolution[1],
    ]
)
fixed_method_bias_by_dendrite = metrics.loc[fixed_method_mask].copy()
fixed_method_counts = fixed_method_bias_by_dendrite.groupby(
    ["distance_filtration", "curvature_type"]
).agg(
    configuration_count=("configuration", "nunique"),
    dendrite_count=("file_num", "nunique"),
)
expected_method_count = len(distance_filtrations) * len(curvature_types)
if len(fixed_method_counts) != expected_method_count or not (
    fixed_method_counts["configuration_count"].eq(1).all()
    and fixed_method_counts["dendrite_count"].eq(len(dendrite_ids)).all()
):
    raise ValueError(
        "The paper hyperparameters must identify one complete configuration "
        "for every distance-curvature method."
    )
fixed_method_bias_by_dendrite["bias_direction"] = np.select(
    [
        fixed_method_bias_by_dendrite["signed_bias"] > 0,
        fixed_method_bias_by_dendrite["signed_bias"] < 0,
    ],
    ["overcounting", "undercounting"],
    default="zero",
)
fixed_method_bias_plot_data = fixed_method_bias_by_dendrite[
    [
        "file_num",
        "configuration",
        "distance_filtration",
        "curvature_type",
        "curvature_filtration",
        "mesh_type",
        "principal_radius",
        "min_dist",
        "max_dist",
        "lower_percentile",
        "upper_percentile",
        *HUMAN_COUNT_COLUMNS,
        "mean_human_spine_count",
        "squared_l2_distance",
        "l1_distance",
        "signed_bias",
        "absolute_signed_bias",
        "bias_direction",
    ]
].sort_values(["distance_filtration", "curvature_type", "file_num"])
fixed_method_bias_summary = fixed_method_bias_by_dendrite.groupby(
    ["distance_filtration", "curvature_type"],
    as_index=False,
).agg(
    configuration=("configuration", "first"),
    dendrite_count=("file_num", "nunique"),
    mean_signed_bias=("signed_bias", "mean"),
    median_signed_bias=("signed_bias", "median"),
    q10_signed_bias=("signed_bias", lambda values: values.quantile(0.10)),
    q90_signed_bias=("signed_bias", lambda values: values.quantile(0.90)),
    mean_absolute_signed_bias=("absolute_signed_bias", "mean"),
    mean_squared_l2_distance=("squared_l2_distance", "mean"),
    median_squared_l2_distance=("squared_l2_distance", "median"),
    mean_l1_distance=("l1_distance", "mean"),
    median_l1_distance=("l1_distance", "median"),
    overcounting_dendrite_count=("signed_bias", lambda values: (values > 0).sum()),
    undercounting_dendrite_count=(
        "signed_bias", lambda values: (values < 0).sum()
    ),
    zero_bias_dendrite_count=("signed_bias", lambda values: (values == 0).sum()),
    overcounting_dendrite_fraction=(
        "signed_bias", lambda values: (values > 0).mean()
    ),
    undercounting_dendrite_fraction=(
        "signed_bias", lambda values: (values < 0).mean()
    ),
)

range_candidate_counts = configuration_means.groupby(list(CORE)).size()
if range_candidate_counts.nunique() != 1:
    raise ValueError("Core specifications do not have equal range candidate counts.")
range_candidate_count = int(range_candidate_counts.iloc[0])
if range_candidate_count < BEST_SETTINGS_COUNT:
    raise ValueError("Fewer range candidates than requested best settings.")

distance_pairs = (
    configuration_means[["min_dist", "max_dist"]]
    .drop_duplicates()
    .sort_values(["min_dist", "max_dist"])
)
curvature_pairs = (
    configuration_means[["lower_percentile", "upper_percentile"]]
    .drop_duplicates()
    .sort_values(["lower_percentile", "upper_percentile"])
)
expected_range_candidate_count = len(distance_pairs) * len(curvature_pairs)
if range_candidate_count != expected_range_candidate_count:
    raise ValueError(
        "The core candidate count does not equal the admissible distance-curvature "
        "range product."
    )


# %% Profile each core specification over its range settings

ranked_configurations = configuration_means.sort_values(
    [*CORE, PRIMARY_SCORE, "configuration"]
).copy()
ranked_configurations["best_10_rank"] = (
    ranked_configurations.groupby(list(CORE)).cumcount() + 1
)
best_10_configurations_by_core = ranked_configurations.loc[
    ranked_configurations["best_10_rank"] <= BEST_SETTINGS_COUNT
].copy()

all_settings_profiles = configuration_means.groupby(
    list(CORE), as_index=False
)[list(SCORES)].mean()
all_settings_profiles = all_settings_profiles.rename(
    columns={score: f"all_settings_{score}" for score in SCORES}
)
best_10_profiles = best_10_configurations_by_core.groupby(
    list(CORE), as_index=False
)[list(SCORES)].mean()
best_10_profiles = best_10_profiles.rename(
    columns={score: f"best_10_{score}" for score in SCORES}
)
core_profiles = all_settings_profiles.merge(
    best_10_profiles,
    on=list(CORE),
    validate="one_to_one",
)
core_profiles["range_candidate_count"] = range_candidate_count
core_profiles["best_settings_count"] = BEST_SETTINGS_COUNT
for score in SCORES:
    core_profiles[f"all_minus_best_10_{score}"] = (
        core_profiles[f"all_settings_{score}"]
        - core_profiles[f"best_10_{score}"]
    )


# %% Method-family contrasts from all settings and independently profiled best 10

def matched_profile_contrasts(
    data: pd.DataFrame,
    *,
    index: list[str],
    parameter: str,
    reference: str,
    comparisons: list[str],
) -> pd.DataFrame:
    """Compare core profiles after matching all noncontrasted hyperparameters."""
    frames = []
    reference_data = data.loc[data[parameter] == reference].set_index(index)
    for comparison in comparisons:
        comparison_data = data.loc[data[parameter] == comparison].set_index(index)
        matched = reference_data.merge(
            comparison_data,
            left_index=True,
            right_index=True,
            suffixes=("_selected", "_comparison"),
            validate="one_to_one",
        )
        result_index = matched.index.to_frame(index=False)
        for summary in ("all_settings", "best_10"):
            for metric in PAPER_METRICS:
                selected_column = f"{summary}_{metric}_selected"
                comparison_column = f"{summary}_{metric}_comparison"
                frame = result_index.copy()
                frame["contrast_parameter"] = parameter
                frame["selected_level"] = reference
                frame["comparison_level"] = comparison
                frame["contrast"] = f"{reference}_vs_{comparison}"
                frame["summary"] = summary
                frame["metric"] = metric
                frame["selected_score"] = matched[selected_column].to_numpy()
                frame["comparison_score"] = matched[
                    comparison_column
                ].to_numpy()
                frame["delta_selected_minus_comparison"] = (
                    frame["selected_score"] - frame["comparison_score"]
                )
                frames.append(frame)
    if not frames:
        raise ValueError(f"No comparisons found for {parameter}.")
    return pd.concat(frames, ignore_index=True)


selected_curvature_profiles = core_profiles.loc[
    (core_profiles["curvature_type"] == reference_configuration.curvature_type)
    & (
        core_profiles["curvature_filtration"]
        == reference_configuration.curvature_filtration
    )
]
other_distances = [
    value
    for value in distance_filtrations
    if value != reference_configuration.distance_filtration
]
distance_profile_contrasts = matched_profile_contrasts(
    selected_curvature_profiles,
    index=["mesh_type", "principal_radius", "curvature_filtration"],
    parameter="distance_filtration",
    reference=reference_configuration.distance_filtration,
    comparisons=other_distances,
)

selected_distance_profiles = core_profiles.loc[
    core_profiles["distance_filtration"]
    == reference_configuration.distance_filtration
]
other_curvatures = [
    value
    for value in curvature_types
    if value != reference_configuration.curvature_type
]
curvature_profile_contrasts = matched_profile_contrasts(
    selected_distance_profiles,
    index=["mesh_type", "principal_radius", "curvature_filtration"],
    parameter="curvature_type",
    reference=reference_configuration.curvature_type,
    comparisons=other_curvatures,
)
method_profile_contrasts = pd.concat(
    [distance_profile_contrasts, curvature_profile_contrasts],
    ignore_index=True,
)
method_contrast_order = [
    f"{reference_configuration.distance_filtration}_vs_{other_distances[0]}",
    *(
        f"{reference_configuration.curvature_type}_vs_{curvature}"
        for curvature in other_curvatures
    ),
]


def method_summary_rows(data: pd.DataFrame) -> pd.DataFrame:
    """Summarize finite core-specification contrasts by mesh and overall."""
    rows = []
    grouped_data = [(mesh, group) for mesh, group in data.groupby("mesh_type")]
    grouped_data.append(("all_meshes", data))
    for mesh, mesh_data in grouped_data:
        for (contrast, metric), group in mesh_data.groupby(["contrast", "metric"]):
            row = {
                "contrast": contrast,
                "mesh_type": mesh,
                "metric": metric,
                "core_specification_count": int(
                    group[["mesh_type", "principal_radius"]]
                    .drop_duplicates()
                    .shape[0]
                ),
                "range_candidate_count_per_core": range_candidate_count,
                "best_settings_count": BEST_SETTINGS_COUNT,
            }
            for summary in ("all_settings", "best_10"):
                values = group.loc[group["summary"] == summary]
                deltas = values["delta_selected_minus_comparison"]
                row[f"{summary}_selected_score"] = values[
                    "selected_score"
                ].mean()
                row[f"{summary}_comparison_score"] = values[
                    "comparison_score"
                ].mean()
                row[f"{summary}_mean_delta"] = deltas.mean()
                row[f"{summary}_median_delta"] = deltas.median()
                row[f"{summary}_q05_delta"] = deltas.quantile(0.05)
                row[f"{summary}_q95_delta"] = deltas.quantile(0.95)
                row[f"{summary}_fraction_selected_better"] = (deltas < 0).mean()
            row["selected_all_minus_best_10"] = (
                row["all_settings_selected_score"] - row["best_10_selected_score"]
            )
            row["comparison_all_minus_best_10"] = (
                row["all_settings_comparison_score"]
                - row["best_10_comparison_score"]
            )
            rows.append(row)
    return pd.DataFrame(rows)


method_family_summary = method_summary_rows(method_profile_contrasts)
method_family_summary = (
    method_family_summary.assign(
        _contrast_order=method_family_summary["contrast"].map(
            {value: index for index, value in enumerate(method_contrast_order)}
        ),
        _mesh_order=method_family_summary["mesh_type"].map(
            {
                value: index
                for index, value in enumerate([*mesh_types, "all_meshes"])
            }
        ),
        _metric_order=method_family_summary["metric"].map(
            {value: index for index, value in enumerate(PAPER_METRICS)}
        ),
    )
    .sort_values(["_contrast_order", "_mesh_order", "_metric_order"])
    .drop(columns=["_contrast_order", "_mesh_order", "_metric_order"])
    .reset_index(drop=True)
)


# %% Selected-family mesh and principal-radius profiles

mesh_radius_profiles = core_profiles.loc[
    (core_profiles["distance_filtration"] == reference_configuration.distance_filtration)
    & (core_profiles["curvature_type"] == reference_configuration.curvature_type)
    & (
        core_profiles["curvature_filtration"]
        == reference_configuration.curvature_filtration
    )
].copy()


# %% Distance-range surfaces by curvature type at the selected mesh and radius

selected_mesh_radius = configuration_means.loc[
    (configuration_means["mesh_type"] == reference_configuration.mesh_type)
    & (
        configuration_means["curvature_filtration"]
        == reference_configuration.curvature_filtration
    )
    & (configuration_means["principal_radius"] == reference_configuration.principal_radius)
]
distance_range_surfaces = selected_mesh_radius.groupby(
    ["curvature_type", "distance_filtration", "min_dist", "max_dist"],
    as_index=False,
).agg(
    squared_l2_distance=(PRIMARY_SCORE, "mean"),
    l1_distance=("l1_distance", "mean"),
    curvature_range_count=("configuration", "size"),
)
if not distance_range_surfaces["curvature_range_count"].eq(
    len(curvature_pairs)
).all():
    raise ValueError("Distance surface cells do not contain all curvature ranges.")

if len(other_distances) != 1:
    raise ValueError("Distance-range figure requires exactly two filtrations.")
comparison_distance = other_distances[0]
distance_surface_table = distance_range_surfaces.pivot(
    index=["curvature_type", "min_dist", "max_dist"],
    columns="distance_filtration",
    values=PRIMARY_SCORE,
).reset_index()
distance_surface_table["delta_selected_minus_comparison"] = (
    distance_surface_table[reference_configuration.distance_filtration]
    - distance_surface_table[comparison_distance]
)
l1_distance_surface_table = distance_range_surfaces.pivot(
    index=["curvature_type", "min_dist", "max_dist"],
    columns="distance_filtration",
    values="l1_distance",
).reset_index()
for distance in distance_filtrations:
    distance_surface_table[f"l1_distance_{distance}"] = l1_distance_surface_table[
        distance
    ]
distance_surface_table["l1_delta_selected_minus_comparison"] = (
    l1_distance_surface_table[reference_configuration.distance_filtration]
    - l1_distance_surface_table[comparison_distance]
)


# %% Curvature-range summaries within the selected core specification

selected_core_pool = configuration_means.loc[
    (
        configuration_means["distance_filtration"]
        == reference_configuration.distance_filtration
    )
    & (configuration_means["mesh_type"] == reference_configuration.mesh_type)
    & (configuration_means["curvature_type"] == reference_configuration.curvature_type)
    & (
        configuration_means["curvature_filtration"]
        == reference_configuration.curvature_filtration
    )
    & (configuration_means["principal_radius"] == reference_configuration.principal_radius)
].copy()
if len(selected_core_pool) != range_candidate_count:
    raise ValueError("Selected core specification does not contain the full range grid.")

curvature_group = ["lower_percentile", "upper_percentile"]
curvature_ranked = selected_core_pool.sort_values(
    [*curvature_group, PRIMARY_SCORE, "configuration"]
).copy()
curvature_ranked["curvature_range_rank"] = (
    curvature_ranked.groupby(curvature_group).cumcount() + 1
)
curvature_best_10 = curvature_ranked.loc[
    curvature_ranked["curvature_range_rank"] <= BEST_SETTINGS_COUNT
]
curvature_all_summary = selected_core_pool.groupby(
    curvature_group, as_index=False
)[list(SCORES)].mean()
curvature_all_summary = curvature_all_summary.rename(
    columns={score: f"all_settings_{score}" for score in SCORES}
)
curvature_best_summary = curvature_best_10.groupby(
    curvature_group, as_index=False
)[list(SCORES)].mean()
curvature_best_summary = curvature_best_summary.rename(
    columns={score: f"best_10_{score}" for score in SCORES}
)
curvature_range_summary = curvature_all_summary.merge(
    curvature_best_summary,
    on=curvature_group,
    validate="one_to_one",
)
curvature_range_summary["distance_candidate_count"] = len(distance_pairs)
curvature_range_summary["best_settings_count"] = BEST_SETTINGS_COUNT
curvature_range_summary["is_reference"] = (
    (curvature_range_summary["lower_percentile"] == reference_range["lower_percentile"])
    & (
        curvature_range_summary["upper_percentile"]
        == reference_range["upper_percentile"]
    )
)
top_distance_ranges = curvature_best_10.groupby(curvature_group).apply(
    lambda group: json.dumps(
        group[["min_dist", "max_dist"]].to_numpy().tolist(),
        separators=(",", ":"),
    ),
    include_groups=False,
)
curvature_range_summary = curvature_range_summary.merge(
    top_distance_ranges.rename("best_10_distance_ranges").reset_index(),
    on=curvature_group,
    validate="one_to_one",
)


# %% Candidate configurations for the paper setting

candidate_configurations = selected_core_pool.sort_values(
    [PRIMARY_SCORE, "configuration"]
).copy()
candidate_configurations["squared_l2_rank"] = np.arange(
    1, len(candidate_configurations) + 1
)
candidate_configurations["is_top_10"] = (
    candidate_configurations["squared_l2_rank"] <= BEST_SETTINGS_COUNT
)
candidate_configurations["is_reference"] = np.logical_and.reduce(
    [
        candidate_configurations[parameter] == reference_values[parameter]
        for parameter in RANGE
    ]
)
candidate_table = candidate_configurations.loc[
    candidate_configurations["is_top_10"] | candidate_configurations["is_reference"]
].copy()
candidate_table = candidate_table[
    [
        "configuration",
        "squared_l2_rank",
        "is_top_10",
        "is_reference",
        *CORE,
        *RANGE,
        "curvature_min",
        "curvature_max",
        "squared_l2_distance",
        "l1_distance",
        "signed_bias",
        "absolute_signed_bias",
    ]
]


# %% Hyperparameter grid and reference table

def display_value(value: object) -> str:
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, separators=(",", ":"))
    return str(value)


principal_radii_by_mesh = {
    mesh: sorted(
        configuration_means.loc[
            configuration_means["mesh_type"] == mesh, "principal_radius"
        ].unique().tolist()
    )
    for mesh in mesh_types
}
hyperparameter_grid_and_reference = pd.DataFrame(
    [
        {
            "parameter": "distance_filtration",
            "reference_value": reference_configuration.distance_filtration,
            "swept_values": display_value(distance_filtrations),
            "admissibility": "",
        },
        {
            "parameter": "mesh_type",
            "reference_value": reference_configuration.mesh_type,
            "swept_values": display_value(mesh_types),
            "admissibility": "",
        },
        {
            "parameter": "curvature_type",
            "reference_value": reference_configuration.curvature_type,
            "swept_values": display_value(curvature_types),
            "admissibility": "",
        },
        {
            "parameter": "curvature_filtration",
            "reference_value": reference_configuration.curvature_filtration,
            "swept_values": display_value(levels["curvature_filtration"]),
            "admissibility": "All curvature types use superlevel filtrations.",
        },
        {
            "parameter": "principal_radius",
            "reference_value": reference_configuration.principal_radius,
            "swept_values": display_value(principal_radii_by_mesh),
            "admissibility": "Radius ranges depend on mesh sampling density.",
        },
        {
            "parameter": "distance_range",
            "reference_value": display_value(
                [reference_configuration.min_dist, reference_configuration.max_dist]
            ),
            "swept_values": display_value(distance_pairs.to_numpy().tolist()),
            "admissibility": "Exactly the 38 pairs satisfying min_dist < max_dist.",
        },
        {
            "parameter": "curvature_percentile_range",
            "reference_value": display_value(
                [
                    reference_configuration.lower_percentile,
                    reference_configuration.upper_percentile,
                ]
            ),
            "swept_values": display_value(curvature_pairs.to_numpy().tolist()),
            "admissibility": "Bounds are converted to mesh-, type-, and radius-specific values.",
        },
        {
            "parameter": "hilbert_resolution",
            "reference_value": display_value(reference_configuration.hilbert_resolution),
            "swept_values": display_value(reference_configuration.hilbert_resolution),
            "admissibility": "Fixed; resolution sensitivity is not analyzed here.",
        },
    ]
)


# %% Save tables and paper numbers

def fit_linear_regression(
    x_values: pd.Series,
    y_values: pd.Series,
) -> dict[str, float]:
    """Return descriptive least-squares regression statistics for one panel."""
    x = x_values.to_numpy(dtype=float)
    y = y_values.to_numpy(dtype=float)
    if len(x) < 2 or np.unique(x).size < 2:
        raise ValueError("Linear regression requires two distinct x values.")

    design = np.column_stack((x, np.ones_like(x)))
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    fitted = slope * x + intercept
    residual_sum_squares = float(np.sum((y - fitted) ** 2))
    total_sum_squares = float(np.sum((y - y.mean()) ** 2))
    r_squared = (
        1.0 - residual_sum_squares / total_sum_squares
        if total_sum_squares > 0
        else np.nan
    )
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": r_squared,
        "human_count_min": float(x.min()),
        "human_count_max": float(x.max()),
    }


fixed_method_error_regression = pd.DataFrame(
    [
        {
            "distance_filtration": distance,
            "curvature_type": curvature,
            "metric": metric,
            "dendrite_count": len(values),
            **fit_linear_regression(
                values["mean_human_spine_count"],
                values[metric],
            ),
        }
        for metric in PAPER_METRICS
        for (distance, curvature), values in fixed_method_bias_by_dendrite.groupby(
            ["distance_filtration", "curvature_type"],
            sort=False,
        )
    ]
).sort_values(["metric", "distance_filtration", "curvature_type"])

appendix_tables = {
    "hyperparameter_grid_and_reference.csv": hyperparameter_grid_and_reference,
    "method_family_summary.csv": method_family_summary,
    "curvature_range_summary.csv": curvature_range_summary,
    "candidate_configurations.csv": candidate_table,
    "paper_configuration_bias_summary.csv": selected_bias_summary,
    "reference_hyperparameter_method_bias_summary.csv": fixed_method_bias_summary,
}
supporting_tables = {
    "configuration_means.csv": configuration_means,
    "core_profiles.csv": core_profiles,
    "best_10_configurations_by_core.csv": best_10_configurations_by_core,
    "method_profile_contrasts.csv": method_profile_contrasts,
    "mesh_radius_profiles.csv": mesh_radius_profiles,
    "distance_range_surfaces.csv": distance_surface_table,
    "paper_configuration_bias_by_dendrite.csv": selected_bias_by_dendrite,
    "reference_hyperparameter_method_bias_by_dendrite.csv": fixed_method_bias_plot_data,
    "reference_hyperparameter_error_regression.csv": fixed_method_error_regression,
}
for name, table in {**appendix_tables, **supporting_tables}.items():
    table.to_csv(TABLE_DIR / name, index=False)

reference_scores = {
    score: float(reference_row[score]) for score in SCORES
}
selected_bias_numbers = {
    "unit": "spines (mean Hilbert count minus mean human count)",
    "dendrite_count": int(selected_bias_summary.iloc[0]["dendrite_count"]),
    "mean_signed_bias": float(
        selected_bias_summary.iloc[0]["mean_signed_bias"]
    ),
    "median_signed_bias": float(
        selected_bias_summary.iloc[0]["median_signed_bias"]
    ),
    "q10_signed_bias": float(
        selected_bias_summary.iloc[0]["q10_signed_bias"]
    ),
    "q90_signed_bias": float(
        selected_bias_summary.iloc[0]["q90_signed_bias"]
    ),
    "mean_absolute_signed_bias": float(
        selected_bias_summary.iloc[0]["mean_absolute_signed_bias"]
    ),
    "overcounting_dendrite_count": int(
        selected_bias_summary.iloc[0]["overcounting_dendrite_count"]
    ),
    "undercounting_dendrite_count": int(
        selected_bias_summary.iloc[0]["undercounting_dendrite_count"]
    ),
    "zero_bias_dendrite_count": int(
        selected_bias_summary.iloc[0]["zero_bias_dendrite_count"]
    ),
    "overcounting_dendrite_fraction": float(
        selected_bias_summary.iloc[0]["overcounting_dendrite_fraction"]
    ),
    "undercounting_dendrite_fraction": float(
        selected_bias_summary.iloc[0]["undercounting_dendrite_fraction"]
    ),
}
paper_numbers = {
    "reference_configuration": asdict(reference_configuration),
    "reference_scores": reference_scores,
    "paper_configuration_bias": selected_bias_numbers,
    "reference_hyperparameter_method_bias_summary": json.loads(
        fixed_method_bias_summary.to_json(orient="records")
    ),
    "reference_hyperparameter_error_regression": json.loads(
        fixed_method_error_regression.to_json(orient="records")
    ),
    "range_candidate_count_per_core": range_candidate_count,
    "best_settings_count": BEST_SETTINGS_COUNT,
    "method_family_summary": json.loads(
        method_family_summary.to_json(orient="records")
    ),
}
(OUTPUT_DIR / "paper_numbers.json").write_text(
    json.dumps(paper_numbers, indent=2) + "\n",
    encoding="utf-8",
)


# %% Figures

def save(figure: plt.Figure, name: str) -> list[str]:
    paths = [FIGURE_DIR / f"{name}.pdf", FIGURE_DIR / f"{name}.png"]
    figure.savefig(paths[0], bbox_inches="tight")
    figure.savefig(paths[1], dpi=300, bbox_inches="tight")
    plt.close(figure)
    return [str(path) for path in paths]


figure_paths = []

bias_colors = {
    "overcounting": "#c2410c",
    "undercounting": "#2563eb",
    "zero": "#6b7280",
}


def plot_bias_by_human_count(
    axis: plt.Axes,
    data: pd.DataFrame,
    *,
    point_size: float,
    x_limits: tuple[float, float] | None = None,
    label_offscale: bool = False,
    label_d000: bool = False,
) -> None:
    """Plot signed bias against the four-annotation mean human spine count."""
    plot_values = data.copy()
    if x_limits is None:
        in_range = pd.Series(True, index=plot_values.index)
    else:
        in_range = plot_values["signed_bias"].between(*x_limits)

    for direction, values in plot_values.loc[in_range].groupby(
        "bias_direction", sort=False
    ):
        axis.scatter(
            values["signed_bias"],
            values["mean_human_spine_count"],
            s=point_size,
            color=bias_colors[direction],
            edgecolor="white",
            linewidth=0.45,
            alpha=0.9,
            zorder=3,
        )

    if x_limits is not None:
        for _, value in plot_values.loc[~in_range].iterrows():
            is_left = value["signed_bias"] < x_limits[0]
            boundary = x_limits[0] if is_left else x_limits[1]
            axis.scatter(
                [boundary],
                [value["mean_human_spine_count"]],
                s=point_size * 1.2,
                marker="<" if is_left else ">",
                color=bias_colors[value["bias_direction"]],
                edgecolor="white",
                linewidth=0.45,
                clip_on=False,
                zorder=4,
            )
            if label_offscale:
                axis.annotate(
                    f"{value['file_num']}: {value['signed_bias']:.1f}",
                    (boundary, value["mean_human_spine_count"]),
                    xytext=(5 if is_left else -5, 0),
                    textcoords="offset points",
                    ha="left" if is_left else "right",
                    va="center",
                    fontsize=5.8,
                )

    if label_d000:
        d000 = plot_values.loc[
            (plot_values["file_num"] == "d000") & in_range
        ]
        if len(d000) == 1:
            axis.annotate(
                "d000",
                (
                    d000.iloc[0]["signed_bias"],
                    d000.iloc[0]["mean_human_spine_count"],
                ),
                xytext=(5, -2),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=5.8,
            )

    axis.axvline(0, color="0.12", linewidth=1.05, zorder=2)
    axis.axvline(
        plot_values["signed_bias"].mean(),
        color="0.35",
        linewidth=0.9,
        linestyle="--",
        zorder=1,
    )
    if x_limits is not None:
        axis.set_xlim(*x_limits)
    axis.spines[["top", "right"]].set_visible(False)


curvature_plot_order = [
    curvature
    for curvature in ("gaussian_prod", "k2", "mean", "k1")
    if curvature in curvature_types
]
curvature_plot_order.extend(
    curvature
    for curvature in curvature_types
    if curvature not in curvature_plot_order
)
curvature_plot_labels = {
    "gaussian_prod": "Gaussian product",
    "k1": r"$\mathbf{k}_1$",
    "k2": r"$\mathbf{k}_2$",
    "mean": "Mean",
}
with plt.rc_context(STYLE):
    figure = plt.figure(figsize=(7.1, 6.1), constrained_layout=True)
    grid = figure.add_gridspec(
        len(curvature_plot_order) + 2,
        len(distance_filtrations) + 1,
        width_ratios=(0.11, 1.0, 1.0),
        height_ratios=(0.20, 0.14, *([1.0] * len(curvature_plot_order))),
    )
    figure.suptitle("Signed bias across distance and curvature methods")

    legend_axis = figure.add_subplot(grid[0, :])
    legend_axis.axis("off")
    legend_axis.legend(
        handles=[
            Line2D(
                [0], [0], marker="o", linestyle="none",
                color=bias_colors["undercounting"], label="Undercounting",
            ),
            Line2D(
                [0], [0], marker="o", linestyle="none",
                color=bias_colors["overcounting"], label="Overcounting",
            ),
            Line2D(
                [0], [0], color="0.35", linestyle="--", label="Mean bias",
            ),
            Line2D([0], [0], color="0.12", label="Zero bias"),
            Line2D(
                [0], [0], marker="<", linestyle="none",
                color=bias_colors["undercounting"], label="Off-scale value",
            ),
        ],
        loc="center",
        ncol=5,
        frameon=False,
        fontsize=6.2,
        handlelength=1.7,
        columnspacing=1.4,
    )

    figure.add_subplot(grid[1, 0]).axis("off")
    for column, distance in enumerate(distance_filtrations):
        header_axis = figure.add_subplot(grid[1, column + 1])
        header_axis.axis("off")
        header_axis.text(
            0.5,
            0.5,
            distance.capitalize(),
            ha="center",
            va="center",
            fontsize=8.2,
        )

    axes = np.empty(
        (len(curvature_plot_order), len(distance_filtrations)), dtype=object
    )
    shared_axis = None
    for row, curvature in enumerate(curvature_plot_order):
        row_label_axis = figure.add_subplot(grid[row + 2, 0])
        row_label_axis.axis("off")
        row_label_axis.text(
            0.5,
            0.5,
            curvature_plot_labels.get(curvature, curvature),
            ha="center",
            va="center",
            fontsize=7.3,
            fontweight="semibold",
            rotation=90,
        )
        for column, distance in enumerate(distance_filtrations):
            axis = figure.add_subplot(
                grid[row + 2, column + 1],
                sharex=shared_axis,
                sharey=shared_axis,
            )
            axes[row, column] = axis
            if shared_axis is None:
                shared_axis = axis
            values = fixed_method_bias_by_dendrite.loc[
                (fixed_method_bias_by_dendrite["curvature_type"] == curvature)
                & (
                    fixed_method_bias_by_dendrite["distance_filtration"]
                    == distance
                )
            ]
            plot_bias_by_human_count(
                axis,
                values,
                point_size=18,
                x_limits=BIAS_GRID_X_LIMITS,
                label_offscale=True,
                label_d000=True,
            )
            axis.set_ylim(-2.0, 78.0)
            axis.set_xticks(
                np.arange(
                    BIAS_GRID_X_LIMITS[0],
                    BIAS_GRID_X_LIMITS[1] + 1,
                    5,
                )
            )
            axis.set_yticks([0, 25, 50, 75])
            axis.tick_params(
                labelleft=column == 0,
                labelbottom=row == len(curvature_plot_order) - 1,
            )
            bias_mean = values["signed_bias"].mean()
            overcounting_count = int((values["signed_bias"] > 0).sum())
            axis.set_title(
                f"Mean {bias_mean:+.2f} spines; "
                f"{overcounting_count}/{len(values)} overcount",
                fontsize=6.2,
                pad=2.5,
            )
    figure.supylabel("Mean human spine count\n(four annotations)")
    figure.supxlabel(
        "Signed bias (spines)\n"
        r"$\leftarrow$ Undercounting     Overcounting $\rightarrow$"
    )
figure_paths += save(
    figure,
    "reference_hyperparameter_distance_curvature_signed_bias_grid",
)


with plt.rc_context(STYLE):
    figure, axis = plt.subplots(figsize=(4.4, 3.0), constrained_layout=True)
    plot_bias_by_human_count(
        axis,
        selected_bias_by_dendrite,
        point_size=27,
        label_d000=True,
    )
    bias_mean = selected_bias_numbers["mean_signed_bias"]
    axis.set_ylim(-2.0, 77.0)
    axis.set_xlabel(
        "Signed bias (spines)\n"
        r"$\leftarrow$ Undercounting     Overcounting $\rightarrow$"
    )
    axis.set_ylabel("Mean human spine count\n(four annotations)")
    axis.set_title(
        "Geodesic Gaussian-product signed bias\n"
        "Solid line = zero; dashed line = mean"
    )
    axis.text(
        0.02,
        0.76,
        (
            f"Mean signed bias: {bias_mean:+.2f} spines\n"
            "Mean absolute bias: "
            f"{selected_bias_numbers['mean_absolute_signed_bias']:.2f} spines\n"
            f"{selected_bias_numbers['overcounting_dendrite_count']}/"
            f"{selected_bias_numbers['dendrite_count']} overcount; "
            f"{selected_bias_numbers['undercounting_dendrite_count']}/"
            f"{selected_bias_numbers['dendrite_count']} undercount"
        ),
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=6.5,
        bbox={
            "facecolor": "white",
            "edgecolor": "none",
            "alpha": 0.92,
            "pad": 1.2,
        },
    )
figure_paths += save(figure, "geodesic_gaussian_product_signed_bias")


def plot_error_by_human_count_grid(
    metric: str,
    metric_label: str,
    *,
    independent_y_by_distance: bool = False,
) -> plt.Figure:
    """Plot one discrepancy metric against mean human count for eight methods."""
    if independent_y_by_distance:
        y_max_by_distance = {
            distance: float(
                np.ceil(
                    fixed_method_bias_by_dendrite.loc[
                        fixed_method_bias_by_dendrite["distance_filtration"]
                        == distance,
                        metric,
                    ].max()
                    * 1.04
                    / 5
                )
                * 5
            )
            for distance in distance_filtrations
        }
    else:
        metric_max = fixed_method_bias_by_dendrite[metric].max()
        shared_y_max = float(np.ceil(metric_max * 1.04 / 5) * 5)
        y_max_by_distance = {
            distance: shared_y_max for distance in distance_filtrations
        }

    with plt.rc_context(STYLE):
        figure = plt.figure(figsize=(7.1, 6.1), constrained_layout=True)
        grid = figure.add_gridspec(
            len(curvature_plot_order) + 2,
            len(distance_filtrations) + 1,
            width_ratios=(0.11, 1.0, 1.0),
            height_ratios=(
                0.20,
                0.18 if independent_y_by_distance else 0.14,
                *([1.0] * len(curvature_plot_order)),
            ),
        )
        figure.suptitle(f"{metric_label} by human spine count")

        legend_axis = figure.add_subplot(grid[0, :])
        legend_axis.axis("off")
        legend_axis.legend(
            handles=[
                Line2D(
                    [0], [0], marker="o", linestyle="none",
                    color="#173a5e", label="Dendrite",
                ),
                Line2D(
                    [0], [0], color="#b45309", linestyle="--",
                    label="Linear regression (per panel)",
                ),
            ],
            loc="center",
            ncol=2,
            frameon=False,
            fontsize=6.2,
            handlelength=1.7,
            columnspacing=1.6,
        )

        figure.add_subplot(grid[1, 0]).axis("off")
        for column, distance in enumerate(distance_filtrations):
            header_axis = figure.add_subplot(grid[1, column + 1])
            header_axis.axis("off")
            header_axis.text(
                0.5,
                0.68 if independent_y_by_distance else 0.5,
                distance.capitalize(),
                ha="center",
                va="center",
                fontsize=8.2,
            )
            if independent_y_by_distance:
                header_axis.text(
                    0.5,
                    0.10,
                    "independent y-axis",
                    ha="center",
                    va="center",
                    fontsize=5.8,
                    color="0.35",
                )

        shared_x_axis = None
        shared_y_axes: dict[str, plt.Axes] = {}
        for row, curvature in enumerate(curvature_plot_order):
            row_label_axis = figure.add_subplot(grid[row + 2, 0])
            row_label_axis.axis("off")
            row_label_axis.text(
                0.5,
                0.5,
                curvature_plot_labels.get(curvature, curvature),
                ha="center",
                va="center",
                fontsize=7.3,
                fontweight="semibold",
                rotation=90,
            )
            for column, distance in enumerate(distance_filtrations):
                y_axis_key = distance if independent_y_by_distance else "all"
                axis = figure.add_subplot(
                    grid[row + 2, column + 1],
                    sharex=shared_x_axis,
                    sharey=shared_y_axes.get(y_axis_key),
                )
                if shared_x_axis is None:
                    shared_x_axis = axis
                shared_y_axes.setdefault(y_axis_key, axis)
                values = fixed_method_bias_by_dendrite.loc[
                    (fixed_method_bias_by_dendrite["curvature_type"] == curvature)
                    & (
                        fixed_method_bias_by_dendrite["distance_filtration"]
                        == distance
                    )
                ]
                axis.scatter(
                    values["mean_human_spine_count"],
                    values[metric],
                    s=18,
                    color="#173a5e",
                    edgecolor="white",
                    linewidth=0.45,
                    alpha=0.9,
                    zorder=3,
                )
                regression = fixed_method_error_regression.loc[
                    (
                        fixed_method_error_regression["distance_filtration"]
                        == distance
                    )
                    & (
                        fixed_method_error_regression["curvature_type"]
                        == curvature
                    )
                    & (fixed_method_error_regression["metric"] == metric)
                ].iloc[0]
                regression_x = np.array(
                    [
                        regression["human_count_min"],
                        regression["human_count_max"],
                    ]
                )
                regression_y = (
                    regression["intercept"]
                    + regression["slope"] * regression_x
                )
                axis.plot(
                    regression_x,
                    regression_y,
                    color="#b45309",
                    linewidth=0.9,
                    linestyle="--",
                    zorder=1,
                )
                d000 = values.loc[values["file_num"] == "d000"]
                if len(d000) == 1:
                    d000_error = float(d000.iloc[0][metric])
                    label_above = (
                        d000_error < 0.10 * y_max_by_distance[distance]
                    )
                    axis.annotate(
                        "d000",
                        (
                            d000.iloc[0]["mean_human_spine_count"],
                            d000_error,
                        ),
                        xytext=(-5, 4 if label_above else -2),
                        textcoords="offset points",
                        ha="right",
                        va="bottom" if label_above else "top",
                        fontsize=5.8,
                    )
                axis.set_xlim(0, 78.0)
                axis.set_ylim(0, y_max_by_distance[distance])
                axis.set_xticks([0, 25, 50, 75])
                axis.tick_params(
                    labelleft=independent_y_by_distance or column == 0,
                    labelbottom=row == len(curvature_plot_order) - 1,
                )
                axis.set_title(
                    rf"$\beta$ = {regression['slope']:.3f}; "
                    rf"$R^2$ = {regression['r_squared']:.2f}",
                    fontsize=6.2,
                    pad=2.5,
                )
                axis.spines[["top", "right"]].set_visible(False)
        figure.supxlabel("Mean human spine count (four annotations)")
        figure.supylabel(metric_label)
    return figure


figure_paths += save(
    plot_error_by_human_count_grid(
        "squared_l2_distance",
        "Squared L2 error",
        independent_y_by_distance=True,
    ),
    "reference_hyperparameter_squared_l2_by_human_count_grid",
)
figure_paths += save(
    plot_error_by_human_count_grid(
        "l1_distance",
        "L1 error",
    ),
    "reference_hyperparameter_l1_by_human_count_grid",
)

summary_colors = {
    "all_settings": "#6b7280",
    "best_10": "#173a5e",
}
summary_labels = {
    "all_settings": f"All {range_candidate_count} settings",
    "best_10": "Best 10 settings",
}
mesh_markers = {
    "original": "o",
    "smooth": "s",
    "smooth_resized": "^",
}

with plt.rc_context(STYLE):
    figure, axes = plt.subplots(
        len(PAPER_METRICS),
        2,
        figsize=(7.1, 4.7),
        constrained_layout=True,
        squeeze=False,
    )
    offsets = {"all_settings": -0.16, "best_10": 0.16}
    for row, (metric, metric_label) in enumerate(PAPER_METRICS.items()):
        metric_data = method_profile_contrasts.loc[
            method_profile_contrasts["metric"] == metric
        ]

        distance_axis = axes[row, 0]
        distance_data = metric_data.loc[
            metric_data["contrast_parameter"] == "distance_filtration"
        ]
        for x, mesh in enumerate(mesh_types):
            for summary in ("all_settings", "best_10"):
                values = distance_data.loc[
                    (distance_data["mesh_type"] == mesh)
                    & (distance_data["summary"] == summary)
                ]
                position = x + offsets[summary]
                jitter = np.linspace(-0.045, 0.045, len(values))
                distance_axis.scatter(
                    np.full(len(values), position) + jitter,
                    values["delta_selected_minus_comparison"],
                    s=14,
                    marker=mesh_markers.get(mesh, "o"),
                    facecolor=summary_colors[summary],
                    edgecolor="white",
                    linewidth=0.35,
                    alpha=0.82,
                )
                median = values["delta_selected_minus_comparison"].median()
                distance_axis.plot(
                    [position - 0.09, position + 0.09],
                    [median, median],
                    color="black",
                    linewidth=1.2,
                )
        distance_axis.axhline(0, color="0.35", linewidth=0.7)
        distance_axis.set_xticks(
            range(len(mesh_types)),
            [mesh.replace("_", " ") for mesh in mesh_types],
        )
        distance_axis.set_ylabel(f"Selected − comparator {metric_label}")
        if row == 0:
            distance_axis.set_title(
                f"{reference_configuration.distance_filtration.capitalize()} vs "
                f"{comparison_distance.capitalize()}\n"
                f"{reference_configuration.curvature_type.replace('_', ' ')}"
            )

        curvature_axis = axes[row, 1]
        curvature_data = metric_data.loc[
            metric_data["contrast_parameter"] == "curvature_type"
        ]
        for x, curvature in enumerate(other_curvatures):
            contrast = f"{reference_configuration.curvature_type}_vs_{curvature}"
            for summary in ("all_settings", "best_10"):
                values = curvature_data.loc[
                    (curvature_data["contrast"] == contrast)
                    & (curvature_data["summary"] == summary)
                ]
                position = x + offsets[summary]
                for mesh, mesh_data in values.groupby("mesh_type"):
                    jitter = np.linspace(-0.045, 0.045, len(mesh_data))
                    curvature_axis.scatter(
                        np.full(len(mesh_data), position) + jitter,
                        mesh_data["delta_selected_minus_comparison"],
                        s=14,
                        marker=mesh_markers.get(mesh, "o"),
                        facecolor=summary_colors[summary],
                        edgecolor="white",
                        linewidth=0.35,
                        alpha=0.82,
                    )
                median = values["delta_selected_minus_comparison"].median()
                curvature_axis.plot(
                    [position - 0.09, position + 0.09],
                    [median, median],
                    color="black",
                    linewidth=1.2,
                )
        curvature_axis.axhline(0, color="0.35", linewidth=0.7)
        curvature_axis.set_xticks(
            range(len(other_curvatures)),
            [value.replace("_", " ") for value in other_curvatures],
        )
        curvature_axis.set_ylabel(f"Selected − comparator {metric_label}")
        if row == 0:
            curvature_axis.set_title(
                f"{reference_configuration.curvature_type.replace('_', ' ')} "
                "vs other curvature\n"
                f"{reference_configuration.distance_filtration}"
            )
    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=color,
            markeredgecolor="none",
            label=summary_labels[summary],
        )
        for summary, color in summary_colors.items()
    ]
    legend_handles.extend(
        Line2D(
            [0],
            [0],
            marker=mesh_markers.get(mesh, "o"),
            linestyle="none",
            markerfacecolor="white",
            markeredgecolor="0.25",
            label=mesh.replace("_", " "),
        )
        for mesh in mesh_types
    )
    figure.legend(
        handles=legend_handles,
        loc="outside lower center",
        ncol=len(legend_handles),
        frameon=False,
        fontsize=6,
    )
figure_paths += save(figure, "method_family_profiles")

with plt.rc_context(STYLE):
    figure, axes = plt.subplots(
        len(PAPER_METRICS),
        len(mesh_types),
        figsize=(7.1, 4.5),
        constrained_layout=True,
        squeeze=False,
        sharey="row",
    )
    figure.suptitle(
        "Mesh and principal-radius sensitivity: "
        f"{reference_configuration.distance_filtration.replace('_', ' ')} "
        f"{reference_configuration.curvature_type.replace('_', ' ')}"
    )
    for row, (metric, metric_label) in enumerate(PAPER_METRICS.items()):
        for axis, mesh in zip(axes[row], mesh_types, strict=True):
            values = mesh_radius_profiles.loc[
                mesh_radius_profiles["mesh_type"] == mesh
            ].sort_values("principal_radius")
            for summary, linestyle, marker in (
                ("all_settings", "-", "o"),
                ("best_10", "--", "s"),
            ):
                axis.plot(
                    values["principal_radius"],
                    values[f"{summary}_{metric}"],
                    color=summary_colors[summary],
                    linestyle=linestyle,
                    marker=marker,
                    markersize=3.5,
                    label=summary_labels[summary],
                )
            if mesh == reference_configuration.mesh_type:
                selected = values.loc[
                    values["principal_radius"]
                    == reference_configuration.principal_radius
                ]
                for summary, marker in (("all_settings", "o"), ("best_10", "s")):
                    axis.scatter(
                        selected["principal_radius"],
                        selected[f"{summary}_{metric}"],
                        s=42,
                        marker=marker,
                        facecolor="none",
                        edgecolor="#d97706",
                        linewidth=1.1,
                        zorder=4,
                    )
            axis.set_xlabel("Principal radius")
            axis.set_xticks(values["principal_radius"])
            if row == 0:
                axis.set_title(mesh.replace("_", " "))
        axes[row, 0].set_ylabel(f"Mean {metric_label}")
    axes[0, 0].legend(frameon=False, fontsize=6)
figure_paths += save(figure, "mesh_principal_radius_profiles")


def distance_surface(curvature: str, distance: str, metric: str) -> pd.DataFrame:
    return (
        distance_range_surfaces.loc[
            (distance_range_surfaces["curvature_type"] == curvature)
            & (distance_range_surfaces["distance_filtration"] == distance)
        ]
        .pivot(index="min_dist", columns="max_dist", values=metric)
        .reindex(index=levels["min_dist"], columns=levels["max_dist"])
    )


distance_order = (
    comparison_distance,
    reference_configuration.distance_filtration,
)
curvature_labels = {
    "gaussian_prod": "Gaussian product",
    "k1": r"$k_1$",
    "k2": r"$k_2$",
    "mean": "Mean",
}


def plot_distance_range_surfaces(
    metric: str, metric_label: str, color_max: float
) -> plt.Figure:
    surfaces = {
        (curvature, distance): distance_surface(curvature, distance, metric)
        for curvature in curvature_types
        for distance in distance_order
    }
    score_min = min(
        np.nanmin(surface.to_numpy()) for surface in surfaces.values()
    )

    with plt.rc_context(STYLE):
        figure, axes = plt.subplots(
            len(curvature_types),
            len(distance_order),
            figsize=(5.5, 7.3),
            constrained_layout=True,
            squeeze=False,
        )
        for row, curvature in enumerate(curvature_types):
            for column, distance in enumerate(distance_order):
                axis = axes[row, column]
                values = surfaces[curvature, distance]
                image = axis.imshow(
                    np.ma.masked_invalid(values.to_numpy()),
                    cmap="viridis_r",
                    vmin=score_min,
                    vmax=color_max,
                    aspect="auto",
                )
                axis.set_title(
                    f"{curvature_labels.get(curvature, curvature)} · "
                    f"{distance.capitalize()}"
                )
                axis.set_xticks(
                    range(values.shape[1]),
                    [f"{value:g}" for value in values.columns],
                    rotation=45,
                    ha="right",
                )
                axis.set_yticks(
                    range(values.shape[0]), [f"{value:g}" for value in values.index]
                )
                axis.tick_params(labelbottom=row == len(curvature_types) - 1)
                if row == len(curvature_types) - 1:
                    axis.set_xlabel("Maximum distance")
                if column == 0:
                    axis.set_ylabel("Minimum distance")
                for y, x in np.ndindex(values.shape):
                    value = values.iloc[y, x]
                    if np.isfinite(value):
                        red, green, blue, _ = image.cmap(image.norm(value))
                        luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                        axis.text(
                            x,
                            y,
                            f"{value:.1f}",
                            ha="center",
                            va="center",
                            fontsize=4.2,
                            color="white" if luminance < 0.45 else "black",
                        )
                    else:
                        axis.add_patch(
                            Rectangle(
                                (x - 0.5, y - 0.5),
                                1,
                                1,
                                facecolor="0.92",
                                edgecolor="0.72",
                                linewidth=0.25,
                                hatch="////",
                            )
                        )
                if (
                    reference_range["min_dist"] in values.index
                    and reference_range["max_dist"] in values.columns
                ):
                    selected_y = values.index.get_loc(reference_range["min_dist"])
                    selected_x = values.columns.get_loc(reference_range["max_dist"])
                    axis.add_patch(
                        Rectangle(
                            (selected_x - 0.46, selected_y - 0.46),
                            0.92,
                            0.92,
                            fill=False,
                            edgecolor="#d97706",
                            linewidth=1.3,
                        )
                    )
        figure.colorbar(
            image,
            ax=axes,
            label=metric_label,
            shrink=0.82,
            extend="max",
        )
    return figure


figure_paths += save(
    plot_distance_range_surfaces(PRIMARY_SCORE, "Mean squared L2", color_max=3.0),
    "distance_range_surfaces",
)
figure_paths += save(
    plot_distance_range_surfaces("l1_distance", "Mean L1", color_max=6.0),
    "distance_range_surfaces_l1",
)


curvature_summary_order = (
    ("all_settings", f"All {len(distance_pairs)} distance ranges"),
    ("best_10", "Best 10 distance ranges*"),
)
curvature_metric_specs = (
    (PRIMARY_SCORE, "Mean squared L2", 3.0),
    ("l1_distance", "Mean L1", 6.0),
)
curvature_surfaces = {
    (summary, metric): curvature_range_summary.pivot(
        index="lower_percentile",
        columns="upper_percentile",
        values=f"{summary}_{metric}",
    ).reindex(
        index=levels["lower_percentile"],
        columns=levels["upper_percentile"],
    )
    for summary, _ in curvature_summary_order
    for metric, _, _ in curvature_metric_specs
}

with plt.rc_context(STYLE):
    figure, axes = plt.subplots(
        len(curvature_summary_order),
        len(curvature_metric_specs),
        figsize=(7.1, 3.8),
        constrained_layout=True,
        squeeze=False,
    )
    metric_images = {}
    for row, (summary, summary_label) in enumerate(curvature_summary_order):
        for column, (metric, metric_label, color_max) in enumerate(
            curvature_metric_specs
        ):
            axis = axes[row, column]
            values = curvature_surfaces[summary, metric]
            metric_min = min(
                np.nanmin(curvature_surfaces[item, metric].to_numpy())
                for item, _ in curvature_summary_order
            )
            image = axis.imshow(
                values.to_numpy(),
                cmap="viridis_r",
                vmin=metric_min,
                vmax=color_max,
                aspect="auto",
            )
            metric_images[metric] = image
            axis.set_title(f"{summary_label} · {metric_label}", fontsize=7)
            axis.set_xticks(
                range(values.shape[1]),
                [f"{value:g}" for value in values.columns],
            )
            axis.set_yticks(
                range(values.shape[0]),
                [f"{value:g}" for value in values.index],
            )
            axis.tick_params(labelbottom=row == len(curvature_summary_order) - 1)
            if row == len(curvature_summary_order) - 1:
                axis.set_xlabel("Upper curvature percentile (%)")
            if column == 0:
                axis.set_ylabel("Lower curvature percentile (%)")
            for y, x in np.ndindex(values.shape):
                value = values.iloc[y, x]
                red, green, blue, _ = image.cmap(image.norm(value))
                luminance = 0.2126 * red + 0.7152 * green + 0.0722 * blue
                axis.text(
                    x,
                    y,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=5.2,
                    color="white" if luminance < 0.45 else "black",
                )
            selected_y = values.index.get_loc(reference_range["lower_percentile"])
            selected_x = values.columns.get_loc(reference_range["upper_percentile"])
            axis.add_patch(
                Rectangle(
                    (selected_x - 0.46, selected_y - 0.46),
                    0.92,
                    0.92,
                    fill=False,
                    edgecolor="#d97706",
                    linewidth=1.3,
                )
            )
    for column, (metric, metric_label, color_max) in enumerate(
        curvature_metric_specs
    ):
        metric_max = max(
            np.nanmax(curvature_surfaces[item, metric].to_numpy())
            for item, _ in curvature_summary_order
        )
        figure.colorbar(
            metric_images[metric],
            ax=axes[:, column],
            label=metric_label,
            shrink=0.85,
            extend="max" if metric_max > color_max else "neither",
        )
    figure.text(
        0.5,
        -0.035,
        "* Selected by squared L2 within each curvature-percentile pair.",
        ha="center",
        va="top",
        fontsize=6,
    )
figure_paths += save(figure, "curvature_percentile_surfaces")


# %% Save analysis metadata

analysis_metadata = {
    "input_metrics": str(metrics_path),
    "input_metadata": str(metadata_path),
    "sweep_name": SWEEP_NAME,
    "dendrite_ids": list(dendrite_ids),
    "dendrite_count": len(dendrite_ids),
    "configuration_count": len(configuration_means),
    "core_specification_count": len(core_profiles),
    "distance_pair_count": len(distance_pairs),
    "curvature_range_count": len(curvature_pairs),
    "range_candidate_count_per_core": range_candidate_count,
    "primary_selection_metric": PRIMARY_SCORE,
    "best_settings_count": BEST_SETTINGS_COUNT,
    "reference_configuration": asdict(reference_configuration),
    "paper_configuration_bias": selected_bias_numbers,
    "bias_figures": {
        "y_variable": "Mean human spine count across four annotations.",
        "grid_x_limits": list(BIAS_GRID_X_LIMITS),
        "offscale_values": "Shown at the relevant boundary with their actual values; included without clipping in all numerical summaries.",
    },
    "appendix_tables": [str(TABLE_DIR / name) for name in appendix_tables],
    "supporting_tables": [str(TABLE_DIR / name) for name in supporting_tables],
    "figures": figure_paths,
    "aggregation": {
        "configuration_scores": "Mean metric across the same dendrite set.",
        "paper_configuration_bias": "Dendrite-level signed biases for the fixed paper configuration.",
        "reference_hyperparameter_method_bias": "Dendrite-level signed biases for each distance-curvature method with all other hyperparameters fixed to the paper configuration.",
        "all_settings": "Mean across all admissible range configurations within a core specification.",
        "best_10": "Mean metrics for the 10 configurations selected by lowest mean squared L2 within a core specification.",
    },
}
(OUTPUT_DIR / "analysis_metadata.json").write_text(
    json.dumps(analysis_metadata, indent=2) + "\n",
    encoding="utf-8",
)

print(json.dumps(paper_numbers, indent=2))
print(f"Saved analysis outputs to {OUTPUT_DIR}")
