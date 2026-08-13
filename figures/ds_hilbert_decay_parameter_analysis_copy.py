"""Reproduce dendritic-spine hyperparameter-sweep tables and figures."""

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

METRICS = (
    "squared_l2_distance",
    "l2_distance",
    "l1_distance",
    "signed_bias",
)
SCORES = (*METRICS, "absolute_signed_bias")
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
STYLE = {
    "font.family": "sans-serif",
    "font.size": 7,
    "axes.linewidth": 0.55,
    "savefig.facecolor": "white",
}


# %% Load data and average across dendrites

metrics = pd.read_csv(INPUT_DIR / "per_dendrite_metrics.csv")
if metrics.duplicated(["file_num", "configuration"]).any():
    raise ValueError("Duplicate dendrite-configuration rows found.")

metrics["absolute_signed_bias"] = metrics["signed_bias"].abs()
hyperparameter_values = metrics.drop_duplicates("configuration").set_index(
    "configuration"
)
score_means = metrics.groupby("configuration")[list(SCORES)].mean()
configuration_means = hyperparameter_values.join(
    score_means,
    rsuffix="_mean",
).reset_index()
configuration_means = configuration_means[
    [
        "configuration",
        *PARAMETERS,
        "distance_min",
        "distance_max",
        "curvature_min",
        "curvature_max",
        "hilbert_resolution_distance",
        "hilbert_resolution_curvature",
        *(f"{score}_mean" for score in SCORES),
    ]
].rename(columns={f"{score}_mean": score for score in SCORES})

levels = {
    parameter: configuration_means[parameter].drop_duplicates().tolist()
    for parameter in PARAMETERS
}
mesh_types = levels["mesh_type"]
curvature_types = levels["curvature_type"]
reference_configuration = PAPER_HILBERT_DECAY_CONFIGURATION
other_curvatures = [
    value
    for value in curvature_types
    if value != reference_configuration.curvature_type
]
reference_range = {
    parameter: float(getattr(reference_configuration, parameter))
    for parameter in RANGE
}
reference_mask = np.logical_and.reduce(
    [
        configuration_means[parameter] == getattr(reference_configuration, parameter)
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


# %% Five best settings for each distance-curvature combination

best_settings = []
for score, score_label in PAPER_METRICS.items():
    columns = ["mesh_type", "principal_radius", *RANGE, score]
    for (distance, curvature), group in configuration_means.groupby(
        ["distance_filtration", "curvature_type"], sort=False
    ):
        best = group.nsmallest(5, score)[columns].rename(columns={score: "mean_score"})
        best.insert(0, "rank", range(1, 6))
        best.insert(0, "curvature_type", curvature)
        best.insert(0, "distance_filtration", distance)
        best.insert(0, "metric", score)
        best_settings.append(best)
        print(f"\n{score_label}: {distance} {curvature}")
        print(best.drop(columns=["metric", "distance_filtration", "curvature_type"]).to_string(index=False))
best_hyperparameter_settings = pd.concat(best_settings, ignore_index=True)


# %% Matched filtration and curvature contrasts

def matched_contrasts(
    data: pd.DataFrame,
    index: list[str],
    parameter: str,
    reference: str,
    comparisons: list[str],
) -> pd.DataFrame:
    pivot = data.pivot(index=index, columns=parameter, values=list(SCORES))
    frames = []
    for comparison in comparisons:
        result = pivot.index.to_frame(index=False)
        result["comparison"] = f"{comparison}_minus_{reference}"
        for score in SCORES:
            result[f"reference_{score}"] = pivot[(score, reference)].to_numpy()
            result[f"comparison_{score}"] = pivot[(score, comparison)].to_numpy()
            result[f"delta_{score}"] = (
                pivot[(score, comparison)] - pivot[(score, reference)]
            ).to_numpy()
        frames.append(result)
    return pd.concat(frames, ignore_index=True)


distance_contrasts = matched_contrasts(
    configuration_means,
    [
        "mesh_type",
        "curvature_type",
        "curvature_filtration",
        "principal_radius",
        *RANGE,
    ],
    "distance_filtration",
    "euclidean",
    ["geodesic"],
)
curvature_contrasts = matched_contrasts(
    configuration_means,
    ["distance_filtration", "mesh_type", "principal_radius", *RANGE],
    "curvature_type",
    reference_configuration.curvature_type,
    other_curvatures,
)


# %% Range sensitivity for geodesic Gaussian-product

preferred = configuration_means.loc[
    (
        configuration_means["distance_filtration"]
        == reference_configuration.distance_filtration
    )
    & (
        configuration_means["curvature_type"]
        == reference_configuration.curvature_type
    )
    & (
        configuration_means["curvature_filtration"]
        == reference_configuration.curvature_filtration
    )
].copy()
range_core = ["mesh_type", "principal_radius"]
reference_mask = np.logical_and.reduce(
    [preferred[key] == value for key, value in reference_range.items()]
)
reference_scores = preferred.loc[reference_mask].set_index(range_core)[list(SCORES)]
range_effects = preferred.join(reference_scores, on=range_core, rsuffix="_reference")
for score in SCORES:
    range_effects[f"delta_{score}"] = (
        range_effects[score] - range_effects[f"{score}_reference"]
    )

factor_effects = []
for parameter, reference in reference_range.items():
    index = [*range_core, *[value for value in RANGE if value != parameter]]
    pivot = preferred.pivot(index=index, columns=parameter, values=list(SCORES))
    for level in sorted(set(levels[parameter]) - {reference}):
        effect = pivot.index.to_frame(index=False)
        effect[["parameter", "reference", "level"]] = parameter, reference, level
        for score in SCORES:
            effect[f"delta_{score}"] = (
                pivot[(score, level)] - pivot[(score, reference)]
            ).to_numpy()
        effect = effect.loc[effect["delta_squared_l2_distance"].notna()]
        factor_effects.append(effect)
range_factor_effects = pd.concat(factor_effects, ignore_index=True)

range_spans = preferred.groupby(range_core, as_index=False)[list(SCORES)].agg(
    lambda values: values.max() - values.min()
)
range_spans = range_spans.rename(
    columns={score: f"span_{score}" for score in SCORES}
)

radius_summaries = []
for score in PAPER_METRICS:
    summary = preferred.groupby(
        ["mesh_type", "principal_radius"], as_index=False
    )[score].agg(
        overall_average="mean",
        best_configuration="min",
        top_10_average=lambda values: values.nsmallest(10).mean(),
    )
    summary.insert(0, "metric", score)
    radius_summaries.append(summary)
radius_summary = pd.concat(radius_summaries, ignore_index=True)

gaussian_configurations = configuration_means.loc[
    configuration_means["curvature_type"] == reference_configuration.curvature_type
]
maximum_distance_configurations = gaussian_configurations.loc[
    gaussian_configurations["min_dist"] == reference_range["min_dist"]
]
maximum_distance_summaries = []
for score in PAPER_METRICS:
    summary = maximum_distance_configurations.groupby(
        ["distance_filtration", "mesh_type", "min_dist", "max_dist"],
        as_index=False,
    )[score].agg(
        overall_average="mean",
        top_10_average=lambda values: values.nsmallest(10).mean(),
    )
    summary.insert(0, "metric", score)
    maximum_distance_summaries.append(summary)
maximum_distance_summary = pd.concat(
    maximum_distance_summaries,
    ignore_index=True,
)

mesh_curvature_summaries = []
for score in PAPER_METRICS:
    summary = configuration_means.groupby(
        ["distance_filtration", "mesh_type", "curvature_type"],
        as_index=False,
    )[score].agg(
        overall_average="mean",
        top_10_average=lambda values: values.nsmallest(10).mean(),
    )
    summary.insert(0, "metric", score)
    mesh_curvature_summaries.append(summary)
mesh_curvature_summary = pd.concat(mesh_curvature_summaries, ignore_index=True)


# %% Save tables and paper numbers

def contrast_summary(data: pd.DataFrame, groups: list[str]) -> pd.DataFrame:
    rows = []
    for keys, group in data.groupby(groups, sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        labels = dict(zip(groups, keys, strict=True))
        for score in SCORES:
            values = group[f"delta_{score}"]
            rows.append(
                {
                    **labels,
                    "metric": score,
                    "mean": values.mean(),
                    "median": values.median(),
                    "q05": values.quantile(0.05),
                    "q95": values.quantile(0.95),
                    "fraction_negative": (values < 0).mean(),
                    "fraction_positive": (values > 0).mean(),
                }
            )
    return pd.DataFrame(rows)


distance_summary = contrast_summary(
    distance_contrasts, ["curvature_type", "mesh_type"]
)
curvature_summary = contrast_summary(
    curvature_contrasts, ["comparison", "distance_filtration", "mesh_type"]
)


def equal_mesh_numbers(data: pd.DataFrame, score: str) -> dict[str, float]:
    values = data.groupby("mesh_type")[f"delta_{score}"]
    return {
        "mean": float(values.mean().mean()),
        "fraction_negative": float(values.apply(lambda x: (x < 0).mean()).mean()),
        "fraction_positive": float(values.apply(lambda x: (x > 0).mean()).mean()),
    }


gaussian_distance = distance_contrasts.loc[
    distance_contrasts["curvature_type"] == reference_configuration.curvature_type
]
geodesic_curvature = curvature_contrasts.loc[
    curvature_contrasts["distance_filtration"]
    == reference_configuration.distance_filtration
]
paper_numbers = {
    "distance_gaussian_geodesic_minus_euclidean": {
        score: equal_mesh_numbers(gaussian_distance, score) for score in SCORES
    },
    "curvature_geodesic_other_minus_gaussian_prod": {
        comparison: {
            score: equal_mesh_numbers(
                geodesic_curvature.query("comparison == @comparison"), score
            )
            for score in SCORES
        }
        for comparison in geodesic_curvature["comparison"].unique()
    },
    "range_relative_to_reference": {
        score: {
            "median_absolute_delta": float(
                range_effects[f"delta_{score}"].abs().median()
            ),
            "q95_absolute_delta": float(
                range_effects[f"delta_{score}"].abs().quantile(0.95)
            ),
            "median_span": float(range_spans[f"span_{score}"].median()),
        }
        for score in SCORES
    },
}

tables = {
    "best_hyperparameter_settings.csv": best_hyperparameter_settings,
    "configuration_means.csv": configuration_means,
    "distance_contrasts.csv": distance_contrasts,
    "distance_contrast_summary.csv": distance_summary,
    "curvature_contrasts.csv": curvature_contrasts,
    "curvature_contrast_summary.csv": curvature_summary,
    "range_effects.csv": range_effects,
    "range_factor_effects.csv": range_factor_effects,
    "range_spans.csv": range_spans,
    "mesh_curvature_summary.csv": mesh_curvature_summary,
    "principal_radius_summary.csv": radius_summary,
    "maximum_distance_summary.csv": maximum_distance_summary,
}
for name, table in tables.items():
    table.to_csv(TABLE_DIR / name, index=False)
(OUTPUT_DIR / "paper_numbers.json").write_text(
    json.dumps(paper_numbers, indent=2) + "\n", encoding="utf-8"
)


# %% Figures

def interval(values: pd.Series) -> tuple[float, float, float]:
    return values.quantile(0.05), values.median(), values.quantile(0.95)


def errorbar(axis: plt.Axes, x: float, values: pd.Series, color: object) -> None:
    low, middle, high = interval(values)
    axis.errorbar(
        x,
        middle,
        yerr=[[middle - low], [high - middle]],
        fmt="o",
        color=color,
        capsize=2.5,
    )


def save(figure: plt.Figure, name: str) -> list[str]:
    paths = [FIGURE_DIR / f"{name}.pdf", FIGURE_DIR / f"{name}.png"]
    figure.savefig(paths[0], bbox_inches="tight")
    figure.savefig(paths[1], dpi=300, bbox_inches="tight")
    plt.close(figure)
    return [str(path) for path in paths]


figure_paths = []
with plt.rc_context(STYLE):
    figure, axes = plt.subplots(2, 2, figsize=(7.1, 4.8), constrained_layout=True)
    figure.suptitle("Method contrasts")
    colors = plt.cm.tab10(np.linspace(0, 1, len(mesh_types)))
    offsets = np.linspace(-0.22, 0.22, len(mesh_types))
    for row, (score, score_label) in enumerate(PAPER_METRICS.items()):
        for x, mesh in enumerate(mesh_types):
            errorbar(
                axes[row, 0],
                x,
                gaussian_distance.loc[
                    gaussian_distance["mesh_type"] == mesh,
                    f"delta_{score}",
                ],
                "#173a5e",
            )
        axes[row, 0].set_xticks(range(len(mesh_types)), mesh_types, rotation=20)

        for mesh, color, offset in zip(mesh_types, colors, offsets, strict=True):
            for x, curvature in enumerate(other_curvatures):
                comparison = f"{curvature}_minus_gaussian_prod"
                errorbar(
                    axes[row, 1],
                    x + offset,
                    geodesic_curvature.loc[
                        (geodesic_curvature["mesh_type"] == mesh)
                        & (geodesic_curvature["comparison"] == comparison),
                        f"delta_{score}",
                    ],
                    color,
                )
            if row == 0:
                axes[row, 1].plot([], [], "o", color=color, label=mesh)
        axes[row, 1].set_xticks(range(len(other_curvatures)), other_curvatures)
        for axis in axes[row]:
            axis.axhline(0, color="0.45", linewidth=0.7)
            axis.set_ylabel(rf"$\Delta$ {score_label}")
    axes[0, 0].set_title("Geodesic − Euclidean\nGaussian-product")
    axes[0, 1].set_title("Other curvature − Gaussian-product\nGeodesic")
    axes[0, 1].legend(frameon=False, fontsize=6)
figure_paths += save(figure, "method_contrasts")

with plt.rc_context(STYLE):
    distance_filtrations = levels["distance_filtration"]
    figure, axes = plt.subplots(
        len(PAPER_METRICS),
        len(distance_filtrations),
        figsize=(7.1, 4.6),
        constrained_layout=True,
        squeeze=False,
        sharey="row",
    )
    figure.suptitle("Mesh and curvature comparison")
    colors = plt.cm.tab10(np.linspace(0, 1, len(mesh_types)))
    for row, (score, score_label) in enumerate(PAPER_METRICS.items()):
        for axis, distance in zip(
            axes[row], distance_filtrations, strict=True
        ):
            for mesh, color in zip(mesh_types, colors, strict=True):
                values = mesh_curvature_summary.query(
                    "metric == @score "
                    "and distance_filtration == @distance "
                    "and mesh_type == @mesh"
                ).set_index("curvature_type").reindex(curvature_types)
                for column, marker, linestyle in (
                    ("overall_average", "o", "-"),
                    ("top_10_average", "s", "--"),
                ):
                    axis.plot(
                        range(len(curvature_types)),
                        values[column],
                        color=color,
                        marker=marker,
                        linestyle=linestyle,
                    )
            axis.set_xticks(
                range(len(curvature_types)), curvature_types, rotation=20
            )
            axis.set_xlabel("Curvature type")
            if row == 0:
                axis.set_title(distance.capitalize())
        axes[row, 0].set_ylabel(f"Mean {score_label}")
    legend_handles = [
        Line2D([0], [0], color=color, linewidth=1.5, label=mesh)
        for mesh, color in zip(mesh_types, colors, strict=True)
    ]
    legend_handles.extend(
        [
            Line2D(
                [0], [0], color="0.25", marker="o", linestyle="-",
                label="All settings average",
            ),
            Line2D(
                [0], [0], color="0.25", marker="s", linestyle="--",
                label="Top 10 settings average",
            ),
        ]
    )
    figure.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(1.0, 0.5),
        frameon=False,
        fontsize=6,
    )
figure_paths += save(figure, "mesh_curvature_comparison")

factor_labels = [
    (parameter, level, reference_range[parameter])
    for parameter in RANGE
    for level in sorted(set(levels[parameter]) - {reference_range[parameter]})
]
with plt.rc_context(STYLE):
    figure, axes = plt.subplots(1, 2, figsize=(7.1, 2.8), constrained_layout=True)
    for axis, score in zip(axes, ("squared_l2_distance", "l1_distance"), strict=True):
        for x, (parameter, level, _) in enumerate(factor_labels):
            errorbar(
                axis,
                x,
                range_factor_effects.loc[
                    (range_factor_effects["parameter"] == parameter)
                    & (range_factor_effects["level"] == level),
                    f"delta_{score}",
                ],
                "#173a5e",
            )
        axis.axhline(0, color="0.45", linewidth=0.7)
        axis.set_xticks(
            range(len(factor_labels)),
            [
                f"{parameter.replace('_', ' ')}\n{level:g} − {reference:g}"
                for parameter, level, reference in factor_labels
            ],
            rotation=35,
            ha="right",
        )
        axis.set_ylabel(f"Change in {score.replace('_distance', '').replace('_', ' ')}")
        axis.set_title("Geodesic Gaussian-product")
figure_paths += save(figure, "range_factor_effects")


with plt.rc_context(STYLE):
    figure, axes = plt.subplots(
        1,
        len(mesh_types),
        figsize=(7.1, 2.65),
        constrained_layout=True,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    figure.suptitle(
        "Maximum-distance sensitivity: Gaussian-product "
        f"(minimum distance = {reference_range['min_dist']:g})"
    )
    colors = {"euclidean": "#d97706", "geodesic": "#173a5e"}
    markers = {"euclidean": "s", "geodesic": "o"}
    for axis, mesh in zip(axes[0], mesh_types, strict=True):
        for distance in levels["distance_filtration"]:
            values = maximum_distance_summary.query(
                "metric == 'squared_l2_distance' "
                "and mesh_type == @mesh "
                "and distance_filtration == @distance"
            ).sort_values("max_dist")
            for column, linestyle, suffix in (
                ("overall_average", "-", "all configurations"),
                ("top_10_average", "--", "top 10 average"),
            ):
                axis.plot(
                    values["max_dist"],
                    values[column],
                    marker=markers.get(distance, "o"),
                    linestyle=linestyle,
                    color=colors.get(distance),
                    label=f"{distance.capitalize()}: {suffix}",
                )
        axis.set_xlabel("Maximum distance")
        axis.set_title(mesh)
        axis.set_xticks(sorted(maximum_distance_summary["max_dist"].unique()))
    axes[0, 0].set_ylabel("Mean squared L2")
    axes[0, 0].legend(frameon=False, fontsize=6)
figure_paths += save(figure, "maximum_distance_sensitivity")


def surface(score: str, rows: str, columns: str) -> pd.DataFrame:
    values = preferred.groupby(["mesh_type", rows, columns])[score].mean()
    return values.groupby([rows, columns]).mean().unstack(columns)


with plt.rc_context(STYLE):
    figure, axes = plt.subplots(2, 2, figsize=(6.4, 4.6), constrained_layout=True)
    figure.suptitle("Range sensitivity: geodesic Gaussian-product")
    for row, (score, score_label) in enumerate(PAPER_METRICS.items()):
        distance_surface = surface(score, "min_dist", "max_dist")
        distance_surface -= distance_surface.loc[
            reference_range["min_dist"], reference_range["max_dist"]
        ]
        curvature_surface = surface(score, "lower_percentile", "upper_percentile")
        curvature_surface -= curvature_surface.loc[
            reference_range["lower_percentile"], reference_range["upper_percentile"]
        ]
        limit = max(
            np.nanmax(abs(distance_surface.to_numpy())),
            np.nanmax(abs(curvature_surface.to_numpy())),
        )
        for axis, values, title in zip(
            axes[row],
            (distance_surface, curvature_surface),
            ("Distance range", "Curvature range"),
            strict=True,
        ):
            image = axis.imshow(
                np.ma.masked_invalid(values.to_numpy()),
                cmap="RdBu_r",
                vmin=-limit,
                vmax=limit,
            )
            axis.set_xticks(range(values.shape[1]), [f"{x:g}" for x in values.columns])
            axis.set_yticks(range(values.shape[0]), [f"{x:g}" for x in values.index])
            axis.set_title(f"{score_label}: {title}")
            for y, x in np.ndindex(values.shape):
                value = values.iloc[y, x]
                if np.isfinite(value):
                    axis.text(x, y, f"{value:.2f}", ha="center", va="center")
        axes[row, 0].set(xlabel="Maximum distance", ylabel="Minimum distance")
        axes[row, 1].set(xlabel="Upper percentile", ylabel="Lower percentile")
        figure.colorbar(
            image,
            ax=axes[row],
            label=f"Change in {score_label}",
            shrink=0.85,
        )
figure_paths += save(figure, "range_heatmaps")

with plt.rc_context(STYLE):
    figure, axes = plt.subplots(
        len(PAPER_METRICS),
        len(mesh_types),
        figsize=(7.1, 4.6),
        constrained_layout=True,
        squeeze=False,
        sharey="row",
    )
    figure.suptitle("Principal-radius sensitivity: geodesic Gaussian-product")
    for row, (score, score_label) in enumerate(PAPER_METRICS.items()):
        for axis, mesh in zip(axes[row], mesh_types, strict=True):
            values = radius_summary.query("metric == @score and mesh_type == @mesh")
            for column, label, marker, linestyle in (
                ("overall_average", "All configurations", "o", "-"),
                ("best_configuration", "Best configuration", "^", "--"),
                ("top_10_average", "Top 10 average", "s", ":"),
            ):
                axis.plot(
                    values["principal_radius"],
                    values[column],
                    marker=marker,
                    linestyle=linestyle,
                    label=label,
                )
            axis.set_xlabel("Principal radius")
            axis.set_xticks(values["principal_radius"])
            if row == 0:
                axis.set_title(mesh)
        axes[row, 0].set_ylabel(f"Mean {score_label}")
    axes[0, 0].legend(frameon=False, fontsize=6)
figure_paths += save(figure, "principal_radius_sensitivity")


# %% Save analysis settings

(OUTPUT_DIR / "analysis_metadata.json").write_text(
    json.dumps(
        {
            "levels": levels,
            "reference_configuration": asdict(reference_configuration),
            "reference_range": reference_range,
            "tables": [str(TABLE_DIR / name) for name in tables],
            "figures": figure_paths,
        },
        indent=2,
    )
    + "\n",
    encoding="utf-8",
)
print(json.dumps(paper_numbers, indent=2))
print(f"Saved analysis outputs to {OUTPUT_DIR}")
