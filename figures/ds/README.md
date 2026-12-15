# Reproducing the figures

`figures/ds/` contains scripts for reproducing manuscript figures on dendritic spines.
Run commands from the repository root with the project's Python environment.
The recipes are in `figures/ds/`.
By default they are written to the existing `figures/publication/` directory, exposed as `constants.ds.paths.DS_PUBLICATION_FIGURES_DIR`.

## Optional curvature support diagnostic

To investigate the choice of mesh-specific principal-curvature radii, measure
their spatial support on the same `DSFiles.LARGE_FILE_NUMS` cohort. The figure
recipes use the fixed radii listed below.

```sh
DENDRITIC_SPINE_DATA_DIR=/path/to/Neuropil-selected \
./.venv/bin/python -m scripts.ds.precompute_curvature_neighborhood_sizes
```

The default computes all three mesh types. To compute only the missing variants:

```sh
DENDRITIC_SPINE_DATA_DIR=/path/to/Neuropil-selected \
CURVATURE_NEIGHBORHOOD_MESH_TYPES=smooth_resized,smooth \
./.venv/bin/python -m scripts.ds.precompute_curvature_neighborhood_sizes
```

Settings are explicit in the diagnostic script: radii 2–27 for `original` and
`smooth`, 2–8 for `smooth_resized`, up to 256 uniformly sampled vertices per dendrite,
and PCG64 seed 0. These diagnostic ranges are independent of the sensitivity
grid. The measurement is the maximum edge-length-weighted full-mesh shortest-path
distance between curvature-fitting vertices, after the libigl normal filter.
It measures graph diameter, not Euclidean width, vertex count, or exact surface
geodesic diameter. Inputs are not physically rescaled; verify coordinate units
across mesh variants before interpreting support in physical units.

Artifacts are saved under `DS_CURVATURE_NEIGHBORHOOD_SIZES_DIR / mesh_type`:
`per_dendrite.csv`, `summary.csv`, and `metadata.json`. Metadata retains cohort,
sample indices, input and source hashes, settings, units, and software versions.
Rerunning a selected mesh type regenerates its three files. The earlier
original-only artifacts directly under `DS_CURVATURE_NEIGHBORHOOD_SIZES_DIR`
remain untouched; their summary and per-dendrite files can serve as the original
reference, or the default command can regenerate original in its subdirectory.

To compare approximately matched support, use the original reference radius
(currently 14) as the target and compare cohort mean diameters for each other
mesh's available radii. The summary equally weights dendrite means. Check paired
per-dendrite differences as well as cohort means, then inspect curvature and
component localization at candidate radii. Whole-mesh vertex sampling does not
establish matching specifically at spine heads. Record the selected radii and
residual support differences when updating the mesh-comparison figure; this
diagnostic does not change its configured radii automatically.

## Manuscript figures

| Placement | Figure | Recipe in `figures/ds/` | Reproduction selection |
| --- | --- | --- | --- |
| Main paper | Localized components and Hilbert-count survival results | `hilbert_count_summary_plot.py` → `generate_paper_figure` | `summary` |
| Appendix | Hilbert-count ROI and five bifiltration slices, d009 | `hilbert_count_roi.py` | `counting-roi` |
| Appendix | d009 overcounting | `d009_overcounting.py` | `overcounting` |
| Appendix | Localization failure examples | `component_localization_failure_examples.py` | `localization-failures` |
| Appendix | Curvature-percentile selection | `curvature_percentile_selection.py` | `curvature-percentiles` |
| Appendix | Curvature comparison, full large-dendrite cohort | `hilbert_count_curvature_comparison.py` → `generate_curvature_type_survival_comparison` | `curvature-comparison` |
| Appendix | Mesh-type comparison, full large-dendrite cohort | `hilbert_count_mesh_comparison.py` | `mesh-comparison` |
| Appendix | Distance comparison, d000 | `hilbert_count_distance_comparison.py` | `distance-d000` |
| Appendix | Hilbert-count survival construction, d004 | `hilbert_count_survival_construction.py` | `survival-construction` |
| Appendix | Human-count survival construction and Hilbert comparison, d011 | `human_count_survival_construction.py` | `human-survival-construction` |
| Appendix | Single-bound sensitivity, d009 | `hilbert_count_bound_sensitivity.py` | `bound-sensitivity` |
| Appendix | Pairwise ROI-bound sensitivity, full cohort | `hilbert_count_roi_bound_sensitivity.py` | `roi-bound-sensitivity` |
| Appendix | Single-bound ROI sensitivity table (LaTeX) | `roi_bound_sensitivity_table.py` | `roi-bound-sensitivity-table` |

```sh
export DENDRITIC_SPINE_DATA_DIR="/path/to/Neuropil-selected" #This path needs to be set to the folder containing the spine data
./.venv/bin/python -m scripts.ds.precompute_paper_inputs
./.venv/bin/python -m figures.ds.reproduce
```

To render only one section or figure, or save a separate copy:

```sh
./.venv/bin/python -m figures.ds.reproduce main
./.venv/bin/python -m figures.ds.reproduce appendix --output-dir /tmp/paper-figures
./.venv/bin/python -m figures.ds.reproduce summary
# Include every manuscript and supporting recipe:
./.venv/bin/python -m figures.ds.reproduce all
./.venv/bin/python -m figures.ds.reproduce supporting
```

`--data-dir` can replace the environment variable. Each recipe module can also
be run with `python -m figures.ds.<module>`; the reproduction selections above
are the authoritative list of manuscript outputs.

The Hilbert-count survival curve figure in the main text uses dendrite segments
(d014, d009, d000), in that order.
Explicit settings are retained in `generate_paper_figure`.

The Hilbert-count survival construction figure uses d004 to illustrate the
empirical distribution of degree-0 Hilbert counts over the distance–curvature
grid and the tail sum defining its survival curve. The highlighted threshold
is the median grid count, used only as a worked construction example. No human
counts or agreement metrics are shown.

The human-count survival construction figure shows the d011 mesh, the four
included annotation-trial counts, and their empirical count-survival curve beside
the Hilbert-count survival curve under `PAPER_HILBERT_COUNT_CONFIGURATION`.
Both count panels share the horizontal scale (0–20 for the current inputs).
The survival-panel legend denotes the human curve by `A_S(xi)` and the Hilbert
curve by `h_S(xi)`; the worked value `A_S(8) = 3/4 = 0.75` is shown inside that
panel, with the general definition left to the manuscript caption.
Both survival curves are evaluated at integer thresholds, marked by dots;
connecting line segments guide the eye and do not define survival values
between integers.
Uniform dots show all four human counts. Shading to the right of the grey
threshold guide identifies counts at least 8, including counts equal to 8.
The survival axis starts at zero. The human curve gives equal weight to the four trials, while the
Hilbert curve gives equal weight to distance–curvature grid entries. This
comparison describes aggregate count agreement, not spatial correspondence.
The 7.0-inch-wide PNG (600 dpi), PDF, and JSON sidecar are generated with:

```sh
./.venv/bin/python -m figures.ds.reproduce human-survival-construction
```

The sidecar retains both full curves, the trial counts and annotation paths,
the illustration threshold, and the resolved scientific configuration.

The shared scientific configuration is
`constants/ds/hilbert_count_config.py:PAPER_HILBERT_COUNT_CONFIGURATION`.
Currently it specifies geodesic distance, the original mesh, Gaussian-product
curvature with a superlevel filtration, principal radius 14, distance range
(0.35, 0.7), curvature percentiles (85, 98), resolution (100, 100), and exclusion
of flagged human spine annotations. Comparison recipes retain their explicit
comparison settings: in particular, the mesh comparison uses radii 14, 14, and
5 for original, smooth, and smooth-resized meshes.

Reproduce this figure with `python -m figures.ds.reproduce curvature-comparison`.
Both comparison grids use four columns and seven rows for the current 28-segment
`DSFiles.LARGE_FILE_NUMS` cohort, in the same panel order, with a shared y-axis and a common legend. The linear
x-axis spans 0–40 except for d000 (0–100), whose panel shows its own numbered
ticks and a range note. Caption wording: “The count-threshold axis spans 0–40
for all dendrites except d000, which uses 0–100; all panels share the same
fraction axis.” These ranges expand if needed to retain the complete curves;
explicit `survival_max_threshold` settings and subset figures retain a common
x-axis range. Their export canvas is 7.0 inches (177.8 mm) wide and
9.5 inches high, matching the approximately 17.8 cm two-column width in the
[APS style guide](https://journals.aps.org/files/styleguide-pr.pdf) for the target
journal, Physical Review Letters. The JSON
sidecar records each dendrite's curves and annotation counts, resolved curvature
bounds, per-panel axis limits, and source artifacts.

The curvature-percentile figure needs the local meshes and the saved percentile
artifact. It pools the artifact's recorded cohort with vertex weighting, checks
the mesh values against the artifact's percentiles, and shows the 0.25th–99.75th
percentile range on the same linear curvature axis in two side-by-side panels.
Panel (a) is the probability
density (normalized by all pooled vertices) on a linear scale capped at 0.07 so
that the upper tail is visible; the clipped peak value near zero is printed. Panel (b) is the exact empirical
complementary CDF, the fraction of vertices with curvature at least each
threshold, on a linear scale. It is a 7.0 × 2.6-inch SI figure. No
zoomed tail panel is drawn: rescaling the smooth tail creates an apparent elbow
that is not a feature of the distribution.

Suggested caption for the curvature-percentile selection figure:

> **Pooled curvature thresholds for the dendrite cohort.** Gaussian-product
> curvature of all vertices of 28 original dendrite meshes (342,380 vertices;
> principal-curvature neighborhood radius 14). (a) Probability density
> (vertical axis truncated; peak density 0.21). (b) Complementary cumulative distribution function,
> the fraction of vertices with curvature at or above each threshold. Dashed
> lines mark the 90th and 98th percentiles, corresponding to curvature
> thresholds 12.26 and 51.47 and leaving 10% and 2% of vertices above them;
> the shaded band between them contains 8% of vertices. These percentiles set
> the curvature bounds used for the superlevel filtration.

## SI bifiltration pages

`bifiltration_si.py` renders one 7.0 × 3.7-inch half-page figure per dendrite (two fit on one SI page),
laid out like the RBC pages: mesh and Hilbert matrix on the left, slice grid on the right,
(`DENDRITES = ("d011", "d009", "d014", "d016")`) as `si-ds-bifiltration-{dendrite}.{png,pdf,json}`
in `DS_PUBLICATION_FIGURES_DIR`. It uses the live `PAPER_HILBERT_COUNT_CONFIGURATION`.
Pages are paired in this order for two-page SI figures, and panel letters carry the page's
position in its pair: d011 and d014 use (a1)-(c1), d009 and d016 use (a2)-(c2).
Panels: (a) the mesh coloured by `c = k1 k2` (display range −5 to 65, as in the
main-text pipeline); (c) the degree-0 Hilbert matrix on `0 <= r <= 1`,
`0 <= c <= 85` (colour saturating at 30), with the paper ROI and the slice grades;
(b) a 6 × 4 grid of unquantized slices, shared by every dendrite: radii
`0, 0.1, 0.4, 0.6, 0.8, 1.0` (`SLICE_RADII`) and absolute curvatures `c = 4, 20, 40, 75`
(`SLICE_CURVATURES`). All grades lie clearly inside or outside the ROI `0.32 <= r <= 0.69`, `12.3 <= c <= 51.5`
(cohort-pooled 90th-98th percentiles). The slices inside the ROI are outlined. Every slice shows its connected-component count, which
must equal the saved degree-0 minimal presentation's exact Hilbert function. These
are Hilbert counts; the four human annotation counts appear only beside the panel (b) title.

## Required local inputs

The counting-ROI figure uses a two-row, three-column grid. The first row contains
the Hilbert matrix, the interior-ROI slice, and the smaller-radius slice; the
second contains the larger-radius, higher-curvature, and lower-curvature slices.
Matching panel letters link the five slices to their exact grades marked in the
matrix, without arrows. Each slice heading, selected geometry, and corresponding
matrix marker use the same panel color. The heatmap represents Hilbert
counts; panel colors identify grades, not annotation matches. The white rectangle is the configured
counting ROI; the broader heatmap is only a display domain. The Hilbert axes box
is square, the display ranges are explicitly configured, and natural curvature decreases
upwards, following the superlevel filtration. Its vertical count colorbar is
on the right. All slices use one
camera, a subdued context mesh, and shaded selected triangles plus edges and
vertices, including isolated vertices and edge-only components. They do not
encode annotation matching. The radius in the axes and panel labels is the
distance-filtration threshold; the principal-curvature fitting radius stays fixed.
Set `HILBERT_COLORMAP` at the top of the recipe to a Matplotlib colormap name
(default `"viridis"`). Colors use a linear scale from zero to
`HILBERT_COUNT_COLOR_CAP` (default 100). Counts above the cap share the highest
color, indicated by the `≥ 100` top tick. The underlying matrix and
exact slice counts remain uncapped in provenance. Edges already represented by drawn faces
and vertices already represented by drawn faces or edges are omitted visually;
the full slice masks and reported counts are retained.

Run `python -m figures.ds.reproduce counting-roi` or
`python -m figures.ds.hilbert_count_roi`. The recipe reads the current
`PAPER_HILBERT_COUNT_CONFIGURATION`, rather than duplicating its settings.
Edit `SLICE_POSITIONS` at the top of the recipe to customize the five slice
positions, or pass `slice_positions` when calling the generator. Positions are
zero-based `(row, column)` pairs in the two-row, three-column grid; `(0, 0)` is
reserved for the Hilbert matrix. Panel letters retain their slice identities.
For example:

```python
from figures.ds.hilbert_count_roi import generate_hilbert_count_roi

generate_hilbert_count_roi(
    data_dir="/path/to/Neuropil-selected",
    slice_positions={
        "b": (1, 0), "c": (0, 1), "d": (1, 2),
        "e": (0, 2), "f": (1, 1),
    },
)
```

Headings use the shared localization-panel style, with natural-grade inequalities
and plain component counts placed below the slices. Distance radii are displayed
to two decimal places, while computation and metadata retain full precision.
The shared mesh zoom fits the dendrite to the square panel height. The footer
identifies the dendrite segment and curvature type; mesh variant and fitting
radius remain in provenance. The JSON records the selected panel positions,
decreasing curvature-axis limits, square axes dimensions, and color normalization.

Only custom grades are supported. Edit `SLICE_GRADES` near the top of the
recipe to choose the exact `(distance, natural curvature)` pairs for panels b-f:

```python
SLICE_GRADES = {
    "b": (0.50, 32.0),   # within ROI
    "c": (0.14, 32.0),   # smaller radius
    "d": (1.24, 32.0),   # larger radius
    "e": (0.50, 110.0),  # higher curvature
    "f": (0.50, 0.0),    # lower curvature
}
```

Each pair is `(distance-filtration radius, natural curvature threshold)`;
curvature is not a percentile and should not be sign-negated. Keep the same
curvature as b for c/d, and the same radius as b for e/f. These example values
fit the current paper ROI; grades are checked against the resolved ROI bounds.
The counting ROI and principal-curvature fitting radius are not changed by this
setting. There is no automatic grade-selection fallback.
You can also pass this mapping as `slice_grades` to the generator, which
overrides the in-script setting. Metadata records the exact grades and whether
they came from the script or an explicit argument.

Edit `HEATMAP_DISTANCE_RANGE` and `HEATMAP_CURVATURE_RANGE` to customize the
fixed x/y ranges independently of the grades, or pass `heatmap_distance_range`
and `heatmap_curvature_range` to the generator. Both use increasing bounds in
natural coordinates; curvature is displayed decreasing upwards. Grades outside
these display ranges retain their exact slice computation but are clipped in
the heatmap. The ROI outline is white, and the capped viridis colorbar ends at
`≥ 100` without an extension triangle.

The 7.0-inch PNG (600 dpi), PDF, and JSON sidecar are written to
`DS_PUBLICATION_FIGURES_DIR`. Before exporting, the recipe checks the five
connected-component counts against degree-0 Hilbert values evaluated on exact
singleton grids, rather than using the nearest heatmap pixel. It also checks
the rendered simplex counts. Provenance retains the configuration, resolved
ROI bounds, all grades and counts, source artifacts, full heatmap, and camera.

- Mesh variants and the four human annotation CSV files expected by `TDS` and
  `scripts.ds.component_localization`, under `DENDRITIC_SPINE_DATA_DIR`.
- Pooled per-radius curvature-percentile CSV tables and provenance metadata under
  `outputs/ds/precomputed/curvature_percentiles/`.
- Unquantized degree-0 minimal presentations under
  `outputs/ds/precomputed/minimal_presentations/`, for the samples, mesh types,
  distance filtrations, curvature types, and radii used by each recipe.

The percentile-selection figure uses the saved curvature percentiles and raw meshes.
The two localization appendix figures need meshes and annotation coordinates.
Hilbert figures additionally load the minimal presentations and vectorize them
in memory; missing presentations raise an error rather than launching precomputation.

Caption wording for the d009 and localization-failure appendix figures: “The
displayed grade uses $r$ for the distance-filtration threshold and $c$ for the
natural-curvature threshold. Green components have a nearby included synapse
annotation; pink components have none. Gold stars mark included annotations in
the d009 reference panel and matched annotations in the localization panels;
vermilion stars mark missed annotations.” The principal-curvature fitting radius
is a separate, fixed configuration parameter. The main counting figure spells
out its displayed radius and curvature threshold instead of using $r,c$ labels.

Run `python -m scripts.ds.precompute_paper_inputs` before rendering the paper
figures. It uses `DENDRITIC_SPINE_DATA_DIR` and skips existing artifacts.
The current paper needs three pooled percentile tables, one for each mesh type
at its fixed fitting radius, and 169 degree-0 minimal presentations:

| Distance | Mesh | Principal radius | Curvature | Dendrites |
| --- | --- | --- | --- | --- |
| Geodesic | Original | 14 | All four types | 28 |
| Geodesic | Smooth | 14 | Gaussian product | 28 |
| Geodesic | Smooth resized | 5 | Gaussian product | 28 |
| Euclidean | Original | 14 | Gaussian product | d000 |

All use superlevel curvature filtrations. The cross-domain pipeline uses d011
from the first row. The individual precomputation scripts
`scripts.ds.precompute_curvature_percentiles` and
`scripts.ds.precompute_minimal_presentations` prepare the wider sensitivity grid.

An exploratory hyperparameter sweep was removed from the repository; it is not part
of the manuscript and is not required by the reproduction command.

## Supporting figures outside the paper

These are available through `reproduce supporting`, `reproduce all`, or the
individual selections below. The default `reproduce` command still renders
only the manuscript set. Recipe settings and figure appearance are unchanged.

| Supporting figure | Recipe in `figures/ds/` | Reproduction selection |
| --- | --- | --- |
| Cross-domain geodesic bifiltration overview | `../geodesic_bifiltration_overview.py` | `bifiltration-overview` |
| Full-cohort count-survival curves | `hilbert_count_all_dendrites.py` | `all-dendrites` |
| Bifiltration half pages for d011, d009, d014, and d016 | `bifiltration_si.py` | `bifiltration-pages` |
| Configured localization gallery | `component_localization_gallery.py` | `localization-gallery` |
| Individual localization figures for the full large-dendrite cohort | `dendrite_component_localization.py` | `localization-all` |

The overview includes the tracked RBC example as well as the dendrite and
retains its existing settings. The separate cross-domain pipeline recipe
`figures.mph_pipeline_overview` is documented in [../README.md](../README.md)
and remains outside the DS reproduction command.

Without `--output-dir`, publication recipes retain `DS_PUBLICATION_FIGURES_DIR`,
the gallery retains `DS_DENDRITE_COMPONENT_LOCALIZATION_GALLERY_DIR`, and the
individual localization batch retains `DS_DENDRITE_COMPONENT_LOCALIZATION_DIR`.
An explicit `--output-dir` sends all selected outputs to that directory.
`localization-all` explicitly uses `DSFiles.LARGE_FILE_NUMS` and writes the
existing batch manifest; it does not use `DENDRITE_FILE_NUMS`.

Examples:

```sh
# Hilbert and human count-survival curves for every large dendrite.
./.venv/bin/python -m figures.ds.reproduce all-dendrites

# Four panels varying one distance or absolute-curvature bound at a time, d009.
./.venv/bin/python -m figures.ds.reproduce bound-sensitivity

# Six pairwise ROI-bound heatmaps, full large-dendrite cohort.
./.venv/bin/python -m figures.ds.reproduce roi-bound-sensitivity

# Individual fixed-grade localization figures for every large dendrite.
./.venv/bin/python -m figures.ds.reproduce localization-all
```

The all-dendrites survival figure writes to `figures/publication/`. Individual
localization figures and their batch manifest use
`constants.ds.paths.DS_DENDRITE_COMPONENT_LOCALIZATION_DIR`, under
`outputs/ds/analyses/dendrite_component_localization/`. Set
`DENDRITE_FILE_NUMS=d000,d009` to select segments; omitting it renders d009.

The bound-sensitivity recipe writes a separate four-panel PNG/PDF and JSON
sidecar to `DS_PUBLICATION_FIGURES_DIR`. Panel order is minimum distance radius,
maximum distance radius, minimum curvature, and maximum curvature. The fitting
radius remains fixed. Each panel changes only its named bound, with a common
count-threshold axis and diverging coolwarm colors centered on each reference
bound (red for a smaller ROI, blue for a larger ROI; reversed for maximum
bounds); solid black reference curves with
a white outline mark the same
reference window in every panel. Curvature levels are absolute natural values.
Only the reference curvature bounds are resolved from the configured
percentiles. Edit `BOUND_RANGES` near the top of the recipe to specify absolute
sweep intervals, and `BOUND_NUM_LEVELS` for the number of evenly spaced samples
(default 25). `NEAR_REFERENCE_OFFSETS` adds four nearby samples inside each
interval, and the exact reference is always included. Default ranges are
0.37–1.33 for maximum distance, 0.08–0.67 for minimum distance, 0.26–48.26 for
minimum curvature, and 15.47–131.47 for maximum curvature. Exact sampled values
are retained in JSON. Alternatives are thin and partly transparent. Colorbars
have five visually evenly spaced ticks independent of sampled levels, including
the reference at the neutral midpoint, with a separate
reference marker; survival axes start at zero. These levels
are not selected by annotation agreement. Call
`generate_hilbert_count_bound_sensitivity` with `bound_values` to override any
panel's levels and `reference_curvature_range` to supply absolute reference
bounds directly. Inadmissible intervals raise an error. The JSON records full
precision bounds, grid settings, count distributions, and survival curves.

The pairwise ROI-bound sensitivity recipe shows how much the Hilbert-count
survival function changes when two of the four ROI bounds move at a time. It
compares the method with itself, not with human annotations. The computation
lives in `scripts/ds/compute_roi_bound_sensitivity.py` and writes
`per_dendrite_metrics.csv`, `configuration_summary.csv`,
`single_bound_summary.csv`, and `metadata.json` to
`DS_ROI_BOUND_SENSITIVITY_ROOT / "paper_roi"`. The recipe computes this
analysis from `DENDRITIC_SPINE_DATA_DIR` when it is missing (about three
minutes), and otherwise reads it:

```sh
DENDRITIC_SPINE_DATA_DIR=/path/to/Neuropil-selected \
./.venv/bin/python -m figures.ds.reproduce roi-bound-sensitivity
./.venv/bin/python -m figures.ds.reproduce roi-bound-sensitivity-table
```

The table command reads the saved `single_bound_summary.csv` and writes
`roi_bound_sensitivity_single_bound_table.tex`, the `ruledtabular` body only.
The caption and label stay in `si.tex`, which `\input`s the file inside its own
`table` environment. It can run without a raw mesh
data path after the analysis has been computed.

Offsets are absolute and set in `BOUND_OFFSETS`: ±0.15 in steps of 0.025 for
both distance bounds, −6 to +6 in steps of 1 for the minimum curvature, and −24
to +24 in steps of 4 for the maximum curvature. Every bound has 13 levels, so
all heatmap cells are square. The equivalent pooled
percentiles of the curvature levels are recorded in the metadata. For each
dendrite, the L1 distance between variant and reference survival functions is
the Wasserstein-1 distance between their Hilbert-count distributions, and the
L1 norm of the reference curve is its mean Hilbert count. Each heatmap cell
shows the dataset-wide relative L1 distance, the sum of the per-dendrite L1
distances divided by the sum of the reference norms. The outlined centre cell
is the reference ROI and is zero by construction. The colour scale is capped at 10%
(the darkest cells and the top colorbar label "≥ 10" mean at least 10%); contour lines mark
2.5% and 5%. Saved values are not capped. Per-dendrite relative
distances, including the worst dendrite for each cell, remain in the
CSV files. `single_bound_summary.csv` gives, for each bound moved alone and each
symmetric range ±h of tested offsets, the range (with pooled percentiles for
curvature bounds) and the largest dataset-wide relative L1 distance within it; the figure JSON repeats this table. The
recipe refuses saved analyses whose configuration differs from
`PAPER_HILBERT_COUNT_CONFIGURATION`.

## Code organization

`survival_panels.py`, `component_localization_panels.py`, and `style.py` contain
shared publication rendering. `scripts/ds/hilbert_matrix_from_saved_minpres.py`
loads and vectorizes saved minimal presentations, while
`scripts/ds/curvature_range_from_saved_percentiles.py` resolves percentile
bounds. Both helpers remain plotting-independent. `scripts/ds/hilbert_count.py`
retains the array-based scientific definitions. Dataset-neutral 3D framing and
rasterization live in `plot/plot_meshes.py`.
