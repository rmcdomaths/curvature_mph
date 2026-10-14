# Cross-domain manuscript figures

Recipes comparing both application domains live directly under `figures/`.
Dendritic-spine-specific figures and their reproduction entry point are documented
in [ds/README.md](ds/README.md).

## Main-text pipeline: data to insight

The new recipe is `figures/mph_pipeline_overview.py`. It leaves the older
bifiltration overview in place. Run from the repository root:

```sh
DENDRITIC_SPINE_DATA_DIR=/path/to/Neuropil-selected \
MPLCONFIGDIR=/tmp/mplconfig \
./.venv/bin/python -m figures.mph_pipeline_overview
```

Outputs are `mph-pipeline-overview.{pdf,png,json,npz}` in
`DS_PUBLICATION_FIGURES_DIR`. The uncropped canvas is exactly **7.0 × 3.15 inches**;
the PNG is 4200 × 1890 pixels at 600 dpi. Text remains vector in the PDF.
The JSON records sources/hashes, settings, cameras, grades, feature rows,
placeholder status and software versions. The NPZ retains both landscapes,
their integrals, the ROI and context Hilbert matrices, and the survival curve.
Generated artifacts remain local under the existing ignore policy.

The upper row uses tracked discocyte `000136`, **geodesic distance and scaled
maximum principal curvature `c = 300 k1`, with a superlevel filtration**.
Curvature fitting uses radius 8 and 3% clipping, retaining the previous RBC
overview's preprocessing. The bifiltration is floor-quantized at widths 0.5 in
both `(r, -c)` coordinates; the slices and landscapes share that same object.
Only homological degree 1 and landscape levels 1 and 2 are computed. Their
display and integration box is exactly `0 <= r <= 50`, `0 <= c <= 50`.

The displayed unscaled loop scores are parameter-area integrals
`I_j = integral_0^50 integral_0^50 lambda_j^1(r,c) dc dr`. The recipe uses
rectangle quadrature `sum(lambda_j) * delta_r * abs(delta_c)` on the multipers
100 × 100 grid (radius lower-inclusive, upper-exclusive; natural curvature
upper-inclusive, lower-exclusive). This is **not** the raw grid sum used by
the older `compute_basic_integrals` feature helper. Both are recorded in JSON;
the existing helper is unchanged. The two viridis heatmaps sit side by side
and share a vertical colourbar, a bottom "radius r" axis, and a "curvature c"
label. Their shared colour scale runs from zero to the maximum landscape value,
with integer colourbar ticks.
Landscape level labels sit above the
panels, which show ticks at 0, 25 and 50. The Hilbert matrix uses the same
expanded parameter-axis labels. All three heatmaps are physically square and
the landscape pair is centred between its neighbouring columns, and the Hilbert panel is larger than
either landscape.
Matching 7.5-point regular black "Landscapes" and "Hilbert matrix"
headings identify the summaries. Major tick labels use one-point padding;
heatmap and colourbar ticks are 1.5 points long, and insight-panel ticks 2 points.
RBC and Dendrite are vertical row labels on
the left; the dendrite heatmap has the panel title "Hilbert matrix".
Both domains use the same bifiltration styling: muted-blue included faces,
thin darker-blue edges, dark isolated vertices, and pale full-mesh context.
Smooth lighting changes shading only. Domain labels are black and filtration arrows
neutral grey. The colour does not identify individual connected components.
Pipeline transitions use larger dark filled arrows, visually distinct from the
thin grey filtration-direction arrows.
Integral labels sit inside the panels and are floored only for display; the
feature point retains full-precision scores. Input-mesh colours use reversed
magma, so low curvature is bright and high curvature is dark.
Input-mesh colour scales are fixed at 0–50 for RBCs (scaled `300 k1`) and
−5–50 for dendrites (`k1 k2`); colours saturate outside those display bounds without
changing the curvature values used for computation.
Landscapes use multipers module
approximation, not an exact rank-invariant computation.

The lower row uses **d011**, the live `PAPER_HILBERT_COUNT_CONFIGURATION`, and a
single horizontal PCA camera for the complete segment. Camera projection never
changes biological coordinates. The 3 × 3 display grades are independent of the
paper ROI, with radius increasing rightwards and natural curvature decreasing
upwards. Each grid has a top arrow labelled "radius", radius values below,
curvature values on the left, and a right-side arrow labelled "curvature k1"
(RBC) or "curvature k1 k2" (dendrite). RBC threshold numbers remain in scaled
`300 k1` units. All nine connected-component totals are checked against the saved
degree-0 presentation at the exact grades, including isolated vertices.
The broader Hilbert heatmap supplies context; its white outline is the paper
ROI, labelled in its upper-left corner, and its small open markers locate the
nine slices. Its display colour scale is fixed at 0–20, with colourbar ticks
0, 10, and "≥ 20"; larger counts saturate
without changing the matrix values. The survival curve uses
the separately sampled configured ROI matrix, with equal grid weights and
the inclusive `count >= k` convention. Its inset legend reads "Hilbert count"
and "human counts", each split across two lines, and
its fraction axis starts at zero. It is not computed from the context
heatmap or from human annotation counts. The panel follows the main result's
muted-blue line, dark-blue markers, horizontal grid, and component-count
threshold notation ξ, with compact typography and single-line abbreviated axis
labels "Count threshold ξ" and "Fraction ≥ ξ".
Integer markers are the evaluated
thresholds; line segments guide the eye. Its count axis runs from 0 to 25
(expanding only if needed to retain a future input's full tail). Amber dashed
lines and top markers show the four human annotation-trial counts; the amber
band spans their minimum and maximum. Counts use the paper configuration's
flagged-annotation exclusion. All four source CSV hashes and trial counts are
recorded in JSON, and the counts are also saved in NPZ. They are reference
counts, not Hilbert estimates or spatial validation. Right-side vertical
curvature and vertical "Components" colourbar labels face their associated plots.

### Replacing the RBC placeholder with collaborator data

**Until a CSV is supplied, the surrounding RBC feature cloud is synthetic.**
Seed 24 fixes the layout. Spherocytes have low scores, stomatocytes have high
first and low second scores, and discocytes have intermediate first and higher
second scores. The highlighted star uses the two integrals actually computed
for the displayed discocyte. The synthetic cloud is arranged relative to that
point; it is not evidence of separation, classification accuracy or predictions.
Per the requested design, placeholder text is omitted from the figure itself,
but `rbc_feature_panel.is_placeholder` is true in JSON. The insight panel matches
the lower panel of the supplied RBC classification reference: yellow spherocytes,
orange stomatocytes, rose discocytes, circular markers, a white inset legend,
and logarithmic axes with `I1` ticks in thousands and `I2` ticks in hundreds.
Only tick formatting uses these powers of ten; the stored scores are unchanged.
Pastel background regions are hand-drawn layout placeholders, not classifier
outputs. Their exact axes-fraction polygons are saved in JSON and are omitted
automatically when a real CSV is supplied. No kNN classifier or decision boundary
is fitted. Echinocytes and their spike-score feature are not
shown. The explanatory caption must retain this distinction while the data are
synthetic.

Copy `figures/rbc_pipeline_features.template.csv` to a local data location and
fill one row per cell with these columns:

| Column | Meaning |
| --- | --- |
| `sample_id` | Unique string ID; preserve leading zeros. |
| `class` | `discocyte`, `stomatocyte`, or `spherocyte`. `stomatocyte I` and `stomatocyte II` are merged on load. |
| `loop_score_1` | Unscaled, area-weighted first loop integral over the box above. |
| `loop_score_2` | Corresponding second loop integral. |
| `is_example` | `true` for exactly one discocyte: sample `000136`; `false` otherwise. |

Supply all three classes. Scores must be finite and nonnegative with
`I2 <= I1`, as follows from ordered landscapes on a common integration domain.
Do not supply standardized scores or legacy raw grid sums without conversion.
The example's supplied scores must agree with the computed integrals within
1% plus 0.5 for rounding, otherwise rendering stops with the expected values.
This prevents placing the illustrated cell at incompatible feature coordinates.
The importer does not rescale, replace or train on supplied scores.
If an imported axis contains zero, that axis uses symlog with a recorded linear
threshold rather than dropping zero-score cells from the logarithmic view.

```sh
RBC_FEATURE_CSV=/path/to/collaborator_loop_scores.csv \
DENDRITIC_SPINE_DATA_DIR=/path/to/Neuropil-selected \
MPLCONFIGDIR=/tmp/mplconfig \
./.venv/bin/python -m figures.mph_pipeline_overview
```

Alternatively set `RBC_FEATURE_CSV` near the top of the recipe, or call:

```python
from figures.mph_pipeline_overview import generate_pipeline_overview

generate_pipeline_overview(
    data_dir="/path/to/Neuropil-selected",
    rbc_feature_csv="/path/to/collaborator_loop_scores.csv",
    output_dir="/tmp/pipeline-review",
)
```

Once real data are supplied, their hash and all displayed rows replace the
synthetic provenance. The recipe still plots features only; the collaborator's
classification method and results remain external to this repository.

### Caption draft for the current illustrative version

**From surface geometry to interpretable summaries.** Upper row: a discocyte
coloured by maximum principal curvature (`c = 300 k1`), its geodesic-curvature
superlevel bifiltration, and its first two degree-1 multiparameter persistence
landscapes. Their integrals over `r in [0,50]`, `c in [0,50]` define the two loop
scores. The feature plane illustrates the three morphological classes used in
the downstream kNN analysis: discocytes, pooled stomatocytes I/II, and
spherocytes. The star marks the displayed discocyte's computed scores;
surrounding points and tinted regions are synthetic placeholders pending
collaborator data and decision regions. The feature axes are logarithmic.
Echinocytes are handled using a separate spike score, omitted here.
Lower row: dendrite d011 coloured by Gaussian-product curvature, its
bifiltration, and its degree-0 Hilbert matrix, which counts connected components.
The outlined ROI supplies the Hilbert-count survival curve: the fraction of
its parameter-grid entries with at least `k` components. Amber dashed markers
give the four human annotation counts, with shading spanning their range.
Open heatmap markers
locate the nine displayed slices. In both grids, increasing geodesic radius
rightwards and relaxing the curvature threshold upwards grow the subcomplex;
pale meshes provide context. Counts describe geometric components, not
identified synapses. The two domains have distinct curvature and distance scales.

Focused checks:

```sh
./.venv/bin/python -m py_compile figures/mph_pipeline_overview.py figures/tests/test_mph_pipeline_overview.py
MPLCONFIGDIR=/tmp/mplconfig ./.venv/bin/python -m pytest -q figures/tests/test_mph_pipeline_overview.py
```

## Geodesic bifiltrations and vectorizations

```sh
DENDRITIC_SPINE_DATA_DIR=/path/to/Neuropil-selected \
MPLCONFIGDIR=/tmp/mplconfig \
./.venv/bin/python -m figures.geodesic_bifiltration_overview
```

The recipe writes `geodesic-bifiltration-vectorizations.{pdf,png,json}` to
`DS_PUBLICATION_FIGURES_DIR` (currently `figures/publication/`). The PDF is
7.4 inches wide, composed on a 3.35-inch-high canvas with unused bottom whitespace
trimmed while retaining a 0.04-inch margin below the lowest content. Panel sizes
and alignment are preserved. Export dimensions are recorded in JSON. The PDF
uses vector text and 600-dpi raster geometry. JSON records input hashes,
scientific settings, display settings, package versions, and independent
connected-component checks of all nine dendrite slices. Generated artifacts
remain local under the existing ignore policy.

Required inputs:

- The tracked discocyte mesh `data/0.00_discocyte/000136.obj`.
- The local d009 dendrite mesh selected by `PAPER_HILBERT_COUNT_CONFIGURATION`.
- The matching pooled curvature-percentile artifact and degree-0 minimal
  presentation under the canonical `constants.ds.paths` directories. See the
  dendritic-spine reproduction guide for precomputation commands. Human
  annotation files are not required.

The four panels are (a) a 3 × 3 discocyte bifiltration, (b) its first two landscapes in each
of degrees 0 and 1, (c) the dendrite degree-0 Hilbert matrix, and (d) a 3 × 3 dendrite
bifiltration. Matching colors and panel titles associate each vectorization with its
source. Radius increases to the right in both grids. Natural curvature decreases
upward for both the RBC and dendrite superlevel filtrations. Both grids therefore grow from bottom left to top right;
the Hilbert matrix uses the same upward-decreasing natural-curvature axis.
The landscape heatmap rows are degrees 0 and 1 (top to bottom), and columns
are levels 1 and 2 (left to right).

The discocyte uses geodesic minimum-principal-curvature superlevels, principal radius 8, 3% curvature clipping, and scaled curvature
`c = 300 k2`. Its filtration is floor-quantized with configurable bin widths
(default 0.5 in both coordinates, with origins at zero),
applied to the internal coordinate `-c` for the superlevel filtration. **The same quantized filtration supplies the mesh
slices and the landscapes.** Displayed grades are the Cartesian product of
`r = (4, 10, 18)` and `c = (-10, -20, -30)` (bottom to top). Selected simplices
enter as the natural curvature threshold decreases. These illustrative thresholds
retain the previous three values with the order reversed for superlevel growth;
they do not replace the project's analysis ranges.

The degree-0 and degree-1 landscapes use natural curvature bounds `(-15, 15)`;
the superlevel computation box is `(0, 35) × (-15, 15)` in `(r, -c)` coordinates
and `(100, 100)` resolution. Only the first two levels in each degree are computed;
the heatmap display uses the same bounds in natural coordinates,
with curvature decreasing upward. Each heatmap has its own
linear color scale, by default from zero to its maximum in this display window, labeled by
a separate colorbar. Compare values using the colorbars rather than color alone.
Column headings identify landscape levels; row headings on the right identify degrees.
Each colorbar has a horizontal label in the paper notation $\lambda_k^p$
for level $k$ in degree $p$.
Each landscape and the Hilbert matrix have square plotting areas in physical
units, while retaining their configured coordinate ranges.
The computed landscape array has axes `(degree, level, distance, curvature)`, with
degrees 0 and 1. Multipers' box
sampler includes the lower internal endpoint and excludes the upper one.
The saved natural-curvature coordinates therefore decrease from 48 toward −78,
including 48 and excluding −78; negating coordinates does not reverse array entries.
The displayed levels 1 and 2 correspond to multipers array indices 0 and 1.
Landscapes are obtained from the project's module approximation, not an exact
rank-invariant calculation.

The dendrite uses the live paper configuration without quantization. The current
configuration is original mesh, principal radius 14, Gaussian-product curvature
superlevels, radius range `(0.35, 0.7)`, pooled curvature percentiles `(85, 98)`,
and `(100, 100)` Hilbert resolution. By default its grid samples the endpoints and midpoint
of each vectorization range, so all nine views lie within the outlined region of interest (ROI).
For context, the figure displays a separately sampled `(160, 160)` Hilbert
matrix over `r = (0.15, 0.9)` and natural curvature `c = (0, 80)`. These are
display bounds only; the paper ROI and its original `(100, 100)` matrix remain
unchanged during computation. A thin solid white rectangle
marks the exact ROI, with an unboxed label inside. The Hilbert colorbar is on
the right. Connector arrows are omitted; filtration-direction arrows remain.
The dendrite curvature thresholds and upward arrow sit on the outer right
boundary, opposite the discocyte curvature axis on the outer left.
Natural curvature decreases along the stored second axis; the plotted matrix
transposes the `(distance, internal curvature)` array without reversing that
association. Each displayed component count is checked against the saved
minimal presentation before the figure is exported.

Panel headings use bold letters and lighter colored titles, centered as a group
over their respective plotting areas; the three top headings share a baseline. Mesh-grid settings are labeled
explicitly as `r = ...` and `c = ...`. Thin outer arrows indicate filtration growth,
with compact curvature-direction labels. The landscape group uses shared axis
labels and a separate margin for degree labels; individual colorbars are retained.

Both mesh grids use fixed orthographic cameras without cropping. The discocyte
uses a lower oblique view (35° elevation, −60° azimuth) and directional lighting
from triangle normals to show its faceted geometry. Both grids have thin triangle
outlines and configurable vertex markers; vertex size zero hides every point.
The separate `RBC_MESH_STYLE` and `DS_MESH_STYLE` settings control edge width,
edge and vertex colors, vertex size, and lighting. This changes shading only,
not geometry. Pale full
surfaces provide context behind colored selected simplices. They do not occlude
the selected subcomplex. Mesh-edge shortest paths implement the geodesic
filtration. Radius is expressed in each dataset's mesh-coordinate units;
the two domains' curvature and landscape scales should not be compared.

### Suggested caption

**Geodesic bifiltrations and their vectorizations.** (a) A discocyte mesh filtered
by geodesic radius and minimum principal curvature (superlevel, `c = 300 k2`).
Curvature superlevel sets are expanded by geodesic radius; the selected
subcomplex grows as radius increases or the curvature threshold decreases. (b) The first two multiparameter persistence landscapes in each of
degrees 0 and 1 for the same discocyte bifiltration, shown as heatmaps over a
restricted parameter window. Each heatmap has its own labeled color scale; rows show degrees 0 and 1,
and columns show levels 1 and 2. (c) The degree-0 Hilbert matrix of dendrite d009,
whose entries count connected components, shown over an enlarged context
window. The white rectangle marks the paper region of interest. (d) The corresponding geodesic and
Gaussian-product-curvature superlevel bifiltration, highlighting spine-head
regions. Moving right increases geodesic radius; moving upward relaxes the curvature
threshold, so the bifiltrations grow from bottom left to top right.
Color links each vectorization to its source bifiltration. Pale surfaces show
the complete mesh for context. The Hilbert values count geometric components,
not human annotations or inferred synapse identities.

For a separate output directory or lower-resolution draft:

```python
from figures.geodesic_bifiltration_overview import generate_geodesic_bifiltration_overview

generate_geodesic_bifiltration_overview(
    data_dir="/path/to/Neuropil-selected",
    publication_save_dir="/tmp/bifiltration-figure",
    dpi=200,
)
```

### Manual display settings

Edit the settings near the top of `figures/geodesic_bifiltration_overview.py`,
then rerun the same module command. For example:

```python
RBC_CURVATURE_BIN_SIZE = 0.5  # internal -c = -300 k2 units
RBC_RADIUS_BIN_SIZE = 0.5     # mesh-coordinate units
RBC_LANDSCAPE_RADIUS_RANGE = (0.0, 35.0)
RBC_LANDSCAPE_CURVATURE_RANGE = (15.0, -15.0)  # maximum, minimum; c = 300 k2
HILBERT_CONTEXT_DISTANCE_RANGE = (0.15, 0.9)
HILBERT_CONTEXT_CURVATURE_RANGE = (0.0, 80.0)  # minimum, maximum

RBC_RADII = (5.0, 15.0, 30.0)
RBC_CURVATURES = (5.0, 0.0, -5.0)
DS_RADII = (0.2, 0.45, 0.8)       # columns, left to right: strictly increasing
DS_CURVATURES = (70.0, 31.0, 4.0) # rows, bottom to top: strictly decreasing

LANDSCAPE_VMAX = (
    (35.0, 5.0),  # degree 0: levels 1 and 2
    (11.0, 5.0),  # degree 1: levels 1 and 2
)
```

The RBC quantization widths must be positive and finite. Smaller widths give
finer quantization; larger widths coarsen the filtration. They apply once to the
filtration shared by the mesh panels and landscapes, and are recorded in JSON.
They are independent of the landscape sampling resolution.

The RBC landscape ranges control computation and axes together. Dendrite
context ranges control the surrounding Hilbert matrix and its axes, and must
strictly enclose the paper ROI. Tick positions adapt to the selected ranges.
The mesh-panel grades are independent of the vectorization ranges.

`DS_RADII` and `DS_CURVATURES` each accept exactly three finite values; radii
must be nonnegative. Curvature values are natural Gaussian-product thresholds,
not negated internal coordinates or percentiles. Nonuniform spacing is allowed.
Set either setting to `None` to use that coordinate's paper ROI endpoints and
midpoint. The chosen grades may lie outside the ROI; the ROI and both Hilbert
matrix ranges remain independent of these mesh-panel choices. Component-count
checks evaluate the exact manually chosen grades.

Each `LANDSCAPE_VMAX` entry accepts a positive finite number or `None` for the
automatic maximum in that panel's display window. The default is
`((None, None), (None, None))`. All panels start at zero. Values above a manual
maximum saturate in color, indicated by a colorbar extension; the computed landscape
arrays are unchanged. Resolved limits and requested overrides are recorded in
the JSON sidecar alongside the exact dendrite grades.
