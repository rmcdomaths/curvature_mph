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
`DS_PUBLICATION_FIGURES_DIR`. The uncropped canvas is exactly **7.0 × 2.95 inches**;
the PNG is 4200 × 1770 pixels at 600 dpi. Text remains vector in the PDF.
The JSON records sources/hashes, settings, cameras, grades, feature rows,
placeholder status and software versions. The NPZ retains both landscapes,
their integrals, the ROI and context Hilbert matrices, and the survival curve.
Generated artifacts remain local under the existing ignore policy.

The upper row uses tracked discocyte `000136`, **geodesic distance and scaled
maximum principal curvature `c = 300 k1`, with a superlevel filtration**.
Curvature fitting uses radius 8 and 3% clipping, retaining the previous RBC
overview's preprocessing. The bifiltration is floor-quantized at widths 0.5 in
both `(r, -c)` coordinates; the slices and landscapes share that same object.
Only homological degree 1 and landscape levels 1 and 2 are computed. The
displayed landscapes use the window `0 <= r <= 50`, `0 <= c <= 50` on a
100 × 100 grid. This window is for display only and is not the integration box.

The loop scores `I_j` follow the RBC feature table exactly: the landscapes are
recomputed on the box of the shared preset
`PresetVectorizationSpecifications('landscapes').get('k1', 'geodesic')`
(`0 <= r <= 100`, `-54 <= c <= 75`, 100 × 100), and integrated with
`compute_basic_integrals` (`_all`: raw grid sum, no cell-area factor). For
`000136` this reproduces the CSV scores. The display-window parameter-area
integrals and raw display-grid sums are recorded in JSON for provenance only.
The exact feature boxes and values belong in the SI; this panel only
illustrates the pipeline.

Layout is defined by inch constants at the top of the recipe: every panel in a
row shares one bottom and one height, and each column shares one x-extent in
both rows, so panel edges, titles, and axis labels align on a single grid.
Axis labels are pinned at fixed inch offsets, independent of tick-label widths.
Every panel has a title, left-aligned on the same baseline directly after its
panel letter, starting with "Surface mesh" in the Data column.
Panels are lettered (a)–(d) in the RBC row and (e)–(h) in the dendrite row,
under the column headers Data, Bifiltration, Vectorization, and Analysis.
Typography uses three sizes: 8 pt bold for headers, row labels and panel
letters; 7 pt for axis labels and panel titles; 6 pt for ticks, legends and
in-panel annotations. Parameter axes are labelled "Radius r" and "Curvature c"
throughout; the input-mesh colourbars define `c = 300 k1` (RBC) and
`c = k1 k2` (dendrite). Light grey filled arrows mark pipeline transitions;
thinner grey arrows mark filtration directions.

The two viridis landscape heatmaps are 0.66-inch squares, vertically centred in
their row, and sit side by side under the title
"Persistence landscapes" and share a vertical colourbar, a bottom "Radius r"
label, and a "Curvature c" label. Their shared colour scale runs from zero to
the maximum landscape value, with integer colourbar ticks and ticks at 0, 25
and 50. Level labels and floored integrals sit inside the panels. The Hilbert
matrix spans the same x-extent as the landscape pair, and both colourbars share
one position and width. Both domains use the same bifiltration styling:
muted-blue included faces, thin darker-blue edges, dark isolated vertices, and
pale full-mesh context. Included faces seen from inside the mesh, through gaps
in a slice, are drawn in a pale, near-flat-lit tint of the same blue; inner
faces hidden behind included outer faces are not drawn. This relies on the
outward face orientation of both meshes. Smooth lighting changes shading only. The colour does
not identify individual connected components.
Integral labels show the floored feature-box scores, not integrals of the
displayed window; the feature point retains full-precision scores. Input-mesh colours use reversed
inferno, so low curvature is bright and high curvature is dark.
Input-mesh colour scales are fixed at 0–50 for RBCs (scaled `300 k1`) and
−10–50 for dendrites (`k1 k2`; most vertices lie near zero, so the negative
lower bound keeps the shaft visible on white); colours saturate outside those
display bounds without changing the curvature values used for computation.
Landscapes use multipers module
approximation, not an exact rank-invariant computation.

The lower row uses **d011**, the live `PAPER_HILBERT_COUNT_CONFIGURATION`, and a
single horizontal PCA camera for the complete segment. Camera projection never
changes biological coordinates. The 3 × 3 display grades are independent of the
paper ROI, with radius increasing rightwards and natural curvature decreasing
upwards. Each grid, titled "Geodesic bifiltration G_{r,c}", is laid out like a plot axis:
arrows along its left and bottom edges point in the directions that grow the
subcomplex, with values just outside them and "Curvature c" and "Radius r"
labels outside the values, matching the heatmap axes. RBC threshold numbers remain in scaled
`300 k1` units. All nine connected-component totals are checked against the saved
degree-0 presentation at the exact grades, including isolated vertices.
The broader Hilbert heatmap supplies context; its white outline is the paper
ROI, labelled in its upper-left corner, and its small open markers locate the
nine slices. Its display colour scale is fixed at 0–20, with colourbar ticks
0, 10, and "≥ 20"; larger counts saturate
without changing the matrix values. The survival curve uses
the separately sampled configured ROI matrix, with equal grid weights and
the inclusive `count >= k` convention. Its inset legend ("Hilbert count", "Human counts", each on two lines) sits in the
upper right, clear of both curves, and its fraction axis starts at zero. It is not computed from the context
heatmap or from human annotation counts. The panel follows the main result's
muted-blue line, dark-blue markers, and component-count threshold notation ξ,
without gridlines, with abbreviated axis labels "Count threshold ξ" and
"Fraction ≥ ξ", under the panel title "Hilbert-count survival".
Integer markers are the evaluated
thresholds; line segments guide the eye. Its count axis runs from 0 to 25
(expanding only if needed to retain a future input's full tail). Amber dashed
lines and top markers show the four human annotation-trial counts; the amber
band spans their minimum and maximum. Counts use the paper configuration's
flagged-annotation exclusion. All four source CSV hashes and trial counts are
recorded in JSON, and the counts are also saved in NPZ. They are reference
counts, not Hilbert estimates or spatial validation.

### RBC feature panel

Panel (d) plots the degree-1 loop integrals `I1`, `I2` (levels 1 and 2, `_all`
columns) from `figures/features_distance-geodesic-1_curvature-k1-superlevel-300.csv`
(override with `RBC_FEATURE_CSV`). Stomatocytes I/II are pooled; echinocytes are
not shown. Colours come from `constants/values.py` (`CellTypeColors`).

The background is a **display-only** k-nearest-neighbour vote (uniform weights,
Euclidean distance in `log10 I1, log10 I2`, fitted on all plotted cells; ties go
to the first class in `CLASS_COLORS`). Set `KNN_NEIGHBORS` (default 3) or pass
`knn_neighbors` to `generate_pipeline_overview`. No accuracy or predictions are
computed. View limits use the 0.5-99.5 percentiles of each score; cells outside
the view are listed in the JSON (`outside_view`) but still enter the kNN.

The CSV scores for cell `000136` (the displayed mesh) must match the feature
integrals recomputed by the recipe; a mismatch triggers a warning and is
recorded as `example_matches_recomputed_features` in the JSON.

### Caption draft for the current illustrative version

**From surface geometry to interpretable summaries.** Upper row: a discocyte
coloured by maximum principal curvature (`c = 300 k1`), its geodesic-curvature
superlevel bifiltration, and its first two degree-1 multiparameter persistence
landscapes. Their integrals define the two loop scores (integration box given in
the SI). The feature plane illustrates the three morphological classes used in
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
