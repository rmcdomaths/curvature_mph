# Reproducing the figures

Run commands from the repository root with the project's Python environment.
The recipes are in `figures/ds/`; each preserves its figure dimensions, camera
views, colors, thresholds, annotation exclusions, and output filenames.
PNG and PDF outputs have JSON sidecars recording the scientific settings and
input paths. By default they are written to the existing `figures/publication/`
directory, exposed as `constants.ds.paths.DS_PUBLICATION_FIGURES_DIR`.
Generated outputs and full dendritic-spine data remain local.

## Manuscript figures

| Placement | Figure | Recipe in `figures/ds/` | Reproduction selection |
| --- | --- | --- | --- |
| Main paper | Localized components and Hilbert-count survival results | `hilbert_count_summary_plot.py` → `generate_paper_figure` | `summary` |
| Appendix | d009 overcounting | `d009_overcounting.py` | `overcounting` |
| Appendix | Localization failure examples | `component_localization_failure_examples.py` | `localization-failures` |
| Appendix | Curvature-percentile selection | `curvature_percentile_selection.py` | `curvature-percentiles` |
| Appendix | Curvature comparison, d000 | `hilbert_count_curvature_comparison.py` → `generate_d000_curvature_type_comparison` | `curvature-comparison` |
| Appendix | Mesh-type comparison, full large-dendrite cohort | `hilbert_count_mesh_comparison.py` | `mesh-comparison` |
| Appendix | Distance comparison, d000 | `hilbert_count_distance_comparison.py` | `distance-d000` |
| Appendix | Hilbert-count survival construction, d000 | `hilbert_count_survival_construction.py` | `survival-construction` |

```sh
export DENDRITIC_SPINE_DATA_DIR="/path/to/Neuropil-selected"
./.venv/bin/python -m figures.ds.reproduce
```

To render only one section or figure, or save a separate copy:

```sh
./.venv/bin/python -m figures.ds.reproduce main
./.venv/bin/python -m figures.ds.reproduce appendix
./.venv/bin/python -m figures.ds.reproduce summary --output-dir /tmp/paper-figures
```

`--data-dir` can replace the environment variable. Each recipe module can also
be run with `python -m figures.ds.<module>`; the reproduction selections above
are the authoritative list of manuscript outputs.

The main figure uses **d014, d009, d000**, in that order, with slice grade
**(0.5, 30.0)**, annotation matching distance **0.12**, survival display maximum
**90**, camera **(18°, −66°)**, and the survival-function representation without
a Hilbert-derived spine-count estimate. These explicit settings are retained in
`generate_paper_figure`; the general plotting function has separate defaults.

The shared scientific configuration is
`constants/ds/hilbert_count_config.py:PAPER_HILBERT_COUNT_CONFIGURATION`.
Currently it specifies geodesic distance, the original mesh, Gaussian-product
curvature with a superlevel filtration, principal radius 14, distance range
(0.35, 0.7), curvature percentiles (85, 98), resolution (100, 100), and exclusion
of flagged human spine annotations. Comparison recipes retain their explicit
comparison settings: in particular, the mesh comparison uses radii 14, 14, and
5 for original, smooth, and smooth-resized meshes. Display thresholds and
annotation-location matching settings remain specific to their recipes.

## Required local inputs

- Mesh variants and the four human annotation CSV files expected by `TDS` and
  `scripts.ds.component_localization`, under `DENDRITIC_SPINE_DATA_DIR`.
- Pooled per-radius curvature-percentile CSV/metadata artifacts under
  `outputs/ds/precomputed/curvature_percentiles/`.
- Unquantized degree-0 minimal presentations under
  `outputs/ds/precomputed/minimal_presentations/`, for the samples, mesh types,
  distance filtrations, curvature types, and radii used by each recipe.

The percentile-selection figure needs only the curvature-percentile artifact.
The two localization appendix figures need meshes and annotation coordinates.
Hilbert figures additionally load the minimal presentations and vectorize them
in memory; missing presentations raise an error rather than silently launching
precomputation. Human annotation counts, spatial annotation matches, and
Hilbert-derived counts retain their distinct meanings.

The existing preparation scripts are
`python -m scripts.ds.precompute_curvature_percentiles` and
`python -m scripts.ds.precompute_minimal_presentations`. They use the same data
environment variable and skip existing artifacts. Their configured grids are
broader than the paper's needs and may take substantial time; inspect their
settings before running them. The paper's explicit distance range does not
require the optional edge-length-percentile artifact.

Use the existing environment with NumPy, pandas, Matplotlib, trimesh, multipers,
and the mesh/curvature dependencies of `preprocess` and `tda`. This repository
does not yet supply a complete portable environment specification; figure
sidecars record the software versions already reported by each recipe.

## Supporting figures outside the paper

These remain available but are not generated by `reproduce`:

```sh
# Hilbert and human count-survival curves for every large dendrite.
./.venv/bin/python -m figures.ds.hilbert_count_all_dendrites

# Individual fixed-grade localization figures for every large dendrite.
DENDRITE_FILE_NUMS=all ./.venv/bin/python -m figures.ds.dendrite_component_localization
```

The all-dendrites survival figure writes to `figures/publication/`. Individual
localization figures and their batch manifest use
`constants.ds.paths.DS_DENDRITE_COMPONENT_LOCALIZATION_DIR`, under
`outputs/ds/analyses/dendrite_component_localization/`. Set
`DENDRITE_FILE_NUMS=d000,d009` to select segments; omitting it renders d009.
These fixed-grade comparisons do not assume that the higher-grade component
count matches the human annotation count.

## Code organization

Figure recipes own manuscript-specific composition and settings.
`survival_panels.py`, `component_localization_panels.py`, and `style.py` contain
shared publication rendering. `scripts/ds/hilbert_count_data.py` handles shared
Hilbert loading and percentile-bound resolution without plotting;
`scripts/ds/hilbert_count.py` retains the array-based scientific definitions.
Dataset-neutral 3D framing and rasterization live in `plot/plot_meshes.py`.
