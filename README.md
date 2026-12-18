# curvature_mph

This repository contains the analysis code and figure recipes for a study of
two-parameter persistent homology on surface meshes with distance and curvature
filtrations. The red blood cell (RBC) analysis computes persistence landscapes
and their features. The dendritic-spine analysis uses the degree-0 Hilbert-count
survival curve and a spine-count estimate derived from it. The paper's RBC
classifier is maintained separately.

## Installation

Use Python 3.14.2 and run these commands from the repository root.

```sh
python3.14 -m venv .venv
./.venv/bin/python -m pip install multipers==2.6.1 libigl==2.6.2 \
    numpy==2.4.4 scipy==1.17.1 pandas==3.0.3 matplotlib==3.10.9 trimesh==4.12.2
```

`multipers` also installs GUDHI, joblib, tqdm, and scikit-learn. The RBC
feature-plane figures use scikit-learn for the illustrated decision regions.
Interactive viewers are optional. Install `plotly`, `ipywidgets`, and
`anywidget` to use the widgets.

## Reproducing the figures

Input data live under `data/`: RBC meshes in `data/rbc/` and dendritic-spine
meshes and annotation tables in `data/ds/`. The repository includes example RBC
meshes and two feature tables; a fresh clone needs four additional RBC meshes for
the results and supplemental pages, and the dendritic-spine data are
available from Zenodo
([doi:10.5281/zenodo.25388100](https://doi.org/10.5281/zenodo.25388100)).
To keep the data elsewhere, set `RBC_DATA_DIR` or `DENDRITIC_SPINE_DATA_DIR`. See
the [data setup guide](data/README.md) for exact paths, annotation conversion,
and sources.

### Dendritic spines

```sh
./.venv/bin/python -m scripts.ds.precompute_paper_inputs
./.venv/bin/python -m figures.ds.reproduce paper
```

Precomputation uses the fixed paper settings and skips existing artifacts. Use
`summary` in place of `paper` to render only the main dendritic-spine figure.
See the [dendritic-spine figure guide](figures/ds/README.md) for other selections
and configuration details.

### Red blood cells and cross-domain figures

```sh
./.venv/bin/python -m figures.rbc.bifiltration_si
./.venv/bin/python -m figures.rbc.classification_results
./.venv/bin/python -m figures.mph_pipeline_overview
./.venv/bin/python -m figures.geodesic_bifiltration_overview
```

Run the RBC bifiltration pages first to prepare the landscapes used in the
results figure. Both cross-domain figures use the dendritic-spine setup above.
Outputs are written to `outputs/` and `figures/publication/`. See the
[RBC and cross-domain figure guide](figures/README.md) for recipe details and
supplied manuscript graphics.
