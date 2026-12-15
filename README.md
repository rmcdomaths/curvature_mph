# rbc_mph

Two-parameter persistent homology of surface meshes with distance and curvature
filtrations, applied to red blood cells (RBCs) and dendritic spines. This
repository contains the analysis code and figure recipes for the accompanying
paper.

- **RBCs:** multiparameter persistence landscapes and landscape-derived
  features. The classifier used in the paper is maintained separately and is
  not part of this repository.
- **Dendritic spines:** the degree-0 Hilbert matrix, its Hilbert-count survival
  curve, and a spine-count estimate derived from it.

## Layout

| Path | Contents |
| --- | --- |
| `preprocess/` | Mesh loading, curvature computation, curvature percentiles |
| `tda/` | Bifiltrations, multiparameter persistence, landscapes, Hilbert matrices |
| `plot/` | Reusable plotting helpers |
| `constants/` | File selections, specifications, paper configuration, output paths |
| `scripts/rbc/`, `scripts/ds/` | Dataset workflows and precomputations |
| `figures/` | Figure recipes; see [figures/README.md](figures/README.md) and [figures/ds/README.md](figures/ds/README.md) |
| `data/` | Small RBC example meshes used by the figures |

Generated artifacts are written to `outputs/` and `figures/publication/` and
are not tracked.

## Installation

Use Python 3.14.2 and the package versions below. The commands assume the
Python 3.14 executable is `python3.14`.

```sh
python3.14 -m venv .venv
./.venv/bin/python -m pip install multipers==2.6.1 libigl==2.6.2 gudhi==3.12.0 \
    numpy==2.4.4 scipy==1.17.1 pandas==3.0.3 matplotlib==3.10.9 \
    trimesh==4.12.2 scikit-learn==1.8.0 plotly==6.7.0 ipywidgets==8.1.8 \
    anywidget==0.11.0 marimo==0.23.6 joblib==1.5.3 tqdm==4.67.3
```

Run all commands from the repository root.

## Data

The repository includes a small set of RBC examples and two derived RBC feature
tables. Cite the original data sources listed under [References](#references)
when using the inputs.

### Red blood cells

The RBC analysis uses the Spherocyte–Discocyte–Echinocyte cohort from
Simionato et al. [1]. Raw images are available from the [CytoShapeNet v1.0
archive](https://doi.org/10.5281/zenodo.4670205). The authors point to the
[CytoShapeNet repository](https://github.com/kgh-85/cytoShapeNet) for the
preprocessing code and processed data.

A fresh clone needs four additional OBJ files to reproduce the current RBC
results and supplemental bifiltration pages. Put the processed meshes at
these paths, preserving their cell identifiers.

| Cell type | Expected path |
| --- | --- |
| Discocyte | `data/0.00_discocyte/000194.obj` |
| Echinocyte I | `data/0.33_echinocyte_I/000336.obj` |
| Echinocyte II | `data/0.67_echinocyte_II/000408.obj` |
| Echinocyte III | `data/1.00_echinocyte_III/000567.obj` |

The upstream archive entries and redistribution terms for these four exact
meshes remain to be verified. The pipeline overview uses the bundled discocyte
`000136` and also requires the dendritic-spine inputs below.

### Dendritic spines (not included)

The dendritic-spine analysis uses the serial-section electron-microscopy
reconstruction of hippocampal CA1 neuropil of Harris et al. [2], the four
spine annotation trials of the same volume by Bartol et al. [3] (two annotators,
two trials each), and the smoothed and resized meshes of Geraldo et al. [4].

- **EM volume and reconstructions [2]:** available from NeuroData at
  <https://neurodata.io/data/kharris15/> (dataset DOI
  [10.7281/T11Z429Q](https://doi.org/10.7281/T11Z429Q), licence
  [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)); see also the
  Harris lab page <https://synapseweb.clm.utexas.edu/shared-data/2015harris>.
- **Per-dendrite meshes** use the layout below. Geraldo et al. link a [data
  release](https://doi.org/10.5281/zenodo.19593999). The exact public archive
  entries corresponding to `neuropil_recon_1` and `neuropil_recon_1_resized`
  remain to be verified.
- **Annotation tables** use the four `spine_head_analysis.trial_*.dat` tables
  associated with Bartol et al. [3]. The exact download for these tables
  remains to be verified. If you have the tables, the conversion below preserves
  their header, row order, values, and exclusion flags.

Place the files in one directory with this layout and point
`DENDRITIC_SPINE_DATA_DIR` at it:

```text
Neuropil-selected/
├── neuropil_recon_1/dXXX/data_org/dXXX.obj         # original meshes
├── neuropil_recon_1/dXXX/data_smooth/dXXX.obj      # smoothed meshes
├── neuropil_recon_1_resized/dXXX/data_org/dXXX.obj # smoothed and resized meshes
└── spine_head_analysis.trial_{1,2,3,4}.csv         # four annotation trials
```

```sh
export DENDRITIC_SPINE_DATA_DIR=/path/to/Neuropil-selected
BARTOL_SUPPLEMENT_DIR=/path/to/Bartol-annotation-tables
(
    set -e
    mkdir -p "$DENDRITIC_SPINE_DATA_DIR"
    for trial in 1 2 3 4; do
        name="spine_head_analysis.trial_$trial"
        source="$BARTOL_SUPPLEMENT_DIR/$name.dat"
        test -f "$source"
        awk 'NR == 1 {sub(/^#[[:space:]]*/, "")} NF {$1=$1; print}' OFS=, \
            "$source" > "$DENDRITIC_SPINE_DATA_DIR/$name.csv"
    done
)
```

## Reproducing the figures

**Dendritic spines.** Precompute curvature percentiles and minimal
presentations, then render. Both precompute commands skip existing artifacts.
The default settings prepare the full analysis grid, which requires up to
7,840 minimal presentations for the current 28-dendrite cohort.

```sh
export DENDRITIC_SPINE_DATA_DIR=/path/to/Neuropil-selected
./.venv/bin/python -m scripts.ds.precompute_curvature_percentiles
./.venv/bin/python -m scripts.ds.precompute_minimal_presentations
./.venv/bin/python -m figures.ds.reproduce paper    # dendritic-spine figures and ROI table
./.venv/bin/python -m figures.ds.reproduce summary  # a single figure
```

The paper's Hilbert-count configuration is in
`constants/ds/hilbert_count_config.py`. Each figure is saved with a JSON file
recording its settings and inputs.

**RBCs and cross-domain figures:**

```sh
./.venv/bin/python -m figures.rbc.bifiltration_si
./.venv/bin/python -m figures.rbc.classification_results
./.venv/bin/python -m figures.mph_pipeline_overview   # also needs DENDRITIC_SPINE_DATA_DIR
```

The RBC plots read the included geodesic feature tables for [`k1`
curvature](figures/features_distance-geodesic-1_curvature-k1-superlevel-300.csv)
and [mean curvature](figures/features_distance-geodesic-1_curvature-mean-superlevel-300.csv).
The recipes recompute the displayed example landscapes from the meshes and
check their integrals against these tables. Whole-cohort feature extraction
still needs a provenance record with the precise dataset release, script
revision, settings, and exclusions. The classifier evaluation is maintained
separately.

The manuscript also uses three supplied graphics. The motivation panel is
`figures/motivation_draft_3.png` in the manuscript sources. The two curvature
grids there are `figures/si/rbc/curvature_grid_rbc.png` and
`figures/si/rbc/curvature_grid_ds.png`. Their editable sources or generation
recipes still need to be identified.

## References

1. G. Simionato, K. Hinkelmann, R. Chachanidze, P. Bianchi, E. Fermo, *et al.*,
   Red blood cell phenotyping from 3D confocal images using artificial neural
   networks, *PLOS Comput. Biol.* **17**, e1008934 (2021).
   [doi:10.1371/journal.pcbi.1008934](https://doi.org/10.1371/journal.pcbi.1008934)
2. K. M. Harris, J. Spacek, M. E. Bell, P. H. Parker, L. F. Lindsey, A. D. Baden,
   J. T. Vogelstein, and R. Burns, A resource from 3D electron microscopy of
   hippocampal neuropil for user training and tool development, *Sci. Data*
   **2**, 150046 (2015). [doi:10.1038/sdata.2015.46](https://doi.org/10.1038/sdata.2015.46)
3. T. M. Bartol Jr., C. Bromer, J. Kinney, M. A. Chirillo, J. N. Bourne,
   K. M. Harris, and T. J. Sejnowski, Nanoconnectomic upper bound on the
   variability of synaptic plasticity, *eLife* **4**, e10778 (2015).
   [doi:10.7554/eLife.10778](https://doi.org/10.7554/eLife.10778)
4. A. K. A. Geraldo, M. A. Chirillo, K. M. Harris, and T. G. Fai,
   Curvature-based machine-learning method for automated segmentation of
   dendritic spines, *Biophys. J.* **125**, 3604–3619 (2026).
   [doi:10.1016/j.bpj.2026.06.005](https://doi.org/10.1016/j.bpj.2026.06.005)
