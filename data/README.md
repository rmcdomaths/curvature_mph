# Data for reproducing the figures

The code reads input data from two directories:

| Data | Default location | Override | Constant |
| --- | --- | --- | --- |
| Red blood cells | `data/rbc/` | `RBC_DATA_DIR` | `constants.rbc.paths.RBC_DATA_DIR` |
| Dendritic spines | `data/ds/` | `DENDRITIC_SPINE_DATA_DIR` | `constants.ds.paths.DS_DATA_DIR` |

Put the files in the default location, either by copying them or by linking
them from wherever they already live (see [Linking data kept
elsewhere](#linking-data-kept-elsewhere)). Alternatively, set the environment
variable to the directory that holds the data, for example
`export DENDRITIC_SPINE_DATA_DIR=/path/to/Neuropil-selected`. Added data are
local inputs: do not commit them.

The repository includes a small set of RBC examples and two derived RBC feature
tables. Cite the original data sources listed under [References](#references)
when using the inputs.

## Red blood cells

The RBC analysis uses the Spherocyte–Discocyte–Echinocyte cohort from
Simionato et al. [1]. Raw images are available from the [CytoShapeNet v1.0
archive](https://doi.org/10.5281/zenodo.4670205). The authors point to the
[CytoShapeNet repository](https://github.com/kgh-85/cytoShapeNet) for the
preprocessing code and processed data.

Place the meshes in one subdirectory per cell class, named as in the
cytoShapeNet data (for example `data/rbc/0.00_discocyte/000136.obj`). A fresh
clone needs four additional OBJ files to reproduce the current RBC results and
supplemental bifiltration pages. Put the processed meshes at these paths,
preserving their cell identifiers.

| Cell type | Expected path |
| --- | --- |
| Discocyte | `data/rbc/0.00_discocyte/000194.obj` |
| Echinocyte I | `data/rbc/0.33_echinocyte_I/000336.obj` |
| Echinocyte II | `data/rbc/0.67_echinocyte_II/000408.obj` |
| Echinocyte III | `data/rbc/1.00_echinocyte_III/000567.obj` |

The upstream archive entries and redistribution terms for these four exact
meshes remain to be verified. Both cross-domain figures use the bundled
discocyte `000136` and also require dendritic-spine inputs.

The RBC figures use the included geodesic feature tables for [maximum
principal curvature](../figures/features_distance-geodesic-1_curvature-k1-superlevel-300.csv)
and [mean curvature](../figures/features_distance-geodesic-1_curvature-mean-superlevel-300.csv).
The recipes check recomputed example landscape integrals against these tables.
Whole-cohort feature extraction still needs a provenance record with the
precise dataset release, script revision, settings, and exclusions.

## Dendritic spines

The dendritic-spine meshes and annotation tables are not part of the repository.
Download them from Zenodo [5] (doi:10.5281/zenodo.25388100):
`neuropil_selected.zip` holds the files in the layout below, and `SHA256SUMS`
lists their checksums. From the repository root:

```sh
unzip neuropil_selected.zip -d data/ds
(cd data/ds && shasum -a 256 -c /path/to/SHA256SUMS)
```

The analysis uses the serial-section electron-microscopy reconstruction of
hippocampal CA1 neuropil of Harris et al. [2], the four spine annotation trials
of the same volume by Bartol et al. [3] (two annotators, two trials each), and
the smoothed and the resized meshes of Geraldo et al. [4]. The resized meshes
(`neuropil_recon_1_resized/dXXX/data_org`, mesh type `resized`) were obtained
from the original meshes, not the smoothed meshes, by quadric decimation to 1/8
of the original vertex count (Geraldo et al. [4], Supplementary Document,
Section S6.2; confirmed by the data providers). The vertex-count ratio is
7.92–8.00 for every dendrite in the analyzed cohort, and the resized vertices
lie about twice as close to the original surface as to the smoothed surface.

- **EM volume and reconstructions [2]:** available from NeuroData at
  <https://neurodata.io/data/kharris15/> (dataset DOI
  [10.7281/T11Z429Q](https://doi.org/10.7281/T11Z429Q), licence
  [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)); see also the
  Harris lab page <https://synapseweb.clm.utexas.edu/shared-data/2015harris>.
- **Per-dendrite meshes** are from Geraldo et al. [4] and are included in the
  Zenodo record [5]. Their own [data
  release](https://doi.org/10.5281/zenodo.19593999) does not contain this
  per-dendrite layout.
- **Annotation tables** are the four `spine_head_analysis.trial_*.dat` tables
  of Bartol et al. [3], distributed under the Creative Commons Attribution
  License. The Zenodo record [5] contains them converted to CSV with the
  recipe below, which preserves their header, row order, values, and exclusion
  flags.

The Zenodo record unpacks to this layout. To keep the files in another
directory, link its entries into `data/ds/` or set `DENDRITIC_SPINE_DATA_DIR`.

```text
data/ds/
├── neuropil_recon_1/dXXX/data_org/dXXX.obj         # original meshes
├── neuropil_recon_1/dXXX/data_smooth/dXXX.obj      # smoothed meshes
├── neuropil_recon_1_resized/dXXX/data_org/dXXX.obj # original meshes decimated to 1/8 of the vertices
└── spine_head_analysis.trial_{1,2,3,4}.csv         # four annotation trials
```

The CSV files in the Zenodo record were made from the original `.dat` tables
with this conversion, run from the repository root:

```sh
DS_DATA_DIR=data/ds  # or the directory you use instead
BARTOL_SUPPLEMENT_DIR=/path/to/Bartol-annotation-tables
(
    set -e
    mkdir -p "$DS_DATA_DIR"
    for trial in 1 2 3 4; do
        name="spine_head_analysis.trial_$trial"
        source="$BARTOL_SUPPLEMENT_DIR/$name.dat"
        test -f "$source"
        awk 'NR == 1 {sub(/^#[[:space:]]*/, "")} NF {$1=$1; print}' OFS=, \
            "$source" > "$DS_DATA_DIR/$name.csv"
    done
)
```

## Linking data kept elsewhere

If the data already live in another directory, link its contents into the
default location rather than copying them. A symbolic link is a small file that
points to another file or directory; the code reads through it as if the data
were in `data/ds/`. From the repository root:

```sh
SOURCE=/path/to/Neuropil-selected
for entry in neuropil_recon_1 neuropil_recon_1_resized \
    spine_head_analysis.trial_{1,2,3,4}.csv; do
    ln -s "$SOURCE/$entry" "data/ds/$entry"
done
```

Link the entries individually rather than replacing `data/ds/` with a single
link, so that the tracked `data/ds/README.md` stays in place. The same works for
RBC class directories in `data/rbc/`. Removing a link (`rm data/ds/<entry>`)
does not touch the data it points to.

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
5. Per-dendrite surface meshes and spine-annotation tables of hippocampal CA1
   neuropil, Zenodo (2026).
   [doi:10.5281/zenodo.25388100](https://doi.org/10.5281/zenodo.25388100)
