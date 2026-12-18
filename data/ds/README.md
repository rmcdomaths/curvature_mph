# Dendritic-spine data

This directory is the default location of the dendritic-spine meshes and
annotation tables (`constants.ds.paths.DS_DATA_DIR`). It is empty in a fresh
clone: the data are not part of the repository and should not be committed.
Download them from Zenodo
([doi:10.5281/zenodo.25388100](https://doi.org/10.5281/zenodo.25388100)) and
unzip `neuropil_selected.zip` here.

Expected layout:

```text
data/ds/
├── neuropil_recon_1/dXXX/data_org/dXXX.obj         # original meshes
├── neuropil_recon_1/dXXX/data_smooth/dXXX.obj      # smoothed meshes
├── neuropil_recon_1_resized/dXXX/data_org/dXXX.obj # original meshes decimated to 1/8 of the vertices
└── spine_head_analysis.trial_{1,2,3,4}.csv         # four annotation trials
```

Copy or link the files here, or set `DENDRITIC_SPINE_DATA_DIR` to a directory
with the same layout. See [../README.md](../README.md) for sources, annotation
conversion, and linking.
