import os
from pathlib import Path


class RBCFiles(object):

    def __init__(self, data_dir):
        sde_examples =  {
        "-1.00_spherocyte": [43, 44],
        "-0.67_stomatocyte_II": [30, 31],
        "-0.33_stomatocyte_I": [0, 1],
        "0.00_discocyte": [136, 137],
        "0.33_echinocyte_I": [312, 313],
        "0.67_echinocyte_II": [359, 360],
        "1.00_echinocyte_III": [436, 437],
        }

        self.sde_examples = {cell_type: [f'{str(number).zfill(6)}' for number in sde_examples[cell_type]] for cell_type in sde_examples.keys()}

        other_examples = {
            "A_cell_clusters": [604, 605],
            "B_keratocytes": [674, 685],
            "C_knizocytes": [712, 724],
            "D_multilobate_cells": [734, 738],
            "E_acanthocytes": [788, 778],
        }
        self.other_examples = {cell_type: [f'{str(number).zfill(6)}' for number in other_examples[cell_type]] for cell_type in other_examples.keys()}

        # Cells used in the collaborator's mean-superlevel classifier figure. Identified by matching
        # truncated landscape integrals (geodesic-1, mean-superlevel-300). The spherocyte is ambiguous:
        # 000074, 000115 and 000124 give the same truncated values; 000044 is the one in data/examples.
        # The figure has no stomatocyte I, so 000000 (from sde_examples) is used for it.
        classifier_examples = {
            "-1.00_spherocyte": [44],
            "-0.67_stomatocyte_II": [30],
            "-0.33_stomatocyte_I": [0],
            "0.00_discocyte": [194],
            "0.33_echinocyte_I": [336],
            "0.67_echinocyte_II": [408],
            "1.00_echinocyte_III": [567],
        }
        self.classifier_examples = {cell_type: [f'{str(number).zfill(6)}' for number in classifier_examples[cell_type]] for cell_type in classifier_examples.keys()}

        def list_obj_file_nums(cell_type):
            return sorted(
                [obj_file_name.split('.')[0] for obj_file_name in os.listdir(data_dir / cell_type) if obj_file_name[-4:] == '.obj'])

        sde_training = {cell_type: list_obj_file_nums(cell_type)
                         for cell_type in os.listdir(data_dir) if cell_type in sde_examples.keys()}
        other_training = {cell_type: list_obj_file_nums(cell_type)
                           for cell_type in os.listdir(data_dir) if cell_type in other_examples.keys()}

        # Excluded before mesh/MPH/feature computation - self.sde_training/self.other_training
        # below never list these.
        self.exclude_from_computation = {"-0.67_stomatocyte_II": [f'{str(number).zfill(6)}' for number in [40, 41]]}
        # 40 and 41 are excluded because the mesh file is clearly corrupted
        # 38 and 42 should perhaps be excluded because they have extra surface artifacts

        # Mesh/MPH/features are still computed as normal for these - only filtered out of
        # the features table at ML/analysis time (see ml.models.LearnRBCSpecification).
        # Excluding them from computation would have meant never computing the features
        # that revealed the problem in the first place.
        self.exclude_from_training = {
            "0.00_discocyte": [f'{str(number).zfill(6)}' for number in [182]],
            "0.67_echinocyte_II": [f'{str(number).zfill(6)}' for number in [371, 372, 402]],
        }
        # 182, 371, 372, and 402: degree-1 lambda-0 landscape integral blows up to 130x-1600x
        # the dataset median under every geodesic-distance filtration (only mildly elevated,
        # 2x-14x, under euclidean-distance filtrations). k2 curvature plots of these 4 meshes
        # show a genuinely tight central dimple / spicule-collar pinch, not a corrupted mesh,
        # but severe enough to be pathological specifically for the geodesic-distance filtration.

        def drop_excluded(file_nums_by_cell_type):
            return {cell_type: [f for f in file_nums if (cell_type not in self.exclude_from_computation.keys()) or (f not in self.exclude_from_computation[cell_type])]
                    for cell_type, file_nums in file_nums_by_cell_type.items()}

        self.sde_training = drop_excluded(sde_training)
        self.other_training = drop_excluded(other_training)


class DSFiles:
    """Fixed dendritic-spine cohorts used by the analysis."""

    LARGE_SELECTION_RULE: str = (
        "At least one included spine annotation in each of the four trials with exclude == False."
    )
    LARGE_FILE_NUMS: tuple[str, ...] = (
        "d000",
        "d001",
        "d002",
        "d003",
        "d004",
        "d007",
        "d008",
        "d009",
        "d010",
        "d011",
        "d012",
        "d014",
        "d016",
        "d019",
        "d020",
        "d021",
        "d022",
        "d030",
        "d031",
        "d032",
        "d037",
        "d040",
        "d059",
        "d062",
        "d063",
        "d104",
        "d109",
        "d118",
    )
    # Obtained with find_annotation_consensus_file_nums; no vertex cutoff.

    @staticmethod
    def find_annotation_consensus_file_nums(
        data_dir: str | Path,
    ) -> tuple[str, ...]:
        """Find original-mesh dendrites with an included spine in all four trials.

        Agreement concerns spine presence per dendrite, not spatial identity of
        individual annotations. Flagged annotations (exclude == True) are omitted.
        """
        import pandas as pd

        data_dir = Path(data_dir).expanduser()
        collection_dir = data_dir / "neuropil_recon_1"
        file_nums = {
            sample_dir.name
            for sample_dir in collection_dir.iterdir()
            if sample_dir.is_dir()
            and sample_dir.name.startswith("d")
            and (sample_dir / "data_org" / f"{sample_dir.name}.obj").is_file()
        }
        for trial in (1, 2, 3, 4):
            annotations = pd.read_csv(data_dir / f"spine_head_analysis.trial_{trial}.csv")
            included_file_nums = annotations.loc[
                annotations["exclude"] == False, "sy"
            ].str[:4]
            file_nums.intersection_update(included_file_nums)

        return tuple(sorted(file_nums))

    @staticmethod
    def find_large_file_nums(
        data_dir: str | Path,
        reference_mesh_type: str,
        minimum_vertices: int,
    ) -> tuple[str, ...]:
        """Find dendrites meeting a vertex threshold in one mesh variant."""
        from constants.ds.paths import DS_MESH_LOCATIONS

        collection_name, mesh_directory_name = DS_MESH_LOCATIONS[reference_mesh_type]
        collection_dir = Path(data_dir).expanduser() / collection_name

        file_nums = []
        for sample_dir in collection_dir.iterdir():
            file_num = sample_dir.name
            if not sample_dir.is_dir() or not file_num.startswith("d"):
                continue
            mesh_path = sample_dir / mesh_directory_name / f"{file_num}.obj"
            if not mesh_path.is_file():
                continue
            with mesh_path.open("rb") as mesh_file:
                vertex_count = sum(line.startswith(b"v ") for line in mesh_file)
            if vertex_count >= minimum_vertices:
                file_nums.append(file_num)

        return tuple(sorted(file_nums))