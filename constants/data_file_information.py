import os
from pathlib import Path


class RBCFiles(object):

    def __init__(self, data_dir):
        examples =  {
        "-1.00_spherocyte": [43, 44],
        "-0.67_stomatocyte_II": [30, 31],
        "-0.33_stomatocyte_I": [0, 1],
        "0.00_discocyte": [136, 137],
        "0.33_echinocyte_I": [312, 313],
        "0.67_echinocyte_II": [359, 360],
        "1.00_echinocyte_III": [436, 437],
        }

        self.examples = {cell_type: [f'{str(number).zfill(6)}' for number in examples[cell_type]] for cell_type in examples.keys()}

        other_examples = {
            "A_cell_clusters": [604, 605],
            "B_keratocytes": [673, 674],
            "C_knizocytes": [704, 705],
            "D_multilobate_cells": [727, 728],
            "E_acanthocytes": [739, 740],
        }
        self.other_examples = {cell_type: [f'{str(number).zfill(6)}' for number in other_examples[cell_type]] for cell_type in other_examples.keys()}

        training = {cell_type: sorted(
            [obj_file_name.split('.')[0] for obj_file_name in os.listdir(data_dir / cell_type) if obj_file_name[-4:] == '.obj']) for
                            cell_type in os.listdir(data_dir) if cell_type in examples.keys()}

        excluded = {"-0.67_stomatocyte_II": [f'{str(number).zfill(6)}' for number in [40, 41]]}
        # 40 and 41 are excluded because the mesh file is clearly corrupted
        # 38 and 42 should perhaps be excluded because they have extra surface artifacts

        self.training = {cell_type: [f for f in file_nums if (cell_type not in excluded.keys()) or (f not in excluded[cell_type])] for cell_type, file_nums in training.items()}


class DSFiles:
    """Fixed dendritic-spine cohorts used by the analysis."""

    LARGE_REFERENCE_MESH_TYPE: str = "smooth_resized"
    LARGE_MIN_VERTICES: int = 500
    LARGE_FILE_NUMS: tuple[str, ...] = (
        "d000",
        "d001",
        "d002",
        "d003",
        "d004",
        "d005",
        "d007",
        "d008",
        "d009",
        "d010",
        "d011",
        "d012",
        "d014",
        "d016",
        "d020",
        "d021",
        "d022",
        "d030",
        "d031",
        "d032",
        "d063",
    )
    # These are the FILE_NUMS where smooth_resized mesh has at least 500 vertices
    # obtained by find_large_file_nums with reference_mesh_type = smooth_resized with minimum_vertices = 500

    @staticmethod
    def find_large_file_nums(
        data_dir: str | Path,
        reference_mesh_type: str,
        minimum_vertices: int,
    ) -> tuple[str, ...]:
        """Find dendrites meeting a vertex threshold in one mesh variant."""
        layouts = {
            "original": ("neuropil_recon_1", "data_org"),
            "smooth": ("neuropil_recon_1", "data_smooth"),
            "smooth_resized": ("neuropil_recon_1_resized", "data_org"),
        }
        collection_name, mesh_directory_name = layouts[reference_mesh_type]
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
