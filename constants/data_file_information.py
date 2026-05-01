import os
from constants.todo import LRtoImplement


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

        training = {cell_type: sorted(
            [obj_file_name.split('.')[0] for obj_file_name in os.listdir(data_dir / cell_type) if obj_file_name[-4:] == '.obj']) for
                            cell_type in os.listdir(data_dir)}

        excluded = {"-0.67_stomatocyte_II": [f'{str(number).zfill(6)}' for number in [40, 41]]}
        # 40 and 41 are excluded because the mesh file is clearly corrupted
        # 38 and 42 should perhaps be excluded because they have extra surface artifacts

        self.training = {cell_type: [f for f in file_nums if (cell_type not in excluded.keys()) or (f not in excluded[cell_type])] for cell_type, file_nums in training.items()}

class DSFiles(object):

    def __init__(self, data_dir):
        raise LRtoImplement(f'Here should be specified which DS files to use')