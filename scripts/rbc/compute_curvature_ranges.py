'''
For each RBC cell type in the training data, computes the min/max value taken by
each curvature type and saves the result as a csv (rows=rbc types, columns=curvature
types, cells="min, max").
'''
from pathlib import Path
import pandas as pd
from constants.data_file_information import RBCFiles
from preprocess.bio_data import TRBC
from constants.rbc.paths import RBC_DATA_DIR

base_dir = Path(__file__).resolve().parents[2]
data_base_dir = RBC_DATA_DIR
outputs_dir = base_dir / 'outputs'
outputs_dir.mkdir(parents=True, exist_ok=True)

cell_types_files = RBCFiles(data_dir=data_base_dir).sde_training
curvature_types = ['k1', 'k2', 'mean', 'gaussian_prod', 'gaussian_igl']

rows = {}

for cell_type, file_nums in cell_types_files.items():

    mins = {curvature_type: float('inf') for curvature_type in curvature_types}
    maxs = {curvature_type: float('-inf') for curvature_type in curvature_types}

    for file_num in file_nums:
        print(cell_type, file_num)

        trbc = TRBC(file_num=file_num, data_dir=data_base_dir / cell_type, save_dir=outputs_dir)

        for curvature_type in curvature_types:
            values = trbc.curvatures[curvature_type]
            mins[curvature_type] = min(mins[curvature_type], values.min())
            maxs[curvature_type] = max(maxs[curvature_type], values.max())

    rows[cell_type] = {curvature_type: f'{mins[curvature_type]:.4g}, {maxs[curvature_type]:.4g}'
                       for curvature_type in curvature_types}

result = pd.DataFrame(rows).T
result.index.name = 'rbc_type'
result.to_csv(outputs_dir / 'rbc_curvature_ranges.csv')

print(result)