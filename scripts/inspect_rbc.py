'''
Small script to plot RBC mesh, pointcloud, curvatures for visual inspection
'''
from constants.todo import LRtoImplement
from preprocess.bio_data import TRBC
from pathlib import Path
from constants.data_file_information import RBCFiles
from preprocess.bio_data import TRBC


base_dir = Path(__file__).absolute().parent.parent

data_base_dir = base_dir / 'data' / 'examples'
cell_types_files = RBCFiles(data_dir=data_base_dir).examples
save_dir = base_dir / 'data' / 'example'

for i, cell_type in enumerate(cell_types_files.keys()):


    for file_num in cell_types_files[cell_type]:
        print(i, file_num)

        trbc = TRBC(file_num=file_num, data_dir=data_base_dir / cell_type, save_dir=save_dir / cell_type)

        trbc.plot_mesh(save=True)
        trbc.plot_pointcloud(save=True)
        trbc.plot_all_curvatures(save=True)


if True:
    raise LRtoImplement(f'Here could go some code to plot the DSs and their curvature')


