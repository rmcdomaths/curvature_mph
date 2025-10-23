from pathlib import Path
import os
from TRBC import TRBC
from compute import MPHCompute, PHCompute
from constants import RBCData, MPHLandscapeSpecification, PHSpecification, Routine
import pandas as pd
from pathlib import Path
import traceback


base_dir = Path(__file__).absolute().parent.parent
# data_dir = base_dir / 'data'
# save_dir = base_dir / 'results' / 'example'
# cell_types_files = {
#         "0.00_discocyte": [136, 137],
#         "-0.33_stomatocyte_I": [0, 1],
#         "-0.67_stomatocyte_II": [30, 31],
#         "-1.00_spherocyte": [43, 44],
#         "0.33_echinocyte_I": [312, 313],
#         "0.67_echinocyte_II": [359, 360],
#         "1.00_echinocyte_III": [436, 437],
# }

data_dir = Path('/mi/share/scratch/mcdonald/cytoShapeNet-master_v1.0/data/training')
cell_types_files = {cell_type: sorted([int(file_name[3:6]) for file_name in os.listdir(data_dir / cell_type) if file_name[-4:] == '.obj']) for cell_type in os.listdir(data_dir)}
save_dir = base_dir / 'results' / 'training'

for i, cell_type in enumerate(cell_types_files.keys()):

    os.makedirs(save_dir / cell_type, exist_ok=True)

    cell_type_features = []

    for n in cell_types_files[cell_type]:

        # Load rbc
        file_num = f'{n:06d}'
        trbc = TRBC(file_num=file_num, file_dir=data_dir / cell_type, save_dir=save_dir / cell_type)

        # Compute PH
        ph_routine = Routine(do_compute=True, do_save=True, do_load=False, do_plot=True)

        try:
            ph_specification = PHSpecification(min_persistence=1)
            ph_features = PHCompute(trbc=trbc, routine=ph_routine, specification=ph_specification).vectorize()

        except Exception as e:

            # return an error marker so the main process can inspect or retry
            tb = traceback.format_exc()
            mph_features = {'filenum': f'{n:06d}', 'status': 'error', 'error': str(e), 'traceback': tb}

        # Compute MPH
        mph_routine = Routine(do_compute=True, do_save=True, do_load=False, do_plot=True)
        try:
            mph_specification = MPHLandscapeSpecification(
                curvature_type="k1",
                degrees=[0, 1, 2],
                max_level=5,
                xlim=(0, 40),
                ylim=(-100, 50,),
                scale_color=300,
                filtration_type="sublevel",
                resolution=(100, 100)
                )

            mph_features = MPHCompute(trbc=trbc, routine=mph_routine, specification=mph_specification).vectorize()

        except Exception as e:

            # return an error marker so the main process can inspect or retry
            tb = traceback.format_exc()
            mph_features = {'filenum': f'{n:06d}', 'status': 'error', 'error': str(e), 'traceback': tb}

        features = {**ph_features, **mph_features}

        features['filenum'] = file_num

        cell_type_features.append(features)

    pd.DataFrame(cell_type_features).to_csv(save_dir / cell_type / 'features.csv', index=False)




