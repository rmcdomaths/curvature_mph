'''
Script which computes mph landscapes with optional curvature filtrations and optional parallelisation
'''

import os

from tda.vectorizations import TVectorize

os.environ['TMPDIR'] = '/scratch/mcdonald/tmp_mph'
from preprocess.bio_data import TRBC
from tda import mph
import traceback
from pathlib import Path
from joblib import Parallel, delayed
import pandas as pd
from tqdm import tqdm
from constants.data_file_information import RBCFiles
from constants.specifications import TMPHSpecification, PresetFiltrationSpecifications, \
    Routine, PresetVectorizationSpecifications
from tda.mph import TMPH
from tda.filtrations import TFiltration


def single_compute(file_name, data_dir, save_dir,
                   filtration_specification, mph_specification, vectorization_specification,
                   mph_routine, vectorization_routine):
    """
    Takes a RBC and computes ph and mph with the specified filtrations and landscape parameters
    """

    trbc = TRBC(file_name, data_dir, save_dir)

    # Compute MPH
    if True:
        t_filtration = TFiltration(t_bio_data=trbc, filtration_specification=filtration_specification)
        t_mph = TMPH(t_filtration=t_filtration, mph_specification=mph_specification, routine=mph_routine)
        t_vectorize = TVectorize(t_mph=t_mph, vectorization_specification=vectorization_specification, routine=vectorization_routine)
        mph_output_msg = 'complete'
        mph_output_tb = 'none'




    # except Exception as e:
    #     tb = traceback.format_exc()
    #     mph_output_msg = str(e)
    #     mph_output_tb = tb
    #     mph_results = {'filenum': trbc.file_num, 'status_mph': 'error', 'error_mph': str(e), 'traceback_mph': tb}

    output_details = {'filenum': trbc.file_num, 'mph_msg': mph_output_msg, 'mph_tb': mph_output_tb}

    return output_details

def parallel_compute(file_names, data_dir, save_dir, filtration_specification, mph_specification, vectorization_specification, mph_routine, vectorization_routine, n_jobs=2, use_progress=True):

    # Prepare parallel processing
    parallel = Parallel(n_jobs=n_jobs, backend='threading', verbose=0)

    # If you want a progress bar, compute in batches and use tqdm
    if use_progress:
        all_output_details = []
        # Iterate in small batches so tqdm shows progress (joblib doesn't integrate directly)
        batch_size = 64  # tune this value for your workload
        for i in tqdm(range(0, len(file_names), batch_size), desc='Begin'):
            batch = file_names[i:i + batch_size]
            batch_results = parallel(delayed(single_compute)(
                file_name, data_dir, save_dir,
                 filtration_specification, mph_specification, vectorization_specification,
                 mph_routine, vectorization_routine
            ) for file_name in batch)
            all_output_details.extend(batch_results)
    else:
        all_output_details = parallel(delayed(single_compute)(
            file_name, data_dir, save_dir,
            filtration_specification, mph_specification, vectorization_specification,
            mph_routine, vectorization_routine
        ) for file_name in file_names)


    return all_output_details



if __name__ == "__main__":

    do_parallel = False
    base_dir = Path(__file__).absolute().parent.parent

    # data_base_dir = Path('/mi/share/scratch/mcdonald/cytoShapeNet-master_v1.0/data/training')
    data_base_dir = base_dir / 'data' / 'examples'
    cell_types_files = RBCFiles(data_base_dir).examples
    output_base_dir = base_dir / 'outputs' / 'examples'
    mph_routine = Routine(do_compute=False, do_save=False, do_load=True, do_plot=False)
    vectorization_routine = Routine(do_compute=True, do_save=True, do_load=True, do_plot=True)
    for distance_filtration in ['euclidean']: # and geodesic
        for curvature_type in ['k1', 'k2', 'mean']:
                for curvature_filtration in ['sublevel', 'superlevel']:
                    print(f'Running: {curvature_type} {curvature_filtration}')
                    preset_filtration_specifications = PresetFiltrationSpecifications(
                        distance_filtration=distance_filtration,
                        curvature_type=curvature_type,
                        curvature_filtration=curvature_filtration)
                    filtration_specification = preset_filtration_specifications.get()
                    mph_specification = TMPHSpecification(degrees=[0, 1, 2], compute_targets="bimod")
                    vectorization_specification = PresetVectorizationSpecifications('landscapes').get(
                        curvature_type=curvature_type,
                        distance_filtration=distance_filtration,
                        curvature_scaling=filtration_specification.scale_curvature,
                    )

                    for i, cell_type in enumerate(cell_types_files.keys()):
                        print(f"Starting cell type: {cell_type}")

                        output_dir = output_base_dir / cell_type / filtration_specification.name()
                        os.makedirs(output_dir, exist_ok=True)

                        data_dir = data_base_dir / cell_type

                        if do_parallel:
                            all_output_details = parallel_compute(
                                                file_names=cell_types_files[cell_type],
                                                data_dir=data_dir,
                                                save_dir=output_dir,
                                                filtration_specification=filtration_specification,
                                                mph_specification=mph_specification,
                                                vectorization_specification=vectorization_specification,
                                                mph_routine=mph_routine,
                                                vectorization_routine=vectorization_routine,
                                                n_jobs=2,
                                                use_progress=True)

                            pd.DataFrame(all_output_details).to_csv(output_dir / 'output_details.csv')

                        else:
                            all_output_details = []
                            for file_name in cell_types_files[cell_type]:
                                output_details = single_compute(file_name=file_name,
                                                                data_dir=data_dir,
                                                                save_dir=output_dir,
                                                                filtration_specification=filtration_specification,
                                                                mph_specification=mph_specification,
                                                                vectorization_specification=vectorization_specification,
                                                                mph_routine=mph_routine,
                                                                vectorization_routine=vectorization_routine)
                                all_output_details.append(output_details)

                            pd.DataFrame(all_output_details).to_csv(output_dir / 'output_details.csv')


