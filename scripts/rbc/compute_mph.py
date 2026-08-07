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


def single_compute(file_num, data_dir, save_dir,
                   filtration_specification, mph_specification, vectorization_specifications,
                   mph_routine, vectorization_routine):
    """
    Takes a RBC and computes ph and mph with the specified filtrations and landscape parameters
    """

    trbc = TRBC(file_num, data_dir, save_dir)

    # Compute MPH
    try:
        print(f'Running {file_num}')
        t_filtration = TFiltration(t_bio_data=trbc, filtration_specification=filtration_specification)
        t_mph = TMPH(t_filtration=t_filtration, mph_specification=mph_specification, routine=mph_routine)
        for vectorization_specification in vectorization_specifications:
            t_vectorize = TVectorize(t_mph=t_mph, vectorization_specification=vectorization_specification, routine=vectorization_routine)
        mph_output_msg = 'complete'
        mph_output_tb = 'none'

    except Exception as e:
        tb = traceback.format_exc()
        mph_output_msg = str(e)
        mph_output_tb = tb
        mph_results = {'filenum': trbc.file_num, 'status_mph': 'error', 'error_mph': str(e), 'traceback_mph': tb}

    output_details = {'filenum': trbc.file_num, 'mph_msg': mph_output_msg, 'mph_tb': mph_output_tb}

    return output_details

def parallel_compute(file_nums, data_dir, save_dir, filtration_specification, mph_specification, vectorization_specifications, mph_routine, vectorization_routine, n_jobs=2, use_progress=True):

    tasks = (delayed(single_compute)(
        file_num, data_dir, save_dir,
        filtration_specification, mph_specification, vectorization_specifications,
        mph_routine, vectorization_routine
    ) for file_num in file_nums)

    # loky uses separate processes, bypassing the GIL for CPU-bound work
    parallel = Parallel(n_jobs=n_jobs, backend='loky', return_as='generator')

    results = parallel(tasks)
    if use_progress:
        results = tqdm(results, total=len(file_nums), desc='Begin')

    return list(results)



if __name__ == "__main__":

    data_type = 'RBC'
    do_parallel = True
    njobs=2
    base_dir = Path(__file__).resolve().parents[2]

    # data_base_dir = base_dir / 'data' / 'examples'
    # cell_types_files = RBCFiles(data_base_dir).examples
    # output_base_dir = base_dir / 'outputs' / 'examples'

    # data_base_dir = Path('/mi/share/scratch/mcdonald/cytoShapeNet-master_v1.0/data/training')
    # cell_types_files = RBCFiles(data_base_dir).other_examples
    # output_base_dir = base_dir / 'outputs' / 'other_examples'

    data_base_dir = Path('/mi/share/scratch/mcdonald/cytoShapeNet-master_v1.0/data/training')
    cell_types_files = RBCFiles(data_base_dir).training
    output_base_dir = data_base_dir.parent.parent.parent / 'rbc_mph_external' / 'outputs' / 'training'

    mph_routine = Routine(do_compute=False, do_save=False, do_load=False, do_plot=False)
    vectorization_routine = Routine(do_compute=False, do_save=False, do_load=True, do_plot=True)


    for distance_filtration in ['euclidean', 'geodesic']:

        for ct, curvature_type in enumerate(['k1', 'k2', 'mean', 'gaussian_prod']):

            for curvature_filtration in ['sublevel', 'superlevel']:

                print(f'Running: {curvature_type} {curvature_filtration}')

                filtration_specification = PresetFiltrationSpecifications(
                    distance_filtration=distance_filtration,
                    curvature_type=curvature_type,
                    curvature_filtration=curvature_filtration).get(data_type=data_type)

                degrees = [0, 1, 2]

                if distance_filtration == 'geodesic':
                    mph_specification = TMPHSpecification(degrees=degrees, quantize=True, r_bin_size=.5, c_bin_size=.5)
                elif distance_filtration == 'euclidean':
                    mph_specification = TMPHSpecification(degrees=degrees)

                vectorization_specifications = [PresetVectorizationSpecifications('landscapes').get(curvature_type=curvature_type, distance_filtration=distance_filtration, data_type=data_type),
                                                PresetVectorizationSpecifications('hilbert_matrix').get(curvature_type=curvature_type, distance_filtration=distance_filtration, data_type=data_type)]

                for i, cell_type in enumerate(cell_types_files.keys()):
                    print(f"Starting cell type: {cell_type}")

                    output_dir = output_base_dir / cell_type / filtration_specification.name()
                    os.makedirs(output_dir, exist_ok=True)

                    data_dir = data_base_dir / cell_type

                    if do_parallel:
                        all_output_details = parallel_compute(
                                            file_nums=cell_types_files[cell_type],
                                            data_dir=data_dir,
                                            save_dir=output_dir,
                                            filtration_specification=filtration_specification,
                                            mph_specification=mph_specification,
                                            vectorization_specifications=vectorization_specifications,
                                            mph_routine=mph_routine,
                                            vectorization_routine=vectorization_routine,
                                            n_jobs=njobs,
                                            use_progress=True)

                        pd.DataFrame(all_output_details).to_csv(output_dir / 'output_details.csv')

                    else:
                        all_output_details = []
                        for file_num in cell_types_files[cell_type]:
                            print(file_num)
                            output_details = single_compute(file_num=file_num,
                                                            data_dir=data_dir,
                                                            save_dir=output_dir,
                                                            filtration_specification=filtration_specification,
                                                            mph_specification=mph_specification,
                                                            vectorization_specifications=vectorization_specifications,
                                                            mph_routine=mph_routine,
                                                            vectorization_routine=vectorization_routine)
                            all_output_details.append(output_details)

                        pd.DataFrame(all_output_details).to_csv(output_dir / 'output_details.csv')
