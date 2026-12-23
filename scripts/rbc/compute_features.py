'''
Script to take npz files associated to each rbc and convert them, within a curvature filtration and rbc class, to a csv of features for use in ML
'''

import os

from constants.data_file_information import RBCFiles
from constants.rbc.paths import RBC_DATA_DIR
from constants.specifications import TMPHSpecification, PresetFiltrationSpecifications, \
    PresetVectorizationSpecifications, PresetFeaturizationSpecifications, Routine
from tda.filtrations import TFiltration
from tda.mph import TMPH
from tda.vectorizations import TVectorize
from tda.featurizations import TFeaturize

from preprocess.bio_data import TRBC, TBioData
from pathlib import Path
from joblib import Parallel, delayed
from tqdm import tqdm
import pandas as pd


def single_compute(file_num, cell_type, data_dir, output_dir,
                   filtration_specification, mph_specification, vectorization_specification,
                   mph_routine, vectorization_routine):

    # No mesh is loaded (features come from the saved landscapes), so principal_radius,
    # which only enters the curvature computation, is not needed.
    trbc = TBioData(file_num, data_dir, output_dir, principal_radius=None, load_obj=False)
    t_filtration = TFiltration(t_bio_data=trbc, filtration_specification=filtration_specification, generate_filtration=False)
    t_mph = TMPH(t_filtration=t_filtration, mph_specification=mph_specification, routine=mph_routine)
    t_vectorize = TVectorize(t_mph=t_mph, vectorization_specification=vectorization_specification,
                             routine=vectorization_routine)
    featurization_specification = PresetFeaturizationSpecifications(vectorization_specification.vectorization_type).get()
    t_featurize = TFeaturize(t_vectorize, featurization_specification=featurization_specification,
                             routine=Routine(do_compute=True, do_save=False, do_load=False, do_plot=False))
    mph_features = t_featurize.computed

    return {**{'filenum': file_num,
               'cell_type': cell_type,
               'sde_value': float(cell_type.split('_')[0]) if cell_type.split('_')[0][0] in ['0', '1', '-'] else -float(
                   'inf')},
            **mph_features}


def parallel_compute(cell_types_files, data_base_dir, output_base_dir,
                     filtration_specification, mph_specification, vectorization_specification,
                     mph_routine, vectorization_routine, n_jobs=4, use_progress=True):

    all_pairs = [(cell_type, file_num)
                 for cell_type, file_nums in cell_types_files.items()
                 for file_num in file_nums]

    tasks = (delayed(single_compute)(
        file_num, cell_type,
        data_base_dir / cell_type,
        output_base_dir / cell_type / filtration_specification.name(),
        filtration_specification, mph_specification, vectorization_specification,
        mph_routine, vectorization_routine
    ) for cell_type, file_num in all_pairs)

    # threading is appropriate here — work is I/O-bound (loading npz files), so no GIL contention
    parallel = Parallel(n_jobs=n_jobs, backend='threading', return_as='generator')

    results = parallel(tasks)
    if use_progress:
        results = tqdm(results, total=len(all_pairs), desc='Files')

    return list(results)


if __name__ == '__main__':

    do_parallel = True
    njobs = 20

    base_dir = Path(__file__).resolve().parents[2]

    # data_base_dir = base_dir / 'data' / 'examples'
    # cell_types_files = RBCFiles(data_base_dir).sde_examples
    # output_base_dir = base_dir / 'outputs' / 'examples'
    # features_dir = base_dir / 'features' / 'examples'

    # data_base_dir = RBC_DATA_DIR
    # cell_types_files = RBCFiles(data_base_dir).other_examples
    # output_base_dir = base_dir / 'outputs' / 'other_examples'
    # features_dir = base_dir / 'features' / 'other_examples'

    data_base_dir = RBC_DATA_DIR
    cell_types_files = RBCFiles(data_base_dir).sde_training
    output_base_dir = data_base_dir.parent.parent.parent / 'rbc_mph_external' / 'outputs' / 'training'
    features_dir = base_dir / 'features' / 'sde_training'

    # data_base_dir = RBC_DATA_DIR
    # cell_types_files = RBCFiles(data_base_dir).other_training
    # output_base_dir = data_base_dir.parent.parent.parent / 'rbc_mph_external' / 'outputs' / 'other_training'
    # features_dir = base_dir / 'features' / 'other_training'

    mph_routine = Routine(do_compute=False, do_save=False, do_load=True, do_plot=False)
    vectorization_routine = Routine(do_compute=False, do_save=False, do_load=True, do_plot=False)

    for distance_filtration in ['euclidean', 'geodesic']:
        for curvature_type in ['k1', 'k2', 'mean', 'gaussian_prod']:
            for curvature_filtration in ['sublevel', 'superlevel']:

                filtration_specification = PresetFiltrationSpecifications(
                    distance_filtration=distance_filtration,
                    curvature_type=curvature_type,
                    curvature_filtration=curvature_filtration).get()
                print(filtration_specification.name())
                degrees = [0, 1, 2]
                if distance_filtration == 'geodesic':
                    mph_specification = TMPHSpecification(degrees=degrees, quantize=True, r_bin_size=.5, c_bin_size=.5, compute_targets='none')
                elif distance_filtration == 'euclidean':
                    mph_specification = TMPHSpecification(degrees=degrees, compute_targets='none')

                vectorization_specification = PresetVectorizationSpecifications('landscapes').get(curvature_type=curvature_type, distance_filtration=distance_filtration)

                if do_parallel:
                    all_features = parallel_compute(
                        cell_types_files=cell_types_files,
                        data_base_dir=data_base_dir,
                        output_base_dir=output_base_dir,
                        filtration_specification=filtration_specification,
                        mph_specification=mph_specification,
                        vectorization_specification=vectorization_specification,
                        mph_routine=mph_routine,
                        vectorization_routine=vectorization_routine,
                        n_jobs=njobs,
                        use_progress=True)
                else:
                    all_features = []
                    for cell_type in cell_types_files.keys():
                        for file_num in tqdm(cell_types_files[cell_type], desc=cell_type):
                            print(file_num)
                            features = single_compute(
                                file_num=file_num,
                                cell_type=cell_type,
                                data_dir=data_base_dir / cell_type,
                                output_dir=output_base_dir / cell_type / filtration_specification.name(),
                                filtration_specification=filtration_specification,
                                mph_specification=mph_specification,
                                vectorization_specification=vectorization_specification,
                                mph_routine=mph_routine,
                                vectorization_routine=vectorization_routine)
                            all_features.append(features)

                features_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(all_features).to_csv(features_dir / f'features_{filtration_specification.name()}.csv', index=False)
