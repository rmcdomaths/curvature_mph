from constants.data_file_information import RBCFiles
from constants.functions import do_routine
from constants.specifications import Routine, PresetFiltrationSpecifications, TDAFeatureLists, \
    PresetVectorizationSpecifications, SpHarmonicsFeatureLists
import pandas as pd
from pathlib import Path
import os
from ml.models import LearnRBCSpecification, KNNRepeatedSplitsRBCModel
from constants.rbc.paths import RBC_DATA_DIR

# Set up the directories
base_dir = Path(__file__).resolve().parents[2]
data_base_dir = RBC_DATA_DIR
rbc_files = RBCFiles(data_base_dir)
cell_types_files = rbc_files.sde_training
excluded_filenums = [int(f) for filenums in rbc_files.exclude_from_training.values() for f in filenums]
output_base_dir = data_base_dir.parent.parent.parent / 'rbc_mph_external' / 'outputs' / 'training'
features_dir = base_dir / 'features' / 'sde_training'
other_features_dir = base_dir / 'features' / 'other_training'
n_parallel = 20

# k-NN on the four classifier integrals: log(1 + x) then standardisation, with the number
# of neighbours, weighting and distance chosen by 5-fold CV within the training cells,
# over 200 stratified 70:30 train/test splits (see KNNRepeatedSplitsRBCModel).
models = [
    KNNRepeatedSplitsRBCModel(name='KNN_log_z_clf', n_splits=200, n_cv_folds=5, n_parallel=n_parallel),
]

# Only train on the SDE-labelled subset of the data
sde_only = True


def subdir_for(learn_rbc_specification):
    if learn_rbc_specification.data_filter == 'stomatocytes_only':
        return 'stomatocytes_only'
    if learn_rbc_specification.data_filter in ('other_only', 'discs_only', 'spikes_only', 'echinocytes_only'):
        suffix = '_merge_stomatocytes' if learn_rbc_specification.merge_stomatocytes else ''
        return learn_rbc_specification.data_filter + suffix
    if learn_rbc_specification.merge_stomatocytes:
        return 'merge_stomatocytes'
    return 'sde_only' if learn_rbc_specification.sde_only else 'all_rbc'


# Build the per-filtration TDA feature specifications. Stomatocytes I and II
# (-0.67/-0.33) are always merged into one class.
learn_rbc_specifications = []

for data_filter, merge_stomatocytes in [
    (None, True),   # merge_stomatocytes
    # ('stomatocytes_only', False),  # stomatocytes I/II only
    # ('other_only', False),  # the 4 non-cluster 'other' cell types
    # ('discs_only', False),   # stomatocytes I/II separate
    # ('discs_only', True),    # stomatocytes I/II merged
    # ('spikes_only', False),  # discocytes and echinocytes I/II/III
    # ('echinocytes_only', False),  # echinocytes I/II/III, no discocytes
]:
    # other_only's integral features live under other_training (a separate
    # compute_features.py run over the 'other' cell types), not training - see
    # other_features_dir above. Doesn't apply to sp_harmonics below - that one file
    # already covers every cell type.
    this_features_dir = other_features_dir if data_filter == 'other_only' else features_dir

    for distance_filtration in ['euclidean', 'geodesic']:
        for curvature_type in ['k1', 'mean']:  # ['k1', 'k2', 'mean', 'gaussian_prod']
            for curvature_filtration in ['superlevel']:  # ['sublevel', 'superlevel']

                filtration_specification = PresetFiltrationSpecifications(
                    distance_filtration=distance_filtration,
                    curvature_type=curvature_type,
                    curvature_filtration=curvature_filtration).get()

                vectorization_specification = PresetVectorizationSpecifications('landscapes').get(
                    curvature_type=curvature_type, distance_filtration=distance_filtration)

                computation_name = filtration_specification.name()

                learn_rbc_specifications.append(LearnRBCSpecification(
                    sde_only=sde_only,
                    name='integrals',
                    computation_name=computation_name,
                    feature_list=TDAFeatureLists(filtration_specification, vectorization_specification).get['classifier_integrals'],
                    data=pd.read_csv(this_features_dir / f'features_{computation_name}.csv'),
                    merge_stomatocytes=merge_stomatocytes,
                    data_filter=data_filter,
                    excluded_filenums=excluded_filenums,
                ))

    # features_sp_harmonics.csv already covers every cell type (all 7 sde + all 5
    # other) in one file under features_dir - always read it from there, regardless
    # of data_filter, rather than switching to other_features_dir like the integrals
    # block above.
    # learn_rbc_specifications.append(LearnRBCSpecification(
    #     sde_only=sde_only,
    #     name='sp_harmonics',
    #     computation_name='sp_harmonics',
    #     feature_list=SpHarmonicsFeatureLists().get['sp_harmonics'],
    #     data=pd.read_csv(features_dir / 'features_sp_harmonics.csv'),
    #     merge_stomatocytes=merge_stomatocytes,
    #     data_filter=data_filter,
    #     excluded_filenums=excluded_filenums,
    # ))


# Train KNN on every feature specification, driven via do_routine
performance = {}

for learn_rbc_specification in learn_rbc_specifications:

    print(learn_rbc_specification.computation_name)

    routine = Routine(do_compute=True, do_save=True, do_load=False, do_plot=True)
    subdir = subdir_for(learn_rbc_specification)
    is_mph = learn_rbc_specification.name != 'sp_harmonics'

    for model in models:

        print(f'Training {model.name}: {learn_rbc_specification.computation_name}')

        results_dir = base_dir / 'results' / subdir / 'predict' / model.name / learn_rbc_specification.computation_name
        os.makedirs(results_dir, exist_ok=True)

        model.set_scaling(is_mph)

        model.learn_rbc_specification = learn_rbc_specification
        model.results_dir = results_dir
        do_routine(model, routine)

        performance.setdefault(subdir, {}).setdefault(model.name, {}).setdefault(learn_rbc_specification.computation_name, {})[learn_rbc_specification.name] = model.get_score()
        print(performance)