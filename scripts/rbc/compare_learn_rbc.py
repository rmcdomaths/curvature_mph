'''
Load pre-computed ML results and produce a comparison table (results/<subdir>/predict/comparison.png).
Run learn_rbc.py first to generate the saved results.
'''
from constants.data_file_information import RBCFiles
from constants.functions import do_routine
from constants.specifications import Routine, PresetFiltrationSpecifications, TDAFeatureLists, \
    PresetVectorizationSpecifications
import pandas as pd
from pathlib import Path
import os
from ml.models import LearnRBCSpecification, KNNRepeatedSplitsRBCModel
from ml.evaluation import MLComparison
from constants.rbc.paths import RBC_DATA_DIR


base_dir = Path(__file__).resolve().parents[2]
features_dir = base_dir / 'features' / 'sde_training'
data_base_dir = RBC_DATA_DIR
excluded_filenums = [int(f) for filenums in RBCFiles(data_base_dir).exclude_from_training.values() for f in filenums]

# Filtrations compared - must match those learn_rbc.py trains on
distance_filtrations = ['euclidean', 'geodesic']
curvature_types = ['k1', 'mean']
curvature_filtrations = ['superlevel']

# Display names for the plot's rows
row_labels = {
    'KNN_log_z_clf': 'Nearest Neighbours',
}

sde_only = True
load_routine = Routine(do_compute=False, do_save=False, do_load=True, do_plot=False)


def compare(subdir, models, data_filter=None, merge_stomatocytes=False):
    '''
    Load every model's saved results under results/<subdir>/predict and plot one
    comparison table there. Models only need the same name/type as in learn_rbc.py, since
    results are loaded, not (re)computed. Feature specifications match learn_rbc.py:
    'integrals' over the filtrations above.
    '''
    learn_rbc_specifications = []

    for distance_filtration in distance_filtrations:
        for curvature_type in curvature_types:
            for curvature_filtration in curvature_filtrations:

                filtration_specification = PresetFiltrationSpecifications(
                    distance_filtration=distance_filtration,
                    curvature_type=curvature_type,
                    curvature_filtration=curvature_filtration).get()

                vectorization_specification = PresetVectorizationSpecifications('landscapes').get(
                    curvature_type=curvature_type, distance_filtration=distance_filtration)

                learn_rbc_specifications.append(LearnRBCSpecification(
                    sde_only=sde_only,
                    name='integrals',
                    computation_name=filtration_specification.name(),
                    feature_list=TDAFeatureLists(filtration_specification, vectorization_specification).get['classifier_integrals'],
                    data=pd.read_csv(features_dir / f'features_{filtration_specification.name()}.csv'),
                    merge_stomatocytes=merge_stomatocytes,
                    data_filter=data_filter,
                    excluded_filenums=excluded_filenums,
                ))

    results_base_dir = base_dir / 'results' / subdir / 'predict'

    performance = {model.name: {} for model in models}

    for learn_rbc_specification in learn_rbc_specifications:
        for model in models:
            results_dir = results_base_dir / model.name / learn_rbc_specification.computation_name

            try:
                model.learn_rbc_specification = learn_rbc_specification
                model.results_dir = results_dir
                do_routine(model, load_routine)
                cv_stats = model.get_cv_stats()
            except Exception as e:
                print(f'Failed to load {model.name} / {learn_rbc_specification.computation_name} / {learn_rbc_specification.name}: {e}')
                cv_stats = (None, None)

            performance[model.name].setdefault(learn_rbc_specification.computation_name, {})[learn_rbc_specification.name] = cv_stats

    os.makedirs(results_base_dir, exist_ok=True)
    ml_comparison = MLComparison(performance=performance, results_dir=results_base_dir, row_labels=row_labels,
                                 title='Mean test accuracy over 200 stratified 70:30 train/test splits',
                                 distance_filtrations=distance_filtrations, curvature_types=curvature_types,
                                 curvature_filtrations=curvature_filtrations)
    ml_comparison.plot()


compare('merge_stomatocytes', merge_stomatocytes=True, models=[KNNRepeatedSplitsRBCModel(name='KNN_log_z_clf')])
