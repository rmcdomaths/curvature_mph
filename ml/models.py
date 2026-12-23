from sklearn.base import is_classifier

from constants.functions import do_routine
from constants.specifications import Routine
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold
from pathlib import Path
import pandas as pd
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


class LearnRBCSpecification(object):

    '''
    Class create the data for an ML problem
    '''

    _STOMATOCYTE_TYPES = frozenset({'-0.67_stomatocyte_II', '-0.33_stomatocyte_I'})
    _MERGED_STOMATOCYTE = '-0.50_stomatocyte'
    _STOMATOCYTE_SDE_VALUES = frozenset({-0.67, -0.33})
    _MERGED_STOMATOCYTE_SDE = -0.5

    def __init__(self,
                 sde_only,
                 feature_list,
                 name,
                 computation_name,
                 data,
                 train_test_split=.3,
                 random_state=42,
                 stratify_train_test=True,
                 merge_stomatocytes=False,
                 data_filter=None,
                 excluded_filenums=None,
                 ):

        self.sde_only = sde_only
        self.feature_list = feature_list
        self.name = name
        self.computation_name = computation_name
        self.data = data[~data['filenum'].isin(excluded_filenums)] if excluded_filenums else data
        self.train_test_split = train_test_split
        self.random_state = random_state
        self.stratify_train_test = stratify_train_test
        self.merge_stomatocytes = merge_stomatocytes
        self.data_filter = data_filter

    def get_train_test_data(self, is_classification, data_filter=None, y_feature=None, merge_stomatocytes=None,
                            random_state=None):
        '''random_state picks the train/test split; None uses self.random_state.'''

        # Assemble training data
        if data_filter is None:
            data_filter = self.data_filter if self.data_filter is not None else self.sde_only
        if data_filter is True:
            data_filter = 'sde_only'
        elif data_filter is False:
            data_filter = 'all_rbc'

        if data_filter == 'all_rbc':
            used_data = self.data.copy()
        elif data_filter == 'echinocytes_only':
            # echinocytes I/II/III only - no discocytes (see 'spikes_only' for those included)
            used_data = self.data[self.data['sde_value'] > 0].copy()
        elif data_filter == 'stomatocytes_only':
            used_data = self.data[self.data['sde_value'].isin(self._STOMATOCYTE_SDE_VALUES)].copy()
        elif data_filter == 'discs_only':
            # spherocytes, stomatocytes I/II, discocytes - lower bound keeps out the 'other'
            # cell types, whose sde_value is -inf
            used_data = self.data[(self.data['sde_value'] >= -1) & (self.data['sde_value'] <= 0)].copy()
        elif data_filter == 'spikes_only':
            # discocytes and echinocytes I/II/III
            used_data = self.data[self.data['sde_value'] >= 0].copy()
        elif data_filter == 'other_only':
            from constants.values import CellTypeColors
            other_types = [ct for ct in CellTypeColors.other_cell_types if ct != 'A_cell_clusters']
            used_data = self.data[self.data['cell_type'].isin(other_types)].copy()
        else:  # 'sde_only'
            used_data = self.data[self.data['sde_value'] > -np.inf].copy()

        if y_feature is None:
            # Regressors always need the numeric sde_value target, even when data_filter
            # narrows to a subset (e.g. 'stomatocytes_only') that classifiers target via
            # the string cell_type column - RandomForestRegressor.fit() can't fit strings.
            y_feature = 'cell_type' if (is_classification and data_filter != 'sde_only') else 'sde_value'

        non_features = ['filenum', 'rbc_label', 'rbc_type', 'sde_value']
        x_features = [f for f in used_data.columns if
                      f in self.feature_list
                      and f not in non_features]

        X = used_data[x_features]
        y = used_data[y_feature]

        if merge_stomatocytes is None:
            merge_stomatocytes = self.merge_stomatocytes

        if merge_stomatocytes:
            if y_feature == 'cell_type':
                y = y.replace({ct: self._MERGED_STOMATOCYTE for ct in self._STOMATOCYTE_TYPES})
            elif y_feature == 'sde_value':
                y = y.replace({sde: self._MERGED_STOMATOCYTE_SDE for sde in self._STOMATOCYTE_SDE_VALUES})

        if is_classification:
            y = y.astype(str)

        stratify = y if (self.stratify_train_test and is_classification) else None
        random_state = self.random_state if random_state is None else random_state
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=self.train_test_split, random_state=random_state, stratify=stratify)

        return X_train, X_test, y_train, y_test


class LearnRBCModel(object):

    '''
    Base class for RBC models. compute/save/load/plot/get_score below are the default
    implementation for "fit one model, score it" - used as-is by models that fit a single
    estimator, driven by constants.functions.do_routine once learn_rbc_specification/results_dir are
    set on the instance. KNNRepeatedSplitsRBCModel produces the same LearnRBCResult shape
    (predictions + parameters + score) over its repeated train/test splits, so save/load/plot
    still work through the base implementations; it only adds a per-split table to save().
    '''

    def __init__(self, name, random_state, is_classification, load_ml_parameters=False, ml_parameters=None, cv_ml_parameters=None, n_parallel=1, sde_loss=None):
        self.name = name
        self.random_state = random_state
        self.is_classification = is_classification
        self.load_ml_parameters = load_ml_parameters
        self.ml_parameters = ml_parameters
        self.cv_ml_parameters = cv_ml_parameters
        if self.ml_parameters is not None and self.cv_ml_parameters is not None:
            raise ValueError('You shouldnt specify ml_parameters and cv_ml_parameters to search for them')
        if self.cv_ml_parameters is not None:
            self.do_cross_validation = True
        else:
            self.do_cross_validation = False
        self.n_parallel = n_parallel
        self.sde_loss = sde_loss if (not is_classification and sde_loss is not None) else None

    def get_ml_model(self, ml_parameters):
        pass

    def compute_cross_validation(self, X_train, y_train):
        pass

    def set_ml_parameters(self, ml_parameters):
        self.ml_parameters = ml_parameters

    def set_scaling(self, active):
        '''No-op by default; models that scale their features override this.'''
        pass

    def compute(self):

        X_train, X_test, y_train, y_test = self.learn_rbc_specification.get_train_test_data(self.is_classification)

        resolved = LearnRBC(self, self.learn_rbc_specification, self.results_dir, X_train, y_train)
        ml_model, ml_parameters = resolved.ml_model, resolved.ml_parameters

        score = ml_model.score(X_test, y_test)

        data = self.learn_rbc_specification.data

        train_preds = ml_model.predict(X_train)
        test_preds = ml_model.predict(X_test)

        df_train_results = pd.DataFrame({
            'filenum': data.loc[X_train.index, 'filenum'],
            'test_train': 'train',
            'true_label': y_train,
            'predicted_label': train_preds
        })

        df_test_results = pd.DataFrame({
            'filenum': data.loc[X_test.index, 'filenum'],
            'test_train': 'test',
            'true_label': y_test,
            'predicted_label': test_preds
        })

        parameters = dict(ml_parameters)
        if hasattr(self, 'cv_mean_score'):
            parameters['cv_mean_score'] = self.cv_mean_score
            parameters['cv_std_score'] = self.cv_std_score

        computed = LearnRBCResult(name=self.name,
                             parameters=parameters,
                             score=score,
                             predictions=pd.concat([df_train_results, df_test_results], ignore_index=True).sort_values('filenum'))

        self.computed = computed

        return computed

    def save(self, computed):

        saved_parameters = {**computed.parameters, **{'score': computed.score}}
        computed.predictions.to_csv(self.results_dir / f'{self.learn_rbc_specification.name}_{self.name}_predictions.csv', index=False)
        pd.DataFrame(list(saved_parameters.items()), columns=['parameter', 'value']).to_csv(
            self.results_dir / f'{self.learn_rbc_specification.name}_{self.name}_parameters.csv', index=False)

    def load(self):

        parameters_df = pd.read_csv(self.results_dir / f'{self.learn_rbc_specification.name}_{self.name}_parameters.csv')
        parameters = {k: (None if pd.isna(v) else v) for k, v in zip(parameters_df['parameter'], parameters_df['value'])}

        score = parameters.pop('score')

        computed = LearnRBCResult(name=self.name,
                                 parameters=parameters,
                                 score=score,
                                 predictions=pd.read_csv(self.results_dir / f'{self.learn_rbc_specification.name}_{self.name}_predictions.csv', dtype={'true_label': 'object', 'predicted_label': 'object'}),
                                 )

        self.computed = computed

        return computed

    def plot(self, computed):

        predictions = computed.predictions
        if predictions.empty:
            return
        labels = np.sort(predictions['true_label'].unique())

        def sort_numbers_then_letters(labels):
            def sort_key(x):
                x_str = str(x)

                # Try converting to float → numeric labels
                try:
                    return (0, float(x_str))  # 0 = numbers group
                except ValueError:
                    return (1, x_str)  # 1 = letters group

            return sorted(labels, key=sort_key)

        test_mask = predictions['test_train'] == 'test'
        cm_display = ConfusionMatrixDisplay.from_predictions(
            predictions.loc[test_mask, 'true_label'].astype(str),
            predictions.loc[test_mask, 'predicted_label'].astype(str),
            labels=[str(l) for l in sort_numbers_then_letters(labels)]
        )
        fig, ax = plt.subplots()
        cm_display.plot(ax=ax, xticks_rotation='vertical')
        fig.savefig(self.results_dir / f'{self.learn_rbc_specification.name}_{self.name}_confusion', bbox_inches='tight')
        plt.close(fig)

    def get_score(self):
        return self.computed.score

    def get_cv_stats(self):
        '''
        (mean, std) of the cross-validated score used to select this model's (hyper)
        parameters, or (None, None) if not recorded. They are read from whichever of the
        parameter pairs cv_mean_accuracy/cv_std_accuracy or cv_mean_score/cv_std_score a
        model saved. KNNRepeatedSplitsRBCModel saves the mean/std of its test accuracy over
        repeated train/test splits as mean_test_accuracy/std_test_accuracy.
        '''
        parameters = self.computed.parameters
        for mean_key, std_key in [('cv_mean_accuracy', 'cv_std_accuracy'), ('cv_mean_score', 'cv_std_score'),
                                  ('mean_test_accuracy', 'std_test_accuracy')]:
            if mean_key in parameters:
                mean, std = parameters[mean_key], parameters[std_key]
                return (None if mean is None else float(mean)), (None if std is None else float(std))
        return None, None


class LearnRBC(object):
    '''
    Resolves the fitted ml_model + its hyperparameters for one LearnRBCModel: either
    load previously-saved hyperparameters, run cross-validation to search for them, or
    fit directly with the given fixed ml_parameters. This is the only decision shared by
    every LearnRBCModel that fits a single estimator; it knows
    nothing about predictions, scoring, saving, or plotting - that's each model's own job.
    '''

    def __init__(self, ml_rbc_model: LearnRBCModel, learn_rbc_specification: LearnRBCSpecification, results_dir, X_train, y_train):

        if ml_rbc_model.ml_parameters is None and ml_rbc_model.cv_ml_parameters is None and not ml_rbc_model.load_ml_parameters:
            raise ValueError('You have provided no ml_parameters or cv_ml_parameters or told me to load parameters - cannot compute')

        if ml_rbc_model.load_ml_parameters:
            parameters_df = pd.read_csv(
                results_dir / f'{learn_rbc_specification.name}_{ml_rbc_model.name}_parameters.csv')
            parameters = {k: (None if pd.isna(v) else v) for k, v in
                          zip(parameters_df['parameter'], parameters_df['value'])}
            for param, value in parameters.items():
                if param in ['min_samples_leaf', 'min_samples_split', 'n_estimators', 'max_depth']:
                    parameters[param] = int(value) if value is not None else None
            parameters.pop('score', None)
            parameters.pop('cv_mean_score', None)
            parameters.pop('cv_std_score', None)
            ml_rbc_model.set_ml_parameters(parameters)

        if ml_rbc_model.do_cross_validation:
            self.ml_model, self.ml_parameters = ml_rbc_model.compute_cross_validation(X_train, y_train)
        else:
            self.ml_model = ml_rbc_model.get_ml_model(ml_parameters=ml_rbc_model.ml_parameters)
            self.ml_model.fit(X_train, y_train)
            self.ml_parameters = ml_rbc_model.ml_parameters


class LearnRBCResult(object):

    def __init__(self, name, score, predictions, parameters):

        self.name = name
        self.score = score
        self.predictions = predictions
        self.parameters = parameters


def _knn_repeated_split_worker(X_train, X_test, y_train, y_test, grid, n_cv_folds, seed):
    from sklearn.metrics import accuracy_score, balanced_accuracy_score
    from sklearn.model_selection import GridSearchCV
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler
    from threadpoolctl import threadpool_limits

    # The scaling sits inside the pipeline, so in every CV fold and in the final fit its
    # mean/std come from the cells being trained on only.
    pipeline = Pipeline([('log', FunctionTransformer(np.log1p)), ('standardize', StandardScaler()),
                         ('knn', KNeighborsClassifier())])
    cv = StratifiedKFold(n_splits=n_cv_folds, shuffle=True, random_state=seed)
    with threadpool_limits(limits=1):  # tiny models: one BLAS thread per worker process
        search = GridSearchCV(pipeline, grid, cv=cv, scoring='accuracy').fit(X_train, y_train)
    test_preds = search.predict(X_test)
    return (accuracy_score(y_test, test_preds), balanced_accuracy_score(y_test, test_preds),
            search.best_params_, test_preds)


class KNNRepeatedSplitsRBCModel(LearnRBCModel):
    '''
    k-NN classification of cell type from every feature in learn_rbc_specification.feature_list
    (e.g. TDAFeatureLists(...).get['classifier_integrals']), repeated over n_splits
    stratified train/test splits (seeds random_state, random_state + 1, ...; test fraction
    learn_rbc_specification.train_test_split).

    On each split, features are scaled by log(1 + x) and then standardised (mean and std
    from the training cells only), and the number of neighbours, uniform or
    inverse-distance weighting, and Manhattan or Euclidean distance are chosen by
    stratified n_cv_folds-fold cross-validation within the training cells. The chosen
    model is scored once on the test cells.

    score is the mean test accuracy over the splits; parameters also hold its std, the mean
    balanced accuracy and the most often chosen number of neighbours. predictions holds the
    test predictions of every split (column 'split'), so the confusion matrix pools all
    splits. save() also writes one row per split to splits.csv.
    '''

    _DEFAULT_K_VALUES = (1, 3, 5, 7, 9, 11, 15, 21)

    def __init__(self, name, n_splits=200, n_cv_folds=5, k_values=None, random_state=0, n_parallel=1):
        super().__init__(name=name, random_state=random_state, is_classification=True, n_parallel=n_parallel)
        self.n_splits = n_splits
        self.n_cv_folds = n_cv_folds
        self.k_values = list(k_values if k_values is not None else self._DEFAULT_K_VALUES)

    def compute(self):
        from collections import Counter
        from joblib import Parallel, delayed

        spec = self.learn_rbc_specification
        seeds = range(self.random_state, self.random_state + self.n_splits)
        splits = [spec.get_train_test_data(is_classification=True, y_feature='cell_type', random_state=seed)
                  for seed in seeds]
        grid = {'knn__n_neighbors': self.k_values, 'knn__weights': ['uniform', 'distance'], 'knn__p': [1, 2]}

        print(f'  Running k-NN on {len(splits[0][0].columns)} features over {self.n_splits} splits...', flush=True)
        results = Parallel(n_jobs=self.n_parallel)(
            delayed(_knn_repeated_split_worker)(X_train.to_numpy(float), X_test.to_numpy(float),
                                                y_train.to_numpy(), y_test.to_numpy(), grid, self.n_cv_folds, seed)
            for seed, (X_train, X_test, y_train, y_test) in zip(seeds, splits))

        self.splits_table = pd.DataFrame([
            {'split': seed, 'accuracy': accuracy, 'balanced_accuracy': balanced,
             'n_neighbors': params['knn__n_neighbors'], 'weights': params['knn__weights'], 'p': params['knn__p']}
            for seed, (accuracy, balanced, params, _) in zip(seeds, results)])

        predictions = pd.concat([
            pd.DataFrame({'split': seed, 'filenum': spec.data.loc[X_test.index, 'filenum'], 'test_train': 'test',
                          'true_label': y_test, 'predicted_label': test_preds})
            for seed, (_, X_test, _, y_test), (*_, test_preds) in zip(seeds, splits, results)], ignore_index=True)

        accuracies = self.splits_table['accuracy']
        self.computed = LearnRBCResult(
            name=self.name,
            parameters={
                'mean_test_accuracy': float(accuracies.mean()),
                'std_test_accuracy': float(accuracies.std(ddof=0)),
                'mean_balanced_accuracy': float(self.splits_table['balanced_accuracy'].mean()),
                'most_common_n_neighbors': int(Counter(self.splits_table['n_neighbors']).most_common(1)[0][0]),
                'n_splits': self.n_splits,
                'test_fraction': spec.train_test_split,
                'features': ';'.join(splits[0][0].columns),
            },
            score=float(accuracies.mean()),
            predictions=predictions)
        print(f'  Mean test accuracy {100 * accuracies.mean():.1f}% (std {100 * accuracies.std(ddof=0):.1f}%)',
              flush=True)

        return self.computed

    def save(self, computed):
        super().save(computed)
        self.splits_table.to_csv(self.results_dir / 'splits.csv', index=False)
