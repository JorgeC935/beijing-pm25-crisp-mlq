import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.inspection import permutation_importance
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from .preprocessing import FEATURE_COLUMNS

PARAMETER_GRIDS = {
    'Ridge': {'alpha': [1.0, 20.0]},
    'RandomForestRegressor': {'n_estimators': [16, 24], 'max_depth': [8, 12],
        'min_samples_leaf': [5, 8], 'random_state': [42], 'n_jobs': [2]},
    'HistGradientBoostingRegressor': {'learning_rate': [.05, .08], 'max_iter': [100, 120],
        'max_leaf_nodes': [15, 31], 'l2_regularization': [0.0, 1.0],
        'random_state': [42], 'early_stopping': [False]},
}
CONFIGS = [(algorithm, params) for algorithm, grid in PARAMETER_GRIDS.items()
           for params in ParameterGrid(grid)]
MODELS = {'Ridge': Ridge, 'RandomForestRegressor': RandomForestRegressor, 'HistGradientBoostingRegressor': HistGradientBoostingRegressor}


def create_pipeline(algorithm, parameters, features, imputation='median'):
    numeric = [c for c in features if c != 'wd']
    steps = [('imputer', SimpleImputer(strategy=imputation, keep_empty_features=True))] if imputation != 'native' else [('passthrough', 'passthrough')]
    if algorithm == 'Ridge':
        steps.append(('scale', StandardScaler()))
    category = Pipeline([('imputer', SimpleImputer(strategy='most_frequent', keep_empty_features=True)), ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    transformers = [('numeric', Pipeline(steps), numeric)] if numeric else []
    if 'wd' in features:
        transformers.append(('wind', category, ['wd']))
    preparation = ColumnTransformer(transformers)
    return Pipeline([('prepare', preparation), ('model', MODELS[algorithm](**parameters))])


def temporal_folds(rows):
    n = len(rows)
    for start, end in [(int(n*.50), int(n*.75)), (int(n*.75), n)]:
        validation = rows.iloc[start:end]
        cutoff = validation.observed_at.min()
        training = rows.loc[rows.target_at < cutoff]
        if len(training) < 20 or len(validation) < 2:
            raise ValueError('Datos insuficientes para validación temporal.')
        if len(training) > 6000:
            training = training.iloc[np.linspace(0, len(training)-1, 6000, dtype=int)]
        yield training, validation


def negative_mae(model, X, y):
    return -float(np.mean(np.abs(y - np.maximum(0, model.predict(X)))))


def feature_ranking(rows, algorithm, parameters):
    # Ranking uses a later internal slice of the adjustment rows, never the outer validation.
    validation = rows.iloc[int(len(rows)*.80):]
    training = rows.loc[rows.target_at < validation.observed_at.min()]
    if len(training) < 20 or len(validation) < 2:
        raise ValueError('Datos insuficientes para importancia por permutación.')
    if len(training) > 6000:
        training = training.iloc[np.linspace(0, len(training)-1, 6000, dtype=int)]
    if len(validation) > 1000:
        validation = validation.iloc[np.linspace(0, len(validation)-1, 1000, dtype=int)]
    model = create_pipeline(algorithm, parameters, FEATURE_COLUMNS, 'median')
    with threadpool_limits(limits=2):
        model.fit(training[FEATURE_COLUMNS], training.target)
        importance = permutation_importance(model, validation[FEATURE_COLUMNS], validation.target,
            scoring=negative_mae, n_repeats=3, random_state=42, n_jobs=1)
    ranking = [dict(feature=name, mean=float(mean), std=float(std)) for name, mean, std in
               zip(FEATURE_COLUMNS, importance.importances_mean, importance.importances_std)]
    return sorted(ranking, key=lambda item: -item['mean'])


def select_model(rows):
    trials = []
    folds = list(temporal_folds(rows))
    rankings = None
    final_ranking = None

    def evaluate(algorithm, params, size, imputation, method='groups', stage='grid'):
        features = (FEATURE_COLUMNS[:size] if method == 'groups' else
                    [item['feature'] for item in final_ranking[:size]])
        errors, fold_features = [], []
        for i, (training, validation) in enumerate(folds):
            selected = (features if method == 'groups' else
                        [item['feature'] for item in rankings[i][:size]])
            model = create_pipeline(algorithm, params, selected, imputation)
            with threadpool_limits(limits=2):
                model.fit(training[FEATURE_COLUMNS], training.target)
                errors.append(-negative_mae(model, validation[FEATURE_COLUMNS], validation.target))
            fold_features.append(selected)
        result = dict(algorithm=algorithm, parameters=params, feature_columns=features,
                      feature_method=method, stage=stage, fold_features=fold_features,
                      imputation=imputation, fold_mae=errors, mae=float(np.mean(errors)))
        trials.append(result)
        return result

    for algorithm, params in CONFIGS:
        evaluate(algorithm, params, 32, 'median')
    best_grid = min(trials, key=lambda x: x['mae'])
    algorithm, params = best_grid['algorithm'], best_grid['parameters']
    rankings = [feature_ranking(training, algorithm, params) for training, _ in folds]
    final_ranking = feature_ranking(rows, algorithm, params)
    for size in (12, 18, 24):
        evaluate(algorithm, params, size, 'median', stage='features')
        evaluate(algorithm, params, size, 'median', method='permutation', stage='features')
    best = min(trials, key=lambda x: x['mae'])
    evaluate(best['algorithm'], best['parameters'], len(best['feature_columns']), 'mean',
             best['feature_method'], 'imputation')
    if best['algorithm'] == 'HistGradientBoostingRegressor':
        evaluate(best['algorithm'], best['parameters'], len(best['feature_columns']), 'native',
                 best['feature_method'], 'imputation')
    best = min(trials, key=lambda x: x['mae'])
    best['feature_importance'] = final_ranking
    model = create_pipeline(best['algorithm'], best['parameters'], best['feature_columns'], best['imputation'])
    with threadpool_limits(limits=2):
        model.fit(rows[FEATURE_COLUMNS], rows.target)
    return model, best, trials
