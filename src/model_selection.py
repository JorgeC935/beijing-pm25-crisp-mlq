import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits
from .preprocessing import FEATURE_COLUMNS

CONFIGS = [
    ('Ridge', {'alpha': 1.0}), ('Ridge', {'alpha': 20.0}),
    ('RandomForestRegressor', {'n_estimators': 16, 'max_depth': 8, 'min_samples_leaf': 5, 'random_state': 42, 'n_jobs': 2}),
    ('RandomForestRegressor', {'n_estimators': 24, 'max_depth': 12, 'min_samples_leaf': 8, 'random_state': 42, 'n_jobs': 2}),
    ('HistGradientBoostingRegressor', {'learning_rate': .05, 'max_iter': 120, 'max_leaf_nodes': 15, 'l2_regularization': 0.0, 'random_state': 42, 'early_stopping': False}),
    ('HistGradientBoostingRegressor', {'learning_rate': .08, 'max_iter': 100, 'max_leaf_nodes': 31, 'l2_regularization': 1.0, 'random_state': 42, 'early_stopping': False}),
]
MODELS = {'Ridge': Ridge, 'RandomForestRegressor': RandomForestRegressor, 'HistGradientBoostingRegressor': HistGradientBoostingRegressor}


def create_pipeline(algorithm, parameters, features, imputation='median'):
    numeric = [c for c in features if c != 'wd']
    steps = [('imputer', SimpleImputer(strategy=imputation, keep_empty_features=True))] if imputation != 'native' else [('passthrough', 'passthrough')]
    if algorithm == 'Ridge':
        steps.append(('scale', StandardScaler()))
    category = Pipeline([('imputer', SimpleImputer(strategy='most_frequent', keep_empty_features=True)), ('encode', OneHotEncoder(handle_unknown='ignore', sparse_output=False))])
    preparation = ColumnTransformer([('numeric', Pipeline(steps), numeric), ('wind', category, ['wd'])])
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


def select_model(rows):
    trials = []
    folds = list(temporal_folds(rows))
    def evaluate(algorithm, params, size, imputation):
        features = FEATURE_COLUMNS[:size]
        errors = []
        for training, validation in folds:
            model = create_pipeline(algorithm, params, features, imputation)
            with threadpool_limits(limits=2):
                model.fit(training[FEATURE_COLUMNS], training.target)
                predicted = np.maximum(0, model.predict(validation[FEATURE_COLUMNS]))
            errors.append(float(np.mean(np.abs(validation.target - predicted))))
        result = dict(algorithm=algorithm, parameters=params, feature_columns=features, imputation=imputation, fold_mae=errors, mae=float(np.mean(errors)))
        trials.append(result)
        return result
    for algorithm, params in CONFIGS:
        evaluate(algorithm, params, 32, 'median')
    best = min(trials, key=lambda x: x['mae'])
    for size in (12, 18, 24):
        evaluate(best['algorithm'], best['parameters'], size, 'median')
    best = min(trials, key=lambda x: x['mae'])
    evaluate(best['algorithm'], best['parameters'], len(best['feature_columns']), 'mean')
    if best['algorithm'] == 'HistGradientBoostingRegressor':
        evaluate(best['algorithm'], best['parameters'], len(best['feature_columns']), 'native')
    best = min(trials, key=lambda x: x['mae'])
    model = create_pipeline(best['algorithm'], best['parameters'], best['feature_columns'], best['imputation'])
    with threadpool_limits(limits=2):
        model.fit(rows[FEATURE_COLUMNS], rows.target)
    return model, best, trials
