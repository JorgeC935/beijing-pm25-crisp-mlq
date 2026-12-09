import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits
from .preprocessing import FEATURE_COLUMNS, HORIZON_HOURS, prepare_supervised
from .model_selection import select_model

RETRAIN_PROTOCOL = 'v2_fixed_reference'


def calculate_metrics(y_true, y_pred):
    y, pred = np.asarray(y_true, dtype=float), np.maximum(0, np.asarray(y_pred, dtype=float))
    if not len(y):
        raise ValueError('No hay ejemplos para evaluar.')
    return dict(mae=float(mean_absolute_error(y,pred)), rmse=float(np.sqrt(mean_squared_error(y,pred))), r2=float(r2_score(y,pred)) if len(y)>1 and np.ptp(y)>0 else None, sample_count=len(y))


def metric_row(name, metrics):
    return dict(evaluation_set=name, scope='global', horizon_start=6, horizon_end=6, **metrics)


def split_initial(origins):
    if len(origins)<200:
        raise ValueError('Se necesitan al menos 200 ejemplos supervisados.')
    start = origins.observed_at.iloc[int(len(origins)*.85)]
    end = origins.target_at.max() - pd.Timedelta(hours=30)
    if end <= start:
        raise ValueError('Datos insuficientes para reservar una referencia.')
    return dict(reference_start=start.isoformat(), reference_end=end.isoformat())


def split_data(origins, reference):
    start = pd.Timestamp(reference['reference_start'])
    end = pd.Timestamp(reference['reference_end'])
    before = origins.target_at < start - pd.Timedelta(hours=24)
    after = origins.observed_at - pd.Timedelta(hours=24) > end
    ref = (origins.observed_at >= start) & (origins.target_at <= end)
    origins['split'] = 'unused'
    origins.loc[before | after, 'split'] = 'train'
    origins.loc[ref, 'split'] = 'test'
    return origins.loc[before | after].copy(), origins.loc[ref].copy()


def evaluate(model, rows):
    with threadpool_limits(limits=2):
        prediction = model.predict(rows[FEATURE_COLUMNS])
    return calculate_metrics(rows.target, prediction)


def train(data, incumbent=None, reference=None, previous_end=None, frozen=None):
    origins = prepare_supervised(data)
    reference = reference or split_initial(origins)
    fitting, test = split_data(origins, reference)
    if frozen is not None:
        test = frozen.copy()
        origins = pd.concat([origins.loc[~origins.id.isin(test.id) & (origins.split != 'test')],test],ignore_index=True)
    if len(fitting)<100 or len(test)<2:
        raise ValueError('No hay suficientes ejemplos de ajuste y referencia.')
    new_count = int((fitting.target_at > pd.Timestamp(previous_end)).sum()) if previous_end else 0
    candidate, best, trials = select_model(fitting)
    result = evaluate(candidate, test)
    persistence = calculate_metrics(test.target, test.pm25_t)
    name = 'test' if incumbent is None else 'retrain_validation'
    comparison = None
    if incumbent is not None:
        previous = evaluate(incumbent, test)
        promoted = result['mae'] < previous['mae'] and result['rmse'] <= previous['rmse'] and result['mae'] < persistence['mae']
        comparison = dict(candidate=result, incumbent=previous, persistence=persistence, promoted=bool(promoted), promotion_eligible=True, promotion_reason='Candidato mejora MAE y no empeora RMSE.' if promoted else 'Se conserva el modelo activo: no cumple todos los criterios de mejora.')
    meta = {
        'reference_start': reference['reference_start'],
        'reference_end': reference['reference_end'],
        'protocol': RETRAIN_PROTOCOL,
        'horizon_hours': 6,
        'train_examples': len(fitting),
        'train_origins': len(fitting),
        'test_examples': len(test),
        'validation_origins': len(test) if incumbent else 0,
        'test_origins': len(test),
        'training_target_end': fitting.target_at.max().isoformat(),
        'baseline_metrics': {name: persistence},
        'comparison': comparison,
        'algorithm': best['algorithm'],
        'model_parameters': best['parameters'],
        'feature_columns': best['feature_columns'],
        'imputation': best['imputation'],
        'selection_trials': trials,
        'feature_method': best['feature_method'],
        'feature_importance': best['feature_importance'],
        'importance_basis': 'grid_winner_all_features_median',
        'grid_trials': sum(t['stage']=='grid' for t in trials),
        'cv_folds': 2,
        'cv_max_fit_rows': 6000,
        'new_training_examples': new_count,
        'simulated_observations': int(data.is_simulated.sum()) if 'is_simulated' in data else 0,
        'csv_training_examples': int((~fitting.source.eq('manual') & ~fitting.target_source.eq('manual')).sum()),
        'manual_training_examples': int((fitting.source.eq('manual') | fitting.target_source.eq('manual')).sum()),
        'validation_status': 'retrospective' if incumbent else 'initial_holdout',
        'independent_test': incumbent is None,
    }
    return candidate, origins, [metric_row(name,result)], meta, comparison
