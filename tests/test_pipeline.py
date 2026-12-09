import csv
import io
import numpy as np
import pandas as pd
import pytest
from src.preprocessing import FEATURE_COLUMNS, build_features, prepare_supervised, prediction_features
from src.data_import import classify_row, validate_row, read_rows, FIELDS
from src.train_model import calculate_metrics, train, split_data, split_initial
from src.model_selection import temporal_folds, CONFIGS, create_pipeline


def make_data(n=600):
    x=np.arange(n)
    return pd.DataFrame(dict(id=x+1,observed_at=pd.date_range('2017-01-01',periods=n,freq='h'),pm25=30+10*np.sin(x/8)+x*.02,pm10=50+x*.01,so2=5.,no2=20.,co=400.,o3=30.,temp=10+np.sin(x/24),pres=1015.,dewp=2.,rain=0.,wd='NW',wspm=2.,is_simulated=False,source='csv'))


def raw_row():
    return dict(zip(FIELDS,['2013','3','1','0','Wanliu','8','8','6','28','400','52','-0.7','1023','-18.8','0','4.4','NNW']))


def test_csv_parser():
    buffer=io.StringIO();writer=csv.DictWriter(buffer,fieldnames=FIELDS);writer.writeheader();writer.writerow(raw_row())
    assert read_rows(buffer.getvalue().encode())==[raw_row()]


@pytest.mark.parametrize('field,value',[('PM2.5','-2'),('CO','abc'),('PRES','0'),('wd','XYZ'),('station','Other'),('hour','24'),('month','13'),('TEMP','inf')])
def test_invalid_fields(field,value):
    raw=raw_row();raw[field]=value
    assert classify_row(raw,{})[0]=='invalid'


def test_missing_is_not_invalid():
    raw=raw_row();raw['O3']='NA';raw['PM2.5']=''
    _,values,errors,missing=validate_row(raw)
    assert not errors and values['pm25'] is None and set(missing)=={'O3','PM2.5'}


def test_duplicate_conflict():
    raw=raw_row();at,values,_,_=validate_row(raw)
    assert classify_row(raw,{at:values})[0]=='duplicate'
    raw['PM2.5']='12'
    assert classify_row(raw,{at:values})[0]=='conflict'


def test_exact_horizon_with_gaps():
    data=make_data(80);data=data.drop(index=[3,6,30])
    frame=build_features(data)
    assert len(FEATURE_COLUMNS)==32
    assert pd.isna(frame.loc[9,'pm25_lag_6'])
    origins=prepare_supervised(data)
    assert not (origins.observed_at==data.observed_at.iloc[0]).any()
    assert ((origins.target_at-origins.observed_at)==pd.Timedelta(hours=6)).all()
    assert origins.iloc[0].target==pytest.approx(data.loc[7,'pm25'])


def test_future_never_changes_features():
    data=make_data(80)
    one=build_features(data).loc[40,FEATURE_COLUMNS]
    data.loc[41:,'pm25']=9999
    two=build_features(data).loc[40,FEATURE_COLUMNS]
    pd.testing.assert_series_equal(one,two)


def test_prediction_with_gaps():
    data=make_data(80).drop(index=[70,73])
    frame=prediction_features(data.tail(25))
    assert list(frame.columns)==FEATURE_COLUMNS and frame.shape==(1,32)
    assert pd.isna(frame.iloc[0]['pm25_lag_6'])


def test_no_imputed_labels():
    data=make_data(80);data.loc[30,'pm25']=np.nan
    origins=prepare_supervised(data)
    assert 25 not in origins.id.values and 31 not in origins.id.values


def test_reference_stable_and_fit_isolated():
    data=make_data(800)
    original=prepare_supervised(data.iloc[:600]);ref=split_initial(original)
    fit1,test1=split_data(original,ref)
    extended=prepare_supervised(data);fit2,test2=split_data(extended,ref)
    assert list(test1.id)==list(test2.id)
    assert set(fit2.id).isdisjoint(test2.id)
    assert len(fit2)>len(fit1)
    assert ((fit2.target_at < pd.Timestamp(ref['reference_start'])-pd.Timedelta(hours=24)) | (fit2.observed_at-pd.Timedelta(hours=24)>pd.Timestamp(ref['reference_end']))).all()
    for fit,valid in temporal_folds(fit2):
        assert fit.target_at.max()<valid.observed_at.min()


def test_selection_and_retraining():
    data=make_data(800);data.loc[600:,'source']='manual';data.loc[600:,'is_simulated']=True
    active,original,metrics,meta,_=train(data.iloc[:600])
    frozen=original.loc[original.split=='test'].copy()
    candidate,origins,metrics,next_meta,comparison=train(data,active,meta,meta['training_target_end'],frozen)
    assert next_meta['new_training_examples']>0 and next_meta['manual_training_examples']>0
    assert len(next_meta['selection_trials'])>=33
    assert next_meta['grid_trials']==26
    assert len(next_meta['feature_importance'])==32
    assert len([t for t in next_meta['selection_trials'] if t['stage']=='features' and t['feature_method']=='permutation'])==3
    assert len(next_meta['feature_columns']) in (12,18,24,32)
    assert metrics[0]['sample_count']==len(frozen)
    assert comparison['incumbent']['sample_count']==len(frozen)
    assert np.isfinite(candidate.predict(prediction_features(data.tail(25)))).all()


def test_metrics():
    assert calculate_metrics([10],[12])==dict(mae=2.,rmse=2.,r2=None,sample_count=1)


def test_manual_observation_and_confirmation():
    from src.schemas import Observation, ResultConfirmation
    from pydantic import ValidationError
    assert Observation(pm25=45).is_simulated is False
    assert Observation(pm25=45, wd='nnw').wd == 'NNW'
    assert ResultConfirmation(pm25=47, expected_pm25=45).pm25 == 47
    for value in (-1, float('inf'), float('nan')):
        with pytest.raises(ValidationError):
            ResultConfirmation(pm25=value, expected_pm25=45)


def test_grid_and_wind_optional():
    assert len(CONFIGS)==26
    assert len({(a,tuple(sorted(p.items()))) for a,p in CONFIGS})==26
    rows=prepare_supervised(make_data(100))
    model=create_pipeline('Ridge',{'alpha':1.0},['pm25_t','pm25_lag_1'])
    model.fit(rows[FEATURE_COLUMNS],rows.target)
    assert np.isfinite(model.predict(rows[FEATURE_COLUMNS])).all()
