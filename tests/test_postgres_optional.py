import os
import csv
import io
import pytest

pytestmark = pytest.mark.skipif(os.getenv('WANLIU_TEST_DB') != '1', reason='Prueba opcional sobre base V2 vacía; activa WANLIU_TEST_DB=1.')


def test_import_review_and_automatic_actual(monkeypatch):
    from dotenv import load_dotenv
    load_dotenv()
    from src import database as db
    from src import data_quality as quality
    from src.data_import import FIELDS
    from psycopg.types.json import Jsonb
    from datetime import datetime

    assert db.connect_params()['dbname'] == 'wanliu_pm25_v2_test'
    row=dict(zip(FIELDS,['2013','3','1','0','Wanliu','8','8','6','28','400','52','-0.7','1023','-18.8','0','4.4','NNW']))
    missing=dict(row,hour='1',O3='NA')
    invalid=dict(row,hour='99')
    conflict=dict(row); conflict['PM2.5']='10'
    buffer=io.StringIO(); writer=csv.DictWriter(buffer,fieldnames=FIELDS); writer.writeheader(); writer.writerows([row,row,missing,invalid,conflict])
    with db.connect() as conn:
        db.lock(conn)
        assert conn.execute('SELECT count(*) AS n FROM observations').fetchone()['n']==0
        try:
            summary=quality.upload_csv(conn,buffer.getvalue().encode(),'prueba.csv')
            assert [summary[k] for k in ['valid','duplicate','missing','invalid','conflict']]==[1,1,1,1,1]
            for issue in conn.execute("SELECT * FROM import_issues WHERE status='pending' ORDER BY id").fetchall():
                quality.resolve_issue(conn,issue,'auto')
            final=quality.upload_summary(conn,summary['id'])
            assert final['inserted']==2 and final['pending']==0
            at=datetime(2013,3,1)
            origin=conn.execute('SELECT id FROM observations WHERE observed_at=%s',(at,)).fetchone()['id']
            run=conn.execute("INSERT INTO training_runs(kind,mode) VALUES ('initial','historical') RETURNING id").fetchone()['id']
            model=conn.execute("INSERT INTO models(training_run_id,version,algorithm,artifact_path,feature_columns,training_target_end) VALUES (%s,'TEST','Ridge','test.joblib',%s,%s) RETURNING id",(run,Jsonb([]),at)).fetchone()['id']
            pred=conn.execute('INSERT INTO prediction_runs(observation_id,model_id,input_data) VALUES (%s,%s,%s) RETURNING id',(origin,model,Jsonb({}))).fetchone()['id']
            conn.execute("INSERT INTO prediction_results(prediction_run_id,horizon,target_at,pm25_predicted) VALUES (%s,6,'2013-03-01 06:00',50)",(pred,))
            assert conn.execute('SELECT pm25_actual FROM prediction_history WHERE id=%s',(pred,)).fetchone()['pm25_actual'] is None
            target=dict(row,hour='6'); target['PM2.5']='45'
            target_csv=io.StringIO(); target_writer=csv.DictWriter(target_csv,fieldnames=FIELDS)
            target_writer.writeheader(); target_writer.writerow(target)
            quality.upload_csv(conn,target_csv.getvalue().encode(),'target.csv')
            assert conn.execute('SELECT pm25_actual FROM prediction_history WHERE id=%s',(pred,)).fetchone()['pm25_actual']==45
            from contextlib import contextmanager
            from src.api import confirm_prediction, model_metrics
            from src.schemas import ResultConfirmation
            from fastapi import HTTPException
            @contextmanager
            def same_connection():
                yield conn
            monkeypatch.setattr(db, 'connect', same_connection)
            assert confirm_prediction(pred, ResultConfirmation(pm25=47, expected_pm25=45))['observed_pm25']==47
            assert conn.execute('SELECT pm25_actual FROM prediction_history WHERE id=%s',(pred,)).fetchone()['pm25_actual']==47
            assert conn.execute('SELECT pm25_predicted FROM prediction_results WHERE prediction_run_id=%s',(pred,)).fetchone()['pm25_predicted']==50
            observed=model_metrics(model)['observed_performance']
            assert observed['total']==observed['known']==observed['confirmed']==1
            assert float(observed['mae'])==float(observed['rmse'])==float(observed['bias'])==3
            with pytest.raises(HTTPException) as exc:
                confirm_prediction(pred, ResultConfirmation(pm25=48, expected_pm25=45))
            assert exc.value.status_code==409
        finally:
            conn.rollback()
