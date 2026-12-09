"""API REST de Wanliu Air Forecast: pronóstico único de PM2.5 a +6 horas."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import joblib
import psycopg
from psycopg.types.json import Jsonb
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from . import database as db
from . import data_quality as quality
from .preprocessing import prediction_features
from .prediction import forecast
from .preprocessing import HORIZON_HOURS
from .schemas import Observation, ReviewRequest, ResultConfirmation
from .train_model import RETRAIN_PROTOCOL, train

app = FastAPI(
    title="Wanliu Air Forecast",
    version="4.0",
    description=(
        "Pronóstico académico de PM2.5 exactamente seis horas después "
        "de una medición de la estación Wanliu."
    ),
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:5500", "http://localhost:5500"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(psycopg.Error)
def database_error(request: Request, exc: psycopg.Error):
    return JSONResponse(
        status_code=503,
        content={
            "detail": (
                "Error de PostgreSQL. Verifica la conexión, los permisos y "
                "que se haya ejecutado schema.sql de V2."
            )
        },
    )


@app.exception_handler(RuntimeError)
def runtime_error(request: Request, exc: RuntimeError):
    return JSONResponse(status_code=503, content={"detail": str(exc)})


def read_csv(file: UploadFile, maximum: int) -> bytes:
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(422, "Selecciona un archivo CSV.")
    raw = file.file.read(maximum + 1)
    if len(raw) > maximum:
        raise HTTPException(413, "El archivo es demasiado grande.")
    return raw


def require_model(conn):
    model = db.current_model(conn)
    if model is None:
        raise HTTPException(
            409,
            "Primero debes entrenar el modelo de PM2.5 a seis horas.",
        )
    return model


def load_model(record):
    if int(record["horizon_hours"]) != HORIZON_HOURS:
        raise HTTPException(409, "La versión seleccionada no es compatible con el horizonte de seis horas.")

    path = (db.ROOT / record["artifact_path"]).resolve()
    if not path.is_relative_to(db.MODEL_DIR.resolve()) or not path.is_file():
        raise HTTPException(
            503,
            "No se encuentra el archivo del modelo registrado. "
            "No se cargarán automáticamente modelos antiguos.",
        )

    package = joblib.load(path)
    if (
        package.get("version") != record["version"]
        or package.get("horizon_hours") != HORIZON_HOURS
        or package.get("feature_columns") != record["feature_columns"]
    ):
        raise HTTPException(
            503,
            "El artefacto no coincide con la versión de seis horas registrada.",
        )
    return package["model"]


def train_and_persist(conn, kind: str, incumbent_record=None):
    all_data = db.observations(conn)
    simulated_count = int(all_data["is_simulated"].sum())

    data = all_data.copy()
    if data.empty:
        raise ValueError('No hay observaciones para entrenar.')
    if conn.execute("SELECT count(*) AS n FROM import_issues WHERE status='pending'").fetchone()['n']:
        raise ValueError('Finaliza las revisiones de datos antes de entrenar.')
    incumbent = load_model(incumbent_record) if incumbent_record else None
    reference = None
    frozen = None
    previous_end = None
    if incumbent_record:
        prior = conn.execute("SELECT id,split_metadata FROM training_runs WHERE kind='initial' AND status='succeeded' ORDER BY id LIMIT 1").fetchone()
        if not prior:
            raise ValueError("Falta el entrenamiento inicial V2.")
        reference = prior['split_metadata']
        if reference.get('protocol') != RETRAIN_PROTOCOL:
            raise ValueError('Usa una base de datos nueva de V2.')
        frozen = db.reference_rows(conn, prior['id'])
        previous_end = incumbent_record['training_target_end']
    run_id = db.create_run(conn, kind, 'simulation' if simulated_count else 'historical', {}, len(data), simulated_count)
    model, origins, metrics, metadata, comparison = train(data, incumbent, reference, previous_end, frozen)
    algorithm = metadata['algorithm']
    columns = metadata['feature_columns']
    parameters = metadata['model_parameters']
    is_active = kind == 'initial' or comparison['promoted']
    is_demo = bool(simulated_count)

    version = (
        "wanliu-6h-"
        + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        + "-"
        + uuid4().hex[:8]
    )

    db.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    artifact_path = db.MODEL_DIR / f"{version}.joblib"
    temporary_path = artifact_path.with_suffix(".joblib.tmp")

    package = {
        "model": model,
        "version": version,
        "horizon_hours": HORIZON_HOURS,
        "feature_columns": columns,
        "algorithm": algorithm,
        "parameters": parameters,
        "metrics": metrics,
        "split_metadata": metadata,
        "is_demo": is_demo,
    }

    try:
        db.store_processed(conn, run_id, origins)
        joblib.dump(package, temporary_path)
        temporary_path.replace(artifact_path)

        model_id = db.store_model(
            conn=conn,
            run_id=run_id,
            version=version,
            algorithm=algorithm,
            artifact_path=artifact_path.relative_to(db.ROOT).as_posix(),
            feature_columns=columns,
            active=is_active,
            is_demo=is_demo,
            training_target_end=metadata["training_target_end"],
            metrics=metrics,
            split_metadata=metadata,
        )
    except BaseException:
        artifact_path.unlink(missing_ok=True)
        raise
    finally:
        temporary_path.unlink(missing_ok=True)

    status = 'trained' if kind == 'initial' else 'promoted' if is_active else 'not_promoted'
    note = 'Modelo inicial entrenado desde PostgreSQL.' if kind == 'initial' else comparison['promotion_reason'] + f" Ejemplos nuevos de ajuste: {metadata['new_training_examples']}. Comparación retrospectiva."

    return {
        "status": status,
        "model_id": model_id,
        "model_version": version,
        "horizon_hours": HORIZON_HOURS,
        "is_active": is_active,
        "is_demo": is_demo,
        "observations": int(len(data)),
        "simulated_observations": simulated_count,
        "feature_count": len(columns),
        "split": metadata,
        "metrics": metrics,
        "baseline_metrics": metadata.get("baseline_metrics", {}),
        "comparison": comparison,
        "note": note,
    }


@app.get("/state")
def state():
    with db.connect() as conn:
        counts = conn.execute(
            """SELECT
                   count(*) AS observations,
                   count(*) FILTER (WHERE source='manual') AS manual,
                   count(*) FILTER (WHERE NOT is_simulated) AS historical,
                   count(*) FILTER (WHERE is_simulated) AS simulated
               FROM observations"""
        ).fetchone()
        model = db.current_model(conn)
        return {
            "station": "Wanliu",
            "trained": model is not None,
            "version": model["version"] if model else None,
            "horizon_hours": HORIZON_HOURS if model else None,
            "is_demo": model["is_demo"] if model else False,
            "next_expected_observed_at": db.next_time(conn),
            "pending_issues": conn.execute("SELECT count(*) AS n FROM import_issues WHERE status='pending'").fetchone()["n"],
            **counts,
        }


@app.post('/datasets/upload')
def upload_dataset(file: UploadFile = File(...)):
    with db.connect() as conn:
        db.lock(conn)
        try:
            return quality.upload_csv(conn, read_csv(file, 10_000_000), Path(file.filename).name)
        except (ValueError, UnicodeError) as exc:
            raise HTTPException(422, str(exc)) from exc


@app.get('/datasets/uploads')
def uploads():
    with db.connect() as conn:
        db.lock(conn)
        return [quality.upload_summary(conn, row['id']) for row in conn.execute('SELECT id FROM data_uploads ORDER BY id DESC').fetchall()]


@app.get('/datasets/{upload_id}/issues')
def issues(upload_id: int, offset: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=50)):
    with db.connect() as conn:
        return conn.execute("SELECT * FROM import_issues WHERE upload_id=%s AND status='pending' ORDER BY id LIMIT %s OFFSET %s", (upload_id,limit,offset)).fetchall()


@app.post('/datasets/{upload_id}/resolve')
def resolve(upload_id: int, review: ReviewRequest):
    payload = review.model_dump()
    action = review.action
    if action not in ('auto','accept','replace','discard'):
        raise HTTPException(422,'Acción inválida.')
    with db.connect() as conn:
        db.lock(conn)
        try:
            if payload.get('id') is None:
                if action != 'auto':
                    raise ValueError('Selecciona una incidencia.')
                rows = conn.execute("SELECT * FROM import_issues WHERE upload_id=%s AND status='pending' ORDER BY id", (upload_id,)).fetchall()
            else:
                rows = conn.execute('SELECT * FROM import_issues WHERE upload_id=%s AND id=%s', (upload_id,payload['id'])).fetchall()
                if not rows:
                    raise ValueError('Incidencia inexistente.')
            for row in rows:
                quality.resolve_issue(conn, row, action, payload.get('corrections'))
            return quality.upload_summary(conn, upload_id)
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc


@app.post('/train-initial')
def initial_training():
    with db.connect() as conn:
        db.lock(conn)
        if db.current_model(conn):
            raise HTTPException(409, 'Ya existe un modelo activo.')
        try:
            return train_and_persist(conn, 'initial')
        except ValueError as exc:
            raise HTTPException(422,str(exc)) from exc


@app.post("/predict")
def predict(observation: Observation):
    with db.connect() as conn:
        db.lock(conn)
        model_record = require_model(conn)
        model = load_model(model_record)

        observed_at = db.next_time(conn)
        if observed_at is None:
            raise HTTPException(409, "No hay observaciones históricas.")

        observation_id = db.insert_observation(conn, observation, observed_at)
        history = db.observations(conn, limit=25)

        try:
            predicted = forecast(model, history)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

        target_at = observed_at + timedelta(hours=HORIZON_HOURS)
        input_data = {
            "observed_at": observed_at.isoformat(),
            **observation.model_dump(),
            "is_simulated": observation.is_simulated,
            "features": {key: db.clean(value) for key,value in prediction_features(history).iloc[0].items()},
        }

        prediction_run_id = conn.execute(
            """INSERT INTO prediction_runs(observation_id,model_id,input_data)
               VALUES (%s,%s,%s) RETURNING id""",
            (observation_id, model_record["id"], Jsonb(input_data)),
        ).fetchone()["id"]

        conn.execute(
            """INSERT INTO prediction_results(
                   prediction_run_id,horizon,target_at,pm25_predicted
               ) VALUES (%s,%s,%s,%s)""",
            (prediction_run_id, HORIZON_HOURS, target_at, predicted),
        )

        return {
            "id": prediction_run_id,
            "station": "Wanliu",
            "observed_at": observed_at.isoformat(),
            "target_at": target_at.isoformat(),
            "horizon_hours": HORIZON_HOURS,
            "input": input_data,
            "prediction": {
                "horizon_hours": HORIZON_HOURS,
                "target_at": target_at.isoformat(),
                "pm25_predicted": predicted,
            },
            "model_version": model_record["version"],
            "model_name": model_record["algorithm"],
            "is_demo": model_record["is_demo"],
        }


@app.get("/predictions")
def prediction_history(limit: int = Query(30, ge=1, le=100)):
    with db.connect() as conn:
        rows = conn.execute(
            """SELECT
                   p.id,
                   p.input_data AS input,
                   p.created_at,
                   o.observed_at,
                   m.version AS model_version,
                   m.algorithm AS model_name,
                   m.is_demo,
                   r.target_at,
                   r.pm25_predicted,
                   target.pm25 AS observed_pm25,
                   target.is_simulated AS observed_is_simulated,
                   r.validated_at,
                   CASE
                       WHEN target.pm25 IS NOT NULL
                       THEN abs(target.pm25 - r.pm25_predicted)
                       ELSE NULL
                   END AS absolute_error
               FROM prediction_runs p
               JOIN observations o ON o.id = p.observation_id
               JOIN models m ON m.id = p.model_id
               LEFT JOIN prediction_results r
                   ON r.prediction_run_id = p.id AND r.horizon = %s
               LEFT JOIN observations target ON target.observed_at = r.target_at
               WHERE m.horizon_hours = %s
               ORDER BY p.id DESC
               LIMIT %s""",
            (HORIZON_HOURS, HORIZON_HOURS, limit),
        ).fetchall()

        result = []
        for row in rows:
            item = dict(row)
            item["prediction"] = {
                "horizon_hours": HORIZON_HOURS,
                "target_at": item.pop("target_at"),
                "pm25_predicted": item.pop("pm25_predicted"),
            }
            item["observed_pm25"] = item.pop("observed_pm25")
            item["observed_is_simulated"] = item.pop("observed_is_simulated")
            item["absolute_error"] = item.pop("absolute_error")
            result.append(item)
        return result


@app.post('/predictions/{prediction_id}/confirm')
def confirm_prediction(prediction_id: int, confirmation: ResultConfirmation | None = None):
    with db.connect() as conn:
        db.lock(conn)
        row = conn.execute("SELECT r.target_at,o.pm25 FROM prediction_results r JOIN observations o ON o.observed_at=r.target_at WHERE r.prediction_run_id=%s AND r.horizon=6", (prediction_id,)).fetchone()
        if not row or row['pm25'] is None:
            raise HTTPException(409,'Todavía no hay una medición de la hora objetivo.')
        if confirmation and confirmation.expected_pm25 != row['pm25']:
            raise HTTPException(409,'La medición cambió. Actualiza el historial antes de confirmar.')
        actual = row['pm25'] if confirmation is None else confirmation.pm25
        if actual != row['pm25']:
            conn.execute('UPDATE observations SET pm25=%s WHERE observed_at=%s', (actual,row['target_at']))
            conn.execute('UPDATE prediction_results SET validated_at=NULL WHERE target_at=%s', (row['target_at'],))
        conn.execute('UPDATE prediction_results SET validated_at=NOW() WHERE prediction_run_id=%s AND horizon=6', (prediction_id,))
        return {'observed_pm25':actual,'validated':True}


@app.get("/metrics")
def model_metrics(model_id: int | None = None):
    with db.connect() as conn:
        if model_id is None:
            record = db.current_model(conn)
        else:
            record = conn.execute(
                "SELECT * FROM models WHERE id = %s",
                (model_id,),
            ).fetchone()

        if record is None:
            raise HTTPException(404, "No hay un modelo de seis horas disponible.")
        if int(record["horizon_hours"]) != HORIZON_HOURS:
            raise HTTPException(
                409,
                "Esta versión pertenece al sistema anterior de 24 horas.",
            )

        rows = conn.execute(
            """SELECT evaluation_set,scope,horizon_start,horizon_end,
                      mae,rmse,r2,sample_count
               FROM model_metrics
               WHERE model_id = %s
               ORDER BY evaluation_set""",
            (record["id"],),
        ).fetchall()
        run = conn.execute(
            "SELECT split_metadata FROM training_runs WHERE id = %s",
            (record["training_run_id"],),
        ).fetchone()
        metadata = run["split_metadata"] or {}
        observed = conn.execute(
            """SELECT count(*) AS total,
                      count(o.pm25) AS known,
                      count(o.pm25) FILTER (WHERE r.validated_at IS NOT NULL) AS confirmed,
                      avg(abs(r.pm25_predicted-o.pm25)) AS mae,
                      sqrt(avg(power(r.pm25_predicted-o.pm25,2))) AS rmse,
                      avg(r.pm25_predicted-o.pm25) AS bias
               FROM prediction_runs p
               JOIN prediction_results r ON r.prediction_run_id=p.id
               LEFT JOIN observations o ON o.observed_at=r.target_at
               WHERE p.model_id=%s AND r.horizon=%s""",
            (record["id"], HORIZON_HOURS),
        ).fetchone()

        return {
            "station": "Wanliu",
            "model_id": record["id"],
            "version": record["version"],
            "model_name": record["algorithm"],
            "horizon_hours": HORIZON_HOURS,
            "is_demo": record["is_demo"],
            "is_active": record["is_active"],
            "feature_count": len(record["feature_columns"]),
            "feature_columns": record["feature_columns"],
            "metrics": rows,
            "baseline_metrics": metadata.get("baseline_metrics", {}),
            "comparison": metadata.get("comparison"),
            "split": metadata,
            "observed_performance": observed,
        }


@app.post("/retrain")
def retrain():
    with db.connect() as conn:
        db.lock(conn)
        record = require_model(conn)
        try:
            return train_and_persist(conn, "retrain", record)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc


@app.get("/models")
def model_versions():
    with db.connect() as conn:
        return conn.execute(
            """SELECT
                   m.id,m.version,m.algorithm,m.horizon_hours,
                   m.is_active,m.is_demo,m.created_at,m.training_target_end,
                   r.kind,r.mode,r.status,r.split_metadata,
                   r.observation_count,r.new_observation_count
               FROM models m
               JOIN training_runs r ON r.id = m.training_run_id
               WHERE m.horizon_hours = %s
               ORDER BY m.id DESC""",
            (HORIZON_HOURS,),
        ).fetchall()
