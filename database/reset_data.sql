BEGIN;
DO $$
BEGIN
    IF current_database() <> 'wanliu_pm25_v2_test' THEN
        RAISE EXCEPTION 'Reinicio permitido solo en wanliu_pm25_v2_test';
    END IF;
END $$;
SELECT pg_advisory_xact_lock(20261124, 6);
TRUNCATE TABLE import_issues, prediction_results, prediction_runs, model_metrics, models,
    processed_observations, training_runs, observations, data_uploads RESTART IDENTITY;
COMMIT;
