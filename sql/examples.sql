-- Example queries over the precomputed results. The same file runs unchanged on SQLite and PostgreSQL.
--   SQLite:      sqlite3 data/out/results.db < sql/examples.sql
--   PostgreSQL:  psql "$CTA_DB_URL" -f sql/examples.sql
-- Portability notes: ROUND needs NUMERIC in PostgreSQL, hence ROUND(CAST(x AS NUMERIC), n). Every ORDER BY has a
-- tie-breaker because the two engines order ties (and NULLs) differently.

-- 1. Overall detector comparison (pooled across series), best F1 first
SELECT method, n_events, ROUND(CAST(precision AS NUMERIC), 2) AS precision, ROUND(CAST(recall AS NUMERIC), 2) AS recall,
       ROUND(CAST(f1 AS NUMERIC), 2) AS f1
FROM anomaly_metrics WHERE series_id = 'ALL' ORDER BY f1 DESC, method;

-- 2. Which series is the noisiest for the iforest detector (false positives per series)?
SELECT series_id, COUNT(*) AS false_positives
FROM anomaly_events WHERE method = 'iforest' AND matched_window_id IS NULL
GROUP BY series_id ORDER BY false_positives DESC, series_id LIMIT 5;

-- 3. Labeled windows that no detector found
SELECT w.window_id, w.series_id, w.start_ts
FROM label_windows w
WHERE NOT EXISTS (SELECT 1 FROM anomaly_events e WHERE e.matched_window_id = w.window_id)
ORDER BY w.window_id;

-- 4. Best forecaster per series with its error
SELECT series_id, method, ROUND(CAST(mase AS NUMERIC), 2) AS mase, ROUND(CAST(mae AS NUMERIC), 3) AS mae
FROM forecast_metrics WHERE is_best = 1 ORDER BY series_id;

-- 5. Mean MASE per method and metric kind
SELECT s.metric, f.method, ROUND(CAST(AVG(f.mase) AS NUMERIC), 2) AS mean_mase, COUNT(*) AS n
FROM forecast_metrics f JOIN series s USING (series_id)
GROUP BY s.metric, f.method ORDER BY s.metric, mean_mase, f.method;

-- 6. Capacity: series closest to their threshold, with the 80% band
SELECT series_id, status, days_to_threshold, days_pessimistic, days_optimistic,
       ROUND(CAST(sizing_factor_30d AS NUMERIC), 2) AS sizing_factor
FROM capacity_estimates
WHERE status IN ('ok', 'already_exceeded')
ORDER BY days_to_threshold, series_id;

-- 7. Series that should be scaled up in the next 30 days (sizing factor > 1)
SELECT series_id, ROUND(CAST(sizing_factor_30d AS NUMERIC), 2) AS sizing_factor, status
FROM capacity_estimates WHERE sizing_factor_30d > 1 ORDER BY sizing_factor_30d DESC, series_id;
