-- cloud-telemetry-advisor: precomputed results. One schema for SQLite and PostgreSQL (DOUBLE PRECISION is a REAL-affinity type in SQLite).
-- Every table is written once by `cta run`; the API and the advisor only read.

CREATE TABLE series (
  series_id        TEXT PRIMARY KEY,   -- NAB file stem, e.g. ec2_cpu_utilization_24ae8d
  service          TEXT NOT NULL,      -- EC2 | RDS | ELB | ASG
  metric           TEXT NOT NULL,      -- cpu_utilization | network_in | disk_write_bytes | request_count | asg_metric
  unit             TEXT NOT NULL,
  host             TEXT NOT NULL,      -- anonymised resource id from the file name
  n_points         INTEGER NOT NULL,   -- 5-minute samples
  start_ts         TEXT NOT NULL,      -- ISO 8601, UTC-naive as in NAB
  end_ts           TEXT NOT NULL,
  n_label_windows  INTEGER NOT NULL
);

CREATE TABLE label_windows (            -- NAB combined_windows.json
  window_id  INTEGER PRIMARY KEY,
  series_id  TEXT NOT NULL REFERENCES series(series_id),
  start_ts   TEXT NOT NULL,
  end_ts     TEXT NOT NULL
);

CREATE TABLE hourly (                   -- hourly mean of the raw 5-minute series
  series_id  TEXT NOT NULL REFERENCES series(series_id),
  ts         TEXT NOT NULL,
  value      DOUBLE PRECISION NOT NULL,
  PRIMARY KEY (series_id, ts)
);

CREATE TABLE anomaly_events (           -- one row per detected event
  event_id            INTEGER PRIMARY KEY,
  series_id           TEXT NOT NULL REFERENCES series(series_id),
  method              TEXT NOT NULL,   -- mad | stl | iforest | mad_q995 | stl_q995
  start_ts            TEXT NOT NULL,
  end_ts              TEXT NOT NULL,
  n_points            INTEGER NOT NULL,
  peak_score          DOUBLE PRECISION NOT NULL,
  matched_window_id   INTEGER REFERENCES label_windows(window_id)  -- NULL = false positive
);

CREATE TABLE anomaly_metrics (          -- event-level scores; series_id = 'ALL' is pooled
  series_id         TEXT NOT NULL,
  method            TEXT NOT NULL,     -- includes 'random' (chance reference, mean of draws)
  n_windows         DOUBLE PRECISION NOT NULL,
  windows_detected  DOUBLE PRECISION NOT NULL,
  n_events          DOUBLE PRECISION NOT NULL,
  tp_events         DOUBLE PRECISION NOT NULL,
  fp_events         DOUBLE PRECISION NOT NULL,
  precision         DOUBLE PRECISION,
  recall            DOUBLE PRECISION,
  f1                DOUBLE PRECISION,
  mean_delay_min    DOUBLE PRECISION,              -- minutes from window start to first flagged point
  mean_window_frac  DOUBLE PRECISION,              -- same, as fraction of window width (0.5 = at the label)
  PRIMARY KEY (series_id, method)
);

CREATE TABLE anomaly_sweep (            -- pooled sensitivity to the threshold
  method            TEXT NOT NULL,     -- base detector: mad | stl | iforest
  rule              TEXT NOT NULL,     -- z = absolute score cut, q = score quantile cut
  param             DOUBLE PRECISION NOT NULL,
  n_events          INTEGER NOT NULL,
  tp_events         INTEGER NOT NULL,
  windows_detected  INTEGER NOT NULL,
  n_windows         INTEGER NOT NULL,
  precision         DOUBLE PRECISION,
  recall            DOUBLE PRECISION,
  f1                DOUBLE PRECISION,
  PRIMARY KEY (method, rule, param)
);

CREATE TABLE forecast_metrics (         -- last 24 hourly points held out
  series_id      TEXT NOT NULL REFERENCES series(series_id),
  method         TEXT NOT NULL,        -- naive | seasonal_naive | linear | ets | gbm
  holdout_hours  INTEGER NOT NULL,
  mae            DOUBLE PRECISION NOT NULL,
  mase           DOUBLE PRECISION,                 -- scaled by in-sample seasonal-naive MAE (m=24)
  rank_in_series INTEGER NOT NULL,     -- 1 = lowest MASE
  is_best        INTEGER NOT NULL,
  PRIMARY KEY (series_id, method)
);

CREATE TABLE forecast_points (          -- holdout actual vs forecast, hourly
  series_id  TEXT NOT NULL REFERENCES series(series_id),
  method     TEXT NOT NULL,
  ts         TEXT NOT NULL,
  actual     DOUBLE PRECISION NOT NULL,
  yhat       DOUBLE PRECISION NOT NULL,
  PRIMARY KEY (series_id, method, ts)
);

CREATE TABLE capacity_estimates (       -- trend of daily p95, OLS, 80% band on the trend line
  series_id             TEXT PRIMARY KEY REFERENCES series(series_id),
  status                TEXT NOT NULL, -- ok | already_exceeded | no_significant_growth | declining | beyond_horizon | insufficient_data
  n_days                INTEGER NOT NULL,
  fitted_level          DOUBLE PRECISION,          -- OLS trend level on the last day (not an observed p95)
  last_daily_p95        DOUBLE PRECISION,          -- observed p95 of the last day
  slope_per_day         DOUBLE PRECISION,
  slope_p_value         DOUBLE PRECISION,
  capacity_limit        DOUBLE PRECISION NOT NULL,
  threshold             DOUBLE PRECISION NOT NULL, -- 80% of capacity_limit
  threshold_basis       TEXT NOT NULL,
  days_to_threshold     DOUBLE PRECISION,          -- point estimate (NULL unless growth is significant)
  days_optimistic       DOUBLE PRECISION,          -- lower 80% band crosses (NULL = not within horizon)
  days_pessimistic      DOUBLE PRECISION,          -- upper 80% band crosses (earliest plausible)
  required_capacity_30d DOUBLE PRECISION,          -- ok/beyond_horizon/already_exceeded: upper-band p95 in 30 days; otherwise max observed daily p95; / 0.7 target utilisation
  sizing_factor_30d     DOUBLE PRECISION           -- required_capacity_30d / capacity_limit (>1 = scale up)
);

CREATE TABLE run_info (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);

CREATE VIEW v_series_overview AS
SELECT s.series_id, s.service, s.metric, s.n_label_windows,
       (SELECT method FROM forecast_metrics f WHERE f.series_id = s.series_id AND f.is_best = 1) AS best_forecaster,
       c.status AS capacity_status, c.days_to_threshold, c.sizing_factor_30d
FROM series s LEFT JOIN capacity_estimates c USING (series_id);
