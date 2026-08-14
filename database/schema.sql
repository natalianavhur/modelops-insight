PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS dataset_versions (
  dataset_version_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  source TEXT NOT NULL,
  tickers TEXT NOT NULL,
  sectors TEXT NOT NULL,
  start_date TEXT NOT NULL,
  end_date TEXT NOT NULL,
  row_count INTEGER NOT NULL,
  date_min TEXT NOT NULL,
  date_max TEXT NOT NULL,
  file_path TEXT NOT NULL,
  schema_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_versions (
  model_version_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  dataset_version_id TEXT NOT NULL,
  algorithm TEXT NOT NULL,
  feature_list TEXT NOT NULL,
  state TEXT NOT NULL,
  artifact_path TEXT NOT NULL,
  notes TEXT,
  FOREIGN KEY (dataset_version_id) REFERENCES dataset_versions(dataset_version_id)
);

CREATE TABLE IF NOT EXISTS evaluation_metrics (
  evaluation_id TEXT PRIMARY KEY,
  model_version_id TEXT NOT NULL,
  created_at TEXT NOT NULL,
  metric_name TEXT NOT NULL,
  metric_value REAL NOT NULL,
  details_json TEXT,
  FOREIGN KEY (model_version_id) REFERENCES model_versions(model_version_id)
);

CREATE TABLE IF NOT EXISTS approval_log (
  decision_id TEXT PRIMARY KEY,
  model_version_id TEXT NOT NULL,
  decided_at TEXT NOT NULL,
  decided_by_role TEXT NOT NULL,
  decision_type TEXT NOT NULL,
  decision TEXT NOT NULL,
  reason_text TEXT,
  metrics_snapshot_json TEXT,
  FOREIGN KEY (model_version_id) REFERENCES model_versions(model_version_id)
);

CREATE TABLE IF NOT EXISTS audit_events (
  event_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  event_type TEXT NOT NULL,
  entity_type TEXT NOT NULL,
  entity_id TEXT NOT NULL,
  payload_json TEXT
);

CREATE TABLE IF NOT EXISTS drift_events (
  drift_event_id TEXT PRIMARY KEY,
  created_at TEXT NOT NULL,
  model_version_id TEXT NOT NULL,
  feature_name TEXT NOT NULL,
  drift_metric_name TEXT NOT NULL,
  drift_metric_value REAL NOT NULL,
  threshold_value REAL NOT NULL,
  window_start TEXT NOT NULL,
  window_end TEXT NOT NULL,
  acknowledged INTEGER NOT NULL DEFAULT 0,
  acknowledged_at TEXT,
  decision TEXT,
  FOREIGN KEY (model_version_id) REFERENCES model_versions(model_version_id)
);

CREATE TABLE IF NOT EXISTS dashboard_review_log (
  review_id TEXT PRIMARY KEY,
  review_date TEXT NOT NULL,
  reviewer_name TEXT NOT NULL,
  confirmation_statement TEXT NOT NULL
);
