
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "database" / "modelops.db"

COMPARISON_REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "model_comparison_report.json"
BACKTEST_REPORT_PATH = PROJECT_ROOT / "data" / "processed" / "backtesting_report.json"

def get_db_path() -> Path:
    env_path = os.getenv("MODELOPS_DB_PATH")
    if env_path:
        return Path(env_path)
    return DEFAULT_DB_PATH


def get_conn(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def safe_json_loads(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except Exception:
        return value


@st.cache_data(ttl=10)
def load_table(query: str, params: tuple = ()) -> pd.DataFrame:
    db_path = get_db_path()
    with get_conn(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)
    return df


def load_models() -> pd.DataFrame:
    return load_table(
        """
        SELECT
            model_version_id,
            created_at,
            dataset_version_id,
            algorithm,
            feature_list,
            state,
            artifact_path,
            notes
        FROM model_versions
        ORDER BY created_at DESC
        """
    )


def load_metrics() -> pd.DataFrame:
    return load_table(
        """
        SELECT
            evaluation_id,
            model_version_id,
            created_at,
            metric_name,
            metric_value,
            details_json
        FROM evaluation_metrics
        ORDER BY created_at DESC
        """
    )


def load_audit_events() -> pd.DataFrame:
    return load_table(
        """
        SELECT
            event_id,
            created_at,
            event_type,
            entity_type,
            entity_id,
            payload_json
        FROM audit_events
        ORDER BY created_at DESC
        """
    )


def load_approvals() -> pd.DataFrame:
    return load_table(
        """
        SELECT
            decision_id,
            model_version_id,
            decided_at,
            decided_by_role,
            decision_type,
            decision,
            reason_text,
            metrics_snapshot_json
        FROM approval_log
        ORDER BY decided_at DESC
        """
    )


def load_drift_events() -> pd.DataFrame:
    return load_table(
        """
        SELECT
            drift_event_id,
            created_at,
            model_version_id,
            feature_name,
            drift_metric_name,
            drift_metric_value,
            threshold_value,
            window_start,
            window_end,
            acknowledged,
            acknowledged_at,
            decision
        FROM drift_events
        ORDER BY created_at DESC
        """
    )

@st.cache_data(ttl=10)
def load_model_comparison_report() -> dict | None:
    if not COMPARISON_REPORT_PATH.exists():
        return None

    try:
        return json.loads(COMPARISON_REPORT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None


@st.cache_data(ttl=10)
def load_backtesting_report() -> dict | None:
    if not BACKTEST_REPORT_PATH.exists():
        return None

    try:
        return json.loads(BACKTEST_REPORT_PATH.read_text(encoding="utf-8"))
    except Exception:
        return None

def summarize_latest_metrics(metrics_df: pd.DataFrame) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame()

    latest = (
        metrics_df.sort_values("created_at")
        .drop_duplicates(subset=["model_version_id", "metric_name"], keep="last")
        .pivot(index="model_version_id", columns="metric_name", values="metric_value")
        .reset_index()
    )
    latest.columns.name = None
    return latest


def build_model_summary(models_df: pd.DataFrame, metrics_df: pd.DataFrame) -> pd.DataFrame:
    latest_metrics = summarize_latest_metrics(metrics_df)
    if latest_metrics.empty:
        result = models_df.copy()
    else:
        result = models_df.merge(latest_metrics, on="model_version_id", how="left")

    if "feature_list" in result.columns:
        result["feature_list"] = result["feature_list"].apply(safe_json_loads)
        result["feature_count"] = result["feature_list"].apply(
            lambda x: len(x) if isinstance(x, list) else None
        )

    return result

def show_backtesting(report: dict | None) -> None:
    st.subheader("Time-Series Backtesting")

    if not report:
        st.info("No backtesting report found yet.")
        return

    summary = report.get("summary", {})
    windows = report.get("windows", [])

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Strategy", report.get("strategy", "unknown"))
    c2.metric("Windows", summary.get("window_count", 0))
    c3.metric("Mean Accuracy", f"{summary.get('mean_accuracy', 0.0):.3f}")
    c4.metric("Mean Precision", f"{summary.get('mean_precision', 0.0):.3f}")
    c5.metric("Mean F1", f"{summary.get('mean_f1_score', 0.0):.3f}")

    st.divider()

    st.markdown("### Configuration")
    st.json(
        {
            "initial_train_size": report.get("initial_train_size"),
            "test_window_size": report.get("test_window_size"),
            "step_size": report.get("step_size"),
            "feature_columns": report.get("feature_columns"),
        }
    )

    if windows:
        windows_df = pd.DataFrame(windows)

        st.markdown("### Backtesting Windows")
        st.dataframe(windows_df, use_container_width=True)

        metric_choice = st.selectbox(
            "Metric to visualize",
            ["accuracy", "precision", "recall", "f1_score"],
            key="backtesting_metric_choice",
        )

        if metric_choice in windows_df.columns:
            chart_df = windows_df[["window_id", metric_choice]].copy()
            chart_df["window_id"] = chart_df["window_id"].astype(str)
            st.markdown(f"### {metric_choice} by Window")
            st.line_chart(chart_df.set_index("window_id")[metric_choice])

        st.markdown("### Raw Report")
        st.json(report)

def show_overview(models_df: pd.DataFrame, metrics_df: pd.DataFrame, approvals_df: pd.DataFrame, audit_df: pd.DataFrame) -> None:
    st.subheader("System Overview")

    active_count = int((models_df["state"] == "ACTIVE").sum()) if not models_df.empty else 0
    approved_count = int((models_df["state"] == "APPROVED").sum()) if not models_df.empty else 0
    candidate_count = int((models_df["state"] == "CANDIDATE").sum()) if not models_df.empty else 0

    latest_metrics = summarize_latest_metrics(metrics_df)
    latest_active = None
    if not models_df.empty:
        active_rows = models_df[models_df["state"] == "ACTIVE"]
        if not active_rows.empty:
            latest_active = active_rows.sort_values("created_at", ascending=False).iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Models Registered", len(models_df))
    c2.metric("Active Models", active_count)
    c3.metric("Approved Models", approved_count)
    c4.metric("Candidate Models", candidate_count)

    st.divider()

    if latest_active is not None:
        st.markdown("### Current Active Model")
        st.write(f"**Model Version ID:** `{latest_active['model_version_id']}`")
        st.write(f"**Algorithm:** {latest_active['algorithm']}")
        st.write(f"**Dataset Version:** `{latest_active['dataset_version_id']}`")
        st.write(f"**Artifact Path:** `{latest_active['artifact_path']}`")

        if not latest_metrics.empty:
            active_metrics = latest_metrics[
                latest_metrics["model_version_id"] == latest_active["model_version_id"]
            ]
            if not active_metrics.empty:
                row = active_metrics.iloc[0]
                mc1, mc2, mc3 = st.columns(3)
                mc1.metric("Accuracy", f"{row.get('accuracy', float('nan')):.3f}" if pd.notna(row.get('accuracy', None)) else "—")
                mc2.metric("F1 Score", f"{row.get('f1_score', float('nan')):.3f}" if pd.notna(row.get('f1_score', None)) else "—")
                mc3.metric("Precision", f"{row.get('precision', float('nan')):.3f}" if pd.notna(row.get('precision', None)) else "—")
    else:
        st.info("No ACTIVE model found yet.")

    st.divider()
    st.markdown("### Recent Governance Activity")
    recent_events = audit_df.head(10).copy()
    if recent_events.empty:
        st.info("No audit events found.")
    else:
        st.dataframe(recent_events[["created_at", "event_type", "entity_type", "entity_id"]], use_container_width=True)

    st.divider()
    st.markdown("### Recent Approval Decisions")
    if approvals_df.empty:
        st.info("No approval decisions recorded yet.")
    else:
        st.dataframe(
            approvals_df[["decided_at", "model_version_id", "decision_type", "decision", "decided_by_role"]].head(10),
            use_container_width=True,
        )


def show_models(models_df: pd.DataFrame, metrics_df: pd.DataFrame) -> None:
    st.subheader("Model Registry")
    summary_df = build_model_summary(models_df, metrics_df)

    if summary_df.empty:
        st.info("No models found.")
        return

    state_filter = st.multiselect(
        "Filter by state",
        options=sorted(summary_df["state"].dropna().unique().tolist()),
        default=sorted(summary_df["state"].dropna().unique().tolist()),
    )

    filtered = summary_df[summary_df["state"].isin(state_filter)] if state_filter else summary_df

    display_cols = [
        "model_version_id",
        "created_at",
        "dataset_version_id",
        "algorithm",
        "state",
        "accuracy",
        "f1_score",
        "precision",
        "recall",
        "feature_count",
        "artifact_path",
        "notes",
    ]
    display_cols = [c for c in display_cols if c in filtered.columns]
    st.dataframe(filtered[display_cols], use_container_width=True)

    st.markdown("### Model Details")
    selected_model = st.selectbox("Select model version", filtered["model_version_id"].tolist())
    selected_row = filtered[filtered["model_version_id"] == selected_model].iloc[0]

    st.json({
        "model_version_id": selected_row["model_version_id"],
        "created_at": selected_row["created_at"],
        "dataset_version_id": selected_row["dataset_version_id"],
        "algorithm": selected_row["algorithm"],
        "state": selected_row["state"],
        "feature_list": selected_row.get("feature_list"),
        "artifact_path": selected_row["artifact_path"],
        "notes": selected_row["notes"],
    })


def show_metrics(models_df: pd.DataFrame, metrics_df: pd.DataFrame) -> None:
    st.subheader("Evaluation Metrics")

    if metrics_df.empty:
        st.info("No evaluation metrics found.")
        return

    latest_metrics = summarize_latest_metrics(metrics_df)
    st.markdown("### Latest Metrics by Model")
    st.dataframe(latest_metrics, use_container_width=True)

    metric_options = sorted(metrics_df["metric_name"].dropna().unique().tolist())
    metric_name = st.selectbox("Metric to compare", metric_options)

    chart_df = (
        metrics_df[metrics_df["metric_name"] == metric_name]
        .sort_values("created_at")
        .drop_duplicates(subset=["model_version_id"], keep="last")
        [["model_version_id", "metric_value"]]
        .merge(models_df[["model_version_id", "algorithm", "state"]], on="model_version_id", how="left")
    )

    if not chart_df.empty:
        st.markdown(f"### Latest {metric_name} by Model")
        st.bar_chart(chart_df.set_index("model_version_id")["metric_value"])

    st.markdown("### Raw Metric Records")
    st.dataframe(metrics_df, use_container_width=True)


def show_approvals(approvals_df: pd.DataFrame) -> None:
    st.subheader("Approval Decisions")

    if approvals_df.empty:
        st.info("No approval decisions recorded.")
        return

    approvals_df = approvals_df.copy()
    approvals_df["metrics_snapshot_json"] = approvals_df["metrics_snapshot_json"].apply(safe_json_loads)

    st.dataframe(
        approvals_df[
            [
                "decided_at",
                "model_version_id",
                "decision_type",
                "decision",
                "decided_by_role",
                "reason_text",
            ]
        ],
        use_container_width=True,
    )

    selected = st.selectbox("Select approval record", approvals_df["decision_id"].tolist())
    row = approvals_df[approvals_df["decision_id"] == selected].iloc[0]

    st.markdown("### Approval Record Details")
    st.json(
        {
            "decision_id": row["decision_id"],
            "model_version_id": row["model_version_id"],
            "decided_at": row["decided_at"],
            "decided_by_role": row["decided_by_role"],
            "decision_type": row["decision_type"],
            "decision": row["decision"],
            "reason_text": row["reason_text"],
            "metrics_snapshot": row["metrics_snapshot_json"],
        }
    )


def show_audit(audit_df: pd.DataFrame) -> None:
    st.subheader("Audit Events")

    if audit_df.empty:
        st.info("No audit events recorded.")
        return

    audit_df = audit_df.copy()
    audit_df["payload_json"] = audit_df["payload_json"].apply(safe_json_loads)

    event_types = sorted(audit_df["event_type"].dropna().unique().tolist())
    selected_events = st.multiselect("Filter by event type", event_types, default=event_types)

    filtered = audit_df[audit_df["event_type"].isin(selected_events)] if selected_events else audit_df
    st.dataframe(filtered[["created_at", "event_type", "entity_type", "entity_id"]], use_container_width=True)

    st.markdown("### Event Details")
    selected = st.selectbox("Select audit event", filtered["event_id"].tolist())
    row = filtered[filtered["event_id"] == selected].iloc[0]
    st.json(
        {
            "event_id": row["event_id"],
            "created_at": row["created_at"],
            "event_type": row["event_type"],
            "entity_type": row["entity_type"],
            "entity_id": row["entity_id"],
            "payload": row["payload_json"],
        }
    )


def show_drift(drift_df: pd.DataFrame) -> None:
    st.subheader("Drift Events")

    if drift_df.empty:
        st.info("No drift events recorded yet.")
        return

    drift_df = drift_df.copy()
    drift_df["acknowledged"] = drift_df["acknowledged"].map({0: "No", 1: "Yes"}).fillna(drift_df["acknowledged"])

    st.dataframe(
        drift_df[
            [
                "created_at",
                "model_version_id",
                "feature_name",
                "drift_metric_name",
                "drift_metric_value",
                "threshold_value",
                "acknowledged",
                "decision",
            ]
        ],
        use_container_width=True,
    )

def show_explainability(audit_df: pd.DataFrame) -> None:
    st.subheader("Explainability")

    if audit_df.empty:
        st.info("No audit events recorded.")
        return

    explain_df = audit_df[
        audit_df["event_type"].isin(["EXPLANATION_GENERATED", "GLOBAL_EXPLANATION_GENERATED"])
    ].copy()

    if explain_df.empty:
        st.info("No explanation events recorded yet.")
        return

    explain_df["payload_json"] = explain_df["payload_json"].apply(safe_json_loads)

    st.markdown("### Explanation Events")
    st.dataframe(
        explain_df[["created_at", "event_type", "entity_id"]],
        use_container_width=True,
    )

    selected = st.selectbox(
        "Select explanation event",
        explain_df["event_id"].tolist(),
        key="explainability_event_select",
    )

    row = explain_df[explain_df["event_id"] == selected].iloc[0]
    payload = row["payload_json"]

    st.markdown("### Explanation Details")
    st.write(f"**Model Version ID:** `{row['entity_id']}`")
    st.write(f"**Event Type:** {row['event_type']}")
    st.write(f"**Timestamp:** {row['created_at']}")

    if row["event_type"] == "EXPLANATION_GENERATED":
        st.markdown("#### Top Positive Features")
        top_positive = payload.get("top_positive", [])
        if top_positive:
            st.dataframe(pd.DataFrame(top_positive), use_container_width=True)
        else:
            st.info("No top positive features logged.")

        st.markdown("#### Top Negative Features")
        top_negative = payload.get("top_negative", [])
        if top_negative:
            st.dataframe(pd.DataFrame(top_negative), use_container_width=True)
        else:
            st.info("No top negative features logged.")

    elif row["event_type"] == "GLOBAL_EXPLANATION_GENERATED":
        st.markdown("#### Global Top Features")
        top_features = payload.get("top_features", [])
        if top_features:
            top_df = pd.DataFrame(top_features)
            st.dataframe(top_df, use_container_width=True)

            if "importance" in top_df.columns:
                st.bar_chart(top_df.set_index("feature")["importance"])
        else:
            st.info("No top global features logged.")

    st.markdown("#### Raw Payload")
    st.json(payload)

def show_model_comparison(report: dict | None) -> None:
    st.subheader("Three-Model Comparison Workflow")

    if not report:
        st.info("No model comparison report found yet.")
        return

    primary_metric = report.get("primary_metric", "unknown")
    models = report.get("models", [])
    best_model = report.get("best_model")
    promotion_result = report.get("promotion_result")

    st.markdown(f"### Primary Metric: `{primary_metric}`")

    if models:
        models_df = pd.DataFrame(models)

        if primary_metric in models_df.columns:
            models_df["rank"] = models_df[primary_metric].rank(ascending=False, method="dense")
            models_df = models_df.sort_values(["rank", primary_metric], ascending=[True, False])

        display_cols = [
            "rank",
            "algorithm",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "model_version_id",
            "artifact_path",
        ]
        display_cols = [c for c in display_cols if c in models_df.columns]

        st.markdown("### Compared Models")
        st.dataframe(models_df[display_cols], use_container_width=True)

        if primary_metric in models_df.columns:
            st.markdown(f"### {primary_metric} by Model")
            chart_df = models_df[["algorithm", primary_metric]].copy()
            st.bar_chart(chart_df.set_index("algorithm")[primary_metric])

        st.markdown("### Approval Threshold Context")
        st.info("Current governance rule: model must satisfy approval thresholds before activation.")

    if best_model:
        st.markdown("### Best Model Selected")
        st.success(
            f"Best model: {best_model['algorithm']} "
            f"with {primary_metric} = {best_model.get(primary_metric, 0.0):.4f}"
        )
        st.json(best_model)

    if promotion_result:
        st.markdown("### Promotion Result")
        st.json(promotion_result)

        if promotion_result.get("activated") is True:
            st.success("Best model was approved and activated.")
        elif promotion_result.get("approved") is False:
            reason = promotion_result.get("reason", "unknown_reason")
            st.error(f"Best model was blocked by governance: {reason}")
        elif promotion_result.get("activated") is False:
            reason = promotion_result.get("reason", "unknown_reason")
            st.warning(f"Best model was approved but not activated: {reason}")

def main() -> None:
    st.set_page_config(page_title="ModelOps Insight Dashboard", layout="wide")
    st.title("ModelOps Insight Dashboard")

    db_path = get_db_path()
    st.caption(f"Database: {db_path}")

    if not db_path.exists():
        st.error(f"Database not found at: {db_path}")
        st.stop()

    models_df = load_models()
    metrics_df = load_metrics()
    audit_df = load_audit_events()
    approvals_df = load_approvals()
    drift_df = load_drift_events()
    comparison_report = load_model_comparison_report()
    backtesting_report = load_backtesting_report()
    
    tabs = st.tabs([
        "Overview",
        "Models",
        "Metrics",
        "Approvals",
        "Audit Log",
        "Drift",
        "Explainability",
        "Comparison",
        "Backtesting",
    ])

    with tabs[0]:
        show_overview(models_df, metrics_df, approvals_df, audit_df)
    with tabs[1]:
        show_models(models_df, metrics_df)
    with tabs[2]:
        show_metrics(models_df, metrics_df)
    with tabs[3]:
        show_approvals(approvals_df)
    with tabs[4]:
        show_audit(audit_df)
    with tabs[5]:
        show_drift(drift_df)
    with tabs[6]:
        show_explainability(audit_df)
    with tabs[7]:
        show_model_comparison(comparison_report)
    with tabs[8]:
        show_backtesting(backtesting_report)

if __name__ == "__main__":
    main()
