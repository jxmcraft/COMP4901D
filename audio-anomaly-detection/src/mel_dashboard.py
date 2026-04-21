"""Streamlit: mel-pipeline SQLite logs — KPIs, charts, optional DB compare (PRD §9.1)."""

from __future__ import annotations

import io
import sqlite3
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from metrics_report import _is_alert_truthy, summarize_db


def _table_names(conn: sqlite3.Connection) -> set[str]:
    rows = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    return {r[0] for r in rows}


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {r[1] for r in rows}


def load_anomaly_logs(db_path: str) -> pd.DataFrame:
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    with sqlite3.connect(path) as conn:
        if "anomaly_logs" not in _table_names(conn):
            raise ValueError("Table 'anomaly_logs' not found in this database.")
        cols = _table_columns(conn, "anomaly_logs")
        base = (
            "id, timestamp, anomaly_score, threshold, is_alert_triggered, processing_time_ms"
        )
        if "run_mode" in cols:
            sql = f"SELECT {base}, run_mode FROM anomaly_logs ORDER BY id"
        else:
            sql = f"SELECT {base} FROM anomaly_logs ORDER BY id"

        df = pd.read_sql_query(sql, conn)

    df["window_idx"] = range(len(df))
    df["is_alert_triggered"] = df["is_alert_triggered"].map(_is_alert_truthy)
    df["margin"] = df["anomaly_score"] - df["threshold"]
    df["cumulative_alerts"] = df["is_alert_triggered"].astype(int).cumsum()

    ts = pd.to_datetime(df["timestamp"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce")
    if ts.isna().all():
        ts = pd.to_datetime(df["timestamp"], errors="coerce")
    df["ts"] = ts
    if df["ts"].notna().sum() >= max(1, len(df) // 2):
        df["x_axis"] = df["ts"]
        df["x_label"] = "Time (parsed from log)"
    else:
        df["x_axis"] = df["window_idx"]
        df["x_label"] = "Window index (timestamps not fully parseable)"

    return df


def _fmt_metric(v: Any, *, decimals: int = 4) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{decimals}f}"
    return str(v)


def _comparison_table(primary: dict[str, Any], secondary: dict[str, Any]) -> pd.DataFrame:
    keys = [
        ("windows", "rows"),
        ("alerts", "alerts"),
        ("alert_rate / window", "alert_rate_per_window"),
        ("latency p50 (ms)", "latency_ms_median"),
        ("latency p95 (ms)", "latency_ms_p95"),
        ("latency p99 (ms)", "latency_ms_p99"),
        ("latency max (ms)", "latency_ms_max"),
        ("deadline miss frac", "deadline_miss_fraction"),
        ("throughput (win/s)", "throughput_windows_per_sec"),
        ("FAR hint (/min)", "far_per_min_hint"),
        ("max consec. alerts", "max_consecutive_alerts"),
        ("bursts (len>=3)", "alert_bursts_ge_3"),
        ("mean margin", "mean_margin"),
    ]
    rows_out: list[dict[str, Any]] = []
    for label, k in keys:
        a, b = primary.get(k), secondary.get(k)
        if k == "far_per_min_hint":
            rows_out.append(
                {
                    "metric": label,
                    "primary": _fmt_metric(a, decimals=4) if a is not None else "n/a",
                    "compare": _fmt_metric(b, decimals=4) if b is not None else "n/a",
                }
            )
        elif isinstance(a, float) or isinstance(b, float):
            rows_out.append(
                {
                    "metric": label,
                    "primary": _fmt_metric(a) if a is not None else "n/a",
                    "compare": _fmt_metric(b) if b is not None else "n/a",
                }
            )
        else:
            rows_out.append({"metric": label, "primary": str(a) if a is not None else "n/a", "compare": str(b) if b is not None else "n/a"})
    return pd.DataFrame(rows_out)


def main() -> None:
    st.set_page_config(page_title="Mel pipeline monitor", layout="wide", initial_sidebar_state="expanded")

    if "sv_db" not in st.session_state:
        st.session_state.sv_db = "logs.db"
        st.session_state.sv_cmp = ""
        st.session_state.sv_as = False

    with st.sidebar:
        st.header("Data source")
        with st.form("load_form"):
            db_input = st.text_input(
                "Primary SQLite path",
                value=st.session_state.sv_db,
                help="Relative to cwd; run from audio-anomaly-detection/",
            )
            cmp_input = st.text_input(
                "Compare SQLite (optional)",
                value=st.session_state.sv_cmp,
                help="Second DB for side-by-side summary (e.g. static baseline).",
            )
            assume = st.checkbox(
                "Assume all windows normal",
                value=st.session_state.sv_as,
                help="Enables empirical FAR hint in KPIs (see PRD §9.1).",
            )
            submitted = st.form_submit_button("Load / refresh")
        if submitted:
            st.session_state.sv_db = db_input.strip() or "logs.db"
            st.session_state.sv_cmp = cmp_input.strip()
            st.session_state.sv_as = assume
        st.divider()
        st.caption("Paths: `logs.db`, `logs_predictor.db`, replay `*_replay*.db`")
        st.caption("Metric definitions: repository **PRD.md** — **§9.1 Metrics catalogue**.")

    db_path = st.session_state.sv_db
    cmp_path = st.session_state.sv_cmp
    assume_all_normal = st.session_state.sv_as

    st.title("Mel pipeline monitor")
    st.caption(
        "Log-mel → model → adaptive threshold → `anomaly_logs`. One row per **1 s** window. "
        "KPIs match `python src/metrics_report.py`."
    )

    try:
        summary = summarize_db(db_path, assume_all_normal=assume_all_normal)
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()
    except (sqlite3.Error, OSError, ValueError) as e:
        st.error(f"Could not summarize database: {e}")
        st.stop()

    summary_b: dict[str, Any] | None = None
    if cmp_path:
        p = Path(cmp_path)
        if p.is_file():
            try:
                summary_b = summarize_db(cmp_path, assume_all_normal=assume_all_normal)
            except (sqlite3.Error, OSError, ValueError) as e:
                st.warning(f"Compare DB could not be read: {e}")
        else:
            st.warning(f"Compare DB not found: {cmp_path}")

    tab_ov, tab_score, tab_lat, tab_al, tab_data = st.tabs(
        ["Overview", "Scores & threshold", "Latency", "Alerts", "Data"]
    )

    with tab_ov:
        st.subheader("What you are looking at")
        st.markdown(
            """
- **Pipeline:** each row is one **1 s** chunk: feature extraction → model score → `AdaptiveThreshold` → alert flag + `processing_time_ms`.
- **Score vs threshold:** when score **exceeds** threshold, `is_alert_triggered` is set (see charts for dynamics).
- **Deadline miss:** fraction of windows with processing time **> 1000 ms** (may miss strict real-time pacing for 1 Hz chunks).
- **FAR hint:** only meaningful if you enable *Assume all windows normal* **and** the audio was actually normal-only.
            """
        )

        if summary["rows"] == 0:
            st.warning("No rows in `anomaly_logs` for the primary DB.")
        else:
            m = summary
            r1 = st.columns(4)
            r1[0].metric("Windows", m["rows"])
            r1[1].metric("Alerts", m["alerts"])
            r1[2].metric("Alert rate / win", _fmt_metric(m["alert_rate_per_window"]))
            r1[3].metric(
                "FAR hint (/min)" if assume_all_normal else "FAR hint (off)",
                _fmt_metric(m.get("far_per_min_hint"), decimals=4)
                if assume_all_normal
                else "enable checkbox",
            )

            r2 = st.columns(4)
            r2[0].metric("Latency p50 (ms)", _fmt_metric(m["latency_ms_median"], decimals=2))
            r2[1].metric("Latency p95 (ms)", _fmt_metric(m["latency_ms_p95"], decimals=2))
            r2[2].metric("Latency p99 (ms)", _fmt_metric(m["latency_ms_p99"], decimals=2))
            r2[3].metric("Latency max (ms)", _fmt_metric(m["latency_ms_max"], decimals=2))

            r3 = st.columns(4)
            r3[0].metric("Deadline miss frac", _fmt_metric(m.get("deadline_miss_fraction"), decimals=4))
            r3[1].metric("Throughput (win/s)", _fmt_metric(m.get("throughput_windows_per_sec"), decimals=3))
            r3[2].metric("Nominal audio (s)", _fmt_metric(m.get("nominal_audio_span_s"), decimals=1))
            r3[3].metric("Wall span (s)", _fmt_metric(m.get("wall_span_s"), decimals=3))

            r4 = st.columns(4)
            r4[0].metric("Max consec. alerts", m.get("max_consecutive_alerts", "n/a"))
            r4[1].metric("Bursts (len≥3)", m.get("alert_bursts_ge_3", "n/a"))
            r4[2].metric("Mean margin", _fmt_metric(m.get("mean_margin"), decimals=3))
            r4[3].metric("Mean margin (non-alert)", _fmt_metric(m.get("mean_margin_normal_only"), decimals=3))

            if m.get("run_modes"):
                st.caption("run_mode: " + ", ".join(str(x) for x in m["run_modes"]))

        if summary_b is not None:
            st.subheader("Primary vs compare")
            st.dataframe(_comparison_table(summary, summary_b), use_container_width=True, hide_index=True)

    # Load frame for charts (only if we have rows)
    df: pd.DataFrame | None = None
    if summary["rows"] > 0:
        try:
            df = load_anomaly_logs(db_path)
        except (FileNotFoundError, ValueError, sqlite3.Error, OSError) as e:
            st.error(f"Could not load rows for charts: {e}")
            df = None

    with tab_score:
        if df is None or df.empty:
            st.info("Load a database with rows to see charts.")
        else:
            x_label = df["x_label"].iloc[0]
            st.markdown(f"**{x_label}** — score & threshold")
            st.line_chart(df.set_index("x_axis")[["anomaly_score", "threshold"]])
            st.markdown("**Margin** (score − threshold; positive means above threshold)")
            st.line_chart(df.set_index("x_axis")[["margin"]])

    with tab_lat:
        if df is None or df.empty:
            st.info("No data.")
        else:
            st.markdown("**Processing time (ms)** per window — reference line at **1000 ms** (1 s chunk budget).")
            lat_df = df[["window_idx", "processing_time_ms"]].set_index("window_idx")
            st.line_chart(lat_df)
            st.caption(
                f"Deadline misses: {(df['processing_time_ms'] > 1000).sum()} / {len(df)} "
                f"({(df['processing_time_ms'] > 1000).mean():.2%})"
            )

    with tab_al:
        if df is None or df.empty:
            st.info("No data.")
        else:
            st.markdown("**Cumulative alerts**")
            st.line_chart(df.set_index("x_axis")[["cumulative_alerts"]])
            alerts_only = df[df["is_alert_triggered"]]
            if not alerts_only.empty:
                st.markdown("**Alert events** (window vs score)")
                alert_plot = alerts_only[["window_idx", "anomaly_score"]].rename(
                    columns={"window_idx": "window", "anomaly_score": "score_at_alert"}
                )
                st.scatter_chart(alert_plot, x="window", y="score_at_alert", size=40)
            else:
                st.info("No alerts in this log.")

    with tab_data:
        if df is None or df.empty:
            st.info("No rows to export.")
        else:
            show_cols = [
                c
                for c in [
                    "id",
                    "timestamp",
                    "anomaly_score",
                    "threshold",
                    "margin",
                    "is_alert_triggered",
                    "processing_time_ms",
                    "cumulative_alerts",
                    "run_mode",
                ]
                if c in df.columns
            ]
            st.dataframe(df[show_cols].tail(100), use_container_width=True)
            csv_buf = io.StringIO()
            df[show_cols].to_csv(csv_buf, index=False)
            st.download_button(
                "Download CSV (shown columns, all rows)",
                data=csv_buf.getvalue().encode("utf-8"),
                file_name=f"{Path(db_path).stem}_anomaly_logs_export.csv",
                mime="text/csv",
            )


if __name__ == "__main__":
    main()
