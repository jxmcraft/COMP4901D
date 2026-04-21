"""Summarize SQLite anomaly_logs: latency, throughput, alerts / empirical FAR."""

from __future__ import annotations

import argparse
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np


def _is_alert_truthy(val: Any) -> bool:
    """Normalize SQLite alert flag (INTEGER, TEXT, or legacy BLOB) to bool."""
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, np.integer)):
        return int(val) != 0
    if isinstance(val, float):
        return val != 0.0
    if isinstance(val, str):
        return val.strip().lower() in ("1", "true", "yes", "t")
    if isinstance(val, (bytes, bytearray)):
        b = bytes(val)
        if b in (b"\x00", b""):
            return False
        if b in (b"\x01", b"1", b"T", b"t", b"Y", b"y"):
            return True
        if len(b) == 1:
            return b[0] != 0
        try:
            return int(b.decode("utf-8", errors="ignore").strip() or "0") != 0
        except ValueError:
            return bool(b)
    return bool(val)


def _parse_timestamp(ts: str) -> datetime:
    """Parse DB timestamps produced by db_logger (millisecond precision)."""
    if "." in ts:
        head, frac = ts.split(".", 1)
        frac = (frac + "000000")[:6]
        ts = f"{head}.{frac}"
    return datetime.strptime(ts, "%Y-%m-%d %H:%M:%S.%f")


def _empty_summary(db_path: str) -> dict[str, Any]:
    """Summary when DB is missing rows (consistent keys for CLI / Streamlit)."""
    return {
        "db_path": db_path,
        "rows": 0,
        "alerts": 0,
        "alert_rate_per_window": 0.0,
        "far_per_min_hint": None,
        "latency_ms_mean": None,
        "latency_ms_median": None,
        "latency_ms_p95": None,
        "latency_ms_p99": None,
        "latency_ms_max": None,
        "throughput_windows_per_sec": None,
        "wall_span_s": None,
        "nominal_audio_span_s": None,
        "run_modes": [],
        "deadline_miss_fraction": None,
        "anomaly_score_mean": None,
        "anomaly_score_std": None,
        "anomaly_score_min": None,
        "anomaly_score_max": None,
        "mean_margin": None,
        "mean_margin_normal_only": None,
        "max_consecutive_alerts": None,
        "alert_bursts_ge_3": None,
    }


def _consecutive_alert_stats(alerts: list[bool], k: int = 3) -> tuple[int, int]:
    """Return (max_consecutive_alerts, count of maximal runs with length >= k)."""
    max_run = 0
    bursts = 0
    cur = 0
    for a in alerts:
        if a:
            cur += 1
            max_run = max(max_run, cur)
        else:
            if cur >= k:
                bursts += 1
            cur = 0
    if cur >= k:
        bursts += 1
    max_run = max(max_run, cur)
    return max_run, bursts


def summarize_db(db_path: str, assume_all_normal: bool = False) -> dict[str, Any]:
    """Read anomaly_logs and return summary metrics."""
    path = Path(db_path)
    if not path.is_file():
        raise FileNotFoundError(f"Database not found: {db_path}")

    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        col_names = {row[1] for row in conn.execute("PRAGMA table_info(anomaly_logs)").fetchall()}
        if "run_mode" in col_names:
            sql = (
                "SELECT timestamp, anomaly_score, threshold, is_alert_triggered, processing_time_ms, "
                "COALESCE(run_mode, 'adaptive') AS run_mode FROM anomaly_logs ORDER BY id"
            )
        else:
            sql = (
                "SELECT timestamp, anomaly_score, threshold, is_alert_triggered, processing_time_ms "
                "FROM anomaly_logs ORDER BY id"
            )
        rows = conn.execute(sql).fetchall()

    n = len(rows)
    if n == 0:
        return _empty_summary(db_path)

    alert_flags = [_is_alert_truthy(r["is_alert_triggered"]) for r in rows]
    alerts = sum(1 for a in alert_flags if a)
    latencies = np.array([float(r["processing_time_ms"]) for r in rows], dtype=np.float64)
    scores = np.array([float(r["anomaly_score"]) for r in rows], dtype=np.float64)
    thresholds = np.array([float(r["threshold"]) for r in rows], dtype=np.float64)
    margins = scores - thresholds
    timestamps = [_parse_timestamp(str(r["timestamp"])) for r in rows]
    span = (timestamps[-1] - timestamps[0]).total_seconds()
    if span <= 0:
        span = None
    # For batched/offline replays, log timestamps can be sub-second apart; FAR hint uses nominal audio span.
    nominal_span_s = float(n) * 1.0
    far_denominator_s = max(nominal_span_s, span if span and span > 0 else nominal_span_s)

    if rows and "run_mode" in rows[0].keys():
        modes = sorted({str(r["run_mode"]) for r in rows})
    else:
        modes = ["adaptive"]

    max_consec, bursts_ge_3 = _consecutive_alert_stats(alert_flags, k=3)
    deadline_hits = int(np.sum(latencies > 1000.0))
    normal_mask = np.array([not a for a in alert_flags], dtype=bool)
    mean_margin_normal = float(np.mean(margins[normal_mask])) if normal_mask.any() else None

    out: dict[str, Any] = {
        "db_path": db_path,
        "rows": n,
        "alerts": alerts,
        "alert_rate_per_window": alerts / n,
        "far_per_min_hint": None,
        "latency_ms_mean": float(latencies.mean()),
        "latency_ms_median": float(np.median(latencies)),
        "latency_ms_p95": float(np.percentile(latencies, 95)),
        "latency_ms_p99": float(np.percentile(latencies, 99)),
        "latency_ms_max": float(np.max(latencies)),
        "throughput_windows_per_sec": (n / span) if span and span > 0 else None,
        "wall_span_s": span,
        "nominal_audio_span_s": nominal_span_s,
        "run_modes": modes,
        "deadline_miss_fraction": float(deadline_hits / n),
        "anomaly_score_mean": float(np.mean(scores)),
        "anomaly_score_std": float(np.std(scores)),
        "anomaly_score_min": float(np.min(scores)),
        "anomaly_score_max": float(np.max(scores)),
        "mean_margin": float(np.mean(margins)),
        "mean_margin_normal_only": mean_margin_normal,
        "max_consecutive_alerts": int(max_consec),
        "alert_bursts_ge_3": int(bursts_ge_3),
    }

    if assume_all_normal:
        out["far_per_min_hint"] = (alerts / far_denominator_s) * 60.0

    return out


def _print_summary(label: str, s: dict[str, Any], assume_all_normal: bool) -> None:
    print(f"=== {label} ({s['db_path']}) ===")
    print(f"rows: {s['rows']}")
    if s["rows"] == 0:
        print("(no rows)\n")
        return
    print(f"alerts: {s['alerts']}  (per window: {s['alert_rate_per_window']:.4f})")
    if assume_all_normal and s.get("far_per_min_hint") is not None:
        print(f"empirical FAR hint (if all windows normal): {s['far_per_min_hint']:.4f} alerts/min")
    print(
        f"latency_ms: mean={s['latency_ms_mean']:.2f}  median={s['latency_ms_median']:.2f}  "
        f"p95={s['latency_ms_p95']:.2f}  p99={s['latency_ms_p99']:.2f}  max={s['latency_ms_max']:.2f}"
    )
    if s.get("deadline_miss_fraction") is not None:
        print(f"deadline_miss_frac (>1000ms / 1s chunk): {s['deadline_miss_fraction']:.4f}")
    if s["throughput_windows_per_sec"] is not None:
        print(f"throughput (from log timestamps): {s['throughput_windows_per_sec']:.3f} windows/s")
    else:
        print("throughput (from log timestamps): n/a (single timestamp or zero span)")
    if s.get("nominal_audio_span_s") is not None:
        print(f"nominal_audio_span_s: {s['nominal_audio_span_s']:.1f}")
    print(
        f"alerts_streak: max_consecutive={s.get('max_consecutive_alerts', 'n/a')}  "
        f"bursts_ge_3={s.get('alert_bursts_ge_3', 'n/a')}"
    )
    if s["run_modes"]:
        print(f"run_mode values: {', '.join(s['run_modes'])}")
    print()


def print_model_comparison_table(ae: dict[str, Any], pred: dict[str, Any]) -> None:
    """Side-by-side AE vs predictor replay summaries (PRD Phase 2)."""

    def g(d: dict[str, Any], k: str) -> str:
        v = d.get(k)
        if v is None:
            return "n/a"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    print("=== autoencoder vs predictor (same WAV / duration) ===")
    print(f"{'metric':<28} {'autoencoder':>14} {'predictor':>14}")
    print("-" * 58)
    print(f"{'windows':<28} {g(ae, 'rows'):>14} {g(pred, 'rows'):>14}")
    print(f"{'alerts':<28} {g(ae, 'alerts'):>14} {g(pred, 'alerts'):>14}")
    print(
        f"{'throughput_win_per_s':<28} {g(ae, 'throughput_windows_per_sec'):>14} "
        f"{g(pred, 'throughput_windows_per_sec'):>14}"
    )
    print(f"{'latency_p50_ms':<28} {g(ae, 'latency_ms_median'):>14} {g(pred, 'latency_ms_median'):>14}")
    print(f"{'latency_p95_ms':<28} {g(ae, 'latency_ms_p95'):>14} {g(pred, 'latency_ms_p95'):>14}")
    print(f"{'latency_p99_ms':<28} {g(ae, 'latency_ms_p99'):>14} {g(pred, 'latency_ms_p99'):>14}")
    print(f"{'deadline_miss_frac':<28} {g(ae, 'deadline_miss_fraction'):>14} {g(pred, 'deadline_miss_fraction'):>14}")
    print(f"{'max_consec_alerts':<28} {g(ae, 'max_consecutive_alerts'):>14} {g(pred, 'max_consecutive_alerts'):>14}")
    print()


def print_adaptive_vs_static_table(adaptive: dict[str, Any], static: dict[str, Any]) -> None:
    """Print a compact comparison table for reports (PRD Phase 3)."""
    print("=== comparison: first (--db) vs second (--compare-db) ===")
    print(
        f"{'metric':<28} {'--db':>14} {'--compare-db':>14}"
    )
    print("-" * 58)

    def g(d: dict[str, Any], k: str) -> str:
        v = d.get(k)
        if v is None:
            return "n/a"
        if isinstance(v, float):
            return f"{v:.4f}"
        return str(v)

    print(f"{'windows':<28} {g(adaptive, 'rows'):>14} {g(static, 'rows'):>14}")
    print(f"{'alerts':<28} {g(adaptive, 'alerts'):>14} {g(static, 'alerts'):>14}")
    print(f"{'throughput_win_per_s':<28} {g(adaptive, 'throughput_windows_per_sec'):>14} {g(static, 'throughput_windows_per_sec'):>14}")
    print(f"{'latency_p50_ms':<28} {g(adaptive, 'latency_ms_median'):>14} {g(static, 'latency_ms_median'):>14}")
    print(f"{'latency_p95_ms':<28} {g(adaptive, 'latency_ms_p95'):>14} {g(static, 'latency_ms_p95'):>14}")
    print(f"{'latency_p99_ms':<28} {g(adaptive, 'latency_ms_p99'):>14} {g(static, 'latency_ms_p99'):>14}")
    print(f"{'deadline_miss_frac':<28} {g(adaptive, 'deadline_miss_fraction'):>14} {g(static, 'deadline_miss_fraction'):>14}")
    print(f"{'max_consec_alerts':<28} {g(adaptive, 'max_consecutive_alerts'):>14} {g(static, 'max_consecutive_alerts'):>14}")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize anomaly_logs SQLite metrics.")
    parser.add_argument("--db", required=True, help="Path to SQLite DB (e.g. logs.db).")
    parser.add_argument("--label", type=str, default=None, help="Optional heading label.")
    parser.add_argument(
        "--assume-all-normal",
        action="store_true",
        help="Treat every window as normal-labeled for an empirical FAR hint (alerts/min).",
    )
    parser.add_argument(
        "--compare-db",
        type=str,
        default=None,
        help="Second DB (e.g. static baseline run) to print a side-by-side table vs --db.",
    )
    args = parser.parse_args()

    primary = summarize_db(args.db, assume_all_normal=args.assume_all_normal)
    _print_summary(args.label or "primary", primary, args.assume_all_normal)

    if args.compare_db:
        secondary = summarize_db(args.compare_db, assume_all_normal=args.assume_all_normal)
        _print_summary(args.label or "comparison", secondary, args.assume_all_normal)
        print_adaptive_vs_static_table(primary, secondary)


if __name__ == "__main__":
    main()
