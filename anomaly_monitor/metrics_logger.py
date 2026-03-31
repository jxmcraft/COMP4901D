"""Periodic throughput, latency, and FAR: frequent SQLite rows, rarer console lines."""

from __future__ import annotations

import sqlite3
import time
from pathlib import Path

from anomaly_monitor import config


class MetricsLogger:
    def __init__(self, db_path: str | Path = config.DB_PATH) -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        now = time.time()
        self._last_db_write = now
        self._last_print = now
        self._db_interval_start = now
        self._print_interval_start = now

        # Buckets for DB interval (e.g. 1 s)
        self._wc_db = 0
        self._lat_sum_db = 0.0
        self._alerts_ae_db = 0
        self._alerts_pem_db = 0

        # Buckets for console interval (e.g. 10 s)
        self._window_count = 0
        self._latency_sum = 0.0
        self._alerts_ae = 0
        self._alerts_pem = 0

    def close(self) -> None:
        self._conn.close()

    def record_window(self, latency_s: float) -> None:
        self._window_count += 1
        self._latency_sum += latency_s
        self._wc_db += 1
        self._lat_sum_db += latency_s

    def record_alert(self, model: str) -> None:
        if model == "ae":
            self._alerts_ae += 1
            self._alerts_ae_db += 1
        elif model == "pem":
            self._alerts_pem += 1
            self._alerts_pem_db += 1

    def _flush_db(self, now: float, force: bool) -> None:
        if not force and (now - self._last_db_write) < config.METRICS_DB_INTERVAL_SEC:
            return
        elapsed = max(now - self._db_interval_start, 1e-6)
        interval_min = elapsed / 60.0
        wps = self._wc_db / elapsed
        lat = self._lat_sum_db / max(1, self._wc_db)
        far_ae = self._alerts_ae_db / interval_min
        far_pem = self._alerts_pem_db / interval_min
        self._conn.execute(
            """INSERT INTO metrics (ts, throughput_wps, latency_s, far_ae_per_min, far_pem_per_min)
            VALUES (?, ?, ?, ?, ?)""",
            (now, wps, lat, far_ae, far_pem),
        )
        self._conn.commit()
        self._wc_db = 0
        self._lat_sum_db = 0.0
        self._alerts_ae_db = 0
        self._alerts_pem_db = 0
        self._db_interval_start = now
        self._last_db_write = now

    def _flush_print(self, now: float, force: bool) -> None:
        if not force and (now - self._last_print) < config.METRICS_PRINT_INTERVAL_SEC:
            return
        elapsed = max(now - self._print_interval_start, 1e-6)
        interval_min = elapsed / 60.0
        wps = self._window_count / elapsed
        lat = self._latency_sum / max(1, self._window_count)
        far_ae = self._alerts_ae / interval_min
        far_pem = self._alerts_pem / interval_min
        print(
            f"[{time.strftime('%H:%M:%S')}] Throughput: {wps:.2f} win/s | "
            f"Latency: {lat:.4f} s | FAR (AE): {far_ae:.2f} /min | FAR (PEM): {far_pem:.2f} /min"
        )
        self._window_count = 0
        self._latency_sum = 0.0
        self._alerts_ae = 0
        self._alerts_pem = 0
        self._print_interval_start = now
        self._last_print = now

    def maybe_log(self, force: bool = False) -> None:
        now = time.time()
        self._flush_db(now, force)
        self._flush_print(now, force)
