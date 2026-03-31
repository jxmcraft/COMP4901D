"""Adaptive thresholds, SQLite logging for inferences and alerts."""

from __future__ import annotations

import sqlite3
import time
from collections import deque
from pathlib import Path
from typing import Deque, List, Optional, Tuple

from anomaly_monitor import config


class AlertManager:
    def __init__(
        self,
        db_path: str | Path = config.DB_PATH,
        threshold_window: int = config.THRESH_WINDOW,
        threshold_sigma: float = config.THRESH_SIGMA,
    ) -> None:
        self.db_path = str(db_path)
        self.threshold_window = threshold_window
        self.threshold_sigma = threshold_sigma
        self._ae_scores: Deque[float] = deque(maxlen=threshold_window)
        self._pem_scores: Deque[float] = deque(maxlen=threshold_window)
        self._fixed_ae_thr: Optional[float] = None
        self._fixed_pem_thr: Optional[float] = None
        self._baseline_mode = False
        self._conn = sqlite3.connect(self.db_path)
        self._init_schema()

    def set_baseline_mode(self, fixed: bool) -> None:
        self._baseline_mode = fixed

    def calibrate_fixed_thresholds(self, ae_scores: List[float], pem_scores: List[float]) -> None:
        """Set fixed thresholds from initial normal scores (mean + sigma * std)."""
        if not ae_scores or not pem_scores:
            return
        import numpy as np

        a = np.array(ae_scores)
        p = np.array(pem_scores)
        self._fixed_ae_thr = float(np.mean(a) + self.threshold_sigma * np.std(a))
        self._fixed_pem_thr = float(np.mean(p) + self.threshold_sigma * np.std(p))

    def _init_schema(self) -> None:
        c = self._conn.cursor()
        c.execute(
            """CREATE TABLE IF NOT EXISTS inferences (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            window_id INTEGER,
            ts REAL,
            ae_score REAL,
            pem_score REAL,
            ae_threshold REAL,
            pem_threshold REAL,
            ae_alert INTEGER,
            pem_alert INTEGER
        )"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS alerts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            window_id INTEGER,
            ts REAL,
            model_name TEXT,
            score REAL,
            threshold REAL
        )"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS drift_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL,
            ks_stat REAL,
            ks_p REAL,
            affected_models TEXT,
            action TEXT
        )"""
        )
        c.execute(
            """CREATE TABLE IF NOT EXISTS metrics (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts REAL,
            throughput_wps REAL,
            latency_s REAL,
            far_ae_per_min REAL,
            far_pem_per_min REAL
        )"""
        )
        self._conn.commit()
        try:
            self._conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.Error:
            pass

    def close(self) -> None:
        self._conn.close()

    def reset_threshold_buffers(self) -> None:
        self._ae_scores.clear()
        self._pem_scores.clear()

    def _thresholds(self) -> Tuple[float, float]:
        import numpy as np

        if self._baseline_mode and self._fixed_ae_thr is not None and self._fixed_pem_thr is not None:
            return self._fixed_ae_thr, self._fixed_pem_thr
        if len(self._ae_scores) < 2:
            ae_t = float("inf")
        else:
            a = np.array(self._ae_scores)
            ae_t = float(np.mean(a) + self.threshold_sigma * np.std(a))
        if len(self._pem_scores) < 2:
            pem_t = float("inf")
        else:
            p = np.array(self._pem_scores)
            pem_t = float(np.mean(p) + self.threshold_sigma * np.std(p))
        return ae_t, pem_t

    def process(
        self,
        window_id: int,
        ae_score: float,
        pem_score: float,
        suppress_logging: bool,
    ) -> Tuple[bool, bool, float, float]:
        if not self._baseline_mode:
            self._ae_scores.append(ae_score)
            self._pem_scores.append(pem_score)
        ae_thr, pem_thr = self._thresholds()
        ae_alert = ae_score > ae_thr if ae_thr != float("inf") else False
        pem_alert = pem_score > pem_thr if pem_thr != float("inf") else False

        ts = time.time()
        if not suppress_logging:
            self._conn.execute(
                """INSERT INTO inferences
                (window_id, ts, ae_score, pem_score, ae_threshold, pem_threshold, ae_alert, pem_alert)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    window_id,
                    ts,
                    ae_score,
                    pem_score,
                    ae_thr,
                    pem_thr,
                    int(ae_alert),
                    int(pem_alert),
                ),
            )
            if ae_alert:
                self._conn.execute(
                    "INSERT INTO alerts (window_id, ts, model_name, score, threshold) VALUES (?, ?, ?, ?, ?)",
                    (window_id, ts, "ae", ae_score, ae_thr),
                )
            if pem_alert:
                self._conn.execute(
                    "INSERT INTO alerts (window_id, ts, model_name, score, threshold) VALUES (?, ?, ?, ?, ?)",
                    (window_id, ts, "pem", pem_score, pem_thr),
                )
            self._conn.commit()

        return ae_alert, pem_alert, ae_thr, pem_thr

    def log_drift_event(
        self,
        ks_stat: float,
        ks_p: float,
        affected_models: str,
        action: str,
    ) -> None:
        self._conn.execute(
            "INSERT INTO drift_events (ts, ks_stat, ks_p, affected_models, action) VALUES (?, ?, ?, ?, ?)",
            (time.time(), ks_stat, ks_p, affected_models, action),
        )
        self._conn.commit()
