import sqlite3
from datetime import datetime


CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS anomaly_logs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp TEXT NOT NULL,
    anomaly_score REAL NOT NULL,
    threshold REAL NOT NULL,
    is_alert_triggered BOOLEAN NOT NULL,
    processing_time_ms REAL,
    run_mode TEXT DEFAULT 'adaptive'
)
"""


class DBLogger:
    """Persist pipeline scores and alerts to SQLite."""

    def __init__(self, db_path: str = "logs.db") -> None:
        self.db_path = db_path
        self._initialize_db()

    def _initialize_db(self) -> None:
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(CREATE_TABLE_SQL)
            self._ensure_run_mode_column(conn)
            conn.commit()

    @staticmethod
    def _ensure_run_mode_column(conn: sqlite3.Connection) -> None:
        rows = conn.execute("PRAGMA table_info(anomaly_logs)").fetchall()
        col_names = {row[1] for row in rows}
        if "run_mode" not in col_names:
            conn.execute("ALTER TABLE anomaly_logs ADD COLUMN run_mode TEXT DEFAULT 'adaptive'")

    def log_event(
        self,
        score: float,
        threshold: float,
        is_alert: bool,
        processing_time_ms: float,
        run_mode: str = "adaptive",
    ) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        with sqlite3.connect(self.db_path) as conn:
            self._ensure_run_mode_column(conn)
            conn.execute(
                """
                INSERT INTO anomaly_logs
                (timestamp, anomaly_score, threshold, is_alert_triggered, processing_time_ms, run_mode)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (timestamp, score, threshold, is_alert, processing_time_ms, run_mode),
            )
            conn.commit()

        if is_alert:
            print(
                f"\n[!] ANOMALY DETECTED at {timestamp} - "
                f"Score: {score:.4f} (Threshold: {threshold:.4f})\n"
            )
