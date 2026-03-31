import sqlite3
import os
from datetime import datetime

class DBLogger:
    def __init__(self, db_path='logs.db'):
        self.db_path = db_path
        self._initialize_db()

    def _initialize_db(self):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS anomaly_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                anomaly_score REAL NOT NULL,
                threshold REAL NOT NULL,
                is_alert_triggered BOOLEAN NOT NULL,
                processing_time_ms REAL
            )
        ''')
        conn.commit()
        conn.close()

    def log_event(self, score, threshold, is_alert, processing_time_ms):
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        
        cursor.execute('''
            INSERT INTO anomaly_logs 
            (timestamp, anomaly_score, threshold, is_alert_triggered, processing_time_ms)
            VALUES (?, ?, ?, ?, ?)
        ''', (timestamp, score, threshold, is_alert, processing_time_ms))
        
        conn.commit()
        conn.close()

        # If it's an anomaly, also print strongly to the console
        if is_alert:
            print(f"\n[!] ANOMALY DETECTED at {timestamp} - Score: {score:.4f} (Threshold: {threshold:.4f})\n")
