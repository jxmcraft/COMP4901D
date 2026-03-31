"""KS-based drift suspicion, performance monitoring, and confirmation."""

from __future__ import annotations

from collections import deque
from enum import Enum, auto
from typing import Deque, List, Optional

import numpy as np
from scipy.stats import ks_2samp

from anomaly_monitor import config


class _Phase(Enum):
    ACCUM_REF = auto()
    MONITOR = auto()
    PERF_MON = auto()


class DriftDetector:
    """
    Builds a reference batch, then compares recent windows via KS on L2 norms.
    After KS triggers, runs a performance-monitoring window with suppressed logging.
    """

    def __init__(
        self,
        ks_window_size: int = config.KS_WINDOW_SIZE,
        p_thresh: float = config.KS_P_THRESH,
        perf_mon_window: int = config.PERF_MON_WINDOW,
        fpr_thresh: float = config.FPR_THRESH,
        enabled: bool = True,
    ) -> None:
        self.ks_window_size = ks_window_size
        self.p_thresh = p_thresh
        self.perf_mon_window = perf_mon_window
        self.fpr_thresh = fpr_thresh
        self.enabled = enabled

        self._phase = _Phase.ACCUM_REF
        self._ref: List[np.ndarray] = []
        self._recent: Deque[np.ndarray] = deque(maxlen=ks_window_size)
        self._perf_remaining = 0
        self._ks_pending = False
        self._last_ks_p: Optional[float] = None
        self._last_ks_stat: Optional[float] = None
        self._normal_buffer: List[np.ndarray] = []
        self._would_ae = 0
        self._would_pem = 0
        self._perf_total = 0
        self._drift_confirmed = False
        self._degraded: List[str] = []

    def should_suppress_alerts(self) -> bool:
        if not self.enabled:
            return False
        return self._phase == _Phase.PERF_MON

    def is_drift_detected(self) -> bool:
        return self._drift_confirmed

    def consume_drift_event(self) -> bool:
        """Return True once after drift confirmation; clears latch."""
        if self._drift_confirmed:
            self._drift_confirmed = False
            return True
        return False

    def get_degraded_models(self) -> List[str]:
        return list(self._degraded)

    def get_normal_buffer(self) -> List[np.ndarray]:
        return list(self._normal_buffer)

    def clear_degraded(self) -> None:
        self._degraded = []

    def reset_after_adaptation(self) -> None:
        """Reset reference accumulation after fine-tuning."""
        self._phase = _Phase.ACCUM_REF
        self._ref.clear()
        self._recent.clear()
        self._perf_remaining = 0
        self._ks_pending = False
        self._normal_buffer.clear()
        self._would_ae = 0
        self._would_pem = 0
        self._perf_total = 0
        self._last_ks_p = None
        self._last_ks_stat = None

    def update(self, feature_vec: np.ndarray) -> None:
        if not self.enabled:
            return
        fv = np.asarray(feature_vec, dtype=np.float64).ravel()

        if self._phase == _Phase.PERF_MON:
            self._normal_buffer.append(fv.astype(np.float32))
            if len(self._normal_buffer) > config.NORMAL_BUFFER_SIZE:
                self._normal_buffer.pop(0)
            return

        if self._phase == _Phase.ACCUM_REF:
            self._ref.append(fv.copy())
            if len(self._ref) >= self.ks_window_size:
                self._phase = _Phase.MONITOR
            return

        self._recent.append(fv.copy())
        if len(self._recent) < self.ks_window_size:
            return

        ref_norms = np.linalg.norm(np.stack(self._ref, axis=0), axis=1)
        test_norms = np.linalg.norm(np.stack(list(self._recent), axis=0), axis=1)
        stat, p = ks_2samp(ref_norms, test_norms)
        self._last_ks_stat = float(stat)
        self._last_ks_p = float(p)

        if p < self.p_thresh:
            self._ks_pending = True
            self._phase = _Phase.PERF_MON
            self._perf_remaining = self.perf_mon_window
            self._normal_buffer.clear()
            self._would_ae = 0
            self._would_pem = 0
            self._perf_total = 0

    def record_would_alert(self, ae: bool, pem: bool) -> None:
        """During PERF_MON, count threshold crossings without logging."""
        if not self.enabled or self._phase != _Phase.PERF_MON:
            return
        self._perf_total += 1
        if ae:
            self._would_ae += 1
        if pem:
            self._would_pem += 1

    def tick_perf_mon(self) -> None:
        """Call once per window while in PERF_MON to advance window count."""
        if not self.enabled or self._phase != _Phase.PERF_MON:
            return
        self._perf_remaining -= 1
        if self._perf_remaining > 0:
            return
        rate_ae = self._would_ae / max(1, self._perf_total)
        rate_pem = self._would_pem / max(1, self._perf_total)
        self._degraded = []
        if rate_ae > self.fpr_thresh:
            self._degraded.append("ae")
        if rate_pem > self.fpr_thresh:
            self._degraded.append("pem")
        if self._ks_pending and self._degraded:
            self._drift_confirmed = True
        self._ks_pending = False
        self._phase = _Phase.MONITOR

    def get_last_ks(self) -> tuple[Optional[float], Optional[float]]:
        return self._last_ks_stat, self._last_ks_p
