"""CLI orchestration: train/load models, stream audio, drift adaptation, metrics."""

from __future__ import annotations

import argparse
import errno
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch

from mfcc_pipeline import config
from mfcc_pipeline.adaptation import Adaptation
from mfcc_pipeline.alert_manager import AlertManager
from mfcc_pipeline.audio_capture import AudioCapture
from mfcc_pipeline.drift_detector import DriftDetector
from mfcc_pipeline.feature_extractor import FeatureExtractor
from mfcc_pipeline.inference_engine import InferenceEngine
from mfcc_pipeline.metrics_logger import MetricsLogger
from mfcc_pipeline.online_updates import OnlineUpdateConfig, OnlineUpdateManager
from mfcc_pipeline.models import (
    Autoencoder,
    PredictionModel,
    load_model,
    save_model,
    train_autoencoder,
    train_prediction_model,
)


def _save_norm(path: Path, ex: FeatureExtractor) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if ex._sum is None or ex._sum_sq is None:
        np.savez(path, count=0)
        return
    np.savez(
        path,
        sum=ex._sum,
        sum_sq=ex._sum_sq,
        count=ex._count,
    )


def _load_norm(path: Path, ex: FeatureExtractor) -> None:
    if not path.exists():
        return
    z = np.load(path, allow_pickle=False)
    if int(z["count"]) == 0:
        ex.reset_norm()
        return
    ex._sum = z["sum"].astype(np.float64).copy()
    ex._sum_sq = z["sum_sq"].astype(np.float64).copy()
    ex._count = int(z["count"])


def _collect_training_features(
    capture: AudioCapture,
    extractor: FeatureExtractor,
    num_windows: int,
) -> np.ndarray:
    rows: List[np.ndarray] = []
    for _ in range(num_windows):
        w = capture.get_window()
        if w is None:
            break
        raw = extractor.extract(w)
        rows.append(raw)
    if not rows:
        raise RuntimeError("No audio windows collected for training")
    feats = np.stack(rows, axis=0)
    for i in range(len(rows)):
        extractor.update_norm(rows[i])
    return feats


def _normalise_all(extractor: FeatureExtractor, feats: np.ndarray) -> np.ndarray:
    return np.stack([extractor.normalise(feats[i]) for i in range(len(feats))], axis=0)


def train_models_from_wav(
    wav_path: Path,
    model_dir: Path,
    device: torch.device,
    force_train: bool,
) -> Tuple[Autoencoder, PredictionModel, FeatureExtractor]:
    model_dir.mkdir(parents=True, exist_ok=True)
    ae_path = model_dir / "ae.pt"
    pem_path = model_dir / "pem.pt"
    norm_path = model_dir / "norm.npz"

    capture = AudioCapture(file_path=str(wav_path), use_mic=False)
    capture.start()
    extractor = FeatureExtractor()
    try:
        feats_raw = _collect_training_features(
            capture, extractor, config.TRAIN_WINDOWS
        )
    finally:
        capture.close()

    feats_n = _normalise_all(extractor, feats_raw)

    ae = Autoencoder()
    pem = PredictionModel()
    if (
        not force_train
        and ae_path.exists()
        and pem_path.exists()
        and norm_path.exists()
    ):
        load_model(ae, ae_path, device)
        load_model(pem, pem_path, device)
        _load_norm(norm_path, extractor)
        return ae, pem, extractor

    train_autoencoder(ae, feats_n, epochs=40, lr=1e-3, device=device)
    train_prediction_model(
        pem, feats_n, history=config.PEM_HISTORY, epochs=40, lr=1e-3, device=device
    )
    save_model(ae, ae_path)
    save_model(pem, pem_path)
    _save_norm(norm_path, extractor)
    return ae, pem, extractor


def load_models_from_dir(
    model_dir: Path,
    device: torch.device,
) -> Tuple[Autoencoder, PredictionModel, FeatureExtractor]:
    ae_path = model_dir / "ae.pt"
    pem_path = model_dir / "pem.pt"
    norm_path = model_dir / "norm.npz"
    if not ae_path.exists() or not pem_path.exists():
        raise FileNotFoundError(f"Missing models under {model_dir}; train with --wav first.")
    ae = Autoencoder()
    pem = PredictionModel()
    load_model(ae, ae_path, device)
    load_model(pem, pem_path, device)
    ex = FeatureExtractor()
    _load_norm(norm_path, ex)
    return ae, pem, ex


def _calibrate_baseline(
    capture: AudioCapture,
    extractor: FeatureExtractor,
    engine: InferenceEngine,
    n: int,
) -> Tuple[List[float], List[float]]:
    ae_list: List[float] = []
    pem_list: List[float] = []
    for _ in range(n):
        w = capture.get_window()
        if w is None:
            break
        raw = extractor.extract(w)
        vec = extractor.normalise(raw)
        ae_s, pem_s = engine.compute_scores(vec)
        ae_list.append(ae_s)
        pem_list.append(pem_s)
        if len(ae_list) >= config.BURN_IN_WINDOWS:
            extractor.update_norm(raw)
    return ae_list, pem_list


def run_loop(
    wav_path: Optional[Path],
    use_mic: bool,
    threshold_adaptation: bool,
    online_updates: bool,
    online_update_config: OnlineUpdateConfig,
    max_windows: Optional[int],
    db_path: Path,
    model_dir: Path,
    device: torch.device,
    force_train: bool,
    wall_clock: bool = False,
) -> None:
    if use_mic and wav_path is None:
        ae, pem, extractor_fit = load_models_from_dir(model_dir, device)
    else:
        if wav_path is None:
            raise ValueError("--wav is required unless models exist and --mic is used alone")
        ae, pem, extractor_fit = train_models_from_wav(
            wav_path, model_dir, device, force_train
        )

    extractor = FeatureExtractor()
    extractor._sum = extractor_fit._sum
    extractor._sum_sq = extractor_fit._sum_sq
    extractor._count = extractor_fit._count

    engine = InferenceEngine(ae, pem, device=device)
    drift = DriftDetector(enabled=threshold_adaptation or online_updates)
    alerts = AlertManager(db_path=db_path)
    metrics = MetricsLogger(db_path=db_path)
    adapt = Adaptation(ae, pem, device=device)
    online_update_mgr = (
        OnlineUpdateManager(ae, pem, device=device, config_=online_update_config)
        if online_updates
        else None
    )

    if not threshold_adaptation:
        alerts.set_baseline_mode(True)
        # WAV: use a dedicated capture for calibration so the main stream still starts at file start.
        if wav_path and not use_mic:
            cal_cap = AudioCapture(file_path=str(wav_path), use_mic=False)
            cal_cap.start()
            try:
                ae_cal, pem_cal = _calibrate_baseline(
                    cal_cap, extractor, engine, config.THRESH_WINDOW
                )
            finally:
                cal_cap.close()
        else:
            ae_cal, pem_cal = [], []
        alerts.calibrate_fixed_thresholds(ae_cal, pem_cal)
        engine.reset_history()

    capture = AudioCapture(
        file_path=str(wav_path) if wav_path and not use_mic else None,
        use_mic=use_mic,
    )
    capture.start()

    if not threshold_adaptation and use_mic:
        ae_cal, pem_cal = _calibrate_baseline(
            capture, extractor, engine, config.THRESH_WINDOW
        )
        alerts.calibrate_fixed_thresholds(ae_cal, pem_cal)
        engine.reset_history()

    window_id = 0
    try:
        while True:
            if max_windows is not None and window_id >= max_windows:
                break
            t0 = time.time()
            w = capture.get_window()
            if w is None:
                break
            raw = extractor.extract(w)
            x = extractor.normalise(raw)

            if drift.enabled:
                drift.update(x)

            ae_s, pem_s = engine.compute_scores(x)
            suppress = drift.should_suppress_alerts()
            ae_al, pem_al, _, _ = alerts.process(
                window_id, ae_s, pem_s, suppress_logging=suppress
            )
            if suppress:
                drift.record_would_alert(ae_al, pem_al)
            drift.tick_perf_mon()

            drift_event = drift.consume_drift_event()

            if not suppress:
                if ae_al:
                    metrics.record_alert("ae")
                if pem_al:
                    metrics.record_alert("pem")

            if drift.enabled and not suppress and not ae_al and not pem_al and window_id >= config.BURN_IN_WINDOWS:
                extractor.update_norm(raw)

            if drift_event:
                ks_stat, ks_p = drift.get_last_ks()
                degraded = drift.get_degraded_models()
                buf = drift.get_normal_buffer()
                alerts.log_drift_event(
                    ks_stat or 0.0,
                    ks_p or 0.0,
                    ",".join(degraded),
                    "fine_tune",
                )
                adapt.fine_tune_degraded(degraded, buf)
                alerts.reset_threshold_buffers()
                extractor.reset_norm()
                drift.reset_after_adaptation()
                engine.reset_history()

            if online_update_mgr is not None:
                online_updated = online_update_mgr.observe(
                    x,
                    ae_s,
                    pem_s,
                    safe_sample=not suppress and not ae_al and not pem_al,
                    drift_signal=drift_event,
                )
                if online_updated:
                    engine.reset_history()

            lat = time.time() - t0
            metrics.record_window(lat)
            metrics.maybe_log()
            if wall_clock:
                time.sleep(max(0.0, float(config.STEP_SEC) - lat))
            window_id += 1
    except KeyboardInterrupt:
        pass
    finally:
        if online_update_mgr is not None:
            online_update_mgr.flush()
        metrics.maybe_log(force=True)
        metrics.close()
        alerts.close()
        capture.close()


def train_only(
    wav_path: Path,
    model_dir: Path,
    device: torch.device,
    force_train: bool,
) -> None:
    """Train AE/PEM and save checkpoints + norm stats; no streaming."""
    train_models_from_wav(wav_path, model_dir, device, force_train)
    print(f"Training finished. models saved under {model_dir.resolve()}")


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Streaming audio anomaly monitor")
    p.add_argument("--wav", type=Path, default=None, help="Mono 16 kHz WAV (training + file stream)")
    p.add_argument("--mic", action="store_true", help="Live capture via PyAudio; needs models in --model-dir")
    p.add_argument(
        "--train-only",
        action="store_true",
        help="Only train models from --wav and exit (no streaming). For UI/scripts.",
    )
    p.add_argument(
        "--baseline",
        action="store_true",
        help="Static thresholds, no drift adaptation",
    )
    p.add_argument(
        "--threshold-adaptation",
        dest="threshold_adaptation",
        action="store_true",
        default=True,
        help="Enable adaptive thresholds in the alert manager (default)",
    )
    p.add_argument(
        "--no-threshold-adaptation",
        dest="threshold_adaptation",
        action="store_false",
        help="Use fixed thresholds after calibration",
    )
    p.add_argument(
        "--online-updates",
        dest="online_updates",
        action="store_true",
        default=False,
        help="Enable incremental model updates from safe live samples",
    )
    p.add_argument(
        "--no-online-updates",
        dest="online_updates",
        action="store_false",
        help="Disable live incremental updates",
    )
    p.add_argument(
        "--online-update-mode",
        choices=("inline", "batch"),
        default=config.ONLINE_UPDATE_MODE,
        help="Run updates immediately or queue them for batch execution",
    )
    p.add_argument(
        "--online-update-every-windows",
        type=int,
        default=config.ONLINE_UPDATE_EVERY_WINDOWS,
        help="Trigger online updates every N live windows (0 disables window-based updates)",
    )
    p.add_argument(
        "--online-update-every-seconds",
        type=float,
        default=config.ONLINE_UPDATE_EVERY_SECONDS,
        help="Trigger online updates every N seconds (0 disables time-based updates)",
    )
    p.add_argument(
        "--online-update-learning-rate",
        type=float,
        default=config.ONLINE_UPDATE_LR,
        help="Learning rate for online AE/PEM fine-tuning",
    )
    p.add_argument(
        "--online-update-buffer-size",
        type=int,
        default=config.ONLINE_UPDATE_BUFFER_SIZE,
        help="Sliding buffer size for safe live samples",
    )
    p.add_argument(
        "--online-update-min-buffer-size",
        type=int,
        default=config.ONLINE_UPDATE_MIN_BUFFER_SIZE,
        help="Minimum buffered samples required before updating",
    )
    p.add_argument(
        "--online-update-safe-sigma",
        type=float,
        default=config.ONLINE_UPDATE_SAFE_SIGMA,
        help="Sigma multiplier for the online-update safety threshold",
    )
    p.add_argument(
        "--online-update-warmup-samples",
        type=int,
        default=config.ONLINE_UPDATE_WARMUP_SAMPLES,
        help="Number of initial safe samples to accept before safety filtering",
    )
    p.add_argument(
        "--online-update-batch-trigger-size",
        type=int,
        default=config.ONLINE_UPDATE_BATCH_TRIGGER_SIZE,
        help="Minimum buffered samples required to flush a queued batch update",
    )
    p.add_argument(
        "--online-update-on-drift",
        dest="online_update_on_drift",
        action="store_true",
        default=config.ONLINE_UPDATE_ON_DRIFT,
        help="Allow drift confirmation to trigger an online update",
    )
    p.add_argument(
        "--no-online-update-on-drift",
        dest="online_update_on_drift",
        action="store_false",
        help="Ignore drift confirmation for online updates",
    )
    p.add_argument("--db", type=Path, default=Path(config.DB_PATH))
    p.add_argument("--model-dir", type=Path, default=Path("saved_models/mfcc"))
    p.add_argument("--max-windows", type=int, default=None)
    p.add_argument("--force-train", action="store_true")
    p.add_argument(
        "--wall-clock",
        action="store_true",
        help="Sleep ~STEP_SEC between windows so file/mic pacing matches wall-clock (live demo + dashboard)",
    )
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    if args.baseline:
        args.threshold_adaptation = False
        args.online_updates = False

    if args.train_only:
        if args.wav is None:
            print("Error: --train-only requires --wav", file=sys.stderr)
            return 2
        if args.mic:
            print("Error: --train-only cannot be used with --mic", file=sys.stderr)
            return 2
        device = torch.device(args.device)
        try:
            train_only(args.wav, args.model_dir, device, args.force_train)
        except FileNotFoundError as e:
            print(e, file=sys.stderr)
            return 1
        except OSError as e:
            if e.errno == errno.ENOENT:
                print(e, file=sys.stderr)
                return 1
            raise
        return 0

    if args.wav is None and not args.mic:
        print("Error: specify --wav and/or --mic", file=sys.stderr)
        return 2

    device = torch.device(args.device)
    online_update_config = OnlineUpdateConfig(
        enabled=args.online_updates,
        buffer_size=args.online_update_buffer_size,
        min_buffer_size=args.online_update_min_buffer_size,
        score_window=config.ONLINE_UPDATE_SCORE_WINDOW,
        update_every_windows=args.online_update_every_windows,
        update_every_seconds=args.online_update_every_seconds,
        learning_rate=args.online_update_learning_rate,
        ae_epochs=config.ONLINE_UPDATE_AE_EPOCHS,
        pem_epochs=config.ONLINE_UPDATE_PEM_EPOCHS,
        batch_size=config.ONLINE_UPDATE_BATCH_SIZE,
        safe_sigma=args.online_update_safe_sigma,
        warmup_samples=args.online_update_warmup_samples,
        batch_trigger_size=args.online_update_batch_trigger_size,
        trigger_on_drift=args.online_update_on_drift,
        update_mode=args.online_update_mode,
    )
    try:
        run_loop(
            wav_path=args.wav,
            use_mic=args.mic,
            threshold_adaptation=args.threshold_adaptation,
            online_updates=args.online_updates,
            online_update_config=online_update_config,
            max_windows=args.max_windows,
            db_path=args.db,
            model_dir=args.model_dir,
            device=device,
            force_train=args.force_train,
            wall_clock=args.wall_clock,
        )
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        print(
            "Hint: --wav must point to an existing mono 16 kHz WAV file "
            "(not the README placeholder). Try: PYTHONPATH=. python scripts/run_sample.py",
            file=sys.stderr,
        )
        return 1
    except OSError as e:
        if e.errno == errno.ENOENT:
            print(e, file=sys.stderr)
            print(
                "Hint: --wav must point to an existing file. "
                "Try: PYTHONPATH=. python scripts/run_sample.py",
                file=sys.stderr,
            )
            return 1
        raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
