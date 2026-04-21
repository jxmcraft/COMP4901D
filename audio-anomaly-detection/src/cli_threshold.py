"""Shared argparse helpers for AdaptiveThreshold tuning (PRD Phase 6)."""

from __future__ import annotations

from dataclasses import dataclass

import argparse

from drift_monitor import AdaptiveThreshold


@dataclass(frozen=True)
class ThresholdDefaults:
    """Default AdaptiveThreshold hyperparameters per pipeline profile."""

    window_size: int
    z_multiplier: float
    min_history: int
    ema_alpha: float
    quantile_guard: float
    material_rel_delta: float
    material_abs_delta: float


# Matches historical constants in pipeline.py / replay_recording_realtime.py
DEFAULT_AUTOENCODER = ThresholdDefaults(
    window_size=50,
    z_multiplier=1.0,
    min_history=6,
    ema_alpha=0.45,
    quantile_guard=0.90,
    material_rel_delta=0.05,
    material_abs_delta=1.0,
)

# Matches historical constants in pipeline_predictor.py / replay_recording_realtime_predictor.py
DEFAULT_PREDICTOR = ThresholdDefaults(
    window_size=50,
    z_multiplier=1.5,
    min_history=6,
    ema_alpha=0.45,
    quantile_guard=0.95,
    material_rel_delta=0.05,
    material_abs_delta=1.0,
)


def register_threshold_argument_group(parser: argparse.ArgumentParser, defaults: ThresholdDefaults) -> None:
    """Add optional flags; defaults preserve prior hard-coded behavior."""
    g = parser.add_argument_group(
        "Adaptive threshold (AdaptiveThreshold)",
        "Tune drift behavior (PRD Phase 6). Used for adaptive and --freeze-after-calls; "
        "ignored when --fixed-threshold is set.",
    )
    g.add_argument(
        "--thr-window",
        type=int,
        default=defaults.window_size,
        metavar="N",
        help="Max rolling history length for accepted-normal scores (default: %(default)s).",
    )
    g.add_argument(
        "--thr-z",
        type=float,
        default=defaults.z_multiplier,
        metavar="Z",
        help="Std multiplier in mean+z*std part of target threshold (default: %(default)s).",
    )
    g.add_argument(
        "--thr-min-history",
        type=int,
        default=defaults.min_history,
        metavar="N",
        help="Windows collected before full adaptive rule applies (default: %(default)s).",
    )
    g.add_argument(
        "--thr-ema",
        type=float,
        default=defaults.ema_alpha,
        metavar="A",
        help="EMA alpha smoothing target threshold (default: %(default)s).",
    )
    g.add_argument(
        "--thr-quantile",
        type=float,
        default=defaults.quantile_guard,
        metavar="Q",
        help="High quantile guard blended into target threshold (default: %(default)s).",
    )
    g.add_argument(
        "--thr-material-rel",
        type=float,
        default=defaults.material_rel_delta,
        metavar="R",
        help="Log [threshold] moves when relative delta >= this (default: %(default)s).",
    )
    g.add_argument(
        "--thr-material-abs",
        type=float,
        default=defaults.material_abs_delta,
        metavar="D",
        help="Log [threshold] moves when absolute delta >= this (default: %(default)s).",
    )


def adaptive_threshold_from_args(
    ns: argparse.Namespace,
    *,
    fixed_threshold: float | None,
    freeze_after_calls: int | None,
    log_material_moves: bool,
) -> AdaptiveThreshold:
    """Build AdaptiveThreshold from argparse namespace (thr_* fields)."""
    return AdaptiveThreshold(
        window_size=ns.thr_window,
        z_multiplier=ns.thr_z,
        min_history=ns.thr_min_history,
        ema_alpha=ns.thr_ema,
        quantile_guard=ns.thr_quantile,
        fixed_threshold=fixed_threshold,
        freeze_after_calls=freeze_after_calls,
        log_material_moves=log_material_moves,
        material_rel_delta=ns.thr_material_rel,
        material_abs_delta=ns.thr_material_abs,
    )
