#!/usr/bin/env python3
"""Generate a short synthetic WAV and run the pipeline (smoke test)."""

from __future__ import annotations

import struct
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_RATE = 16000
DURATION_S = 55


def write_tone_wav(path: Path, freq: float = 440.0, duration_s: float = DURATION_S) -> None:
    import math

    n = int(SAMPLE_RATE * duration_s)
    with wave.open(str(path), "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        for i in range(n):
            t = i / SAMPLE_RATE
            s = 0.15 * math.sin(2 * math.pi * freq * t)
            sample = int(max(-1.0, min(1.0, s)) * 32767)
            wf.writeframes(struct.pack("<h", sample))


def main() -> int:
    with tempfile.TemporaryDirectory() as td:
        wav = Path(td) / "sample.wav"
        db = Path(td) / "smoke.db"
        models = Path(td) / "models"
        write_tone_wav(wav)
        cmd = [
            sys.executable,
            "-m",
            "mfcc_pipeline.main",
            "--wav",
            str(wav),
            "--db",
            str(db),
            "--model-dir",
            str(models),
            "--max-windows",
            "120",
            "--force-train",
        ]
        env = {**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")}
        r = subprocess.run(cmd, cwd=str(ROOT), env=env)
        return int(r.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
