"""
Streamlit UI: tutorial, training, pipeline control, live monitor.

  .venv/bin/streamlit run mfcc_pipeline/dashboard.py

Repo root is added to sys.path automatically. Use Streamlit >= 1.40 for st.audio_input.
"""

from __future__ import annotations

import importlib.util
import io
import os
import sqlite3
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import List, Optional, Tuple

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
import streamlit as st

from mfcc_pipeline import config

# --- Visual theme (system fonts; no external requests) ---------------------------------
_THEME_CSS = """
<style>
    :root {
        --am-bg: #0f1419;
        --am-surface: #1a2332;
        --am-surface2: #243044;
        --am-border: #2d3a4f;
        --am-text: #e8edf4;
        --am-muted: #8b9cb3;
        --am-accent: #3dd6c3;
        --am-warn: #f0b429;
        --am-danger: #ff6b6b;
    }
    .stApp {
        background: linear-gradient(165deg, #0c1018 0%, #121a26 45%, #0f1419 100%);
    }
    [data-testid="stHeader"] { background-color: transparent; }
    [data-testid="stToolbar"] { background-color: rgba(15,20,25,0.85); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #151c28 0%, #0f1419 100%) !important;
        border-right: 1px solid var(--am-border) !important;
    }
    [data-testid="stSidebar"] .stMarkdown, [data-testid="stSidebar"] label {
        color: var(--am-text) !important;
    }
    .am-hero {
        padding: 1.25rem 0 0.5rem 0;
        margin-bottom: 0.5rem;
        border-bottom: 1px solid var(--am-border);
    }
    .am-hero h1 {
        font-size: 1.75rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        margin: 0 0 0.35rem 0;
        background: linear-gradient(90deg, #e8edf4 0%, #3dd6c3 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }
    .am-hero p {
        color: var(--am-muted);
        font-size: 0.95rem;
        margin: 0;
        max-width: 52rem;
        line-height: 1.5;
    }
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background: rgba(26, 35, 50, 0.55) !important;
        border: 1px solid var(--am-border) !important;
        border-radius: 12px !important;
        padding: 1rem 1.15rem !important;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        background-color: rgba(26, 35, 50, 0.4);
        padding: 6px;
        border-radius: 10px;
        border: 1px solid var(--am-border);
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        color: var(--am-muted);
        font-weight: 600;
    }
    .stTabs [aria-selected="true"] {
        background: var(--am-surface2) !important;
        color: var(--am-accent) !important;
    }
    .am-section-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: var(--am-text);
        margin: 0 0 0.75rem 0;
        letter-spacing: -0.01em;
    }
    .am-hint {
        font-size: 0.82rem;
        color: var(--am-muted);
        margin-top: 0.35rem;
    }
</style>
"""


def _inject_theme() -> None:
    st.markdown(_THEME_CSS, unsafe_allow_html=True)


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def training_data_dir() -> Path:
    return project_root() / config.TRAINING_DATA_DIR


def ensure_training_dirs() -> None:
    training_data_dir().mkdir(parents=True, exist_ok=True)
    (training_data_dir() / "uploads").mkdir(parents=True, exist_ok=True)
    (training_data_dir() / "recordings").mkdir(parents=True, exist_ok=True)


def list_training_wavs() -> List[Path]:
    ensure_training_dirs()
    td = training_data_dir()
    found: set[Path] = set()
    for p in td.rglob("*.wav"):
        if p.is_file() and "__pycache__" not in p.parts:
            found.add(p.resolve())
    for p in td.rglob("*.WAV"):
        if p.is_file() and "__pycache__" not in p.parts:
            found.add(p.resolve())
    return sorted(found, key=lambda x: str(x).lower())


def wav_duration_seconds(data: bytes) -> Tuple[Optional[float], Optional[str]]:
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            frames = w.getnframes()
            rate = w.getframerate()
            ch = w.getnchannels()
            if rate <= 0:
                return None, "Invalid sample rate"
            dur = frames / float(rate)
            if ch != 1:
                return dur, f"Warning: expected mono, got {ch} channels"
            return dur, None
    except Exception as e:
        return None, str(e)


def _connect(db_path: str) -> sqlite3.Connection:
    return sqlite3.connect(db_path, check_same_thread=False, timeout=10.0)


def load_inferences(conn: sqlite3.Connection, limit: int) -> pd.DataFrame:
    q = f"""
    SELECT window_id, ae_score, pem_score, ae_threshold, pem_threshold, ae_alert, pem_alert
    FROM inferences ORDER BY window_id DESC LIMIT {int(limit)}
    """
    try:
        df = pd.read_sql_query(q, conn)
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    return df.sort_values("window_id").reset_index(drop=True)


def load_alerts(conn: sqlite3.Connection, limit: int) -> pd.DataFrame:
    q = f"""
    SELECT window_id, model_name, score, threshold, ts FROM alerts ORDER BY id DESC LIMIT {int(limit)}
    """
    try:
        return pd.read_sql_query(q, conn)
    except Exception:
        return pd.DataFrame()


def load_metrics(conn: sqlite3.Connection, limit: int) -> pd.DataFrame:
    q = f"""
    SELECT ts, throughput_wps, latency_s, far_ae_per_min, far_pem_per_min
    FROM metrics ORDER BY id DESC LIMIT {int(limit)}
    """
    try:
        df = pd.read_sql_query(q, conn)
        if df.empty:
            return df
        return df.sort_values("ts").reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def load_drift(conn: sqlite3.Connection, limit: int) -> pd.DataFrame:
    q = f"""
    SELECT ts, ks_stat, ks_p, affected_models, action FROM drift_events ORDER BY id DESC LIMIT {int(limit)}
    """
    try:
        return pd.read_sql_query(q, conn)
    except Exception:
        return pd.DataFrame()


def run_subprocess_train(wav: Path, model_dir: Path, force: bool, root: Path) -> tuple[int, str, str]:
    cmd = [
        sys.executable,
        "-m",
        "mfcc_pipeline.main",
        "--train-only",
        "--wav",
        str(wav),
        "--model-dir",
        str(model_dir),
    ]
    if force:
        cmd.append("--force-train")
    env = {**os.environ, "PYTHONPATH": str(root)}
    r = subprocess.run(cmd, cwd=str(root), env=env, capture_output=True, text=True)
    return r.returncode, r.stdout, r.stderr


def tab_tutorial(root: Path) -> None:
    st.markdown('<p class="am-section-title">Tutorial and glossary</p>', unsafe_allow_html=True)
    st.markdown(
        "Same content as **`TUTORIAL.md`** in the repo. Disable **Auto-refresh** in the sidebar while reading."
    )
    path = root / "TUTORIAL.md"
    if path.exists():
        with st.container(border=True):
            st.markdown(path.read_text(encoding="utf-8"))
    else:
        st.error("Could not find `TUTORIAL.md` in the project root.")


def tab_monitor(db_path_str: str, refresh_s: float, inf_limit: int, auto_refresh: bool) -> None:
    st.markdown('<p class="am-section-title">Monitor</p>', unsafe_allow_html=True)
    st.markdown(
        "Scores and thresholds come from **`inferences`**; throughput, latency, and FAR from **`metrics`** "
        f"(one row about every **{config.METRICS_DB_INTERVAL_SEC:g} s** while the pipeline runs)."
    )

    path = Path(db_path_str).expanduser()
    if not path.exists():
        st.warning(
            f"No database at `{path}` yet. Use **Run** to train and start the pipeline, or run the CLI once."
        )
        if st.button("Check again", key="chk_db"):
            st.rerun()
        return

    conn = _connect(str(path))
    inf = load_inferences(conn, inf_limit)
    met = load_metrics(conn, 500)

    st.markdown("##### Scores vs thresholds")
    if inf.empty:
        st.info("No inference rows yet. Start the pipeline on the **Run** tab.")
    else:
        chart = inf.set_index("window_id")[
            ["ae_score", "pem_score", "ae_threshold", "pem_threshold"]
        ]
        st.line_chart(chart, height=280)
        m1, m2, m3 = st.columns(3)
        m1.metric("Windows loaded", len(inf))
        m2.metric("AE alerts (in view)", int(inf["ae_alert"].sum()))
        m3.metric("PEM alerts (in view)", int(inf["pem_alert"].sum()))

    st.divider()

    st.markdown("##### Throughput and latency")
    st.markdown(
        '<p class="am-hint">These are separate from FAR: throughput is windows per second in each metrics '
        "bucket; latency is mean processing time per window in that bucket. "
        "With wall-clock pacing, throughput stays near **~1** win/s.</p>",
        unsafe_allow_html=True,
    )
    if met.empty:
        st.info("No metrics rows yet.")
    else:
        last = met.iloc[-1]
        u1, u2, u3 = st.columns(3)
        u1.metric("Latest throughput (win/s)", f"{last['throughput_wps']:.2f}")
        u2.metric("Latest latency (s)", f"{last['latency_s']:.4f}")
        u3.metric("Metric buckets", len(met))
        c_perf1, c_perf2 = st.columns(2)
        with c_perf1:
            st.caption("Throughput (windows per second)")
            st.line_chart(met.set_index("ts")[["throughput_wps"]], height=220)
        with c_perf2:
            st.caption("Mean latency per window (seconds)")
            st.line_chart(met.set_index("ts")[["latency_s"]], height=220)

    st.divider()

    st.markdown("##### False-alarm rate (FAR) — AE vs PEM")
    st.markdown(
        '<p class="am-hint">You should see <strong>two</strong> FAR lines: <code>far_ae_per_min</code> and '
        "<code>far_pem_per_min</code> — alerts per minute for each model in that ~1 s bucket. "
        "When both fire on the same anomaly, both lines spike together; that is expected, not a bug. "
        "Mixing FAR with throughput on one chart made the old UI look like random “double spikes.”</p>",
        unsafe_allow_html=True,
    )
    if not met.empty:
        st.line_chart(
            met.set_index("ts")[["far_ae_per_min", "far_pem_per_min"]],
            height=240,
        )
        f1, f2 = st.columns(2)
        f1.metric("Latest FAR AE (/min)", f"{last['far_ae_per_min']:.2f}")
        f2.metric("Latest FAR PEM (/min)", f"{last['far_pem_per_min']:.2f}")

    st.divider()
    st.markdown("##### Recent alerts")
    al = load_alerts(conn, 100)
    if al.empty:
        st.info("No alerts logged.")
    else:
        st.dataframe(al, use_container_width=True, hide_index=True)

    st.markdown("##### Drift events")
    dr = load_drift(conn, 50)
    if dr.empty:
        st.info("No drift events yet.")
    else:
        st.dataframe(dr, use_container_width=True, hide_index=True)

    conn.close()
    if auto_refresh:
        time.sleep(refresh_s)
        st.rerun()


def _pipeline_running() -> bool:
    proc = st.session_state.get("pipeline_proc")
    return proc is not None and proc.poll() is None


def _popen_pipeline(cmd: List[str], root: Path, env: dict) -> subprocess.Popen:
    return subprocess.Popen(
        cmd,
        cwd=str(root),
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )


def _pyaudio_installed() -> bool:
    return importlib.util.find_spec("pyaudio") is not None


def _audio_input_widget(label: str, key: str):
    if not hasattr(st, "audio_input"):
        st.error(
            "Browser recording needs **Streamlit >= 1.40**. Run: `pip install -U 'streamlit>=1.40'`"
        )
        return None
    return st.audio_input(label, sample_rate=config.SAMPLE_RATE, key=key)


def tab_train_run(root: Path) -> None:
    st.markdown('<p class="am-section-title">Run pipeline</p>', unsafe_allow_html=True)
    st.markdown(
        "Record **normal** audio, **train**, then replay a file or use the **live microphone** for real-time scoring."
    )

    ensure_training_dirs()
    with st.container(border=True):
        st.markdown("**Paths**")
        model_dir = st.text_input("Model directory", value="saved_models/mfcc", key="mdir")
        model_path = (root / model_dir).resolve()
        db_path = st.text_input(
            "SQLite database (same path as sidebar Monitor setting)",
            value=str(config.DB_PATH),
            key="rundb",
        )

    with st.container(border=True):
        st.markdown("**1 · Record in the browser**")
        st.caption("Allow microphone access. Streamlit outputs mono **16 kHz** WAV.")
        audio = _audio_input_widget(
            "Record training audio (quiet “normal” room, ~60 s recommended)",
            key="mic_train_rec",
        )
        if audio is not None:
            raw = audio.getvalue()
            dur, wmsg = wav_duration_seconds(raw)
            if dur is not None:
                need = (config.TRAIN_WINDOWS - 1) * config.STEP_SEC + config.WINDOW_SEC
                if dur < need:
                    st.warning(
                        f"Recording ~{dur:.1f} s; training works best with **≥ {need:.0f} s** "
                        "for default settings."
                    )
                else:
                    st.success(f"Duration ~{dur:.1f} s (ok for training).")
            if wmsg:
                st.warning(wmsg)
            if st.button("Save to audio/training_audio/recordings/", type="primary", key="save_rec"):
                rec_dir = training_data_dir() / "recordings"
                rec_dir.mkdir(parents=True, exist_ok=True)
                out = rec_dir / f"browser_{int(time.time())}.wav"
                out.write_bytes(raw)
                st.success(f"Saved **`{out.relative_to(root)}`** — select it below to train.")
                st.session_state["last_recording_path"] = str(out)
                st.rerun()

    with st.container(border=True):
        st.markdown("**Optional · Upload a WAV**")
        up = st.file_uploader("Mono 16 kHz WAV", type=["wav"], key="wav_up")
        if up is not None:
            dest_dir = training_data_dir() / "uploads"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / up.name
            if st.button("Save upload", key="save_up"):
                dest.write_bytes(up.getvalue())
                st.success(f"Saved `{dest.relative_to(root)}`")
                st.rerun()

    wavs = list_training_wavs()
    labels = [str(p.relative_to(root)) for p in wavs]

    with st.container(border=True):
        st.markdown("**2 · Train (autoencoder + prediction model)**")
        if not wavs:
            st.info("No `.wav` under `audio/training_audio/` yet — record above or copy files there.")
        else:
            default_ix = 0
            last = st.session_state.get("last_recording_path")
            if last:
                try:
                    default_ix = next(i for i, p in enumerate(wavs) if str(p.resolve()) == last)
                except StopIteration:
                    pass
            idx = st.selectbox(
                "Training WAV",
                range(len(wavs)),
                index=default_ix,
                format_func=lambda i: labels[i],
                key="train_wav",
            )
            force_train = st.checkbox("Force retrain (ignore checkpoints)", value=False, key="force_tr")
            if st.button("Train on selected file", type="primary", key="btn_train"):
                with st.spinner("Training…"):
                    code, out, err = run_subprocess_train(wavs[idx], model_path, force_train, root)
                if code == 0:
                    st.success(
                        "Training done. Open **Monitor** with auto-refresh, then start **live microphone** "
                        "or **replay WAV** below."
                    )
                    if out.strip():
                        st.text(out)
                else:
                    st.error(f"Exit code {code}")
                    if err.strip():
                        st.code(err)

    with st.container(border=True):
        st.markdown("**3 · Replay a WAV**")
        st.caption("Fast-forward without wall-clock; ~1 win/s with wall-clock. PyAudio not required.")
        if wavs:
            ridx = st.selectbox(
                "File to score",
                range(len(wavs)),
                format_func=lambda i: labels[i],
                key="runwav",
            )
        else:
            ridx = None
        baseline = st.checkbox("Baseline only (no drift)", value=False, key="runbase")
        wall = st.checkbox("Wall-clock pacing (~1 s per hop)", value=True, key="runwall")
        max_w = st.text_input("Max windows (empty = full file)", value="", key="runmax")
        c1, c2 = st.columns(2)
        with c1:
            if st.button("Start replay (background)", key="btn_start"):
                if ridx is None:
                    st.error("Add a WAV under `audio/training_audio/` first.")
                elif _pipeline_running():
                    st.error("Stop the running pipeline first.")
                else:
                    cmd = [
                        sys.executable,
                        "-m",
                        "mfcc_pipeline.main",
                        "--wav",
                        str(wavs[ridx]),
                        "--model-dir",
                        str(model_path),
                        "--db",
                        str(Path(db_path).expanduser()),
                    ]
                    if baseline:
                        cmd.append("--baseline")
                    if wall:
                        cmd.append("--wall-clock")
                    if max_w.strip().isdigit():
                        cmd.extend(["--max-windows", max_w.strip()])
                    env = {**os.environ, "PYTHONPATH": str(root)}
                    proc = _popen_pipeline(cmd, root, env)
                    st.session_state.pipeline_proc = proc
                    st.success(f"Started (pid {proc.pid}). Switch to **Monitor**.")
        with c2:
            if st.button("Stop pipeline", key="btn_stop"):
                proc: Optional[subprocess.Popen] = st.session_state.get("pipeline_proc")
                if proc is None or proc.poll() is not None:
                    st.info("No running pipeline.")
                else:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                    st.session_state.pipeline_proc = None
                    st.success("Stopped.")

    with st.container(border=True):
        st.markdown("**4 · Live microphone**")
        st.caption(
            "Real-time wall-clock scoring. Same **Stop pipeline** as above. "
            "PyAudio must be installed in this venv (macOS: `brew install portaudio`, then `pip install pyaudio`)."
        )
        if not _pyaudio_installed():
            st.warning(
                "PyAudio is not available in this Python environment — live mic will not start until it is installed."
            )
        baseline_live = st.checkbox(
            "Baseline mode (fixed thresholds)",
            value=False,
            key="runbase_live",
        )
        if st.button("Start live microphone", type="primary", key="btn_mic_live"):
            if not _pyaudio_installed():
                st.error(
                    "Install PyAudio for this interpreter, restart Streamlit, then try again."
                )
            else:
                ae = model_path / "ae.pt"
                pem = model_path / "pem.pt"
                norm = model_path / "norm.npz"
                if not (ae.exists() and pem.exists() and norm.exists()):
                    st.error("Train first — need `ae.pt`, `pem.pt`, and `norm.npz` in the model directory.")
                elif _pipeline_running():
                    st.error("Stop the other pipeline first.")
                else:
                    cmd = [
                        sys.executable,
                        "-m",
                        "mfcc_pipeline.main",
                        "--mic",
                        "--model-dir",
                        str(model_path),
                        "--db",
                        str(Path(db_path).expanduser()),
                    ]
                    if baseline_live:
                        cmd.append("--baseline")
                    env = {**os.environ, "PYTHONPATH": str(root)}
                    proc = _popen_pipeline(cmd, root, env)
                    st.session_state.pipeline_proc = proc
                    st.success(f"Live microphone started (pid {proc.pid}). Open **Monitor**.")

    proc = st.session_state.get("pipeline_proc")
    if proc is not None and proc.poll() is not None:
        code = proc.poll()
        err_text = ""
        if proc.stderr is not None:
            err_text = proc.stderr.read().decode(errors="replace").strip()
        if code != 0:
            st.error(f"Pipeline exited with code **{code}**.")
            if err_text:
                st.code(err_text[-12000:] if len(err_text) > 12000 else err_text)
            else:
                st.caption("No stderr captured; run the same command in a terminal for the traceback.")
        st.session_state.pipeline_proc = None


def main() -> None:
    st.set_page_config(
        page_title="Anomaly Monitor",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_theme()
    root = project_root()

    st.markdown(
        '<div class="am-hero"><h1>Anomaly Monitor</h1>'
        "<p>Streaming audio, learned “normal” behavior, and live scores in SQLite — "
        "train on a quiet baseline, then watch for bursts and drift on the Monitor tab.</p></div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("**Settings**")
        db_path = st.text_input("SQLite path (Monitor)", value=str(config.DB_PATH))
        st.divider()
        st.markdown("**Monitor refresh**")
        refresh_s = st.slider("Interval (seconds)", 0.25, 5.0, 0.5, 0.25)
        inf_limit = st.number_input("Max inference rows", 500, 20000, 4000, 500)
        auto_refresh = st.checkbox("Auto-refresh Monitor", value=True)
        st.caption("Turn auto-refresh off while reading **Learn** to avoid flicker.")

    tab_learn, tab_run, tab_mo = st.tabs(["Learn", "Run", "Monitor"])
    with tab_learn:
        tab_tutorial(root)
    with tab_run:
        tab_train_run(root)
    with tab_mo:
        tab_monitor(db_path, refresh_s, int(inf_limit), auto_refresh)


if __name__ == "__main__":
    main()
