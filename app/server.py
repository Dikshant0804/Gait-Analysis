"""Flask web application: gait upload -> LSTM prediction -> personalised walking music.

Run from the project root:
    python app/server.py            then open http://127.0.0.1:5000
"""
from __future__ import annotations

import json
import re
import sys
import threading
import uuid
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import config, sound_therapy  # noqa: E402
from src.data_loader import FILE_RE, parse_gait_table  # noqa: E402
from src.gait_features import LABELS, REFERENCE  # noqa: E402

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 80 * 1024 * 1024        # 80 MB per request

GAIT_EXT = {".txt", ".csv", ".tsv"}
MUSIC_EXT = {".mp3", ".wav", ".flac", ".ogg"}
ID_RE = re.compile(r"^[0-9a-f]{32}$")

_predictor = None
_lock = threading.Lock()


def get_predictor():
    global _predictor
    with _lock:
        if _predictor is None:
            from src.predict import ParkinsonPredictor
            _predictor = ParkinsonPredictor()
    return _predictor


def _json_file(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _warm_up_audio():
    """librosa compiles its kernels on first use (~30 s); do it in the background at start-up."""
    try:
        import librosa
        y = np.random.default_rng(0).standard_normal(22050 * 8).astype(np.float32)
        librosa.beat.beat_track(y=y, sr=22050)
        librosa.effects.time_stretch(y[:22050], rate=1.1)
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------------------ pages
@app.route("/")
def index():
    return render_template("index.html", metrics=_json_file(config.METRICS_PATH))


@app.route("/detect")
def detect():
    return render_template("detect.html")


@app.route("/therapy")
def therapy():
    return render_template("therapy.html", styles=sound_therapy.STYLES,
                           min_bpm=config.MIN_BPM, max_bpm=config.MAX_BPM, max_min=config.MAX_SESSION_MIN)


@app.route("/model")
def model_page():
    metrics = _json_file(config.METRICS_PATH)
    summary = _json_file(config.FEATURE_SUMMARY_PATH)
    order = ["roc_curve.png", "confusion_matrix.png", "training_curves.png", "gait_features.png"]
    plots = [n for n in order if (config.PLOTS_DIR / n).exists()]
    return render_template("model.html", metrics=metrics, summary=summary, plots=plots, labels=LABELS)


@app.route("/model-assets/<path:name>")
def model_assets(name):
    return send_from_directory(config.PLOTS_DIR, name)


@app.route("/media/audio/<path:name>")
def media_audio(name):
    return send_from_directory(config.AUDIO_DIR, name)


# -------------------------------------------------------------------------------- API
@app.get("/api/samples")
def api_samples():
    out = []
    for p in sorted(config.SAMPLES_DIR.glob("*.txt")):
        m = FILE_RE.match(p.name)
        if m:
            out.append({"name": p.name, "label": "Parkinson's" if m["group"].lower() == "pt" else "Control"})
    return jsonify(out)


@app.post("/api/predict")
def api_predict():
    try:
        predictor = get_predictor()
    except FileNotFoundError as e:
        return jsonify(error=str(e)), 503

    sample = request.form.get("sample")
    try:
        if sample:
            path = config.SAMPLES_DIR / secure_filename(sample)
            if not path.exists():
                return jsonify(error="Unknown sample."), 404
            raw, source = parse_gait_table(path), path.name
        else:
            f = request.files.get("file")
            if not f or not f.filename:
                return jsonify(error="Upload a gait recording or choose a sample."), 400
            if Path(f.filename).suffix.lower() not in GAIT_EXT:
                return jsonify(error="Gait files must be .txt, .csv or .tsv."), 400
            raw, source = parse_gait_table(f.read()), secure_filename(f.filename)
        minutes = float(request.form.get("minutes", 10))
        res = predictor.analyze(raw, minutes=minutes)
    except ValueError as e:
        return jsonify(error=str(e)), 400

    res["source"] = source
    res["reference"] = REFERENCE
    res["labels"] = LABELS
    res["dataset_summary"] = _json_file(config.FEATURE_SUMMARY_PATH)
    return jsonify(res)


@app.post("/api/plan")
def api_plan():
    d = request.get_json(force=True)
    cadence = d.get("cadence")
    features = {"valid": cadence is not None, "cadence_spm": float(cadence) if cadence else None,
                "stride_time_cv_pct": d.get("stride_cv")}
    prob = d.get("probability")
    inc = d.get("increase_pct")
    plan = sound_therapy.recommend_plan(
        features, None if prob is None else float(prob), float(d.get("minutes", 10)),
        None if inc in (None, "") else float(inc),
    )
    return jsonify(plan)


@app.post("/api/music/analyze")
def api_music_analyze():
    target = float(request.form.get("target_bpm", 100))
    files = request.files.getlist("files")
    if not files:
        return jsonify(error="No files received."), 400
    out = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in MUSIC_EXT:
            out.append({"name": f.filename, "error": "Unsupported format (use MP3, WAV, FLAC or OGG)."})
            continue
        fid = uuid.uuid4().hex
        path = config.UPLOAD_DIR / f"{fid}{ext}"
        f.save(path)
        try:
            info = sound_therapy.analyze_music(path)
        except Exception as e:  # noqa: BLE001 - undecodable audio
            path.unlink(missing_ok=True)
            out.append({"name": f.filename, "error": f"Could not read this file ({type(e).__name__})."})
            continue
        out.append({"id": fid, "name": f.filename, **info,
                    "stretch_pct": sound_therapy.stretch_percent(info["bpm"], target)})
    return jsonify(out)


@app.post("/api/therapy/generate")
def api_generate():
    d = request.get_json(force=True)
    try:
        phases = sound_therapy.phases_from_dicts(d.get("phases", []))
    except (ValueError, KeyError, TypeError) as e:
        return jsonify(error=f"Invalid session plan: {e}"), 400

    music_path = None
    music_id = d.get("music_id")
    if music_id:
        if not ID_RE.match(music_id):
            return jsonify(error="Invalid music id."), 400
        matches = list(config.UPLOAD_DIR.glob(f"{music_id}.*"))
        if not matches:
            return jsonify(error="Uploaded song not found - please upload it again."), 404
        music_path = matches[0]
    style = d.get("style", "drums")
    if music_path is None and style not in sound_therapy.STYLES:
        return jsonify(error="Unknown music style."), 400
    cue_kind = d.get("cue_sound", "click")
    if cue_kind not in sound_therapy.CUE_SOUNDS:
        cue_kind = "click"

    try:
        res = sound_therapy.generate_session(phases, style, music_path, float(d.get("cue_level", 0.5)), cue_kind)
    except ValueError as e:
        return jsonify(error=str(e)), 400

    name = f"session_{uuid.uuid4().hex[:12]}.mp3"
    out = sound_therapy.save_audio(res["audio"], config.AUDIO_DIR / name)
    return jsonify({
        "audio_url": f"/media/audio/{out.name}",
        "beats": res["beats"],
        "beat_bpm": res["beat_bpm"],
        "duration_s": res["duration_s"],
        "info": res["info"],
        "phases": [p.__dict__ for p in phases],
    })


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File too large (limit 80 MB)."), 413


@app.errorhandler(404)
def not_found(e):
    if request.path.startswith("/api/"):
        return jsonify(error="Not found."), 404
    return e


if __name__ == "__main__":
    threading.Thread(target=_warm_up_audio, daemon=True).start()
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
