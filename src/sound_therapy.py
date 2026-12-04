"""Personalised Rhythmic Auditory Stimulation (RAS) for Parkinsonian gait.

RAS is a neurologic music-therapy technique: a steady, salient beat gives the patient an
external timing cue, bypassing the impaired internal basal-ganglia rhythm generator.
Typical protocols start the cue at the patient's preferred cadence and then raise it by
roughly 5-10 % to encourage faster, longer, more regular steps.

This module
  1. turns the gait analysis into a session plan (warm-up -> training -> cool-down),
  2. renders the session as audio, either
       * one of several procedurally generated, royalty-free music styles, or
       * the patient's own song, time-stretched so that its beat matches the step tempo,
     with an optional metronome cue on every step (one beat = one step),
  3. returns the beat timeline so the website can animate left/right footsteps.

CLI examples
    python -m src.sound_therapy --style drums --bpm 105 --minutes 3
    python -m src.sound_therapy --music my_song.mp3 --bpm 100 --minutes 4
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from . import config

SR = config.AUDIO_SR
RNG = np.random.default_rng(7)


# ======================================================================= session plan
@dataclass
class Phase:
    name: str
    bpm: float
    seconds: float


STYLES = {
    "metronome": {"name": "Classic metronome", "icon": "⏱",
                  "desc": "Clear alternating left / right clicks - the standard RAS cue."},
    "drums": {"name": "Pop drum groove", "icon": "🥁",
              "desc": "Kick drum on every step, snare backbeat and hi-hats with a bass line."},
    "piano": {"name": "Gentle piano", "icon": "🎹",
              "desc": "Warm piano chords on each step with a soft arpeggio melody."},
    "ambient": {"name": "Calm ambient", "icon": "🌊",
                "desc": "Slow evolving pads with a soft pulse - relaxing but still rhythmic."},
    "dhol": {"name": "Dhol folk rhythm", "icon": "🪘",
             "desc": "Energetic Indian folk percussion over a tanpura-style drone."},
}


def clamp_bpm(bpm: float) -> float:
    return float(np.clip(bpm, config.MIN_BPM, config.MAX_BPM))


def recommend_plan(features: dict | None, prob_pd: float | None, minutes: float = 10.0,
                   increase_pct: float | None = None) -> dict:
    """Build a RAS session plan from the gait analysis.

    * baseline = the patient's own measured cadence (steps/min)
    * Parkinson's predicted -> progressive plan, cue raised by 10 % (5 % if the gait is
      very irregular, so the target stays achievable)
    * no Parkinson's predicted -> maintenance session at the preferred cadence
    """
    reasons = []
    cadence = features.get("cadence_spm") if features and features.get("valid") else None
    if cadence:
        baseline = clamp_bpm(cadence)
        reasons.append(f"Preferred cadence: {cadence:.0f} steps/min - the cue starts at this tempo.")
    else:
        baseline = 100.0
        reasons.append("Cadence could not be measured; using a typical 100 steps/min starting tempo.")

    is_pd = prob_pd is not None and prob_pd >= 0.5
    cv = (features or {}).get("stride_time_cv_pct")
    if increase_pct is None:
        if is_pd:
            increase_pct = 5.0 if (cv is not None and cv > 5) else 10.0
        else:
            increase_pct = 0.0
    if is_pd:
        reasons.append(f"Parkinsonian gait pattern detected - the training phase is {increase_pct:.0f} % faster "
                       "than your own cadence to encourage longer, quicker, more regular steps.")
        if cv is not None and cv > 5:
            reasons.append(f"Stride-time variability is high ({cv:.1f} %), so a gentler increase is used.")
    elif prob_pd is not None:
        reasons.append("No Parkinsonian pattern detected - a maintenance session at your own cadence.")

    target = clamp_bpm(round(baseline * (1 + increase_pct / 100)))
    total = float(np.clip(minutes, 1, config.MAX_SESSION_MIN)) * 60
    if target - baseline >= 4:
        mid = clamp_bpm(round((baseline + target) / 2))
        phases = [Phase("Warm-up", round(baseline), 0.2 * total),
                  Phase("Step-up", mid, 0.2 * total),
                  Phase("Training", target, 0.4 * total),
                  Phase("Cool-down", round(baseline), 0.2 * total)]
    else:
        phases = [Phase("Steady walking", round(target), total)]

    return {
        "baseline_bpm": round(baseline),
        "target_bpm": round(target),
        "increase_pct": increase_pct,
        "minutes": round(total / 60, 2),
        "phases": [asdict(p) for p in phases],
        "reasons": reasons,
    }


def phases_from_dicts(items: list[dict]) -> list[Phase]:
    out = []
    for p in items:
        sec = float(p["seconds"])
        if sec > 0:
            out.append(Phase(str(p.get("name", "Phase")), clamp_bpm(float(p["bpm"])), sec))
    total = sum(p.seconds for p in out)
    if not out or total <= 0:
        raise ValueError("The session plan is empty.")
    if total > config.MAX_SESSION_MIN * 60 + 1:
        raise ValueError(f"Sessions are limited to {config.MAX_SESSION_MIN} minutes.")
    return out


def beat_grid(phases: list[Phase]) -> tuple[np.ndarray, np.ndarray, float]:
    """Isochronous beat times for a sequence of phases -> (times, bpm_per_beat, total_seconds)."""
    times, bpms, t = [], [], 0.0
    for ph in phases:
        period = 60.0 / ph.bpm
        n = max(1, int(round(ph.seconds / period)))
        times.extend(t + period * np.arange(n))
        bpms.extend([ph.bpm] * n)
        t += n * period
    return np.asarray(times), np.asarray(bpms), t


# ===================================================================== synthesis helpers
def _t(dur: float) -> np.ndarray:
    return np.arange(int(dur * SR), dtype=np.float32) / SR


def _midi(n: float) -> float:
    return 440.0 * 2 ** ((n - 69) / 12)


def _filter(x: np.ndarray, kind: str, freq) -> np.ndarray:
    sos = butter(2, freq, btype=kind, fs=SR, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _noise(n: int) -> np.ndarray:
    return RNG.standard_normal(n).astype(np.float32)


def click(freq: float = 1600, dur: float = 0.045) -> np.ndarray:
    t = _t(dur)
    return (np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.008)).astype(np.float32)


def woodblock(freq: float = 900, dur: float = 0.08) -> np.ndarray:
    t = _t(dur)
    body = np.sin(2 * np.pi * freq * t) + 0.5 * np.sin(2 * np.pi * freq * 2.76 * t)
    return (body * np.exp(-t / 0.018)).astype(np.float32) * 0.8


def kick(dur: float = 0.35, f0: float = 120, f1: float = 45) -> np.ndarray:
    t = _t(dur)
    freq = f1 + (f0 - f1) * np.exp(-t / 0.035)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    return (np.sin(phase) * np.exp(-t / 0.13)).astype(np.float32)


def snare(dur: float = 0.22) -> np.ndarray:
    t = _t(dur)
    rattle = _filter(_noise(len(t)), "bandpass", [1200, 7000]) * np.exp(-t / 0.055)
    body = 0.6 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05)
    return (0.9 * rattle / (np.abs(rattle).max() + 1e-9) + body).astype(np.float32)


def hihat(dur: float = 0.06) -> np.ndarray:
    t = _t(dur)
    h = _filter(_noise(len(t)), "highpass", 7000) * np.exp(-t / 0.014)
    return (h / (np.abs(h).max() + 1e-9)).astype(np.float32)


def piano_note(freq: float, dur: float = 1.2) -> np.ndarray:
    t = _t(dur)
    sig = np.zeros_like(t)
    for k in range(1, 7):
        sig += (1 / k ** 1.4) * np.sin(2 * np.pi * freq * k * t) * np.exp(-t * (1.6 + 0.9 * k))
    attack = np.minimum(1, t / 0.004)
    return (sig * attack).astype(np.float32)


def bass_note(freq: float, dur: float = 0.4) -> np.ndarray:
    t = _t(dur)
    sig = np.sin(2 * np.pi * freq * t) + 0.3 * np.sin(2 * np.pi * 2 * freq * t)
    env = np.minimum(1, t / 0.01) * np.exp(-t / (dur * 0.45))
    return (sig * env).astype(np.float32)


def pad_chord(freqs: list[float], dur: float) -> np.ndarray:
    t = _t(dur)
    sig = np.zeros_like(t)
    for f in freqs:
        for detune in (-0.6, 0.0, 0.6):          # gentle chorus
            sig += np.sin(2 * np.pi * (f + detune) * t) + 0.25 * np.sin(2 * np.pi * 2 * (f + detune) * t)
    att, rel = min(0.6, dur * 0.3), min(0.8, dur * 0.4)
    env = np.minimum(1, t / att) * np.minimum(1, (dur - t) / rel)
    return (sig * np.clip(env, 0, 1) / (3 * len(freqs))).astype(np.float32)


def dhol_bass(dur: float = 0.4) -> np.ndarray:
    t = _t(dur)
    freq = 70 + 60 * np.exp(-t / 0.06)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    slap = _filter(_noise(len(t)), "lowpass", 900) * np.exp(-t / 0.01) * 0.3
    return ((np.sin(phase) * np.exp(-t / 0.16)) + slap).astype(np.float32)


def dhol_treble(dur: float = 0.18) -> np.ndarray:
    t = _t(dur)
    ring = np.sin(2 * np.pi * 420 * t) + 0.5 * np.sin(2 * np.pi * 1030 * t)
    slap = _filter(_noise(len(t)), "bandpass", [2000, 6000]) * np.exp(-t / 0.006)
    return (ring * np.exp(-t / 0.045) * 0.7 + 0.4 * slap).astype(np.float32)


def drone(freqs: list[float], dur: float) -> np.ndarray:
    t = _t(dur)
    sig = np.zeros_like(t)
    for f in freqs:
        for k in range(1, 6):
            sig += np.sin(2 * np.pi * f * k * t + k) / k ** 1.2
    shimmer = 1 + 0.15 * np.sin(2 * np.pi * 0.25 * t)
    return (sig * shimmer / (4 * len(freqs))).astype(np.float32)


def _add(buf: np.ndarray, sound: np.ndarray, at: float, gain: float = 1.0) -> None:
    i = int(at * SR)
    if i >= len(buf):
        return
    j = min(len(buf), i + len(sound))
    buf[i:j] += gain * sound[: j - i]


# Chord progression I - V - vi - IV  (C major) as MIDI notes, plus bass roots
CHORDS = [[60, 64, 67], [59, 62, 67], [57, 60, 64], [57, 60, 65]]
ROOTS = [48, 43, 45, 41]
CUE_SOUNDS = ("click", "woodblock", "kick")


def cue_sample(kind: str, left: bool) -> np.ndarray:
    if kind == "woodblock":
        return woodblock(1000 if left else 800)
    if kind == "kick":
        return kick(0.25, 140 if left else 110, 50)
    return click(1700 if left else 1250)


# ===================================================================== style renderers
def render_style(style: str, beats: np.ndarray, bpms: np.ndarray, total: float) -> np.ndarray:
    buf = np.zeros(int((total + 2.0) * SR), dtype=np.float32)
    kick_s, snare_s, hat_s = kick(), snare(), hihat()
    cache: dict = {}

    def cached(key, fn):
        if key not in cache:
            cache[key] = fn()
        return cache[key]

    for i, (t, bpm) in enumerate(zip(beats, bpms)):
        period = 60.0 / bpm
        bar, pos = divmod(i, 4)
        chord = CHORDS[bar % 4]
        root = ROOTS[bar % 4]

        if style == "metronome":
            _add(buf, cached(("click", i % 2), lambda: click(1700 if i % 2 == 0 else 1250)), t, 0.9)
            if pos == 0:
                _add(buf, cached("acc", lambda: click(2400, 0.03)), t, 0.25)

        elif style == "drums":
            _add(buf, kick_s, t, 0.95)
            if pos in (1, 3):
                _add(buf, snare_s, t, 0.55)
            _add(buf, hat_s, t, 0.18)
            _add(buf, hat_s, t + period / 2, 0.12)
            note = root if pos in (0, 2) else root + 7
            _add(buf, cached(("bass", note, round(period, 2)), lambda: bass_note(_midi(note), period * 0.9)), t, 0.45)

        elif style == "piano":
            if pos == 0:
                _add(buf, cached(("pb", root), lambda: piano_note(_midi(root), 2.5)), t, 0.55)
            for n in chord:
                _add(buf, cached(("pn", n), lambda: piano_note(_midi(n), 1.4)), t, 0.30 if pos == 0 else 0.22)
            # soft arpeggio on the off-beat, one octave up
            m = chord[(i * 2 + 1) % 3] + 12
            _add(buf, cached(("pn", m), lambda: piano_note(_midi(m), 1.2)), t + period / 2, 0.13)
            _add(buf, cached("tick", lambda: woodblock(1200, 0.05)), t, 0.12)   # subtle step cue

        elif style == "ambient":
            if pos == 0:
                bar_len = 4 * period
                key = ("pad", bar % 4, round(bar_len, 2))
                _add(buf, cached(key, lambda: pad_chord([_midi(n) for n in chord] + [_midi(root)], bar_len + 1.0)),
                     t, 0.9)
            _add(buf, cached("soft", lambda: kick(0.3, 90, 45)), t, 0.55)
            _add(buf, cached("bell", lambda: piano_note(_midi(84), 0.6)), t, 0.06 if pos else 0.1)

        elif style == "dhol":
            if pos == 0:
                bar_len = 4 * period
                _add(buf, cached(("drone", round(bar_len, 2)), lambda: drone([_midi(48), _midi(55)], bar_len + 0.3)),
                     t, 0.35)
            if pos in (0, 2):
                _add(buf, cached("db", dhol_bass), t, 0.9)
                _add(buf, cached("dt", dhol_treble), t + period / 2, 0.35)
            else:
                _add(buf, cached("dt", dhol_treble), t, 0.6)
                _add(buf, cached("db", dhol_bass), t + period * 0.75, 0.35)
            if pos == 3:
                _add(buf, cached("dt", dhol_treble), t + period / 2, 0.3)
        else:
            raise ValueError(f"Unknown style '{style}'. Choose from {list(STYLES)} or upload music.")
    return buf


# ====================================================================== user music
def _load_audio(path: Path, sr: int = SR) -> np.ndarray:
    import librosa
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    if y.size < sr * 5:
        raise ValueError("The song is too short (less than 5 seconds).")
    return y.astype(np.float32)


def _beats(y: np.ndarray, sr: int) -> tuple[float | None, np.ndarray]:
    """Return (tempo in BPM, beat times in s). Tempo from the median inter-beat interval."""
    import librosa
    tempo, frames = librosa.beat.beat_track(y=y, sr=sr, units="frames")
    times = librosa.frames_to_time(frames, sr=sr)
    if len(times) < 8:
        return None, times
    ibi = np.diff(times)
    med = np.median(ibi)
    good = np.abs(ibi - med) < 0.15 * med
    # averaging many frame-quantised intervals gives sub-frame tempo precision
    period = float(ibi[good].mean()) if good.mean() > 0.6 else float(med)
    return float(60.0 / period), times


def analyze_music(path: Path) -> dict:
    """Quick tempo analysis of an uploaded song (first 90 s at 22 kHz)."""
    import librosa
    y, sr = librosa.load(str(path), sr=22050, mono=True, duration=90)
    duration = librosa.get_duration(path=str(path))
    bpm, _ = _beats(y, sr)
    return {"bpm": round(bpm, 1) if bpm else None, "duration_s": round(float(duration), 1)}


def tempo_match(src_bpm: float, target_bpm: float) -> tuple[float, float]:
    """Pick half / normal / double-time feel that needs the least stretching.

    Returns (feel, rate): music tempo * feel is the step tempo, and the audio is
    played ``rate`` times faster (rate > 1 speeds up).
    """
    best = min((0.5, 1.0, 2.0), key=lambda f: abs(np.log(target_bpm / (src_bpm * f))))
    return best, target_bpm / (src_bpm * best)


def stretch_percent(src_bpm: float | None, target_bpm: float) -> float | None:
    if not src_bpm:
        return None
    _, rate = tempo_match(src_bpm, target_bpm)
    return round((rate - 1) * 100, 1)


def _time_stretch_long(y: np.ndarray, rate: float, chunk_sec: float = 20.0, ov_sec: float = 0.25) -> np.ndarray:
    """Phase-vocoder time stretch in overlapping chunks (keeps memory use small)."""
    import librosa
    if abs(rate - 1) < 1e-3:
        return y.copy()
    C, O = int(chunk_sec * SR), int(ov_sec * SR)
    if len(y) <= 1.5 * C:
        return librosa.effects.time_stretch(y, rate=rate).astype(np.float32)
    out = np.zeros(int(len(y) / rate) + SR, dtype=np.float32)
    ramp = max(1, int(2 * O / rate))
    for start in range(0, len(y), C):
        a, b = max(0, start - O), min(len(y), start + C + O)
        s = librosa.effects.time_stretch(y[a:b], rate=rate).astype(np.float32)
        w = np.ones(len(s), dtype=np.float32)
        r = min(ramp, len(s) // 2)
        if a > 0:
            w[:r] = np.linspace(0, 1, r)
        if b < len(y):
            w[-r:] = np.linspace(1, 0, r)
        o = int(round(a / rate))
        n = min(len(s), len(out) - o)
        out[o:o + n] += s[:n] * w[:n]
    return out[: int(len(y) / rate)]


def render_user_music(path: Path, phases: list[Phase], cue_level: float, cue_kind: str):
    """Stretch the patient's song phase by phase and lay step cues on its beats."""
    y = _load_audio(path)
    src_bpm, src_beats = _beats(y, SR)

    fade = int(0.05 * SR)                       # soften the loop seam
    y[:fade] *= np.linspace(0, 1, fade)
    y[-fade:] *= np.linspace(1, 0, fade)

    segments, beat_times, beat_bpms, details = [], [], [], []
    pos, t_out = 0, 0.0
    for ph in phases:
        if src_bpm:
            feel, rate = tempo_match(src_bpm, ph.bpm)
        else:
            feel, rate = 1.0, 1.0
        need = int(ph.seconds * rate * SR)
        reps = int(np.ceil((pos + need) / len(y))) + 1
        src = np.tile(y, reps)[pos:pos + need]
        seg = _time_stretch_long(src, rate)
        seg_dur = len(seg) / SR

        # step times for this segment
        period = 60.0 / ph.bpm
        if src_bpm:
            loop_beats = np.concatenate([src_beats + k * len(y) / SR for k in range(reps)])
            b = loop_beats[(loop_beats >= pos / SR) & (loop_beats < (pos + need) / SR)]
            b = (b - pos / SR) / rate                      # beat times inside the stretched segment
            if feel == 2.0 and len(b) > 1:                 # double time: add a step between beats
                mids = (b[:-1] + b[1:]) / 2
                b = np.sort(np.concatenate([b, mids]))
            elif feel == 0.5:                              # half time: every other beat is a step
                b = b[::2]
            # fill gaps the beat tracker missed so the cue never drops out
            if len(b) == 0:
                b = np.arange(0, seg_dur, period)
            filled = [b[0]] if b[0] < period else list(np.arange(b[0] % period, b[0], period)) + [b[0]]
            for x in b[1:]:
                while x - filled[-1] > 1.5 * period:
                    filled.append(filled[-1] + period)
                filled.append(x)
            b = np.asarray(filled)
        else:
            b = np.arange(0, seg_dur, period)
        b = b[b < seg_dur]

        segments.append(seg)
        beat_times.extend(t_out + b)
        beat_bpms.extend([ph.bpm] * len(b))
        details.append({"phase": ph.name, "bpm": ph.bpm, "feel": feel, "stretch_pct": round((rate - 1) * 100, 1)})
        t_out += seg_dur
        pos = (pos + need) % len(y)

    music = np.concatenate(segments)
    music /= np.abs(music).max() + 1e-9
    buf = np.zeros(len(music) + 2 * SR, dtype=np.float32)
    buf[: len(music)] = music * 0.85

    if cue_level > 0:
        for i, t in enumerate(beat_times):
            _add(buf, cue_sample(cue_kind, i % 2 == 0), t, cue_level)

    info = {"source_bpm": round(src_bpm, 1) if src_bpm else None, "phases": details,
            "beat_detected": bool(src_bpm)}
    return buf, np.asarray(beat_times), np.asarray(beat_bpms), t_out, info


# ========================================================================== main API
def generate_session(phases: list[Phase], style: str = "drums", music_path: Path | None = None,
                     cue_level: float = 0.5, cue_kind: str = "click") -> dict:
    """Render a therapy session. Returns audio (float32 mono), beat timeline and info."""
    cue_level = float(np.clip(cue_level, 0, 1))
    if music_path is not None:
        audio, beats, bpms, total, info = render_user_music(Path(music_path), phases, cue_level, cue_kind)
        info["style"] = "user_music"
    else:
        beats, bpms, total = beat_grid(phases)
        audio = render_style(style, beats, bpms, total)
        if cue_level > 0 and style != "metronome":
            for i, t in enumerate(beats):
                _add(audio, cue_sample(cue_kind, i % 2 == 0), t, cue_level * 0.8)
        info = {"style": style}

    audio = audio[: int((total + 1.0) * SR)]
    # master: fade in/out, normalise, soft-limit
    f = min(int(1.5 * SR), len(audio) // 4)
    audio[:f] *= np.linspace(0, 1, f)
    audio[-f:] *= np.linspace(1, 0, f)
    audio = np.tanh(1.2 * audio / (np.abs(audio).max() + 1e-9)) * 0.92

    return {"audio": audio.astype(np.float32), "sr": SR, "beats": beats.round(3).tolist(),
            "beat_bpm": [float(b) for b in bpms], "duration_s": round(total, 2), "info": info}


def save_audio(audio: np.ndarray, path: Path, sr: int = SR) -> Path:
    import soundfile as sf
    path = Path(path)
    try:
        sf.write(str(path), audio, sr, format="MP3", compression_level=0.25)
    except Exception:  # noqa: BLE001 - libsndfile without MP3 support -> WAV
        path = path.with_suffix(".wav")
        sf.write(str(path), audio, sr, subtype="PCM_16")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate a rhythmic walking-cue track.")
    ap.add_argument("--bpm", type=float, default=100, help="steps per minute")
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--style", default="drums", choices=list(STYLES))
    ap.add_argument("--music", type=Path, help="your own song (mp3/wav/flac/ogg) instead of a style")
    ap.add_argument("--cue", type=float, default=0.5, help="metronome cue loudness 0-1")
    ap.add_argument("--cue-sound", default="click", choices=list(CUE_SOUNDS))
    ap.add_argument("--out", type=Path, default=config.AUDIO_DIR / "session.mp3")
    args = ap.parse_args()

    phases = [Phase("Session", clamp_bpm(args.bpm), args.minutes * 60)]
    res = generate_session(phases, args.style, args.music, args.cue, args.cue_sound)
    out = save_audio(res["audio"], args.out)
    print(f"Saved {res['duration_s']:.0f}s track with {len(res['beats'])} step cues -> {out}")
    print(res["info"])


if __name__ == "__main__":
    main()
