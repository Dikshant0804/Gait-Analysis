"""Clinical gait parameters computed from the total vertical ground-reaction force.

These interpretable parameters complement the LSTM prediction and drive the sound
therapy: the patient's own cadence is the starting tempo of the rhythmic cue.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt

from . import config


def _lowpass(sig: np.ndarray, fs: float, cutoff: float = 10.0) -> np.ndarray:
    b, a = butter(4, cutoff / (fs / 2), btype="low")
    return filtfilt(b, a, sig)


def detect_contacts(force: np.ndarray, fs: float = config.ORIG_FS) -> tuple[np.ndarray, np.ndarray]:
    """Return (heel_strikes, toe_offs) sample indices for one foot.

    A foot is "in contact" while its total force is above 10 % of its typical peak.
    Very short contacts / swings (sensor noise) are merged away.
    """
    f = _lowpass(np.asarray(force, dtype=float), fs)
    peak = np.percentile(f, 95)
    thr = 0.10 * peak
    if peak > 100:                 # signal in Newtons: never go below 20 N (sensor noise)
        thr = max(thr, 20.0)
    on = f > thr

    edges = np.diff(on.astype(np.int8))
    hs = np.flatnonzero(edges == 1) + 1
    to = np.flatnonzero(edges == -1) + 1
    if hs.size == 0 or to.size == 0:
        return np.array([], int), np.array([], int)

    # pair each heel strike with the next toe-off; drop implausible contacts
    min_stance, min_swing = int(0.20 * fs), int(0.10 * fs)
    strikes, offs = [], []
    for h in hs:
        nxt = to[to > h]
        if nxt.size == 0:
            break
        t = nxt[0]
        if t - h < min_stance:
            continue
        if offs and h - offs[-1] < min_swing:      # bounce: extend previous contact
            offs[-1] = t
            continue
        strikes.append(h)
        offs.append(t)
    return np.asarray(strikes, int), np.asarray(offs, int)


def _robust(values: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Keep physiologically plausible values and drop outliers (turns, stops)."""
    v = values[(values >= lo) & (values <= hi)]
    if v.size < 3:
        return v
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 + 1e-9
    return v[np.abs(v - med) <= 3 * mad]


def _cv(v: np.ndarray) -> float:
    return float(100 * v.std(ddof=1) / v.mean()) if v.size > 2 else float("nan")


def compute_gait_features(x: np.ndarray, fs: float = config.ORIG_FS) -> dict:
    """Compute spatio-temporal gait parameters from a raw (T, 18) recording."""
    per_foot = {}
    for side, col in (("left", config.TOTAL_L), ("right", config.TOTAL_R)):
        hs, to = detect_contacts(x[:, col], fs)
        stride = _robust(np.diff(hs) / fs, 0.6, 2.5)
        stance = _robust((to - hs) / fs, 0.25, 2.0)
        swing = _robust((hs[1:] - to[:-1]) / fs, 0.15, 1.2) if hs.size > 1 else np.array([])
        per_foot[side] = {"hs": hs, "stride": stride, "stance": stance, "swing": swing}

    strides = np.concatenate([per_foot[s]["stride"] for s in per_foot])
    swings = np.concatenate([per_foot[s]["swing"] for s in per_foot])
    stances = np.concatenate([per_foot[s]["stance"] for s in per_foot])

    # step time: interval between alternating left and right heel strikes
    events = sorted([(i, "L") for i in per_foot["left"]["hs"]] + [(i, "R") for i in per_foot["right"]["hs"]])
    steps = np.array([(b[0] - a[0]) / fs for a, b in zip(events, events[1:]) if a[1] != b[1]])
    steps = _robust(steps, 0.25, 1.25)

    if strides.size < 3:
        return {"valid": False, "message": "Could not detect enough strides in this recording."}

    stride_mean = float(np.mean(strides))
    sw_l, sw_r = per_foot["left"]["swing"], per_foot["right"]["swing"]
    asym = (
        float(100 * abs(np.log(sw_l.mean() / sw_r.mean())))
        if sw_l.size and sw_r.size else float("nan")
    )

    feats = {
        "valid": True,
        "duration_s": round(x.shape[0] / fs, 1),
        "n_strides": int(strides.size),
        "cadence_spm": round(120.0 / stride_mean, 1),               # steps per minute
        "stride_time_s": round(stride_mean, 3),
        "stride_time_cv_pct": round(_cv(strides), 2),
        "step_time_s": round(float(np.mean(steps)), 3) if steps.size else None,
        "stance_pct": round(100 * float(np.mean(stances)) / stride_mean, 1) if stances.size else None,
        "swing_pct": round(100 * float(np.mean(swings)) / stride_mean, 1) if swings.size else None,
        "swing_time_cv_pct": round(_cv(swings), 2) if swings.size > 2 else None,
        "swing_asymmetry_pct": round(asym, 2) if np.isfinite(asym) else None,
    }
    return feats


# Approximate reference values for healthy older adults (for display only).
REFERENCE = {
    "cadence_spm": "≈ 100–120",
    "stride_time_s": "≈ 1.0–1.2",
    "stride_time_cv_pct": "≈ < 3",
    "stance_pct": "≈ 60–62",
    "swing_pct": "≈ 38–40",
    "swing_time_cv_pct": "≈ < 4",
    "swing_asymmetry_pct": "≈ < 5",
}

LABELS = {
    "cadence_spm": ("Cadence", "steps/min"),
    "stride_time_s": ("Stride time", "s"),
    "stride_time_cv_pct": ("Stride-time variability (CV)", "%"),
    "step_time_s": ("Step time", "s"),
    "stance_pct": ("Stance phase", "% of stride"),
    "swing_pct": ("Swing phase", "% of stride"),
    "swing_time_cv_pct": ("Swing-time variability (CV)", "%"),
    "swing_asymmetry_pct": ("Swing asymmetry", "%"),
    "n_strides": ("Strides analysed", ""),
    "duration_s": ("Recording length", "s"),
}
