"""Signal preprocessing: trimming, body-weight normalisation, resampling, windowing, scaling."""
from __future__ import annotations

from math import gcd

import numpy as np
from scipy.signal import resample_poly

from . import config


def prepare_recording(x: np.ndarray, fs: int = config.ORIG_FS) -> np.ndarray:
    """Raw (T, 18) force signals in Newton -> body-weight normalised signals at MODEL_FS.

    * the first/last TRIM_SEC seconds are removed (gait initiation and termination),
    * every channel is divided by the subject's body-weight proxy (mean of total left +
      total right force while walking), which removes the influence of body mass,
    * the signal is low-pass filtered and resampled to MODEL_FS.
    """
    x = np.asarray(x, dtype=np.float32)
    trim = int(config.TRIM_SEC * fs)
    if x.shape[0] > 2 * trim + config.WINDOW * fs // config.MODEL_FS:
        x = x[trim:-trim]

    bw = float(np.mean(x[:, config.TOTAL_L] + x[:, config.TOTAL_R]))
    if not np.isfinite(bw) or bw <= 1e-6:
        bw = float(np.abs(x).max()) or 1.0
    x = x / bw

    # Each of the 16 individual sensors is divided by its own mean load. Sensor gain and the
    # exact position under the foot differ from person to person; without this step the LSTM
    # learns to recognise *people* instead of *gait*. Totals stay in body-weight units.
    sensor_mean = x[:, :16].mean(axis=0)
    x[:, :16] = x[:, :16] / np.maximum(sensor_mean, 0.01)

    if fs != config.MODEL_FS:
        g = gcd(int(fs), config.MODEL_FS)
        x = resample_poly(x, config.MODEL_FS // g, int(fs) // g, axis=0)
    return x.astype(np.float32)


def make_windows(x: np.ndarray, window: int = config.WINDOW, hop: int = config.HOP) -> np.ndarray:
    """Slice a (T, C) signal into overlapping windows -> (N, window, C)."""
    if x.shape[0] < window:
        pad = np.zeros((window - x.shape[0], x.shape[1]), dtype=x.dtype)
        x = np.concatenate([x, pad])
    starts = range(0, x.shape[0] - window + 1, hop)
    return np.stack([x[s:s + window] for s in starts]).astype(np.float32)


class Standardizer:
    """Per-channel z-score scaling, fitted on the training windows only."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = None if std is None else np.asarray(std, dtype=np.float32)

    def fit(self, windows: np.ndarray) -> "Standardizer":
        flat = windows.reshape(-1, windows.shape[-1])
        self.mean = flat.mean(axis=0).astype(np.float32)
        self.std = (flat.std(axis=0) + 1e-6).astype(np.float32)
        return self

    def transform(self, windows: np.ndarray) -> np.ndarray:
        return ((windows - self.mean) / self.std).astype(np.float32)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Standardizer":
        return cls(d["mean"], d["std"])
