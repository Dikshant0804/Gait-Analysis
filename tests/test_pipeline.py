"""Fast tests for the data, feature, model and sound-therapy components.

Run:  python -m pytest -q
"""
import numpy as np
import pytest
import torch

from src import config, sound_therapy as st
from src.data_loader import FILE_RE, parse_gait_table
from src.gait_features import compute_gait_features
from src.model import GaitLSTM
from src.preprocessing import Standardizer, make_windows, prepare_recording


def synthetic_walk(seconds=60, stride=1.1, fs=100, bw=700.0):
    """Idealised VGRF: each foot loaded for 60 % of the stride, feet half a stride apart."""
    t = np.arange(int(seconds * fs)) / fs
    out = np.zeros((len(t), 18), dtype=np.float32)
    for side, offset in ((0, 0.0), (1, stride / 2)):
        phase = ((t - offset) % stride) / stride
        stance = phase < 0.6
        force = np.where(stance, bw * np.sin(np.pi * phase / 0.6) ** 0.8, 0.0)
        out[:, 8 * side:8 * side + 8] = force[:, None] / 8
        out[:, 16 + side] = force
    return out


def to_text(x, fs=100):
    t = np.arange(len(x)) / fs
    return "\n".join("\t".join(f"{v:.2f}" for v in [ti, *row]) for ti, row in zip(t, x))


def test_filename_pattern():
    m = FILE_RE.match("GaPt03_02.txt")
    assert m and m["group"] == "Pt" and m["trial"] == "02"
    assert FILE_RE.match("demographics.txt") is None


def test_parser_accepts_tab_and_csv_with_header():
    x = synthetic_walk(15)
    a = parse_gait_table(to_text(x))
    csv = "time," + ",".join(config.CHANNEL_NAMES) + "\n" + to_text(x).replace("\t", ",")
    b = parse_gait_table(csv)
    assert a.shape == b.shape == (1500, 18)
    np.testing.assert_allclose(a, b)


def test_parser_rejects_short_or_wrong_files():
    with pytest.raises(ValueError):
        parse_gait_table(to_text(synthetic_walk(5)))
    with pytest.raises(ValueError):
        parse_gait_table("1 2 3\n4 5 6\n" * 2000)


def test_gait_features_recover_known_cadence():
    f = compute_gait_features(synthetic_walk(60, stride=1.2))
    assert f["valid"]
    assert f["cadence_spm"] == pytest.approx(100, abs=1.5)      # 120 / 1.2 s
    assert f["stride_time_cv_pct"] < 1.0
    assert f["stance_pct"] == pytest.approx(60, abs=3)


def test_preprocessing_and_model_shapes():
    x = prepare_recording(synthetic_walk(60))
    assert np.mean(x[:, 16] + x[:, 17]) == pytest.approx(1.0, rel=0.05)   # body-weight normalised
    w = make_windows(x)
    assert w.shape[1:] == (config.WINDOW, 18)
    w = Standardizer().fit(w).transform(w)
    logits, attn = GaitLSTM()(torch.from_numpy(w[:4]), return_attention=True)
    assert logits.shape == (4,) and attn.shape == (4, config.WINDOW)
    assert torch.allclose(attn.sum(1), torch.ones(4), atol=1e-5)


def test_plan_progressive_for_pd_and_steady_for_control():
    pd = st.recommend_plan({"valid": True, "cadence_spm": 100, "stride_time_cv_pct": 2.5}, 0.9, minutes=10)
    assert pd["target_bpm"] == 110 and len(pd["phases"]) == 4
    assert sum(p["seconds"] for p in pd["phases"]) == pytest.approx(600)
    co = st.recommend_plan({"valid": True, "cadence_spm": 112}, 0.1, minutes=5)
    assert co["target_bpm"] == 112 and len(co["phases"]) == 1


def test_tempo_match_prefers_half_or_double_time():
    assert st.tempo_match(60, 120) == (2.0, 1.0)
    feel, rate = st.tempo_match(128, 100)
    assert feel == 1.0 and rate == pytest.approx(100 / 128)


@pytest.mark.parametrize("style", list(st.STYLES))
def test_every_style_renders_beats_at_the_plan_tempo(style):
    phases = [st.Phase("A", 100, 6), st.Phase("B", 120, 6)]
    res = st.generate_session(phases, style, cue_level=0.3)
    beats = np.array(res["beats"])
    assert np.isfinite(res["audio"]).all() and np.abs(res["audio"]).max() <= 1.0
    assert np.diff(beats[:10]) == pytest.approx(0.6, abs=1e-3)      # 100 steps/min
    assert np.diff(beats[-5:]) == pytest.approx(0.5, abs=1e-3)      # 120 steps/min
