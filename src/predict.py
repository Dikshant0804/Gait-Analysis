"""Inference: gait recording -> Parkinson's probability, gait parameters and therapy plan.

Usage:
    python -m src.predict data/samples/GaPt03_01.txt
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from . import config
from .data_loader import parse_gait_table
from .gait_features import compute_gait_features
from .model import GaitLSTM
from .preprocessing import Standardizer, make_windows, prepare_recording
from .sound_therapy import recommend_plan


class ParkinsonPredictor:
    def __init__(self, model_path: Path = config.MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"No trained model at {model_path}. Run:  python -m src.train")
        ckpt = torch.load(model_path, map_location="cpu", weights_only=True)
        self.model = GaitLSTM(**ckpt["hparams"])
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval()
        self.scaler = Standardizer.from_dict(ckpt["scaler"])
        self.threshold = float(ckpt.get("threshold", 0.5))
        self.pp = ckpt["preprocessing"]

    @torch.no_grad()
    def predict(self, raw: np.ndarray, fs: int = config.ORIG_FS) -> dict:
        x = prepare_recording(raw, fs)
        windows = make_windows(x, self.pp["window"], self.pp["hop"])
        xb = torch.from_numpy(self.scaler.transform(windows))
        logits, attn = self.model(xb, return_attention=True)
        probs = torch.sigmoid(logits).numpy()
        prob = float(probs.mean())
        label = int(prob >= self.threshold)
        agree = float(np.mean((probs >= self.threshold) == label))

        # explainability: the most confident window and where the attention focused
        k = int(np.argmax(probs) if label else np.argmin(probs))
        fs_m = self.pp["model_fs"]
        return {
            "probability": round(prob, 4),
            "label": label,
            "label_text": "Parkinson's disease" if label else "Healthy control",
            "confidence": round(prob if label else 1 - prob, 4),
            "window_agreement": round(agree, 3),
            "n_windows": int(len(probs)),
            "window_probs": [round(float(p), 4) for p in probs],
            "window_sec": self.pp["window"] / fs_m,
            "hop_sec": self.pp["hop"] / fs_m,
            "attention_example": {
                "window_index": k,
                "start_s": round(k * self.pp["hop"] / fs_m + self.pp["trim_sec"], 2),
                "fs": fs_m,
                "total_left": windows[k][:, config.TOTAL_L].round(4).tolist(),
                "total_right": windows[k][:, config.TOTAL_R].round(4).tolist(),
                "attention": attn[k].numpy().round(5).tolist(),
            },
        }

    def analyze(self, raw: np.ndarray, fs: int = config.ORIG_FS, minutes: float = 10) -> dict:
        prediction = self.predict(raw, fs)
        features = compute_gait_features(raw, fs)
        plan = recommend_plan(features, prediction["probability"], minutes)

        # 20 s preview of the total force under each foot (25 Hz is enough for display)
        step = max(1, fs // 25)
        seg = raw[: fs * 20: step]
        preview = {
            "fs": fs / step,
            "total_left": seg[:, config.TOTAL_L].round(1).tolist(),
            "total_right": seg[:, config.TOTAL_R].round(1).tolist(),
        }
        return {"prediction": prediction, "features": features, "therapy_plan": plan, "signal_preview": preview}


def main() -> None:
    ap = argparse.ArgumentParser(description="Predict Parkinson's disease from a gait recording.")
    ap.add_argument("file", type=Path)
    args = ap.parse_args()
    raw = parse_gait_table(args.file)
    res = ParkinsonPredictor().analyze(raw)
    p, f, plan = res["prediction"], res["features"], res["therapy_plan"]
    print(f"\n{args.file.name}:  {p['label_text']}  (P(PD) = {p['probability']:.3f}, "
          f"{p['window_agreement'] * 100:.0f}% of {p['n_windows']} windows agree)")
    print("Gait parameters:", json.dumps({k: v for k, v in f.items() if k != 'valid'}, indent=2))
    print(f"Therapy: start {plan['baseline_bpm']} -> target {plan['target_bpm']} steps/min")
    for ph in plan["phases"]:
        print(f"  {ph['name']:<15} {ph['bpm']:>5.0f} bpm  {ph['seconds'] / 60:.1f} min")


if __name__ == "__main__":
    main()
