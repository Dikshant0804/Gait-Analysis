"""Train and evaluate the gait LSTM on the PhysioNet gaitpdb dataset.

Usage (from the project root):
    python -m src.train                 # train/val/test split by subject, save model + plots
    python -m src.train --cv 5          # additionally run 5-fold subject-wise cross-validation
    python -m src.train --epochs 10     # quicker run

Splitting is done by SUBJECT, never by window or by recording, so no person appears in
both the training and the test set (otherwise accuracy would be wildly optimistic).
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402
from torch import nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

from . import config  # noqa: E402
from .data_loader import Recording, list_recordings, load_recording  # noqa: E402
from .gait_features import compute_gait_features  # noqa: E402
from .model import GaitLSTM, count_parameters  # noqa: E402
from .preprocessing import Standardizer, make_windows, prepare_recording  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------------- data
def load_dataset(recs: list[Recording]) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Preprocess every recording once and cache the result on disk."""
    tag = f"v{config.PREPROC_VERSION}_fs{config.MODEL_FS}_trim{config.TRIM_SEC:g}"
    cache = config.CACHE_DIR / f"prepared_{tag}.npz"
    feat_cache = config.CACHE_DIR / "gait_features.json"   # computed on raw signals

    if cache.exists() and feat_cache.exists():
        data = dict(np.load(cache))
        feats = json.loads(feat_cache.read_text())
        if all(r.name in data and r.name in feats for r in recs):
            print(f"Loaded {len(recs)} preprocessed recordings from cache")
            return data, feats

    data, feats = {}, {}
    t0 = time.time()
    for i, r in enumerate(recs, 1):
        raw = load_recording(r)
        data[r.name] = prepare_recording(raw)
        feats[r.name] = compute_gait_features(raw)
        if i % 25 == 0 or i == len(recs):
            print(f"  preprocessed {i}/{len(recs)} recordings ({time.time() - t0:.0f}s)")
    np.savez_compressed(cache, **data)
    feat_cache.write_text(json.dumps(feats))
    return data, feats


def split_subjects(recs: list[Recording], seed: int = config.SEED):
    subj = sorted({r.subject for r in recs})
    info = {r.subject: (r.study, r.label) for r in recs}
    strata = [f"{info[s][0]}{info[s][1]}" for s in subj]      # stratify by study x class
    trval, test = train_test_split(subj, test_size=config.TEST_SIZE, stratify=strata, random_state=seed)
    strata_tv = [f"{info[s][0]}{info[s][1]}" for s in trval]
    train, val = train_test_split(
        trval, test_size=config.VAL_SIZE / (1 - config.TEST_SIZE), stratify=strata_tv, random_state=seed
    )
    return set(train), set(val), set(test)


def build_windows(recs: list[Recording], data: dict[str, np.ndarray]):
    X, y, rec_idx = [], [], []
    for i, r in enumerate(recs):
        w = make_windows(data[r.name])
        X.append(w)
        y.append(np.full(len(w), r.label, dtype=np.float32))
        rec_idx.append(np.full(len(w), i))
    return np.concatenate(X), np.concatenate(y), np.concatenate(rec_idx)


# ------------------------------------------------------------------------- training
def augment(xb: torch.Tensor) -> torch.Tensor:
    """Light, physiologically plausible augmentation for gait windows."""
    b = xb.shape[0]
    # swap left and right foot (the more affected side differs between patients)
    swap = torch.rand(b, device=xb.device) < 0.5
    if swap.any():
        perm = list(range(8, 16)) + list(range(0, 8)) + [17, 16]
        xb = torch.where(swap[:, None, None], xb[:, :, perm], xb)
    # sensor dropout: in half of the windows zero up to two individual sensors
    mask = torch.ones(b, 1, xb.shape[2], device=xb.device)
    for _ in range(2):
        idx = torch.randint(0, 16, (b,), device=xb.device)
        hit = torch.rand(b, device=xb.device) < 0.5
        mask[hit, 0, idx[hit]] = 0
    xb = xb * mask
    xb = xb * (1 + 0.1 * torch.randn(b, 1, 1, device=xb.device))       # amplitude jitter
    return xb + 0.05 * torch.randn_like(xb)                             # sensor noise


@torch.no_grad()
def predict_proba(model: nn.Module, X: np.ndarray, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch]).to(DEVICE)
        out.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(out) if out else np.array([])


def train_model(Xtr, ytr, Xva, yva, epochs: int, verbose: bool = True):
    model = GaitLSTM().to(DEVICE)
    pos_weight = torch.tensor([(ytr == 0).sum() / max((ytr == 1).sum(), 1)], dtype=torch.float32, device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optim = torch.optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, factor=0.5, patience=3)

    loader = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)),
                        batch_size=config.BATCH_SIZE, shuffle=True, drop_last=True)
    Xva_t, yva_t = torch.from_numpy(Xva).to(DEVICE), torch.from_numpy(yva).to(DEVICE)

    history = {k: [] for k in ("train_loss", "train_acc", "val_loss", "val_acc", "val_auc")}
    best_loss, best_state, bad_epochs = float("inf"), None, 0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        tot_loss, correct, n = 0.0, 0, 0
        for xb, yb in loader:
            xb, yb = augment(xb.to(DEVICE)), yb.to(DEVICE)
            logits = model(xb)
            loss = criterion(logits, yb)
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            tot_loss += loss.item() * len(xb)
            correct += ((logits > 0).float() == yb).sum().item()
            n += len(xb)

        model.eval()
        with torch.no_grad():
            val_logits = torch.cat([model(Xva_t[i:i + 512]) for i in range(0, len(Xva_t), 512)])
            val_loss = criterion(val_logits, yva_t).item()
            val_prob = torch.sigmoid(val_logits).cpu().numpy()
        val_acc = float(((val_prob > 0.5) == yva).mean())
        val_auc = float(roc_auc_score(yva, val_prob)) if len(np.unique(yva)) > 1 else float("nan")

        history["train_loss"].append(tot_loss / n)
        history["train_acc"].append(correct / n)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_auc"].append(val_auc)
        sched.step(val_loss)

        improved = val_loss < best_loss - 1e-4
        if improved:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        if verbose:
            print(f"  epoch {epoch:02d}  loss {tot_loss / n:.4f}  acc {correct / n:.3f} | "
                  f"val loss {val_loss:.4f}  acc {val_acc:.3f}  auc {val_auc:.3f}"
                  f"{'  *' if improved else ''}  ({time.time() - t0:.0f}s)")
        if bad_epochs >= config.PATIENCE:
            if verbose:
                print(f"  early stopping (no val-loss improvement for {config.PATIENCE} epochs)")
            break

    model.load_state_dict(best_state)
    return model, history


# ----------------------------------------------------------------------- evaluation
def binary_metrics(y_true, prob, thr: float = 0.5) -> dict:
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(prob) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * sens / (prec + sens) if prec + sens else 0.0
    auc = roc_auc_score(y_true, prob) if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "n": int(len(y_true)),
        "accuracy": round(float((tp + tn) / len(y_true)), 4),
        "sensitivity": round(float(sens), 4),
        "specificity": round(float(spec), 4),
        "precision": round(float(prec), 4),
        "f1": round(float(f1), 4),
        "auc": round(float(auc), 4),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def evaluate(model, recs, data, scaler) -> tuple[dict, dict]:
    X, y, rec_idx = build_windows(recs, data)
    prob = predict_proba(model, scaler.transform(X))

    rec_prob = np.array([prob[rec_idx == i].mean() for i in range(len(recs))])
    rec_y = np.array([r.label for r in recs])

    subjects = sorted({r.subject for r in recs})
    subj_prob = np.array([np.mean([p for p, r in zip(rec_prob, recs) if r.subject == s]) for s in subjects])
    subj_y = np.array([next(r.label for r in recs if r.subject == s) for s in subjects])

    metrics = {
        "window": binary_metrics(y, prob),
        "recording": binary_metrics(rec_y, rec_prob),
        "subject": binary_metrics(subj_y, subj_prob),
    }
    raw = {"window": (y, prob), "recording": (rec_y, rec_prob), "subject": (subj_y, subj_prob)}
    return metrics, raw


# --------------------------------------------------------------------------- plots
def save_plots(history: dict, raw: dict, feats: dict, recs: list[Recording]) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    teal, coral = "#257de0", "#f47230"   # palette slots 1-2 (validated, CVD-safe)

    # training curves
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ep = np.arange(1, len(history["train_loss"]) + 1)
    ax[0].plot(ep, history["train_loss"], color=teal, label="train")
    ax[0].plot(ep, history["val_loss"], color=coral, label="validation")
    ax[0].set(title="Loss (BCE)", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(ep, history["train_acc"], color=teal, label="train accuracy")
    ax[1].plot(ep, history["val_acc"], color=coral, label="val accuracy")
    ax[1].plot(ep, history["val_auc"], color=coral, ls="--", label="val AUC")
    ax[1].set(title="Window-level accuracy / AUC", xlabel="epoch", ylim=(0.4, 1.0))
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "training_curves.png", dpi=130)
    plt.close(fig)

    # ROC curves
    fig, ax = plt.subplots(figsize=(5, 4.6))
    for level, color in (("window", "#94a3b8"), ("recording", coral), ("subject", teal)):
        yt, pr = raw[level]
        if len(np.unique(yt)) > 1:
            fpr, tpr, _ = roc_curve(yt, pr)
            ax.plot(fpr, tpr, color=color, lw=2, label=f"{level} (AUC {roc_auc_score(yt, pr):.3f})")
    ax.plot([0, 1], [0, 1], color="#cbd5e1", ls=":")
    ax.set(title="ROC - held-out test subjects", xlabel="False-positive rate", ylabel="True-positive rate")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "roc_curve.png", dpi=130)
    plt.close(fig)

    # confusion matrix (recording level - what the website predicts for one uploaded file)
    yt, pr = raw["recording"]
    cm = confusion_matrix(yt, (pr >= 0.5).astype(int), labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.4, 4))
    ax.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=16,
                color="white" if v > cm.max() / 2 else "#1e293b")
    ax.set_xticks([0, 1], ["Control", "Parkinson's"])
    ax.set_yticks([0, 1], ["Control", "Parkinson's"])
    ax.set(xlabel="Predicted", ylabel="True", title="Confusion matrix (test recordings)")
    ax.grid(False)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    # gait-parameter comparison across the full dataset
    keys = [("cadence_spm", "Cadence (steps/min)"), ("stride_time_s", "Stride time (s)"),
            ("stride_time_cv_pct", "Stride-time CV (%)"), ("swing_asymmetry_pct", "Swing asymmetry (%)")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, (k, title) in zip(axes, keys):
        groups = []
        for lab in (0, 1):
            vals = [feats[r.name].get(k) for r in recs if r.label == lab and feats[r.name].get("valid")]
            groups.append([v for v in vals if v is not None and np.isfinite(v)])
        bp = ax.boxplot(groups, tick_labels=["Control", "Parkinson's"], patch_artist=True, showfliers=False)
        for patch, c in zip(bp["boxes"], (teal, coral)):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        ax.set_title(title)
    fig.suptitle("Gait parameters - full dataset", y=1.02)
    fig.tight_layout()
    fig.savefig(config.PLOTS_DIR / "gait_features.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def feature_summary(feats: dict, recs: list[Recording]) -> dict:
    out = {}
    keys = ["cadence_spm", "stride_time_s", "stride_time_cv_pct", "stance_pct",
            "swing_pct", "swing_time_cv_pct", "swing_asymmetry_pct"]
    for k in keys:
        out[k] = {}
        for lab, name in ((0, "control"), (1, "parkinsons")):
            v = np.array([feats[r.name][k] for r in recs
                          if r.label == lab and feats[r.name].get("valid") and feats[r.name].get(k) is not None],
                         dtype=float)
            v = v[np.isfinite(v)]
            out[k][name] = {"mean": round(float(v.mean()), 3), "std": round(float(v.std()), 3), "n": int(v.size)}
    return out


def copy_samples(test_recs: list[Recording], per_class: int = 3) -> None:
    """Copy a few held-out recordings so the website demo works without the full dataset."""
    for old in config.SAMPLES_DIR.glob("*.txt"):
        old.unlink()
    for label in (1, 0):
        chosen, studies = [], set()
        for r in sorted(test_recs, key=lambda r: (r.trial, r.subject)):
            if r.label == label and r.trial == 1 and r.study not in studies:
                chosen.append(r)
                studies.add(r.study)
            if len(chosen) == per_class:
                break
        for r in chosen:
            shutil.copy(r.path, config.SAMPLES_DIR / r.path.name)
    print(f"Copied demo samples to {config.SAMPLES_DIR}")


# ------------------------------------------------------------------------------ main
def _run_fold(args) -> dict:
    """Train and test one CV fold (runs in its own process)."""
    fold, tr_s, va_s, te_s, recs, epochs, threads = args
    torch.set_num_threads(threads)
    set_seed(config.SEED + fold)
    data, _ = load_dataset(recs)                 # read from the on-disk cache
    tr = [r for r in recs if r.subject in tr_s]
    va = [r for r in recs if r.subject in va_s]
    te = [r for r in recs if r.subject in te_s]
    Xtr, ytr, _ = build_windows(tr, data)
    Xva, yva, _ = build_windows(va, data)
    scaler = Standardizer().fit(Xtr)
    model, _ = train_model(scaler.transform(Xtr), ytr, scaler.transform(Xva), yva, epochs, verbose=False)
    m, _ = evaluate(model, te, data, scaler)
    print(f"  fold {fold}: recording acc {m['recording']['accuracy']:.3f}  subject acc "
          f"{m['subject']['accuracy']:.3f}  subject AUC {m['subject']['auc']:.3f}", flush=True)
    return m


def cross_validate(recs, k: int, epochs: int, jobs: int) -> dict:
    """Subject-wise stratified k-fold CV; folds are trained in parallel processes."""
    from concurrent.futures import ProcessPoolExecutor
    import os

    subjects = sorted({r.subject for r in recs})
    info = {r.subject: (r.study, r.label) for r in recs}
    strata = np.array([f"{info[s][0]}{info[s][1]}" for s in subjects])
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=config.SEED)
    jobs = max(1, min(jobs, k))
    threads = max(1, (os.cpu_count() or 4) // jobs)
    tasks = []
    for f, (tr_i, te_i) in enumerate(skf.split(subjects, strata), 1):
        tr_all = [subjects[i] for i in tr_i]
        tr_s, va_s = train_test_split(tr_all, test_size=0.15, stratify=strata[tr_i], random_state=config.SEED)
        tasks.append((f, set(tr_s), set(va_s), {subjects[i] for i in te_i}, recs, epochs, threads))
    print(f"\nCross-validation: {k} folds, {jobs} in parallel x {threads} threads")
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        folds = list(ex.map(_run_fold, tasks))
    summary = {}
    for level in ("window", "recording", "subject"):
        summary[level] = {
            met: {"mean": round(float(np.mean([f[level][met] for f in folds])), 4),
                  "std": round(float(np.std([f[level][met] for f in folds])), 4)}
            for met in ("accuracy", "sensitivity", "specificity", "f1", "auc")
        }
    return {"k": k, "summary": summary}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=config.EPOCHS)
    ap.add_argument("--cv", type=int, default=0, help="number of subject-wise CV folds (0 = skip)")
    ap.add_argument("--jobs", type=int, default=5, help="parallel processes for cross-validation")
    ap.add_argument("--exclude-dual-task", action="store_true", help="drop the Ga dual-task walks (trial 10)")
    args = ap.parse_args()

    set_seed(config.SEED)
    recs = list_recordings(exclude_dual_task=args.exclude_dual_task)
    if not recs:
        raise SystemExit(f"No recordings found in {config.RAW_DIR}. Run:  python scripts/download_data.py")
    n_pd = sum(r.label for r in recs)
    subj = {r.subject: r.label for r in recs}
    print(f"Found {len(recs)} recordings ({n_pd} PD / {len(recs) - n_pd} control) "
          f"from {len(subj)} subjects ({sum(subj.values())} PD / {len(subj) - sum(subj.values())} control)")
    print(f"Device: {DEVICE}")

    data, feats = load_dataset(recs)

    tr_s, va_s, te_s = split_subjects(recs)
    tr = [r for r in recs if r.subject in tr_s]
    va = [r for r in recs if r.subject in va_s]
    te = [r for r in recs if r.subject in te_s]
    print(f"Subjects  train {len(tr_s)} | val {len(va_s)} | test {len(te_s)}")

    Xtr, ytr, _ = build_windows(tr, data)
    Xva, yva, _ = build_windows(va, data)
    print(f"Windows   train {len(Xtr)} | val {len(Xva)}   shape {Xtr.shape[1:]} (time steps, channels)")

    scaler = Standardizer().fit(Xtr)
    t0 = time.time()
    model, history = train_model(scaler.transform(Xtr), ytr, scaler.transform(Xva), yva, args.epochs)
    train_time = time.time() - t0

    test_metrics, raw = evaluate(model, te, data, scaler)
    val_metrics, _ = evaluate(model, va, data, scaler)
    print("\nTest results (held-out subjects):")
    for level, m in test_metrics.items():
        print(f"  {level:<10} n={m['n']:<5} acc {m['accuracy']:.3f}  sens {m['sensitivity']:.3f}  "
              f"spec {m['specificity']:.3f}  F1 {m['f1']:.3f}  AUC {m['auc']:.3f}")

    torch.save({
        "state_dict": model.state_dict(),
        "hparams": model.hparams,
        "scaler": scaler.to_dict(),
        "preprocessing": {"model_fs": config.MODEL_FS, "window": config.WINDOW, "hop": config.HOP,
                          "trim_sec": config.TRIM_SEC},
        "threshold": 0.5,
    }, config.MODEL_PATH)

    metrics = {
        "dataset": {
            "recordings": len(recs), "recordings_pd": n_pd, "recordings_control": len(recs) - n_pd,
            "subjects": len(subj), "subjects_pd": sum(subj.values()),
            "subjects_control": len(subj) - sum(subj.values()),
        },
        "split": {"train_subjects": len(tr_s), "val_subjects": len(va_s), "test_subjects": len(te_s),
                  "train_windows": int(len(Xtr)), "val_windows": int(len(Xva)),
                  "test_subject_ids": sorted(te_s)},
        "model": {**model.hparams, "parameters": count_parameters(model),
                  "window_sec": config.WINDOW / config.MODEL_FS, "model_fs": config.MODEL_FS},
        "training": {"epochs_run": len(history["train_loss"]), "seconds": round(train_time, 1),
                     "device": str(DEVICE), "history": history},
        "validation": val_metrics,
        "test": test_metrics,
    }
    copy_samples(te)
    save_plots(history, raw, feats, recs)
    config.FEATURE_SUMMARY_PATH.write_text(json.dumps(feature_summary(feats, recs), indent=2))

    if args.cv:
        metrics["cross_validation"] = cross_validate(recs, args.cv, args.epochs, args.jobs)
        print("\nCross-validation (mean ± std):")
        for level, m in metrics["cross_validation"]["summary"].items():
            print(f"  {level:<10} acc {m['accuracy']['mean']:.3f} ± {m['accuracy']['std']:.3f}   "
                  f"AUC {m['auc']['mean']:.3f} ± {m['auc']['std']:.3f}")

    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"\nSaved model to {config.MODEL_PATH}\nSaved metrics/plots to {config.MODEL_DIR}")


if __name__ == "__main__":
    main()
