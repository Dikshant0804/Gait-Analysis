"""Loading the PhysioNet "Gait in Parkinson's Disease" (gaitpdb) dataset.

Each recording is a text file with 19 whitespace-separated columns sampled at 100 Hz:
    col 1      time (s)
    cols 2-9   vertical ground reaction force (N) of 8 sensors under the LEFT foot
    cols 10-17 vertical ground reaction force (N) of 8 sensors under the RIGHT foot
    col 18     total force under the left foot
    col 19     total force under the right foot

File names encode the study, the group and the subject, e.g. ``GaPt03_02.txt``:
    Ga / Ju / Si  -> study (Yogev / Hausdorff / Frenkel-Toledo)
    Pt / Co       -> Parkinson's patient / healthy control
    03            -> subject number,   02 -> walking trial
Trial ``_10`` in the Ga study is a dual-task walk (walking while subtracting serial 7s).
"""
from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

FILE_RE = re.compile(
    r"^(?P<study>Ga|Ju|Si)(?P<group>Co|Pt)(?P<num>\d+)_(?P<trial>\d+)\.txt$", re.IGNORECASE
)


@dataclass(frozen=True)
class Recording:
    path: Path
    subject: str     # e.g. "GaPt03" - all trials of one person share this id
    study: str
    label: int       # 1 = Parkinson's disease, 0 = healthy control
    trial: int

    @property
    def name(self) -> str:
        return self.path.stem


def list_recordings(raw_dir: Path = config.RAW_DIR, exclude_dual_task: bool = False) -> list[Recording]:
    """Find every gait recording in ``raw_dir`` (searched recursively)."""
    recs = []
    for p in sorted(Path(raw_dir).rglob("*.txt")):
        m = FILE_RE.match(p.name)
        if not m:
            continue  # demographics.txt, format.txt, SHA256SUMS.txt ...
        trial = int(m["trial"])
        if exclude_dual_task and trial == 10:
            continue
        study = m["study"].capitalize()
        group = m["group"].capitalize()
        recs.append(Recording(
            path=p,
            subject=f"{study}{group}{int(m['num']):02d}",
            study=study,
            label=1 if group == "Pt" else 0,
            trial=trial,
        ))
    return recs


def parse_gait_table(source: str | bytes | Path) -> np.ndarray:
    """Parse a gait recording into an array of shape (T, 18) with the force channels.

    Accepts the PhysioNet 19-column text format (time + 18 channels) or an 18-column
    file without the time column. Whitespace, comma or semicolon separated; a header
    row is skipped automatically.
    """
    if isinstance(source, Path):
        text = source.read_text(errors="ignore")
    elif isinstance(source, bytes):
        text = source.decode("utf-8", errors="ignore")
    else:
        text = source

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        raise ValueError("The file is empty.")

    first = lines[0]
    sep = "," if "," in first else (";" if ";" in first else r"\s+")
    first_token = re.split(r"[,;\s]+", first.strip())[0]
    try:
        float(first_token)
        header = None
    except ValueError:
        header = 0

    df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=header, engine="c")
    df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna(axis=0)
    arr = df.to_numpy(dtype=np.float32)

    if arr.shape[1] >= 19:
        arr = arr[:, 1:19]          # drop the time column
    elif arr.shape[1] != 18:
        raise ValueError(
            f"Expected 19 columns (time + 18 force channels) or 18 force channels, got {arr.shape[1]}."
        )
    if arr.shape[0] < config.ORIG_FS * 10:
        raise ValueError("Recording is too short - at least 10 seconds of walking (1000 rows at 100 Hz) are needed.")
    return arr


def load_recording(rec: Recording | Path) -> np.ndarray:
    path = rec.path if isinstance(rec, Recording) else Path(rec)
    return parse_gait_table(path)


def load_demographics(raw_dir: Path = config.RAW_DIR) -> pd.DataFrame | None:
    """Return the demographics table shipped with the dataset (if present)."""
    for p in Path(raw_dir).rglob("demographics.txt"):
        try:
            return pd.read_csv(p, sep="\t")
        except Exception:  # noqa: BLE001 - informative only
            return None
    return None
