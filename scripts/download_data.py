"""Download and extract the PhysioNet "Gait in Parkinson's Disease" dataset (~300 MB zip).

Usage (from the project root):
    python scripts/download_data.py
The gait files end up in data/raw/gaitpdb/.
"""
from __future__ import annotations

import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

ZIP_PATH = config.DATA_DIR / "raw" / "gaitpdb.zip"


def download(url: str, dest: Path, retries: int = 8) -> None:
    """Download with resume support (the PhysioNet server sometimes drops long transfers)."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, retries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                if r.status == 200 and have:      # server ignored the range -> start over
                    have = 0
                total = have + int(r.headers.get("Content-Length", 0))
                with open(dest, "ab" if have else "wb") as f:
                    while chunk := r.read(1 << 20):
                        f.write(chunk)
                        have += len(chunk)
                        print(f"\r  {have / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
            print()
            return
        except urllib.error.HTTPError as e:
            if e.code == 416:                     # range not satisfiable -> already complete
                return
            print(f"\n  attempt {attempt} failed: {e}")
        except Exception as e:  # noqa: BLE001
            print(f"\n  attempt {attempt} failed: {e} - resuming")
    raise SystemExit("Download failed. Download the zip manually from https://physionet.org/content/gaitpdb/1.0.0/")


def main() -> None:
    if any(config.RAW_DIR.glob("*.txt")):
        print(f"Dataset already present in {config.RAW_DIR}")
        return
    if not (ZIP_PATH.exists() and zipfile.is_zipfile(ZIP_PATH)):
        print(f"Downloading {config.DATASET_URL}")
        download(config.DATASET_URL, ZIP_PATH)

    print("Extracting...")
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ZIP_PATH) as z:
        for member in z.infolist():
            name = Path(member.filename).name
            if member.is_dir() or not name.endswith((".txt", ".xls")):
                continue
            with z.open(member) as src, open(config.RAW_DIR / name, "wb") as dst:
                shutil.copyfileobj(src, dst)
    n = len(list(config.RAW_DIR.glob("*_*.txt")))
    print(f"Extracted {n} gait recordings to {config.RAW_DIR}")


if __name__ == "__main__":
    main()
