"""Central configuration for the Parkinson's gait detection + sound therapy project."""
from pathlib import Path

# ----------------------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "gaitpdb"        # extracted PhysioNet *.txt files
CACHE_DIR = DATA_DIR / "processed"            # preprocessed recordings (npz cache)
SAMPLES_DIR = DATA_DIR / "samples"            # held-out recordings used by the website demo
MODEL_DIR = ROOT / "models"
PLOTS_DIR = MODEL_DIR / "plots"
OUTPUT_DIR = ROOT / "outputs"
AUDIO_DIR = OUTPUT_DIR / "audio"              # generated therapy tracks
UPLOAD_DIR = OUTPUT_DIR / "uploads"           # music / gait files uploaded through the website

MODEL_PATH = MODEL_DIR / "gait_lstm.pt"
METRICS_PATH = MODEL_DIR / "metrics.json"
FEATURE_SUMMARY_PATH = MODEL_DIR / "feature_summary.json"

DATASET_URL = (
    "https://physionet.org/static/published-projects/gaitpdb/"
    "gait-in-parkinsons-disease-1.0.0.zip"
)

# ---------------------------------------------------------------------------- signal
ORIG_FS = 100            # Hz - sampling rate of the PhysioNet gaitpdb recordings
MODEL_FS = 50            # Hz - recordings are downsampled before going into the LSTM
WINDOW = 200             # samples at MODEL_FS  (4 s  ~ 3-4 gait cycles)
HOP = 100                # 50 % overlap between windows
TRIM_SEC = 3.0           # seconds dropped at start/end (gait initiation / termination)
PREPROC_VERSION = 2      # bump when prepare_recording changes (invalidates the cache)
N_CHANNELS = 18          # 8 left-foot sensors, 8 right-foot sensors, total L, total R
CHANNEL_NAMES = (
    [f"L{i}" for i in range(1, 9)] + [f"R{i}" for i in range(1, 9)] + ["Total_L", "Total_R"]
)
TOTAL_L, TOTAL_R = 16, 17   # column index of the total-force channels

# ----------------------------------------------------------------------------- model
HIDDEN_SIZE = 48
NUM_LAYERS = 2
DROPOUT = 0.4
BIDIRECTIONAL = True

# -------------------------------------------------------------------------- training
SEED = 42
BATCH_SIZE = 64
EPOCHS = 30
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 1e-3
PATIENCE = 6             # early-stopping patience (epochs without val-loss improvement)
TEST_SIZE = 0.20         # fraction of *subjects* held out for testing
VAL_SIZE = 0.15          # fraction of *subjects* used for validation / early stopping

# ---------------------------------------------------------------------- sound therapy
AUDIO_SR = 44100
MIN_BPM, MAX_BPM = 60, 140
MAX_SESSION_MIN = 15

for _d in (CACHE_DIR, SAMPLES_DIR, MODEL_DIR, PLOTS_DIR, AUDIO_DIR, UPLOAD_DIR):
    _d.mkdir(parents=True, exist_ok=True)
