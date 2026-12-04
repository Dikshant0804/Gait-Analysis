# GaitBeat — Parkinson's Disease Detection from Gait (LSTM) + Personalised Rhythmic Sound Therapy

An end-to-end project that

1. **detects Parkinson's disease from walking data.** A bidirectional **LSTM** with attention reads
   foot-pressure (vertical ground-reaction force, VGRF) signals from the PhysioNet *Gait in Parkinson's Disease* dataset
   and predicts *Parkinson's* vs *healthy control*;
2. **measures clinical gait parameters**: cadence, stride time, stride-time variability, stance/swing phase and asymmetry;
3. **generates a personalised walking beat (Rhythmic Auditory Stimulation, RAS).** The tempo starts at the patient's own
   cadence and rises gradually. The patient chooses the music: five generated styles, or their **own songs**, which are
   time-stretched so that every musical beat falls on a step;
4. runs everything in a **website** (Flask + vanilla JS): upload a gait file, see the prediction and charts, pick music,
   generate and play the session with animated left/right footsteps, or use a live in-browser metronome.

> ⚠️ Research / educational prototype — **not a medical device** and not a diagnostic tool.

---

## 1. Pipeline

```
 gait recording (.txt, 18 VGRF channels @100 Hz)
        │
        ├─► preprocessing: trim 3 s each end → ÷ body weight → each sensor ÷ its mean → 50 Hz → 4 s windows (50 % overlap) → z-score
        │        │
        │        └─► BiLSTM (2 × 48) → temporal attention → MLP → P(Parkinson's) per window → mean = recording prediction
        │
        └─► heel-strike / toe-off detection → cadence, stride time, variability (CV), stance/swing %, asymmetry
                 │
                 └─► RAS plan: warm-up (own cadence) → step-up → training (+10 %) → cool-down
                          │
                          └─► audio: generated style OR patient's song (beat-tracked + time-stretched) + step cue → MP3
```

## 2. Dataset

[PhysioNet — Gait in Parkinson's Disease (gaitpdb 1.0.0)](https://physionet.org/content/gaitpdb/1.0.0/):
93 patients with idiopathic Parkinson's disease and 72 healthy controls with recordings (the dataset description lists 73), from three studies (Ga, Ju, Si); 306 recordings in total. Each subject
walked at their usual pace for about 2 minutes. Eight force sensors under each foot were sampled at 100 Hz.
File names encode the group (`Pt` = patient, `Co` = control), e.g. `GaPt03_01.txt`.

Columns: `time, L1..L8, R1..R8, Total_L, Total_R`.

## 3. Model

| Component | Details |
|---|---|
| Input | 200 × 18 (4 s at 50 Hz, 16 sensors + 2 totals). Totals ÷ body weight; each sensor ÷ its own mean load (removes person-specific sensor gain/placement); z-scored |
| Encoder | 2-layer **bidirectional LSTM**, 48 units per direction, dropout 0.4 |
| Pooling | learned temporal attention (softmax weights over the 200 time steps) |
| Head | LayerNorm → Dense(32, ReLU) → Dropout → Dense(1) → sigmoid |
| Loss / optimiser | class-weighted BCE, AdamW (lr 5e-4, wd 1e-3), ReduceLROnPlateau, early stopping (patience 6) |
| Augmentation | random left↔right foot swap, random sensor dropout (up to 2 sensors), amplitude jitter, Gaussian noise |
| Split | **by subject** (stratified by study × class): 65 % train / 15 % val / 20 % test, so no person appears in two sets |
| Aggregation | windows → recording (mean probability) → subject (mean over recordings) |

## 4. Results

All numbers are on **people the model never saw in training**. Each window gets a prediction; window probabilities
are averaged per recording, and recordings are averaged per person.

**5-fold subject-wise cross-validation (main result, mean ± sd over folds)**

| Level | Accuracy | Sensitivity | Specificity | F1 | ROC AUC |
|---|---|---|---|---|---|
| Window (4 s) | 77.1 ± 9.0 % | 78.2 ± 14.6 % | 75.6 ± 12.1 % | 0.819 ± 0.087 | 0.865 ± 0.047 |
| Recording | 76.2 ± 12.3 % | 76.0 ± 18.1 % | 78.0 ± 13.6 % | 0.806 ± 0.118 | 0.870 ± 0.072 |
| **Subject** | **78.2 ± 8.9 %** | 77.7 ± 16.0 % | 79.1 ± 11.5 % | 0.793 ± 0.104 | **0.868 ± 0.068** |

**Held-out test split (33 people / 56 recordings; this is the model shipped with the website)**

| Level | n | Accuracy | Sensitivity | Specificity | F1 | ROC AUC |
|---|---|---|---|---|---|---|
| Window | 2915 | 75.4 % | 76.4 % | 73.0 % | 0.813 | 0.868 |
| Recording | 56 | 73.2 % | 76.9 % | 64.7 % | 0.800 | 0.867 |
| Subject | 33 | 78.8 % | 84.2 % | 71.4 % | 0.821 | 0.921 |

Plots: `models/plots/` (training curves, ROC, confusion matrix, gait-parameter box plots). They are also shown on the
website's *Model & results* page.

**Model selection (decided on validation subjects only)**

| Variant | Val subject acc / AUC | Note |
|---|---|---|
| Baseline BiLSTM 2×64, forces ÷ body weight | 0.84 / 0.90 | trained to 98 % train accuracy within 9 epochs: it memorised people |
| + stronger regularisation, sensor dropout | 0.84 / 0.94 | less overfitting |
| **+ per-sensor normalisation (final)** | **0.92 / 0.98** | removes person-specific sensor gain / placement |
| totals only (2 channels) | window AUC ≤ 0.83 | run stopped after 16 epochs, clearly behind: the 16 individual sensors carry most of the signal |

**What separates the groups (mean ± sd over all 306 recordings)**

| Parameter | Control | Parkinson's |
|---|---|---|
| Cadence (steps/min) | 111.3 ± 8.2 | 111.7 ± 11.7 |
| Stride-time CV (%) | 2.39 ± 1.06 | 2.82 ± 1.05 |
| Swing-time CV (%) | 3.44 ± 0.81 | 4.98 ± 2.43 |
| Swing asymmetry (%) | 2.12 ± 1.56 | 4.36 ± 4.57 |
| Stance phase (% of stride) | 60.9 ± 1.3 | 62.4 ± 2.2 |

Average walking speed (cadence) is almost identical. The patients in this dataset are mostly mild to moderate and
were tested on medication. What differs is gait **rhythm and regularity**: variability, asymmetry and a longer stance
phase. This is exactly what rhythmic cueing targets, and it is why a sequence model is needed rather than a simple
speed threshold.

**Limitations.** 165 people from one database. The fold-to-fold spread (subject accuracy 64–88 %) shows how much a
single small test split can vary. Performance on other sensors (e.g. smartphone IMUs), on early-stage disease and on
other movement disorders has not been evaluated.

## 5. Sound therapy (RAS) design

* **One beat = one step.** Cue tempo is in steps per minute.
* **Baseline** is the measured cadence (`120 / mean stride time`).
* **Progressive plan** when a Parkinsonian pattern is detected: warm-up at the baseline (20 %), step-up at +5 % (20 %),
  training at +10 % (40 %), cool-down at the baseline (20 %). If stride-time variability is very high (CV > 5 %), the
  increase is limited to +5 %. Without a Parkinsonian pattern, the session is a steady maintenance walk at the baseline.
  All values can be overridden in the UI.
* **Generated styles** (royalty-free, synthesised with NumPy): metronome, pop drums, gentle piano, calm ambient, dhol folk rhythm.
* **Patient's own music:** librosa beat-tracks the song. Half-time, normal or double-time feel is chosen to minimise
  stretching, the song is time-stretched with a phase vocoder (chunked, so long sessions use little memory), and step
  cues are placed on the song's own beats. Uploaded songs are ranked by how much tempo change they need.
* **Step cue:** click / woodblock / soft kick, alternating high (left) and low (right), with adjustable loudness.
* **Website player:** left/right footprints flash on each beat, synchronised to the audio. A live Web-Audio
  metronome with tap-to-measure cadence is also available.

## 6. How to run

```bash
pip install -r requirements.txt

python scripts/download_data.py        # ~300 MB → data/raw/gaitpdb/
python -m src.train                    # trains, evaluates, saves models/ (+ --cv 5 for cross-validation)
python app/server.py                   # open http://127.0.0.1:5000
```

The trained model (`models/gait_lstm.pt`) and six held-out demo recordings (`data/samples/`) are included, so the
website works without downloading the dataset or retraining.

Command-line tools:

```bash
python -m src.predict data/samples/<file>.txt                     # prediction + gait parameters + therapy plan
python -m src.sound_therapy --style dhol --bpm 104 --minutes 5    # generated style
python -m src.sound_therapy --music song.mp3 --bpm 100 --cue 0.6  # your own song, tempo-matched
```

## 7. Project structure

```
term_paper/
├── src/
│   ├── config.py           paths and hyper-parameters
│   ├── data_loader.py      dataset discovery, labels from file names, robust file parser
│   ├── preprocessing.py    trimming, body-weight normalisation, resampling, windowing, scaling
│   ├── gait_features.py    heel-strike detection → cadence, stride time, CV, stance/swing, asymmetry
│   ├── model.py            BiLSTM + attention classifier (PyTorch)
│   ├── train.py            subject-wise split, training, evaluation, plots, cross-validation
│   ├── predict.py          inference + explanation (attention) + therapy plan
│   └── sound_therapy.py    RAS plan, music synthesis, beat tracking, time-stretching, MP3 export
├── app/
│   ├── server.py           Flask app and REST API
│   ├── templates/          Home, Gait analysis, Sound therapy, Model & results
│   └── static/             CSS, dependency-free JS (charts, player, Web-Audio metronome)
├── scripts/download_data.py
├── models/                 trained weights, metrics.json, feature_summary.json, plots/
├── data/samples/           held-out demo recordings
└── outputs/                generated audio and uploads (git-ignored)
```

### REST API

| Method & path | Purpose |
|---|---|
| `GET /api/samples` | list demo recordings |
| `POST /api/predict` | `file` (upload) or `sample` → prediction, gait features, therapy plan, signals |
| `POST /api/plan` | `{cadence, probability, minutes, increase_pct}` → session plan |
| `POST /api/music/analyze` | `files[]`, `target_bpm` → tempo of each song and the stretch needed |
| `POST /api/therapy/generate` | `{phases, style \| music_id, cue_level, cue_sound}` → MP3 URL + beat timeline |

## 8. References

* Goldberger AL et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23), 2000.
* Hausdorff JM et al. *Rhythmic auditory stimulation modulates gait variability in Parkinson's disease.* Eur J Neurosci 26, 2007.
* Yogev G et al. *Dual tasking, gait rhythmicity, and Parkinson's disease: which aspects of gait are attention demanding?* Eur J Neurosci 22, 2005.
* Frenkel-Toledo S et al. *Treadmill walking as an external pacemaker to improve gait rhythm and stability in Parkinson's disease.* Mov Disord 20, 2005.
* Thaut MH et al. *Rhythmic auditory stimulation in gait training for Parkinson's disease patients.* Mov Disord 11, 1996.
* Hochreiter S, Schmidhuber J. *Long short-term memory.* Neural Computation 9(8), 1997.
