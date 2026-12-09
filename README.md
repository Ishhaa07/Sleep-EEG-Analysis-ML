# Sleep Disorder Prediction Using Machine Learning (TSMix EEG Sleep Staging)

An end-to-end academic machine learning application for **Sleep Stage Classification from EEG Signals** using the **TSMixer (Google Research 2023)** All-MLP deep learning architecture and real Polysomnography data from the **PhysioNet Sleep-EDF Database Expanded**.

> ⚠️ **ACADEMIC & MEDICAL DISCLAIMER:**  
> This system is an academic machine-learning project for sleep EEG stage classification. It is **not** a medical device and does **not** provide a clinical diagnosis for sleep disorders (such as insomnia, sleep apnea, or narcolepsy). Sleep staging is an automated research component intended to assist sleep architecture analysis. Results should never replace professional medical evaluation.

---

## 📌 1. Project Overview & Problem Statement

Sleep stage scoring is the foundational prerequisite for clinical sleep architecture assessment and sleep disorder diagnosis. Traditional sleep scoring requires certified sleep technologists to manually inspect 8 hours of multi-channel Polysomnography (PSG) recordings in contiguous 30-second epochs — a process that is labor-intensive, costly, and subject to inter-rater variability.

This project delivers a **complete, reproducible software system** that:
1. Acquires real human PSG data from PhysioNet.
2. Validates raw EDF files and handles missing channels/corrupted headers.
3. Processes and filters single-channel EEG signals (`EEG Fpz-Cz`).
4. Segments signals into 30-second epochs with standard 5-class AASM label mapping (Wake, N1, N2, N3, REM).
5. Trains a **TSMixer** deep-learning classifier with **zero subject-level data leakage**.
6. Compares performance against a **Bidirectional LSTM Baseline**.
7. Provides an interactive **Streamlit Web Application** for EEG visualization, frequency domain analysis (FFT/PSD), and sleep stage prediction.

---

## 🏗️ 2. System Architecture

```
                                  [ PhysioNet Sleep-EDF Dataset ]
                                                 │
                                                 ▼
                                     [ Data Acquisition & Validation ]
                                 (RESUMABLE DOWNLOAD + HEADER CHECK)
                                                 │
                                                 ▼
                                     [ EEG Preprocessing Pipeline ]
                                 (BANDPASS FILTER 0.5-30Hz + Z-SCORE)
                                                 │
                                                 ▼
                                     [ Epoch Segmentation (30s) ]
                                 (AASM 5-CLASS LABEL MAPPING: W,N1,N2,N3,R)
                                                 │
                                                 ▼
                                     [ Subject-Wise Data Split ]
                                  (100% DISJOINT: TRAIN / VAL / TEST)
                                                 │
                                                 ▼
                                     [ TSMix Deep Learning Model ]
                                 ├── Temporal-Mixing MLP Block
                                 ├── Feature-Mixing MLP Block
                                 └── Residual Connections + LayerNorm
                                                 │
                                                 ▼
                                     [ Evaluation & Baseline ]
                                 (ACCURACY, MACRO F1, COHEN'S KAPPA VS LSTM)
                                                 │
                                                 ▼
                                    [ Streamlit Web Application ]
                                 (HYPNOGRAM VISUALIZATION & PREDICTION)
```

---

## 📊 3. Dataset Information

* **Dataset:** PhysioNet Sleep-EDF Database Expanded (v1.0.0)
* **License:** Open Data Commons Attribution License v1.0 (Open Access)
* **Signal Channel:** `EEG Fpz-Cz` (Primary, 100 Hz sampling rate)
* **Epoch Length:** 30 seconds (3,000 samples per epoch)
* **Target Classes (AASM 5-Class System):**
  1. `Wake (W)` — Code 0
  2. `N1` (Light NREM Sleep) — Code 1
  3. `N2` (Intermediate NREM Sleep) — Code 2
  4. `N3` (Deep Slow-Wave Sleep, S3 + S4) — Code 3
  5. `REM` (Rapid Eye Movement Sleep) — Code 4

---

## 🚀 4. Quick Start & Execution Guide

### Prerequisites
- Python 3.9+
- Virtual environment (recommended)

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Download Dataset
Downloads a reproducible subset (default: 20 subjects, ~1.5 GB):
```bash
python -m data.download_dataset --subset-subjects 20
```

### Step 3: Validate Dataset
Inspects raw EDF headers and checks channels, sample rates, and annotations:
```bash
python -m utils.validation
```

### Step 4: Preprocess EEG Signals
Filters, normalizes, segments into 30s epochs, and saves data:
```bash
python -m preprocessing.pipeline
```

### Step 5: Train TSMix Model
Runs training with subject-wise splitting and weighted cross-entropy loss:
```bash
# Quick test mode (3 epochs):
python -m training.train_tsmix --quick-test

# Full training:
python -m training.train_tsmix
```

### Step 6: Train Baseline LSTM Model
```bash
python -m training.train_lstm
```

### Step 7: Evaluate Models & Generate Reports
```bash
python -m training.evaluate
```

### Step 8: Launch Streamlit Web Application
```bash
streamlit run app.py
```

---

## 🧪 5. Automated Testing

Run the test suite to verify model shapes, preprocessing logic, and zero subject leakage:
```bash
pytest tests/ -v
```

Specifically verify subject-wise leakage prevention:
```bash
pytest tests/test_no_subject_leakage.py -v
```

---

## 📁 6. Project Directory Structure

```
sleep-disorder-prediction/
├── app.py                      # Streamlit Multi-Page Web Application
├── predict.py                  # Standalone Inference Service API
├── requirements.txt            # Python Dependencies
├── PROJECT_AUDIT.md            # Phase 1 Project & Dataset Audit Report
├── README.md                   # Project Documentation
├── VIVA_GUIDE.md               # College Viva Q&A Guide
├── config/
│   └── config.yaml             # Central Configuration YAML
├── data/
│   ├── download_dataset.py     # PhysioNet Dataset Downloader
│   ├── raw/                    # Raw EDF Files (Git Ignored)
│   ├── processed/              # Processed NumPy Epochs (Git Ignored)
│   └── invalid/                # Isolated Rejected Recordings
├── models/
│   ├── tsmix.py                # TSMixer Architecture Implementation
│   ├── lstm.py                 # Bidirectional LSTM Baseline Architecture
│   └── checkpoints/            # Saved Model Weights (.pt)
├── preprocessing/
│   ├── loader.py               # MNE EDF File Loader
│   ├── filters.py              # Bandpass Filtering (0.5-30 Hz)
│   ├── artifact_removal.py     # Spike & Flatline Artifact Detector
│   ├── normalization.py        # Z-Score Signal Normalization
│   ├── segmentation.py         # 30s Epoching & AASM Label Mapping
│   └── pipeline.py             # Preprocessing Pipeline Orchestrator
├── training/
│   ├── dataset.py              # PyTorch Dataset + Subject-Wise Splitter
│   ├── train_tsmix.py          # TSMix Training Loop
│   ├── train_lstm.py           # LSTM Baseline Training Loop
│   └── evaluate.py             # Model Evaluation & Metrics Generator
├── analysis/
│   ├── fft.py                  # Fast Fourier Transform & Band Power
│   ├── psd.py                  # Welch Power Spectral Density
│   └── visualization.py        # Plotly Charts & Hypnograms
├── utils/
│   ├── logging_utils.py        # Structured Logging
│   ├── metrics.py              # Accuracy, F1, Kappa, Confusion Matrix
│   ├── seed.py                 # Reproducibility Seed Utility
│   └── validation.py           # Dataset Quality Check & Validator
├── tests/                      # Pytest Test Suite
└── reports/                    # Generated JSON Reports
```

---

## 🔒 7. Ethics, Limitations & Future Work

### Limitations
1. **Single-Channel Focus:** The primary pipeline utilizes `EEG Fpz-Cz`. Multi-channel EOG/EMG fusion could further improve N1/REM separation.
2. **Sleep Stage Target:** The Sleep-EDF dataset contains sleep stage annotations, not direct clinical disorder labels.

### Future Work
1. Incorporate multi-channel EOG + EMG for enhanced REM sleep boundary detection.
2. Integrate clinical PSG datasets with explicit Sleep Apnea / Hypopnea annotations (e.g., PhysioNet Apnea-ECG or CAP Database).
