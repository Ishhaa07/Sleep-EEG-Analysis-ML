# Sleep Disorder Prediction Using Machine Learning (TSMixer EEG Sleep Staging)

An end-to-end academic machine learning application for **Sleep Stage Classification from EEG Signals** using the **TSMixer (Google Research 2023)** deep learning architecture and real Polysomnography data from the **PhysioNet Sleep-EDF Database Expanded**.

> **Academic & Medical Disclaimer:** This is an academic machine-learning project for sleep EEG stage classification. It is not a medical device and does not provide clinical diagnosis or replace professional medical evaluation.

---

## 1. Project Overview

Traditional sleep stage scoring requires trained sleep technologists to manually inspect Polysomnography (PSG) recordings. This process is time-consuming and subject to inter-rater variability.

This project aims to develop an automated system that:

1. Acquires real PSG data from PhysioNet.
2. Validates raw EDF files.
3. Processes and filters EEG signals.
4. Segments signals into 30-second epochs.
5. Maps sleep stages into five classes: Wake, N1, N2, N3 and REM.
6. Trains a TSMixer deep-learning classifier.
7. Compares performance with a Bidirectional LSTM baseline.
8. Provides an interactive Streamlit application for EEG visualization and sleep-stage prediction.

## 2. System Architecture

The project follows this pipeline:

1. Dataset acquisition and validation.
2. EEG preprocessing.
3. 30-second epoch segmentation.
4. Subject-wise train, validation and test splitting.
5. TSMixer model training.
6. LSTM baseline training.
7. Model evaluation.
8. Streamlit web application.

## 3. Dataset Information

- **Dataset:** PhysioNet Sleep-EDF Database Expanded
- **Signal Channel:** EEG Fpz-Cz
- **Sampling Rate:** 100 Hz
- **Epoch Length:** 30 seconds
- **Samples per Epoch:** 3,000
- **Classification:** Five sleep stages.

### Target Classes

| Sleep Stage | Description | Code |
|---|---|---|
| Wake | Awake state | 0 |
| N1 | Light NREM sleep | 1 |
| N2 | Intermediate NREM sleep | 2 |
| N3 | Deep NREM sleep | 3 |
| REM | Rapid Eye Movement sleep | 4 |

## 4. Technologies Used

- Python
- PyTorch
- NumPy
- Pandas
- MNE
- SciPy
- Scikit-learn
- Streamlit
- Plotly
- PyYAML

## 5. Installation and Execution

### Prerequisites
- Python 3.9 or above
- Git
- Virtual environment (recommended)

### Step 1: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Download Dataset

```bash
python -m data.download_dataset --subset-subjects 20
```

### Step 3: Validate Dataset

```bash
python -m utils.validation
```

### Step 4: Preprocess EEG Signals

```bash
python -m preprocessing.pipeline
```

### Step 5: Train TSMixer Model

Quick test:

```bash
python -m training.train_tsmix --quick-test
```

Full training:

```bash
python -m training.train_tsmix
```

### Step 6: Train LSTM Baseline

```bash
python -m training.train_lstm
```

### Step 7: Evaluate Models

```bash
python -m training.evaluate
```

### Step 8: Launch Web Application

```bash
streamlit run app.py
```

## 6. Automated Testing

Run the complete test suite:

```bash
pytest tests/ -v
```

Test subject-wise data leakage prevention:

```bash
pytest tests/test_no_subject_leakage.py -v
```

## 7. Project Directory Structure

```text
Sleep-EEG-Analysis-using-Machine-Learning/
├── app.py
├── predict.py
├── requirements.txt
├── README.md
├── PROJECT_AUDIT.md
├── FINAL_IMPLEMENTATION_REPORT.md
├── VIVA_GUIDE.md
├── config/
│   └── config.yaml
├── data/
│   └── download_dataset.py
├── models/
│   ├── lstm.py
│   └── tsmix.py
├── preprocessing/
│   ├── artifact_removal.py
│   ├── filters.py
│   ├── loader.py
│   ├── normalization.py
│   ├── pipeline.py
│   └── segmentation.py
├── training/
│   ├── dataset.py
│   ├── evaluate.py
│   ├── train_lstm.py
│   └── train_tsmix.py
├── analysis/
│   ├── fft.py
│   ├── psd.py
│   └── visualization.py
├── utils/
│   ├── logging_utils.py
│   ├── metrics.py
│   ├── seed.py
│   └── validation.py
├── tests/
└── reports/
```

## 8. Evaluation Metrics

The models are evaluated using:

- Accuracy
- Macro F1-score
- Cohen's Kappa
- Confusion Matrix

## 9. Limitations

1. The primary pipeline focuses on a single EEG channel (EEG Fpz-Cz).
2. Sleep-stage classification is not the same as clinical sleep-disorder diagnosis.
3. Model performance depends on dataset quality and subject-wise data distribution.

## 10. Future Work

1. Incorporate multiple EEG, EOG and EMG channels.
2. Improve classification of N1 and REM sleep stages.
3. Explore additional clinical datasets.
4. Improve model performance and deployment capabilities.

---

**Note:** This project is developed for academic and research purposes.