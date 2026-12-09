# COLLEGE DEMONSTRATION & VIVA PREPARATION GUIDE

**Project Title:** Sleep Disorder Prediction Using Machine Learning (TSMix EEG Sleep Staging)

---

### Q1: What problem are we solving?
**Answer:**  
We are automating the process of **Sleep Stage Classification** from single-channel EEG signals. Traditionally, a trained sleep specialist must manually review an 8-hour Polysomnography (PSG) recording broken into hundreds of 30-second windows (epochs). This project automates epoch-by-epoch sleep scoring into 5 stages using deep learning.

---

### Q2: Why use EEG signals for sleep staging?
**Answer:**  
Electroencephalography (EEG) directly records the brain's macroscopic electrical activity. Brain wave frequencies and amplitudes change drastically across different sleep states:
- **Wake:** High frequency, low amplitude alpha/beta waves (8–30 Hz).
- **N1/N2:** Theta waves (4–8 Hz), sleep spindles (12–14 Hz), and K-complexes.
- **N3 (Deep Sleep):** High amplitude, slow Delta waves (0.5–4 Hz).
- **REM Sleep:** Low-voltage, mixed-frequency activity similar to wakefulness with rapid eye movement.

---

### Q3: Where does the EEG data come from?
**Answer:**  
From the **PhysioNet Sleep-EDF Database Expanded (v1.0.0)**. It is a widely benchmarked, open-access dataset containing whole-night Polysomnographic sleep recordings of human subjects, manually annotated by experts according to Rechtschaffen & Kales (R&K) sleep scoring rules.

---

### Q4: What is an EDF file?
**Answer:**  
**EDF (European Data Format)** and **EDF+** are standard open file formats designed for exchanging multi-channel biological and physiological signal recordings (EEG, EOG, EMG, ECG). EDF headers store signal sampling rates, amplitude calibrations, physical dimensions, and channel names.

---

### Q5: How is the EEG preprocessed?
**Answer:**  
1. **Loading & Channel Selection:** Extract `EEG Fpz-Cz` sampled at 100 Hz using MNE.
2. **Filtering:** FIR Bandpass filter (0.5 Hz to 30.0 Hz) to remove low-frequency baseline drift and high-frequency muscle/powerline noise.
3. **Segmentation:** Slice continuous signal into non-overlapping 30-second epochs (3,000 samples each).
4. **Artifact Removal:** Reject epochs containing extreme voltage spikes (>500 µV) or flatline signals.
5. **Z-Score Normalization:** Zero-mean and unit-variance scaling per channel for numeric stability during neural network training.

---

### Q6: What is FFT (Fast Fourier Transform)?
**Answer:**  
FFT is an efficient mathematical algorithm that converts a time-domain signal (amplitude over time) into its frequency-domain spectrum (magnitude across different frequencies). It tells us which frequencies (e.g., 2 Hz Delta vs 10 Hz Alpha) dominate a given EEG epoch.

---

### Q7: What are Delta, Theta, Alpha, and Beta bands?
**Answer:**  
- **Delta (0.5 – 4 Hz):** Predominant in deep N3 sleep.
- **Theta (4 – 8 Hz):** Characteristic of light N1 sleep and drowsiness.
- **Alpha (8 – 13 Hz):** Present during relaxed wakefulness (especially with eyes closed).
- **Beta (13 – 30 Hz):** Dominant during active alert wakefulness and mental concentration.

---

### Q8: Why use TSMix (TSMixer)?
**Answer:**  
**TSMixer** (Google Research, 2023) is a modern **All-MLP architecture** designed specifically for time-series data. It replaces complex attention mechanisms and recurrent cells with simple, stacked Multi-Layer Perceptrons (MLPs). It achieves state-of-the-art accuracy with much faster training and inference speed.

---

### Q9: What is Temporal Mixing?
**Answer:**  
Temporal Mixing applies MLPs **across the time dimension** (sequence length). It allows the model to learn relationships, trends, and oscillations over time within an epoch (e.g., detecting a 1-second sleep spindle inside a 30-second epoch).

---

### Q10: What is Feature Mixing?
**Answer:**  
Feature Mixing applies MLPs **across the feature/channel dimension**. It allows the network to combine information across different feature representations or channels at each time step.

---

### Q11: What is a Residual Connection?
**Answer:**  
A Residual Connection computes $\text{Output} = F(x) + x$, adding the input directly to the layer's output. This prevents vanishing gradients in deep architectures and allows gradients to flow directly through the network during backpropagation.

---

### Q12: Why TSMix instead of LSTM?
**Answer:**  
LSTMs process sequence steps sequentially, which prevents full GPU parallelization and can lead to slow training and gradient degradation over long sequences (3,000 time steps). TSMix processes the entire time series in parallel using MLPs, resulting in significantly faster training, lower memory overhead, and equal or superior classification performance.

---

### Q13: How did we prevent Data Leakage?
**Answer:**  
We implemented strict **Subject-Wise Splitting**. Epochs belonging to the same subject are kept exclusively inside one set (either Train, Validation, or Test). No subject's data is shared across splits. We verified this programmatically using an automated test `test_no_subject_leakage.py` that fails if `train_subjects ∩ test_subjects ≠ ∅`.

---

### Q14: What evaluation metrics did we use?
**Answer:**  
- **Accuracy:** Overall proportion of correctly predicted epochs.
- **Macro F1-Score:** Unweighted average F1 across all 5 classes (essential due to class imbalance).
- **Per-Class F1 / Precision / Recall:** Performance for each specific stage (W, N1, N2, N3, REM).
- **Cohen's Kappa:** Measures inter-rater agreement accounting for chance.
- **Confusion Matrix:** Shows exact misclassifications between stages.

---

### Q15: What exactly does the model predict?
**Answer:**  
The model predicts the **Sleep Stage** (Wake, N1, N2, N3, or REM) of each 30-second EEG epoch along with a prediction confidence probability score.

---

### Q16: Is this a medical diagnosis tool?
**Answer:**  
**No.** It is an automated sleep stage classification system. While sleep staging is a core step in clinical sleep analysis, this software does not diagnose medical conditions like sleep apnea or insomnia.

---

### Q17: What are the current limitations?
**Answer:**  
1. Uses a single EEG channel (`EEG Fpz-Cz`); adding EOG/EMG signals could improve light sleep (N1) vs REM separation.
2. N1 stage is naturally underrepresented in EEG datasets (~5-8% of total sleep), making it harder to classify than N2 or Wake.

---

### Q18: What can be added in future work?
**Answer:**  
- Multi-modal signal fusion (EEG + EOG + EMG + Respiration).
- Integration with real-time wearable EEG headbands.
- Extension to direct Apnea-Hypopnea Event Detection using respiratory signals.
