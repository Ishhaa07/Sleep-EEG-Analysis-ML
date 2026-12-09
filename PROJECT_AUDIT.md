# PROJECT AUDIT — Sleep Disorder Prediction Using Machine Learning

**Date:** 2026-09-02  
**Phase:** 1 — Research & Audit  
**Status:** Awaiting user approval before proceeding to implementation

---

## 1. Workspace Status

The workspace at `c:\Users\PUSKAL TOMAR\OneDrive\Desktop\Major Project 2026-27` was **empty** at the start of this audit. No existing code, reports, presentations, notebooks, or datasets were found. This is a fresh project.

---

## 2. Dataset Inspection — PhysioNet Sleep-EDF Database Expanded (v1.0.0)

### 2.1 Source & Access

| Property | Value |
|---|---|
| **Full Name** | Sleep-EDF Database Expanded |
| **Version** | 1.0.0 |
| **URL** | https://physionet.org/content/sleep-edfx/1.0.0/ |
| **DOI** | https://doi.org/10.13026/C2X676 |
| **License** | Open Data Commons Attribution License v1.0 |
| **Access** | **Open Access** — no credentialing or login required |
| **Total Size** | ~8.1 GB (uncompressed) |
| **Creator** | Bob Kemp, MCH Westeinde Hospital, The Netherlands |
| **Published** | Oct 24, 2013 (expanded March 2018) |

### 2.2 Studies Included

The dataset contains recordings from **two separate studies**:

#### Sleep Cassette (SC) Study
- **153 PSG files** from a 1987–1991 study of age effects on sleep
- **Subjects:** Healthy Caucasians aged 25–101, no sleep-related medication
- **Recording:** ~20 hours each, two subsequent day-night periods at home
- **Equipment:** Modified cassette-tape recorder
- **File naming:** `SC4ssNEO-PSG.edf` where `ss` = subject number, `N` = night
- **Missing recordings:** First nights of subjects 36 and 52; second night of subject 13

#### Sleep Telemetry (ST) Study
- **44 PSG files** from a 1994 study of temazepam effects on sleep
- **Subjects:** 22 Caucasian males and females with **mild difficulty falling asleep** (otherwise healthy), no other medication
- **Recording:** ~9 hours in hospital, two nights (one temazepam, one placebo)
- **Equipment:** Miniature telemetry system
- **File naming:** `ST7ssNJ0-PSG.edf` where `ss` = subject number, `N` = night

### 2.3 Total Recordings

| Study | PSG Files | Hypnogram Files | Subjects (approx) |
|---|---|---|---|
| Sleep Cassette (SC) | 153 | 153 | ~78 (most have 2 nights) |
| Sleep Telemetry (ST) | 44 | 44 | 22 (2 nights each) |
| **Total** | **197** | **197** | **~100** |

### 2.4 Signal Channels

#### Common to all recordings:
| Channel Name | Type | Sampling Rate |
|---|---|---|
| `EEG Fpz-Cz` | EEG | 100 Hz |
| `EEG Pz-Oz` | EEG | 100 Hz |
| `EOG horizontal` | EOG | 100 Hz |
| `EMG submental` | EMG | 1 Hz (SC), 100 Hz (ST) |
| `Event marker` | Marker | 1 Hz |

#### Additional channels in SC files only:
| Channel Name | Type | Sampling Rate |
|---|---|---|
| `Resp oro-nasal` | Respiration | 1 Hz |
| `Temp rectal` | Temperature | 1 Hz |

> **IMPORTANT:** SC and ST files have **different channel counts and sampling rates for EMG.** The system must handle this variation.

### 2.5 File Format

- **PSG files:** EDF (European Data Format)
- **Hypnogram files:** EDF+ (with annotations)
- Both comply with EDF+ specifications
- Headers contain anonymized patient info (gender + age only)

### 2.6 Annotation Structure — Sleep Stage Labels

Hypnograms are manually scored in **30-second contiguous epochs** using the 1968 Rechtschaffen & Kales manual.

**Raw annotation labels found in the dataset:**

| Annotation String | Meaning | R&K Stage |
|---|---|---|
| `Sleep stage W` | Wakefulness | W |
| `Sleep stage 1` | NREM Stage 1 | S1 |
| `Sleep stage 2` | NREM Stage 2 | S2 |
| `Sleep stage 3` | NREM Stage 3 | S3 |
| `Sleep stage 4` | NREM Stage 4 | S4 |
| `Sleep stage R` | REM Sleep | R |
| `Movement time` | Movement artifact | M |
| `Sleep stage ?` | Not scored / unscored | ? |

### 2.7 Standard 5-Class Mapping (AASM Convention)

For modern classification, R&K stages are mapped to the AASM 5-class system:

| R&K Stage(s) | AASM Class | Integer Label |
|---|---|---|
| W | **Wake (W)** | 0 |
| 1 | **N1** | 1 |
| 2 | **N2** | 2 |
| 3, 4 | **N3** (combined) | 3 |
| R | **REM** | 4 |

`Movement time` and `Sleep stage ?` epochs are **excluded** from classification.

---

## 3. CRITICAL FINDING — Prediction Target

### ⚠️ The dataset does NOT contain sleep disorder diagnosis labels.

The PhysioNet Sleep-EDF database provides **sleep-stage annotations** (W, N1, N2, N3, REM), NOT clinical disorder diagnoses (e.g., insomnia, sleep apnea, narcolepsy).

**The available dataset supports sleep-stage classification/prediction rather than direct clinical sleep-disorder diagnosis.**

### What the model CAN predict:
- The **sleep stage** of a given 30-second EEG epoch (5-class: W, N1, N2, N3, REM)

### What the model CANNOT claim:
- Clinical diagnosis of insomnia, sleep apnea, narcolepsy, or any named sleep disorder
- Medical assessment of any kind

### Project Title Reconciliation

The project title "Sleep Disorder Prediction" is retained, but the system will be explicitly framed as:

> **"Sleep Stage Classification from EEG using a TSMix Deep Learning Model"**
> 
> Sleep stage analysis is a fundamental component of sleep disorder diagnosis. Disruptions in normal sleep architecture (e.g., reduced N3, fragmented REM) are hallmarks of various sleep disorders. This system automates the sleep-staging process, which is a prerequisite for clinical sleep assessment.

### Alternative Datasets with Actual Disorder Labels (Investigated)

| Dataset | Labels | Subjects | Suitability | Limitation |
|---|---|---|---|---|
| CAP Sleep Database (PhysioNet) | Various pathologies (apnea, epilepsy) | 108 | Good for disorder classification | Heterogeneous conditions, smaller |
| Human Sleep Project | 22 ICD-10 categories | 119,234 | Excellent | Restricted access, complex |
| Mendeley Insomnia Data | Insomnia vs. Healthy | 60 | Good for binary classification | Very small, may not be EDF |
| Siena Sleep EEG (Kaggle) | Epilepsy vs. Healthy | Limited | Binary classification only | Not sleep-disorder focused |

**Decision:** We will proceed with Sleep-EDF because:
1. It is **open access** with no credentialing
2. It is the **most widely used** benchmark for EEG sleep classification
3. It has **sufficient subjects (~100)** for subject-wise splitting
4. The 5-class sleep staging task is well-defined and scientifically sound
5. It is directly relevant to sleep disorder assessment workflows

---

## 4. TSMix Architecture Analysis

**TSMixer** (Google Research, 2023) is an All-MLP architecture for time series that uses:

1. **Time-Mixing MLP blocks:** MLPs applied across the temporal dimension to capture trends and patterns
2. **Feature-Mixing MLP blocks:** MLPs applied across the feature/channel dimension to capture cross-variate dependencies
3. **Residual connections:** `Output = F(x) + x` for gradient flow
4. **Normalization:** BatchNorm or LayerNorm between blocks

### Adaptation for EEG Classification

The original TSMixer is designed for **forecasting**. For our **classification** task, we will:

- Keep the Time-Mixing and Feature-Mixing backbone
- Replace the forecasting head with a **classification head** (global pooling → FC → softmax)
- Input shape: `[batch, time_steps, features/channels]`
- Output shape: `[batch, num_classes]` (5 classes)

### Why TSMix over LSTM for this task

| Aspect | TSMix | LSTM |
|---|---|---|
| Architecture | All-MLP, parallelizable | Sequential recurrent |
| Training speed | Faster (no sequential dependency) | Slower |
| Temporal patterns | Captured via time-mixing MLPs | Captured via gates |
| Cross-channel | Explicit feature-mixing | Requires multi-channel input design |
| Complexity | Lower parameter count | Higher for bidirectional |

---

## 5. Dataset Size & Practicality

The full dataset is **8.1 GB** — downloading everything may be impractical or slow.

### Proposed Strategy:
1. **Use the Sleep Cassette (SC) subset only** for the primary implementation
   - 153 recordings, ~78 subjects — sufficient for subject-wise splitting
   - Consistent channel set across recordings
2. **Download a manageable subset** (e.g., 20 subjects = ~40 recordings ≈ 1–2 GB) for development
3. **Design the pipeline to scale** to the full dataset
4. Support a `--quick-test` mode using 3–5 subjects

---

## 6. Subject Extraction from Filenames

Subject IDs can be extracted from filenames:
- `SC4ssNE0-PSG.edf` → subject = `ss` (two digits), night = `N`
- `ST7ssNJ0-PSG.edf` → subject = `ss` (two digits), night = `N`

Example: `SC4012E0-PSG.edf` → Subject 01, Night 2

This enables **subject-wise data splitting** to prevent leakage.

---

## 7. Expected Class Imbalance

Based on published literature using Sleep-EDF:

| Class | Typical % |
|---|---|
| Wake (W) | ~30–35% (high, especially in cassette recordings with long pre-sleep wake) |
| N1 | ~5–8% (lowest) |
| N2 | ~35–40% (highest) |
| N3 | ~10–15% |
| REM | ~12–18% |

**N1 is severely underrepresented.** This requires:
- Weighted loss function
- Stratified (by class distribution) subject-level splitting where feasible
- Per-class metric reporting (not just accuracy)

---

## 8. Technical Requirements Summary

| Component | Tool/Library |
|---|---|
| EDF Reading | MNE-Python (`mne.io.read_raw_edf`) |
| Signal Processing | MNE, SciPy, NumPy |
| Deep Learning | PyTorch |
| Visualization | Matplotlib, Plotly |
| Web App | Streamlit |
| Configuration | PyYAML |
| Testing | pytest |

---

## 9. Risks & Mitigations

| Risk | Mitigation |
|---|---|
| Large dataset download time | Use SC subset, support incremental download |
| Class imbalance (N1 underrepresented) | Weighted loss, per-class metrics |
| Different channel sets SC vs ST | Focus on SC; handle gracefully if ST used |
| EMG sampling rate differs (1 Hz vs 100 Hz) | Use only EEG channels as primary; document EMG limitation |
| Long wake periods before/after sleep | Optionally trim to "lights-off" window |
| Subject leakage | Mandatory subject-wise splitting with automated test |
| TSMix originally for forecasting | Adapt with classification head; validate on EEG |

---

## 10. Phase 1 Conclusion

### Findings confirmed:
- ✅ Dataset is **open access**, EDF format, well-documented
- ✅ Channels: `EEG Fpz-Cz`, `EEG Pz-Oz`, `EOG horizontal`, `EMG submental`
- ✅ Sampling rate: 100 Hz for EEG/EOG
- ✅ Annotations: 30-second epochs with R&K sleep stages
- ✅ 5-class AASM mapping is standard and appropriate
- ✅ ~100 subjects enable meaningful subject-wise splitting
- ⚠️ **Prediction target is SLEEP STAGE CLASSIFICATION, not sleep disorder diagnosis**
- ⚠️ Class imbalance expected (N1 ≪ others)
- ⚠️ Full dataset is 8.1 GB; subset strategy needed

### Ready to proceed to Phase 2+ with user approval.
