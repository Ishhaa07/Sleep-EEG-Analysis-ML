import os
import json
import yaml
import tempfile
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path

# Imports from project modules
from predict import predict_eeg
from analysis.fft import compute_fft
from analysis.psd import compute_welch_psd
from analysis.visualization import (
    plot_eeg_signal,
    plot_fft_spectrum,
    plot_band_power,
    plot_hypnogram,
    plot_confusion_matrix,
    plot_training_curves,
    STAGE_NAMES
)

# Page configuration
st.set_page_config(
    page_title="Sleep EEG Stage Classification — TSMixer AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #00ADB5;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #EEEEEE;
        margin-bottom: 20px;
    }
    .disclaimer-box {
        background-color: #222831;
        border-left: 4px solid #FF6B6B;
        padding: 12px;
        border-radius: 4px;
        margin-top: 15px;
        margin-bottom: 15px;
        font-size: 0.85rem;
        color: #DDDDDD;
    }
    .metric-card {
        background-color: #393E46;
        padding: 15px;
        border-radius: 8px;
        text-align: center;
    }
    </style>
""", unsafe_allow_html=True)

# Helper function to render Medical Disclaimer
def render_disclaimer():
    st.markdown("""
        <div class="disclaimer-box">
            <strong>⚠️ ACADEMIC & MEDICAL DISCLAIMER:</strong><br>
            This system is an academic machine-learning project for sleep EEG stage classification. 
            It is not a medical device and does not provide clinical diagnoses for sleep disorders (such as insomnia, sleep apnea, or narcolepsy). 
            Results should not be used as a substitute for professional evaluation by a qualified physician or sleep specialist.
        </div>
    """, unsafe_allow_html=True)

# Load configuration
@st.cache_data
def load_config():
    with open("config/config.yaml", "r") as f:
        return yaml.safe_load(f)

cfg = load_config()

# Sidebar Navigation
st.sidebar.title("🧠 Navigation")
page = st.sidebar.radio(
    "Go to Page",
    ["🏠 Home", "📊 Dataset Info", "📈 EEG Signal Analysis", "🔮 Sleep Stage Prediction", "🏆 Model Performance"]
)

# ==========================================
# PAGE 1: HOME
# ==========================================
if page == "🏠 Home":
    st.markdown('<p class="main-header">Sleep Disorder Prediction Using Machine Learning</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Automated Sleep Stage Staging from EEG using TSMix Deep Learning Architecture</p>', unsafe_allow_html=True)
    
    render_disclaimer()

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("📌 Project Overview")
        st.write("""
        Sleep staging is a fundamental prerequisite in sleep medicine and sleep disorder assessment. 
        Traditional sleep scoring requires expert technicians to manually inspect 8 hours of Polysomnography (PSG) 
        recordings in 30-second intervals — a time-consuming and subjective process.

        This system implements **TSMixer**, a state-of-the-art All-MLP deep learning architecture from Google Research, 
        to automatically classify 30-second EEG epochs into the 5 standard sleep stages:
        - **Wake (W)**: Awake / eyes open or closed
        - **N1**: Light sleep transition
        - **N2**: Moderate NREM sleep (sleep spindles / K-complexes)
        - **N3**: Deep Slow-Wave Sleep (SWS)
        - **REM**: Rapid Eye Movement sleep (dream stage)
        """)

        st.subheader("⚙️ System Workflow Pipeline")
        st.markdown("""
        ```
        PHYSIONET SLEEP-EDF DATASET
                    ↓
        DATA VALIDATION & QC (MNE)
                    ↓
        BANDPASS FILTERING (0.5 - 30 Hz)
                    ↓
        EPOCH SEGMENTATION (30-sec windows)
                    ↓
        Z-SCORE NORMALIZATION
                    ↓
        TSMIX DEEP LEARNING MODEL
        ├── Temporal Mixing (Time-MLP)
        ├── Feature Mixing (Channel-MLP)
        └── Residual Connections
                    ↓
        PREDICTED SLEEP HYPNOGRAM & ANALYSIS
        ```
        """)

    with col2:
        st.subheader("🎯 Key Features")
        st.info("✓ **PhysioNet Sleep-EDF Data**: Trained on real human Polysomnography data.")
        st.info("✓ **TSMix Architecture**: Modern All-MLP temporal-feature mixing model.")
        st.info("✓ **Zero Subject Leakage**: Subject-wise splitting ensures true generalization.")
        st.info("✓ **Interactive Signal Processing**: FFT, Welch PSD, and band power decomposition.")
        st.info("✓ **LSTM Baseline Comparison**: Benchmarked against traditional RNN models.")

# ==========================================
# PAGE 2: DATASET INFO
# ==========================================
elif page == "📊 Dataset Info":
    st.title("📊 Dataset Information & Statistics")
    st.markdown("Detailed breakdown of the **PhysioNet Sleep-EDF Database Expanded (v1.0.0)**.")

    render_disclaimer()

    # Load summary report if available
    summary_path = Path("reports/preprocessing_summary.json")
    
    col1, col2, col3, col4 = st.columns(4)
    if summary_path.exists():
        with open(summary_path, "r") as f:
            summary = json.load(f)
        col1.metric("Total Subjects", summary.get("total_subjects", 20))
        col2.metric("Total Processed Epochs", f"{summary.get('total_epochs', 0):,}")
        col3.metric("Sampling Frequency", f"{cfg['signals']['target_sampling_rate']} Hz")
        col4.metric("Primary Channel", cfg['signals']['primary_channels'][0])

        st.subheader("📊 Class Distribution (AASM Sleep Stages)")
        class_df = pd.DataFrame({
            "Stage": STAGE_NAMES,
            "Epoch Count": [summary["class_counts"].get(str(i), 0) for i in range(5)],
            "Percentage": [f"{summary['class_percentages'].get(str(i), 0.0):.1f}%" for i in range(5)]
        })
        st.dataframe(class_df, use_container_width=True)

        st.warning("""
        **Class Imbalance Note:** Notice that **Stage N2** and **Wake** dominate the dataset, 
        while **Stage N1** makes up only ~5-8%. The model is trained using **Weighted Cross-Entropy Loss** to compensate for this imbalance.
        """)
    else:
        st.info("Preprocessing summary report not yet generated. Run preprocessing pipeline first.")

    st.subheader("📋 Dataset Specifications")
    st.markdown("""
    | Attribute | Details |
    |---|---|
    | **Dataset Name** | PhysioNet Sleep-EDF Database Expanded (v1.0.0) |
    | **Source** | Bob Kemp et al., PhysioNet Open Access |
    | **Format** | European Data Format (EDF / EDF+) |
    | **EEG Channels** | `EEG Fpz-Cz` (Primary), `EEG Pz-Oz` |
    | **Epoch Duration** | 30.0 seconds (3000 samples @ 100 Hz) |
    | **Annotation System** | 1968 Rechtschaffen & Kales mapped to AASM 5-class |
    """)

# ==========================================
# PAGE 3: EEG SIGNAL ANALYSIS
# ==========================================
elif page == "📈 EEG Signal Analysis":
    st.title("📈 Interactive EEG Signal & Frequency Analysis")
    st.markdown("Upload a single-channel EDF file to visualize raw/filtered signals, FFT spectrum, and Power Spectral Density.")

    uploaded_file = st.file_uploader("Upload EDF File for Analysis", type=["edf"])

    if uploaded_file is not None:
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            import mne
            raw = mne.io.read_raw_edf(tmp_path, preload=True, verbose=False)
            ch_name = cfg['signals']['primary_channels'][0]

            if ch_name not in raw.ch_names:
                st.error(f"Required channel '{ch_name}' not found. Available: {raw.ch_names}")
            else:
                raw.pick([ch_name])
                if abs(raw.info['sfreq'] - 100.0) > 1e-2:
                    raw.resample(100.0)

                raw_signal = raw.get_data(picks=[ch_name])[0]
                sfreq = raw.info['sfreq']

                # Bandpass Filter
                filtered_raw = raw.copy()
                filtered_raw.filter(0.5, 30.0, verbose=False)
                filtered_signal = filtered_raw.get_data(picks=[ch_name])[0]

                st.subheader("1. EEG Time-Series Waveform")
                duration_sec = st.slider("Select Display Duration (seconds)", min_value=10, max_value=300, value=60)
                samples_to_show = int(duration_sec * sfreq)

                fig_wave = plot_eeg_signal(raw_signal[:samples_to_show], filtered_signal[:samples_to_show], sfreq=sfreq)
                st.plotly_chart(fig_wave, use_container_width=True)

                st.subheader("2. Frequency Domain Analysis (FFT & Welch PSD)")
                col1, col2 = st.columns(2)
                
                with col1:
                    freqs_fft, mag_fft, band_powers_fft = compute_fft(filtered_signal[:samples_to_show], sfreq=sfreq)
                    fig_fft = plot_fft_spectrum(freqs_fft, mag_fft)
                    st.plotly_chart(fig_fft, use_container_width=True)

                with col2:
                    freqs_psd, psd_vals, band_powers_psd = compute_welch_psd(filtered_signal[:samples_to_show], sfreq=sfreq)
                    fig_bp = plot_band_power(band_powers_psd)
                    st.plotly_chart(fig_bp, use_container_width=True)

            os.remove(tmp_path)
        except Exception as e:
            st.error(f"Error processing uploaded EDF file: {str(e)}")

# ==========================================
# PAGE 4: SLEEP STAGE PREDICTION
# ==========================================
elif page == "🔮 Sleep Stage Prediction":
    st.title("🔮 Automated Sleep Stage Prediction")
    st.markdown("Upload a recorded EDF file to generate a **Predicted Sleep Hypnogram** using the trained TSMix model.")

    render_disclaimer()

    uploaded_file = st.file_uploader("Upload PSG EDF File for Prediction", type=["edf"], key="pred_uploader")

    if uploaded_file is not None:
        with st.spinner("Processing EEG signal & executing TSMix inference..."):
            try:
                with tempfile.NamedTemporaryFile(delete=False, suffix=".edf") as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name

                results = predict_eeg(tmp_path)
                os.remove(tmp_path)

                st.success(f"✓ Inference complete! Processed {results['num_epochs']} 30-second epochs ({results['duration_minutes']:.1f} minutes).")

                # Metrics summary
                col1, col2, col3 = st.columns(3)
                col1.metric("Total Duration", f"{results['duration_minutes']:.1f} min")
                col2.metric("Dominant Sleep Stage", max(results['stage_counts'], key=results['stage_counts'].get))
                col3.metric("Low Confidence Epochs", f"{sum(results['low_confidence_flags'])} / {results['num_epochs']}")

                st.subheader("📊 Predicted Sleep Hypnogram")
                fig_hyp = plot_hypnogram(results['predicted_stages'])
                st.plotly_chart(fig_hyp, use_container_width=True)

                st.subheader("📈 Predicted Stage Distribution")
                dist_df = pd.DataFrame({
                    "Sleep Stage": STAGE_NAMES,
                    "Epoch Count": [results['stage_counts'][s] for s in STAGE_NAMES],
                    "Percentage": [f"{results['stage_percentages'][s]:.1f}%" for s in STAGE_NAMES]
                })
                st.dataframe(dist_df, use_container_width=True)

                st.subheader("🔍 Epoch-by-Epoch Predictions")
                epoch_table = pd.DataFrame({
                    "Epoch Index": list(range(results['num_epochs'])),
                    "Time Range": [f"{i*0.5:.1f} - {(i+1)*0.5:.1f} min" for i in range(results['num_epochs'])],
                    "Predicted Stage": results['predicted_labels'],
                    "Confidence Probability": [f"{score:.2%}" for score in results['confidence_scores']],
                    "Flag": ["⚠️ Low Confidence" if flag else "Normal" for flag in results['low_confidence_flags']]
                })
                st.dataframe(epoch_table, use_container_width=True)

            except Exception as e:
                st.error(f"Unable to process EEG file: {str(e)}")

# ==========================================
# PAGE 5: MODEL PERFORMANCE
# ==========================================
elif page == "🏆 Model Performance":
    st.title("🏆 Model Performance & Baseline Comparison")
    st.markdown("Evaluation metrics for **TSMixer vs. Bidirectional LSTM Baseline** on unseen test subjects.")

    render_disclaimer()

    eval_path = Path("reports/evaluation_results.json")
    if eval_path.exists():
        with open(eval_path, "r") as f:
            eval_res = json.load(f)

        models_dict = eval_res.get("models", {})
        
        if models_dict:
            st.subheader("📊 Model Comparison Table")
            comp_rows = []
            for name, metrics in models_dict.items():
                comp_rows.append({
                    "Model": name,
                    "Accuracy": f"{metrics['accuracy']:.4f}",
                    "Macro F1": f"{metrics['macro_f1']:.4f}",
                    "Cohen's Kappa": f"{metrics['cohen_kappa']:.4f}",
                    "Inference Speed (ms/sample)": f"{metrics.get('inference_ms_per_sample', 0.0):.2f}"
                })
            st.table(pd.DataFrame(comp_rows))

            if "TSMixer" in models_dict:
                ts_m = models_dict["TSMixer"]
                st.subheader("🎯 TSMixer Confusion Matrix")
                fig_cm = plot_confusion_matrix(np.array(ts_m["confusion_matrix"]))
                st.plotly_chart(fig_cm, use_container_width=True)

                st.subheader("📋 Per-Class Performance Breakdown (TSMixer)")
                per_class_df = pd.DataFrame(ts_m["per_class"]).T
                st.dataframe(per_class_df, use_container_width=True)
    else:
        st.info("Evaluation results file not yet generated. Run training and evaluation pipeline first.")

# ==========================================
