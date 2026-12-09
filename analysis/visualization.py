import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from typing import List, Dict, Any

STAGE_NAMES = ["Wake", "N1", "N2", "N3", "REM"]
STAGE_COLORS = {
    "Wake": "#FF6B6B",
    "N1": "#4D96FF",
    "N2": "#6BCB77",
    "N3": "#393E46",
    "REM": "#FFD93D"
}

def plot_eeg_signal(
    raw_signal: np.ndarray,
    filtered_signal: np.ndarray = None,
    sfreq: float = 100.0,
    title: str = "EEG Signal Waveform",
    max_display_points: int = 5000
) -> go.Figure:
    """
    Plots raw and optional filtered EEG signals over time using Plotly.
    Applies downsampling for display if signal length exceeds max_display_points.
    """
    n_samples = len(raw_signal)
    time_axis = np.arange(n_samples) / sfreq

    # Downsample for visualization if very long
    step = max(1, n_samples // max_display_points)
    time_axis_ds = time_axis[::step]
    raw_ds = raw_signal[::step]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=time_axis_ds, y=raw_ds, mode='lines', name='Raw EEG', line=dict(color='#888888', width=1)))

    if filtered_signal is not None:
        filtered_ds = filtered_signal[::step]
        fig.add_trace(go.Scatter(x=time_axis_ds, y=filtered_ds, mode='lines', name='Filtered EEG (0.5-30 Hz)', line=dict(color='#00ADB5', width=1.5)))

    fig.update_layout(
        title=title,
        xaxis_title="Time (seconds)",
        yaxis_title="Amplitude (µV / V)",
        template="plotly_dark",
        margin=dict(l=40, r=40, t=50, b=40),
        hovermode="x unified"
    )
    return fig

def plot_fft_spectrum(freqs: np.ndarray, magnitudes: np.ndarray) -> go.Figure:
    """Plots Frequency Spectrum (FFT magnitude vs Frequency)."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=freqs, y=magnitudes, mode='lines', line=dict(color='#FFD93D', width=1.5)))
    fig.update_layout(
        title="FFT Frequency Spectrum",
        xaxis_title="Frequency (Hz)",
        yaxis_title="Magnitude",
        template="plotly_dark",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_band_power(band_powers: Dict[str, Dict[str, float]]) -> go.Figure:
    """Bar chart of EEG band power percentages."""
    bands = list(band_powers.keys())
    rel_powers = [band_powers[b]["relative_power"] * 100.0 if "relative_power" in band_powers[b] else band_powers[b]["relative"] * 100.0 for b in bands]
    
    colors = ['#4D96FF', '#6BCB77', '#FFD93D', '#FF6B6B']
    
    fig = go.Figure(go.Bar(
        x=bands,
        y=rel_powers,
        marker_color=colors,
        text=[f"{val:.1f}%" for val in rel_powers],
        textposition='auto'
    ))
    
    fig.update_layout(
        title="EEG Frequency Band Power Distribution",
        xaxis_title="Frequency Band",
        yaxis_title="Relative Power (%)",
        template="plotly_dark",
        yaxis=dict(range=[0, 100]),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_hypnogram(predicted_stages: List[int], epoch_duration: float = 30.0) -> go.Figure:
    """
    Plots hypnogram timeline showing predicted sleep stages across whole recording.
    Y-axis order: Wake (0), REM (4), N1 (1), N2 (2), N3 (3) matching medical hypnograms.
    """
    hours = (np.arange(len(predicted_stages)) * epoch_duration) / 3600.0
    stage_names = [STAGE_NAMES[s] for s in predicted_stages]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hours,
        y=predicted_stages,
        mode='lines+markers',
        line=dict(color='#00ADB5', width=2),
        marker=dict(size=4, color=[STAGE_COLORS[name] for name in stage_names])
    ))

    fig.update_layout(
        title="Predicted Sleep Hypnogram",
        xaxis_title="Time (hours)",
        yaxis_title="Sleep Stage",
        template="plotly_dark",
        yaxis=dict(
            tickmode='array',
            tickvals=[0, 4, 1, 2, 3],
            ticktext=['Wake', 'REM', 'N1', 'N2', 'N3'],
            autorange='reversed' # Standard hypnograms place N3 at bottom, Wake at top
        ),
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_confusion_matrix(cm: np.ndarray, class_names: List[str] = STAGE_NAMES) -> go.Figure:
    """Plotly heatmap of Confusion Matrix."""
    fig = px.imshow(
        cm,
        x=class_names,
        y=class_names,
        color_continuous_scale="Blues",
        labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
        text_auto=True
    )
    fig.update_layout(
        title="Confusion Matrix",
        template="plotly_dark",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig

def plot_training_curves(history: Dict[str, List[float]]) -> go.Figure:
    """Plots Training & Validation Loss and Accuracy over Epochs."""
    epochs = list(range(1, len(history.get('train_loss', [])) + 1))
    
    fig = go.Figure()
    if 'train_loss' in history:
        fig.add_trace(go.Scatter(x=epochs, y=history['train_loss'], name='Train Loss', line=dict(color='#FF6B6B')))
    if 'val_loss' in history:
        fig.add_trace(go.Scatter(x=epochs, y=history['val_loss'], name='Val Loss', line=dict(color='#FFD93D', dash='dash')))
    if 'val_acc' in history:
        fig.add_trace(go.Scatter(x=epochs, y=history['val_acc'], name='Val Accuracy', line=dict(color='#6BCB77')))

    fig.update_layout(
        title="Model Training History",
        xaxis_title="Epoch",
        yaxis_title="Loss / Accuracy",
        template="plotly_dark",
        margin=dict(l=40, r=40, t=50, b=40)
    )
    return fig
