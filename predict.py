import os
import yaml
import torch
import torch.nn.functional as F
import numpy as np
import mne
from pathlib import Path
from typing import Dict, Any, List
from utils.logging_utils import setup_logger
from preprocessing.filters import apply_bandpass_filter
from preprocessing.normalization import z_score_normalize
from models.tsmix import TSMixClassifier

logger = setup_logger("predict_service")

STAGE_NAMES = ["Wake", "N1", "N2", "N3", "REM"]

def predict_eeg(
    edf_path: str,
    config_path: str = "config/config.yaml",
    model_checkpoint_path: str = "models/checkpoints/best_tsmix.pt"
) -> Dict[str, Any]:
    """
    Inference service for sleep stage classification on a single EDF file.
    Decoupled from Streamlit UI for API reusability.
    
    Returns structured dict containing:
      - predicted_stages: list of int (0-4)
      - stage_labels: list of str ('Wake', 'N1', ...)
      - probabilities: array [num_epochs, 5]
      - confidence_scores: list of float
      - low_confidence_flags: list of bool
      - overall_summary: dict of stage counts and percentages
      - eeg_preview: raw and filtered 1D array for visualization
    """
    edf_path = Path(edf_path)
    if not edf_path.exists():
        raise FileNotFoundError(f"EEG file not found: {edf_path}")

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    channel_name = cfg['signals']['primary_channels'][0] # 'EEG Fpz-Cz'
    target_sfreq = cfg['signals']['target_sampling_rate'] # 100 Hz
    epoch_duration = cfg['segmentation']['epoch_duration'] # 30s
    epoch_samples = int(target_sfreq * epoch_duration) # 3000

    import warnings
    # 1. Load Raw EDF
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            warnings.simplefilter("ignore", category=UserWarning)
            raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose=False)
    except Exception as e:
        raise ValueError(f"Failed to read EDF file format: {str(e)}")

    if channel_name not in raw.ch_names:
        available = ", ".join(raw.ch_names)
        raise ValueError(f"Required channel '{channel_name}' not found in EDF recording. Available channels: [{available}]")

    raw.pick([channel_name])

    # 2. Resample if necessary
    if abs(raw.info['sfreq'] - target_sfreq) > 1e-2:
        raw.resample(target_sfreq, npad="auto")

    # Store a copy of raw signal for visualization
    raw_signal = raw.get_data(picks=[channel_name])[0] # 1D numpy array

    # 3. Filter
    raw = apply_bandpass_filter(raw, low_cut=cfg['signals']['filter']['low_cut'], high_cut=cfg['signals']['filter']['high_cut'])
    filtered_signal = raw.get_data(picks=[channel_name])[0]

    # 4. Epoch Segmentation
    total_samples = len(filtered_signal)
    num_epochs = total_samples // epoch_samples

    if num_epochs == 0:
        raise ValueError(f"EEG recording duration ({total_samples / target_sfreq:.1f}s) is shorter than required 30-second epoch length.")

    epochs_data = []
    for i in range(num_epochs):
        start = i * epoch_samples
        end = start + epoch_samples
        epochs_data.append(filtered_signal[start:end])

    epochs_arr = np.array(epochs_data)[:, np.newaxis, :] # shape: [num_epochs, 1, 3000]

    # 5. Normalization
    epochs_arr, _ = z_score_normalize(epochs_arr)

    # 6. Load Trained TSMix Model Checkpoint
    ckpt_path = Path(model_checkpoint_path)
    if not ckpt_path.exists():
        # Fallback to final model if best model doesn't exist
        ckpt_path = Path("models/checkpoints/final_tsmix.pt")
        if not ckpt_path.exists():
            raise FileNotFoundError(f"No trained model checkpoint found at {model_checkpoint_path}. Train model first.")

    ckpt = torch.load(ckpt_path, map_location=device)
    tsmix_cfg = cfg['model']['tsmix']
    
    model = TSMixClassifier(
        sequence_length=epoch_samples,
        num_channels=1,
        hidden_dim=tsmix_cfg['hidden_dim'],
        num_blocks=tsmix_cfg['num_blocks'],
        num_classes=5
    ).to(device)
    
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # 7. Model Inference
    tensor_in = torch.from_numpy(epochs_arr).float().to(device)
    with torch.no_grad():
        logits = model(tensor_in)
        probs = F.softmax(logits, dim=1).cpu().numpy() # [num_epochs, 5]

    predicted_classes = np.argmax(probs, axis=1).tolist()
    confidence_scores = np.max(probs, axis=1).tolist()
    low_confidence_flags = [c < 0.4 for c in confidence_scores]

    predicted_labels = [STAGE_NAMES[c] for c in predicted_classes]

    # 8. Summary statistics
    stage_counts = {name: predicted_labels.count(name) for name in STAGE_NAMES}
    stage_percentages = {name: (count / num_epochs * 100.0) for name, count in stage_counts.items()}

    results = {
        "filename": edf_path.name,
        "num_epochs": num_epochs,
        "duration_minutes": (num_epochs * epoch_duration) / 60.0,
        "predicted_stages": predicted_classes,
        "predicted_labels": predicted_labels,
        "probabilities": probs.tolist(),
        "confidence_scores": confidence_scores,
        "low_confidence_flags": low_confidence_flags,
        "stage_counts": stage_counts,
        "stage_percentages": stage_percentages,
        "raw_signal": raw_signal,
        "filtered_signal": filtered_signal,
        "sfreq": target_sfreq
    }

    logger.info(f"Prediction successful for {edf_path.name}: {num_epochs} epochs classified.")
    return results

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        res = predict_eeg(sys.argv[1])
        print("Prediction Summary:", res["stage_counts"])
    else:
        print("Usage: python predict.py <path_to_edf>")
