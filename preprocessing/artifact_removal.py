import numpy as np
from typing import Tuple, Dict, Any
from utils.logging_utils import setup_logger

logger = setup_logger("artifact_remover")

def detect_epoch_artifacts(
    data: np.ndarray,
    max_amplitude_uv: float = 500.0,
    min_std_uv: float = 0.2
) -> bool:
    """
    Checks if an epoch (shape: [num_channels, time_samples]) contains artifacts.
    Returns True if valid/clean, False if artifact/invalid.
    
    Data input is expected in Volts (MNE default standard) or uV.
    """
    # MNE raw data is stored in Volts. Convert to uV for threshold check if scale < 1e-2
    if np.max(np.abs(data)) < 1e-2:
        data_uv = data * 1e6
    else:
        data_uv = data

    # 1. Amplitude artifact (extreme spikes / motion / detachment)
    if np.max(np.abs(data_uv)) > max_amplitude_uv:
        return False
        
    # 2. Flatline artifact (electrode disconnect / signal loss)
    channel_stds = np.std(data_uv, axis=-1)
    if np.any(channel_stds < min_std_uv):
        return False
        
    # 3. NaN or Inf
    if np.isnan(data_uv).any() or np.isinf(data_uv).any():
        return False

    return True

def filter_clean_epochs(
    epochs_data: np.ndarray,
    labels: np.ndarray,
    max_amplitude_uv: float = 500.0,
    min_std_uv: float = 0.2
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """
    Filters an array of epochs (shape: [num_epochs, channels, samples]).
    Returns clean_epochs, clean_labels, and artifact_stats.
    """
    clean_indices = []
    
    for i in range(len(epochs_data)):
        if detect_epoch_artifacts(epochs_data[i], max_amplitude_uv, min_std_uv):
            clean_indices.append(i)
            
    clean_indices = np.array(clean_indices, dtype=int)
    
    num_total = len(epochs_data)
    num_clean = len(clean_indices)
    num_rejected = num_total - num_clean

    stats = {
        "total_epochs": num_total,
        "clean_epochs": num_clean,
        "rejected_epochs": num_rejected,
        "retention_rate": (num_clean / num_total * 100.0) if num_total > 0 else 0.0
    }

    logger.info(f"Artifact Removal: Retained {num_clean}/{num_total} epochs ({stats['retention_rate']:.1f}%). Rejected {num_rejected}.")

    if num_clean == 0:
        return np.empty((0, *epochs_data.shape[1:])), np.empty((0,)), stats

    return epochs_data[clean_indices], labels[clean_indices], stats
