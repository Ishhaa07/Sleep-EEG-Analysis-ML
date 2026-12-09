import numpy as np
from typing import Tuple, Dict

def z_score_normalize(data: np.ndarray, eps: float = 1e-8) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Applies Z-score normalization to EEG signal data.
    Input shape can be [channels, samples] or [epochs, channels, samples].
    Returns normalized data and dictionary of per-channel mean and std.
    """
    if data.ndim == 2:
        # Shape: [channels, samples]
        mean = np.mean(data, axis=1, keepdims=True)
        std = np.std(data, axis=1, keepdims=True)
    elif data.ndim == 3:
        # Shape: [epochs, channels, samples]
        mean = np.mean(data, axis=(0, 2), keepdims=True)
        std = np.std(data, axis=(0, 2), keepdims=True)
    else:
        raise ValueError(f"Unsupported data shape for normalization: {data.shape}")

    std = np.where(std < eps, 1.0, std) # Avoid division by zero
    normalized = (data - mean) / std

    params = {
        "mean": mean.tolist(),
        "std": std.tolist()
    }

    return normalized, params
