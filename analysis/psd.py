import numpy as np
from scipy.signal import welch
from typing import Tuple, Dict
from analysis.fft import EEG_BANDS

def compute_welch_psd(
    signal: np.ndarray,
    sfreq: float = 100.0,
    nperseg: int = 256
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Computes Welch's Power Spectral Density (PSD) for an EEG signal.
    """
    if signal.ndim > 1:
        signal = signal.squeeze()

    nperseg = min(nperseg, len(signal))
    freqs, psd = welch(signal, fs=sfreq, nperseg=nperseg)

    band_powers = {}
    total_power = np.sum(psd) + 1e-8

    for band_name, (low, high) in EEG_BANDS.items():
        idx_band = np.logical_and(freqs >= low, freqs <= high)
        abs_power = float(np.trapezoid(psd[idx_band], freqs[idx_band]))
        band_powers[band_name] = {
            "power": abs_power,
            "relative": float(abs_power / (total_power + 1e-8))
        }

    return freqs, psd, band_powers
