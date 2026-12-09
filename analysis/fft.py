import numpy as np
from typing import Tuple, Dict

EEG_BANDS = {
    "Delta": (0.5, 4.0),
    "Theta": (4.0, 8.0),
    "Alpha": (8.0, 13.0),
    "Beta": (13.0, 30.0)
}

def compute_fft(signal: np.ndarray, sfreq: float = 100.0) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Computes 1D FFT and band power breakdown for a 1D EEG signal.
    Returns:
      freqs: 1D array of frequency bins
      magnitudes: 1D array of FFT magnitudes
      band_powers: dictionary of absolute power for Delta, Theta, Alpha, Beta
    """
    if signal.ndim > 1:
        signal = signal.squeeze()
        
    n_samples = len(signal)
    fft_vals = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sfreq)
    magnitudes = np.abs(fft_vals) / n_samples
    psd = magnitudes ** 2

    # Calculate band powers
    band_powers = {}
    total_power = np.sum(psd) + 1e-8

    for band_name, (low, high) in EEG_BANDS.items():
        idx_band = np.logical_and(freqs >= low, freqs <= high)
        abs_power = np.sum(psd[idx_band])
        rel_power = float(abs_power / total_power)
        band_powers[band_name] = {
            "absolute_power": float(abs_power),
            "relative_power": rel_power
        }

    return freqs, magnitudes, band_powers
