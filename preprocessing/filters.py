import mne
from utils.logging_utils import setup_logger

logger = setup_logger("eeg_filters")

def apply_bandpass_filter(
    raw: mne.io.Raw,
    low_cut: float = 0.5,
    high_cut: float = 30.0,
    notch_freq: float = None
) -> mne.io.Raw:
    """
    Applies FIR bandpass filtering to MNE Raw signal with Nyquist frequency safety checks.
    """
    sfreq = raw.info['sfreq']
    nyquist = sfreq / 2.0

    # Safety checks for Nyquist violations & invalid cutoffs
    if low_cut <= 0:
        raise ValueError(f"low_cut must be > 0, got {low_cut}")
    if high_cut >= nyquist:
        raise ValueError(f"high_cut ({high_cut}Hz) must be strictly less than Nyquist frequency ({nyquist}Hz)")
    if low_cut >= high_cut:
        raise ValueError(f"low_cut ({low_cut}Hz) must be less than high_cut ({high_cut}Hz)")

    if len(raw.times) < int(sfreq * 2): # At least 2 seconds required
        logger.warning("Signal too short for standard FIR filter. Returning unfiltered raw.")
        return raw

    try:
        # Bandpass filter
        logger.debug(f"Applying bandpass filter: {low_cut} - {high_cut} Hz")
        raw.filter(l_freq=low_cut, h_freq=high_cut, fir_design='firwin', verbose=False)
        
        # Optional Notch filter (e.g. 50Hz or 60Hz powerline noise)
        if notch_freq is not None and notch_freq < nyquist:
            logger.debug(f"Applying notch filter at {notch_freq} Hz")
            raw.notch_filter(freqs=notch_freq, verbose=False)
            
    except Exception as e:
        logger.error(f"Filtering failed: {str(e)}")
        raise e

    return raw
