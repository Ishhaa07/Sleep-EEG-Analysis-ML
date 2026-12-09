import os
import mne
import numpy as np
from pathlib import Path
from typing import Tuple, Dict, Any, List
from utils.logging_utils import setup_logger

logger = setup_logger("eeg_loader")

def load_eeg_record(psg_path: str, hypno_path: str, channels: List[str] = None, target_sfreq: float = 100.0) -> Tuple[mne.io.Raw, Dict[str, Any]]:
    """
    Loads an EDF PSG recording and its matching EDF+ hypnogram using MNE.
    Sets annotations and selects specified EEG channels.
    """
    psg_path = Path(psg_path)
    hypno_path = Path(hypno_path)

    if not psg_path.exists():
        raise FileNotFoundError(f"PSG file not found: {psg_path}")
    if not hypno_path.exists():
        raise FileNotFoundError(f"Hypnogram file not found: {hypno_path}")

    filename = psg_path.name
    subject_id = filename[:5] # e.g. SC400
    recording_id = filename.split('-PSG.edf')[0] # e.g. SC4001E0

    # 1. Load Raw PSG
    raw = mne.io.read_raw_edf(str(psg_path), preload=True, verbose=False)
    
    # 2. Load Hypnogram Annotations
    annotations = mne.read_annotations(str(hypno_path))
    raw.set_annotations(annotations, emit_warning=False)

    # 3. Channel Selection
    if channels:
        available_chs = [ch for ch in channels if ch in raw.ch_names]
        if not available_chs:
            raise ValueError(f"Requested channels {channels} not found in available channels: {raw.ch_names}")
        raw.pick(available_chs)
    
    # 4. Resample if necessary
    if abs(raw.info['sfreq'] - target_sfreq) > 1e-2:
        logger.info(f"Resampling {recording_id} from {raw.info['sfreq']}Hz to {target_sfreq}Hz")
        raw.resample(target_sfreq, npad="auto")

    metadata = {
        "subject_id": subject_id,
        "recording_id": recording_id,
        "filename": filename,
        "channels": raw.ch_names,
        "sfreq": raw.info['sfreq'],
        "duration_seconds": raw.times[-1]
    }

    return raw, metadata
