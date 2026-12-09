import mne
import numpy as np
from typing import Tuple, Dict, Any, List
from utils.logging_utils import setup_logger

logger = setup_logger("segmentation")

# Standard R&K to 5-class AASM mapping
LABEL_MAPPING = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3, # Combined S3 + S4 into N3
    "Sleep stage R": 4
}

EXCLUDE_LABELS = ["Movement time", "Sleep stage ?"]

def segment_raw_into_epochs(
    raw: mne.io.Raw,
    epoch_duration: float = 30.0,
    label_mapping: Dict[str, int] = None,
    exclude_labels: List[str] = None
) -> Tuple[np.ndarray, np.ndarray, List[Dict[str, Any]]]:
    """
    Segments an annotated MNE Raw object into 30-second epochs.
    Returns:
      epochs_data: np.ndarray [num_epochs, num_channels, time_samples]
      labels: np.ndarray [num_epochs]
      epoch_metadata: list of dicts with subject_id, recording_id, timestamp, etc.
    """
    label_mapping = label_mapping or LABEL_MAPPING
    exclude_labels = exclude_labels or EXCLUDE_LABELS

    # 1. Get events from annotations
    try:
        events, event_id = mne.events_from_annotations(raw, chunk_duration=epoch_duration, verbose=False)
    except Exception as e:
        logger.error(f"Failed to extract events from annotations: {e}")
        return np.empty((0, len(raw.ch_names), int(epoch_duration * raw.info['sfreq']))), np.empty((0,)), []

    # Filter event_id dictionary to include only mapped targets
    valid_event_id = {}
    for annot_str, code in event_id.items():
        if annot_str in label_mapping:
            valid_event_id[annot_str] = code
        elif annot_str in exclude_labels:
            logger.debug(f"Excluding annotation: {annot_str}")
        else:
            logger.debug(f"Ignoring unmapped annotation: {annot_str}")

    if not valid_event_id:
        logger.warning("No valid sleep stage events found in recording.")
        return np.empty((0, len(raw.ch_names), int(epoch_duration * raw.info['sfreq']))), np.empty((0,)), []

    # Create Epochs
    # tmin=0, tmax=epoch_duration - 1/sfreq gives exact epoch_duration seconds
    tmax = epoch_duration - (1.0 / raw.info['sfreq'])
    epochs = mne.Epochs(
        raw,
        events=events,
        event_id=valid_event_id,
        tmin=0.0,
        tmax=tmax,
        baseline=None,
        preload=True,
        verbose=False
    )

    epochs_data = epochs.get_data() # shape: [num_epochs, num_channels, samples]
    
    # Map event codes to target class integers (0 to 4)
    code_to_class = {code: label_mapping[annot_str] for annot_str, code in valid_event_id.items()}
    raw_event_codes = epochs.events[:, 2]
    mapped_labels = np.array([code_to_class[c] for c in raw_event_codes], dtype=np.int64)

    # Build epoch metadata
    epoch_times = epochs.events[:, 0] / raw.info['sfreq']
    epoch_metadata = []
    
    for idx, sample_idx in enumerate(epochs.events[:, 0]):
        epoch_metadata.append({
            "epoch_idx": idx,
            "timestamp_seconds": float(epoch_times[idx]),
            "label_class": int(mapped_labels[idx]),
            "duration_seconds": epoch_duration,
            "sampling_freq": raw.info['sfreq']
        })

    logger.info(f"Segmented recording into {len(mapped_labels)} epochs of {epoch_duration}s.")
    return epochs_data, mapped_labels, epoch_metadata
