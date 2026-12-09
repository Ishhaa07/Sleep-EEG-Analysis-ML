import os
import json
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Any
from utils.logging_utils import setup_logger
from utils.validation import validate_dataset
from preprocessing.loader import load_eeg_record
from preprocessing.filters import apply_bandpass_filter
from preprocessing.normalization import z_score_normalize
from preprocessing.artifact_removal import filter_clean_epochs
from preprocessing.segmentation import segment_raw_into_epochs

logger = setup_logger("preprocessing_pipeline")

def run_preprocessing_pipeline(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Executes the complete EEG preprocessing pipeline:
    Validate -> Load -> Filter -> Normalize -> Segment -> Remove Artifacts -> Save
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    processed_dir = Path(cfg['dataset']['processed_dir'])
    metadata_dir = Path(cfg['dataset']['metadata_dir'])
    reports_dir = Path("reports")
    
    processed_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Validate dataset first
    validation_report = validate_dataset(config_path)
    valid_pairs = validation_report["valid_pairs"]

    if not valid_pairs:
        logger.error("No valid PSG/Hypnogram file pairs available for preprocessing.")
        return {"status": "failed", "reason": "No valid data"}

    total_processed_epochs = 0
    class_counts = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0}
    subject_summary = {}

    channels = cfg['signals']['primary_channels']
    low_cut = cfg['signals']['filter']['low_cut']
    high_cut = cfg['signals']['filter']['high_cut']
    epoch_duration = cfg['segmentation']['epoch_duration']

    for pair in valid_pairs:
        psg_path = pair["psg_file"]
        hypno_path = pair["hypno_file"]
        subject_id = pair["subject_id"]

        logger.info(f"Processing recording: {Path(psg_path).name} (Subject: {subject_id})...")

        try:
            # 1. Load Raw & Annotations
            raw, meta = load_eeg_record(psg_path, hypno_path, channels=channels, target_sfreq=cfg['signals']['target_sampling_rate'])

            # 2. Bandpass Filter
            raw = apply_bandpass_filter(raw, low_cut=low_cut, high_cut=high_cut)

            # 3. Segment into 30s epochs
            epochs_data, labels, epoch_meta = segment_raw_into_epochs(raw, epoch_duration=epoch_duration)

            if len(labels) == 0:
                logger.warning(f"No epochs generated for {psg_path}. Skipping.")
                continue

            # 4. Artifact Removal
            epochs_data, labels, artifact_stats = filter_clean_epochs(epochs_data, labels)

            if len(labels) == 0:
                logger.warning(f"All epochs rejected by artifact removal for {psg_path}. Skipping.")
                continue

            # 5. Z-Score Normalization
            epochs_data, norm_params = z_score_normalize(epochs_data)

            # 6. Save Processed Recording Data
            recording_id = meta["recording_id"]
            save_subj_dir = processed_dir / subject_id
            save_subj_dir.mkdir(parents=True, exist_ok=True)

            epochs_save_path = save_subj_dir / f"{recording_id}_epochs.npy"
            labels_save_path = save_subj_dir / f"{recording_id}_labels.npy"
            meta_save_path = save_subj_dir / f"{recording_id}_meta.json"

            np.save(epochs_save_path, epochs_data)
            np.save(labels_save_path, labels)

            meta_data = {
                "metadata": meta,
                "artifact_stats": artifact_stats,
                "norm_params": norm_params,
                "num_epochs": len(labels),
                "class_distribution": {int(c): int(np.sum(labels == c)) for c in range(5)}
            }

            with open(meta_save_path, "w") as f:
                json.dump(meta_data, f, indent=2)

            # Update stats
            total_processed_epochs += len(labels)
            for c in range(5):
                class_counts[c] += int(np.sum(labels == c))

            if subject_id not in subject_summary:
                subject_summary[subject_id] = {"recordings": [], "total_epochs": 0}
            subject_summary[subject_id]["recordings"].append(recording_id)
            subject_summary[subject_id]["total_epochs"] += len(labels)

        except Exception as e:
            logger.error(f"Error processing {psg_path}: {e}", exc_info=True)

    summary_report = {
        "total_subjects": len(subject_summary),
        "total_epochs": total_processed_epochs,
        "class_counts": class_counts,
        "class_percentages": {c: (count / total_processed_epochs * 100.0) if total_processed_epochs > 0 else 0.0 for c, count in class_counts.items()},
        "subject_summary": subject_summary
    }

    report_path = reports_dir / "preprocessing_summary.json"
    with open(report_path, "w") as f:
        json.dump(summary_report, f, indent=2)

    logger.info(f"Preprocessing completed successfully!")
    logger.info(f"Total Subjects: {len(subject_summary)}, Total Epochs: {total_processed_epochs}")
    logger.info(f"Class Distribution: {class_counts}")
    logger.info(f"Preprocessing summary saved to {report_path}")

    return summary_report

if __name__ == "__main__":
    run_preprocessing_pipeline()
