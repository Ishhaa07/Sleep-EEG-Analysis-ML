import os
import json
import shutil
import yaml
import numpy as np
import mne
from pathlib import Path
from typing import Dict, List, Any
from utils.logging_utils import setup_logger

logger = setup_logger("dataset_validator")

def validate_dataset(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """
    Validates raw EDF PSG and Hypnogram files in data/raw.
    Isolates corrupted or invalid recordings to data/invalid and outputs a validation report.
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg['dataset']['raw_dir'])
    invalid_dir = Path(cfg['dataset']['invalid_dir'])
    reports_dir = Path("reports")
    
    raw_dir.mkdir(parents=True, exist_ok=True)
    invalid_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    
    required_channels = cfg['signals']['primary_channels']
    target_sfreq = cfg['signals']['target_sampling_rate']

    psg_files = list(raw_dir.glob("*PSG.edf"))
    
    report = {
        "total_psg_files": len(psg_files),
        "valid_pairs": [],
        "rejected_files": [],
        "summary": {
            "valid_count": 0,
            "rejected_count": 0,
            "subject_ids": []
        }
    }

    logger.info(f"Starting validation for {len(psg_files)} PSG recordings in {raw_dir}...")

    for psg_path in psg_files:
        filename = psg_path.name
        subj_id = filename[:5] # e.g. SC400
        
        # Match hypnogram by subject and night prefix (e.g. SC4001)
        prefix = filename[:6]
        hypno_matches = list(raw_dir.glob(f"{prefix}*Hypnogram.edf"))
        
        reasons = []

        if not hypno_matches:
            reasons.append("Missing matching hypnogram file")
            hypno_path = None
        else:
            hypno_path = hypno_matches[0]

        # 1. Inspect PSG File using MNE
        try:
            raw = mne.io.read_raw_edf(psg_path, preload=False, verbose=False)
            ch_names = raw.ch_names
            sfreq = raw.info['sfreq']
            
            # Check channels
            missing_chs = [ch for ch in required_channels if ch not in ch_names]
            if missing_chs:
                reasons.append(f"Missing required channel(s): {missing_chs}. Found: {ch_names}")
                
            # Check sfreq
            if abs(sfreq - target_sfreq) > 1e-2:
                reasons.append(f"Sampling frequency mismatch: expected {target_sfreq}Hz, got {sfreq}Hz")
                
            # Read snippet to check for NaN/Inf
            data_snippet = raw.get_data(picks=[required_channels[0]] if required_channels[0] in ch_names else 0, stop=1000)
            if np.isnan(data_snippet).any() or np.isinf(data_snippet).any():
                reasons.append("Signal contains NaN or Inf values")
                
        except Exception as e:
            reasons.append(f"Failed to parse EDF header/content: {str(e)}")

        # 2. Inspect Hypnogram File if present
        if hypno_path:
            try:
                annots = mne.read_annotations(hypno_path)
                if len(annots) == 0:
                    reasons.append("Hypnogram file contains zero annotations")
            except Exception as e:
                reasons.append(f"Failed to read hypnogram annotations: {str(e)}")

        # Decision
        if reasons:
            logger.warning(f"Rejecting {filename}: {'; '.join(reasons)}")
            report["rejected_files"].append({
                "file": filename,
                "reasons": reasons
            })
            # Isolate bad files
            shutil.move(str(psg_path), str(invalid_dir / filename))
            if hypno_path and hypno_path.exists():
                shutil.move(str(hypno_path), str(invalid_dir / hypno_path.name))
        else:
            report["valid_pairs"].append({
                "psg_file": str(psg_path),
                "hypno_file": str(hypno_path),
                "subject_id": subj_id,
                "channels": ch_names,
                "sfreq": sfreq,
                "duration_seconds": raw.times[-1] if 'raw' in locals() else 0.0
            })
            if subj_id not in report["summary"]["subject_ids"]:
                report["summary"]["subject_ids"].append(subj_id)

    report["summary"]["valid_count"] = len(report["valid_pairs"])
    report["summary"]["rejected_count"] = len(report["rejected_files"])

    report_json_path = reports_dir / "dataset_validation.json"
    with open(report_json_path, "w") as f:
        json.dump(report, f, indent=2)

    logger.info(f"Validation complete. Valid: {report['summary']['valid_count']}, Rejected: {report['summary']['rejected_count']}.")
    logger.info(f"Report saved to {report_json_path}")

    return report

if __name__ == "__main__":
    validate_dataset()
