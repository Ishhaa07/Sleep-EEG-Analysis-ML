import os
import sys
import argparse
import urllib.request
import yaml
from pathlib import Path
from typing import List, Tuple
from utils.logging_utils import setup_logger

logger = setup_logger("dataset_downloader")

BASE_URL = "https://physionet.org/files/sleep-edfx/1.0.0/"

def fetch_records_list(base_url: str) -> List[str]:
    """Fetches the list of relative file paths from RECORDS file on PhysioNet."""
    records_url = base_url + "RECORDS"
    logger.info(f"Fetching records list from {records_url}...")
    try:
        req = urllib.request.Request(records_url, headers={'User-Agent': 'Mozilla/5.0'})
        with urllib.request.urlopen(req) as response:
            lines = response.read().decode('utf-8').splitlines()
            records = [line.strip() for line in lines if line.strip()]
            logger.info(f"Fetched {len(records)} total records from PhysioNet.")
            return records
    except Exception as e:
        logger.error(f"Failed to fetch RECORDS file: {e}")
        return []

def get_hypnogram_filename(psg_filename: str, records: List[str] = None) -> str:
    """Derives matching hypnogram filename from PSG filename."""
    # Example: sleep-cassette/SC4001E0-PSG.edf -> sleep-cassette/SC4001EC-Hypnogram.edf
    if '-PSG.edf' in psg_filename:
        prefix = psg_filename.split('-PSG.edf')[0][:-1] # e.g. sleep-cassette/SC4001E
        return f"{prefix}C-Hypnogram.edf"
    return ""

def download_file(url: str, destination_path: Path, chunk_size: int = 1048576) -> bool:
    """Downloads a file with 1MB chunks and progress logging."""
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    
    if destination_path.exists() and destination_path.stat().st_size > 0:
        logger.info(f"File already exists: {destination_path.name}")
        return True

    temp_path = destination_path.with_suffix(".tmp")
    logger.info(f"Downloading {url} -> {destination_path.name}...")
    
    try:
        import requests
        with requests.get(url, stream=True, timeout=30) as r:
            r.raise_for_status()
            total_len = int(r.headers.get('content-length', 0))
            downloaded = 0
            with open(temp_path, 'wb') as f:
                for chunk in r.iter_content(chunk_size=chunk_size):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total_len > 0:
                            logger.info(f"Downloaded {downloaded}/{total_len} bytes ({downloaded/total_len*100:.1f}%) of {destination_path.name}")
        temp_path.rename(destination_path)
        logger.info(f"Successfully downloaded {destination_path.name}")
        return True
    except Exception as e:
        logger.error(f"Error downloading {url}: {e}")
        return False

def download_dataset(config_path: str = "config/config.yaml", subset_subjects: int = None, study_type: str = "sleep-cassette"):
    """Downloads PSG and Hypnogram EDF pairs for the specified subset of subjects."""
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
        
    subset_subjects = subset_subjects or cfg['dataset'].get('subset_subjects', 20)
    raw_dir = Path(cfg['dataset']['raw_dir'])
    base_url = cfg['dataset']['physionet_base_url']
    
    records = fetch_records_list(base_url)
    if not records:
        logger.error("No records found. Exiting download.")
        return False
        
    # Filter by study type ('sleep-cassette' or 'sleep-telemetry')
    study_prefix = "sleep-cassette" if study_type == "sleep-cassette" else "sleep-telemetry"
    psg_records = [r for r in records if r.startswith(study_prefix) and r.endswith('-PSG.edf')]
    
    # Extract unique subjects
    subject_map = {}
    for psg in psg_records:
        basename = os.path.basename(psg)
        # e.g., SC4001E0-PSG.edf -> subject SC400 or SC401
        subj_id = basename[:5] # e.g. SC400, SC401
        if subj_id not in subject_map:
            subject_map[subj_id] = []
        subject_map[subj_id].append(psg)
        
    selected_subjects = list(subject_map.keys())[:subset_subjects]
    logger.info(f"Selected {len(selected_subjects)} subjects out of {len(subject_map)} available for download.")
    
    download_success_count = 0
    total_expected = 0
    
    for subj_id in selected_subjects:
        for psg_rel_path in subject_map[subj_id]:
            hypno_rel_path = get_hypnogram_filename(psg_rel_path, records)
            
            psg_url = base_url + psg_rel_path
            psg_dest = raw_dir / os.path.basename(psg_rel_path)
            
            total_expected += 1
            if download_file(psg_url, psg_dest):
                download_success_count += 1
                
            if hypno_rel_path:
                hypno_url = base_url + hypno_rel_path
                hypno_dest = raw_dir / os.path.basename(hypno_rel_path)
                total_expected += 1
                if download_file(hypno_url, hypno_dest):
                    download_success_count += 1
            else:
                logger.warning(f"No matching hypnogram found for {psg_rel_path}")

    logger.info(f"Dataset acquisition complete: {download_success_count}/{total_expected} files ready in {raw_dir}")
    return download_success_count == total_expected

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download PhysioNet Sleep-EDF dataset")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to config file")
    parser.add_argument("--subset-subjects", type=int, default=None, help="Number of subjects to download")
    parser.add_argument("--study-type", type=str, default="sleep-cassette", choices=["sleep-cassette", "sleep-telemetry"])
    args = parser.parse_args()
    
    download_dataset(config_path=args.config, subset_subjects=args.subset_subjects, study_type=args.study_type)
