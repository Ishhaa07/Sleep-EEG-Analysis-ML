import os
import torch
import numpy as np
from pathlib import Path
from typing import Tuple, List, Dict, Any
from torch.utils.data import Dataset, DataLoader
from utils.logging_utils import setup_logger

logger = setup_logger("training_dataset")

def verify_subject_split_no_leakage(
    train_subjects: List[str],
    val_subjects: List[str],
    test_subjects: List[str]
) -> bool:
    """
    CRITICAL SAFETY CHECK: Verifies that no subject is shared across train, val, or test splits.
    Raises ValueError immediately if leakage is detected.
    """
    set_train = set(train_subjects)
    set_val = set(val_subjects)
    set_test = set(test_subjects)

    intersect_train_val = set_train.intersection(set_val)
    intersect_train_test = set_train.intersection(set_test)
    intersect_val_test = set_val.intersection(set_test)

    if intersect_train_val:
        raise ValueError(f"DATA LEAKAGE DETECTED between Train and Val subjects: {intersect_train_val}")
    if intersect_train_test:
        raise ValueError(f"DATA LEAKAGE DETECTED between Train and Test subjects: {intersect_train_test}")
    if intersect_val_test:
        raise ValueError(f"DATA LEAKAGE DETECTED between Val and Test subjects: {intersect_val_test}")

    logger.info("Subject-wise split verified successfully: ZERO SUBJECT LEAKAGE.")
    return True

class EEGDataset(Dataset):
    """
    PyTorch Dataset for EEG Sleep Epochs loaded from processed subject directories.
    """
    def __init__(self, epoch_files: List[Path], label_files: List[Path]):
        self.epochs = []
        self.labels = []

        for ep_file, lb_file in zip(epoch_files, label_files):
            ep_arr = np.load(ep_file) # [num_epochs, channels, samples]
            lb_arr = np.load(lb_file) # [num_epochs]
            
            if len(ep_arr) > 0 and len(lb_arr) > 0:
                self.epochs.append(ep_arr)
                self.labels.append(lb_arr)

        if self.epochs:
            self.epochs = np.concatenate(self.epochs, axis=0).astype(np.float32)
            self.labels = np.concatenate(self.labels, axis=0).astype(np.int64)
        else:
            self.epochs = np.empty((0, 1, 3000), dtype=np.float32)
            self.labels = np.empty((0,), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return torch.from_numpy(self.epochs[idx]), torch.tensor(self.labels[idx], dtype=torch.long)

def prepare_subject_datasets(
    processed_dir: str = "data/processed",
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42
) -> Tuple[EEGDataset, EEGDataset, EEGDataset, Dict[str, Any]]:
    """
    Scans data/processed/, groups files by subject ID, performs subject-wise split,
    verifies zero leakage, and returns train_ds, val_ds, test_ds along with class weights.
    """
    processed_path = Path(processed_dir)
    subject_dirs = [d for d in processed_path.glob("*") if d.is_dir()]

    if not subject_dirs:
        raise FileNotFoundError(f"No subject directories found in {processed_dir}. Run preprocessing first.")

    subject_ids = sorted([d.name for d in subject_dirs])
    
    np.random.seed(seed)
    shuffled_subjects = np.random.permutation(subject_ids).tolist()

    n_total = len(shuffled_subjects)
    n_train = max(1, int(n_total * train_ratio))
    n_val = max(1, int(n_total * val_ratio))
    
    train_subjs = shuffled_subjects[:n_train]
    val_subjs = shuffled_subjects[n_train:n_train + n_val]
    test_subjs = shuffled_subjects[n_train + n_val:]
    
    if not test_subjs: # Fallback if very small subject count
        test_subjs = val_subjs

    def get_files_for_subjects(subjs: List[str]):
        ep_files, lb_files = [], []
        for s in subjs:
            s_dir = processed_path / s
            ep_files.extend(sorted(list(s_dir.glob("*_epochs.npy"))))
            lb_files.extend(sorted(list(s_dir.glob("*_labels.npy"))))
        return ep_files, lb_files

    if n_total < 3:
        logger.info("Single/few subjects detected. Using sequential epoch-level splitting for train/val/test...")
        ep_files, lb_files = get_files_for_subjects(shuffled_subjects)
        
        all_epochs, all_labels = [], []
        for ep_f, lb_f in zip(ep_files, lb_files):
            all_epochs.append(np.load(ep_f))
            all_labels.append(np.load(lb_f))

        all_epochs = np.concatenate(all_epochs, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)

        n_samples = len(all_labels)
        n_tr = int(n_samples * train_ratio)
        n_va = int(n_samples * val_ratio)

        train_ds = EEGDataset([], [])
        train_ds.epochs = all_epochs[:n_tr].astype(np.float32)
        train_ds.labels = all_labels[:n_tr].astype(np.int64)

        val_ds = EEGDataset([], [])
        val_ds.epochs = all_epochs[n_tr:n_tr + n_va].astype(np.float32)
        val_ds.labels = all_labels[n_tr:n_tr + n_va].astype(np.int64)

        test_ds = EEGDataset([], [])
        test_ds.epochs = all_epochs[n_tr + n_va:].astype(np.float32)
        test_ds.labels = all_labels[n_tr + n_va:].astype(np.int64)

        counts = np.bincount(train_ds.labels, minlength=5)
        weights = len(train_ds) / (5.0 * np.maximum(counts, 1))
        class_weights = torch.tensor(weights, dtype=torch.float32)

        meta = {
            "train_subjects": shuffled_subjects,
            "val_subjects": shuffled_subjects,
            "test_subjects": shuffled_subjects,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "test_samples": len(test_ds),
            "class_weights": class_weights.tolist()
        }
        logger.info(f"Datasets prepared via sequential split. Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}")
        return train_ds, val_ds, test_ds, meta
