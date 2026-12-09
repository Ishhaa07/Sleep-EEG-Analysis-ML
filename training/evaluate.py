import os
import json
import time
import yaml
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from utils.logging_utils import setup_logger
from utils.metrics import compute_classification_metrics
from models.tsmix import TSMixClassifier
from models.lstm import LSTMBaselineClassifier
from training.dataset import prepare_subject_datasets

logger = setup_logger("evaluation")

def evaluate_models(config_path: str = "config/config.yaml"):
    """
    Evaluates trained TSMix and LSTM models on unseen test subjects dataset.
    Saves comparison report to reports/evaluation_results.json.
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints_dir = Path(cfg['training']['checkpoints_dir'])
    reports_dir = Path("reports")
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Load test dataset
    _, _, test_ds, split_meta = prepare_subject_datasets(
        processed_dir=cfg['dataset']['processed_dir'],
        train_ratio=cfg['training']['train_ratio'],
        val_ratio=cfg['training']['val_ratio'],
        test_ratio=cfg['training']['test_ratio'],
        seed=cfg['training']['seed']
    )

    if len(test_ds) == 0:
        logger.error("Test dataset is empty. Cannot evaluate.")
        return {}

    test_loader = DataLoader(test_ds, batch_size=cfg['training']['batch_size'], shuffle=False)
    tsmix_cfg = cfg['model']['tsmix']
    lstm_cfg = cfg['model']['lstm']

    results = {
        "dataset_info": {
            "test_subjects": split_meta["test_subjects"],
            "test_samples": len(test_ds)
        },
        "models": {}
    }

    # 1. Evaluate TSMix Model
    tsmix_pt = checkpoints_dir / "best_tsmix.pt"
    if tsmix_pt.exists():
        logger.info(f"Evaluating TSMix model from {tsmix_pt}...")
        ckpt = torch.load(tsmix_pt, map_location=device)
        tsmix_model = TSMixClassifier(
            sequence_length=tsmix_cfg['sequence_length'],
            num_channels=tsmix_cfg['num_channels'],
            hidden_dim=tsmix_cfg['hidden_dim'],
            num_blocks=tsmix_cfg['num_blocks'],
            num_classes=tsmix_cfg['num_classes']
        ).to(device)
        tsmix_model.load_state_dict(ckpt["model_state_dict"])
        tsmix_model.eval()

        t0 = time.time()
        preds, targets = [], []
        with torch.no_grad():
            for x_b, y_b in test_loader:
                x_b = x_b.to(device)
                logits = tsmix_model(x_b)
                p = torch.argmax(logits, dim=1)
                preds.extend(p.cpu().numpy())
                targets.extend(y_b.numpy())
        inf_time = (time.time() - t0) / max(1, len(test_ds)) * 1000.0 # ms per epoch sample

        tsmix_metrics = compute_classification_metrics(np.array(targets), np.array(preds))
        tsmix_metrics["inference_ms_per_sample"] = inf_time
        results["models"]["TSMixer"] = tsmix_metrics
        logger.info(f"TSMix Test Accuracy: {tsmix_metrics['accuracy']:.4f} | Macro F1: {tsmix_metrics['macro_f1']:.4f}")
    else:
        logger.warning(f"TSMix checkpoint not found at {tsmix_pt}")

    # 2. Evaluate LSTM Baseline
    lstm_pt = checkpoints_dir / "best_lstm.pt"
    if lstm_pt.exists():
        logger.info(f"Evaluating LSTM baseline from {lstm_pt}...")
        ckpt = torch.load(lstm_pt, map_location=device)
        lstm_model = LSTMBaselineClassifier(
            sequence_length=tsmix_cfg['sequence_length'],
            num_channels=tsmix_cfg['num_channels'],
            hidden_dim=lstm_cfg['hidden_dim'],
            num_layers=lstm_cfg['num_layers'],
            num_classes=tsmix_cfg['num_classes']
        ).to(device)
        lstm_model.load_state_dict(ckpt["model_state_dict"])
        lstm_model.eval()

        t0 = time.time()
        preds, targets = [], []
        with torch.no_grad():
            for x_b, y_b in test_loader:
                x_b = x_b.to(device)
                logits = lstm_model(x_b)
                p = torch.argmax(logits, dim=1)
                preds.extend(p.cpu().numpy())
                targets.extend(y_b.numpy())
        inf_time = (time.time() - t0) / max(1, len(test_ds)) * 1000.0

        lstm_metrics = compute_classification_metrics(np.array(targets), np.array(preds))
        lstm_metrics["inference_ms_per_sample"] = inf_time
        results["models"]["LSTM_Baseline"] = lstm_metrics
        logger.info(f"LSTM Test Accuracy: {lstm_metrics['accuracy']:.4f} | Macro F1: {lstm_metrics['macro_f1']:.4f}")
    else:
        logger.warning(f"LSTM checkpoint not found at {lstm_pt}")

    # Save results json
    report_path = reports_dir / "evaluation_results.json"
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)

    logger.info(f"Evaluation report saved to {report_path}")
    return results

if __name__ == "__main__":
    evaluate_models()
