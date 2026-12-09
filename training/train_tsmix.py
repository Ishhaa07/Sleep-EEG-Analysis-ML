import os
import argparse
import yaml
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from torch.utils.data import DataLoader
from utils.logging_utils import setup_logger
from utils.seed import seed_everything
from utils.metrics import compute_classification_metrics
from models.tsmix import TSMixClassifier
from training.dataset import prepare_subject_datasets

logger = setup_logger("train_tsmix")

def train_tsmix(config_path: str = "config/config.yaml", quick_test: bool = False):
    """
    Main training loop for TSMix sleep stage classifier.
    """
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    seed_everything(cfg['training']['seed'])

    checkpoints_dir = Path(cfg['training']['checkpoints_dir'])
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    # Device detection
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using compute device: {device}")

    # Load datasets
    if quick_test:
        logger.info("Running in QUICK-TEST mode (using subset of subjects/epochs)...")
        train_ds, val_ds, test_ds, split_meta = prepare_subject_datasets(
            processed_dir=cfg['dataset']['processed_dir'],
            train_ratio=0.6, val_ratio=0.2, test_ratio=0.2,
            seed=cfg['training']['seed']
        )
    else:
        train_ds, val_ds, test_ds, split_meta = prepare_subject_datasets(
            processed_dir=cfg['dataset']['processed_dir'],
            train_ratio=cfg['training']['train_ratio'],
            val_ratio=cfg['training']['val_ratio'],
            test_ratio=cfg['training']['test_ratio'],
            seed=cfg['training']['seed']
        )

    if len(train_ds) == 0:
        raise ValueError("Train dataset is empty. Please run preprocessing pipeline first.")

    batch_size = cfg['training']['batch_size']
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Initialize TSMix model
    tsmix_cfg = cfg['model']['tsmix']
    model = TSMixClassifier(
        sequence_length=tsmix_cfg['sequence_length'],
        num_channels=tsmix_cfg['num_channels'],
        hidden_dim=tsmix_cfg['hidden_dim'],
        num_blocks=tsmix_cfg['num_blocks'],
        num_classes=tsmix_cfg['num_classes'],
        dropout=tsmix_cfg['dropout']
    ).to(device)

    # Loss & Optimizer
    class_weights = torch.tensor(split_meta['class_weights'], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg['training']['learning_rate'],
        weight_decay=cfg['training']['weight_decay']
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    epochs = 3 if quick_test else cfg['training']['epochs']
    best_val_loss = float('inf')
    best_val_f1 = 0.0
    patience = cfg['training']['early_stopping_patience']
    patience_counter = 0

    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    logger.info(f"Starting TSMix training for {epochs} epochs...")

    for epoch in range(1, epochs + 1):
        # 1. Train Step
        model.train()
        train_loss = 0.0
        for x_batch, y_batch in train_loader:
            x_batch, y_batch = x_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(y_batch)

        train_loss /= len(train_ds)

        # 2. Validation Step
        model.eval()
        val_loss = 0.0
        val_preds, val_targets = [], []
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch, y_batch = x_batch.to(device), y_batch.to(device)
                logits = model(x_batch)
                loss = criterion(logits, y_batch)
                val_loss += loss.item() * len(y_batch)
                preds = torch.argmax(logits, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(y_batch.cpu().numpy())

        val_loss /= max(1, len(val_ds))
        val_metrics = compute_classification_metrics(np.array(val_targets), np.array(val_preds))
        val_acc = val_metrics['accuracy']
        val_f1 = val_metrics['macro_f1']

        scheduler.step(val_loss)

        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)

        logger.info(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")

        # Checkpointing
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_val_loss = val_loss
            patience_counter = 0
            
            best_checkpoint_path = checkpoints_dir / "best_tsmix.pt"
            torch.save({
                "model_name": "TSMixClassifier",
                "model_state_dict": model.state_dict(),
                "config": cfg,
                "split_meta": split_meta,
                "best_val_f1": best_val_f1,
                "best_val_loss": best_val_loss,
                "epoch": epoch
            }, best_checkpoint_path)
            logger.info(f"--> Saved best model checkpoint (Val F1: {best_val_f1:.4f}) to {best_checkpoint_path}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                logger.info(f"Early stopping triggered at epoch {epoch}")
                break

    # Save final model
    final_checkpoint_path = checkpoints_dir / "final_tsmix.pt"
    torch.save({
        "model_name": "TSMixClassifier",
        "model_state_dict": model.state_dict(),
        "config": cfg,
        "history": history
    }, final_checkpoint_path)

    logger.info("TSMix Training completed successfully.")
    return history

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config/config.yaml")
    parser.add_argument("--quick-test", action="store_true", help="Run quick test with fewer epochs")
    args = parser.parse_args()
    
    train_tsmix(config_path=args.config, quick_test=args.quick_test)
