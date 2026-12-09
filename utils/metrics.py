import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    cohen_kappa_score
)
from typing import Dict, Any, List

STAGE_NAMES = ["Wake", "N1", "N2", "N3", "REM"]

import warnings
from sklearn.exceptions import UndefinedMetricWarning

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str] = STAGE_NAMES
) -> Dict[str, Any]:
    """
    Computes standard academic classification metrics:
    Accuracy, Precision, Recall, F1 (macro and per-class), Confusion Matrix, and Cohen's Kappa.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=UserWarning)
        warnings.simplefilter("ignore", category=UndefinedMetricWarning)

        acc = float(accuracy_score(y_true, y_pred))
        labels_list = list(range(len(class_names)))
        
        try:
            raw_kappa = cohen_kappa_score(y_true, y_pred, labels=labels_list)
            kappa = float(raw_kappa) if not np.isnan(raw_kappa) else 0.0
        except Exception:
            kappa = 0.0
        
        # Macro metrics
        prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
            y_true, y_pred, average='macro', labels=labels_list, zero_division=0
        )
        
        # Weighted metrics
        prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
            y_true, y_pred, average='weighted', labels=labels_list, zero_division=0
        )

    # Per-class metrics
    prec_per_class, rec_per_class, f1_per_class, support_per_class = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(len(class_names))), zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names)))).tolist()

    per_class_report = {}
    for idx, name in enumerate(class_names):
        per_class_report[name] = {
            "precision": float(prec_per_class[idx]),
            "recall": float(rec_per_class[idx]),
            "f1_score": float(f1_per_class[idx]),
            "support": int(support_per_class[idx])
        }

    metrics = {
        "accuracy": acc,
        "cohen_kappa": kappa,
        "macro_f1": float(f1_macro),
        "macro_precision": float(prec_macro),
        "macro_recall": float(rec_macro),
        "weighted_f1": float(f1_weighted),
        "weighted_precision": float(prec_weighted),
        "weighted_recall": float(rec_weighted),
        "per_class": per_class_report,
        "confusion_matrix": cm
    }

    # Performance Sanity Check
    if acc > 0.98:
        metrics["sanity_warning"] = (
            "WARNING: Accuracy > 98% is suspiciously high. "
            "Inspect subject split to ensure zero subject-level data leakage."
        )

    return metrics
