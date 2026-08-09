import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    cohen_kappa_score,
    mean_absolute_error,
    precision_recall_fscore_support,
    confusion_matrix
)
from pathlib import Path
import sys

# Add parent directory to path to allow importing config
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from ml.config import CLASSES, CLASS_MAP

def compute_all_metrics(y_true, y_pred):
    """
    Compute comprehensive evaluation metrics for 5-class Knee KL Grading:
    - Overall Accuracy
    - Macro F1-Score
    - Quadratic Weighted Kappa (QWK)
    - Mean Absolute Error (MAE)
    - Per-class Precision, Recall, F1-Score
    - Confusion Matrix
    """
    y_true = np.array(y_true, dtype=int)
    y_pred = np.array(y_pred, dtype=int)

    acc = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    qwk = cohen_kappa_score(y_true, y_pred, weights='quadratic')
    mae = mean_absolute_error(y_true, y_pred)

    labels = list(range(len(CLASSES)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class_metrics = {}
    for idx, label in enumerate(labels):
        per_class_metrics[label] = {
            'class_name': CLASS_MAP[label],
            'precision': float(precision[idx]),
            'recall': float(recall[idx]),
            'f1': float(f1[idx]),
            'support': int(support[idx])
        }

    return {
        'accuracy': float(acc),
        'macro_f1': float(macro_f1),
        'qwk': float(qwk),
        'mae': float(mae),
        'per_class': per_class_metrics,
        'confusion_matrix': cm
    }

if __name__ == '__main__':
    y_true = [0, 1, 2, 3, 4, 0, 1, 2, 3, 4]
    y_pred = [0, 1, 2, 2, 4, 0, 1, 3, 3, 4]
    m = compute_all_metrics(y_true, y_pred)
    print(f"Accuracy: {m['accuracy']:.4f}")
    print(f"Macro F1: {m['macro_f1']:.4f}")
    print(f"QWK: {m['qwk']:.4f}")
    print(f"MAE: {m['mae']:.4f}")
    print("Confusion Matrix:\n", m['confusion_matrix'])
