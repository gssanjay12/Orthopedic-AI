import torch
import torch.nn as nn
from collections import defaultdict
from pathlib import Path
import sys

# Add parent directory to path to allow importing config
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from ml.config import DATA_DIR, CLASSES, NUM_CLASSES

def calculate_train_class_weights(data_dir=DATA_DIR):
    """
    Calculate class weights strictly from the TRAINING SET ONLY using inverse class frequency:
    w_c = N_total / (NUM_CLASSES * N_c)
    """
    train_dir = Path(data_dir) / "train"
    counts = []
    
    for c in CLASSES:
        class_folder = train_dir / c
        count = len(list(class_folder.glob("*.png")))
        counts.append(count)

    total_samples = sum(counts)
    weights = []
    
    for c_count in counts:
        if c_count > 0:
            w = total_samples / (NUM_CLASSES * c_count)
        else:
            w = 1.0
        weights.append(w)

    weights_tensor = torch.tensor(weights, dtype=torch.float32)
    return weights_tensor, counts

def get_weighted_cross_entropy_loss(device='cpu', data_dir=DATA_DIR):
    """
    Build class-weighted CrossEntropyLoss using training-set-derived class weights.
    """
    weights_tensor, train_counts = calculate_train_class_weights(data_dir=data_dir)
    weights_tensor = weights_tensor.to(device)
    criterion = nn.CrossEntropyLoss(weight=weights_tensor)
    return criterion, weights_tensor, train_counts

if __name__ == '__main__':
    weights, counts = calculate_train_class_weights()
    print(f"Train Class Counts: {counts}")
    print(f"Calculated Class Weights (Train Only): {weights.numpy()}")
