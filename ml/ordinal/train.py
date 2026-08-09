import os
import sys
import json
import time
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

# Add parent directory to path to allow importing config, dataset, metrics
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from ml.config import (
    DATA_DIR, BATCH_SIZE, NUM_WORKERS, SEED, seed_everything
)
from ml.data.dataset import create_dataloaders
from ml.training.losses import calculate_train_class_weights
from ml.training.metrics import compute_all_metrics
from ml.ordinal.model import (
    get_ordinal_model, label_to_ordinal_target, ordinal_logits_to_class_preds
)

def calculate_ordinal_pos_weights(data_dir=DATA_DIR):
    """
    Calculate pos_weight for BCEWithLogitsLoss across the 4 cumulative binary tasks strictly from TRAIN split:
    Task k (grade >= k+1): pos_weight_k = N_negative_k / N_positive_k
    """
    weights, counts = calculate_train_class_weights(data_dir=data_dir)
    # counts: [N0, N1, N2, N3, N4] -> [2286, 1046, 1516, 757, 173]
    n0, n1, n2, n3, n4 = counts
    total = sum(counts)
    
    pos_counts = [
        n1 + n2 + n3 + n4, # >= 1 (3492)
        n2 + n3 + n4,      # >= 2 (2446)
        n3 + n4,           # >= 3 (930)
        n4                 # >= 4 (173)
    ]
    neg_counts = [
        n0,                # < 1 (2286)
        n0 + n1,           # < 2 (3332)
        n0 + n1 + n2,      # < 3 (4848)
        n0 + n1 + n2 + n3  # < 4 (5605)
    ]
    
    pos_weights = [neg / pos if pos > 0 else 1.0 for neg, pos in zip(neg_counts, pos_counts)]
    return torch.tensor(pos_weights, dtype=torch.float32), counts, pos_counts, neg_counts


def train_ordinal_epoch(model, dataloader, criterion, optimizer, device):
    """Run one training epoch for ordinal model."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    for images, labels, _ in dataloader:
        images = images.to(device)
        labels = labels.to(device)
        binary_targets = label_to_ordinal_target(labels)

        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, binary_targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = ordinal_logits_to_class_preds(logits).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss, all_targets, all_preds


def evaluate_ordinal_epoch(model, dataloader, criterion, device):
    """Run evaluation for ordinal model."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, labels, _ in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            binary_targets = label_to_ordinal_target(labels)

            logits = model(images)
            loss = criterion(logits, binary_targets)

            running_loss += loss.item() * images.size(0)
            preds = ordinal_logits_to_class_preds(logits).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    metrics = compute_all_metrics(all_targets, all_preds)
    return epoch_loss, metrics, all_targets, all_preds


def run_ordinal_training(
    epochs=10,
    lr=1e-4,
    weight_decay=1e-2,
    patience=4,
    checkpoint_dir=None
):
    """
    Train DenseNet121 Ordinal Model on GPU, track Validation QWK, save best checkpoint.
    """
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Ordinal Training Device: {device}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU Name: {torch.cuda.get_device_name(0)}")

    if checkpoint_dir is None:
        checkpoint_dir = Path(__file__).resolve().parent
    else:
        checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = checkpoint_dir / "best_ordinal_densenet121.pth"

    # DataLoaders
    train_loader, val_loader, _ = create_dataloaders(
        data_dir=DATA_DIR, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, seed=SEED
    )

    # Model & Loss
    model = get_ordinal_model(pretrained=True).to(device)
    pos_weights, train_counts, pos_counts, neg_counts = calculate_ordinal_pos_weights(data_dir=DATA_DIR)
    pos_weights = pos_weights.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    print(f"[INFO] Train class counts: {train_counts}")
    print(f"[INFO] Ordinal task pos_weights (Train only): {pos_weights.cpu().numpy().tolist()}")

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=2)

    history = {
        'epoch': [],
        'train_loss': [],
        'val_loss': [],
        'val_acc': [],
        'val_macro_f1': [],
        'val_qwk': [],
        'val_mae': [],
        'lr': []
    }

    best_val_qwk = -1.0
    best_epoch = -1
    epochs_no_improve = 0

    print("\n" + "=" * 80)
    print(f"STARTING ORDINAL DENSETNET121 TRAINING (Max Epochs: {epochs}, Patience: {patience})")
    print("=" * 80)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        train_loss, _, _ = train_ordinal_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics, _, _ = evaluate_ordinal_epoch(model, val_loader, criterion, device)

        val_acc = val_metrics['accuracy']
        val_macro_f1 = val_metrics['macro_f1']
        val_qwk = val_metrics['qwk']
        val_mae = val_metrics['mae']

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_qwk)

        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_macro_f1'].append(val_macro_f1)
        history['val_qwk'].append(val_qwk)
        history['val_mae'].append(val_mae)
        history['lr'].append(current_lr)

        epoch_time = time.time() - epoch_start

        print(f"Epoch {epoch:2d}/{epochs:2d} [{epoch_time:4.1f}s] | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc*100:5.2f}% | "
              f"Val Macro F1: {val_macro_f1:.4f} | "
              f"Val QWK: {val_qwk:.4f} | "
              f"Val MAE: {val_mae:.4f}")

        if val_qwk > best_val_qwk:
            best_val_qwk = val_qwk
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_qwk': val_qwk,
                'val_metrics': val_metrics,
                'history': history,
                'pos_weights': pos_weights.cpu().numpy().tolist()
            }, best_model_path)
            print(f"  >>> [NEW BEST] Saved Ordinal model checkpoint to {best_model_path} (Val QWK: {val_qwk:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n[EARLY STOPPING] Validation QWK did not improve for {patience} consecutive epochs. Stopping at epoch {epoch}.")
                break

    total_duration = time.time() - start_time
    print("=" * 80)
    print(f"ORDINAL TRAINING COMPLETE in {total_duration/60:.2f} minutes.")
    print(f"Best Validation QWK: {best_val_qwk:.4f} at Epoch {best_epoch}")
    print("=" * 80 + "\n")

    history['best_epoch'] = best_epoch
    history['best_val_qwk'] = best_val_qwk
    history['total_duration_sec'] = total_duration
    with open(checkpoint_dir / "ordinal_training_history.json", 'w') as f:
        json.dump(history, f, indent=4)

    return best_model_path, history, total_duration

if __name__ == '__main__':
    run_ordinal_training(epochs=10, lr=1e-4, patience=4)
