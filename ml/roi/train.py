import os
import sys
import json
import time
from pathlib import Path
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim

# Add parent directory to path to allow importing modules
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from ml.config import (
    DATA_DIR, BATCH_SIZE, NUM_WORKERS, SEED, seed_everything
)
from ml.roi.dataset import create_roi_dataloaders
from ml.ordinal.model import (
    get_ordinal_model, label_to_ordinal_target, ordinal_logits_to_class_preds
)
from ml.ordinal.train import (
    calculate_ordinal_pos_weights, train_ordinal_epoch, evaluate_ordinal_epoch
)

def run_roi_ordinal_training(
    epochs=10,
    lr=1e-4,
    weight_decay=1e-2,
    patience=4,
    checkpoint_dir=None
):
    """
    Train ROI-based Ordinal DenseNet121 Model on GPU, track Validation QWK, save best checkpoint.
    """
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] ROI Ordinal Training Device: {device}")
    if torch.cuda.is_available():
        print(f"[INFO] GPU Name: {torch.cuda.get_device_name(0)}")

    if checkpoint_dir is None:
        checkpoint_dir = Path(__file__).resolve().parent
    else:
        checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = checkpoint_dir / "best_roi_ordinal_densenet121.pth"

    # ROI DataLoaders
    train_loader, val_loader, _ = create_roi_dataloaders(
        data_dir=DATA_DIR, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, seed=SEED
    )

    # Model & Loss
    model = get_ordinal_model(pretrained=True).to(device)
    pos_weights, train_counts, _, _ = calculate_ordinal_pos_weights(data_dir=DATA_DIR)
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
    print(f"STARTING ROI ORDINAL DENSETNET121 TRAINING (Max Epochs: {epochs}, Patience: {patience})")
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
            print(f"  >>> [NEW BEST] Saved ROI Ordinal model checkpoint to {best_model_path} (Val QWK: {val_qwk:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n[EARLY STOPPING] Validation QWK did not improve for {patience} consecutive epochs. Stopping at epoch {epoch}.")
                break

    total_duration = time.time() - start_time
    print("=" * 80)
    print(f"ROI ORDINAL TRAINING COMPLETE in {total_duration/60:.2f} minutes.")
    print(f"Best Validation QWK: {best_val_qwk:.4f} at Epoch {best_epoch}")
    print("=" * 80 + "\n")

    history['best_epoch'] = best_epoch
    history['best_val_qwk'] = best_val_qwk
    history['total_duration_sec'] = total_duration
    with open(checkpoint_dir / "roi_training_history.json", 'w') as f:
        json.dump(history, f, indent=4)

    return best_model_path, history, total_duration

if __name__ == '__main__':
    run_roi_ordinal_training(epochs=10, lr=1e-4, patience=4)
