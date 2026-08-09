import os
import sys
import json
import time
from pathlib import Path
import numpy as np

import torch
import torch.optim as optim

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from ml.config import (
    DATA_DIR, BATCH_SIZE, NUM_WORKERS, SEED, seed_everything
)
from ml.data.dataset import create_dataloaders
from ml.models.densenet121 import get_model
from ml.training.losses import get_weighted_cross_entropy_loss
from ml.training.metrics import compute_all_metrics

# Maximize CPU core usage
import multiprocessing
torch.set_num_threads(min(8, os.cpu_count() or 4))

def train_epoch(model, dataloader, criterion, optimizer, device):
    """Run one training epoch over the training dataloader."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    for images, labels, _ in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1).detach().cpu().numpy()
        all_preds.extend(preds)
        all_targets.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    return epoch_loss, all_targets, all_preds

def evaluate_epoch(model, dataloader, criterion, device):
    """Run evaluation on validation or test dataloader."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for images, labels, _ in dataloader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_targets.extend(labels.cpu().numpy())

    epoch_loss = running_loss / len(dataloader.dataset)
    metrics = compute_all_metrics(all_targets, all_preds)
    return epoch_loss, metrics, all_targets, all_preds

def run_training(
    epochs=15,
    lr=1e-4,
    weight_decay=1e-2,
    patience=5,
    checkpoint_dir=None
):
    """
    Main training execution function.
    Trains DenseNet121, tracks validation QWK, saves best checkpoint, and applies early stopping.
    """
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        print(f"[INFO] Using compute device: {device} ({torch.cuda.get_device_name(0)})")
    else:
        print(f"[INFO] Using compute device: {device}")

    if checkpoint_dir is None:
        checkpoint_dir = Path(__file__).resolve().parent.parent / "checkpoints"
    else:
        checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = checkpoint_dir / "best_densenet121.pth"

    # DataLoaders
    train_loader, val_loader, _ = create_dataloaders(
        data_dir=DATA_DIR, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, seed=SEED
    )

    # Model & Loss
    model = get_model(pretrained=True).to(device)
    criterion, class_weights, train_counts = get_weighted_cross_entropy_loss(device=device, data_dir=DATA_DIR)
    print(f"[INFO] Training set class counts: {train_counts}")
    print(f"[INFO] Training set class weights: {class_weights.cpu().numpy().tolist()}")

    # Optimizer & Scheduler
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
    print(f"STARTING BASELINE DENSETNET121 TRAINING (Max Epochs: {epochs}, Patience: {patience})")
    print("=" * 80)

    start_time = time.time()

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()

        # Train & Evaluate
        train_loss, _, _ = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics, _, _ = evaluate_epoch(model, val_loader, criterion, device)

        val_acc = val_metrics['accuracy']
        val_macro_f1 = val_metrics['macro_f1']
        val_qwk = val_metrics['qwk']
        val_mae = val_metrics['mae']

        current_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_qwk)

        # Record History
        history['epoch'].append(epoch)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['val_macro_f1'].append(val_macro_f1)
        history['val_qwk'].append(val_qwk)
        history['val_mae'].append(val_mae)
        history['lr'].append(current_lr)

        epoch_time = time.time() - epoch_start

        # Print Epoch Progress
        print(f"Epoch {epoch:2d}/{epochs:2d} [{epoch_time:4.1f}s] | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc*100:5.2f}% | "
              f"Val Macro F1: {val_macro_f1:.4f} | "
              f"Val QWK: {val_qwk:.4f} | "
              f"Val MAE: {val_mae:.4f}")

        # Checkpoint if Val QWK improves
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
                'class_weights': class_weights.cpu().numpy().tolist()
            }, best_model_path)
            print(f"  >>> [NEW BEST] Saved model checkpoint to {best_model_path} (Val QWK: {val_qwk:.4f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"\n[EARLY STOPPING] Validation QWK did not improve for {patience} consecutive epochs. Stopping at epoch {epoch}.")
                break

    total_training_duration = time.time() - start_time
    print("=" * 80)
    print(f"TRAINING COMPLETE in {total_training_duration/60:.2f} minutes.")
    print(f"Best Validation QWK: {best_val_qwk:.4f} at Epoch {best_epoch}")
    print("=" * 80 + "\n")

    # Save training history JSON
    history_file = checkpoint_dir / "training_history.json"
    history['best_epoch'] = best_epoch
    history['best_val_qwk'] = best_val_qwk
    history['total_duration_sec'] = total_training_duration
    with open(history_file, 'w') as f:
        json.dump(history, f, indent=4)

    return best_model_path, history, total_training_duration

if __name__ == '__main__':
    run_training(epochs=10, lr=1e-4, patience=4)
