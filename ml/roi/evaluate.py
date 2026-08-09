import os
import sys
import json
import shutil
from pathlib import Path
from PIL import Image
import numpy as np
import torch

import matplotlib.pyplot as plt
import seaborn as sns

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from ml.config import DATA_DIR, BATCH_SIZE, NUM_WORKERS, SEED, CLASSES, CLASS_MAP, seed_everything
from ml.roi.dataset import create_roi_dataloaders, KneeXrayROIDataset
from ml.data.transforms import get_eval_transforms
from ml.ordinal.model import get_ordinal_model
from ml.ordinal.train import evaluate_ordinal_epoch, calculate_ordinal_pos_weights
from ml.explainability.gradcam import GradCAM, overlay_heatmap_on_image
from ml.training.metrics import compute_all_metrics

def plot_curves(history, best_epoch, output_dir):
    """Generate and save Loss and QWK training progression curves for ROI Model."""
    output_dir = Path(output_dir)
    epochs = history['epoch']

    # 1. Loss Curve
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, history['train_loss'], 'o-', label='Train Loss', color='#1f77b4', linewidth=2)
    plt.plot(epochs, history['val_loss'], 's--', label='Val Loss', color='#ff7f0e', linewidth=2)
    plt.axvline(best_epoch, color='green', linestyle=':', label=f"Best Epoch ({best_epoch})")
    plt.title('ROI Ordinal DenseNet121: Training & Validation Loss', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Cumulative BCE Loss')
    plt.grid(True, alpha=0.3)
    plt.legend()
    loss_path = output_dir / "roi_loss_curve.png"
    plt.tight_layout()
    plt.savefig(loss_path, dpi=200)
    plt.close()

    # 2. Validation QWK Curve
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, history['val_qwk'], 'd-', label='Val QWK', color='#2ca02c', linewidth=2)
    plt.axvline(best_epoch, color='green', linestyle=':', label=f"Best Epoch ({best_epoch})")
    plt.title('ROI Ordinal DenseNet121: Validation QWK Curve', fontsize=12, fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Quadratic Weighted Kappa (QWK)')
    plt.grid(True, alpha=0.3)
    plt.legend()
    qwk_path = output_dir / "roi_qwk_curve.png"
    plt.tight_layout()
    plt.savefig(qwk_path, dpi=200)
    plt.close()

    return loss_path, qwk_path


def plot_confusion_matrix(cm, output_dir):
    """Generate and save Confusion Matrix heatmap on Test set for ROI Model."""
    output_dir = Path(output_dir)
    plt.figure(figsize=(7, 6))
    class_names = [f"Grade {c}\n({CLASS_MAP[int(c)]})" for c in CLASSES]
    
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Greens',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar=True
    )
    plt.title('Test Set Confusion Matrix: ROI Ordinal Model', fontsize=12, fontweight='bold', pad=12)
    plt.xlabel('Predicted KL Grade', fontweight='bold')
    plt.ylabel('True Ground Truth KL Grade', fontweight='bold')
    cm_path = output_dir / "roi_confusion_matrix.png"
    plt.tight_layout()
    plt.savefig(cm_path, dpi=200)
    plt.close()

    return cm_path


def generate_roi_gradcam_visualizations(model, device, output_dir):
    """
    Generate representative Grad-CAM visual overlays for the ROI Ordinal Model.
    Saves outputs to ml/roi/results/
    """
    results_dir = Path(output_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    gradcam = GradCAM(model)
    eval_transform = get_eval_transforms()
    test_dataset = KneeXrayROIDataset(root_dir=DATA_DIR, split='test', transform=None)

    targets = {0: False, 1: False, 2: False, 3: False, 4: False}
    saved_paths = []

    for idx in range(len(test_dataset)):
        if all(targets.values()):
            break
            
        sample = test_dataset.samples[idx]
        true_cls = sample['label']
        if targets[true_cls]:
            continue

        raw_pil = Image.open(sample['path'])
        # Extract ROI
        from ml.roi.roi_extraction import extract_knee_roi
        roi_pil = extract_knee_roi(raw_pil)
        
        tensor_img = eval_transform(roi_pil).unsqueeze(0).to(device)

        cam_map, pred_class, logits = gradcam.generate_cam(tensor_img)
        original_rgb, heatmap_rgb, overlay_rgb = overlay_heatmap_on_image(roi_pil, cam_map, alpha=0.45)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))

        true_name = CLASS_MAP[true_cls]
        pred_name = CLASS_MAP[pred_class]
        is_corr = (true_cls == pred_class)
        status_str = "CORRECT" if is_corr else "INCORRECT"
        status_color = "green" if is_corr else "red"

        fig.suptitle(
            f"ROI Model Grad-CAM | True: Grade {true_cls} ({true_name}) vs Pred: Grade {pred_class} ({pred_name}) [{status_str}]\n"
            f"Patient ID: {sample['patient_id']} ({sample['side']} Knee)",
            fontsize=12, fontweight='bold', color=status_color, y=1.02
        )

        axes[0].imshow(original_rgb)
        axes[0].set_title("Cropped Knee Joint ROI", fontsize=10, pad=4)
        axes[0].axis('off')

        axes[1].imshow(heatmap_rgb)
        axes[1].set_title("ROI Grad-CAM Heatmap", fontsize=10, pad=4)
        axes[1].axis('off')

        axes[2].imshow(overlay_rgb)
        axes[2].set_title("ROI Heatmap Overlay", fontsize=10, pad=4)
        axes[2].axis('off')

        plt.tight_layout()

        out_fname = f"roi_gradcam_true{true_cls}_pred{pred_class}_{'correct' if is_corr else 'incorrect'}_{sample['patient_id']}{sample['side']}.png"
        save_path = results_dir / out_fname
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()

        saved_paths.append(save_path)
        targets[true_cls] = True
        print(f"  [ROI GRAD-CAM] Saved {out_fname}")

    return saved_paths


def copy_plots_to_artifact(plot_paths):
    """Copy visualization plots to artifact directory for markdown report rendering."""
    artifact_dir = Path("C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca")
    if artifact_dir.exists():
        for p in plot_paths:
            p = Path(p)
            if p.exists():
                shutil.copy(p, artifact_dir / p.name)
                print(f"[ARTIFACT] Copied {p.name} to artifact directory.")


def evaluate_roi_baseline(
    checkpoint_path=None,
    output_dir=None
):
    """
    Load the best ROI validation checkpoint and evaluate ONCE on the test set.
    """
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    if checkpoint_path is None:
        checkpoint_path = Path(__file__).resolve().parent / "best_roi_ordinal_densenet121.pth"
    else:
        checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    if output_dir is None:
        output_dir = Path(__file__).resolve().parent
    else:
        output_dir = Path(output_dir)

    print("\n" + "=" * 80)
    print("FINAL TEST EVALUATION: ROI ORDINAL DENSETNET121 MODEL")
    print("=" * 80)
    print(f"Loading best checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    best_epoch = checkpoint['epoch']
    best_val_qwk = checkpoint['val_qwk']
    history = checkpoint.get('history', {})

    # Load Model & Loss
    model = get_ordinal_model(pretrained=False).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])

    pos_weights, _, _, _ = calculate_ordinal_pos_weights(data_dir=DATA_DIR)
    pos_weights = pos_weights.to(device)
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weights)

    # Load ROI Test DataLoader strictly
    _, _, test_loader = create_roi_dataloaders(data_dir=DATA_DIR, batch_size=BATCH_SIZE, num_workers=NUM_WORKERS, seed=SEED)

    # Single Test Evaluation Pass
    test_loss, test_metrics, y_true, y_pred = evaluate_ordinal_epoch(model, test_loader, criterion, device)

    print("\n--- Final ROI Model Test Metrics ---")
    print(f"Loaded Checkpoint Epoch: {best_epoch}")
    print(f"Validation QWK at Checkpoint: {best_val_qwk:.4f}")
    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_metrics['accuracy']*100:.2f}%")
    print(f"Test Macro F1: {test_metrics['macro_f1']:.4f}")
    print(f"Test QWK: {test_metrics['qwk']:.4f}")
    print(f"Test MAE: {test_metrics['mae']:.4f}")

    print("\n--- Per-Class Performance on Test Set (ROI Model) ---")
    print(f"{'Class':<6} | {'Grade Meaning':<12} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Support':<8}")
    print("-" * 68)
    for c_idx in range(len(CLASSES)):
        m = test_metrics['per_class'][c_idx]
        print(f"Class {c_idx:<1} | {m['class_name']:<12} | {m['precision']:10.4f} | {m['recall']:10.4f} | {m['f1']:10.4f} | {m['support']:8d}")

    print("\n--- Test Set Confusion Matrix (ROI Model) ---")
    print(test_metrics['confusion_matrix'])

    # Plots
    loss_path, qwk_path = plot_curves(history, best_epoch, output_dir)
    cm_path = plot_confusion_matrix(test_metrics['confusion_matrix'], output_dir)
    
    # Grad-CAM overlays for ROI model
    gradcam_paths = generate_roi_gradcam_visualizations(model, device, output_dir)

    all_plots = [loss_path, qwk_path, cm_path] + gradcam_paths
    copy_plots_to_artifact(all_plots)

    # Save ROI test results JSON
    results = {
        'checkpoint_path': str(checkpoint_path),
        'best_epoch': best_epoch,
        'best_val_qwk': best_val_qwk,
        'test_loss': float(test_loss),
        'test_metrics': {
            'accuracy': test_metrics['accuracy'],
            'macro_f1': test_metrics['macro_f1'],
            'qwk': test_metrics['qwk'],
            'mae': test_metrics['mae'],
            'per_class': test_metrics['per_class'],
            'confusion_matrix': test_metrics['confusion_matrix'].tolist()
        }
    }
    with open(output_dir / "roi_test_results.json", 'w') as f:
        json.dump(results, f, indent=4)

    print("\n" + "=" * 80)
    print("[SUCCESS] ROI test evaluation complete. Results saved.")
    print("=" * 80 + "\n")

    return results

if __name__ == '__main__':
    evaluate_roi_baseline()
