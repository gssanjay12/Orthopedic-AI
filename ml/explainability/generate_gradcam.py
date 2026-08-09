import os
import sys
import shutil
from pathlib import Path
from PIL import Image
import numpy as np
import torch
import matplotlib.pyplot as plt

# Add parent directory to path
sys.path.append(str(Path(__file__).resolve().parent.parent.parent))

from ml.config import DATA_DIR, SEED, CLASS_MAP, seed_everything
from ml.data.dataset import KneeXrayDataset
from ml.data.transforms import get_eval_transforms
from ml.ordinal.model import get_ordinal_model
from ml.explainability.gradcam import GradCAM, overlay_heatmap_on_image

def generate_all_explainability_cases():
    """
    Generate and save Grad-CAM visualizations for selected test and validation Knee X-rays.
    Produces side-by-side (Original | Heatmap | Overlay) composite figures.
    """
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Grad-CAM Execution Device: {device}")

    # Paths
    checkpoint_path = Path(__file__).resolve().parent.parent / "ordinal" / "best_ordinal_densenet121.pth"
    output_dir = Path(__file__).resolve().parent / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    # Load Model
    model = get_ordinal_model(pretrained=False).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    gradcam = GradCAM(model)
    eval_transform = get_eval_transforms()

    # Load Test and Val Datasets
    test_dataset = KneeXrayDataset(root_dir=DATA_DIR, split='test', transform=None) # raw PIL
    val_dataset = KneeXrayDataset(root_dir=DATA_DIR, split='val', transform=None)

    print(f"[INFO] Scanning datasets for representative cases...")

    # We will search for specific cases:
    # - Correct predictions for Grades 0, 1, 2, 3, 4
    # - Incorrect predictions (e.g. True 1 -> Pred 0; True 2 -> Pred 1)
    # - At least 3 Grade 1 cases
    # - At least 3 Grade 4 cases

    selected_samples = []
    found_targets = {
        'correct_0': 0, 'correct_1': 0, 'correct_2': 0, 'correct_3': 0, 'correct_4': 0,
        'incorrect_1_as_0': 0, 'incorrect_2_as_1': 0, 'incorrect_3_as_2': 0
    }

    # Evaluate across test dataset first
    for idx in range(len(test_dataset)):
        sample = test_dataset.samples[idx]
        pil_img = Image.open(sample['path'])
        tensor_img = eval_transform(pil_img).unsqueeze(0).to(device)

        cam_map, pred_class, logits = gradcam.generate_cam(tensor_img)

        true_class = sample['label']
        is_correct = (true_class == pred_class)

        category = None
        if is_correct and found_targets[f'correct_{true_class}'] < (2 if true_class in [1, 4] else 1):
            found_targets[f'correct_{true_class}'] += 1
            category = f"correct_grade{true_class}"
        elif not is_correct:
            if true_class == 1 and pred_class == 0 and found_targets['incorrect_1_as_0'] < 2:
                found_targets['incorrect_1_as_0'] += 1
                category = "incorrect_true1_pred0"
            elif true_class == 2 and pred_class == 1 and found_targets['incorrect_2_as_1'] < 1:
                found_targets['incorrect_2_as_1'] += 1
                category = "incorrect_true2_pred1"
            elif true_class == 3 and pred_class == 2 and found_targets['incorrect_3_as_2'] < 1:
                found_targets['incorrect_3_as_2'] += 1
                category = "incorrect_true3_pred2"

        if category is not None:
            selected_samples.append({
                'category': category,
                'pil_img': pil_img,
                'tensor_img': tensor_img,
                'true_class': true_class,
                'pred_class': pred_class,
                'is_correct': is_correct,
                'pid': sample['patient_id'],
                'side': sample['side'],
                'path': sample['path']
            })

    print(f"[INFO] Selected {len(selected_samples)} representative cases for Grad-CAM visualization.")

    saved_image_paths = []

    # Generate composite 1x3 visualization figure for each sample
    for idx, item in enumerate(selected_samples):
        # Generate Grad-CAM map with gradients enabled for backward pass
        cam_map, pred_class, logits = gradcam.generate_cam(item['tensor_img'])
        original_rgb, heatmap_rgb, overlay_rgb = overlay_heatmap_on_image(item['pil_img'], cam_map, alpha=0.45)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))

        # Title formatting
        true_name = CLASS_MAP[item['true_class']]
        pred_name = CLASS_MAP[item['pred_class']]
        status_str = "CORRECT" if item['is_correct'] else "INCORRECT"
        status_color = "green" if item['is_correct'] else "red"

        fig.suptitle(
            f"Grad-CAM Explainability | True: Grade {item['true_class']} ({true_name}) vs Pred: Grade {item['pred_class']} ({pred_name}) [{status_str}]\n"
            f"Patient ID: {item['pid']} ({item['side']} Knee)",
            fontsize=12, fontweight='bold', color=status_color, y=1.02
        )

        axes[0].imshow(original_rgb)
        axes[0].set_title("Original Knee X-Ray", fontsize=10, pad=4)
        axes[0].axis('off')

        axes[1].imshow(heatmap_rgb)
        axes[1].set_title("Grad-CAM Activation Heatmap", fontsize=10, pad=4)
        axes[1].axis('off')

        axes[2].imshow(overlay_rgb)
        axes[2].set_title("Grad-CAM Heatmap Overlay", fontsize=10, pad=4)
        axes[2].axis('off')

        plt.tight_layout()

        # Filename
        out_filename = f"gradcam_true{item['true_class']}_pred{item['pred_class']}_{'correct' if item['is_correct'] else 'incorrect'}_{item['pid']}{item['side']}.png"
        save_path = output_dir / out_filename
        plt.savefig(save_path, dpi=200, bbox_inches='tight')
        plt.close()

        saved_image_paths.append(save_path)
        print(f"  [SAVED] {out_filename}")

    # Copy visualizations to artifact directory for embedding in analysis report
    artifact_dir = Path("C:/Users/SANJAY/.gemini/antigravity-ide/brain/869eb833-9314-485e-ac74-a3cc4d1700ca")
    if artifact_dir.exists():
        for p in saved_image_paths:
            shutil.copy(p, artifact_dir / p.name)
            print(f"[ARTIFACT] Copied {p.name} to artifact directory.")

    print("\n" + "=" * 80)
    print(f"[SUCCESS] Generated {len(saved_image_paths)} Grad-CAM visualizations under: {output_dir}")
    print("=" * 80 + "\n")

    return saved_image_paths

if __name__ == '__main__':
    generate_all_explainability_cases()
